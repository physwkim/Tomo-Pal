//! A scan folder to one DXchange h5, as build_step_h5.py / build_fly_h5.py
//! wrote them: u16 `exchange/{data, data_white, data_dark}` with an all-zero
//! dark (the sets have no dark frames) and f32 `exchange/theta` in degrees.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use rayon::prelude::*;
use rust_hdf5::H5File;
use serde::Serialize;
use tiff::decoder::{Decoder, DecodingResult};
use tiff::ColorType;

use super::bin::bin_mean;
use super::{h5, h5_dims, listed, open, Error, Frame, Layout, Scan};

/// Frames decoded in parallel per h5 write, cut to whole angles (at least one).
const BATCH: usize = 32;

/// Consecutive frames of one camera h5 read in one go: a batch is read in
/// pieces on several threads, as its TIFFs are decoded (one long read of a
/// batch ran 2.5× slower than its TIFFs from the file cache).
const H5_PIECE: usize = 4;

#[derive(Debug, Serialize)]
pub struct Imported {
    pub scan: Scan,
    pub bin: usize,
    /// `exchange/data` shape: projections, binned rows, binned columns.
    pub shape: [usize; 3],
    /// Projection frame pixels at 65535 before averaging and binning; flats
    /// are not counted.
    pub saturated: u64,
    pub saturated_frac: f64,
}

/// Import the scan at `raw` under `root` to `out`, `bin`×`bin` mean binned,
/// each angle's frames averaged into one projection.
///
/// `out` is written in place and left half written on an error: the caller
/// names a scratch file and renames it.
/// `progress(done, total)` runs after every batch of frames; false aborts.
pub fn import(
    root: &Path,
    raw: &str,
    out: &Path,
    bin: usize,
    progress: &mut dyn FnMut(usize, usize) -> bool,
) -> Result<Imported, Error> {
    if bin == 0 {
        return Err(Error::Refused("bin must be at least 1".into()));
    }
    let folders = listed(root, raw)?;
    let lay = open(root, raw)?;
    let (Some(parent), Some(_)) = (out.parent(), out.file_name()) else {
        return Err(Error::Refused(format!(
            "{} is not a file path",
            out.display()
        )));
    };
    let at = parent
        .canonicalize()
        .map_err(|e| Error::Io(parent.to_owned(), e))?;
    if folders.raw_data.holds(&at) {
        return Err(Error::Refused(format!(
            "{} is in raw data: under the raw root or a scan folder, or beside a step scan's \
             .dat or the file a .dat links to",
            out.display()
        )));
    }
    let (h, w) = match &lay.proj[0] {
        Frame::Tiff(p) => read_frame(p).map(|(h, w, _)| (h, w))?,
        Frame::H5(p, _) => h5::frames(p).map(|(_, h, w)| (h, w))?,
    };
    if h < bin || w < bin {
        return Err(Error::Refused(format!(
            "bin {bin} exceeds the {h}x{w} frame"
        )));
    }
    let shape = [lay.scan.n, h / bin, w / bin];
    let saturated = write(out, &lay, (h, w), bin, shape, progress)?;
    Ok(Imported {
        saturated_frac: saturated as f64 / (lay.proj.len() * h * w) as f64,
        scan: lay.scan,
        bin,
        shape,
        saturated,
    })
}

fn write(
    path: &Path,
    lay: &Layout,
    (h, w): (usize, usize),
    bin: usize,
    [n, bh, bw]: [usize; 3],
    progress: &mut dyn FnMut(usize, usize) -> bool,
) -> Result<u64, Error> {
    let h5 = |e| Error::H5(path.to_owned(), e);
    let per = lay.scan.frames_per_angle;
    let total = lay.proj.len() + lay.flat.len();
    let file = H5File::create(path).map_err(h5)?;
    let ex = file.create_group("exchange").map_err(h5)?;
    // Contiguous, so each batch is one `write_slice`.
    let data = ex
        .new_dataset::<u16>()
        .shape(h5_dims([n, bh, bw]))
        .create("data")
        .map_err(h5)?;
    let mut saturated = 0;
    let batch = (BATCH / per).max(1);
    for i0 in (0..n).step_by(batch) {
        let k = batch.min(n - i0);
        let (slab, sat) = binned(&lay.proj[i0 * per..(i0 + k) * per], per, (h, w), bin)?;
        saturated += sat;
        data.write_slice(&h5_dims([i0, 0, 0]), &h5_dims([k, bh, bw]), &slab)
            .map_err(h5)?;
        if !progress((i0 + k) * per, total) {
            return Err(Error::Aborted);
        }
    }
    let (white, _) = binned(&lay.flat, 1, (h, w), bin)?;
    ex.new_dataset::<u16>()
        .shape(h5_dims([lay.flat.len(), bh, bw]))
        .create("data_white")
        .and_then(|d| d.write_raw(&white))
        .map_err(h5)?;
    ex.new_dataset::<f32>()
        .shape(h5_dims([lay.theta_white.len()]))
        .create("theta_white")
        .and_then(|d| d.write_raw(&lay.theta_white))
        .map_err(h5)?;
    ex.new_dataset::<u16>()
        .shape(h5_dims([1, bh, bw]))
        .create("data_dark")
        .and_then(|d| d.write_raw(&vec![0u16; bh * bw]))
        .map_err(h5)?;
    ex.new_dataset::<f32>()
        .shape(h5_dims([n]))
        .create("theta")
        .and_then(|d| d.write_raw(&lay.theta))
        .map_err(h5)?;
    let lp = file.create_group("tomo_pal").map_err(h5)?;
    lp.set_attr_numeric("binning", &(bin as u32)).map_err(h5)?;
    lp.set_attr_numeric("frames_per_angle", &(per as u32))
        .map_err(h5)?;
    lp.set_attr_string("source", &lay.scan.raw).map_err(h5)?;
    lp.set_attr_string("kind", lay.scan.kind.as_str())
        .map_err(h5)?;
    for (name, value) in [
        ("energy_ev", lay.scan.energy_ev),
        ("exptime_s", lay.scan.exptime_s),
        ("speed_dps", lay.scan.speed_dps),
    ] {
        if let Some(v) = value {
            lp.set_attr_numeric(name, &v).map_err(h5)?;
        }
    }
    lp.set_attr_numeric("angles_measured", &u8::from(lay.scan.angles_measured))
        .map_err(h5)?;
    file.close().map_err(h5)?;
    if !progress(total, total) {
        return Err(Error::Aborted);
    }
    Ok(saturated)
}

/// Each `per` frames averaged and binned into one, back to back, and the
/// frames' pixels at 65535 before that.
fn binned(
    frames: &[Frame],
    per: usize,
    (h, w): (usize, usize),
    bin: usize,
) -> Result<(Vec<u16>, u64), Error> {
    let px = read_frames(frames, (h, w))?;
    let binned: Vec<_> = px
        .par_chunks(per)
        .map(|group| {
            let sat = group.iter().flatten().filter(|&&v| v == u16::MAX).count() as u64;
            (bin_mean(group, h, w, bin), sat)
        })
        .collect();
    let mut slab = Vec::with_capacity(binned.len() * (h / bin) * (w / bin));
    let mut sat = 0;
    for (f, s) in binned {
        slab.extend_from_slice(&f);
        sat += s;
    }
    Ok((slab, sat))
}

/// The frames' pixels, refused unless each is `h`×`w`: TIFFs decoded in
/// parallel, and runs of up to [`H5_PIECE`] consecutive frames of one h5 read
/// in parallel, each at once (its frames lie in order in the file).
fn read_frames(frames: &[Frame], (h, w): (usize, usize)) -> Result<Vec<Vec<u16>>, Error> {
    // `b` is the frame after `a` in one h5.
    let next = |a: &Frame, b: &Frame| match (a, b) {
        (Frame::H5(p, i), Frame::H5(q, j)) => p == q && *j == i + 1,
        _ => false,
    };
    let mut runs = Vec::new();
    let mut start = 0;
    for i in 1..=frames.len() {
        if i == frames.len() || !next(&frames[i - 1], &frames[i]) || i - start == H5_PIECE {
            runs.push(&frames[start..i]);
            start = i;
        }
    }
    let read = runs
        .par_iter()
        .map(|run| match &run[0] {
            Frame::Tiff(p) => {
                let (fh, fw, px) = read_frame(p)?;
                if (fh, fw) != (h, w) {
                    return Err(Error::Format(
                        p.clone(),
                        format!("{fh}x{fw}, not {h}x{w} as the first projection"),
                    ));
                }
                Ok(vec![px])
            }
            Frame::H5(p, i0) => {
                let px = h5::read(p, *i0, run.len(), (h, w))?;
                Ok(px.chunks_exact(h * w).map(<[u16]>::to_vec).collect())
            }
        })
        .collect::<Result<Vec<_>, Error>>()?;
    Ok(read.into_iter().flatten().collect())
}

/// A 16-bit greyscale TIFF: (rows, columns, pixels).
fn read_frame(path: &Path) -> Result<(usize, usize, Vec<u16>), Error> {
    let tiff = |e| Error::Tiff(path.to_owned(), e);
    let f = File::open(path).map_err(|e| Error::Io(path.to_owned(), e))?;
    let mut dec = Decoder::new(BufReader::new(f)).map_err(tiff)?;
    let (w, h) = dec.dimensions().map_err(tiff)?;
    match dec.colortype().map_err(tiff)? {
        ColorType::Gray(16) => {}
        c => {
            return Err(Error::Format(
                path.to_owned(),
                format!("{c:?}, not 16-bit greyscale"),
            ))
        }
    }
    match dec.read_image().map_err(tiff)? {
        DecodingResult::U16(px) => Ok((h as usize, w as usize, px)),
        _ => Err(Error::Format(path.to_owned(), "not u16 samples".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::tempdir;
    use super::*;
    use std::fs;
    use tiff::encoder::{colortype::Gray16, TiffEncoder};

    fn tif(path: &Path, h: usize, w: usize, px: impl Fn(usize) -> u16) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let data: Vec<u16> = (0..h * w).map(px).collect();
        TiffEncoder::new(File::create(path).unwrap())
            .unwrap()
            .write_image::<Gray16>(w as u32, h as u32, &data)
            .unwrap();
    }

    /// A 4-frame 360 deg fly scan of 5x4 frames; frame i pixel j is 10·i + j,
    /// frame 3 pixel 0 is saturated; one flat of 7s.
    fn fly(root: &Path) {
        let d = root.join("fly/F_00001");
        fs::create_dir_all(&d).unwrap();
        fs::write(
            d.join("metadata.txt"),
            r#"{"exptime": 0.5, "numprj": 4, "scan_speed": 180.0, "current_energy": 8332.9}"#,
        )
        .unwrap();
        for i in 0..4 {
            tif(&d.join(format!("TOMO_{i:05}.tif")), 5, 4, |j| {
                if i == 3 && j == 0 {
                    u16::MAX
                } else {
                    (10 * i + j) as u16
                }
            });
        }
        tif(&d.join("FF_00000.tif"), 5, 4, |_| 7);
    }

    fn read<T: rust_hdf5::H5Type>(f: &H5File, name: &str) -> (Vec<u64>, Vec<T>) {
        let d = f.dataset(name).unwrap();
        (d.shape().unwrap(), d.read_raw().unwrap())
    }

    fn attr<T: rust_hdf5::H5Type>(g: &rust_hdf5::H5Group, name: &str) -> T {
        g.attr(name).unwrap().read_numeric().unwrap()
    }

    #[test]
    fn import_writes_dxchange_and_the_provenance_attrs() {
        let tmp = tempdir();
        let (root, work) = (tmp.join("raw"), tmp.join("work"));
        fly(&root);
        fs::create_dir_all(&work).unwrap();
        let out = work.join("f.h5");
        let mut seen = Vec::new();
        let r = import(&root, "fly/F_00001", &out, 2, &mut |d, t| {
            seen.push((d, t));
            true
        })
        .unwrap();
        assert_eq!((r.shape, r.saturated, r.bin), ([4, 2, 2], 1, 2));
        assert_eq!(r.saturated_frac, 1.0 / 80.0);
        assert_eq!(seen, [(4, 5), (5, 5)]);

        let f = H5File::open(&out).unwrap();
        let (shape, data) = read::<u16>(&f, "exchange/data");
        assert_eq!(shape, [4, 2, 2]);
        // Frame 0 rows 0-1 cols 0-1: (0+1+4+5)/4 = 2.5 -> 2; row 4 is cropped.
        assert_eq!(&data[..4], [2, 4, 10, 12]);
        // Frame 3 block 0: (65535+31+34+35)/4 = 16408.75 -> 16409.
        assert_eq!(data[12], 16409);
        assert_eq!(
            read::<u16>(&f, "exchange/data_white"),
            (vec![1, 2, 2], vec![7; 4])
        );
        assert_eq!(read::<f32>(&f, "exchange/theta_white").1, [0.0]);
        assert_eq!(
            read::<u16>(&f, "exchange/data_dark"),
            (vec![1, 2, 2], vec![0; 4])
        );
        assert_eq!(
            read::<f32>(&f, "exchange/theta").1,
            [0.0, 90.0, 180.0, 270.0]
        );
        let lp = f.root_group().group("tomo_pal").unwrap();
        assert_eq!(lp.attr_string("source").unwrap(), "fly/F_00001");
        assert_eq!(lp.attr_string("kind").unwrap(), "fly");
        let mut names = lp.attr_names().unwrap();
        names.sort();
        assert_eq!(
            names,
            [
                "angles_measured",
                "binning",
                "energy_ev",
                "exptime_s",
                "frames_per_angle",
                "kind",
                "source",
                "speed_dps"
            ]
        );
        assert_eq!(attr::<f64>(&lp, "exptime_s"), 0.5);
        assert_eq!(attr::<f64>(&lp, "speed_dps"), 180.0);
        assert_eq!(attr::<u32>(&lp, "binning"), 2);
        assert_eq!(attr::<f64>(&lp, "energy_ev"), 8332.9);
        assert_eq!(attr::<u32>(&lp, "frames_per_angle"), 1);
        assert_eq!(attr::<u8>(&lp, "angles_measured"), 0);
    }

    #[test]
    fn a_fly_scan_takes_the_turn_position_dat_recorded() {
        let tmp = tempdir();
        let (root, work) = (tmp.join("raw"), tmp.join("work"));
        fly(&root);
        // Read as each frame ends, a little more than a quarter turn apart.
        fs::write(
            root.join("fly/F_00001/position.dat"),
            "SampleRotation, InterferometerX\n90.5 0\n181.0 0\n271.5 0\n362.0 0\n",
        )
        .unwrap();
        fs::create_dir_all(&work).unwrap();
        let out = work.join("f.h5");
        import(&root, "fly/F_00001", &out, 2, &mut |_, _| true).unwrap();
        let f = H5File::open(&out).unwrap();
        assert_eq!(
            read::<f32>(&f, "exchange/theta").1,
            [0.0, 90.5, 181.0, 271.5]
        );
        let lp = f.root_group().group("tomo_pal").unwrap();
        assert_eq!(attr::<u8>(&lp, "angles_measured"), 1);
    }

    /// A 360 deg step scan of 3 angles at 2 frames each, 2x2 frames: frame i
    /// is all 10·i, frame 3 pixel 0 saturated; flats 7 and 9.
    fn step(root: &Path) {
        let dir = root.join("S_N3_proj");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            root.join("S_N3.dat"),
            "# StartAngle : 0\tStopAngle : 360\tStepAngle : 120\n\
             0.0\t1\n0.002\t1\n120.0\t1\n120.0\t1\n240.0\t1\n240.004\t1\n0\t1\n0\t1\n",
        )
        .unwrap();
        for i in 0..6 {
            tif(&dir.join(format!("S_N3_{:04}.tif", i + 1)), 2, 2, |j| {
                if i == 3 && j == 0 {
                    u16::MAX
                } else {
                    10 * i as u16
                }
            });
        }
        tif(&dir.join("S_N3_ff_0001.tif"), 2, 2, |_| 7);
        tif(&dir.join("S_N3_ff_0002.tif"), 2, 2, |_| 9);
    }

    #[test]
    fn import_averages_the_frames_at_each_angle() {
        let tmp = tempdir();
        let (root, work) = (tmp.join("raw"), tmp.join("work"));
        step(&root);
        fs::create_dir_all(&work).unwrap();
        let out = work.join("s.h5");
        let mut seen = Vec::new();
        let r = import(&root, "S_N3_proj", &out, 1, &mut |d, t| {
            seen.push((d, t));
            true
        })
        .unwrap();
        assert_eq!((r.shape, r.saturated, r.scan.n), ([3, 2, 2], 1, 3));
        assert_eq!(r.saturated_frac, 1.0 / 24.0);
        assert_eq!(seen, [(6, 8), (8, 8)]);

        let f = H5File::open(&out).unwrap();
        // (0+10)/2, (20+30)/2 with (20+65535)/2 = 32777.5 → 32778, (40+50)/2.
        assert_eq!(
            read::<u16>(&f, "exchange/data"),
            (
                vec![3, 2, 2],
                vec![5, 5, 5, 5, 32778, 25, 25, 25, 45, 45, 45, 45]
            )
        );
        assert_eq!(
            read::<u16>(&f, "exchange/data_white"),
            (vec![2, 2, 2], [vec![7; 4], vec![9; 4]].concat())
        );
        assert_eq!(read::<f32>(&f, "exchange/theta").1, [0.001, 120.0, 240.002]);
        assert_eq!(read::<f32>(&f, "exchange/theta_white").1, [0.001; 2]);
        let lp = f.root_group().group("tomo_pal").unwrap();
        assert_eq!(attr::<u32>(&lp, "frames_per_angle"), 2);
    }

    #[test]
    fn an_abort_or_a_bad_frame_is_an_error() {
        let tmp = tempdir();
        let (root, work) = (tmp.join("raw"), tmp.join("work"));
        fly(&root);
        fs::create_dir_all(&work).unwrap();
        let out = work.join("f.h5");
        let e = import(&root, "fly/F_00001", &out, 1, &mut |_, _| false)
            .err()
            .unwrap();
        assert!(matches!(e, Error::Aborted));
        tif(&root.join("fly/F_00001/TOMO_00002.tif"), 4, 4, |_| 0);
        let e = import(&root, "fly/F_00001", &out, 1, &mut |_, _| true)
            .err()
            .unwrap();
        assert!(
            e.to_string()
                .ends_with("4x4, not 5x4 as the first projection"),
            "{e}"
        );
    }

    /// A camera h5 of `n` 5x4 frames at `entry/data/data`, one frame a chunk
    /// and growable as the camera writes them; frame i pixel j is `px(i, j)`.
    fn cam(path: &Path, n: usize, px: impl Fn(usize, usize) -> u16) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let f = H5File::create(path).unwrap();
        let data: Vec<u16> = (0..n * 20).map(|k| px(k / 20, k % 20)).collect();
        f.create_group("entry")
            .and_then(|g| g.create_group("data"))
            .and_then(|g| {
                g.new_dataset::<u16>()
                    .shape([n as u64, 5, 4])
                    .chunk(&[1, 5, 4])
                    .max_shape(&[None, Some(5), Some(4)])
                    .create("data")
            })
            .and_then(|d| d.write_raw(&data))
            .unwrap();
        f.close().unwrap();
    }

    const DB_META: &str = r#"{"exptime": 0.5, "numprj": 4, "scan_speed": 180.0,
        "current_energy": 8332.9, "start_angle": -1.0, "from_db": ["b.h5", "t.h5", "a.h5"]}"#;

    fn proj(i: usize, j: usize) -> u16 {
        if i == 3 && j == 0 {
            u16::MAX
        } else {
            (10 * i + j) as u16
        }
    }

    fn flat(base: usize) -> impl Fn(usize, usize) -> u16 {
        move |i, j| (base + 20 * i + j) as u16
    }

    /// One 4-frame 360 deg fly scan twice under `root`: as the camera keeps
    /// it (`cam/F_00001`: projections, 2 flats before of 100s and 2 after of
    /// 200s in h5, metadata_from_db.txt, a cut take the organiser left) and
    /// as h5_to_tif.py copies it (`tif/F_00001`).
    fn fly_both(root: &Path) {
        let c = root.join("cam/F_00001");
        cam(&c.join("TOMO__t_000000.h5"), 4, proj);
        cam(&c.join("FF_bff__b_000000.h5"), 2, flat(100));
        cam(&c.join("FF_aff__a_000000.h5"), 2, flat(200));
        fs::write(c.join("unused__10fr__u_000000.h5"), "cut").unwrap();
        fs::write(c.join("metadata_from_db.txt"), DB_META).unwrap();
        let t = root.join("tif/F_00001");
        for i in 0..4 {
            tif(&t.join(format!("TOMO_{i:05}.tif")), 5, 4, |j| proj(i, j));
        }
        for (role, base) in [("FF_bff", 100), ("FF_aff", 200)] {
            for i in 0..2 {
                tif(&t.join(format!("{role}_{i:05}.tif")), 5, 4, |j| {
                    flat(base)(i, j)
                });
            }
        }
        fs::write(t.join("metadata.txt"), DB_META).unwrap();
    }

    #[test]
    fn a_camera_h5_folder_imports_as_its_tiff_copy() {
        let tmp = tempdir();
        let (root, work) = (tmp.join("raw"), tmp.join("work"));
        fly_both(&root);
        fs::create_dir_all(&work).unwrap();
        let d = super::super::discover(&root).unwrap();
        let listed: Vec<_> = d
            .scans
            .iter()
            .map(|s| (s.raw.as_str(), s.tag.as_str(), s.n, s.n_flat, s.energy_ev))
            .collect();
        assert_eq!(
            listed,
            [
                ("cam/F_00001", "f360_N4_180dps", 4, 4, Some(8332.9)),
                ("tif/F_00001", "f360_N4_180dps", 4, 4, Some(8332.9)),
            ]
        );
        assert!(d.skipped.is_empty(), "{:?}", d.skipped);
        for bin in [1, 2] {
            let mut got = Vec::new();
            for raw in ["cam/F_00001", "tif/F_00001"] {
                let out = work.join(format!("{}_{bin}.h5", &raw[..3]));
                let mut seen = Vec::new();
                let r = import(&root, raw, &out, bin, &mut |d, t| {
                    seen.push((d, t));
                    true
                })
                .unwrap();
                let f = H5File::open(&out).unwrap();
                got.push((
                    (r.shape, r.saturated, seen),
                    read::<u16>(&f, "exchange/data"),
                    read::<u16>(&f, "exchange/data_white"),
                    read::<f32>(&f, "exchange/theta"),
                    read::<f32>(&f, "exchange/theta_white"),
                ));
            }
            assert_eq!(got[0], got[1], "bin {bin}");
        }
        let f = H5File::open(work.join("cam_1.h5")).unwrap();
        // Frame 3 pixel 0 is the saturated one.
        assert_eq!(read::<u16>(&f, "exchange/data").1[60..62], [u16::MAX, 31]);
        // The flats before the scan (100s), then those after it.
        let (shape, white) = read::<u16>(&f, "exchange/data_white");
        assert_eq!(shape, [4, 5, 4]);
        assert_eq!(
            [white[0], white[20], white[40], white[60]],
            [100, 120, 200, 220]
        );
        // FF_bff at the first angle, FF_aff a step past the last.
        assert_eq!(
            read::<f32>(&f, "exchange/theta_white").1,
            [0.0, 0.0, 360.0, 360.0]
        );
        // From the scan setup, not start_angle.
        assert_eq!(
            read::<f32>(&f, "exchange/theta").1,
            [0.0, 90.0, 180.0, 270.0]
        );
    }

    #[test]
    fn frames_split_over_files_follow_in_name_order() {
        let tmp = tempdir();
        let (root, work) = (tmp.join("raw"), tmp.join("work"));
        let c = root.join("F_00001");
        cam(&c.join("TOMO__t_000000.h5"), 3, proj);
        cam(&c.join("TOMO__t_000001.h5"), 1, |i, j| proj(i + 3, j));
        cam(&c.join("FF_bff__b_000000.h5"), 1, flat(100));
        fs::write(c.join("metadata_from_db.txt"), DB_META).unwrap();
        fs::create_dir_all(&work).unwrap();
        let l = open(&root, "F_00001").unwrap();
        let (a, b) = (c.join("TOMO__t_000000.h5"), c.join("TOMO__t_000001.h5"));
        assert_eq!(
            l.proj,
            [
                Frame::H5(a.clone(), 0),
                Frame::H5(a.clone(), 1),
                Frame::H5(a, 2),
                Frame::H5(b, 0)
            ]
        );
        assert_eq!(l.flat, [Frame::H5(c.join("FF_bff__b_000000.h5"), 0)]);

        // A run longer than a piece is read in pieces, in order.
        let long = tmp.join("long.h5");
        cam(&long, 2 * H5_PIECE + 2, |i, j| proj(i % 4, j) ^ i as u16);
        let mut frames: Vec<_> = (1..2 * H5_PIECE + 2)
            .map(|i| Frame::H5(long.clone(), i))
            .collect();
        frames.push(Frame::H5(c.join("TOMO__t_000001.h5"), 0));
        let want: Vec<Vec<u16>> = (1..2 * H5_PIECE + 2)
            .map(|i| (0..20).map(|k| proj(i % 4, k) ^ i as u16).collect())
            .chain([(0..20).map(|k| proj(3, k)).collect()])
            .collect();
        assert_eq!(read_frames(&frames, (5, 4)).unwrap(), want);

        let out = work.join("f.h5");
        import(&root, "F_00001", &out, 1, &mut |_, _| true).unwrap();
        let want: Vec<u16> = (0..80).map(|k| proj(k / 20, k % 20)).collect();
        assert_eq!(
            read::<u16>(&H5File::open(&out).unwrap(), "exchange/data").1,
            want
        );
    }

    #[test]
    fn a_camera_folder_short_of_frames_or_not_u16_is_skipped_or_refused() {
        let tmp = tempdir();
        let (root, work) = (tmp.join("raw"), tmp.join("work"));
        fly_both(&root);
        fs::remove_dir_all(root.join("tif")).unwrap();
        fs::create_dir_all(&work).unwrap();
        // The camera dropped a projection.
        let g = root.join("cam/G_00001");
        cam(&g.join("TOMO__t_000000.h5"), 3, proj);
        fs::write(g.join("metadata_from_db.txt"), DB_META).unwrap();
        // Float frames.
        let x = root.join("cam/X_00001");
        fs::create_dir_all(&x).unwrap();
        let f = H5File::create(x.join("TOMO__t_000000.h5")).unwrap();
        f.create_group("entry")
            .and_then(|g| g.create_group("data"))
            .and_then(|g| g.new_dataset::<f32>().shape([4, 5, 4]).create("data"))
            .and_then(|d| d.write_raw(&[0f32; 80]))
            .unwrap();
        f.close().unwrap();
        fs::write(x.join("metadata_from_db.txt"), DB_META).unwrap();
        let d = super::super::discover(&root).unwrap();
        assert_eq!(d.scans.len(), 1);
        let why: Vec<_> = d
            .skipped
            .iter()
            .map(|(r, w)| (r.as_str(), w.as_str()))
            .collect();
        assert_eq!(why.len(), 2, "{why:?}");
        assert_eq!(why[0].0, "cam/G_00001");
        assert!(
            why[0]
                .1
                .ends_with("3 frames in TOMO_*.h5, metadata numprj 4"),
            "{}",
            why[0].1
        );
        assert_eq!(why[1].0, "cam/X_00001");
        assert!(why[1].1.contains("not 16-bit unsigned"), "{}", why[1].1);
        // Flats of another size than the projections.
        let c = root.join("cam/F_00001");
        let f = H5File::create(c.join("FF_aff__a_000000.h5")).unwrap();
        f.create_group("entry")
            .and_then(|g| g.create_group("data"))
            .and_then(|g| g.new_dataset::<u16>().shape([2, 4, 4]).create("data"))
            .and_then(|d| d.write_raw(&[0u16; 32]))
            .unwrap();
        f.close().unwrap();
        let e = import(&root, "cam/F_00001", &work.join("f.h5"), 1, &mut |_, _| {
            true
        })
        .err()
        .unwrap();
        assert!(
            e.to_string()
                .ends_with("4x4, not 5x4 as the first projection"),
            "{e}"
        );
    }

    #[test]
    fn a_scan_without_flats_is_skipped_and_refused_before_a_frame_is_read() {
        let tmp = tempdir();
        let (root, work) = (tmp.join("raw"), tmp.join("work"));
        fly(&root);
        step(&root);
        fs::remove_file(root.join("fly/F_00001/FF_00000.tif")).unwrap();
        for f in ["S_N3_ff_0001.tif", "S_N3_ff_0002.tif"] {
            fs::remove_file(root.join("S_N3_proj").join(f)).unwrap();
        }
        fs::create_dir_all(&work).unwrap();
        let why = "no flat frames to correct the projections with";
        let d = super::super::discover(&root).unwrap();
        assert!(d.scans.is_empty(), "{:?}", d.scans);
        let skipped: Vec<_> = d
            .skipped
            .iter()
            .map(|(r, w)| (r.as_str(), w.ends_with(why)))
            .collect();
        assert_eq!(skipped, [("S_N3_proj", true), ("fly/F_00001", true)]);
        for raw in ["S_N3_proj", "fly/F_00001"] {
            let out = work.join("x.h5");
            let mut read = 0;
            let e = import(&root, raw, &out, 1, &mut |_, _| {
                read += 1;
                true
            })
            .err()
            .unwrap();
            assert!(e.to_string().ends_with(why), "{e}");
            assert_eq!((read, out.exists()), (0, false));
        }
    }

    #[cfg(unix)]
    #[test]
    fn import_refuses_an_output_in_raw_data_a_link_leads_out_of_the_root_to() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir();
        let (root, away, lone) = (tmp.join("raw"), tmp.join("away"), tmp.join("lone"));
        fly(&away);
        step(&away.join("step"));
        fly(&lone);
        step(&lone);
        fs::create_dir_all(&root).unwrap();
        symlink(&away, root.join("disk2")).unwrap();
        // Skipped: links straight to a scan folder, whatever their names.
        symlink(lone.join("fly/F_00001"), root.join("Latest")).unwrap();
        symlink(lone.join("S_N3_proj"), root.join("Last")).unwrap();
        symlink(lone.join("S_N3_proj"), root.join("Late_proj")).unwrap();
        let d = super::super::discover(&root).unwrap();
        let skipped: Vec<_> = d.skipped.iter().map(|(raw, _)| raw.as_str()).collect();
        assert_eq!(skipped, ["Last", "Late_proj", "Latest"]);
        let (fly, step) = ("disk2/fly/F_00001", "disk2/step/S_N3_proj");
        let dats = [away.join("step/S_N3.dat"), lone.join("S_N3.dat")];
        let read_dats = || -> Vec<_> { dats.iter().map(|d| fs::read(d).unwrap()).collect() };
        let was = read_dats();
        for (raw, out) in [
            (fly, away.join("fly/F_00001/x.h5")),
            (fly, away.join("step/S_N3_proj/x.h5")),
            (fly, lone.join("fly/F_00001/x.h5")),
            (step, dats[0].clone()),
            (step, away.join("step/x.h5")),
            (step, dats[1].clone()),
            (fly, lone.join("x.h5")),
            (fly, lone.join("S_N3_proj/x.h5")),
        ] {
            let e = import(&root, raw, &out, 2, &mut |_, _| true).err().unwrap();
            assert!(matches!(e, Error::Refused(_)), "{out:?}: {e}");
            assert!(dats.contains(&out) || !out.exists(), "{out:?}");
        }
        assert_eq!(read_dats(), was);
        // A work directory on the disk the link leads to, a folder holding a
        // scan folder, a folder in the one holding a .dat.
        fs::create_dir_all(away.join("work")).unwrap();
        fs::create_dir_all(away.join("step/work")).unwrap();
        for (raw, out) in [
            (fly, away.join("work/x.h5")),
            (fly, away.join("fly/x.h5")),
            (step, away.join("step/work/x.h5")),
        ] {
            import(&root, raw, &out, 1, &mut |_, _| true).unwrap();
            assert!(out.exists());
        }
    }

    /// On a linked disk: a step scan whose frames were moved away and linked
    /// back, and one whose `.dat` links to a file elsewhere.
    #[cfg(unix)]
    #[test]
    fn import_refuses_a_dat_beside_a_link_or_the_file_a_dat_links_to() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir();
        let (root, away) = (tmp.join("raw"), tmp.join("away"));
        let (big, store) = (tmp.join("big"), tmp.join("store"));
        fly(&away);
        step(&away.join("s"));
        step(&away.join("t"));
        fs::create_dir_all(&big).unwrap();
        fs::create_dir_all(&store).unwrap();
        fs::create_dir_all(&root).unwrap();
        fs::rename(away.join("s/S_N3_proj"), big.join("S_N3_proj")).unwrap();
        symlink(big.join("S_N3_proj"), away.join("s/S_N3_proj")).unwrap();
        fs::rename(away.join("t/S_N3.dat"), store.join("S_N3.dat")).unwrap();
        symlink(store.join("S_N3.dat"), away.join("t/S_N3.dat")).unwrap();
        symlink(&away, root.join("disk2")).unwrap();
        let d = super::super::discover(&root).unwrap();
        let scans: Vec<_> = d.scans.iter().map(|s| s.raw.as_str()).collect();
        assert_eq!(scans, ["disk2/fly/F_00001", "disk2/t/S_N3_proj"]);
        let skipped: Vec<_> = d.skipped.iter().map(|(raw, _)| raw.as_str()).collect();
        assert_eq!(skipped, ["disk2/s/S_N3_proj"]);
        let fly = "disk2/fly/F_00001";
        let dats = [away.join("s/S_N3.dat"), store.join("S_N3.dat")];
        let read_dats = || -> Vec<_> { dats.iter().map(|d| fs::read(d).unwrap()).collect() };
        let was = read_dats();
        // scan.import writes a scratch name beside `out` and renames it.
        for out in [
            away.join("s/x.h5"),
            dats[0].clone(),
            big.join("S_N3_proj/x.h5"),
            away.join("t/x.h5"),
            dats[1].clone(),
            store.join(".S_N3.1.part.dat"),
        ] {
            let e = import(&root, fly, &out, 1, &mut |_, _| true).err().unwrap();
            assert!(matches!(e, Error::Refused(_)), "{out:?}: {e}");
            assert!(dats.contains(&out) || !out.exists(), "{out:?}");
        }
        assert_eq!(read_dats(), was);
        let out = tmp.join("x.h5");
        import(&root, fly, &out, 1, &mut |_, _| true).unwrap();
        assert!(out.exists());
    }

    /// A link in the root to a link beside a `.dat`, to frames moved away.
    #[cfg(unix)]
    #[test]
    fn a_link_through_a_link_beside_a_dat_is_a_scan_and_its_folders_raw_data() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir();
        let (root, data, big) = (tmp.join("raw"), tmp.join("data"), tmp.join("big"));
        fly(&root);
        step(&data.join("s"));
        fs::create_dir_all(&big).unwrap();
        fs::rename(data.join("s/S_N3_proj"), big.join("S_N3_proj")).unwrap();
        symlink(big.join("S_N3_proj"), data.join("s/S_N3_proj")).unwrap();
        symlink(data.join("s/S_N3_proj"), root.join("latest")).unwrap();
        let d = super::super::discover(&root).unwrap();
        let scans: Vec<_> = d.scans.iter().map(|s| s.raw.as_str()).collect();
        assert_eq!(scans, ["fly/F_00001"]);
        assert_eq!(d.skipped, [("latest".into(), super::super::TO_SCAN.into())]);
        for out in [big.join("S_N3_proj/x.h5"), data.join("s/x.h5")] {
            let e = import(&root, "fly/F_00001", &out, 1, &mut |_, _| true);
            assert!(matches!(e, Err(Error::Refused(_))), "{out:?}");
            assert!(!out.exists());
        }
    }

    /// On a linked disk: a scan in a folder that cannot be listed, and one
    /// in a folder named in EUC-KR, as Windows may write Korean.
    #[cfg(unix)]
    #[test]
    fn import_refuses_an_output_in_a_folder_the_walk_cannot_read_or_name() {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::symlink;
        let tmp = tempdir();
        let (root, away) = (tmp.join("raw"), tmp.join("away"));
        let korean = away.join(std::ffi::OsStr::from_bytes(b"\xc7\xd1"));
        fly(&away);
        fly(&away.join("shut"));
        fly(&korean);
        fs::create_dir_all(&root).unwrap();
        symlink(&away, root.join("disk2")).unwrap();
        let _shut = super::super::tests::Shut::new(vec![(away.join("shut"), 0o300)]);
        // Root reads it all the same.
        let shut_out = fs::read_dir(away.join("shut")).is_err();
        let d = super::super::discover(&root).unwrap();
        let skipped: Vec<_> = d.skipped.iter().map(|(raw, _)| raw.as_str()).collect();
        let mut want = vec!["disk2/shut", "disk2/\u{fffd}\u{fffd}"];
        want.retain(|raw| shut_out || !raw.ends_with("shut"));
        assert_eq!(skipped, want);
        let mut outs = vec![
            korean.join("x.h5"),
            korean.join("fly/F_00001/x.h5"),
            away.join("shut/fly/F_00001/x.h5"),
        ];
        if shut_out {
            outs.push(away.join("shut/x.h5"));
        }
        for out in outs {
            let e = import(&root, "disk2/fly/F_00001", &out, 1, &mut |_, _| true);
            assert!(matches!(e, Err(Error::Refused(_))), "{out:?}");
            assert!(!out.exists());
        }
        let out = away.join("x.h5");
        import(&root, "disk2/fly/F_00001", &out, 1, &mut |_, _| true).unwrap();
        assert!(out.exists());
    }

    #[test]
    fn import_refuses_an_output_under_the_raw_root_and_bin_zero() {
        let tmp = tempdir();
        let root = tmp.join("raw");
        fly(&root);
        let under = root.join("fly/x.h5");
        for (out, bin) in [(&under, 2), (&tmp.join("x.h5"), 0), (&tmp.join("x.h5"), 6)] {
            let e = import(&root, "fly/F_00001", out, bin, &mut |_, _| true)
                .err()
                .unwrap();
            assert!(matches!(e, Error::Refused(_)), "{e}");
        }
        assert!(!under.exists());
    }
}
