//! A few −log projections, prepped as the align stack preps all of them.
//!
//! [`PreppedStack::load`](tomoxide::align::PreppedStack::load) reads and preps
//! the whole stack; a frame viewer, the drift check and the ring mean need a
//! handful of frames, so these read only those and run the same
//! `normalize_dataset` on them, on the CPU.

use std::path::Path;

use ndarray::{Array2, Array3, Axis};
use tomoxide::io::{open_dxchange, read_dxchange_fields, read_h5_frame};
use tomoxide::{CpuBackend, Dataset, Error, Layout, Result, Tomo};

fn shaped(dim: (usize, usize, usize), v: Vec<f32>) -> Result<Array3<f32>> {
    Array3::from_shape_vec(dim, v).map_err(|e| Error::ShapeMismatch {
        expected: format!("{dim:?}"),
        found: e.to_string(),
    })
}

/// Projections `indices` of the DXchange file at `path`, flat/dark corrected
/// and −log, `[indices.len(), nz, nx]`.
pub fn frames(path: &Path, indices: &[usize]) -> Result<Array3<f32>> {
    let p = path.to_string_lossy();
    let (nproj, nz, nx, ..) = open_dxchange(&p)?.read_sizes()?;
    if let Some(i) = indices.iter().find(|&&i| i >= nproj) {
        return Err(Error::InvalidParam(format!(
            "projection {i}: {p} has {nproj}"
        )));
    }
    let mut data = Vec::with_capacity(indices.len() * nz * nx);
    for &i in indices {
        data.extend(read_h5_frame(&p, "/exchange/data", i)?.2);
    }
    let mut aux = read_dxchange_fields(&p)?;
    // Each frame keeps the weight of its place in the whole scan.
    if let Some(after) = aux.flat.as_mut().and_then(|f| f.after.as_mut()) {
        after.weight = indices.iter().map(|&i| after.weight[i]).collect();
    }
    let mut ds = Dataset {
        data: Tomo::new(shaped((indices.len(), nz, nx), data)?, Layout::Projection),
        flat: aux.flat,
        dark: aux.dark,
        theta: Vec::new(),
    };
    tomoxide::prep::normalize_dataset(&mut ds, &CpuBackend)?;
    // Prep keeps the caller's layout.
    Ok(ds.data.array)
}

/// The flat field of a scan: projection `p`'s is `flat + weight[p]·drift`.
pub struct FlatField {
    pub dark: Array2<f32>,
    pub flat: Array2<f32>,
    /// Zero when the flats are one set.
    pub drift: Array2<f32>,
    pub weight: Vec<f32>,
}

/// The flat field of the DXchange file at `path`.
pub fn flat_field(path: &Path) -> Result<FlatField> {
    let p = path.to_string_lossy();
    let (nproj, nz, nx, ..) = open_dxchange(&p)?.read_sizes()?;
    let aux = read_dxchange_fields(&p)?;
    let missing = |what: &str| Error::InvalidParam(format!("{p} has no {what} frames"));
    let mean = |a: &Array3<f32>, what: &str| a.mean_axis(Axis(0)).ok_or_else(|| missing(what));
    let frames = aux.flat.ok_or_else(|| missing("flat"))?;
    let dark = mean(&aux.dark.ok_or_else(|| missing("dark"))?.array, "dark")?;
    let flat = mean(&frames.array, "flat")?;
    let (drift, weight) = match frames.after {
        Some(after) => (mean(&after.array, "flat")? - &flat, after.weight),
        None => (Array2::zeros((nz, nx)), vec![0.0; nproj]),
    };
    Ok(FlatField {
        dark,
        flat,
        drift,
        weight,
    })
}

/// The mean of every `step`th prepped projection, tomoxide's
/// `mean_projection` read from the file.
pub fn mean_projection(path: &Path, step: usize) -> Result<Array2<f32>> {
    if step == 0 {
        return Err(Error::InvalidParam(
            "mean_projection: step must be ≥1".into(),
        ));
    }
    let nproj = open_dxchange(&path.to_string_lossy())?.read_sizes()?.0;
    let indices: Vec<usize> = (0..nproj).step_by(step).collect();
    let tomo = Tomo::new(frames(path, &indices)?, Layout::Projection);
    tomoxide::recon::center::mean_projection(&tomo, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_hdf5::H5File;
    use tomoxide::align::PreppedStack;

    /// 5 projections of 3x4 with 2 flats, at angles `theta_white` if any,
    /// and a nonzero dark.
    fn dxchange(name: &str, theta_white: &[f32]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("tomo-pal-{name}-{}.h5", std::process::id()));
        let file = H5File::create(&path).unwrap();
        let ex = file.create_group("exchange").unwrap();
        let put = |name: &str, n: usize, px: &dyn Fn(usize) -> u16| {
            let v: Vec<u16> = (0..n * 12).map(px).collect();
            ex.new_dataset::<u16>()
                .shape([n as u64, 3, 4])
                .create(name)
                .and_then(|d| d.write_raw(&v))
                .unwrap();
        };
        put("data", 5, &|j| 200 + (j * 37 % 101) as u16);
        put("data_white", 2, &|j| 900 + (j % 7) as u16);
        put("data_dark", 1, &|j| 10 + (j % 3) as u16);
        ex.new_dataset::<f32>()
            .shape([5])
            .create("theta")
            .and_then(|d| d.write_raw(&[0.0f32, 72.0, 144.0, 216.0, 288.0]))
            .unwrap();
        if !theta_white.is_empty() {
            ex.new_dataset::<f32>()
                .shape([theta_white.len() as u64])
                .create("theta_white")
                .and_then(|d| d.write_raw(theta_white))
                .unwrap();
        }
        file.close().unwrap();
        path
    }

    #[test]
    fn frames_equal_the_loaded_stack() {
        let path = dxchange("frames", &[]);
        let stack = PreppedStack::load(&CpuBackend, &path).unwrap();
        let all = &stack.data().array;
        let got = frames(&path, &[3, 0]).unwrap();
        assert_eq!(got.index_axis(Axis(0), 0), all.index_axis(Axis(0), 3));
        assert_eq!(got.index_axis(Axis(0), 1), all.index_axis(Axis(0), 0));
        assert!(frames(&path, &[5]).is_err());
        let mean = mean_projection(&path, 2).unwrap();
        let want = tomoxide::recon::center::mean_projection(stack.data(), 2).unwrap();
        assert_eq!(mean, want);
        let f = flat_field(&path).unwrap();
        assert_eq!((f.dark[[0, 1]], f.flat[[0, 1]]), (11.0, 903.5));
        assert!(f.drift.iter().chain(&f.weight).all(|&v| v == 0.0));
        assert_eq!(f.weight.len(), 5);
        std::fs::remove_file(path).unwrap();
    }

    /// With flats at both ends of the scan a frame read on its own is
    /// corrected by the flat of its own place in the scan.
    #[test]
    fn a_frame_keeps_the_flat_of_its_place_in_the_scan() {
        let path = dxchange("drift", &[0.0, 360.0]);
        let stack = PreppedStack::load(&CpuBackend, &path).unwrap();
        let all = &stack.data().array;
        let got = frames(&path, &[4, 1]).unwrap();
        assert_eq!(got.index_axis(Axis(0), 0), all.index_axis(Axis(0), 4));
        assert_eq!(got.index_axis(Axis(0), 1), all.index_axis(Axis(0), 1));
        let f = flat_field(&path).unwrap();
        // Pixel 1: flats 901 then 906 (j = 1 and 13).
        assert_eq!((f.flat[[0, 1]], f.drift[[0, 1]]), (901.0, 5.0));
        assert_eq!(f.weight, [0.0, 0.2, 0.4, 0.6, 0.8]);
        // Not the single mean flat: frame 4 differs from one corrected by it.
        let px = |v: f32, f: f32| -((v - 11.0) / (f - 11.0)).ln();
        let raw = 200.0 + ((4 * 12 + 1) * 37 % 101) as f32;
        assert!((got[[0, 0, 1]] - px(raw, 905.0)).abs() < 1e-5);
        assert!((got[[0, 0, 1]] - px(raw, 903.5)).abs() > 1e-4);
        std::fs::remove_file(path).unwrap();
    }
}
