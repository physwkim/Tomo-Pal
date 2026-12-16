//! BL7C scan folders: discovery and import to DXchange h5.
//!
//! A step scan is `<scan>_proj/` (`<scan>_NNNN.tif` frames, `*_ff_*` flats)
//! beside `<scan>.dat`, whose first rows are the frames' angles. A scan may
//! take several frames at each angle, numbered in a row; the import averages
//! them into one projection. A fly scan is a folder with `metadata.txt`,
//! `TOMO_*.tif` projections and `FF_*.tif` flats. Flats taken before and
//! after the scan are `*_bff_*` and `*_aff_*`, `BFF_*.tif` and `AFF_*.tif`.
//! Folder names are kept as on disk (NFD Korean).
//!
//! A fly scan may instead keep the camera's own files: `metadata_from_db.txt`
//! (the same JSON) beside `TOMO_*.h5` and `FF_*.h5` (`TOMO__<uuid>.h5`,
//! `FF_bff__<uuid>.h5`, `FF_aff__<uuid>.h5`), each holding its frames in
//! `entry/data/data`. Read in name order, frame by frame, they are the frames
//! a TIFF copy of the folder numbers `TOMO_00000.tif`… and
//! `FF_aff_00000.tif`…, `FF_bff_00000.tif`…. Either way a fly scan's angles
//! are the rotation `position.dat` read at each frame when it recorded the
//! turn, else the metadata's speed and exposure. A fly scan's flats after the scan are `AFF_*` and
//! `FF_aff_*`; its other `FF_*` and `BFF_*` ones are before it.

mod bin;
mod dat;
mod fly;
mod h5;
mod import;

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

pub use import::{import, Imported};

#[derive(Debug)]
pub enum Error {
    /// A guard declined the request; the text says why.
    Refused(String),
    /// The folder is not the layout described above, or its files disagree.
    Format(PathBuf, String),
    Io(PathBuf, std::io::Error),
    Tiff(PathBuf, tiff::TiffError),
    H5(PathBuf, rust_hdf5::Hdf5Error),
    /// The progress callback asked to stop.
    Aborted,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Refused(why) => f.write_str(why),
            Error::Format(p, why) => write!(f, "{}: {why}", p.display()),
            Error::Io(p, e) => write!(f, "{}: {e}", p.display()),
            Error::Tiff(p, e) => write!(f, "{}: {e}", p.display()),
            Error::H5(p, e) => write!(f, "{}: {e}", p.display()),
            Error::Aborted => f.write_str("aborted"),
        }
    }
}

impl std::error::Error for Error {}

/// Shapes, corners and extents in rust-hdf5's `u64`.
fn h5_dims<const N: usize>(v: [usize; N]) -> [u64; N] {
    v.map(|d| d as u64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Step,
    Fly,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Step => "step",
            Kind::Fly => "fly",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Scan {
    pub kind: Kind,
    /// The scan folder under the raw root, `/`-separated, as on disk.
    pub raw: String,
    /// Proposed project tag: `step1000`, `f360_N444_4p5dps`.
    pub tag: String,
    /// Projections: one per angle.
    pub n: usize,
    /// Frames a step scan took at each angle, averaged into its projection on
    /// import; 1 for a fly scan.
    pub frames_per_angle: usize,
    pub n_flat: usize,
    /// Rotation the projections span: the `.dat` Start→StopAngle, or a fly R.
    pub range_deg: f64,
    pub speed_dps: Option<f64>,
    pub exptime_s: Option<f64>,
    /// The `.dat` E0 of a step scan; the fly metadata `current_energy`.
    pub energy_ev: Option<f64>,
    /// The angles are the stage's readings: a step scan's `.dat` rows, a fly
    /// scan's `position.dat`. Else a fly scan's, `n·speed·exptime` cut evenly.
    pub angles_measured: bool,
}

#[derive(Debug, Serialize)]
pub struct Discovery {
    pub scans: Vec<Scan>,
    /// Folders laid out as a scan that cannot be imported: (raw, why).
    pub skipped: Vec<(String, String)>,
}

/// One detector frame.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Frame {
    /// A 16-bit greyscale TIFF.
    Tiff(PathBuf),
    /// Frame `i` of a camera h5's `entry/data/data`.
    H5(PathBuf, usize),
}

/// A scan and the frames its import reads.
pub(crate) struct Layout {
    pub scan: Scan,
    /// Projection frames in angle order, `scan.frames_per_angle` per angle.
    pub proj: Vec<Frame>,
    pub flat: Vec<Frame>,
    /// The angle each flat is filed at, degrees: `scan.n_flat`.
    pub theta_white: Vec<f32>,
    /// Projection angles, degrees: `scan.n`.
    pub theta: Vec<f32>,
}

/// Every scan folder under `root`, in name order, with the folders laid
/// out as a scan that cannot be imported.
pub fn discover(root: &Path) -> Result<Discovery, Error> {
    let f = folders(root)?;
    let mut d = Discovery {
        scans: Vec::new(),
        skipped: f.skipped,
    };
    for raw in f.scans {
        match open(root, &raw) {
            Ok(l) => d.scans.push(l.scan),
            Err(e) => d.skipped.push((raw, e.to_string())),
        }
    }
    d.skipped.sort();
    Ok(d)
}

/// Refused unless `raw` is a scan folder `discover` names so: a name it
/// does not give may lead to another folder once a link changes.
fn listed(root: &Path, raw: &str) -> Result<Folders, Error> {
    let f = folders(root)?;
    if f.scans.iter().any(|name| name == raw) {
        return Ok(f);
    }
    Err(Error::Refused(
        match f.skipped.into_iter().find(|(name, _)| name == raw) {
            Some((_, why)) => format!("raw {raw:?}: {why}"),
            None => format!(
                "raw {raw:?} is no scan folder under the raw root; pass it as scan.discover \
                 lists it: names match byte for byte, and a Mac writes Korean as NFD"
            ),
        },
    ))
}

/// The scan folders under `root` by name, and the folders skipped.
struct Folders {
    /// In name order.
    scans: Vec<String>,
    skipped: Vec<(String, String)>,
    /// The real root, and the real folder of every scan folder named or
    /// linked to.
    raw_data: Vec<PathBuf>,
}

impl Folders {
    /// A file written in real folder `dir` lands in raw data: under the
    /// root or a scan folder, or beside a step scan's `.dat`.
    fn holds_raw(&self, dir: &Path) -> bool {
        self.raw_data.iter().any(|r| {
            dir.starts_with(r)
                || step_dat(r).is_some_and(|d| d.parent() == Some(dir) && d.is_file())
        })
    }
}

/// A scan folder is named by its path from the root, and by one only. A
/// scan folder is not descended into; hidden folders are skipped. A link
/// is not followed onto the line (the folder, one under it or one holding
/// it) of the root or of the target of a link followed on the way to it: in
/// the root and in a linked folder alike, that is another name of a folder
/// the walk names by its own path, or a loop. Nor is a link straight to a
/// scan folder, whose name a re-pointed link would give another folder.
/// Every name is walked, as the links on its way allow, and a folder reached
/// by two names has neither: which one is the scan's cannot be told by their
/// order.
fn folders(root: &Path) -> Result<Folders, Error> {
    let real = fs::canonicalize(root).map_err(|e| Error::Io(root.to_owned(), e))?;
    let mut w = Walk {
        root,
        to_scans: Vec::new(),
        scans: Vec::new(),
        skipped: Vec::new(),
    };
    w.walk(root, std::slice::from_ref(&real))?;
    let mut names: HashMap<&Path, Vec<&str>> = HashMap::new();
    for (raw, real) in &w.scans {
        names.entry(real).or_default().push(raw);
    }
    names.values_mut().for_each(|all| all.sort());
    let mut f = Folders {
        scans: Vec::new(),
        skipped: w.skipped,
        raw_data: vec![real],
    };
    for (raw, real) in &w.scans {
        match &names[real.as_path()][..] {
            [_] => f.scans.push(raw.clone()),
            all => f.skipped.push((
                raw.clone(),
                format!(
                    "{} are one folder: remove all but one of the links that name it",
                    all.join(" and ")
                ),
            )),
        }
    }
    for (raw, real) in w.to_scans {
        if !names.contains_key(real.as_path()) {
            f.skipped.push((
                raw,
                "a link to a scan folder, which is named by its own path: link the folder holding it"
                    .into(),
            ));
        }
        f.raw_data.push(real);
    }
    f.raw_data.extend(names.into_keys().map(Path::to_owned));
    Ok(f)
}

struct Walk<'a> {
    root: &'a Path,
    /// Links straight to a scan folder, not followed.
    to_scans: Vec<(String, PathBuf)>,
    /// Each name of a scan folder, with its real path.
    scans: Vec<(String, PathBuf)>,
    skipped: Vec<(String, String)>,
}

impl Walk<'_> {
    /// `tops`: the real root and the real target of each link followed to `dir`.
    fn walk(&mut self, dir: &Path, tops: &[PathBuf]) -> Result<(), Error> {
        let root = self.root;
        // One folder or name it cannot read is skipped and said; the rest is listed.
        let listed = fs::read_dir(dir).and_then(|it| it.collect::<Result<Vec<_>, _>>());
        let entries = match listed {
            Ok(v) => v,
            Err(e) if dir != root => {
                self.skipped
                    .push((rel(root, dir), Error::Io(dir.to_owned(), e).to_string()));
                return Ok(());
            }
            Err(e) => return Err(Error::Io(dir.to_owned(), e)),
        };
        let mut names = Vec::new();
        for e in entries {
            match e.file_name().into_string() {
                Ok(name) if !name.starts_with('.') => names.push(name),
                Ok(_) => {}
                Err(name) => {
                    let at = [rel(root, dir), name.to_string_lossy().into_owned()].join("/");
                    let at = at.trim_start_matches('/').to_owned();
                    self.skipped.push((at, "name is not UTF-8".into()));
                }
            }
        }
        names.sort();
        for name in names {
            let path = dir.join(&name);
            if !path.is_dir() {
                continue;
            }
            let raw = rel(root, &path);
            let real = match fs::canonicalize(&path) {
                Ok(real) => real,
                Err(e) => {
                    self.skipped.push((raw, Error::Io(path, e).to_string()));
                    continue;
                }
            };
            let link = fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink());
            if link
                && tops
                    .iter()
                    .any(|t| real.starts_with(t) || t.starts_with(&real))
            {
                continue;
            }
            match (link, is_scan_dir(&real)) {
                (false, true) => self.scans.push((raw, real)),
                (false, false) => self.walk(&path, tops)?,
                (true, true) => self.to_scans.push((raw, real)),
                (true, false) => self.walk(&path, &[tops, &[real]].concat())?,
            }
        }
        Ok(())
    }
}

/// `real` is a folder's real path: a step scan's `.dat` is beside the
/// folder, not beside a link to it.
fn is_scan_dir(real: &Path) -> bool {
    real.join("metadata.txt").is_file()
        || real.join(DB_META).is_file()
        || step_dat(real).is_some_and(|p| p.is_file())
}

/// A fly scan folder holding the camera h5 instead of TIFFs: its metadata.
const DB_META: &str = "metadata_from_db.txt";

/// `<dir>/../<scan>.dat` for a `<scan>_proj` folder.
fn step_dat(dir: &Path) -> Option<PathBuf> {
    let stem = dir.file_name()?.to_str()?.strip_suffix("_proj")?;
    Some(dir.with_file_name(format!("{stem}.dat")))
}

fn rel(root: &Path, path: &Path) -> String {
    let r = path.strip_prefix(root).expect("walk stays under the root");
    let parts: Vec<_> = r
        .iter()
        .map(|c| c.to_str().expect("names() is UTF-8"))
        .collect();
    parts.join("/")
}

/// Sorted UTF-8 entry names of `dir`, without dot files: macOS leaves `._*`
/// and `.DS_Store` beside the frames.
fn names(dir: &Path) -> Result<Vec<String>, Error> {
    let io = |e| Error::Io(dir.to_owned(), e);
    let mut v = Vec::new();
    for e in fs::read_dir(dir).map_err(io)? {
        let name = e.map_err(io)?.file_name();
        let Some(name) = name.to_str() else {
            return Err(Error::Format(dir.join(&name), "name is not UTF-8".into()));
        };
        if !name.starts_with('.') {
            v.push(name.to_owned());
        }
    }
    // Byte order of UTF-8 is code-point order: Python's `sorted(os.listdir())`.
    v.sort();
    Ok(v)
}

/// The scan at `raw` under `root`, with its frame lists and angles.
pub(crate) fn open(root: &Path, raw: &str) -> Result<Layout, Error> {
    // Each name as its folder lists it, not as the file system finds it: a
    // Mac's and Windows's also find another normalization or case. "", "."
    // and ".." are never listed.
    let dir = raw.split('/').try_fold(root.to_path_buf(), |dir, name| {
        let mut es = fs::read_dir(&dir).ok()?;
        es.any(|e| e.is_ok_and(|e| e.file_name() == name))
            .then(|| dir.join(name))
    });
    let Some(dir) = dir.filter(|d| d.is_dir()) else {
        return Err(Error::Refused(format!(
            "raw {raw:?} is no folder under the raw root; pass it as scan.discover \
             lists it: names match byte for byte, and a Mac writes Korean as NFD"
        )));
    };
    let lay = if dir.join("metadata.txt").is_file() {
        open_fly(dir.clone(), raw)
    } else if dir.join(DB_META).is_file() {
        open_fly_h5(dir.clone(), raw)
    } else if let Some(dat) = step_dat(&dir).filter(|d| d.is_file()) {
        open_step(dir.clone(), dat, raw)
    } else {
        Err(Error::Format(
            dir.clone(),
            "neither a fly scan (metadata.txt or metadata_from_db.txt) nor a step scan \
             (<scan>_proj beside <scan>.dat)"
                .into(),
        ))
    }?;
    if lay.flat.is_empty() {
        return Err(Error::Format(
            dir,
            "no flat frames to correct the projections with".into(),
        ));
    }
    Ok(lay)
}

fn open_step(dir: PathBuf, dat_path: PathBuf, raw: &str) -> Result<Layout, Error> {
    let text = fs::read(&dat_path).map_err(|e| Error::Io(dat_path.clone(), e))?;
    let dat = dat::Dat::parse(&String::from_utf8_lossy(&text))
        .map_err(|why| Error::Format(dat_path.clone(), why))?;
    let names = names(&dir)?;
    let tif = |n: &&String| n.ends_with(".tif");
    let has = |n: &str, marks: &[&str]| marks.iter().any(|m| n.contains(m));
    let proj: Vec<_> = names
        .iter()
        .filter(tif)
        .filter(|n| !has(n, &["_ff_", "_bff_", "_aff_"]))
        .collect();
    let flat = |marks: &[&str]| -> Vec<Frame> {
        let named = names.iter().filter(tif).filter(|n| has(n, marks));
        named.map(|n| Frame::Tiff(dir.join(n))).collect()
    };
    let (before, after) = (flat(&["_ff_", "_bff_"]), flat(&["_aff_"]));
    let frames = proj.len();
    let format = |why: String| Error::Format(dat_path.clone(), why);
    if frames == 0 {
        return Err(Error::Format(dir, "no projections".into()));
    }
    if dat.angles.len() < frames {
        return Err(format(format!(
            "{} angle rows for {frames} frames",
            dat.angles.len()
        )));
    }
    let header = |k: &str| {
        dat.number(k)
            .ok_or_else(|| format(format!("no {k} in the header")))
    };
    let (start, stop, step) = (
        header("StartAngle")?,
        header("StopAngle")?,
        header("StepAngle")?,
    );
    // The trailing rows are the flats' angles. Two rows are one angle when
    // closer than half a step; the header does not say how many frames each
    // angle took, so every angle must have as many as the first.
    let rows = &dat.angles[..frames];
    let half = step.abs() / 2.0;
    let same = |i: usize| (rows[i] - rows[i - 1]).abs() < half;
    let per = (1..frames).find(|&i| !same(i)).unwrap_or(frames);
    if let Some(i) = (1..frames).find(|&i| same(i) == (i % per == 0)) {
        return Err(format(format!(
            "row {} is not in the groups of {per} frames per angle the first rows make",
            i + 1
        )));
    }
    if frames % per != 0 {
        return Err(format(format!(
            "{frames} frames are not groups of {per} frames per angle"
        )));
    }
    let theta: Vec<f32> = rows
        .chunks(per)
        .map(|g| (g.iter().sum::<f64>() / per as f64) as f32)
        .collect();
    let scan = Scan {
        kind: Kind::Step,
        raw: raw.to_owned(),
        tag: format!("step{}", ((stop - start) / step).round()),
        n: theta.len(),
        frames_per_angle: per,
        n_flat: before.len() + after.len(),
        range_deg: stop - start,
        speed_dps: None,
        exptime_s: None,
        energy_ev: dat.number("Energy Origin(E0)"),
        angles_measured: true,
    };
    let proj = proj.into_iter().map(|n| Frame::Tiff(dir.join(n))).collect();
    let (flat, theta_white) = flats(before, after, &theta);
    Ok(Layout {
        scan,
        proj,
        flat,
        theta_white,
        theta,
    })
}

/// The flats taken `before` and `after` the scan, in that order, and the
/// angle each is filed at: the first projection's, and the one the scan
/// would reach a step past its last, so that a projection's place between
/// the two is its place in the scan.
fn flats(mut before: Vec<Frame>, after: Vec<Frame>, theta: &[f32]) -> (Vec<Frame>, Vec<f32>) {
    let (first, last) = (theta[0], theta[theta.len() - 1]);
    let end = last + (last - first) / (theta.len() - 1).max(1) as f32;
    let mut at = vec![first; before.len()];
    at.resize(before.len() + after.len(), end);
    before.extend(after);
    (before, at)
}

fn fly_meta(path: &Path) -> Result<fly::Meta, Error> {
    let text = fs::read(path).map_err(|e| Error::Io(path.to_owned(), e))?;
    serde_json::from_slice(&text).map_err(|e| Error::Format(path.to_owned(), e.to_string()))
}

/// What a fly scan's file of this name holds.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    Proj,
    Before,
    After,
}

/// The role of fly scan file `name`, None for a file that is not the scan's.
/// The beamline names its flats `FF_bff_*` and `FF_aff_*`: before and after.
fn fly_role(name: &str) -> Option<Role> {
    let starts = |pre: &[&str]| pre.iter().any(|p| name.starts_with(p));
    if starts(&["TOMO_"]) {
        Some(Role::Proj)
    } else if starts(&["AFF_", "FF_aff_"]) {
        Some(Role::After)
    } else if starts(&["FF_", "BFF_"]) {
        Some(Role::Before)
    } else {
        None
    }
}

fn open_fly(dir: PathBuf, raw: &str) -> Result<Layout, Error> {
    let m = fly_meta(&dir.join("metadata.txt"))?;
    let names = names(&dir)?;
    let frames = |role: Role| -> Vec<Frame> {
        names
            .iter()
            .filter(|n| fly_role(n) == Some(role) && n.ends_with(".tif"))
            .map(|n| Frame::Tiff(dir.join(n)))
            .collect()
    };
    let proj = frames(Role::Proj);
    let (before, after) = (frames(Role::Before), frames(Role::After));
    let n = proj.len();
    if n != m.numprj {
        return Err(Error::Format(
            dir,
            format!("{n} TOMO_*.tif, metadata numprj {}", m.numprj),
        ));
    }
    fly_layout(&m, &dir, raw, proj, before, after)
}

/// A fly scan whose frames stay in the camera's h5 files: every frame of
/// each `TOMO_*.h5`, files in name order, and the flats of the others,
/// filed by [`fly_role`] as [`open_fly`] files TIFFs so named.
fn open_fly_h5(dir: PathBuf, raw: &str) -> Result<Layout, Error> {
    let m = fly_meta(&dir.join(DB_META))?;
    let names = names(&dir)?;
    let frames = |role: Role| -> Result<Vec<Frame>, Error> {
        let mut v = Vec::new();
        for n in names
            .iter()
            .filter(|n| fly_role(n) == Some(role) && n.ends_with(".h5"))
        {
            let path = dir.join(n);
            let (k, _, _) = h5::frames(&path)?;
            v.extend((0..k).map(|i| Frame::H5(path.clone(), i)));
        }
        Ok(v)
    };
    let proj = frames(Role::Proj)?;
    let (before, after) = (frames(Role::Before)?, frames(Role::After)?);
    let n = proj.len();
    if n != m.numprj {
        return Err(Error::Format(
            dir,
            format!("{n} frames in TOMO_*.h5, metadata numprj {}", m.numprj),
        ));
    }
    fly_layout(&m, &dir, raw, proj, before, after)
}

/// `position.dat`'s record of the turn ([`fly::recorded`]) in `dir`, if any.
fn recorded(dir: &Path, n: usize) -> Result<Option<Vec<f32>>, Error> {
    let path = dir.join("position.dat");
    match fs::read(&path) {
        Ok(text) => Ok(fly::recorded(&String::from_utf8_lossy(&text), n)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(Error::Io(path, e)),
    }
}

fn fly_layout(
    m: &fly::Meta,
    dir: &Path,
    raw: &str,
    proj: Vec<Frame>,
    before: Vec<Frame>,
    after: Vec<Frame>,
) -> Result<Layout, Error> {
    let n = proj.len();
    let r = fly::range_deg(n, m.scan_speed, m.exptime).map_err(Error::Refused)?;
    let measured = recorded(dir, n)?;
    let scan = Scan {
        kind: Kind::Fly,
        raw: raw.to_owned(),
        // The metadata speed is the exact R/(n·exptime), 4.5045 for a 4.5 deg/s
        // scan; the tag takes the nominal one.
        tag: format!(
            "f{r}_N{n}_{}dps",
            ((m.scan_speed * 10.0).round() / 10.0)
                .to_string()
                .replace('.', "p")
        ),
        n,
        frames_per_angle: 1,
        n_flat: before.len() + after.len(),
        range_deg: f64::from(r),
        speed_dps: Some(m.scan_speed),
        exptime_s: Some(m.exptime),
        energy_ev: m.current_energy,
        angles_measured: measured.is_some(),
    };
    let theta = measured.unwrap_or_else(|| fly::theta(n, r));
    let (flat, theta_white) = flats(before, after, &theta);
    Ok(Layout {
        scan,
        proj,
        flat,
        theta_white,
        theta,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(p: &Path, body: &str) {
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, body).unwrap();
    }

    const DAT: &str = "# Energy Origin(E0) : 8333.0(eV)\n\
# StartAngle : 0.0\tStopAngle : 360.0\tStepAngle : 120.0\n\
-0.001\t1\n120.0\t1\n240.0\t1\n360.0\t1\n360.0\t1\n";

    fn meta(numprj: usize, speed: f64) -> String {
        format!(
            r#"{{"exptime": 0.5, "numprj": {numprj}, "scan_speed": {speed}, "numff": 1, "current_energy": 8332.9}}"#
        )
    }

    /// A raw root with one step scan, two fly scans (one a partial turn),
    /// a mislabelled step folder and the dot files a Mac leaves.
    fn tree(root: &Path) {
        let step = root.join("360도 step");
        touch(&step.join("S_N3.dat"), DAT);
        for f in [
            "S_N3_0001.tif",
            "S_N3_0002.tif",
            "S_N3_0003.tif",
            "S_N3_0004.tif",
            "S_N3_ff_0001.tif",
            "settings.ini",
            "._S_N3_0001.tif",
        ] {
            touch(&step.join("S_N3_proj").join(f), "");
        }
        touch(&step.join("S_N3_position.dat"), "");
        touch(&step.join("Lone_proj/x.tif"), "");
        let fly = root.join("fly");
        // 4 frames x 180 deg/s x 0.5 s = 360.
        touch(&fly.join("F_00001/metadata.txt"), &meta(4, 180.0));
        for f in [
            "TOMO_00000.tif",
            "TOMO_00001.tif",
            "TOMO_00002.tif",
            "TOMO_00003.tif",
            "FF_00000.tif",
        ] {
            touch(&fly.join("F_00001").join(f), "");
        }
        // 3 frames at 240.24 deg/s: a 240.2 deg/s scan, 3 x 240.24 x 0.5 = 360.36.
        touch(&fly.join("H_00001/metadata.txt"), &meta(3, 240.24));
        for f in [
            "TOMO_00000.tif",
            "TOMO_00001.tif",
            "TOMO_00002.tif",
            "FF_00000.tif",
        ] {
            touch(&fly.join("H_00001").join(f), "");
        }
        // 2 x 100 x 0.5 = 100: not a whole rotation.
        touch(&fly.join("G_00001/metadata.txt"), &meta(2, 100.0));
        touch(&fly.join("G_00001/TOMO_00000.tif"), "");
        touch(&fly.join("G_00001/TOMO_00001.tif"), "");
        touch(&root.join(".hidden/F_00001/metadata.txt"), &meta(4, 180.0));
        touch(&root.join("._x"), "");
    }

    #[cfg(unix)]
    #[test]
    fn discover_skips_a_folder_or_a_name_it_cannot_read_and_lists_the_rest() {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempdir();
        tree(&tmp);
        let shut = tmp.join("shut");
        fs::create_dir(&shut).unwrap();
        touch(&tmp.join(std::ffi::OsStr::from_bytes(b"notes\xff")), "");
        fs::set_permissions(&shut, fs::Permissions::from_mode(0o000)).unwrap();
        // Root reads it all the same.
        let shut_out = fs::read_dir(&shut).is_err();
        let d = discover(&tmp);
        fs::set_permissions(&shut, fs::Permissions::from_mode(0o755)).unwrap();
        let d = d.unwrap();
        assert_eq!(d.scans.len(), 3);
        let skipped: Vec<_> = d.skipped.iter().map(|(raw, _)| raw.as_str()).collect();
        assert!(skipped.contains(&"notes\u{fffd}"), "{skipped:?}");
        assert_eq!(skipped.contains(&"shut"), shut_out, "{skipped:?}");
    }

    #[cfg(unix)]
    #[test]
    fn discover_follows_a_link_to_a_folder_it_has_not_visited_only() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir();
        let (root, away) = (tmp.join("raw"), tmp.join("away"));
        tree(&root);
        // A scan on another disk, linked in.
        touch(&away.join("K_00001/metadata.txt"), &meta(4, 180.0));
        for f in [
            "TOMO_00000",
            "TOMO_00001",
            "TOMO_00002",
            "TOMO_00003",
            "FF_00000",
        ] {
            touch(&away.join("K_00001").join(format!("{f}.tif")), "");
        }
        symlink(&away, root.join("disk2")).unwrap();
        // Back up the tree, and to a scan listed already.
        symlink(&root, root.join("fly/up")).unwrap();
        symlink(root.join("fly/F_00001"), root.join("latest")).unwrap();
        let d = discover(&root).unwrap();
        let raws: Vec<_> = d.scans.iter().map(|s| s.raw.as_str()).collect();
        assert_eq!(
            raws,
            [
                "360도 step/S_N3_proj",
                "disk2/K_00001",
                "fly/F_00001",
                "fly/H_00001"
            ]
        );
        let skipped: Vec<_> = d.skipped.iter().map(|(raw, _)| raw.as_str()).collect();
        assert_eq!(skipped, ["fly/G_00001"]);
    }

    /// A four-frame fly scan folder.
    #[cfg(unix)]
    fn fly4(dir: &Path) {
        touch(&dir.join("metadata.txt"), &meta(4, 180.0));
        for f in [
            "TOMO_00000",
            "TOMO_00001",
            "TOMO_00002",
            "TOMO_00003",
            "FF_00000",
        ] {
            touch(&dir.join(format!("{f}.tif")), "");
        }
    }

    /// A four-frame step scan folder `<scan>_proj`, its `<scan>.dat` beside it.
    #[cfg(unix)]
    fn step4(dir: &Path) {
        touch(&step_dat(dir).unwrap(), DAT);
        for f in ["S_0001", "S_0002", "S_0003", "S_0004", "S_ff_0001"] {
            touch(&dir.join(format!("{f}.tif")), "");
        }
    }

    #[cfg(unix)]
    fn named(d: &Discovery) -> (Vec<&str>, Vec<&str>) {
        let scans = d.scans.iter().map(|s| s.raw.as_str()).collect();
        (
            scans,
            d.skipped.iter().map(|(raw, _)| raw.as_str()).collect(),
        )
    }

    #[cfg(unix)]
    #[test]
    fn a_scan_is_named_by_its_own_path_whatever_links_lead_to_it() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir();
        let (root, away) = (tmp.join("raw"), tmp.join("away"));
        tree(&root);
        fly4(&away.join("K_00001"));
        fly4(&away.join("K_00002"));
        // Uppercase sorts before the folders they lead to.
        symlink(root.join("fly/F_00001"), root.join("Latest")).unwrap();
        symlink(root.join("fly"), root.join("Beamtime")).unwrap();
        symlink(&away, root.join("disk2")).unwrap();
        symlink(away.join("K_00002"), root.join("Last")).unwrap();
        symlink(&tmp, root.join("up")).unwrap();
        symlink(root.join("fly"), away.join("back")).unwrap();
        symlink(&away, away.join("loop")).unwrap();
        let d = discover(&root).unwrap();
        let scans = [
            "360도 step/S_N3_proj",
            "disk2/K_00001",
            "disk2/K_00002",
            "fly/F_00001",
            "fly/H_00001",
        ];
        assert_eq!(named(&d), (scans.to_vec(), vec!["fly/G_00001"]));
        for raw in [
            "Latest",
            "Beamtime/F_00001",
            "Last",
            "up/raw/fly/F_00001",
            "disk2/back/F_00001",
            "disk2/loop/K_00001",
        ] {
            let e = listed(&root, raw).err().unwrap();
            assert!(matches!(e, Error::Refused(_)), "{e}");
        }
        let out = tmp.join("x.h5");
        let e = import(&root, "up/raw/fly/F_00001", &out, 1, &mut |_, _| true);
        assert!(matches!(e, Err(Error::Refused(_))));
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_two_links_lead_to_is_named_by_neither_whatever_their_order() {
        use std::os::unix::fs::symlink;
        for other in ["A", "z"] {
            let tmp = tempdir();
            let (root, away) = (tmp.join("raw"), tmp.join("away"));
            fs::create_dir_all(&root).unwrap();
            fly4(&away.join("x/K_00001"));
            fly4(&away.join("w/K_00002"));
            fly4(&tmp.join("lone/K_00009"));
            symlink(&away, root.join("disk2")).unwrap();
            symlink(away.join("x"), root.join(other)).unwrap();
            // Followed from the link to x, not from disk2, which holds w.
            symlink(away.join("w"), away.join("x/y")).unwrap();
            // Its scan named by no path of its own.
            symlink(tmp.join("lone/K_00009"), root.join("Latest")).unwrap();
            let d = discover(&root).unwrap();
            let mut skipped = [
                "Latest".into(),
                format!("{other}/K_00001"),
                "disk2/x/K_00001".into(),
                format!("{other}/y/K_00002"),
                "disk2/w/K_00002".into(),
            ];
            skipped.sort();
            let skipped = skipped.iter().map(String::as_str).collect();
            assert_eq!(named(&d), (vec![], skipped));
            let e = listed(&root, "disk2/x/K_00001").err().unwrap();
            assert!(e.to_string().contains("are one folder"), "{e}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_onto_the_line_of_a_linked_disk_is_not_followed_as_in_the_root() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir();
        let (root, away, other) = (tmp.join("raw"), tmp.join("away"), tmp.join("other"));
        fly4(&root.join("2026-12/K_00001"));
        fly4(&away.join("2026-12/K_00002"));
        fly4(&other.join("K_00003"));
        symlink(root.join("2026-12"), root.join("current")).unwrap();
        symlink(away.join("2026-12"), away.join("current")).unwrap();
        symlink(&away, root.join("disk2")).unwrap();
        // A loop through another disk.
        symlink(&other, away.join("a")).unwrap();
        symlink(&away, other.join("b")).unwrap();
        let d = discover(&root).unwrap();
        let scans = [
            "2026-12/K_00001",
            "disk2/2026-12/K_00002",
            "disk2/a/K_00003",
        ];
        assert_eq!(named(&d), (scans.to_vec(), vec![]));
    }

    #[cfg(unix)]
    struct Rng(u64);

    #[cfg(unix)]
    impl Rng {
        /// splitmix64, taken modulo `n`.
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) % n as u64) as usize
        }
    }

    #[cfg(unix)]
    #[derive(Clone, Copy, Debug)]
    enum To {
        Tmp,
        Dir(usize),
        Link(usize),
    }

    /// Disks `raw`, `away` and `other` of folders and scan folders three deep
    /// at most, and links among them.
    #[cfg(unix)]
    #[derive(Debug)]
    struct Model {
        /// (parent, name, the scan folder it is)
        dirs: Vec<(Option<usize>, String, Option<Kind>)>,
        /// (the folder holding it, its target)
        links: Vec<(usize, To)>,
    }

    #[cfg(unix)]
    impl Model {
        fn new(rng: &mut Rng) -> Model {
            let mut m = Model {
                dirs: Vec::new(),
                links: Vec::new(),
            };
            for disk in ["raw", "away", "other"] {
                m.dirs.push((None, disk.into(), None));
                m.grow(rng, m.dirs.len() - 1, 1);
            }
            let folders: Vec<_> = (0..m.dirs.len())
                .filter(|&i| m.dirs[i].2.is_none())
                .collect();
            let disk = |i: usize| m.path(i).iter().next().unwrap().to_owned();
            let in_raw: Vec<_> = folders
                .iter()
                .copied()
                .filter(|&i| disk(i) == "raw")
                .collect();
            let out: Vec<_> = (0..m.dirs.len()).filter(|&i| disk(i) != "raw").collect();
            let mut links = vec![(
                in_raw[rng.below(in_raw.len())],
                To::Dir(out[rng.below(out.len())]),
            )];
            for i in 1..3 + rng.below(10) {
                let past: Vec<_> = match links[rng.below(i)].1 {
                    To::Dir(t) => folders
                        .iter()
                        .copied()
                        .filter(|&f| m.path(f).starts_with(m.path(t)))
                        .collect(),
                    _ => Vec::new(),
                };
                // Past an earlier link and off raw: else links seldom chain three deep.
                if rng.below(2) == 0 && !past.is_empty() {
                    let to = To::Dir(out[rng.below(out.len())]);
                    links.push((past[rng.below(past.len())], to));
                    continue;
                }
                let from = if rng.below(3) == 0 { &in_raw } else { &folders };
                let at = from[rng.below(from.len())];
                let to = match rng.below(7) {
                    0 => To::Tmp,
                    1 => To::Link(rng.below(i)),
                    2 => links[rng.below(i)].1,
                    3 => {
                        let mut up = at;
                        for _ in 0..rng.below(4) {
                            up = m.dirs[up].0.unwrap_or(up);
                        }
                        To::Dir(up)
                    }
                    4 => {
                        let near: Vec<_> =
                            (0..m.dirs.len()).filter(|&j| disk(j) == disk(at)).collect();
                        To::Dir(near[rng.below(near.len())])
                    }
                    _ => To::Dir(rng.below(m.dirs.len())),
                };
                links.push((at, to));
            }
            m.links = links;
            m
        }

        fn grow(&mut self, rng: &mut Rng, at: usize, depth: usize) {
            if depth > 3 {
                return;
            }
            for _ in 0..rng.below(4) {
                let n = self.dirs.len();
                let (name, kind) = match rng.below(6) {
                    0 => (format!("K_{n}"), Some(Kind::Fly)),
                    1 => (format!("S{n}_proj"), Some(Kind::Step)),
                    _ => (format!("d{n}"), None),
                };
                self.dirs.push((Some(at), name, kind));
                if kind.is_none() {
                    self.grow(rng, n, depth + 1);
                }
            }
        }

        fn path(&self, i: usize) -> PathBuf {
            let (parent, name, _) = &self.dirs[i];
            parent
                .map_or_else(PathBuf::new, |p| self.path(p))
                .join(name)
        }

        /// A name for each link, sorting before, between or after the folders',
        /// some named as a step scan folder.
        fn names(&self, rng: &mut Rng) -> Vec<String> {
            (0..self.links.len())
                .map(|i| {
                    let first = ["A", "e", "z"][rng.below(3)];
                    format!("{first}l{i}{}", ["", "_proj"][rng.below(2)])
                })
                .collect()
        }

        /// A link named as a step scan folder gets a `.dat` beside it.
        fn build(&self, base: &Path, names: &[String]) {
            for (i, &(_, _, kind)) in self.dirs.iter().enumerate() {
                let p = base.join(self.path(i));
                match kind {
                    Some(Kind::Fly) => fly4(&p),
                    Some(Kind::Step) => step4(&p),
                    None => fs::create_dir_all(&p).unwrap(),
                }
            }
            for (i, &(at, to)) in self.links.iter().enumerate() {
                let target = match to {
                    To::Tmp => base.to_owned(),
                    To::Dir(j) => base.join(self.path(j)),
                    To::Link(j) => base.join(self.path(self.links[j].0)).join(&names[j]),
                };
                let link = base.join(self.path(at)).join(&names[i]);
                if let Some(dat) = step_dat(&link) {
                    touch(&dat, DAT);
                }
                std::os::unix::fs::symlink(target, link).unwrap();
            }
        }

        /// The folder `to` leads to; None for the one holding the disks, above
        /// the root.
        fn target(&self, to: To) -> Option<usize> {
            match to {
                To::Tmp => None,
                To::Dir(j) => Some(j),
                To::Link(j) => self.target(self.links[j].1),
            }
        }

        /// What `discover` lists under `raw`, sorted: (scans, skipped). Every
        /// name from the root is walked. A link is followed only to a folder
        /// off the line of the root and of each link's target followed on the
        /// way, and a link to a scan folder ends its name there. A scan folder
        /// reached by one name is listed by it, one reached by more is skipped
        /// under each, and so is a link to a scan folder no name reaches.
        fn expected(&self, names: &[String]) -> (Vec<String>, Vec<String>) {
            let (mut found, mut to_scans) = (Vec::new(), Vec::new());
            let mut todo = vec![(0, String::new(), vec![self.path(0)])];
            while let Some((at, name, tops)) = todo.pop() {
                let under = |n: &str| match name.as_str() {
                    "" => n.to_owned(),
                    _ => format!("{name}/{n}"),
                };
                for (j, (parent, n, kind)) in self.dirs.iter().enumerate() {
                    if *parent != Some(at) {
                        continue;
                    }
                    match kind {
                        Some(_) => found.push((under(n), j)),
                        None => todo.push((j, under(n), tops.clone())),
                    }
                }
                for (i, &(holder, to)) in self.links.iter().enumerate() {
                    if holder != at {
                        continue;
                    }
                    let Some(j) = self.target(to) else {
                        continue;
                    };
                    let real = self.path(j);
                    if tops
                        .iter()
                        .any(|t| real.starts_with(t) || t.starts_with(&real))
                    {
                        continue;
                    }
                    match self.dirs[j].2 {
                        Some(_) => to_scans.push((under(&names[i]), j)),
                        None => {
                            todo.push((j, under(&names[i]), [tops.clone(), vec![real]].concat()))
                        }
                    }
                }
            }
            let count = |j: usize| found.iter().filter(|&&(_, k)| k == j).count();
            let raw = |(raw, _): &(String, usize)| raw.clone();
            let mut scans: Vec<_> = found
                .iter()
                .filter(|&&(_, j)| count(j) == 1)
                .map(raw)
                .collect();
            let mut skipped: Vec<_> = found
                .iter()
                .filter(|&&(_, j)| count(j) > 1)
                .chain(to_scans.iter().filter(|&&(_, j)| count(j) == 0))
                .map(raw)
                .collect();
            scans.sort();
            skipped.sort();
            (scans, skipped)
        }
    }

    /// `discover`, which must finish.
    #[cfg(unix)]
    fn in_time(root: &Path) -> Discovery {
        let (tx, rx) = std::sync::mpsc::channel();
        let root = root.to_owned();
        std::thread::spawn(move || {
            let _ = tx.send(discover(&root).unwrap());
        });
        rx.recv_timeout(std::time::Duration::from_secs(30))
            .expect("discover finishes")
    }

    #[cfg(unix)]
    #[test]
    fn discover_lists_what_the_rule_names_on_random_linked_trees() {
        for seed in 0..300 {
            let rng = &mut Rng(seed);
            let m = Model::new(rng);
            let names = m.names(rng);
            let tmp = fs::canonicalize(tempdir()).unwrap();
            m.build(&tmp, &names);
            let root = tmp.join("raw");
            let why = format!("seed {seed}: {m:?} {names:?}");
            let d = in_time(&root);
            let (scans, skipped) = named(&d);
            let sorted = |raws: Vec<&str>| {
                let mut v: Vec<_> = raws.into_iter().map(String::from).collect();
                v.sort();
                v
            };
            assert_eq!(
                (sorted(scans.clone()), sorted(skipped.clone())),
                m.expected(&names),
                "{why}"
            );

            // A link onto the line of a top on every way to its folder changes
            // nothing: the folder's own line (the last top on any way to it is
            // on it), or any top's on the way to a folder past a listed name's
            // last link (no other way reaches that folder).
            let mut spots = vec![(root.clone(), root.clone())];
            let all = scans.iter().map(|r| (r, true));
            for (raw, one) in all.chain(skipped.iter().map(|r| (r, false))) {
                let (mut dir, mut tops) = (root.clone(), vec![root.clone()]);
                let mut past = vec![(root.clone(), tops.clone())];
                let parts: Vec<_> = raw.split('/').collect();
                for part in &parts[..parts.len() - 1] {
                    dir.push(part);
                    let at = fs::canonicalize(&dir).unwrap();
                    if fs::symlink_metadata(&dir).unwrap().file_type().is_symlink() {
                        tops.push(at.clone());
                        past.clear();
                    }
                    spots.push((at.clone(), at.clone()));
                    past.push((at, tops.clone()));
                }
                if one {
                    for (at, tops) in past {
                        spots.extend(tops.into_iter().map(|t| (at.clone(), t)));
                    }
                }
            }
            for k in 0..3 {
                let (at, top) = &spots[rng.below(spots.len())];
                let line: Vec<_> = top
                    .ancestors()
                    .filter(|a| a.starts_with(&tmp))
                    .map(Path::to_owned)
                    .chain(
                        (0..m.dirs.len())
                            .map(|i| tmp.join(m.path(i)))
                            .filter(|p| p.starts_with(top)),
                    )
                    .collect();
                let to = &line[rng.below(line.len())];
                let link = at.join(format!("{}p{k}", ["A", "e", "z"][rng.below(3)]));
                std::os::unix::fs::symlink(to, &link).unwrap();
                let again = in_time(&root);
                fs::remove_file(&link).unwrap();
                assert_eq!(named(&again), named(&d), "{link:?} -> {to:?} {why}");
                assert_eq!(again.skipped, d.skipped, "{link:?} -> {to:?} {why}");
            }

            // Whatever the links' names sort as.
            let renamed = m.names(rng);
            let tmp2 = fs::canonicalize(tempdir()).unwrap();
            m.build(&tmp2, &renamed);
            let d2 = in_time(&tmp2.join("raw"));
            let back: HashMap<&str, &str> = renamed
                .iter()
                .map(String::as_str)
                .zip(names.iter().map(String::as_str))
                .collect();
            let unnamed = |raws: Vec<&str>| {
                let mut v: Vec<_> = raws
                    .into_iter()
                    .map(|raw| {
                        let parts = raw.split('/').map(|c| *back.get(c).unwrap_or(&c));
                        parts.collect::<Vec<_>>().join("/")
                    })
                    .collect();
                v.sort();
                v
            };
            let (scans2, skipped2) = named(&d2);
            assert_eq!(
                (unnamed(scans2), unnamed(skipped2)),
                (sorted(scans), sorted(skipped)),
                "{renamed:?} {why}"
            );
            fs::remove_dir_all(&tmp).unwrap();
            fs::remove_dir_all(&tmp2).unwrap();
        }
    }

    #[test]
    fn discover_reads_both_kinds_and_skips_the_unimportable() {
        let tmp = tempdir();
        tree(&tmp);
        let d = discover(&tmp).unwrap();
        let tags: Vec<_> = d
            .scans
            .iter()
            .map(|s| (s.kind, s.raw.as_str(), s.tag.as_str(), s.n, s.n_flat))
            .collect();
        assert_eq!(
            tags,
            [
                (Kind::Step, "360도 step/S_N3_proj", "step3", 4, 1),
                (Kind::Fly, "fly/F_00001", "f360_N4_180dps", 4, 1),
                (Kind::Fly, "fly/H_00001", "f360_N3_240p2dps", 3, 1),
            ]
        );
        let s = &d.scans[0];
        assert_eq!(
            (s.range_deg, s.energy_ev, s.speed_dps),
            (360.0, Some(8333.0), None)
        );
        let f = &d.scans[1];
        assert_eq!(
            (f.range_deg, f.energy_ev, f.speed_dps, f.exptime_s),
            (360.0, Some(8332.9), Some(180.0), Some(0.5))
        );
        assert_eq!(d.skipped.len(), 1);
        assert_eq!(d.skipped[0].0, "fly/G_00001");
        assert!(
            d.skipped[0].1.contains("not a 180 or 360 deg scan"),
            "{}",
            d.skipped[0].1
        );
    }

    #[test]
    fn open_takes_the_first_n_dat_rows_and_refuses_paths_out_of_the_root() {
        let tmp = tempdir();
        tree(&tmp);
        let l = open(&tmp, "360도 step/S_N3_proj").unwrap();
        assert_eq!(l.theta, [-0.001, 120.0, 240.0, 360.0]);
        assert_eq!(
            l.proj.last(),
            Some(&Frame::Tiff(tmp.join("360도 step/S_N3_proj/S_N3_0004.tif")))
        );
        assert_eq!(l.flat.len(), 1);
        // A flat not named for either end is one taken before the scan.
        assert_eq!(l.theta_white, [-0.001]);
        let f = open(&tmp, "fly/F_00001").unwrap();
        assert_eq!(f.theta, [0.0, 90.0, 180.0, 270.0]);
        for raw in [
            "",
            "../x",
            "/etc",
            "fly/../fly/F_00001",
            "fly/F_00001/",
            "FLY/F_00001",
            "fly\\F_00001",
        ] {
            assert!(matches!(open(&tmp, raw), Err(Error::Refused(_))), "{raw}");
        }
        assert!(matches!(
            open(&tmp, "360도 step/Lone_proj"),
            Err(Error::Format(..))
        ));
        assert!(matches!(open(&tmp, "fly/G_00001"), Err(Error::Refused(_))));
        // The fixture's NFC "도" spelled NFD: another name on disk.
        let e = open(&tmp, "360\u{1103}\u{1169} step/S_N3_proj")
            .err()
            .unwrap();
        assert!(
            matches!(&e, Error::Refused(why) if why.contains("is no folder under the raw root")),
            "{e}"
        );
    }

    #[test]
    fn frames_at_one_angle_are_one_projection_at_their_mean_angle() {
        let tmp = tempdir();
        touch(
            &tmp.join("A.dat"),
            "# StartAngle : 0\tStopAngle : 360\tStepAngle : 120\n\
             -0.002\t1\n0.0\t1\n120.0\t1\n120.002\t1\n240.0\t1\n240.0\t1\n240.0\t1\n",
        );
        for i in 1..=6 {
            touch(&tmp.join(format!("A_proj/A_{i:04}.tif")), "");
        }
        touch(&tmp.join("A_proj/A_ff_0001.tif"), "");
        let l = open(&tmp, "A_proj").unwrap();
        assert_eq!(
            (
                l.scan.n,
                l.scan.frames_per_angle,
                l.proj.len(),
                l.flat.len()
            ),
            (3, 2, 6, 1)
        );
        assert_eq!(l.theta, [-0.001, 120.001, 240.0]);
        assert_eq!(l.scan.tag, "step3");
    }

    /// Flats named for before and after the scan are filed at its first
    /// angle and at the angle a step past its last, the before ones first.
    #[test]
    fn flats_before_and_after_the_scan_are_filed_at_its_two_ends() {
        let tmp = tempdir();
        touch(
            &tmp.join("A.dat"),
            "# StartAngle : 0\tStopAngle : 360\tStepAngle : 120\n0.0\t1\n120.0\t1\n240.0\t1\n",
        );
        for f in [
            "A_0001.tif",
            "A_0002.tif",
            "A_0003.tif",
            "A_aff_0001.tif",
            "A_aff_0002.tif",
            "A_bff_0001.tif",
        ] {
            touch(&tmp.join("A_proj").join(f), "");
        }
        touch(&tmp.join("F_00001/metadata.txt"), &meta(4, 180.0));
        for f in [
            "AFF_00000.tif",
            "BFF_00000.tif",
            "BFF_00001.tif",
            "TOMO_00000.tif",
            "TOMO_00001.tif",
            "TOMO_00002.tif",
            "TOMO_00003.tif",
        ] {
            touch(&tmp.join("F_00001").join(f), "");
        }
        let names = |l: &Layout| -> Vec<String> {
            let name = |f: &Frame| match f {
                Frame::Tiff(p) => p.file_name().unwrap().to_string_lossy().into_owned(),
                Frame::H5(..) => unreachable!("a TIFF folder"),
            };
            l.flat.iter().map(name).collect()
        };
        let l = open(&tmp, "A_proj").unwrap();
        assert_eq!((l.scan.n, l.proj.len(), l.scan.n_flat), (3, 3, 3));
        assert_eq!(
            names(&l),
            ["A_bff_0001.tif", "A_aff_0001.tif", "A_aff_0002.tif"]
        );
        assert_eq!(l.theta_white, [0.0, 360.0, 360.0]);
        let f = open(&tmp, "F_00001").unwrap();
        assert_eq!((f.scan.n, f.scan.n_flat), (4, 3));
        assert_eq!(
            names(&f),
            ["BFF_00000.tif", "BFF_00001.tif", "AFF_00000.tif"]
        );
        assert_eq!(f.theta_white, [0.0, 0.0, 360.0]);
    }

    #[test]
    fn uneven_frames_per_angle_are_a_format_error() {
        let tmp = tempdir();
        let head = "# StartAngle : 0\tStopAngle : 360\tStepAngle : 120\n";
        // 2, 1, 2 frames per angle; 2, 2, 1.
        for (rows, frames, why) in [
            (
                "0\t1\n0\t1\n120\t1\n240\t1\n240\t1\n",
                5,
                "row 4 is not in the groups of 2",
            ),
            (
                "0\t1\n0\t1\n120\t1\n120\t1\n240\t1\n",
                5,
                "5 frames are not groups of 2",
            ),
        ] {
            let _ = fs::remove_dir_all(tmp.join("A_proj"));
            touch(&tmp.join("A.dat"), &format!("{head}{rows}"));
            for i in 1..=frames {
                touch(&tmp.join(format!("A_proj/A_{i:04}.tif")), "");
            }
            let e = open(&tmp, "A_proj").err().unwrap();
            assert!(e.to_string().contains(why), "{e}");
        }
    }

    #[test]
    fn a_dat_shorter_than_the_projections_is_a_format_error() {
        let tmp = tempdir();
        touch(
            &tmp.join("A.dat"),
            "# StartAngle : 0\tStopAngle : 1\tStepAngle : 1\n0\t1\n",
        );
        touch(&tmp.join("A_proj/A_0001.tif"), "");
        touch(&tmp.join("A_proj/A_0002.tif"), "");
        let e = open(&tmp, "A_proj").err().unwrap();
        assert!(e.to_string().ends_with("1 angle rows for 2 frames"), "{e}");
    }

    pub(super) fn tempdir() -> PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "tomo-pal-bl7c-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }
}
