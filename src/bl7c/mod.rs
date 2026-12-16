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
use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf, Prefix};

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
    /// Folders laid out as a scan that cannot be imported, and the links
    /// [`folders`] skips: (raw, why).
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
            // Gone since listed.
            Err(_) if find(root, &raw).is_none() => {}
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
    raw_data: RawData,
}

/// Real paths a write must not reach.
#[derive(Default)]
struct RawData {
    /// The root, every scan folder met, the target of every link met and
    /// not followed that is a scan, and every folder the walk cannot read
    /// or name.
    trees: Vec<PathBuf>,
    /// The folder holding each of their step scans' `.dat`, and of a link
    /// to one whose target is missing or cannot be read as a folder, at any
    /// place met, and the folder of the file each such `.dat` is.
    dat_dirs: Vec<PathBuf>,
}

impl RawData {
    /// Scan folder `real`, or a link to one whose target is missing or
    /// cannot be read as a folder (None), met at `places` ([`chain`]).
    fn met(&mut self, places: &[PathBuf], real: Option<&Path>) {
        self.trees.extend(real.map(Path::to_owned));
        let places = places.iter().map(PathBuf::as_path).chain(real);
        for dat in places.filter_map(step_dat).filter(|d| d.is_file()) {
            let beside = dat.parent().and_then(|d| fs::canonicalize(d).ok());
            let file = fs::canonicalize(&dat).ok();
            let file_dir = file.as_deref().and_then(Path::parent).map(Path::to_owned);
            self.dat_dirs.extend(beside.into_iter().chain(file_dir));
        }
    }

    /// A new file in real folder `dir` is raw data: under the root or a scan
    /// folder, or beside a step scan's `.dat` or the file a `.dat` is.
    fn holds(&self, dir: &Path) -> bool {
        self.trees.iter().any(|t| dir.starts_with(t)) || self.dat_dirs.iter().any(|d| d == dir)
    }
}

/// A scan folder is named by its path from the root and not descended into;
/// hidden folders are skipped. Only a link in the root itself is followed,
/// to a folder off the root's line (not it, under it or above it) that is
/// no scan: a disk, walked under the link's name. A link not followed is
/// passed over when it leads onto the line of the root or of the disk it is
/// in, where the walk names each folder by its own path; else it is
/// skipped, as is a link straight to a scan folder, whose name a re-pointed
/// link would give another folder, or one its own place or a hop's tells is
/// a scan when its target is missing or cannot be read as a folder. A
/// folder two disks reach is named by neither: which name is the scan's
/// cannot be told. A folder the walk cannot read, or would walk or name but
/// for a name not UTF-8, is skipped and held whole as raw data. A name gone
/// by the time the walk looks at it is passed over.
fn folders(root: &Path) -> Result<Folders, Error> {
    let real = fs::canonicalize(root).map_err(|e| Error::Io(root.to_owned(), e))?;
    let mut w = Walk {
        root,
        real: real.clone(),
        raw_data: RawData {
            trees: vec![real.clone()],
            ..RawData::default()
        },
        scans: Vec::new(),
        skipped: Vec::new(),
    };
    w.walk(root, &real, None)?;
    let mut names: HashMap<&Path, Vec<&str>> = HashMap::new();
    for (raw, real) in &w.scans {
        names.entry(real).or_default().push(raw);
    }
    names.values_mut().for_each(|all| all.sort());
    let mut f = Folders {
        scans: Vec::new(),
        skipped: w.skipped,
        raw_data: w.raw_data,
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
    Ok(f)
}

const TO_SCAN: &str =
    "a link to a scan folder, which is named by its own path: link the folder holding it";
const TO_GONE: &str =
    "a link to a scan folder whose target is missing or cannot be read as a folder";
const NOT_TOP: &str = "only links in the raw root itself are followed: link the disk there";
const NOT_UTF8: &str = "name is not UTF-8";

struct Walk<'a> {
    root: &'a Path,
    /// The real root.
    real: PathBuf,
    raw_data: RawData,
    /// Each name of a scan folder, with its real path.
    scans: Vec<(String, PathBuf)>,
    skipped: Vec<(String, String)>,
}

impl Walk<'_> {
    /// Folder `dir`, real path `real`; `disk`: the real target of the root's
    /// link `dir` is reached through.
    fn walk(&mut self, dir: &Path, real: &Path, disk: Option<&Path>) -> Result<(), Error> {
        let root = self.root;
        // A folder listed but not entered (r--) is told by `dir/.`, not by an
        // entry, which may be gone by the time it is looked at.
        let listed = fs::read_dir(dir)
            .and_then(|it| it.collect::<Result<Vec<_>, _>>())
            .and_then(|v| fs::metadata(dir.join(".")).map(|_| v));
        let entries = match listed {
            Ok(v) => v,
            Err(e) if e.kind() == ErrorKind::NotFound && dir != root => return Ok(()),
            Err(e) if dir != root => {
                self.raw_data.trees.push(real.to_owned());
                self.skipped
                    .push((rel(root, dir), Error::Io(dir.to_owned(), e).to_string()));
                return Ok(());
            }
            Err(e) => return Err(Error::Io(dir.to_owned(), e)),
        };
        let mut names: Vec<_> = entries
            .iter()
            .map(|e| (e.file_name(), e.file_type().is_ok_and(|t| t.is_symlink())))
            .collect();
        names.sort();
        for (name, link) in names {
            let path = dir.join(&name);
            // None: a name not UTF-8, said here once.
            let raw = match name.to_str() {
                Some(n) if n.starts_with('.') => continue,
                Some(_) => Some(rel(root, &path)),
                None => {
                    let at = [rel(root, dir), name.to_string_lossy().into_owned()].join("/");
                    let at = at.trim_start_matches('/').to_owned();
                    self.skipped.push((at, NOT_UTF8.into()));
                    None
                }
            };
            // A link is read once, here, and passed over as gone if it cannot
            // be: what follows looks at its target, so one not found is missing.
            let places = if link {
                chain(&path)
            } else {
                vec![path.clone()]
            };
            if link && places.len() == 1 {
                continue;
            }
            let to = &places[places.len() - 1];
            let real = match to.is_dir().then(|| fs::canonicalize(to)) {
                Some(Ok(real)) => real,
                Some(Err(e)) if e.kind() != ErrorKind::NotFound => {
                    let why = Error::Io(path, e).to_string();
                    self.skipped.extend(raw.map(|raw| (raw, why)));
                    continue;
                }
                _ => {
                    if link && is_scan(&places, None) {
                        self.raw_data.met(&places, None);
                        self.skipped.extend(raw.map(|raw| (raw, TO_GONE.into())));
                    }
                    continue;
                }
            };
            let on_line = |top: &Path| real.starts_with(top) || top.starts_with(&real);
            let lined = on_line(&self.real) || disk.is_some_and(on_line);
            match (link, is_scan(&places, Some(&real))) {
                (false, true) => {
                    self.raw_data.met(&places, Some(&real));
                    self.scans.extend(raw.map(|raw| (raw, real)));
                }
                (false, false) => self.enter(&path, raw.is_some(), &real, disk)?,
                (true, true) => {
                    self.raw_data.met(&places, Some(&real));
                    if !lined {
                        self.skipped.extend(raw.map(|raw| (raw, TO_SCAN.into())));
                    }
                }
                _ if lined => {}
                (true, false) if dir == root => {
                    self.enter(&path, raw.is_some(), &real, Some(&real))?
                }
                (true, false) => self.skipped.extend(raw.map(|raw| (raw, NOT_TOP.into()))),
            }
        }
        Ok(())
    }

    /// Walks folder `path` if its name is UTF-8 (`named`), else holds it
    /// whole.
    fn enter(
        &mut self,
        path: &Path,
        named: bool,
        real: &Path,
        disk: Option<&Path>,
    ) -> Result<(), Error> {
        if named {
            return self.walk(path, real, disk);
        }
        self.raw_data.trees.push(real.to_owned());
        Ok(())
    }
}

/// A fly scan's metadata is in the folder `real`, or it is `<scan>_proj`
/// with `<scan>.dat` beside it at one of `places` ([`chain`]) or at `real`:
/// frames moved to another disk and linked back leave the `.dat` beside
/// the link, which tells it with that disk away (`real` None).
fn is_scan(places: &[PathBuf], real: Option<&Path>) -> bool {
    real.is_some_and(|r| r.join("metadata.txt").is_file() || r.join(DB_META).is_file())
        || places
            .iter()
            .map(PathBuf::as_path)
            .chain(real)
            .filter_map(step_dat)
            .any(|d| d.is_file())
}

/// `path`, and each place the link there leads to in turn while it is a
/// link: as many as the 40 links a path resolves through on Linux.
fn chain(path: &Path) -> Vec<PathBuf> {
    // From the real folder of the link: Windows drops a `..` by text before
    // following a junction. Without its trailing `/` (`ln -s cur/ latest`)
    // a target is read as the link it may be, not as the folder it leads to.
    let hop = |p: &PathBuf| {
        let target = fs::read_link(p).ok()?;
        let folder = undrive(fs::canonicalize(p.parent()?).ok()?);
        Some(folder.join(target.components().collect::<PathBuf>()))
    };
    std::iter::successors(Some(path.to_owned()), hop)
        .take(41)
        .collect()
}

/// `path` without the `\\?\` of a Windows verbatim drive path (`\\?\C:\…`
/// → `C:\…`), which `fs::canonicalize` gives there and in which `..` is a
/// name, not the folder above. Other paths as they are.
fn undrive(path: PathBuf) -> PathBuf {
    let mut parts = path.components();
    let Some(Component::Prefix(prefix)) = parts.next() else {
        return path;
    };
    let Prefix::VerbatimDisk(drive) = prefix.kind() else {
        return path;
    };
    let mut plain = PathBuf::from(format!("{}:\\", char::from(drive)));
    plain.extend(parts);
    plain
}

/// A fly scan folder holding the camera h5 instead of TIFFs: its metadata.
const DB_META: &str = "metadata_from_db.txt";

/// `<dir>/../<scan>.dat` for a `<scan>_proj` folder, `<scan>` UTF-8 or not.
fn step_dat(dir: &Path) -> Option<PathBuf> {
    let stem = dir.file_name()?.as_encoded_bytes().strip_suffix(b"_proj")?;
    // SAFETY: split just before UTF-8 "_proj" and joined to UTF-8 ".dat".
    let dat = unsafe { OsString::from_encoded_bytes_unchecked([stem, b".dat"].concat()) };
    Some(dir.with_file_name(dat))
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

/// The folder `raw` names under `root`, each name as its folder lists it,
/// not as the file system finds it: a Mac's and Windows's also find another
/// normalization or case. "", "." and ".." are never listed.
fn find(root: &Path, raw: &str) -> Option<PathBuf> {
    let dir = raw.split('/').try_fold(root.to_path_buf(), |dir, name| {
        let mut es = fs::read_dir(&dir).ok()?;
        es.any(|e| e.is_ok_and(|e| e.file_name() == name))
            .then(|| dir.join(name))
    });
    dir.filter(|d| d.is_dir())
}

/// The scan at `raw` under `root`, with its frame lists and angles.
pub(crate) fn open(root: &Path, raw: &str) -> Result<Layout, Error> {
    let Some(dir) = find(root, raw) else {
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

    /// Writers making a file, a folder and a scan folder under a scratch
    /// name, renaming it in and later out and away, and removing and making
    /// again a link that is a scan by the `.dat` beside it, in the root and
    /// in a folder on a linked disk: a name listed may be gone when looked
    /// at.
    #[cfg(unix)]
    #[test]
    fn a_name_gone_between_listing_and_looking_is_passed_over() {
        use std::os::unix::fs::symlink;
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let tmp = tempdir();
        let (root, work) = (tmp.join("raw"), tmp.join("away/work"));
        fly4(&root.join("fly/F_00001"));
        symlink(tmp.join("away"), root.join("disk2")).unwrap();
        for dir in [&root, &work] {
            fs::create_dir_all(dir.join("keep")).unwrap();
            touch(&dir.join("S.dat"), DAT);
        }
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let _stop = Stop(&stop);
            for dir in [&root, &work] {
                let stop = &stop;
                s.spawn(move || {
                    for i in 0usize.. {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let part = dir.join(format!(".x{i}.part"));
                        fs::write(&part, "").unwrap();
                        fs::rename(&part, dir.join(format!("x{}.h5", i % 8))).unwrap();
                        let _ = fs::remove_file(dir.join(format!("x{}.h5", (i + 4) % 8)));
                        for name in ["d", "F_"] {
                            let part = dir.join(format!(".{name}{i}.part"));
                            match name {
                                "d" => fs::create_dir_all(part.join("sub")).unwrap(),
                                _ => fly4(&part),
                            }
                            fs::rename(&part, dir.join(format!("{name}{i}"))).unwrap();
                            let Some(old) = i.checked_sub(4) else {
                                continue;
                            };
                            let gone = dir.join(format!(".{name}{i}.gone"));
                            fs::rename(dir.join(format!("{name}{old}")), &gone).unwrap();
                            fs::remove_dir_all(gone).unwrap();
                        }
                        let _ = fs::remove_file(dir.join("S_proj"));
                        symlink("keep", dir.join("S_proj")).unwrap();
                    }
                });
            }
            let out = tmp.join("away/out.h5");
            let real_work = fs::canonicalize(&work).unwrap();
            let tries: Vec<_> = (0..200)
                .map(|_| {
                    let d = discover(&root).map(|d| named(&d).1.join(" "));
                    let e = import(&root, "fly/F_00001", &out, 1, &mut |_, _| true);
                    let trees = folders(&root).unwrap().raw_data.trees;
                    let held: Vec<_> = trees
                        .into_iter()
                        .filter(|t| {
                            let t = t.strip_prefix(&real_work);
                            t.is_ok_and(|t| t.to_string_lossy().starts_with('d'))
                        })
                        .collect();
                    (
                        d.map_err(|e| e.to_string()),
                        matches!(e, Err(Error::Refused(_))),
                        held,
                    )
                })
                .collect();
            let clean = (Ok(String::new()), false, vec![]);
            let bad: Vec<_> = tries.iter().filter(|t| **t != clean).collect();
            assert!(bad.is_empty(), "{} of 200: {:?}", bad.len(), bad[0]);
        });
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
    #[cfg(any(unix, windows))]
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

    /// A four-frame step scan's frames, the [`DAT`] ones.
    #[cfg(any(unix, windows))]
    fn step_frames(dir: &Path) {
        for f in ["S_0001", "S_0002", "S_0003", "S_0004", "S_ff_0001"] {
            touch(&dir.join(format!("{f}.tif")), "");
        }
    }

    #[cfg(any(unix, windows))]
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
        symlink(&*tmp, root.join("up")).unwrap();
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
        assert_eq!(named(&d), (scans.to_vec(), vec!["Last", "fly/G_00001"]));
        assert_eq!(d.skipped[0].1, TO_SCAN);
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
            // Passed over in disk2, which holds w; skipped in the disk x.
            symlink(away.join("w"), away.join("x/y")).unwrap();
            // Its scan named by no path of its own.
            symlink(tmp.join("lone/K_00009"), root.join("Latest")).unwrap();
            let d = discover(&root).unwrap();
            let mut skipped = [
                "Latest".into(),
                format!("{other}/K_00001"),
                "disk2/x/K_00001".into(),
                format!("{other}/y"),
            ];
            skipped.sort();
            let skipped = skipped.iter().map(String::as_str).collect();
            assert_eq!(named(&d), (vec!["disk2/w/K_00002"], skipped));
            let e = listed(&root, "disk2/x/K_00001").err().unwrap();
            assert!(e.to_string().contains("are one folder"), "{e}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_below_the_root_is_passed_over_onto_a_line_and_skipped_off_it() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir();
        let (root, away, other) = (tmp.join("raw"), tmp.join("away"), tmp.join("other"));
        fly4(&root.join("2026-12/K_00001"));
        fly4(&away.join("2026-12/K_00002"));
        fly4(&other.join("K_00003"));
        symlink(root.join("2026-12"), root.join("current")).unwrap();
        symlink(away.join("2026-12"), away.join("current")).unwrap();
        symlink(&away, root.join("disk2")).unwrap();
        symlink(&other, root.join("2026-12/more")).unwrap();
        symlink(&other, away.join("a")).unwrap();
        symlink(&away, other.join("b")).unwrap();
        let d = discover(&root).unwrap();
        let scans = ["2026-12/K_00001", "disk2/2026-12/K_00002"];
        assert_eq!(named(&d), (scans.to_vec(), vec!["2026-12/more", "disk2/a"]));
        assert!(d.skipped.iter().all(|(_, why)| why == NOT_TOP), "{d:?}");
    }

    /// A link in the root to a disk holding a fly scan, and one in that disk
    /// to a `_proj` beside a `.dat`, both written up by `..` as Windows
    /// writes them relative: [`undrive`] lets the walk follow them up too.
    #[cfg(windows)]
    #[test]
    fn a_relative_windows_link_leads_up_as_windows_follows_it() {
        use std::os::windows::fs::symlink_dir;
        assert_eq!(undrive(PathBuf::from(r"\\?\C:\a\b")), Path::new(r"C:\a\b"));
        for kept in [r"\\?\UNC\srv\share\a", r"\\srv\share\a", r"C:\a"] {
            assert_eq!(undrive(PathBuf::from(kept)), Path::new(kept));
        }
        let tmp = tempdir();
        let (root, away, big) = (tmp.join("raw"), tmp.join("away"), tmp.join("big"));
        fly4(&root.join("fly").join("F_00001"));
        fly4(&away.join("K_00001"));
        fs::create_dir_all(away.join("x")).unwrap();
        touch(&big.join("S.dat"), DAT);
        step_frames(&big.join("S_proj"));
        let up = Path::new("..");
        match symlink_dir(up.join("away"), root.join("disk2")) {
            // ERROR_PRIVILEGE_NOT_HELD: no developer mode or administrator.
            Err(e) if e.raw_os_error() == Some(1314) => {
                eprintln!("skipped: {e}");
                return;
            }
            made => made.unwrap(),
        }
        let latest = up.join("..").join("big").join("S_proj");
        symlink_dir(latest, away.join("x").join("latest")).unwrap();
        let d = discover(&root).unwrap();
        let scans = vec!["disk2/K_00001", "fly/F_00001"];
        assert_eq!(named(&d), (scans, vec!["disk2/x/latest"]));
        assert_eq!(d.skipped[0].1, TO_SCAN);
        for out in [big.join("x.h5"), big.join("S_proj").join("x.h5")] {
            let e = import(&root, "fly/F_00001", &out, 1, &mut |_, _| true);
            assert!(matches!(e, Err(Error::Refused(_))), "{out:?}");
            assert!(!out.exists());
        }
    }

    /// A step scan's frames moved to another disk and linked back, its
    /// `.dat` left in place.
    #[cfg(unix)]
    #[test]
    fn a_step_scan_whose_frames_are_linked_back_is_skipped_and_kept() {
        let tmp = tempdir();
        let (root, big) = (tmp.join("raw"), tmp.join("big"));
        fly4(&root.join("fly/F_00001"));
        touch(&root.join("s/S_N3.dat"), DAT);
        step_frames(&big.join("S_N3_proj"));
        std::os::unix::fs::symlink(big.join("S_N3_proj"), root.join("s/S_N3_proj")).unwrap();
        let d = discover(&root).unwrap();
        assert_eq!(named(&d), (vec!["fly/F_00001"], vec!["s/S_N3_proj"]));
        assert_eq!(d.skipped[0].1, TO_SCAN);
        for out in [big.join("S_N3_proj/x.h5"), root.join("s/x.h5")] {
            let e = import(&root, "fly/F_00001", &out, 1, &mut |_, _| true);
            assert!(matches!(e, Err(Error::Refused(_))), "{out:?}");
            assert!(!out.exists());
        }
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

        fn pick(&mut self, from: &[usize]) -> usize {
            from[self.below(from.len())]
        }
    }

    #[cfg(unix)]
    #[derive(Clone, Copy, Debug)]
    enum To {
        Dir(usize),
        /// An earlier link.
        Link(usize),
        /// Nothing: [`Model::gone`] `k`.
        Gone(usize),
    }

    /// What a `.dat` is.
    #[cfg(unix)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Dat {
        File,
        /// A link to store file `t<k>.txt`.
        Link(usize),
        /// A link to nothing.
        Gone,
    }

    /// How a link's target is written: from node 0, or from the link's
    /// folder by `..`, or so through `via` (a link in node 0 to the root).
    #[cfg(unix)]
    #[derive(Clone, Copy, Debug)]
    enum Form {
        Abs,
        Up,
        Via,
    }

    /// Node 0 holds `top` and the disks `away` and `other`; `top` holds the
    /// raw root `raw` and no disk.
    #[cfg(unix)]
    const TOP: usize = 1;
    #[cfg(unix)]
    const RAW: usize = 2;

    /// Folders, scan folders, `.dat`s and links over three disks, by node id.
    /// A name holding U+FFFD is written with byte 0xff there instead: not
    /// UTF-8, and said with U+FFFD.
    #[cfg(unix)]
    #[derive(Debug)]
    struct Model {
        /// (parent, name, a fly scan's metadata in it)
        dirs: Vec<(Option<usize>, String, bool)>,
        /// (the folder holding it, its name, its target, how written,
        /// written ending in `/`)
        links: Vec<(usize, String, To, Form, bool)>,
        /// Missing link targets: (folder, name), `gone` or a step scan
        /// folder's name, often with its `.dat` there.
        gone: Vec<(usize, String)>,
        /// `<stem>.dat`: (its folder, stem, what it is)
        dats: Vec<(usize, String, Dat)>,
        /// Store file `t<i>.txt`, a `.dat`'s text: (its folder, the folder
        /// of link `u<i>.txt` to it the `.dat` leads through, how both
        /// links are written)
        stores: Vec<(usize, Option<usize>, Form)>,
        /// Folders holding a file `n\u{fffd}`.
        odd: Vec<usize>,
        /// Folders that cannot be listed (0o300) or entered (0o400), and
        /// that mode.
        shut: Vec<(usize, u32)>,
    }

    #[cfg(unix)]
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum Why {
        ToScan,
        ToGone,
        NotTop,
        NotUtf8,
        Shut,
        Twice,
        Other(String),
    }

    #[cfg(unix)]
    impl Why {
        fn of(text: &str) -> Why {
            match text {
                TO_SCAN => Why::ToScan,
                TO_GONE => Why::ToGone,
                NOT_TOP => Why::NotTop,
                NOT_UTF8 => Why::NotUtf8,
                t if t.ends_with("Permission denied (os error 13)") => Why::Shut,
                t if t.contains(" are one folder: ") => Why::Twice,
                t => Why::Other(t.into()),
            }
        }
    }

    #[cfg(unix)]
    fn utf8(name: &str) -> bool {
        !name.contains('\u{fffd}')
    }

    /// `path` with each U+FFFD written as byte 0xff.
    #[cfg(unix)]
    fn os(path: &str) -> PathBuf {
        use std::os::unix::ffi::OsStringExt;
        let parts: Vec<_> = path.split('\u{fffd}').map(str::as_bytes).collect();
        PathBuf::from(std::ffi::OsString::from_vec(parts.join(&0xff)))
    }

    /// The places a scan is met at, (folder, name), and the folder held
    /// whole as raw data, None for a link to a scan whose target is
    /// missing; no places for a folder held that is no scan.
    #[cfg(unix)]
    type Held<'a> = (Vec<(usize, &'a str)>, Option<usize>);

    #[cfg(unix)]
    impl Model {
        fn new(rng: &mut Rng) -> Model {
            let mut m = Model {
                dirs: vec![
                    (None, String::new(), false),
                    (Some(0), "top".into(), false),
                    (Some(TOP), "raw".into(), false),
                ],
                links: Vec::new(),
                gone: Vec::new(),
                dats: Vec::new(),
                stores: Vec::new(),
                odd: Vec::new(),
                shut: Vec::new(),
            };
            m.grow(rng, RAW, 1);
            for disk in ["away", "other"] {
                m.dirs.push((Some(0), disk.into(), false));
                m.grow(rng, m.dirs.len() - 1, 1);
            }
            let n = m.dirs.len();
            let plain: Vec<_> = (1..n).filter(|&d| !m.scan(d)).collect();
            let in_raw: Vec<_> = (1..n).filter(|&d| m.within(d, RAW)).collect();
            let raw_holders: Vec<_> = plain
                .iter()
                .copied()
                .filter(|&d| m.within(d, RAW))
                .collect();
            let off_raw: Vec<_> = plain
                .iter()
                .copied()
                .filter(|&d| !m.on_line(d, RAW))
                .collect();
            let form = |rng: &mut Rng| [Form::Abs, Form::Up, Form::Via][rng.below(3)];
            let disk = |m: &Model, mut d: usize| {
                while m.dirs[d].0.is_some_and(|p| p != 0) {
                    d = m.dirs[d].0.unwrap();
                }
                d
            };
            for i in 0..2 + rng.below(14) {
                let disk0 = m.links.first().and_then(|l| m.real(l.2));
                let in_disk: Vec<_> = plain
                    .iter()
                    .copied()
                    .filter(|&d| disk0.is_some_and(|t| m.within(d, t)))
                    .collect();
                let at = match rng.below(6) {
                    _ if i == 0 => RAW,
                    0 | 1 => RAW,
                    2 => rng.pick(&raw_holders),
                    3 if !in_disk.is_empty() => rng.pick(&in_disk),
                    _ => rng.pick(&plain),
                };
                let gone = |m: &mut Model, rng: &mut Rng| {
                    let d = [at, rng.pick(&plain)][rng.below(2)];
                    let name = match rng.below(3) {
                        0 => "gone".to_owned(),
                        _ => {
                            let stem = format!("G{i}{}", ["", "", "\u{fffd}"][rng.below(3)]);
                            if rng.below(3) > 0 {
                                m.dats.push((d, stem.clone(), Dat::File));
                            }
                            format!("{stem}_proj")
                        }
                    };
                    m.gone.push((d, name));
                    To::Gone(m.gone.len() - 1)
                };
                let to = match rng.below(10) {
                    // A disk in most seeds.
                    _ if i == 0 => To::Dir(rng.pick(&off_raw)),
                    // Through a scan's place in half of these.
                    0 | 7 => {
                        let proj = |j: &usize| m.hops(*j).iter().any(|(_, l)| l.ends_with("_proj"));
                        let proj: Vec<_> = (0..i).filter(proj).collect();
                        match rng.below(2) {
                            0 if !proj.is_empty() => To::Link(rng.pick(&proj)),
                            _ => To::Link(rng.below(i)),
                        }
                    }
                    1 => match m.real(To::Link(rng.below(i))) {
                        Some(t) => {
                            let under: Vec<_> = (0..n).filter(|&d| m.within(d, t)).collect();
                            To::Dir(rng.pick(&under))
                        }
                        None => gone(&mut m, rng),
                    },
                    2 => {
                        let mut up = at;
                        for _ in 0..rng.below(4) {
                            up = m.dirs[up].0.unwrap_or(up);
                        }
                        To::Dir(up)
                    }
                    3 => To::Dir(rng.pick(&in_raw)),
                    4 => {
                        let near: Vec<_> =
                            (1..n).filter(|&d| disk(&m, d) == disk(&m, at)).collect();
                        To::Dir(rng.pick(&near))
                    }
                    5 => To::Dir(TOP),
                    6 => gone(&mut m, rng),
                    _ => To::Dir(rng.below(n)),
                };
                let t = m.real(to);
                let tname = t.map_or(String::new(), |t| m.dirs[t].1.clone());
                let free = t.is_some_and(|t| m.dirs[t].0 != Some(at))
                    && !m.links.iter().any(|(a, l, ..)| *a == at && *l == tname);
                let name = match rng.below(4) {
                    0 | 1 if tname.ends_with("_proj") && free => tname,
                    r => format!(
                        "{}l{i}{}",
                        ["A", "e", "z"][r % 3],
                        ["", "_proj", "", "_proj", "\u{fffd}_proj", "\u{fffd}"][rng.below(6)]
                    ),
                };
                if let Some(stem) = name.strip_suffix("_proj") {
                    if rng.below(2) == 0 {
                        m.dats.push((at, stem.into(), Dat::File));
                    }
                }
                m.links.push((at, name, to, form(rng), rng.below(2) == 0));
            }
            for k in 0..m.dats.len() {
                m.dats[k].2 = match rng.below(6) {
                    0..=2 => {
                        let mid = (rng.below(2) == 0).then(|| 1 + rng.below(n - 1));
                        m.stores.push((1 + rng.below(n - 1), mid, form(rng)));
                        Dat::Link(m.stores.len() - 1)
                    }
                    3 => Dat::Gone,
                    _ => Dat::File,
                };
            }
            let plain: Vec<_> = (1..n).filter(|&d| !m.scan(d)).collect();
            let below_top: Vec<_> = plain.iter().copied().filter(|&d| d > RAW).collect();
            for _ in 0..rng.below(3) {
                m.odd.push(rng.pick(&plain));
                m.shut.push((rng.pick(&below_top), 0o300));
            }
            m.odd.sort();
            m.odd.dedup();
            m.shut.sort();
            m.shut.dedup();
            for _ in 0..rng.below(3) {
                let free: Vec<_> = below_top
                    .iter()
                    .copied()
                    .filter(|&d| m.closable(d))
                    .collect();
                if !free.is_empty() {
                    m.shut.push((rng.pick(&free), 0o400));
                }
            }
            m
        }

        /// Folder `d` may be made one that cannot be entered: it is on no
        /// other shut folder's line, and no link, hop or `.dat` leads into
        /// it.
        fn closable(&self, d: usize) -> bool {
            let into = |n: usize| n != d && self.within(n, d);
            let lined = self.shut.iter().any(|&(s, _)| self.on_line(s, d));
            let led = self.links.iter().any(|(_, _, to, ..)| match *to {
                To::Dir(j) => into(j),
                To::Link(j) => self.within(self.links[j].0, d),
                To::Gone(k) => self.within(self.gone[k].0, d),
            });
            let stored = self
                .stores
                .iter()
                .any(|&(s, mid, _)| self.within(s, d) || mid.is_some_and(|m| self.within(m, d)));
            !lined && !led && !stored
        }

        fn is_shut(&self, a: usize) -> bool {
            self.shut.iter().any(|&(s, _)| s == a)
        }

        /// Folders and scan folders under `at`, three deep at most.
        fn grow(&mut self, rng: &mut Rng, at: usize, depth: usize) {
            if depth > 3 {
                return;
            }
            for _ in 0..rng.below(4) {
                let n = self.dirs.len();
                let odd = ["", "", "", "", "", "\u{fffd}"][rng.below(6)];
                match rng.below(7) {
                    0 => self.dirs.push((Some(at), format!("K_{n}{odd}"), true)),
                    1 => {
                        self.dirs.push((Some(at), format!("S{n}{odd}_proj"), false));
                        self.dats.push((at, format!("S{n}{odd}"), Dat::File));
                    }
                    k => {
                        let name = match k {
                            2 => format!("P{n}{odd}_proj"),
                            _ => format!("d{n}{odd}"),
                        };
                        self.dirs.push((Some(at), name, false));
                        self.grow(rng, n, depth + 1);
                    }
                }
            }
        }

        /// The names from `base` down to `n`.
        fn down(&self, base: usize, n: usize) -> Vec<&str> {
            let mut v = Vec::new();
            let mut at = n;
            while at != base {
                v.push(self.dirs[at].1.as_str());
                at = self.dirs[at].0.unwrap();
            }
            v.reverse();
            v
        }

        /// Folder `n` with node 0 at `base`.
        fn path(&self, base: &Path, n: usize) -> PathBuf {
            base.join(os(&self.down(0, n).join("/")))
        }

        /// Folder `n` as a link in folder `from` with node 0 at `base`
        /// names it, written `form`.
        fn target(&self, base: &Path, from: usize, n: usize, form: Form) -> PathBuf {
            let up = |to: usize| {
                let mut p = PathBuf::from(".");
                for _ in self.down(to, from) {
                    p.push("..");
                }
                p
            };
            match form {
                Form::Abs => self.path(base, n),
                Form::Up => {
                    let mut top = from;
                    while !self.within(n, top) {
                        top = self.dirs[top].0.unwrap();
                    }
                    up(top).join(os(&self.down(top, n).join("/")))
                }
                Form::Via => up(0).join("via/../..").join(os(&self.down(0, n).join("/"))),
            }
        }

        fn build(&self, base: &Path) {
            use std::os::unix::fs::symlink;
            let path = |n: usize| self.path(base, n);
            let to = |from: usize, n: usize, form: Form| self.target(base, from, n, form);
            for n in 1..self.dirs.len() {
                let p = path(n);
                fs::create_dir_all(&p).unwrap();
                if self.dirs[n].2 {
                    fly4(&p);
                } else if self.scan(n) {
                    step_frames(&p);
                }
            }
            symlink("top/raw", base.join("via")).unwrap();
            for (k, &(s, mid, form)) in self.stores.iter().enumerate() {
                touch(&path(s).join(format!("t{k}.txt")), DAT);
                if let Some(m) = mid {
                    let file = to(m, s, form).join(format!("t{k}.txt"));
                    symlink(file, path(m).join(format!("u{k}.txt"))).unwrap();
                }
            }
            for (d, stem, is) in &self.dats {
                let p = path(*d).join(os(&format!("{stem}.dat")));
                match *is {
                    Dat::File => touch(&p, DAT),
                    Dat::Link(k) => {
                        let file = match self.stores[k] {
                            (s, None, form) => to(*d, s, form).join(format!("t{k}.txt")),
                            (_, Some(m), form) => to(*d, m, form).join(format!("u{k}.txt")),
                        };
                        symlink(file, p).unwrap()
                    }
                    Dat::Gone => symlink(p.with_file_name("gone"), p).unwrap(),
                }
            }
            for &d in &self.odd {
                touch(&path(d).join(os("n\u{fffd}")), "");
            }
            for (at, name, target, form, slash) in &self.links {
                let mut target = match *target {
                    To::Dir(j) => to(*at, j, *form),
                    To::Link(j) => to(*at, self.links[j].0, *form).join(os(&self.links[j].1)),
                    To::Gone(k) => to(*at, self.gone[k].0, *form).join(os(&self.gone[k].1)),
                }
                .into_os_string();
                if *slash {
                    target.push("/");
                }
                symlink(target, path(*at).join(os(name))).unwrap();
            }
        }

        /// `a` is `b` or under it.
        fn within(&self, a: usize, b: usize) -> bool {
            a == b || self.dirs[a].0.is_some_and(|p| self.within(p, b))
        }

        fn on_line(&self, a: usize, b: usize) -> bool {
            self.within(a, b) || self.within(b, a)
        }

        /// The folder `to` leads to, if any.
        fn real(&self, to: To) -> Option<usize> {
            match to {
                To::Dir(j) => Some(j),
                To::Link(j) => self.real(self.links[j].2),
                To::Gone(_) => None,
            }
        }

        /// `<stem>_proj` in folder `dir` has `<stem>.dat` beside it.
        fn dat_beside(&self, dir: usize, name: &str) -> bool {
            let stem = name.strip_suffix("_proj");
            self.dats
                .iter()
                .any(|(d, s, is)| *d == dir && Some(s.as_str()) == stem && *is != Dat::Gone)
        }

        fn scan(&self, n: usize) -> bool {
            let (parent, name, fly) = &self.dirs[n];
            *fly || parent.is_some_and(|p| self.dat_beside(p, name))
        }

        /// The places link `i` leads through, (folder, name), its own first,
        /// and the missing one it ends at.
        fn hops(&self, i: usize) -> Vec<(usize, &str)> {
            let (at, name, to, ..) = &self.links[i];
            let mut v = vec![(*at, name.as_str())];
            match *to {
                To::Dir(_) => {}
                To::Link(j) => v.extend(self.hops(j)),
                To::Gone(k) => v.push((self.gone[k].0, self.gone[k].1.as_str())),
            }
            v
        }

        /// Link `i` is a scan at its target's place or at one it leads
        /// through.
        fn link_scan(&self, i: usize) -> bool {
            let to = self.links[i].2;
            let mut hops = self.hops(i).into_iter();
            self.real(to).is_some_and(|t| self.scan(t))
                || hops.any(|(at, name)| self.dat_beside(at, name))
        }

        /// The walk of `base` lists folder `a`: `base` itself or a folder in
        /// one it lists, that can be listed and entered, is no scan and has
        /// a UTF-8 name.
        fn read(&self, base: usize, a: usize) -> bool {
            let shut = self.is_shut(a);
            if a == base {
                return !shut;
            }
            self.seen(base, a) && utf8(&self.dirs[a].1) && !shut && !self.scan(a)
        }

        /// The walk of `base` meets `n`, in a folder it lists.
        fn seen(&self, base: usize, n: usize) -> bool {
            n != base && self.dirs[n].0.is_some_and(|p| self.read(base, p))
        }

        /// (scans, skipped) by the rule, in name order. Walked are the root
        /// and, under the name of each link in the root to a folder off the
        /// root's line that is no scan, that folder: a disk. Every scan
        /// folder met in one is found by its path there; every other link
        /// met in one is passed over onto the line of the root or of that
        /// disk, else skipped; one that leads to nothing is passed over
        /// unless it is a scan. A scan folder found by two names is skipped
        /// by both. Every name met that is not UTF-8 is skipped for that
        /// alone; a folder it names that would be walked is held whole, as
        /// is one that cannot be listed or entered. Last, what is held: each
        /// scan folder met, each link met that is a scan, and those folders.
        fn expected(&self) -> (Vec<String>, Vec<(String, Why)>, Vec<Held<'_>>) {
            let mut walked = vec![(RAW, String::new())];
            let (mut skipped, mut held) = (Vec::new(), Vec::new());
            for (i, (at, name, to, ..)) in self.links.iter().enumerate() {
                if *at != RAW {
                    continue;
                }
                if !utf8(name) {
                    skipped.push((name.clone(), Why::NotUtf8));
                }
                let scan = self.link_scan(i);
                if scan {
                    held.push((self.hops(i), self.real(*to)));
                }
                let Some(t) = self.real(*to) else {
                    if scan && utf8(name) {
                        skipped.push((name.clone(), Why::ToGone));
                    }
                    continue;
                };
                match (self.on_line(t, RAW), scan, utf8(name)) {
                    (false, true, true) => skipped.push((name.clone(), Why::ToScan)),
                    (false, false, true) => walked.push((t, name.clone())),
                    (false, false, false) => held.push((vec![], Some(t))),
                    _ => {}
                }
            }
            let mut found = Vec::new();
            for (base, top) in &walked {
                let name = |n: usize, last: &str| {
                    let parts = [top.as_str()].into_iter().chain(self.down(*base, n));
                    let parts: Vec<_> = parts.chain([last]).filter(|p| !p.is_empty()).collect();
                    parts.join("/")
                };
                if !self.read(*base, *base) {
                    skipped.push((top.clone(), Why::Shut));
                    held.push((vec![], Some(*base)));
                }
                for n in 0..self.dirs.len() {
                    if !self.seen(*base, n) {
                        continue;
                    }
                    let (parent, dname, _) = &self.dirs[n];
                    if !utf8(dname) {
                        skipped.push((name(n, ""), Why::NotUtf8));
                    }
                    if self.scan(n) {
                        held.push((vec![(parent.unwrap(), dname.as_str())], Some(n)));
                        if utf8(dname) {
                            found.push((name(n, ""), n));
                        }
                    } else if !utf8(dname) {
                        held.push((vec![], Some(n)));
                    } else if self.is_shut(n) {
                        skipped.push((name(n, ""), Why::Shut));
                        held.push((vec![], Some(n)));
                    }
                }
                for &a in &self.odd {
                    if self.read(*base, a) {
                        skipped.push((name(a, "n\u{fffd}"), Why::NotUtf8));
                    }
                }
                for (d, stem, _) in &self.dats {
                    if !utf8(stem) && self.read(*base, *d) {
                        skipped.push((name(*d, &format!("{stem}.dat")), Why::NotUtf8));
                    }
                }
                for (i, (at, lname, to, ..)) in self.links.iter().enumerate() {
                    if *at == RAW || !self.read(*base, *at) {
                        continue;
                    }
                    if !utf8(lname) {
                        skipped.push((name(*at, lname), Why::NotUtf8));
                    }
                    let scan = self.link_scan(i);
                    if scan {
                        held.push((self.hops(i), self.real(*to)));
                    }
                    let Some(t) = self.real(*to) else {
                        if scan && utf8(lname) {
                            skipped.push((name(*at, lname), Why::ToGone));
                        }
                        continue;
                    };
                    if utf8(lname) && !self.on_line(t, RAW) && !self.on_line(t, *base) {
                        let why = if scan { Why::ToScan } else { Why::NotTop };
                        skipped.push((name(*at, lname), why));
                    }
                }
            }
            let mut scans = Vec::new();
            for (name, n) in &found {
                match found.iter().filter(|(_, m)| m == n).count() {
                    1 => scans.push(name.clone()),
                    _ => skipped.push((name.clone(), Why::Twice)),
                }
            }
            scans.sort();
            skipped.sort();
            (scans, skipped, held)
        }

        /// A new file in folder `dir` is raw data by the rule: under the
        /// root or a folder `held`, or beside a step scan's `.dat` at a place
        /// a scan is met at or the file such a `.dat` links to.
        fn raw(&self, held: &[Held], dir: usize) -> bool {
            let places = held.iter().flat_map(|(hops, t)| {
                let at = t.and_then(|t| Some((self.dirs[t].0?, self.dirs[t].1.as_str())));
                hops.iter().copied().chain(at)
            });
            let mut dats = places.flat_map(|(d, name)| {
                let stem = name.strip_suffix("_proj");
                let at = move |(dd, s, is): &&(usize, String, Dat)| {
                    *dd == d && Some(s.as_str()) == stem && *is != Dat::Gone
                };
                self.dats.iter().filter(at)
            });
            self.within(dir, RAW)
                || held
                    .iter()
                    .any(|&(_, t)| t.is_some_and(|t| self.within(dir, t)))
                || dats.any(|(d, _, is)| {
                    *d == dir || matches!(is, Dat::Link(k) if self.stores[*k].0 == dir)
                })
        }
    }

    #[cfg(unix)]
    #[test]
    fn discover_and_raw_data_follow_the_rule_on_random_linked_trees() {
        for seed in 0..2000 {
            let rng = &mut Rng(seed);
            let mut m = Model::new(rng);
            let tmp = tempdir();
            m.build(&tmp);
            let _shut = Shut::new(
                m.shut
                    .iter()
                    .map(|&(n, mode)| (m.path(&tmp, n), mode))
                    .collect(),
            );
            // Root lists and enters them all the same.
            let open = |p: PathBuf| fs::read_dir(&p).and(fs::metadata(p.join(".")));
            let shut = std::mem::take(&mut m.shut).into_iter();
            m.shut = shut
                .filter(|&(n, _)| open(m.path(&tmp, n)).is_err())
                .collect();
            let root = tmp.join(["top/raw", "via"][seed as usize % 2]);
            let d = discover(&root).unwrap();
            let scans: Vec<_> = d.scans.iter().map(|s| s.raw.clone()).collect();
            let skipped: Vec<_> = d
                .skipped
                .iter()
                .map(|(raw, why)| (raw.clone(), Why::of(why)))
                .collect();
            let (want_scans, want_skipped, held) = m.expected();
            assert_eq!(
                (scans, skipped),
                (want_scans, want_skipped),
                "seed {seed}: {m:?}"
            );
            let raw_data = folders(&root).unwrap().raw_data;
            let real = fs::canonicalize(&*tmp).unwrap();
            for n in 1..m.dirs.len() {
                let want = m.raw(&held, n);
                let got = raw_data.holds(&m.path(&real, n));
                assert_eq!(got, want, "seed {seed}: {n} {m:?}");
            }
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

    /// Folders given a mode that shuts them, 0o755 again when this is
    /// dropped, before their [`TempDir`] is removed.
    #[cfg(unix)]
    pub(super) struct Shut(Vec<(PathBuf, u32)>);

    #[cfg(unix)]
    impl Shut {
        pub(super) fn new(dirs: Vec<(PathBuf, u32)>) -> Shut {
            use std::os::unix::fs::PermissionsExt;
            let shut = Shut(dirs);
            for (d, mode) in &shut.0 {
                fs::set_permissions(d, fs::Permissions::from_mode(*mode)).unwrap();
            }
            shut
        }
    }

    #[cfg(unix)]
    impl Drop for Shut {
        fn drop(&mut self) {
            use std::os::unix::fs::PermissionsExt;
            for (d, _) in &self.0 {
                let _ = fs::set_permissions(d, fs::Permissions::from_mode(0o755));
            }
        }
    }

    /// A folder of its own under the system's, removed with this.
    pub(super) struct TempDir(PathBuf);

    impl std::ops::Deref for TempDir {
        type Target = Path;
        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    pub(super) fn tempdir() -> TempDir {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "tomo-pal-bl7c-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        TempDir(d)
    }
}
