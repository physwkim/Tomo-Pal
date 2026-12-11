//! The camera's own h5 files: 16-bit frames, frames × rows × columns, in
//! `entry/data/data` (areaDetector's NDFileHDF5 layout). The frames carry no
//! angle: `NDAttributes/SampleRotation` is 0 throughout.

use std::path::Path;

use rust_hdf5::{DatatypeMessage, FileLocking, H5Dataset, H5File};

use super::{h5_dims, Error};

pub(crate) const DATA: &str = "entry/data/data";

/// `(frames, rows, columns)` of the camera file at `path`.
pub(crate) fn frames(path: &Path) -> Result<(usize, usize, usize), Error> {
    let f = open(path)?;
    let ds = f.dataset(DATA).map_err(|e| Error::H5(path.to_owned(), e))?;
    shape(path, &ds)
}

/// Frames `i0..i0 + k` of the file at `path`, back to back, refused unless
/// its frames are `h`×`w`.
pub(crate) fn read(
    path: &Path,
    i0: usize,
    k: usize,
    (h, w): (usize, usize),
) -> Result<Vec<u16>, Error> {
    let f = open(path)?;
    let h5 = |e| Error::H5(path.to_owned(), e);
    let ds = f.dataset(DATA).map_err(h5)?;
    let (_, fh, fw) = shape(path, &ds)?;
    if (fh, fw) != (h, w) {
        return Err(Error::Format(
            path.to_owned(),
            format!("{fh}x{fw}, not {h}x{w} as the first projection"),
        ));
    }
    ds.read_slice::<u16>(&h5_dims([i0, 0, 0]), &h5_dims([k, h, w]))
        .map_err(h5)
}

/// Read only, and not refused where the file system takes no lock (a NAS):
/// the camera's files are never written here.
fn open(path: &Path) -> Result<H5File, Error> {
    H5File::options()
        .locking(FileLocking::from_env_or(FileLocking::BestEffort))
        .open(path)
        .map_err(|e| Error::H5(path.to_owned(), e))
}

fn shape(path: &Path, ds: &H5Dataset) -> Result<(usize, usize, usize), Error> {
    let format = |why: String| Error::Format(path.to_owned(), why);
    let s = ds.shape().map_err(|e| Error::H5(path.to_owned(), e))?;
    let [n, h, w] = s[..] else {
        return Err(format(format!(
            "{DATA} is {:?}, not frames x rows x columns",
            s
        )));
    };
    match ds.datatype().map_err(|e| Error::H5(path.to_owned(), e))? {
        DatatypeMessage::FixedPoint {
            size: 2,
            signed: false,
            ..
        } => Ok((n as usize, h as usize, w as usize)),
        t => Err(format(format!("{DATA} holds {t}, not 16-bit unsigned"))),
    }
}
