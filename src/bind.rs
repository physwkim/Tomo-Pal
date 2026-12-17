//! tomoxide's alignment steps for `tomo_pal._core`.
//!
//! Arrays cross as numpy, results with fields as JSON (as the bl7c bindings
//! do). Every call that reads a file or computes releases the GIL. CUDA work
//! runs inside a `Devices` block, on its devices.

use std::borrow::Cow;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Mutex;

use ndarray::{s, Array2, Array3, ArrayBase, ArrayView3, Axis, Data, Dimension, Slice};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use serde_json::{json, Value};
use tomoxide::align::PreppedStack;
use tomoxide::backend::Backend;
use tomoxide::config::Config;
use tomoxide::cuda::LaminoTileFn;
use tomoxide::io::DatasetReader;
use tomoxide::pipeline::PrepOptions;
use tomoxide::prep::alignment::{warp_frames as warp, FrameAffine};
use tomoxide::recon::center::{SampleBand, SweepVerdict, TiltFocus};
use tomoxide::xanes::{magnification_corr_factors, MagnificationParams};
use tomoxide::{
    Angles, Beam, Center, CpuBackend, CudaBackend, Dataset, Detector, Error, Geometry, Layout,
    PhaseMethod, StripeMethod, Tomo, Volume,
};

use crate::prep;
use crate::python::{Refused, TomoPalError};

fn tomoxide_err(e: Error) -> PyErr {
    match e {
        Error::InvalidParam(why) => Refused::new_err(why),
        e => TomoPalError::new_err(e.to_string()),
    }
}

thread_local! {
    /// How many `Devices` blocks this thread is inside.
    static HELD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// CUDA work of this thread, and of the threads tomoxide starts for it, on
/// CUDA devices `devices` through a `with` block: the dispatcher's, around a
/// GPU op on the GPUs it holds. GPU work outside one is refused, as it would
/// run on a GPU nothing holds.
#[pyclass(unsendable, module = "tomo_pal._core")]
struct Devices {
    devices: Vec<i32>,
    scope: Option<tomoxide::cuda::DeviceScope>,
}

#[pymethods]
impl Devices {
    #[new]
    fn new(devices: Vec<i32>) -> Self {
        Devices {
            devices,
            scope: None,
        }
    }

    fn __enter__(mut slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        if slf.scope.is_some() {
            return Err(TomoPalError::new_err("a Devices block is entered once"));
        }
        // A device's first use makes its context, seconds on a busy machine:
        // not with the GIL held.
        let devices = slf.devices.clone();
        slf.py()
            .detach(|| tomoxide::cuda::DeviceScope::enter(&devices).map(drop))
            .map_err(tomoxide_err)?;
        slf.scope = Some(tomoxide::cuda::DeviceScope::enter(&slf.devices).map_err(tomoxide_err)?);
        HELD.set(HELD.get() + 1);
        Ok(slf)
    }

    fn __exit__(
        &mut self,
        _ty: Option<Bound<'_, PyAny>>,
        _value: Option<Bound<'_, PyAny>>,
        _tb: Option<Bound<'_, PyAny>>,
    ) {
        if self.scope.take().is_some() {
            HELD.set(HELD.get() - 1);
        }
    }
}

/// Refused outside a `Devices` block.
fn held_gpu() -> PyResult<()> {
    if HELD.get() == 0 {
        return Err(TomoPalError::new_err(
            "GPU work runs in a GPU op, on the GPU the op holds",
        ));
    }
    Ok(())
}

// numpy's ndarray is not tomoxide's, so arrays cross by value.
fn numpy<'py, S: Data<Elem = f32>, D: Dimension>(
    py: Python<'py>,
    a: &ArrayBase<S, D>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = a.shape().to_vec();
    Ok(PyArray1::from_vec(py, a.iter().copied().collect())
        .reshape(shape)?
        .into_any())
}

fn array2(a: &PyReadonlyArray2<f32>) -> Array2<f32> {
    let v = a.as_array();
    Array2::from_shape_vec(v.dim(), v.iter().copied().collect()).expect("its own elements")
}

/// Projections `indices` of DXchange `path`, flat/dark corrected and −log,
/// `[len(indices), nz, nx]` float32.
#[pyfunction]
fn prep_frames<'py>(
    py: Python<'py>,
    path: PathBuf,
    indices: Vec<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let a = py
        .detach(|| prep::frames(&path, &indices))
        .map_err(tomoxide_err)?;
    numpy(py, &a)
}

/// `(dark, flat, drift, weight)` of DXchange `path`: projection `p`'s flat
/// field is `flat + weight[p]·drift`, a zero drift when its flats are one set.
#[pyfunction]
fn flat_field<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyTuple>> {
    let f = py
        .detach(|| prep::flat_field(&path))
        .map_err(tomoxide_err)?;
    let weight = ndarray::Array1::from(f.weight);
    PyTuple::new(
        py,
        [
            numpy(py, &f.dark)?,
            numpy(py, &f.flat)?,
            numpy(py, &f.drift)?,
            numpy(py, &weight)?,
        ],
    )
}

/// The mean of every `step`th prepped projection of `path`, `[nz, nx]`.
#[pyfunction]
fn mean_projection<'py>(
    py: Python<'py>,
    path: PathBuf,
    step: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let a = py
        .detach(|| prep::mean_projection(&path, step))
        .map_err(tomoxide_err)?;
    numpy(py, &a)
}

/// JSON `{center, prominence, trustworthy}` of the rings in a mean
/// projection, or in a band of its rows.
#[pyfunction]
fn rings_from_mean(py: Python<'_>, mean: PyReadonlyArray2<f32>) -> PyResult<String> {
    let m = array2(&mean);
    let r = py
        .detach(|| tomoxide::recon::center::find_center_rings_from_mean(m.view(), &CpuBackend))
        .map_err(tomoxide_err)?;
    Ok(
        json!({"center": r.center, "prominence": r.prominence, "trustworthy": r.trustworthy})
            .to_string(),
    )
}

/// `(dy, dx)` that moves `moving` onto `reference`, to `1/upsample` px.
#[pyfunction]
fn register_shift(
    py: Python<'_>,
    reference: PyReadonlyArray2<f32>,
    moving: PyReadonlyArray2<f32>,
    upsample: f64,
) -> PyResult<(f64, f64)> {
    let (r, m) = (array2(&reference), array2(&moving));
    py.detach(|| tomoxide::recon::center::register_shift(&r, &m, &CpuBackend, upsample))
        .map_err(tomoxide_err)
}

/// `moving` registered onto `fixed`, both `[z, y, x]`, by
/// `register::register`: its result as JSON and its field, components
/// `(x, y, z)`, `[3, z, y, x]` over `lattice` `(x, y, z)`.
#[pyfunction]
fn register_volume<'py>(
    py: Python<'py>,
    fixed: PyReadonlyArray3<f32>,
    moving: PyReadonlyArray3<f32>,
    levels: [f64; 2],
    mesh: [usize; 3],
    lattice: [usize; 3],
) -> PyResult<(String, Bound<'py, PyAny>)> {
    let (f, m) = (array3(&fixed), array3(&moving));
    let r = py
        .detach(|| crate::register::register(f.view(), m.view(), levels, mesh, lattice))
        .map_err(TomoPalError::new_err)?;
    let field =
        PyArray1::from_vec(py, r.field.clone()).reshape([3, lattice[2], lattice[1], lattice[0]])?;
    Ok((
        serde_json::to_string(&r).expect("plain data"),
        field.into_any(),
    ))
}

/// `v` `[z, y, x]`, each voxel the median of the `size`-voxel cube about it,
/// the volume folded at its ends: scipy's `median_filter(v, size)`. With
/// `mask` among its non-zero voxels alone, NaN off it. CUDA.
#[pyfunction]
#[pyo3(signature = (v, mask, size))]
fn median3d<'py>(
    py: Python<'py>,
    v: PyReadonlyArray3<f32>,
    mask: Option<PyReadonlyArray3<u8>>,
    size: usize,
) -> PyResult<Bound<'py, PyAny>> {
    held_gpu()?;
    let v = array3(&v);
    let mask = mask.map(|m| {
        let m = m.as_array();
        Array3::from_shape_vec(m.dim(), m.iter().copied().collect()).expect("its own elements")
    });
    let out = py
        .detach(|| tomoxide::cuda::median3d(v.view(), mask.as_ref().map(|m| m.view()), size))
        .map_err(tomoxide_err)?;
    numpy(py, &out)
}

fn array3(a: &PyReadonlyArray3<f32>) -> Array3<f32> {
    let v = a.as_array();
    Array3::from_shape_vec(v.dim(), v.iter().copied().collect()).expect("its own elements")
}

/// `band` `[nb, n, n]`, slices `z0..z0+nb` of a volume `depth` slices deep
/// at `tilt_deg` (`None` is parallel beam), held on the GPU for `project`.
/// CUDA.
#[pyclass(frozen, module = "tomo_pal._core")]
struct LaminoReprojector(tomoxide::cuda::LaminoReprojector);

#[pymethods]
impl LaminoReprojector {
    #[new]
    fn new(
        py: Python<'_>,
        band: PyReadonlyArray3<f32>,
        z0: usize,
        depth: usize,
        tilt_deg: Option<f32>,
        center: f32,
        rows: usize,
    ) -> PyResult<Self> {
        held_gpu()?;
        let b = array3(&band);
        // Parallel beam projects as tilt 0: `depth` is given, not derived.
        let tilt_deg = tilt_deg.unwrap_or(0.0);
        py.detach(|| {
            tomoxide::cuda::LaminoReprojector::new(b.view(), z0, depth, tilt_deg, center, rows)
        })
        .map(LaminoReprojector)
        .map_err(tomoxide_err)
    }

    /// The frames a laminography reconstruction at `center` (detector
    /// column) and `tilt_deg` reads the band from, `[len(theta_deg), rows, n]`.
    fn project<'py>(&self, py: Python<'py>, theta_deg: Vec<f32>) -> PyResult<Bound<'py, PyAny>> {
        let theta: Vec<f32> = theta_deg.iter().map(|t| t.to_radians()).collect();
        let a = py.detach(|| self.0.project(&theta)).map_err(tomoxide_err)?;
        numpy(py, &a)
    }

    /// Per projection of `stack`, at its own angle: the band's frame dotted
    /// with the projection's derivative along the columns and along the rows,
    /// each filtered with `recipe`'s filter as a reconstruction filters it.
    /// `[nproj, 2]` float64, columns first. With the band a score's derivative
    /// over the band, this is the score's derivative over each projection's
    /// shift, in `stack`'s pixels, through back-projection at unit gain.
    fn shift_gradient<'py>(
        &self,
        py: Python<'py>,
        stack: &Stack,
        recipe: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let filter = config(recipe)?
            .recon_params()
            .map_err(tomoxide_err)?
            .filter_name;
        let theta = stack.0.geometry(0.0, None).angles.0;
        let g = py
            .detach(|| {
                let frames = stack.0.data().as_layout(Layout::Projection);
                self.0.shift_gradient(&theta, frames.array.view(), filter)
            })
            .map_err(tomoxide_err)?;
        Ok(PyArray1::from_vec(py, g.iter().copied().collect())
            .reshape(g.dim())?
            .into_any())
    }
}

/// A band of a stack's reconstruction held on the GPU by
/// `Stack.band_focus`, scored for per-projection shifts and a centre. CUDA.
#[pyclass(frozen, module = "tomo_pal._core")]
struct BandFocus(Mutex<tomoxide::cuda::LaminoBandFocus>);

#[pymethods]
impl BandFocus {
    /// Each band slice's focus with projection `t` moved by `(dy[t], dx[t])`
    /// and the axis at detector column `center`.
    fn profile(
        &self,
        py: Python<'_>,
        dy: Vec<f32>,
        dx: Vec<f32>,
        center: f32,
    ) -> PyResult<Vec<f64>> {
        py.detach(|| self.held()?.profile(&dy, &dx, center))
            .map_err(tomoxide_err)
    }

    /// The band `profile` scores, `[slices, n, n]`.
    fn band<'py>(
        &self,
        py: Python<'py>,
        dy: Vec<f32>,
        dx: Vec<f32>,
        center: f32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let b = py
            .detach(|| self.held()?.band(&dy, &dx, center))
            .map_err(tomoxide_err)?;
        numpy(py, &b)
    }

    /// `(profile, shift, center)`: the profile as `profile` gives it, and
    /// its mean's derivatives by each projection's shift, `[nproj, 2]`
    /// float64 with dx first, and by the centre.
    fn gradient<'py>(
        &self,
        py: Python<'py>,
        dy: Vec<f32>,
        dx: Vec<f32>,
        center: f32,
    ) -> PyResult<(Vec<f64>, Bound<'py, PyAny>, f64)> {
        let g = py
            .detach(|| self.held()?.gradient(&dy, &dx, center))
            .map_err(tomoxide_err)?;
        let shift = PyArray1::from_vec(py, g.shift.iter().copied().collect())
            .reshape(g.shift.dim())?
            .into_any();
        Ok((g.profile, shift, g.center))
    }
}

impl BandFocus {
    fn held(&self) -> Result<std::sync::MutexGuard<'_, tomoxide::cuda::LaminoBandFocus>, Error> {
        self.0
            .lock()
            .map_err(|_| Error::Backend("band focus: an earlier evaluation panicked".into()))
    }
}

/// `frames` `[k, y, x]` each moved by its `(dy, dx)` and all by `roll_deg`:
/// what sat at `o + (dy, dx)` of the rolled frame lands at `o`. The roll is
/// scipy's `rotate(f, roll_deg, reshape=False)` with order 3 and mode
/// nearest; the shift is a phase ramp on the spectrum, which blurs nothing.
#[pyfunction]
fn move_frames<'py>(
    py: Python<'py>,
    frames: PyReadonlyArray3<f32>,
    dy: Vec<f32>,
    dx: Vec<f32>,
    roll_deg: f32,
) -> PyResult<Bound<'py, PyAny>> {
    let mut t = Tomo::new(array3(&frames), Layout::Projection);
    py.detach(|| tomoxide::prep::alignment::move_frames(&mut t, &dy, &dx, roll_deg))
        .map_err(tomoxide_err)?;
    numpy(py, &t.array)
}

/// `frames` each resampled by its own affine map, `out[o] = in[a[k]·o + t[k]]`
/// on (row, col): tomoxide's `warp_frames`, scipy's `affine_transform` with
/// `order=3, mode='nearest'`. `a` is `[k, 2, 2]`, `t` `[k, 2]`.
#[pyfunction]
fn warp_frames<'py>(
    py: Python<'py>,
    frames: PyReadonlyArray3<f32>,
    a: PyReadonlyArray3<f64>,
    t: PyReadonlyArray2<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let (a, t) = (a.as_array(), t.as_array());
    if a.shape()[1..] != [2, 2] || t.shape()[1] != 2 || a.shape()[0] != t.shape()[0] {
        return Err(Refused::new_err(format!(
            "warp_frames: a {:?} and t {:?}, not [k, 2, 2] and [k, 2]",
            a.shape(),
            t.shape()
        )));
    }
    let maps: Vec<FrameAffine> = a
        .outer_iter()
        .zip(t.outer_iter())
        .map(|(a, t)| FrameAffine {
            a: [[a[[0, 0]], a[[0, 1]]], [a[[1, 0]], a[[1, 1]]]],
            t: [t[0], t[1]],
        })
        .collect();
    let mut f = Tomo::new(array3(&frames), Layout::Projection);
    py.detach(|| warp(&mut f, &maps)).map_err(tomoxide_err)?;
    numpy(py, &f.array)
}

/// Each of `energies_ev`, sorted ascending, by tomoxide's zone-plate
/// magnification correction factor at nominal `magnification`: normalised to
/// the lowest energy, the one the magnification is stated at.
#[pyfunction]
fn magnification_factors(energies_ev: Vec<f64>, magnification: f64) -> PyResult<Vec<f64>> {
    if !magnification.is_finite() || magnification <= 1.0 {
        return Err(Refused::new_err(format!(
            "magnification {magnification}: not above 1"
        )));
    }
    if energies_ev.iter().any(|e| !e.is_finite() || *e <= 0.0)
        || energies_ev.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(Refused::new_err("energies_ev: not positive and ascending"));
    }
    let p = MagnificationParams {
        magnification,
        ..MagnificationParams::default()
    };
    Ok(magnification_corr_factors(&energies_ev, &p))
}

/// `recipe`, JSON of tomoxide `Config` fields, read as `tomoxide recon
/// --config` reads its file. A field Config lacks is refused: serde drops it,
/// so a misspelt one would run on its default.
fn config(recipe: &str) -> PyResult<Config> {
    let bad = |e: serde_json::Error| Refused::new_err(format!("recipe: {e}"));
    let v: Value = serde_json::from_str(recipe).map_err(bad)?;
    let known = serde_json::to_value(Config::default()).expect("plain data");
    let (Some(given), Some(known)) = (v.as_object(), known.as_object()) else {
        return Err(Refused::new_err("recipe: not a table of Config fields"));
    };
    if let Some(k) = given.keys().find(|k| !known.contains_key(*k)) {
        return Err(Refused::new_err(format!(
            "recipe: tomoxide Config has no field {k}"
        )));
    }
    let c: Config = serde_json::from_value(v).map_err(bad)?;
    c.algorithm()
        .and(c.recon_params())
        .and(c.prep())
        .and(c.ring().map(drop))
        .map_err(tomoxide_err)?;
    Ok(c)
}

/// Every tomoxide `Config` field as `recipe` (JSON of some of them) sets it,
/// as JSON; refused as a reconstruction would refuse it: an unknown field, an
/// algorithm chain, a bad name or value.
#[pyfunction]
fn recipe_config(recipe: &str) -> PyResult<String> {
    Ok(serde_json::to_string(&config(recipe)?).expect("plain data"))
}

/// Output rows of a laminography reconstruction of `height` detector rows at
/// `tilt_deg`.
#[pyfunction]
fn lamino_depth(height: usize, tilt_deg: f32) -> usize {
    tomoxide::cuda::lamino_recon_height(height, tilt_deg)
}

/// Rows `z` of a `depth_from`-deep volume at `tilt_from`, carried into the
/// `depth_to`-deep volume at `tilt_to` through the detector rows. A `None`
/// tilt is parallel beam, the tilt-0 case.
#[pyfunction]
fn band_at(
    z: (usize, usize),
    depth_from: usize,
    tilt_from: Option<f32>,
    tilt_to: Option<f32>,
    depth_to: usize,
) -> (usize, usize) {
    SampleBand {
        z,
        tilt_deg: tilt_from.unwrap_or(0.0),
    }
    .at(depth_from, tilt_to.unwrap_or(0.0), depth_to)
}

/// JSON `{depth, r_lateral, radius, full_z}` of the disk every projection saw
/// in a reconstruction of a `width` × `height` detector at `center` and
/// `tilt_deg` (`None` is parallel beam): `radius[z]` per output row, `full_z`
/// the inclusive rows whose whole `r_lateral` disk is valid, or null.
#[pyfunction]
#[pyo3(signature = (width, height, center, tilt_deg=None))]
fn valid_fov(width: usize, height: usize, center: f32, tilt_deg: Option<f32>) -> PyResult<String> {
    let (depth, beam) = match tilt_deg {
        Some(t) => (lamino_depth(height, t), Beam::laminography(t)),
        None => (height, Beam::Parallel),
    };
    let geom = Geometry {
        angles: Angles(vec![]),
        center: Center::Scalar(center),
        beam,
        detector: Detector {
            width,
            height,
            pixel_size: 1.0,
        },
    };
    let f = geom.valid_fov(depth).map_err(tomoxide_err)?;
    Ok(
        json!({"depth": depth, "r_lateral": f.r_lateral, "radius": f.radius,
               "full_z": f.full_z()})
        .to_string(),
    )
}

/// The focus of every slice of `vol` along axis 0: its gradient energy inside
/// a 0.92-FOV disk, weighed by how much more concentrated the gradient is
/// than white noise's, the score the tilt scan and center sweep rank by.
#[pyfunction]
fn focus_by_z(py: Python<'_>, vol: PyReadonlyArray3<f32>) -> Vec<f64> {
    let v = array3(&vol);
    py.detach(|| tomoxide::recon::center::focus_by_z(v.view()))
}

/// `center ± half_width` in steps of `step`, `center` included.
#[pyfunction]
fn grid(center: f32, half_width: f32, step: f32) -> Vec<f32> {
    tomoxide::align::grid(center, half_width, step)
}

/// JSON `{kind, index, value, rivals: [{index, value, prominence, deficit}]}`
/// of a sweep's focus curve; `kind` is resolved, railed, ambiguous or flat.
#[pyfunction]
fn judge_sweep(cands: Vec<f32>, score: Vec<f64>) -> PyResult<String> {
    let v = tomoxide::recon::center::judge_sweep(&cands, &score).ok_or_else(|| {
        Refused::new_err(format!(
            "a sweep of {} candidates and {} scores",
            cands.len(),
            score.len()
        ))
    })?;
    let (kind, index, value, rivals) = match v {
        SweepVerdict::Resolved { index, value } => ("resolved", index, value, vec![]),
        SweepVerdict::Railed { index, value } => ("railed", index, value, vec![]),
        SweepVerdict::Flat { index, value } => ("flat", index, value, vec![]),
        SweepVerdict::Ambiguous {
            index,
            value,
            rivals,
        } => ("ambiguous", index, value, rivals),
    };
    let rivals: Vec<Value> = rivals
        .iter()
        .map(|r| {
            json!({"index": r.index, "value": r.value, "prominence": r.prominence,
                   "deficit": r.deficit})
        })
        .collect();
    Ok(json!({"kind": kind, "index": index, "value": value, "rivals": rivals}).to_string())
}

fn focus_json(f: &TiltFocus) -> Value {
    json!({"tilt_deg": f.tilt_deg, "focus": f.focus, "z_peak": f.z_peak, "band": f.band,
           "depth": f.depth, "focus_by_z": f.focus_by_z})
}

/// A cancel for a call that takes one: `cancel()` from any thread stops it
/// at its next check, raising `TomoPalError("cancelled")`.
#[pyclass(frozen, module = "tomo_pal._core")]
#[derive(Default)]
struct CancelToken(tomoxide::CancelToken);

#[pymethods]
impl CancelToken {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn cancel(&self) {
        self.0.cancel()
    }

    fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }
}

/// A DXchange file's whole projection stack, prepped, in host memory.
#[pyclass(frozen, module = "tomo_pal._core")]
struct Stack(PreppedStack);

/// A centre sweep: its frames, each centre's focus and the rows scored.
type Sweep<'py> = (Bound<'py, PyAny>, Vec<f64>, (usize, usize));

#[pymethods]
impl Stack {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        py.detach(|| PreppedStack::load(&CpuBackend, &path))
            .map(Stack)
            .map_err(tomoxide_err)
    }

    /// `(nproj, nz, nx)`.
    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        self.0.shape()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.0.bytes()
    }

    /// Output rows at `tilt_deg`; `None` is parallel beam.
    #[pyo3(signature = (tilt_deg=None))]
    fn depth(&self, tilt_deg: Option<f32>) -> usize {
        self.0.depth(tilt_deg)
    }

    /// The slice a centre sweep scores: the middle of `band`, else of the
    /// volume at `tilt_deg`.
    #[pyo3(signature = (tilt_deg=None, band=None))]
    fn default_slice(&self, tilt_deg: Option<f32>, band: Option<(usize, usize)>) -> usize {
        self.0.default_slice(tilt_deg, band)
    }

    /// JSON of the tilt read off the flow between neighbouring projections:
    /// `{tilt_deg, tilt_sigma_deg, roll_deg, roll_sigma_deg, axis_col,
    /// axis_col_sigma, pairs: [...]}`.
    fn tilt_flow(&self, py: Python<'_>) -> PyResult<String> {
        let f = py
            .detach(|| self.0.tilt_flow(&CpuBackend))
            .map_err(tomoxide_err)?;
        let pairs: Vec<Value> = f
            .pairs
            .iter()
            .map(|p| {
                json!({"first": p.first, "gap": p.gap, "dtheta_deg": p.dtheta_deg,
                       "tilt_deg": p.tilt_deg, "roll_deg": p.roll_deg, "axis_col": p.axis_col,
                       "blocks": p.blocks, "resid_px": p.resid_px})
            })
            .collect();
        Ok(
            json!({"tilt_deg": f.tilt_deg, "tilt_sigma_deg": f.tilt_sigma_deg,
                  "roll_deg": f.roll_deg, "roll_sigma_deg": f.roll_sigma_deg,
                  "axis_col": f.axis_col, "axis_col_sigma": f.axis_col_sigma, "pairs": pairs})
            .to_string(),
        )
    }

    /// Output slice `slice` reconstructed at every centre of `centers`, each
    /// centre scored by its mean slice focus over the rows `band`, else on
    /// `slice`: `(frames [len(centers), ny, nx], focus per centre, the rows
    /// scored, inclusive)`. A fired `cancel` stops it at its next filter
    /// tile, angle chunk or candidate. `progress(done, of)` runs after each
    /// candidate of a band is scored; an exception from it is raised here
    /// once the sweep ends.
    #[pyo3(signature = (tilt_deg, slice, band, centers, cancel=None, progress=None))]
    fn center_sweep<'py>(
        slf: &Bound<'py, Self>,
        tilt_deg: Option<f32>,
        slice: usize,
        band: Option<(usize, usize)>,
        centers: Vec<f32>,
        cancel: Option<&CancelToken>,
        progress: Option<Py<PyAny>>,
    ) -> PyResult<Sweep<'py>> {
        held_gpu()?;
        let cancel = cancel.map(|c| &c.0);
        let (py, this) = (slf.py(), slf.borrow());
        let stack = &this.0;
        let mut raised = None;
        let s = py.detach(|| {
            stack.center_sweep(tilt_deg, slice, band, &centers, cancel, &mut |done, of| {
                let Some(cb) = &progress else { return };
                if let Err(e) = Python::attach(|py| cb.call1(py, (done, of))) {
                    raised.get_or_insert(e);
                }
            })
        });
        if let Some(e) = raised {
            return Err(e);
        }
        let s = s.map_err(tomoxide_err)?;
        Ok((numpy(py, &s.frames)?, s.focus, s.scored))
    }

    /// The rotation axis by Vo's sinogram Fourier method on the mean
    /// sinogram of the detector rows `band` (inclusive) over the first half
    /// turn, its coarse pass searching ±`search` px about the middle column.
    /// Parallel beam only.
    fn center_vo(&self, py: Python<'_>, band: (usize, usize), search: f32) -> PyResult<f32> {
        py.detach(|| {
            let sino = self.sinogram(band, self.half_turn()?)?;
            // tomopy's fine radius and step, mask ratio and DC drop.
            tomoxide::recon::center::find_center_vo(
                &sino,
                &CpuBackend,
                Some(0),
                -search,
                search,
                6.0,
                0.25,
                0.5,
                20,
            )
        })
        .map_err(tomoxide_err)
    }

    /// The rotation axis at the entropy minimum of the gridrec slice of the
    /// mean sinogram of the rows `band` (inclusive), Nelder-Mead from the
    /// middle column. Parallel beam only.
    fn center_entropy(&self, py: Python<'_>, band: (usize, usize)) -> PyResult<f32> {
        py.detach(|| {
            let sino = self.sinogram(band, self.0.shape().0)?;
            let theta = self.0.geometry(0.0, None).angles.0;
            tomoxide::recon::center::find_center(&sino, &theta, &CpuBackend, Some(0), None, 0.5)
        })
        .map_err(tomoxide_err)
    }

    /// The rotation axis registering projection `pair.0` against the mirror
    /// of `pair.1`, 180° from it, by phase correlation to half a pixel.
    fn center_pc(&self, py: Python<'_>, pair: (usize, usize)) -> PyResult<f32> {
        py.detach(|| {
            let (nproj, _, _) = self.0.shape();
            if let Some(i) = [pair.0, pair.1].into_iter().find(|&i| i >= nproj) {
                return Err(Error::InvalidParam(format!(
                    "projection {i} out of range (nproj {nproj})"
                )));
            }
            let proj = self.0.data().as_layout(Layout::Projection);
            let at = |i| proj.array.index_axis(Axis(0), i).to_owned();
            tomoxide::recon::center::find_center_pc(
                &at(pair.0),
                &at(pair.1),
                &CpuBackend,
                0.5,
                None,
            )
        })
        .map_err(tomoxide_err)
    }

    /// The stack of the DXchange file at `path` as `Stack(path)` loads it,
    /// at angles `theta_deg` instead of the file's: one per projection.
    #[staticmethod]
    fn with_theta(py: Python<'_>, path: PathBuf, theta_deg: Vec<f32>) -> PyResult<Stack> {
        let theta = theta_deg.iter().map(|t| t.to_radians()).collect();
        py.detach(|| {
            let mut file = tomoxide::io::open_dxchange(&path.to_string_lossy())?;
            let mut at = Angled {
                file: file.as_mut(),
                theta,
            };
            PreppedStack::from_reader(&CpuBackend, &path, &mut at)
        })
        .map(Stack)
        .map_err(tomoxide_err)
    }

    /// The stack of projections `indices` only, in that order.
    fn select(&self, py: Python<'_>, indices: Vec<usize>) -> PyResult<Stack> {
        py.detach(|| self.0.select(&indices))
            .map(Stack)
            .map_err(tomoxide_err)
    }

    /// Projections `indices`, `[len(indices), nz, nx]`: of the file, as
    /// `prep_frames` reads them, until `moved`.
    fn frames<'py>(&self, py: Python<'py>, indices: Vec<usize>) -> PyResult<Bound<'py, PyAny>> {
        let s = py
            .detach(|| self.0.select(&indices))
            .map_err(tomoxide_err)?;
        numpy(py, &s.data().array)
    }

    /// This stack with each projection moved by its `(dy, dx)` and all by
    /// `roll_deg`, as `move_frames` moves the raw frames.
    fn moved(&self, py: Python<'_>, dy: Vec<f32>, dx: Vec<f32>, roll_deg: f32) -> PyResult<Stack> {
        py.detach(|| self.0.moved(&CpuBackend, &dy, &dx, roll_deg))
            .map(Stack)
            .map_err(tomoxide_err)
    }

    /// This stack binned `f`×`f` on the detector, cropped to whole blocks,
    /// as binning the normalized frames would.
    fn binned(&self, py: Python<'_>, f: usize) -> PyResult<Stack> {
        py.detach(|| self.0.binned(&CpuBackend, f))
            .map(Stack)
            .map_err(tomoxide_err)
    }

    /// Reconstruct with `recipe` (JSON of tomoxide `Config` fields) at
    /// `center` and `tilt_deg` (`None` is parallel beam), keeping the three
    /// planes through voxel `(z, y, x)`: `(slice z [n, n], xz at row y [rh,
    /// n], yz at column x [rh, n])`, as `tomoxide recon` writes them for the
    /// same recipe. `on_rows(done, total)` runs after each block of rows; an
    /// exception from it stops the reconstruction and is raised here. An
    /// iterative laminography recipe is one block: `on_rows(0, total)` before
    /// it, the one call that can stop it, then `on_rows(total, total)`.
    #[pyo3(signature = (recipe, center, tilt_deg, at, on_rows=None))]
    fn planes<'py>(
        &self,
        py: Python<'py>,
        recipe: &str,
        center: f32,
        tilt_deg: Option<f32>,
        at: (usize, usize, usize),
        on_rows: Option<Py<PyAny>>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let cfg = config(recipe)?;
        let (z, y, x) = at;
        let (_, _, n) = self.0.shape();
        let rh = self.0.depth(tilt_deg);
        if z >= rh || y >= n || x >= n {
            return Err(Refused::new_err(format!(
                "plane (z {z}, y {y}, x {x}) is outside the {rh} x {n} x {n} volume"
            )));
        }
        let (mut slice, mut xz, mut yz) = (
            Array2::zeros((n, n)),
            Array2::zeros((rh, n)),
            Array2::zeros((rh, n)),
        );
        self.reconstruct(
            py,
            &cfg,
            (center, tilt_deg),
            0..rh,
            on_rows,
            &mut |rh0, t| {
                let rows = rh0..rh0 + t.len_of(Axis(0));
                if rows.contains(&z) {
                    slice.assign(&t.index_axis(Axis(0), z - rh0));
                }
                xz.slice_mut(s![rows.clone(), ..])
                    .assign(&t.slice(s![.., y, ..]));
                yz.slice_mut(s![rows, ..]).assign(&t.slice(s![.., .., x]));
            },
        )?;
        Ok((numpy(py, &slice)?, numpy(py, &xz)?, numpy(py, &yz)?))
    }

    /// Output rows `z.0..=z.1` of the reconstruction `planes` makes:
    /// `[z.1 - z.0 + 1, n, n]`.
    #[pyo3(signature = (recipe, center, tilt_deg, z, on_rows=None))]
    fn band<'py>(
        &self,
        py: Python<'py>,
        recipe: &str,
        center: f32,
        tilt_deg: Option<f32>,
        z: (usize, usize),
        on_rows: Option<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let cfg = config(recipe)?;
        let (z0, z1) = z;
        let (_, _, n) = self.0.shape();
        let rh = self.0.depth(tilt_deg);
        if z0 > z1 || z1 >= rh {
            return Err(Refused::new_err(format!(
                "band z ({z0}, {z1}) is not within the {rh} rows of the volume"
            )));
        }
        let mut band = Array3::zeros((z1 - z0 + 1, n, n));
        self.reconstruct(
            py,
            &cfg,
            (center, tilt_deg),
            z0..z1 + 1,
            on_rows,
            &mut |rh0, t| {
                let (a, b) = (rh0.max(z0), (rh0 + t.len_of(Axis(0))).min(z1 + 1));
                if a < b {
                    band.slice_mut(s![a - z0..b - z0, .., ..])
                        .assign(&t.slice(s![a - rh0..b - rh0, .., ..]));
                }
            },
        )?;
        numpy(py, &band)
    }

    /// Output rows `z.0..=z.1` of the reconstruction `planes` makes, scored as
    /// `focus_by_z` scores them, and their middle slice, `default_slice` of
    /// them: `(focus per row, that slice's z, the slice [n, n])`. Holds one
    /// block of rows at a time, not the rows; an iterative laminography
    /// recipe's block is the whole volume.
    #[pyo3(signature = (recipe, center, tilt_deg, z, on_rows=None))]
    fn focus_rows<'py>(
        &self,
        py: Python<'py>,
        recipe: &str,
        center: f32,
        tilt_deg: Option<f32>,
        z: (usize, usize),
        on_rows: Option<Py<PyAny>>,
    ) -> PyResult<(Vec<f64>, usize, Bound<'py, PyAny>)> {
        let cfg = config(recipe)?;
        let (z0, z1) = z;
        let (_, _, n) = self.0.shape();
        let rh = self.0.depth(tilt_deg);
        if z0 > z1 || z1 >= rh {
            return Err(Refused::new_err(format!(
                "rows z ({z0}, {z1}) are not within the {rh} rows of the volume"
            )));
        }
        let mid = self.0.default_slice(tilt_deg, Some(z));
        let mut focus = vec![f64::NAN; z1 - z0 + 1];
        let mut layer = Array2::zeros((n, n));
        self.reconstruct(
            py,
            &cfg,
            (center, tilt_deg),
            z0..z1 + 1,
            on_rows,
            &mut |rh0, t| {
                let (a, b) = (rh0.max(z0), (rh0 + t.len_of(Axis(0))).min(z1 + 1));
                if a >= b {
                    return;
                }
                let rows = t.slice(s![a - rh0..b - rh0, .., ..]);
                focus[a - z0..b - z0].copy_from_slice(&tomoxide::recon::center::focus_by_z(rows));
                if (a..b).contains(&mid) {
                    layer.assign(&t.index_axis(Axis(0), mid - rh0));
                }
            },
        )?;
        Ok((focus, mid, numpy(py, &layer)?))
    }

    /// Rows `z.0..=z.1` of the reconstruction at `tilt_deg` (`None` is
    /// parallel beam), held to score per-projection shifts and a centre:
    /// back-projected directly with `recipe`'s filter, whatever its
    /// algorithm. The frames stay on the GPU with `frames_on_gpu`, else in
    /// host memory, a chunk of angles uploaded at a time. Refused for a
    /// recipe with stripe or phase prep, which it does not apply.
    fn band_focus(
        &self,
        py: Python<'_>,
        recipe: &str,
        tilt_deg: Option<f32>,
        z: (usize, usize),
        frames_on_gpu: bool,
    ) -> PyResult<BandFocus> {
        held_gpu()?;
        let cfg = config(recipe)?;
        let prep = cfg.prep().map_err(tomoxide_err)?;
        if prep.stripe != StripeMethod::None || prep.phase != PhaseMethod::None {
            return Err(Refused::new_err(
                "band focus scores the stack as loaded; the recipe's stripe or phase prep is not applied",
            ));
        }
        let filter = cfg.recon_params().map_err(tomoxide_err)?.filter_name;
        let frames = if frames_on_gpu {
            tomoxide::cuda::BandFrames::Device
        } else {
            tomoxide::cuda::BandFrames::Host
        };
        py.detach(|| self.0.band_focus(filter, tilt_deg, z, frames))
            .map(|b| BandFocus(Mutex::new(b)))
            .map_err(tomoxide_err)
    }

    /// Reconstruct fully at each tilt of `tilts` and score each by its mean
    /// slice focus over the band; JSON list of `{tilt_deg, focus, z_peak, band, depth,
    /// focus_by_z}`. `band` is `((z0, z1), tilt_deg)`: the sample's rows in a
    /// reconstruction at that tilt. `on_tilt(focus_json, z, layer, xz)` runs
    /// after each tilt, `layer` being slice `z`, the band middle (one layer at
    /// every tilt), and `xz` [depth, x] the plane through the middle row; an
    /// exception from it stops the scan and is raised here. A fired `cancel`
    /// stops it at its next tilt, stage chunk or output tile.
    #[pyo3(signature = (center, tilts, band=None, cancel=None, on_tilt=None))]
    fn tilt_scan(
        &self,
        py: Python<'_>,
        center: f32,
        tilts: Vec<f32>,
        band: Option<((usize, usize), f32)>,
        cancel: Option<&CancelToken>,
        on_tilt: Option<Py<PyAny>>,
    ) -> PyResult<String> {
        held_gpu()?;
        let band = band.map(|(z, tilt_deg)| SampleBand { z, tilt_deg });
        let cancel = cancel.map(|c| &c.0);
        let mut raised = None;
        let r = py.detach(|| {
            self.0
                .tilt_scan(center, &tilts, band, cancel, &mut |f, views| {
                    let Some(cb) = &on_tilt else { return Ok(()) };
                    Python::attach(|py| -> PyResult<()> {
                        let (layer, xz) = (numpy(py, &views.layer)?, numpy(py, &views.xz)?);
                        cb.call1(py, (focus_json(f).to_string(), views.layer_z, layer, xz))?;
                        Ok(())
                    })
                    .map_err(|e| {
                        raised = Some(e);
                        Error::Backend("on_tilt raised".into())
                    })
                })
        });
        if let Some(e) = raised {
            return Err(e);
        }
        let foci = r.map_err(tomoxide_err)?;
        Ok(Value::Array(foci.iter().map(focus_json).collect()).to_string())
    }
}

/// A DXchange file read at other angles than its own, radians.
struct Angled<'a> {
    file: &'a mut dyn DatasetReader,
    theta: Vec<f32>,
}

impl DatasetReader for Angled<'_> {
    fn read_sizes(&mut self) -> tomoxide::Result<(usize, usize, usize, usize, usize)> {
        self.file.read_sizes()
    }

    fn read_theta(&mut self) -> tomoxide::Result<Vec<f32>> {
        let (n, ..) = self.file.read_sizes()?;
        if n != self.theta.len() {
            return Err(Error::InvalidParam(format!(
                "{} angles for {n} projections",
                self.theta.len()
            )));
        }
        Ok(self.theta.clone())
    }

    fn read_all(&mut self) -> tomoxide::Result<Dataset<f32>> {
        let mut ds = self.file.read_all()?;
        ds.theta.clone_from(&self.theta);
        Ok(ds)
    }
}

impl Stack {
    /// How many projections from the first make its half turn, [θ0, θ0 +
    /// 180°). Vo's method reads a half turn: given a full one, it reads a
    /// phantom's axis 3.25 px low.
    fn half_turn(&self) -> Result<usize, Error> {
        let theta = self.0.geometry(0.0, None).angles.0;
        let pi = std::f32::consts::PI;
        let span = match theta.as_slice() {
            [first, .., last] => last - first,
            _ => 0.0,
        };
        let step = span / (theta.len().max(2) - 1) as f32;
        if span < pi - 1.5 * step {
            return Err(Error::InvalidParam(format!(
                "the scan covers {:.1}°, short of the half turn Vo reads",
                span.to_degrees()
            )));
        }
        Ok(theta
            .iter()
            .take_while(|&&t| t - theta[0] < pi - step / 2.0)
            .count())
    }

    /// The mean sinogram of the detector rows `band` (inclusive) over the
    /// first `nproj` projections, a one-row stack: the center finders read
    /// one row, and the whole stack in sinogram layout would be a copy of
    /// all of it.
    fn sinogram(&self, (z0, z1): (usize, usize), nproj: usize) -> Result<Tomo<f32>, Error> {
        let (_, nz, _) = self.0.shape();
        if z0 > z1 || z1 >= nz {
            return Err(Error::InvalidParam(format!(
                "rows ({z0}, {z1}) are not within the {nz} detector rows"
            )));
        }
        let proj = self.0.data().as_layout(Layout::Projection);
        let mean = proj
            .array
            .slice(s![..nproj, z0..=z1, ..])
            .mean_axis(Axis(1))
            .expect("z0 <= z1");
        Ok(Tomo::new(mean.insert_axis(Axis(0)), Layout::Sinogram))
    }

    /// The reconstruction `planes` and `band` keep from: each block of output
    /// rows to `keep(z0, rows)` in ascending order, then `on_rows(done,
    /// total)` as `planes` says. A laminography reconstruction makes every row,
    /// its rh-tiles spanning the depth, an iterative one in one tile; a
    /// parallel-beam one only the rows
    /// `need`, each slice reading only its own sinogram. `axis` is `(center,
    /// tilt_deg)`.
    fn reconstruct(
        &self,
        py: Python<'_>,
        cfg: &Config,
        (center, tilt_deg): (f32, Option<f32>),
        need: Range<usize>,
        on_rows: Option<Py<PyAny>>,
        keep: &mut (dyn FnMut(usize, ArrayView3<f32>) + Send),
    ) -> PyResult<()> {
        held_gpu()?;
        let (algorithm, params, prep) = (
            cfg.algorithm().map_err(tomoxide_err)?,
            cfg.recon_params().map_err(tomoxide_err)?,
            cfg.prep().map_err(tomoxide_err)?,
        );
        let ring = cfg.ring().map_err(tomoxide_err)?;
        if ring.is_some() && tilt_deg.is_some() {
            // As `tomoxide recon` refuses it.
            return Err(Refused::new_err(
                "remove_ring is not supported with a laminography tilt",
            ));
        }
        let (_, _, n) = self.0.shape();
        let rh = self.0.depth(tilt_deg);
        let geom = self.0.geometry(center, tilt_deg);
        let made = match tilt_deg {
            Some(_) => 0..rh,
            None => need,
        };
        // An iterative laminography solve reports nothing until it is done:
        // this is `on_rows`' one chance to stop it.
        if let (Some(_), false, Some(cb)) = (
            tilt_deg,
            tomoxide::cuda::lamino_streams(algorithm),
            &on_rows,
        ) {
            cb.call1(py, (0, made.len()))?;
        }
        let mut raised = None;
        let r = py.detach(|| {
            let backend = CudaBackend::new()?;
            let mut on_tile = |z0: usize, tile: &Volume<f32>| {
                let filtered = match ring {
                    Some(ring) => {
                        let mut v = Volume::new(tile.array.clone());
                        ring.apply(&mut v)?;
                        Some(v)
                    }
                    None => None,
                };
                let t = filtered.as_ref().unwrap_or(tile).array.view();
                let done = z0 + t.len_of(Axis(0)) - made.start;
                keep(z0, t);
                let Some(cb) = &on_rows else { return Ok(()) };
                Python::attach(|py| cb.call1(py, (done, made.len())).map(drop)).map_err(|e| {
                    raised = Some(e);
                    Error::Backend("on_rows raised".into())
                })
            };
            match tilt_deg {
                Some(_) if tomoxide::cuda::lamino_streams(algorithm) => {
                    self.0
                        .reconstruct(&backend, &geom, algorithm, &params, &prep, &mut on_tile)
                }
                Some(_) => lamino_whole(
                    self.0.data(),
                    &backend,
                    &geom,
                    (algorithm, &params, &prep),
                    &mut on_tile,
                ),
                None => parallel_rows(
                    self.0.data(),
                    &backend,
                    &geom,
                    (algorithm, &params, &prep),
                    (made.clone(), cfg.nsino_per_chunk),
                    &mut on_tile,
                )
                .map(|()| (rh, n, n)),
            }
        });
        if let Some(e) = raised {
            return Err(e);
        }
        let shape = r.map_err(tomoxide_err)?;
        if shape != (rh, n, n) {
            return Err(TomoPalError::new_err(format!(
                "reconstruction is {shape:?}, not ({rh}, {n}, {n})"
            )));
        }
        Ok(())
    }
}

/// The laminography reconstruction of `data` by an iterative method, one tile
/// to `on_tile`, prepped as `tomoxide recon` preps it. The streaming
/// reconstruction takes the analytic methods only. The solve is one call into
/// tomoxide: it holds the sinogram and the whole volume, and nothing stops it.
fn lamino_whole(
    data: &Tomo<f32>,
    backend: &dyn Backend,
    geom: &Geometry,
    (algorithm, params, prep): (tomoxide::Algorithm, &tomoxide::ReconParams, &PrepOptions),
    on_tile: &mut LaminoTileFn,
) -> Result<(usize, usize, usize), Error> {
    // The phase copy lives no longer than the sinogram's making.
    let mut sino = {
        let mut data = Cow::Borrowed(data);
        if prep.phase != PhaseMethod::None {
            tomoxide::prep::retrieve_phase(data.to_mut(), prep.phase, backend)?;
        }
        data.to_layout(Layout::Sinogram)
    };
    tomoxide::prep::remove_stripe(&mut sino, prep.stripe)?;
    let vol = tomoxide::recon::recon(&sino, geom, algorithm, params, backend)?;
    on_tile(0, &vol)?;
    Ok(vol.dims())
}

/// Rows `need` of the parallel-beam reconstruction of `data`, `chunk` rows at
/// a time to `on_tile(z0, rows)`, prepped as `tomoxide recon` preps it: phase
/// over the rows and the phase kernel's margin, then stripe per chunk.
fn parallel_rows(
    data: &Tomo<f32>,
    backend: &dyn Backend,
    geom: &Geometry,
    (algorithm, params, prep): (tomoxide::Algorithm, &tomoxide::ReconParams, &PrepOptions),
    (need, chunk): (Range<usize>, usize),
    on_tile: &mut LaminoTileFn,
) -> Result<(), Error> {
    let row_axis = |t: &Tomo<f32>| match t.layout {
        Layout::Projection => Axis(1),
        Layout::Sinogram => Axis(0),
    };
    let m = tomoxide::prep::phase::margin_rows(&prep.phase);
    let (a, b) = (
        need.start.saturating_sub(m),
        (need.end + m).min(data.n_rows()),
    );
    let mut band = Tomo::new(
        data.array
            .slice_axis(row_axis(data), Slice::from(a..b))
            .to_owned(),
        data.layout,
    );
    tomoxide::prep::retrieve_phase(&mut band, prep.phase, backend)?;
    let axis = row_axis(&band);
    band.array
        .slice_axis_inplace(axis, Slice::from(need.start - a..need.end - a));
    let sino = band.to_layout(Layout::Sinogram);
    let n = data.n_cols();
    for r0 in need.clone().step_by(chunk.max(1)) {
        let r1 = (r0 + chunk.max(1)).min(need.end);
        let mut sub = Tomo::new(
            sino.array
                .slice_axis(Axis(0), Slice::from(r0 - need.start..r1 - need.start))
                .to_owned(),
            Layout::Sinogram,
        );
        tomoxide::prep::remove_stripe(&mut sub, prep.stripe)?;
        let vol = tomoxide::recon::recon(&sub, geom, algorithm, params, backend)?;
        if vol.dims() != (r1 - r0, n, n) {
            return Err(Error::ShapeMismatch {
                expected: format!("({}, {n}, {n})", r1 - r0),
                found: format!("{:?}", vol.dims()),
            });
        }
        on_tile(r0, &vol)?;
    }
    Ok(())
}

pub(crate) fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CancelToken>()?;
    m.add_class::<Stack>()?;
    m.add_class::<LaminoReprojector>()?;
    m.add_class::<BandFocus>()?;
    m.add_class::<Devices>()?;
    m.add_function(wrap_pyfunction!(prep_frames, m)?)?;
    m.add_function(wrap_pyfunction!(mean_projection, m)?)?;
    m.add_function(wrap_pyfunction!(flat_field, m)?)?;
    m.add_function(wrap_pyfunction!(rings_from_mean, m)?)?;
    m.add_function(wrap_pyfunction!(register_shift, m)?)?;
    m.add_function(wrap_pyfunction!(register_volume, m)?)?;
    m.add_function(wrap_pyfunction!(median3d, m)?)?;
    m.add_function(wrap_pyfunction!(grid, m)?)?;
    m.add_function(wrap_pyfunction!(judge_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(recipe_config, m)?)?;
    m.add_function(wrap_pyfunction!(lamino_depth, m)?)?;
    m.add_function(wrap_pyfunction!(band_at, m)?)?;
    m.add_function(wrap_pyfunction!(valid_fov, m)?)?;
    m.add_function(wrap_pyfunction!(focus_by_z, m)?)?;
    m.add_function(wrap_pyfunction!(move_frames, m)?)?;
    m.add_function(wrap_pyfunction!(warp_frames, m)?)?;
    m.add_function(wrap_pyfunction!(magnification_factors, m)?)?;
    Ok(())
}
