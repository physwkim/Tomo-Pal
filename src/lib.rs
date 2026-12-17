//! BL7C formats and tomoxide bindings behind `tomo_pal._core`.

/// tomoxide submodule commit this core was built from.
pub const TOMOXIDE_REV: &str = env!("TOMOXIDE_REV");

/// `TOMOXIDE_CUDA_ARCH` this core's kernels were built for, empty for
/// tomoxide's default.
pub const TOMOXIDE_CUDA_ARCH: &str = env!("TOMOXIDE_CUDA_ARCH");

pub mod bl7c;
pub mod prep;
pub mod register;

#[cfg(feature = "python")]
mod bind;

#[cfg(feature = "python")]
mod python {
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use pyo3::create_exception;
    use pyo3::exceptions::PyException;
    use pyo3::prelude::*;
    use serde_json::json;
    use tomoxide::io::layouts as dx;

    use crate::bl7c;

    create_exception!(_core, TomoPalError, PyException);
    // A guard refused the request; the message says why.
    create_exception!(_core, Refused, TomoPalError);

    #[pyfunction]
    fn version() -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    #[pyfunction]
    fn tomoxide_rev() -> &'static str {
        super::TOMOXIDE_REV
    }

    #[pyfunction]
    fn cuda_arch() -> &'static str {
        super::TOMOXIDE_CUDA_ARCH
    }

    #[pyfunction]
    fn cuda_enabled() -> bool {
        cfg!(feature = "cuda")
    }

    /// The devices tomoxide runs this process's CUDA work on outside a
    /// `Devices` block: `TOMOXIDE_CUDA_DEVICES`, else every visible one;
    /// none without the `cuda` feature or a device CUDA shows, where
    /// tomoxide's own list falls back to device 0.
    #[pyfunction]
    fn cuda_devices() -> Vec<i32> {
        if tomoxide::cuda::device_name().is_none() {
            return Vec::new();
        }
        // Read on a thread of its own, which no `Devices` block is around.
        std::thread::spawn(tomoxide::cuda::selected_devices)
            .join()
            .expect("selected_devices does not panic")
    }

    fn bl7c_err(e: bl7c::Error) -> PyErr {
        match e {
            bl7c::Error::Refused(why) => Refused::new_err(why),
            e => TomoPalError::new_err(e.to_string()),
        }
    }

    /// JSON `{"scans": [...], "skipped": [[raw, why], ...]}` under `root`.
    #[pyfunction]
    fn bl7c_discover(py: Python<'_>, root: PathBuf) -> PyResult<String> {
        let d = py.detach(|| bl7c::discover(&root)).map_err(bl7c_err)?;
        Ok(serde_json::to_string(&d).expect("plain data"))
    }

    /// Import the scan at `raw` under `root` to `out`; JSON of
    /// `bl7c::Imported`. `progress(done, total)` runs at most 10 times a
    /// second and once at the end; an exception from it stops the import and
    /// is raised here.
    #[pyfunction]
    #[pyo3(signature = (root, raw, out, bin, progress=None))]
    fn bl7c_import(
        py: Python<'_>,
        root: PathBuf,
        raw: String,
        out: PathBuf,
        bin: usize,
        progress: Option<Py<PyAny>>,
    ) -> PyResult<String> {
        let mut raised = None;
        let mut last: Option<Instant> = None;
        let r = py.detach(|| {
            bl7c::import(&root, &raw, &out, bin, &mut |done, total| {
                let Some(cb) = &progress else { return true };
                if done < total && last.is_some_and(|t| t.elapsed() < Duration::from_millis(100)) {
                    return true;
                }
                last = Some(Instant::now());
                Python::attach(|py| cb.call1(py, (done, total)))
                    .map_err(|e| raised = Some(e))
                    .is_ok()
            })
        });
        if let Some(e) = raised {
            return Err(e);
        }
        let r = r.map_err(bl7c_err)?;
        Ok(serde_json::to_string(&r).expect("plain data"))
    }

    /// What `scan.import_from` states about a scan beyond its path.
    #[derive(serde::Deserialize)]
    struct Given {
        ind_tomo: Option<Vec<usize>>,
        ind_flat: Option<Vec<usize>>,
        ind_dark: Option<Vec<usize>>,
        exchange_rank: usize,
        layer: usize,
        data_path: String,
        image_key_path: String,
    }

    fn frames_json(frames: &dx::Frames) -> serde_json::Value {
        match frames {
            dx::Frames::H5 {
                path,
                dataset,
                index,
            } => {
                json!({"kind": "h5", "path": path, "dataset": dataset, "index": index})
            }
            dx::Frames::H5Stack { path, group, names } => {
                json!({"kind": "h5_stack", "path": path, "group": group, "names": names})
            }
            dx::Frames::Tiffs { paths, swap } => {
                json!({"kind": "tiffs", "paths": paths, "swap": swap})
            }
            dx::Frames::Level(value) => json!({"kind": "level", "value": value}),
        }
    }

    /// The formats `beamline_layout` reads.
    #[pyfunction]
    fn beamline_formats() -> Vec<&'static str> {
        dx::FORMATS.to_vec()
    }

    /// JSON of where the scan at `src`, laid out as `format`, keeps its
    /// frames (`tomoxide::io::layouts::layout`); `given` is JSON of what the
    /// caller states beyond the path.
    #[pyfunction]
    fn beamline_layout(
        py: Python<'_>,
        format: String,
        src: PathBuf,
        given: &str,
    ) -> PyResult<String> {
        let g: Given =
            serde_json::from_str(given).map_err(|e| TomoPalError::new_err(e.to_string()))?;
        let given = dx::Given {
            ind_tomo: g.ind_tomo,
            ind_flat: g.ind_flat,
            ind_dark: g.ind_dark,
            exchange_rank: g.exchange_rank,
            layer: g.layer,
            data_path: g.data_path,
            image_key_path: g.image_key_path,
        };
        let lay = py
            .detach(|| dx::layout(&format, &src, &given))
            .map_err(|e| Refused::new_err(e.0))?;
        Ok(json!({
            "proj": frames_json(&lay.proj),
            "flat": frames_json(&lay.flat),
            "dark": frames_json(&lay.dark),
            "theta": lay.theta,
            "flat_at": lay.flat_at,
            "theta_white": lay.theta_white,
        })
        .to_string())
    }

    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        let py = m.py();
        m.add("TomoPalError", py.get_type::<TomoPalError>())?;
        m.add("Refused", py.get_type::<Refused>())?;
        m.add_function(wrap_pyfunction!(version, m)?)?;
        m.add_function(wrap_pyfunction!(tomoxide_rev, m)?)?;
        m.add_function(wrap_pyfunction!(cuda_arch, m)?)?;
        m.add_function(wrap_pyfunction!(cuda_enabled, m)?)?;
        m.add_function(wrap_pyfunction!(cuda_devices, m)?)?;
        m.add_function(wrap_pyfunction!(bl7c_discover, m)?)?;
        m.add_function(wrap_pyfunction!(bl7c_import, m)?)?;
        m.add_function(wrap_pyfunction!(beamline_formats, m)?)?;
        m.add_function(wrap_pyfunction!(beamline_layout, m)?)?;
        crate::bind::add(m)
    }
}
