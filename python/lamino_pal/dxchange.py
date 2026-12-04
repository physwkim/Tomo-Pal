"""The DXchange places of what a scan file knows about itself.

`/exchange` is what the program reads; `/lamino_pal` is its own record. The
rest of the DXchange definition (APS dxfile, `xraytomo.rst`) is written from
those two, so a file says the same thing in both.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

IMPLEMENTS = "exchange:measurement:process"


def _put(f: h5py.File, name: str, value, units: str | None = None) -> None:
    if name in f:
        del f[name]
    d = f.create_dataset(name, data=value)
    if units:
        d.attrs["units"] = units


def conform(path: str | Path, known: dict[str, Any] | None = None) -> None:
    """Write, in scan file `path`, `implements` and the measurement and
    process entries its /exchange and /lamino_pal state, with the angles'
    units, and file flats that have no angle at the first projection's.
    `known` stands in for the /lamino_pal attributes the file lacks."""
    with h5py.File(path, "r+") as f:
        ex = f["exchange"]
        theta = ex["theta"][()].astype("f8")
        flats = ex["data_white"].shape[0] if "data_white" in ex else 0
        if flats and "theta_white" not in ex:
            ex["theta_white"] = np.full(flats, theta[0], "f4")
        for name in ("theta", "theta_white", "theta_dark"):
            if name in ex:
                ex[name].attrs["units"] = "deg"
        _put(f, "implements", IMPLEMENTS)

        own = (known or {}) | (dict(f["lamino_pal"].attrs) if "lamino_pal" in f else {})
        detector = "measurement/instrument/detector"
        if "energy_ev" in own:
            _put(f, "measurement/instrument/monochromator/energy", float(own["energy_ev"]), "eV")
        if "binning" in own:
            _put(f, f"{detector}/binning_x", int(own["binning"]))
            _put(f, f"{detector}/binning_y", int(own["binning"]))
        if "exptime_s" in own:
            _put(f, f"{detector}/exposure_time", float(own["exptime_s"]), "s")
        if "source" in own:
            _put(f, "measurement/sample/file_path", str(own["source"]))

        setup = "process/acquisition/setup"
        _put(f, f"{setup}/rotation_start_angle", theta[0], "deg")
        _put(f, f"{setup}/rotation_end_angle", theta[-1], "deg")
        if len(theta) > 1:
            _put(f, f"{setup}/angular_step", (theta[-1] - theta[0]) / (len(theta) - 1), "deg")
        if "speed_dps" in own:
            _put(f, f"{setup}/rotation_speed", float(own["speed_dps"]), "deg/s")
        _put(f, f"{setup}/number_of_projections", len(theta))
        _put(f, f"{setup}/number_of_whites", flats)
        _put(f, f"{setup}/number_of_darks", ex["data_dark"].shape[0] if "data_dark" in ex else 0)
