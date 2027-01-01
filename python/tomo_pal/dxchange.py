"""The DXchange places of what a scan file knows about itself.

`/exchange` is what the program reads; `/tomo_pal` is its own record. The
rest of the DXchange definition (APS dxfile, `xraytomo.rst`) is written from
those two, so a file says the same thing in both.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from tomo_pal.artifacts import in_place

IMPLEMENTS = "exchange:measurement:process"
RECORD = "tomo_pal"
_WAS = "lamino_pal"  # the record's name in files written under the program's first name
# The attribute of the record that says a scan's frames were moved from another scan's.
MOVED = "curve"
# energy.light's group of the record, its mark the attribute of the same name.
LIGHT = "added_light"
# What reading a scan file's marks raises where they cannot be read: h5py's
# for a file gone, written meanwhile, damaged or not HDF5, or an attribute
# of a type NumPy has none of (TypeError), and a mark no scan wrote
# (ValueError).
UNREADABLE = (OSError, KeyError, ValueError, RuntimeError, TypeError)


def record(f: h5py.File, sub: str = "", *, write: bool = False) -> h5py.Group | None:
    """The program's record in `f`, or group `sub` of it; None for one a file
    read lacks. A file written to has it under RECORD, renamed if it was
    under the first name; a file read keeps the name it has."""
    at = RECORD
    if _WAS in f and RECORD not in f:
        if write:
            f.move(_WAS, RECORD)
        else:
            at = _WAS
    path = f"{at}/{sub}" if sub else at
    return f.require_group(path) if write else f.get(path)


def attrs(f: h5py.File, sub: str = "") -> dict[str, Any]:
    """The attributes of `record(f, sub)`, none for a file without it."""
    g = record(f, sub)
    return {} if g is None else dict(g.attrs)


def moved_mark(f: h5py.File) -> dict[str, Any] | None:
    """The mark of scan file `f`'s frames moved by a curve or to the reference
    magnification: the scan they were moved from ("source") and the scale
    they were written at ("scale"; none: 1); None: they are the original
    frames. ValueError: a mark no scan wrote."""
    mark = attrs(f).get(MOVED)
    if mark is None:
        return None
    try:
        m = json.loads(mark)
    except (ValueError, TypeError):
        m = None
    if not (isinstance(m, dict) and isinstance(m.get("source"), str)):
        raise ValueError(f"its mark {MOVED}={mark!r} names no scan")
    if not _finite(m.get("scale", 1.0)):
        raise ValueError(f"its mark {MOVED}={mark!r} names no scale")
    return m


def moved_from(f: h5py.File) -> str | None:
    """The scan whose frames scan file `f`'s were moved from (`moved_mark`);
    None: they are the original frames. ValueError: a mark no scan wrote."""
    m = moved_mark(f)
    return None if m is None else m["source"]


def light_mark(f: h5py.File) -> dict[str, Any] | None:
    """energy.light's mark on scan file `f`: the scan whose frames its are
    less the added light ("source"), the scan those were moved from
    ("moved_from"; none in a mark of before it was kept), and the "fraction"
    and "keep" taken off; None: no light was taken off. ValueError: a mark
    no scan wrote."""
    mark = attrs(f, LIGHT).get(LIGHT)
    if mark is None:
        return None
    try:
        m = json.loads(mark)
    except (ValueError, TypeError):
        m = None
    if not (
        isinstance(m, dict)
        and isinstance(m.get("source"), str)
        and isinstance(m.get("moved_from"), (str, type(None)))
        and all(_finite(m.get(k)) for k in ("fraction", "keep"))
    ):
        raise ValueError(f"its mark {LIGHT}={mark!r} names no scan")
    return m


def _finite(v: Any) -> bool:
    try:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    except OverflowError:  # an integer past a float's range
        return False


def lit_from(f: h5py.File) -> str | None:
    """The scan whose frames scan file `f`'s are, less the added light
    (`light_mark`); None: no light was taken off them."""
    m = light_mark(f)
    return None if m is None else m["source"]


def _put(f: h5py.File, name: str, value, units: str | None = None) -> None:
    if name in f:
        del f[name]
    d = f.create_dataset(name, data=value)
    if units:
        d.attrs["units"] = units


def _states(f: h5py.File, name: str, value, units: str | None) -> bool:
    """Whether `f` holds dataset `name` as `_put` would write it."""
    d = f.get(name)
    if not isinstance(d, h5py.Dataset) or d.attrs.get("units") != units:
        return False
    have = d[()]
    if isinstance(value, str):
        return isinstance(have, bytes) and have.decode() == value
    return np.asarray(have).dtype == np.asarray(value).dtype and np.array_equal(have, value)


def _entries(f: h5py.File, known: dict[str, Any] | None) -> dict[str, tuple[Any, str | None]]:
    """The datasets `conform` states in scan file `f`: name -> (value, units)."""
    ex = f["exchange"]
    theta = ex["theta"][()].astype("f8")
    flats = ex["data_white"].shape[0] if "data_white" in ex else 0
    e: dict[str, tuple[Any, str | None]] = {"implements": (IMPLEMENTS, None)}

    own = (known or {}) | attrs(f)
    detector = "measurement/instrument/detector"
    if "energy_ev" in own:
        e["measurement/instrument/monochromator/energy"] = (float(own["energy_ev"]), "eV")
    if "binning" in own:
        e[f"{detector}/binning_x"] = (int(own["binning"]), None)
        e[f"{detector}/binning_y"] = (int(own["binning"]), None)
    if "exptime_s" in own:
        e[f"{detector}/exposure_time"] = (float(own["exptime_s"]), "s")
    if "source" in own:
        e["measurement/sample/file_path"] = (str(own["source"]), None)

    setup = "process/acquisition/setup"
    e[f"{setup}/rotation_start_angle"] = (theta[0], "deg")
    e[f"{setup}/rotation_end_angle"] = (theta[-1], "deg")
    if len(theta) > 1:
        e[f"{setup}/angular_step"] = ((theta[-1] - theta[0]) / (len(theta) - 1), "deg")
    if "speed_dps" in own:
        e[f"{setup}/rotation_speed"] = (float(own["speed_dps"]), "deg/s")
    e[f"{setup}/number_of_projections"] = (len(theta), None)
    e[f"{setup}/number_of_whites"] = (flats, None)
    e[f"{setup}/number_of_darks"] = (ex["data_dark"].shape[0] if "data_dark" in ex else 0, None)
    return e


def _unstated(f: h5py.File, known: dict[str, Any] | None) -> tuple[bool, list[str], dict[str, tuple[Any, str | None]]]:
    """What scan file `f` lacks of what `conform` writes: whether its flats
    have no angle, the angles without units, and the entries it does not
    state as they are to be."""
    ex = f["exchange"]
    white = "data_white" in ex and ex["data_white"].shape[0] > 0 and "theta_white" not in ex
    angles = [n for n in ("theta", "theta_white", "theta_dark") if n in ex and ex[n].attrs.get("units") != "deg"]
    return white, angles, {n: v for n, v in _entries(f, known).items() if not _states(f, n, *v)}


def conforms(path: str | Path, known: dict[str, Any] | None = None) -> bool:
    """Whether `conform` has nothing to write in scan file `path`."""
    with h5py.File(path, "r") as f:
        white, angles, entries = _unstated(f, known)
    return not (white or angles or entries)


def conform(path: str | Path, known: dict[str, Any] | None = None) -> None:
    """Write, in scan file `path`, `implements` and the measurement and
    process entries its /exchange and /tomo_pal state, with the angles'
    units, and file flats that have no angle at the first projection's.
    `known` stands in for the /tomo_pal attributes the file lacks. Only
    what the file does not state already is written: one that states it
    all is not opened for writing."""
    if conforms(path, known):
        return
    with h5py.File(in_place(path), "r+") as f:
        ex = f["exchange"]
        white, angles, entries = _unstated(f, known)
        if white:
            ex["theta_white"] = np.full(ex["data_white"].shape[0], ex["theta"][0], "f4")
            angles.append("theta_white")
        for name in angles:
            ex[name].attrs["units"] = "deg"
        for name, (value, units) in entries.items():
            _put(f, name, value, units)


def conform_volume(path: str | Path) -> None:
    """Write, in reconstructed volume `path`, `implements` and the
    /process/tomo_rec entries its /tomo_pal/provenance states. The center
    is the column of the volume's own binning; the slices are stated for a
    volume as reconstructed, not for one binned from it."""
    with h5py.File(in_place(path), "r+") as f:
        prov = attrs(f, "provenance")
        _put(f, "implements", "exchange:process")
        rec = "process/tomo_rec"
        _put(f, f"{rec}/name", "tomoxide")
        _put(f, f"{rec}/output_data", "/exchange/data")
        if "tomoxide" in prov:
            _put(f, f"{rec}/version", str(prov["tomoxide"]))
        if "source" in prov:
            _put(f, f"{rec}/input_data", str(prov["source"]))
        if "center_px" in prov and "bin" in prov:
            b = int(prov["bin"])
            _put(f, f"{rec}/setup/rotation_center", (float(prov["center_px"]) - (b - 1) / 2) / b)
        if "binned_from" not in prov:
            z0 = int(prov.get("z0", 0))
            _put(f, f"{rec}/setup/reconstruction_slice_start", z0)
            _put(f, f"{rec}/setup/reconstruction_slice_end", z0 + f["exchange/data"].shape[0] - 1)
