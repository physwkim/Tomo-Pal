"""A reconstructed volume: a slice, the planes through a voxel, the focus of
every slice and the field of view every projection saw.

A volume is an h5 with `exchange/data` [z, y, x], as `tomoxide recon` and
`recon.run` write it; `recon.run`'s also carries `/tomo_pal/provenance`.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import h5py
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from pydantic import Field

from tomo_pal import Refused, _core, dxchange, scans, units
from tomo_pal.dispatch import Context
from tomo_pal.ops.registry import InPath, Params, Result, op
from tomo_pal.project import Project
from tomo_pal.render import window

_lock = threading.Lock()
# Windows replaces and deletes no file a process holds open or mapped: there a
# volume is held between reads by nothing, so a job can overwrite it.
HOLD = os.name != "nt"


class Unheld:
    """`exchange/data` of volume `path`, of `shape` and `dtype`, opened and
    mapped anew by each read (a bin-1 yz plane 1.5 s every time)."""

    def __init__(self, path: Path, shape: tuple[int, ...], dtype: np.dtype):
        self.path, self.shape, self.dtype, self.ndim = path, shape, dtype, len(shape)

    def __getitem__(self, idx) -> np.ndarray:
        # The layout is read from the handle the voxels are: a file replaced
        # since the last read is read as it is now, or refused.
        with open(self.path, "rb") as fh, h5py.File(fh, "r") as f:
            d = f.get("exchange/data")
            if not isinstance(d, h5py.Dataset) or (d.shape, d.dtype) != (self.shape, self.dtype):
                raise Refused(f"{self.path} is no longer the {'x'.join(map(str, self.shape))} {self.dtype} volume")
            offset = d.id.get_offset()
            if offset is None:
                return d[idx]
            return np.array(np.memmap(fh, self.dtype, "r", offset, self.shape)[idx])

    def __array__(self, dtype=None) -> np.ndarray:
        return np.asarray(self[...], dtype)


_cached: tuple[tuple[str, int, int, int], np.ndarray | h5py.Dataset | Unheld] | None = None


def data(path: str | Path) -> np.ndarray | h5py.Dataset | Unheld:
    """`exchange/data` of volume `path`, kept for the next call on the same
    file. Mapped when contiguous, as tomoxide writes it: a yz plane then costs
    its page faults once per process instead of an h5py read every time (bin
    1: 1.5 s, then 0.05 s, against 5 s each). Unheld where not `HOLD`."""
    global _cached
    path = Path(path).resolve()
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size, st.st_ino)
    with _lock:
        if _cached is None or _cached[0] != key:
            _cached = None
            f = h5py.File(path, "r")
            d = f.get("exchange/data")
            if not isinstance(d, h5py.Dataset) or d.ndim != 3:
                f.close()
                raise Refused(f"{path} has no 3-D exchange/data")
            offset = d.id.get_offset()
            if not HOLD:
                d = Unheld(path, d.shape, d.dtype)
                f.close()
            elif offset is not None:
                d = np.memmap(path, dtype=d.dtype, mode="r", offset=offset, shape=d.shape)
                f.close()
            _cached = (key, d)
        return _cached[1]


def provenance(path: str | Path) -> dict[str, Any]:
    """`/tomo_pal/provenance` of volume `path`, empty when it has none."""
    with h5py.File(path, "r") as f:
        g = dxchange.record(f, "provenance")
        return {} if g is None else {k: v.item() if hasattr(v, "item") else v for k, v in g.attrs.items()}


def tilt_of(prov: dict[str, Any], refusal: str = "the volume's provenance names no tilt") -> float | None:
    """The tilt volume provenance `prov` names, None for a tomo volume (made
    in parallel beam); refused with `refusal` when it names neither. A volume
    from before tomo projects names no kind and is lamino."""
    if prov.get("kind") == "tomo":
        return None
    if "tilt_deg" not in prov:
        raise Refused(refusal)
    return float(prov["tilt_deg"])


def _within(what: str, i: int | None, n: int, of: str) -> int:
    if i is None:
        return n // 2
    if i >= n:
        raise Refused(f"{what} {i} is outside the {n}-{of} volume")
    return i


class VolumeParams(Params):
    volume: InPath  # h5 with exchange/data [z, y, x]


class SliceParams(VolumeParams):
    z: int | None = Field(None, ge=0)  # default: the middle slice


class SliceResult(Result):
    shape: tuple[int, int, int]
    z: int
    window: tuple[float, float]  # p0.5–p99.5


@op("volume.slice", cost="instant", params=SliceParams, result=SliceResult)
def slice_(ctx: Context, p: SliceParams) -> SliceResult:
    """Slice z of volume `volume` and its p0.5–p99.5 display window.
    Array: `slice` [y, x]."""
    d = data(p.volume)
    z = _within("slice", p.z, d.shape[0], "slice")
    sl = np.asarray(d[z], dtype=np.float32)
    return SliceResult(shape=d.shape, z=z, window=window(sl)).with_arrays(slice=sl)


class OrthoParams(SliceParams):
    y: int | None = Field(None, ge=0)  # default: the middle row
    x: int | None = Field(None, ge=0)  # default: the middle column


class OrthoResult(Result):
    shape: tuple[int, int, int]
    at: tuple[int, int, int]  # (z, y, x) the planes cross at
    window: tuple[float, float]  # the slice's p0.5–p99.5


# Interactive, not instant: a yz plane reads a page from every row of the volume.
@op("volume.ortho", cost="interactive", params=OrthoParams, result=OrthoResult)
def ortho(ctx: Context, p: OrthoParams) -> OrthoResult:
    """The slice at z and the xz and yz planes through (z, y, x) of volume
    `volume`, the planes `recon.preview` shows of a volume not yet made.
    Arrays: `slice` [y, x], `xz` [z, x], `yz` [z, y]."""
    d = data(p.volume)
    nz, ny, nx = d.shape
    at = (_within("slice", p.z, nz, "slice"), _within("row", p.y, ny, "row"), _within("column", p.x, nx, "column"))
    z, y, x = at
    sl = np.asarray(d[z], dtype=np.float32)
    xz = np.asarray(d[:, y, :], dtype=np.float32)
    yz = np.asarray(d[:, :, x], dtype=np.float32)
    return OrthoResult(shape=d.shape, at=at, window=window(sl)).with_arrays(slice=sl, xz=xz, yz=yz)


BAND_WINDOW = 31  # slices of the running median the band is read from
CHUNK = 64  # slices read per focus call


def _runs(on: np.ndarray) -> np.ndarray:
    """[first, last] of each run of True in `on`."""
    e = np.diff(np.concatenate(([0], on.astype(np.int8), [0])))
    return np.stack((np.flatnonzero(e == 1), np.flatnonzero(e == -1) - 1), axis=1)


def z_regions(
    focus: np.ndarray, step: int = 1, tomo: bool = False
) -> tuple[tuple[int, int] | None, list[tuple[int, int]], tuple[int, int] | None]:
    """The sample band, the air and the z wrap: slices (inclusive) of the
    focus median-filtered over `BAND_WINDOW` slices; `focus` holds every
    `step`-th slice's. Air is what lies outside the band within twice the
    least focus, none when that reaches half the peak. In laminography the
    band is the longest run at least half the peak, and as Fourier
    reconstruction's z is periodic, a sample the volume cuts at one end shows
    at the other: the wrap is the run sharper than air at the far end when the
    band's run reaches the near one. In a `tomo` volume every slice is made
    alike and the focus tells the object from air, not a sample from its
    mount: the band is the longest run sharper than air, the whole volume
    when there is no air, and there is no wrap."""
    w = max(1, BAND_WINDOW // step) | 1
    s = np.median(sliding_window_view(np.pad(focus, w // 2, mode="edge"), w), axis=1)
    if not s.size or s.max() <= 0:
        return None, [], None

    def at(run) -> tuple[int, int]:
        return int(run[0]) * step, int(run[1]) * step

    floor = s.min()
    has_air = 4 * floor < s.max()
    sharp = _runs(s > 2 * floor) if has_air else np.array([[0, s.size - 1]])
    on = sharp if tomo else _runs(s >= s.max() / 2)
    b0, b1 = on[np.argmax(on[:, 1] - on[:, 0])]
    if not has_air:
        return at((b0, b1)), [], None
    out = np.ones(s.size, bool)
    out[b0 : b1 + 1] = False
    air = [at(r) for r in _runs((s <= 2 * floor) & out)]
    if tomo:
        return at((b0, b1)), air, None
    lo, hi = sharp[(sharp[:, 0] <= b0) & (sharp[:, 1] >= b1)][0]
    wrap = None
    if hi == s.size - 1 and lo > 0 and sharp[0, 0] == 0:
        wrap = at(sharp[0])
    elif lo == 0 and hi < s.size - 1 and sharp[-1, 1] == s.size - 1:
        wrap = at(sharp[-1])
    return at((b0, b1)), air, wrap


class FocusParams(VolumeParams):
    step: int = Field(1, ge=1)  # score every step-th slice


class FocusResult(Result):
    shape: tuple[int, int, int]
    step: int
    peak_z: int
    peak_focus: float  # the focus at peak_z
    band: tuple[int, int] | None  # suggested sample slices, inclusive
    air: list[tuple[int, int]]  # slices outside the band within twice the least focus, inclusive
    wrap: tuple[int, int] | None  # slices the sample cut by the other end wraps into, inclusive; None in tomo


@op("volume.focus_by_z", cost="interactive", params=FocusParams, result=FocusResult)
def focus_by_z(ctx: Context, p: FocusParams) -> FocusResult:
    """The focus of every `step`-th slice of volume `volume` (its gradient
    energy inside a 0.92-FOV disk, weighed by how much more concentrated the
    gradient is than white noise's: the align ops' score) drawn as a curve,
    a suggested sample band and the air and the z wrap marked outside it
    (`z_regions`), in the geometry the volume's provenance names, else the
    project's. In laminography the band is the longest run of slices at
    least half as sharp as the sharpest stretch; in tomography, the longest
    run sharper than air, the whole object. Confirm the band by eye before
    `group.decide`."""
    tomo = provenance(p.volume).get("kind", ctx.project.data.geometry.kind) == "tomo"
    d = data(p.volume)
    nz = d.shape[0]
    focus: list[float] = []
    for z0 in range(0, nz, CHUNK * p.step):
        z1 = min(nz, z0 + CHUNK * p.step)
        focus += _core.focus_by_z(np.ascontiguousarray(d[z0 : z1 : p.step], dtype=np.float32))
        ctx.progress(z1 / nz, f"slice {z1}/{nz}")
    f = np.array(focus)
    band, air, wrap = z_regions(f, p.step, tomo)
    k = int(np.argmax(f))
    return FocusResult(
        shape=d.shape,
        step=p.step,
        peak_z=k * p.step,
        peak_focus=float(f[k]),
        band=band,
        air=air,
        wrap=wrap,
    ).with_arrays(focus=f)


class FovParams(VolumeParams):
    tag: str | None = None  # the scan it was made from; default: its provenance
    center_px: float | None = None  # full-resolution column; default: its provenance
    tilt_deg: float | None = None  # default: its provenance


class FovResult(Result):
    tag: str
    center_px: float
    tilt_deg: float | None  # None: in parallel beam
    r_lateral: float  # the radius the detector width allows
    full_z: tuple[int, int] | None  # the slices whose whole r_lateral disk is valid


def _seen(project: Project, volume: str | Path, tag: str | None, c: float | None, t: float | None):
    """Volume `volume`'s scan, center and tilt, the provenance's where not
    given, and what `_core.valid_fov` makes of them in the volume's voxels:
    the radius the detector's width allows and each slice's."""
    prov = provenance(volume)
    tag = tag if tag is not None else prov.get("tag")
    c = c if c is not None else prov.get("center_px")
    missing = f"{volume} has no provenance: pass tag, center_px and tilt_deg"
    t = t if t is not None else tilt_of(prov, missing)
    if tag is None or c is None:
        raise Refused(missing)
    scan, path = scans.find(project, tag)
    with h5py.File(path, "r") as f:
        _, h, w = f["exchange/data"].shape
    fov = json.loads(_core.valid_fov(w, h, units.center_for_scan(scan, c), t))
    k, rem = divmod(prov.get("bin", scan.bin), scan.bin)
    if rem or not k:
        raise Refused(f"{volume} is bin {prov['bin']}, not a multiple of scan {tag}'s bin {scan.bin}")
    nz, ny, nx = data(volume).shape
    # Of recon.run's depth, the scan's own slices from z0 on.
    z0 = prov.get("z0", 0)
    want = ((fov["depth"] - 2 * z0) // k, w // k, w // k)
    if (nz, ny, nx) != want:
        made = "x".join(map(str, want))
        raise Refused(f"{volume} is {nz}x{ny}x{nx}; scan {tag} reconstructs {made} ({units.beam(t)})")
    # export.bin's k-block means: a slice is as valid as its block's least
    # valid slice.
    radius = np.array(fov["radius"])[z0 : z0 + nz * k].reshape(nz, k).min(1)
    return tag, c, t, fov["r_lateral"] / k, radius / k


def seen(project: Project, volume: str | Path, box: Sequence[tuple[int, int]]) -> np.ndarray:
    """Which of `volume`'s voxels in `box`, (z, y, x) [start, stop), every
    projection saw: each slice's disk about the volume's middle. The rest is
    reconstructed from part of the turn."""
    radius = _seen(project, volume, None, None, None)[4]
    _, ny, nx = data(volume).shape
    (z0, z1), (y0, y1), (x0, x1) = box
    y, x = np.ogrid[y0:y1, x0:x1]
    return np.hypot(y - ny / 2, x - nx / 2)[None] <= radius[z0:z1, None, None]


@op("volume.valid_fov", cost="instant", params=FovParams, result=FovResult)
def valid_fov(ctx: Context, p: FovParams) -> FovResult:
    """The disk of volume `volume` every projection saw: what lies outside it
    is reconstructed from part of the turn. Its radius is at most `r_lateral`,
    reached on the slices `full_z`. The scan, center and tilt come from the
    volume's provenance unless given."""
    tag, c, t, lateral, radius = _seen(ctx.project, p.volume, p.tag, p.center_px, p.tilt_deg)
    full = np.flatnonzero(radius >= lateral)
    return FovResult(
        tag=tag,
        center_px=c,
        tilt_deg=t,
        r_lateral=lateral,
        full_z=(int(full[0]), int(full[-1])) if full.size else None,
    ).with_arrays(radius=radius)
