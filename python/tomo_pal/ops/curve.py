"""Per-frame shift curve: the frames against the reprojection of their own
volume, for motion that repeats with angle and that even/odd FRC cannot see.

Measure the curve on a scan's original frames, write the frames moved by it as
a new scan, reconstruct that at the center the measurement suggests, and measure
again on the original frames (`mcp/alignment.md`, "the shift curve"). Shifts and centers
in params, results and curves are full-resolution pixels.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import deque
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import wraps
from datetime import datetime
from itertools import count, islice
from pathlib import Path
from typing import Annotated, Any, Callable, Iterable, Literal

import h5py
import numpy as np
from pydantic import AfterValidator, BaseModel, Field, model_validator
from scipy import ndimage
from scipy.optimize import minimize, minimize_scalar

from tomo_pal import Exists, Refused, _core, dxchange, scans, units
from tomo_pal.artifacts import load_h5, save_h5, staged, written
from tomo_pal.dispatch import AGENTS, Context, refuse_record, validate, write_target
from tomo_pal.ops.align import MIN_PART_WORK, Recipe, TiltFocus, TiltScanResult, _band_as_read, _bar, _digest, _padded, _project_recipe, _recipe_at, _stem, _tilt, recon_gpus, stack_shape
from tomo_pal.ops.recon import _build_cli
from tomo_pal.ops.registry import LAMINO, REGISTRY, InPath, OptInPath, OptOutPath, OutputParams, Params, Result, ZRange, _Housekeeping, op
from tomo_pal.ops.scan import _import_lock, _put, _relative
from tomo_pal.ops.volume import provenance, tilt_of
from tomo_pal.project import CenterDecision, Project, Scan, Tag

# The attribute of a scan's /tomo_pal that says its frames were already moved.
CORRECTED = "curve"
LIGHT = "added_light"  # energy.light's /tomo_pal group, its mark the attribute of the same name
# The bands curve_measure tries when none is given: BAND slices every BAND // 2,
# each scored on SCORED frames.
BAND = 200
SCORED = 32
# The most GPUs a climb holds to its end, the others left to the GUI's ops.
# On RTX 5000 Adas a climb on a 200-slice band of the pouch scan took 618 s
# on one and 495 s on two; a curve loop, its rounds mostly the reprojector's
# on one GPU, 201 s and 190 s, so a loop takes one.
CLIMB_GPUS = 2
WORKERS = min(16, os.cpu_count() or 1)
# 40-frame chunks curve_measure reprojects and reads ahead of the one it
# registers; each holds both arrays, 335 MB at 1024 px.
AHEAD = 2
# With fail_cc: measured frames in a row under it that make a run.
FAIL_RUN = 3


def _halved(a: np.ndarray) -> np.ndarray:
    """Means of 2-pixel blocks along every axis, an odd end dropped."""
    for ax in range(a.ndim):
        n = a.shape[ax] // 2
        a = np.take(a, np.arange(2 * n), axis=ax)
        a = a.reshape(*a.shape[:ax], n, 2, *a.shape[ax + 1 :]).mean(axis=ax + 1)
    return a


def _bandpassed(a: np.ndarray, lp: float = 0.2, hp: float = 0.015) -> np.ndarray:
    a = a - a.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.rfftfreq(a.shape[1]), indexing="ij"))
    return np.fft.rfft2(a * w) * np.exp(-((f / lp) ** 2)) * (1 - np.exp(-((f / hp) ** 2)))


def register(ref: np.ndarray, mov: np.ndarray) -> tuple[float, float, float]:
    """The shift (rows, columns) of `mov` against `ref`, sub-pixel by a
    parabola through the correlation peak, and the normalised peak: 0 of a
    pair with a blank one, which shows nothing to register."""
    F, G = _bandpassed(ref), _bandpassed(mov)
    cc = np.fft.irfft2(G * F.conj(), s=ref.shape)
    norm = np.sqrt((np.abs(F) ** 2).sum() * (np.abs(G) ** 2).sum()) * 2 / np.prod(ref.shape)
    i = np.unravel_index(cc.argmax(), cc.shape)
    out = []
    for ax, n in enumerate(cc.shape):
        lo, hi = list(i), list(i)
        lo[ax] = (i[ax] - 1) % n
        hi[ax] = (i[ax] + 1) % n
        a, b, c = cc[tuple(lo)], cc[i], cc[tuple(hi)]
        den = a - 2 * b + c
        v = i[ax] + ((a - c) / (2 * den) if den else 0.0)
        out.append(v - n if v > n / 2 else v)
    return float(out[0]), float(out[1]), float(cc[i] / norm) if norm else 0.0


MATCH_SIDE = 512  # px a side at most that a band's rows are searched at for a layer


def same_layer(ref: np.ndarray, slices: np.ndarray) -> tuple[int, int, int, float]:
    """The row of band `slices` that shows layer `ref`, the whole px (rows,
    columns) it lies from `ref` by, and the normalised correlation peak:
    a curve and a center move the sample in the band, so one row number is
    not one layer. Every row is tried coarsely, the best one at full size."""
    k = max(1, -(-max(ref.shape) // MATCH_SIDE))
    row = max(range(len(slices)), key=lambda i: register(ref[::k, ::k], slices[i, ::k, ::k])[2])
    dy, dx, peak = register(ref, slices[row])
    return row, round(dy), round(dx), peak


def _moved_from(path: Path) -> str | None:
    """The scan whose frames scan file `path`'s were moved from, by a curve or
    to the reference magnification; None: they are the original frames."""
    try:
        with h5py.File(path, "r") as f:
            mark = dxchange.attrs(f).get(CORRECTED)
    except OSError as e:
        # h5py's own names no file.
        raise Refused(f"{path} is not a scan's h5 file ({e})") from e
    return None if mark is None else json.loads(mark)["source"]


def _light_mark(path: Path) -> dict[str, Any] | None:
    """energy.light's mark on scan file `path`; None: no light was taken off."""
    try:
        with h5py.File(path, "r") as f:
            mark = dxchange.attrs(f, LIGHT).get(LIGHT)
    except OSError as e:
        raise Refused(f"{path} is not a scan's h5 file ({e})") from e
    return None if mark is None else json.loads(mark)


def lit_from(path: Path) -> str | None:
    """The scan whose frames scan file `path`'s were made from by
    energy.light; None: no light was taken off them."""
    mark = _light_mark(path)
    return None if mark is None else mark["source"]


def _refuse_rederived(path: Path, tag: str) -> None:
    """Refused where scan file `path`'s frames had the light taken off after
    they were moved: what reads again the scan they were moved from drops
    the light. Frames moved after it was taken off read again with it."""
    source, mark = _moved_from(path), _light_mark(path)
    # A mark of before `moved_from` was recorded: as if lit after the move.
    if source is not None and mark is not None and mark.get("moved_from", source) == source:
        raise Refused(
            f"scan {tag} is {mark['source']}'s frames, moved from {source}, less the added light: "
            f"move {source} again, then take the light off with energy.light"
        )


def _refuse_corrected(path: Path, tag: str) -> None:
    _refuse_rederived(path, tag)
    source = _moved_from(path)
    if source is not None:
        raise Refused(f"scan {tag} is already moved: use the scan it was made from, {source}")


def _refuse_part(volume: str, prov: dict[str, Any]) -> None:
    # z0 is 0 only for a depth that is the whole volume's, which is no part.
    if prov.get("z0"):
        z0, whole = prov["z0"], prov["whole_depth"]
        raise Refused(
            f"{volume} holds slices {z0}-{whole - z0 - 1} of the whole volume's {whole} (recon.run's depth): "
            "a curve's band is rows of the whole volume"
        )


class MeasureParams(OutputParams):
    tag: str  # the scan with the original frames
    volume: InPath  # a reconstruction of this scan or of one moved from it
    center_px: float | None = None  # the volume's; default: its provenance
    tilt_deg: float | None = None  # the volume's; default: its provenance
    z: ZRange | None = None  # [z0, z1) of the volume; default: of its 200-slice bands every 100, the best matched
    per_frame: bool = False  # every frame measured and moved by its own shift; default: by the smooth curve
    step_deg: float = Field(0.5, gt=0)  # without per_frame: the spacing of the measured frames
    smooth_deg: float = Field(1.0, ge=0)  # gaussian sigma of the smooth curve
    far_px: float = Field(5.0, gt=0)  # a frame this far off its neighbours' median failed to register
    roll_deg: float = 0.0  # the frames turned by this before they are measured, as align.curve_apply turns them
    fail_cc: float | None = Field(None, gt=0, lt=1)  # 3 measured frames or more in a row under this correlation failed to register
    out: OptOutPath = None  # default artifacts/<tag>_curve_c<center>_<digest>.h5


class MeasureResult(Result):
    center_px: float
    tilt_deg: float | None  # None: in parallel beam
    roll_deg: float = 0.0  # the frames were measured turned by this
    z: tuple[int, int]
    per_frame: bool
    n_measured: int
    n_far: int  # frames that failed to register: left out of the means, moved by the curve
    cc_median: float
    mean_dy_px: float
    mean_dx_px: float
    rms_dy_px: float  # of the measurements, mean removed
    rms_dx_px: float
    off_curve_dy_px: float  # RMS of the measurements about the smooth curve
    off_curve_dx_px: float
    next_center_px: float  # center_px + mean_dx_px
    n_failed: int | None = None  # fail_cc only: the scan's frames in runs under it, which the curve bridges


def _runs(low: np.ndarray, least: int, closed: bool = False) -> np.ndarray:
    """Which of `low` are in a run of `least` or more in a row; `closed`,
    the last is next to the first."""
    if closed and low.any() and not low.all():
        # From a frame that is not low: no run then crosses the ends.
        k = int(np.argmin(low))
        return np.roll(_runs(np.roll(low, -k), least), k)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], low, [False]]).astype(np.int8)))
    out = np.zeros(low.size, bool)
    for a, b in zip(edges[::2], edges[1::2]):
        out[a:b] = b - a >= least
    return out


def _closed(th: np.ndarray) -> bool:
    """Whether angles `th` go once round the turn and leave no gap: the last
    frame then sees the object as the first one does."""
    if th.size < 3:
        return False
    step = float(np.median(np.diff(th)))
    return th[-1] - th[0] <= 360.0 + step / 2 and _gap(th) <= 2 * step


def _window(sigma: float) -> int:
    """The frames a frame's shift is read against: within 2 sigma, three at least."""
    return max(3, 2 * int(np.ceil(2 * sigma)) + 1)


def _far(measured: np.ndarray, among: np.ndarray, w: int, far_px: float) -> np.ndarray:
    """Which frames' shifts `measured` are over `far_px`, in dy or dx, off
    the median of the `w` frames of `among` taken about them: beyond an end
    the frames as far inside it, so that an end frame is read against its
    neighbours and not against itself. A whole turn's last frame is no
    neighbour of its first: the stage drifts in between, 49 px in dx on
    the 261031 tape scan."""
    about = ndimage.median_filter(among, size=(w, 1), mode="mirror")
    off = np.abs(measured - about).max(axis=1)
    far = off > far_px
    if far.all():
        # Never every frame: the one least off its neighbours stays.
        far[off.argmin()] = False
    return far


def _bridged(th: np.ndarray, measured: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """`measured` with the frames not in `keep` on lines between those that
    are, and beyond the first and last of them at theirs."""
    return np.column_stack([np.interp(th, th[keep], measured[keep, i]) for i in (0, 1)])


def _beside(on: np.ndarray, reach: int) -> np.ndarray:
    """Which frames not `on` are within `reach` frames of one that is."""
    out = np.zeros_like(on)
    for k in range(1, reach + 1):
        after, before = np.roll(on, k), np.roll(on, -k)
        after[:k] = before[-k:] = False
        out |= after | before
    return out & ~on


def failed_runs(
    th: np.ndarray,
    measured: np.ndarray,
    sigma: float,
    far_px: float,
    cc: np.ndarray,
    fail_cc: float,
    known: np.ndarray | None = None,
) -> np.ndarray:
    """Which frames failed to register by their correlations `cc`: those in
    runs of FAIL_RUN or more under `fail_cc`, and from each run's ends the
    frames on, one at a time, while the next is over `far_px` off the line
    between the frames beyond its neighbours (its median over them: the
    run and the frames within 2 sigma of it bridged). A run's edge frames
    correlate a little over the limit and sit on the failed registration
    all the same: on the 261109 SOC100 scan at 8340 eV two of them, cc
    0.56, were 181 and 100 px off, where their own neighbours' median, the
    run's, passed them, and the curve through them was 166 px off. On a
    scan of a whole turn a run of correlations goes on from the last frame
    to the first, which see the object alike; it grows by shifts read in
    the order the frames were taken (`_far`). Frames `known` to have
    failed, a loop's in its rounds before, are failed whatever they
    measure now, and runs grow from them too."""
    w = _window(sigma)
    failed = _runs(cc < fail_cc, FAIL_RUN, _closed(th))
    if known is not None:
        failed = failed | known
    while failed.any():
        near = _beside(failed, w // 2)
        if (failed | near).all():
            break
        off = _far(measured, _bridged(th, measured, ~(failed | near)), w, far_px)
        more = off & _beside(failed, 1)
        if not more.any():
            break
        failed |= more
    return failed


def frame_shifts(
    th: np.ndarray,
    measured: np.ndarray,
    sigma: float,
    far_px: float,
    cc: np.ndarray | None = None,
    fail_cc: float | None = None,
    known: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """Shifts `measured` [n, 2] (dy, dx) of frames taken in turn at
    increasing angles `th`: each frame's own and the smooth curve through them (gaussian sigma
    `sigma` frames), both less the mean, and which frames are far. A frame
    over `far_px` off the median of its neighbours (within 2 sigma, three
    frames at least) in either failed to register. It is left out of the
    mean, the curve bridges it, and its own shift is the curve's: kept in
    the curve, one such frame would pull its neighbours by up to a quarter
    of its error. With the frames' correlations `cc` and `fail_cc`, the
    frames of `failed_runs` failed too: a run is its own neighbours' median,
    which `far_px` then takes for the curve. The others are then read
    against their neighbours with those runs bridged. `known` is
    `failed_runs`'s."""
    w = _window(sigma)
    if cc is None or fail_cc is None:
        far = _far(measured, measured, w, far_px)
    else:
        failed = failed_runs(th, measured, sigma, far_px, cc, fail_cc, known)
        far = failed | _far(measured, _bridged(th, measured, ~failed), w, far_px)
    keep = ~far
    mean = measured[keep].mean(axis=0)
    bridged = _bridged(th, measured, keep) - mean
    smooth = ndimage.gaussian_filter1d(bridged, sigma, axis=0, mode="nearest") if sigma else bridged
    return np.where(far[:, None], smooth, measured - mean), smooth, far


def _measure_out(p: MeasureParams, _: Project) -> dict[str, str]:
    c = "volume" if p.center_px is None else _stem(p.center_px)
    return {"out": f"artifacts/{p.tag}_curve_c{c}_{_digest(p, ('fail_cc',))}.h5"}


def _slices(volume: str, z0: int, z1: int) -> np.ndarray:
    """Slices [z0, z1) of `volume`, each less its mean."""
    with h5py.File(volume, "r") as f:
        band = np.asarray(f["exchange/data"][z0:z1], np.float32)
    return band - band.mean(axis=(1, 2), keepdims=True)


def _prepped(path: Path, index: list[int], roll: float) -> Any:
    """Frames `index` of scan file `path` as `_core.prep_frames` reads them,
    turned by `roll` about their middle as `align.curve_apply` turns them:
    the transmission turned, and logged again."""
    frames = _core.prep_frames(path, index)
    if not roll:
        return frames
    none = [0.0] * len(index)
    turned = _core.move_frames(np.exp(-np.asarray(frames)), none, none, roll)
    # The spline can dip under zero beside an edge: floored as tomoxide's −log floors it.
    return -np.log(np.maximum(turned, 1e-6))


def _climb_gpus(project: Project, tag: str, z: tuple[int, int] | None, every: int = 1) -> int:
    """How many GPUs tomoxide splits a climb's band focus of slices `z`
    (None: a BAND-slice band) of every `every`th frame of scan `tag` over,
    CLIMB_GPUS at most."""
    nproj, _, n = stack_shape(project, tag)
    rows = BAND if z is None else z[1] - z[0]
    return max(1, min(CLIMB_GPUS, rows, rows * n * n * (nproj // every) // MIN_PART_WORK))


def _best_band(
    ctx: Context,
    volume: str,
    depth: int,
    path: Path,
    index: list[int],
    theta: np.ndarray,
    geometry: tuple[float | None, float, int],
    roll: float,
) -> tuple[int, int]:
    """Of the BAND-slice bands every BAND // 2 of `volume`, the one whose
    reprojection at `geometry` (tilt, scan center, rows) matches SCORED of the
    frames `index` of scan file `path`, turned by `roll`, best, by median
    correlation. The focus peak of a noisy volume can sit on a layer of noise."""
    starts = list(range(0, max(depth - BAND, 0) + 1, BAND // 2))
    if starts[-1] + BAND < depth:
        starts.append(depth - BAND)
    pick = index[:: -(-len(index) // SCORED)]
    frames = [_halved(a) for a in np.asarray(_prepped(path, pick, roll))]
    best = (-np.inf, 0, 0)
    for k, z0 in enumerate(starts):
        z1 = min(z0 + BAND, depth)
        ctx.progress(0.0, f"band {k + 1}/{len(starts)}: slices {z0}-{z1}")
        rp = _core.LaminoReprojector(_slices(volume, z0, z1), z0, depth, *geometry)
        cc = np.median([register(_halved(r), g)[2] for r, g in zip(rp.project(theta[pick].tolist()), frames)])
        best = max(best, (cc, z0, z1))
    return best[1], best[2]


@dataclass(frozen=True)
class _Sight:
    """What a measurement registers: frames `index`, every `stride`th, of
    scan `scan` at `path`, its angles `theta` `step` apart and its frames
    `rows` high, against a `depth`-row volume at `tilt` (None: parallel
    beam)."""

    scan: Scan
    path: Path
    theta: np.ndarray
    index: list[int]
    stride: int
    step: float
    rows: int
    depth: int
    tilt: float | None

    def geometry(self, center: float) -> tuple[float | None, float, int]:
        """A reprojector's, at full-resolution `center`."""
        return self.tilt, units.center_for_scan(self.scan, center), self.rows


def _at(tilt: float | None) -> dict[str, float]:
    """`tilt` as `recon.run` takes it: parallel beam states none."""
    return {} if tilt is None else {"tilt_deg": tilt}


def _sight(project: Project, p: MeasureParams) -> tuple[_Sight, float]:
    """What `p` measures, checked against its volume, and the center."""
    scan, path = scans.find(project, p.tag)
    _refuse_corrected(path, p.tag)
    prov = provenance(p.volume)
    if prov.get("bin", scan.bin) != scan.bin:
        raise Refused(f"{p.volume} is bin {prov['bin']}; scan {p.tag} is bin {scan.bin}")
    _refuse_part(p.volume, prov)
    missing = f"{p.volume} has no provenance: pass center_px and tilt_deg"
    center = p.center_px if p.center_px is not None else prov.get("center_px")
    tilt = p.tilt_deg if p.tilt_deg is not None else tilt_of(prov, missing)
    if center is None:
        raise Refused(missing)
    theta = _angles(path, p.tag)
    with h5py.File(path, "r") as f:
        rows, cols = f["exchange/data"].shape[1:]
    with h5py.File(p.volume, "r") as f:
        depth, *across = f["exchange/data"].shape
    if across != [cols, cols]:
        raise Refused(f"{p.volume} is {tuple(across)} across; scan {p.tag}'s frames are {cols} wide")
    step = float(np.median(np.diff(theta)))
    stride = 1 if p.per_frame else max(1, round(p.step_deg / step))
    index = list(range(0, theta.size, stride))
    return _Sight(scan, path, theta, index, stride, step, rows, depth, tilt), float(center)


def _angles(path: Path, tag: str) -> np.ndarray:
    """Scan `tag`'s angles at `path`, refused unless they increase: a curve
    is read along them, its frames' neighbours and half-turn partners by
    their order."""
    theta = scans.theta_deg(path)
    if (np.diff(theta) <= 0).any():
        raise Refused(f"scan {tag}: the angles do not increase")
    return theta


def _half_turn(theta: np.ndarray) -> int:
    """How many frames on a frame's half-turn partner is; 0 for a scan whose
    frames are not such pairs, a half turn's."""
    h = theta.size // 2
    paired = not theta.size % 2 and np.abs(theta[h:] - theta[:h] - 180).max() <= 0.25 * np.median(np.diff(theta))
    return h if paired else 0


def _paired(u: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
    """The parts of a per-frame curve a frame and its half-turn partner
    share and differ by."""
    even, odd = (u[:h] + u[h:]) / 2, (u[:h] - u[h:]) / 2
    return np.r_[even, even], np.r_[odd, -odd]


def _inside(z: tuple[int, int], depth: int) -> None:
    if not 0 <= z[0] < z[1] - 1 < depth:
        raise Refused(f"z {tuple(z)}: not inside the volume's {depth} rows")


def _registered(ctx: Context, s: _Sight, rp: Any, read: Callable[[list[int]], Any]) -> np.ndarray:
    """Each of `s`'s frames, as `read` gives them by index, against `rp`'s
    reprojection at its angle: [n, 3] dy, dx in full-resolution pixels and
    the correlation."""

    def one(q: tuple[np.ndarray, np.ndarray]) -> tuple[float, float, float]:
        return register(_halved(q[0]), _halved(q[1]))

    todo = (s.index[i : i + 40] for i in range(0, len(s.index), 40))
    res: list[tuple[float, float, float]] = []
    # The GPU reprojects and the frames are read while earlier chunks register.
    with ThreadPoolExecutor(1) as gpu, ThreadPoolExecutor(1) as io, ThreadPoolExecutor(WORKERS) as pool:

        def submit(chunk: list[int]):
            return gpu.submit(rp.project, s.theta[chunk].tolist()), io.submit(read, chunk)

        ahead = deque(submit(c) for c in islice(todo, AHEAD))
        while ahead:
            ref, frames = ahead.popleft()
            ahead.extend(submit(c) for c in islice(todo, 1))
            res += pool.map(one, zip(ref.result(), np.asarray(frames.result())))
            ctx.progress(len(res) / len(s.index), f"{len(res)}/{len(s.index)} frames")
    m = np.array(res)
    m[:, :2] *= 2 * s.scan.bin
    return m


def _fitted(
    p: MeasureParams,
    s: _Sight,
    z: tuple[int, int],
    center: float,
    m: np.ndarray,
    sharpest: Callable[[np.ndarray, np.ndarray, float], float] | None = None,
    owned: Callable[[np.ndarray], np.ndarray] | None = None,
    known: np.ndarray | None = None,
) -> MeasureResult:
    """`p`'s result of measurements `m` (`_registered`) against a volume at
    `center`, its curve saved as `p.out`. `next_center_px` is `center` moved
    by the mean dx or, with `sharpest`, what that gives for the frames' dy,
    dx and that center. With `owned`, the curve and the frames' shifts are
    what it makes of them. `known`, with `fail_cc`: the measured frames that
    failed before (`failed_runs`)."""
    theta, th = s.theta, s.theta[s.index]
    failed = None
    cc: tuple[Any, ...] = ()
    sigma = p.smooth_deg / (s.stride * s.step)
    if p.fail_cc is not None:
        cc = m[:, 2], p.fail_cc
        low = failed_runs(th, m[:, :2], sigma, p.far_px, *cc, known)
        if low.all():
            raise Refused(
                f"fail_cc {p.fail_cc:g}: every measured frame is under it (median {np.median(m[:, 2]):.2f}): "
                "the geometry or the volume is wrong, or this band's correlations are all low; pass a lower one"
            )
        # On every frame of the scan: from a run's first measured frame to its last.
        failed = np.interp(np.arange(theta.size), s.index, low) == 1
    own, smooth, far = frame_shifts(th, m[:, :2], sigma, p.far_px, *cc, known=known)
    keep = ~far
    # On every frame; with per_frame every frame is measured.
    curve = np.column_stack([np.interp(theta, th, smooth[:, i]) for i in (0, 1)])
    shifts = own if p.per_frame else curve
    if owned:
        curve, shifts = owned(curve), owned(shifts)
    mean = m[keep, :2].mean(axis=0)
    by_dx = center + float(mean[1])
    rms = m[keep, :2].std(axis=0)
    off = np.sqrt(np.mean((own - smooth)[keep] ** 2, axis=0))
    r = MeasureResult(
        center_px=center,
        tilt_deg=s.tilt,
        roll_deg=p.roll_deg,
        z=(z[0], z[1]),
        per_frame=p.per_frame,
        n_measured=len(s.index),
        n_far=int(far.sum()),
        cc_median=float(np.median(m[:, 2])),
        mean_dy_px=float(mean[0]),
        mean_dx_px=float(mean[1]),
        rms_dy_px=float(rms[0]),
        rms_dx_px=float(rms[1]),
        off_curve_dy_px=float(off[0]),
        off_curve_dx_px=float(off[1]),
        next_center_px=sharpest(shifts[:, 0], shifts[:, 1], by_dx) if sharpest else by_dx,
        n_failed=None if failed is None else int(failed.sum()),
        artifacts=[p.out],
    )
    arrays = {
        "theta_deg": theta,
        "dy_px": shifts[:, 0],
        "dx_px": shifts[:, 1],
        "dy_smooth": curve[:, 0],
        "dx_smooth": curve[:, 1],
        "measured": np.column_stack([th, m]),
    }
    if failed is not None:
        arrays["failed"] = failed
    # A curve measured without fail_cc is the file it was before there was one.
    meta = r.model_dump(mode="json", exclude={"artifacts"} | ({"n_failed"} if failed is None else set())) | {"tag": p.tag}
    save_h5(p.out, meta, **arrays)
    return r.with_arrays(**arrays)


@op(
    "align.curve_measure",
    cost="job",
    params=MeasureParams,
    result=MeasureResult,
    gpu=True,
    default_out=_measure_out,
    scans=("tag",),
)
def curve_measure(ctx: Context, p: MeasureParams) -> MeasureResult:
    """Reproject the sample band of `volume` at the angles of scan `tag` and
    register each frame to it: the shift of every frame from where the volume
    says it should be. Without `z` the band is the one whose reprojection
    matches the frames best, not the sharpest, which on a noisy volume can be
    a layer of noise. `next_center_px` is where the center goes for the next
    round. Read `cc_median` first (0.72-0.84 on the 261031 scan; near 0.1 the
    geometry or volume is wrong, and the curve means nothing). A shift that
    follows one turn in dx, dy can be a harmless in-plane move of the object.
    With `per_frame`, every frame is measured and moved by its own shift. On
    the 261105 SOC20 scans the frames sat 0.15-0.5 px RMS off a 1° smooth
    curve (`off_curve_*_px`); moved by the curve, they keep that, and
    even/odd reads it as noise. Per frame took even/odd SNR from 124 to 187
    on the step scan, and the 1000-frame fly scan's resolution against two
    other scans of the region from 1.50 to 1.42 µm. It is off by default:
    on six 261003 and 261031 scans, halves of the frames aligned apart
    agreed within 0.02 of mid-band FRC either way, where even/odd of one
    alignment, fitted to both halves, rose by up to 0.06. A frame over `far_px`
    off the median of its neighbours failed to register: it is left out of
    the means and moved by the curve (`n_far`). With `roll_deg` each frame
    is turned by it about its middle before it is registered, as
    `align.curve_apply` turns it: for a `volume` of frames so turned, whose
    curve is then applied with that roll. Arrays in `out`:
    `theta_deg`; `dy_px` and `dx_px`, mean removed, which
    `align.curve_apply` moves each frame by; `dy_smooth` and `dx_smooth`,
    the smooth curve (gaussian sigma `smooth_deg`) on every frame, for
    carrying a shift to other frames or angles; and `measured` [n, 4]:
    angle, dy, dx, correlation. With `fail_cc`, three or more measured
    frames in a row with a correlation under it failed to register as
    well, whatever their shifts: `far_px` reads a frame against its
    neighbours, and a run of failed frames is its own neighbours (on the
    261109 SOC100 pouch scans the registration failed in two windows of
    the turn, 54-68° and 150-163°, 56 of 720 frames, 28-43 of them with a
    correlation under 0.5, up to 521 px off with a curve drawn through
    them). A run takes in the frames at its ends that sit over `far_px`
    off the line between the frames beyond them, whatever their
    correlation, and on a scan of a whole turn a run of correlations goes
    on from the last frame to the first, which see the object alike. A
    shift is read only against the frames taken before and after it: the
    stage drifts over a turn, 49 px in dx on the 261031 tape scan, whose
    first five frames, read against its last, the curve moved up to 32 px
    wrong. The curve bridges a run like any failed frame,
    `n_failed` counts the scan's frames in runs and `out` holds them as
    `failed`, one flag a frame. There is no default: a good band's
    correlations are 0.72-0.84 on the 261031 scan and 0.16-0.22 on the
    261003 toothpick. On the stored first measurements of those five
    SOC100 scans 0.5 marks 30-52 frames, all inside the two windows, and
    leaves the curve within 6 px of one bridged over the whole windows
    (143-295 px without), and their loops with it ended inside the curve
    rule (`align.curve_loop`).
    Refused when every measured frame is failed."""
    s, center = _sight(ctx.project, p)
    geometry = s.geometry(center)
    z0, z1 = p.z if p.z is not None else _best_band(ctx, p.volume, s.depth, s.path, s.index, s.theta, geometry, p.roll_deg)
    _inside((z0, z1), s.depth)
    ctx.progress(0.0, f"loading slices {z0}-{z1}")
    rp = _core.LaminoReprojector(_slices(p.volume, z0, z1), z0, s.depth, *geometry)
    m = _registered(ctx, s, rp, lambda chunk: _prepped(s.path, chunk, p.roll_deg))
    return _fitted(p, s, (z0, z1), center, m)


class _Moved(OutputParams):
    """The params of an op that writes scan `tag`'s frames moved as scan
    `new_tag`."""

    @model_validator(mode="after")
    def _keeps_tag(self) -> Any:
        if self.new_tag == self.tag:
            raise ValueError(f"new_tag: scan {self.tag} keeps the original frames; name the moved ones")
        return self


class ApplyParams(_Moved):
    tag: str  # the scan the curve was measured on
    curve: InPath  # an `align.curve_measure` artifact
    new_tag: Tag
    roll_deg: float | None = None  # also turn each frame about its middle, scipy.ndimage.rotate's sign; default: the curve's own
    out: OptOutPath = None  # default h5/<new_tag>_bin<bin>.h5


class ApplyResult(Result):
    tag: str
    h5: str
    shape: tuple[int, int, int]


def _apply_out(p: ApplyParams, project: Project) -> dict[str, str]:
    s = project.reload().find_scan(p.tag)
    if s is None:
        raise Refused(f"no scan {p.tag}")
    return {"out": f"h5/{p.new_tag}_bin{s.bin}.h5"}


def _curve(path: str | Path, name: str, what: str, keys: tuple[str, ...] = ()) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Curve file `path`, given as `name`, as `load_h5` reads it; refused
    unless it is `what`: a meta holding `keys`, and theta_deg, dy_px, dx_px."""
    with h5py.File(path, "r") as f:
        text = f.attrs.get("meta")
    try:
        meta = json.loads(text)
    except (TypeError, ValueError):
        meta = None
    if not isinstance(meta, dict):
        raise Refused(f"{name}: not {what} (no meta)")
    a = load_h5(path)[1]
    lack = [k for k in ("theta_deg", "dy_px", "dx_px") if k not in a] + [k for k in keys if k not in meta]
    if lack:
        raise Refused(f"{name}: not {what} (no {', '.join(lack)})")
    return meta, a


def _shifts(scan: Scan, path: Path, curve: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """The `align.curve_measure` artifact `curve` of scan `scan` at `path`:
    its meta and its dy, dx in the scan's own pixels."""
    meta, arrays = _curve(curve, curve, "an align.curve_measure artifact")
    if meta.get("tag") != scan.tag:
        raise Refused(f"{curve} was measured on scan {meta.get('tag')}, not {scan.tag}")
    if not np.array_equal(scans.theta_deg(path), arrays["theta_deg"]):
        raise Refused(f"{curve}: its angles are not those of scan {scan.tag}")
    return meta, arrays["dy_px"] / scan.bin, arrays["dx_px"] / scan.bin


def _centered(ctx: Context, center_px: float, curve: str) -> dict[str, Any]:
    """What a scan of frames moved by `curve` holds of its center: the
    frames' axis after the move, decided by the curve."""
    by = "agent" if ctx.caller in AGENTS else "user"
    d = CenterDecision(field="center_px", value=center_px, by=by, evidence=[_relative(ctx, curve)], method="curve")
    return {"center_px": center_px, "decisions": [d]}


def _copied(f: h5py.File, g: h5py.File, but: set[str]) -> h5py.Group:
    """Scan file `f` copied into `g` but for datasets `but` of its /exchange:
    `g`'s /exchange, to write them in."""
    for k, v in f.attrs.items():
        g.attrs[k] = v
    for n in f:
        if n != "exchange":
            f.copy(n, g)
    ex = g.require_group("exchange")
    for n in f["exchange"]:
        if n not in but:
            f.copy(f"exchange/{n}", ex)
    return ex


def _write_moved(
    path: Path,
    dst: Path,
    move: Callable[[np.ndarray, int, int], np.ndarray],
    mark: dict,
    on_frames: Callable[[int, int], None],
) -> tuple[int, int, int]:
    """Scan file `path` copied to `dst` with the transmission of its frames
    [s, e) as `move(t, s, e)` makes it, `mark` (its `source` the scan of
    `path`) as its /tomo_pal curve attribute; the frames' shape."""
    with h5py.File(path, "r") as f, h5py.File(dst, "w") as g:
        src = f["exchange/data"]
        ex = _copied(f, g, {"data"})
        dxchange.record(g, write=True).attrs[CORRECTED] = json.dumps(mark)
        dark, flat, drift, weight = (np.asarray(a) for a in _core.flat_field(path))
        d = ex.create_dataset("data", src.shape, dtype=src.dtype)
        for s in range(0, src.shape[0], 64):
            e = min(s + 64, src.shape[0])
            span = np.maximum(flat + weight[s:e, None, None] * drift - dark, 1)
            t = (src[s:e].astype(np.float32) - dark) / span
            t = np.asarray(move(t, s, e)) * span + dark
            if np.issubdtype(src.dtype, np.integer):
                r = np.iinfo(src.dtype)
                t = np.clip(np.rint(t), r.min, r.max)
            d[s:e] = t.astype(src.dtype)
            on_frames(e, src.shape[0])
        return src.shape


@op(
    "align.curve_apply",
    cost="job",
    params=ApplyParams,
    result=ApplyResult,
    default_out=_apply_out,
    writes_scan="new_tag",
    scans=("tag",),
)
def curve_apply(ctx: Context, p: ApplyParams) -> ApplyResult:
    """Write the frames of scan `tag` moved by `curve` as new scan `new_tag`
    in the same group, so each round interpolates the original frames once.
    The new file is as large as the scan. An existing tag other than `tag` is
    replaced only with `overwrite`. Its center is the curve's
    `next_center_px`, recorded as the new scan's own. Without `roll_deg` the frames are also turned by the
    roll `curve` was measured at, its `roll_deg`: the curve is the shift of
    frames so turned."""
    scan, path = scans.find(ctx.project, p.tag)
    _refuse_corrected(path, p.tag)
    meta, dy, dx = _shifts(scan, path, p.curve)
    roll = float(meta.get("roll_deg", 0.0)) if p.roll_deg is None else p.roll_deg
    out = Path(p.out)
    with _import_lock(ctx, p.new_tag):
        # Rechecked under the lock; the dispatcher checked the tag before it.
        if ctx.project.reload().find_scan(p.new_tag) and not p.overwrite:
            raise Exists(f"scan {p.new_tag}")
        refuse_record(ctx.project, "out", out, {p.new_tag})
        mark = {"source": p.tag, "curve": _relative(ctx, p.curve), "roll_deg": roll}
        with staged(out) as part:
            shape = _write_moved(
                path,
                part,
                lambda t, s, e: _core.move_frames(t, dy[s:e].tolist(), dx[s:e].tolist(), roll),
                mark,
                lambda e, n: ctx.progress(e / n, f"{e}/{n} frames"),
            )
            h5 = _relative(ctx, p.out)
            entry = Scan(
                tag=p.new_tag,
                kind=scan.kind,
                raw=scan.raw,
                h5=h5,
                bin=scan.bin,
                group=scan.group,
                **_centered(ctx, float(meta["next_center_px"]), p.curve),
            )
            ctx.project.commit(lambda f: _put(f, entry, p.overwrite), {out: part})
    return ApplyResult(tag=p.new_tag, h5=h5, shape=shape, artifacts=[p.out])


# How far from the center the mean dx gives a round looks for the one its
# band is sharpest at, and how near it gets (px).
CENTER_REACH_PX = 2.0
CENTER_TOL_PX = 0.02
# What ends a loop's rounds: upstream's rule, the smooth curve moving under
# max_change_px, or the curve rule, for the volumes a 3D-XANES map is made of.
StopRule = Literal["change", "curve"]
StopReason = Literal["converged", "stalled", "cycle", "focus fell", "budget"]
# What the last two pending curves on a loop's path say: still contracting
# (q under STALL_Q), drifting on (cosine over DRIFT_COS), flipping (under
# CYCLE_COS), or at a floor of noise (about -0.5, between).
Tail = Literal["contracting", "drift", "floor", "cycle"]
# The curve rule's max_update_px and stall_px in the scan's own pixels (0.02
# and 0.06 full px at bin 4), set on the 261109 LIB and pouch map-energy loops
# at bin 4; the stall is also the knee a falling focus is read from.
MAX_UPDATE_SCAN_PX = 0.005
STALL_SCAN_PX = 0.015
STALL_Q = 0.8
CYCLE_COS = -0.8
DRIFT_COS = 0.2
# A band focus this far under the knee's has fallen.
FOCUS_FALL = 0.001
# An extrapolated step this many times the last round's update or more is not
# taken.
MPE_MAX_STEP = 10.0


class LoopParams(_Moved):
    tag: str  # the scan with the original frames
    volume: InPath  # a reconstruction of it: the center, tilt and recipe the rounds start at
    new_tag: Tag  # the frames moved by the rounds' curve
    z: ZRange | None = None  # [z0, z1) every round measures; default: the band round 0 picks
    max_rounds: int = Field(12, ge=1)
    max_change_px: float = Field(0.1, gt=0)  # stop once a round moves the smooth curve by less; stop_rule curve does not read it
    stop_rule: StopRule = "change"  # change: max_change_px; curve: the curve rule, for a 3D-XANES map energy
    max_update_px: float | None = Field(None, gt=0)  # curve: the applied and the pending update less the object's move; full px; default 0.005 scan px
    stall_px: float | None = Field(None, gt=0)  # curve: pending under this and no longer shrinking is a stall; full px; default 0.015 scan px
    min_gain: float | None = Field(None, ge=0)  # curve: the band_focus gain under this; default 0.001
    max_center_px: float | None = Field(None, gt=0)  # curve: the round's center step under this; full px; default 0.3
    pin_translation: bool | None = None  # later rounds keep the first curve's move of the object; default: with stop_rule curve
    mpe_after: int | None = Field(None, ge=0)  # one extrapolated round after this one; 0: none; default 3 with stop_rule curve, else 0
    fail_cc: float | None = Field(None, gt=0, lt=1)  # align.curve_measure's, every round: runs of frames under it are bridged and left out of the rule's numbers
    per_frame: bool = False  # align.curve_measure's: the frames moved by their own shifts
    seed: OptInPath = None  # an `align.stage_curve`, or any scan's curve, that round 0's band is of
    left: Annotated[list[str] | None, _Housekeeping] = None  # an earlier run's rounds' curves past max_rounds, removed with overwrite; default: those at the submit
    frames_on_gpu: bool = True  # the whole stack on the GPU; off: in host memory, a chunk of angles uploaded at a time
    roll_deg: float = 0.0  # the frames turned by this before round 0, as align.curve_apply turns them
    out: OptOutPath = None  # default h5/<new_tag>_bin<bin>.h5
    volume_out: OptOutPath = None  # default final_<new_tag>_bin<bin>.h5


class LoopRound(BaseModel):
    center_px: float  # the band's
    band_focus: float  # the mean slice focus of the round's band
    gain: float | None  # band_focus over the round before's, less 1
    cc_median: float
    mean_dx_px: float
    next_center_px: float  # where the band of the frames moved by this round's curve is sharpest
    change_px: float | None  # how far the smooth curve moved from that of the last round on the path before, RMS over frames
    curve: str  # measured against this round's band
    applied_px: float | None = None  # how far its frames were moved from the round before's, RMS over frames
    applied_nonrigid_px: float | None = None  # that less the object's in-plane move
    pending_nonrigid_px: float | None = None  # its curve against what its frames were moved by, less the object's move
    q: float | None = None  # pending_nonrigid_px over the round before's
    cos_prev: float | None = None  # the cosine between its pending curve and the round before's
    focus_vs_start: float | None = None  # band_focus over round 0's, less 1
    mpe: bool = False  # its frames were moved by the extrapolated curve
    on_path: bool = True  # false: the extrapolated round, not kept; the round after starts from the round before
    pin_step_px: float | None = None  # pin_translation: how far its curve's move of the object was put back, RMS over frames
    n_failed: int | None = None  # fail_cc: the frames in runs under it, which its numbers leave out


class LoopMpe(BaseModel):
    round: int  # the round whose frames were moved by the extrapolated curve
    gamma: list[float]  # the weights of the rounds before it, which sum to 1
    step_nonrigid_px: float  # how far it stepped past the round before's curve
    pending_before_px: float  # the round before's pending_nonrigid_px
    pending_after_px: float | None = None  # its own
    kept: bool = False  # its own was the smaller


class LoopResult(Result):
    rounds: list[LoopRound]  # round 0's band is of the frames as they are, or as the seed moves them
    converged: bool  # a round moved the curve under max_change_px within max_rounds; stop_rule curve: it stopped within that rule
    z: tuple[int, int]  # the band every round measured
    curve: str  # what the frames were moved by, for align.roll_scan and align.roll_apply: the last round's or, pinned, <new_tag>_applied.h5
    center_px: float  # the last round's next_center_px, which volume_out is at
    band_focus: float  # the mean slice focus of the band of the frames so moved, at center_px
    planes: str  # artifacts/<new_tag>_rounds.h5: a layer and an xz plane of each round's band, then of band_focus's
    seed_gain: float | None = None  # seeded only: round 0's band_focus over the unmoved frames', less 1
    stop_rule: StopRule = "change"
    stop_reason: StopReason | None = None  # why the rounds ended
    tail: Tail | None = None  # what the last round's q and cos_prev say of the loop
    knee_round: int | None = None  # stop_rule curve: the first round whose pending_nonrigid_px was under stall_px
    mpe: LoopMpe | None = None  # the extrapolated round, if one was made
    mpe_skipped_q: float | None = None  # round mpe_after's q, when that was 0.8 or more and no round was extrapolated
    failed_frames: list[int] | None = None  # fail_cc: the last round's frames in runs under it, by their place in the scan


def _moved_outs(new_tag: str, bin: int) -> dict[str, str]:
    """The default outs of an op that writes a bin-`bin` scan's frames moved
    as scan `new_tag` and reconstructs them."""
    return {"out": f"h5/{new_tag}_bin{bin}.h5", "volume_out": f"final_{new_tag}_bin{bin}.h5"}


def _loop_out(p: LoopParams | ClimbParams | RollApplyParams | GeometryParams, project: Project) -> dict[str, str]:
    s = project.reload().find_scan(p.tag)
    if s is None:
        raise Refused(f"no scan {p.tag}")
    return _moved_outs(p.new_tag, s.bin)


def _start_recipe(project: Project, prov: dict[str, Any]) -> dict[str, Any]:
    """The recipe a curve op reconstructs by from a volume of provenance
    `prov`: the volume's, else the project's [recon]; checked as recon.run
    checks it, at a tilt in a lamino project."""
    project.reload()
    tilt = _tilt(project, None)
    return _recipe_at(json.loads(prov["recipe"]), tilt) if "recipe" in prov else _project_recipe(project, tilt)


def _bind_start(p: LoopParams | ClimbParams | HoldoutParams | GeometryParams, project: Project) -> Any:
    """Refused at submit for the recipe `volume` starts the op at, which
    recon.run would refuse once the frames are moved."""
    try:
        prov = provenance(p.volume)
    except OSError as e:
        raise Refused(f"volume: {p.volume} does not read as an h5 volume ({e})") from e
    _start_recipe(project, prov)
    return p


def _within(ctx: Context, name: str, params: dict[str, Any], span: tuple[float, float], what: str, **part: Any) -> Result:
    """Op `name` run in this job on the GPUs it holds, its params checked as a
    call of its own would be, reporting progress over `span` of this op's.
    `part` is what it takes only as a part of another op."""
    o = REGISTRY[name]
    lo, hi = span
    sub = replace(ctx, progress=lambda f, m: ctx.progress(lo + (hi - lo) * f, f"{what}, {name}: {m}"))
    return o.fn(sub, validate(o, params, ctx.project), **part)


def _round_curve(new_tag: str, k: int) -> str:
    """A curve loop into `new_tag`'s round `k`'s curve."""
    return f"artifacts/{new_tag}_curve{k}.h5"


def _round_curves(project: Project, new_tag: str, rounds: int) -> list[Path]:
    """A loop into `new_tag`'s rounds' curves, of up to `rounds` rounds."""
    return [project.work_dir / _round_curve(new_tag, k) for k in range(rounds + 1)]


def _loop_written(
    project: Project, new_tag: str, rounds: int, pinned: bool, overwrite: bool, seed: str | None, left: Iterable[str]
) -> list[Path]:
    """The files a curve loop of up to `rounds` rounds into `new_tag` writes
    or removes besides its outputs: each round's curve and the planes; the
    pinned curve, written when `pinned` and removed, else, with `overwrite`;
    with `overwrite` too, `left`, what an earlier run left. What it is
    seeded with it removes not."""
    planes, applied = _loop_files(project, new_tag)
    files = [planes, *_round_curves(project, new_tag, rounds)]
    if pinned or (overwrite and applied not in _kept_of((seed,))):
        files.append(applied)
    if overwrite:
        files += map(Path, left)
    return list(dict.fromkeys(write_target(project, f) for f in files))


def _whole(
    files: Callable[[Context, Any], Iterable[str | Path]],
    tags: Callable[[Any], list[str]] = lambda p: [p.new_tag],
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """An op that writes scans `tags` and `files` over several commits, whole
    (`Project.whole`): failed or cancelled, it leaves the scans and the
    files it found, which name one another, or none where it found none."""

    def whole(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def run(ctx: Context, p: Any, **part: Any) -> Any:
            with run.step(ctx, p):
                return fn(ctx, p, **part)

        # For an op that runs this one as a part of its own step.
        run.step = lambda ctx, p: ctx.project.whole(tags(p), [Path(f) for f in files(ctx, p)])
        return run

    return whole


def _own(new_tag: str, names: str) -> re.Pattern[str]:
    """The names <new_tag>_<names>.h5, `names` a pattern of names without an
    underscore: another scan's tag, <new_tag>_<more>, names its files
    <new_tag>_<more>_<name>.h5."""
    return re.compile(rf"{re.escape(new_tag)}_({names})\.h5")


def _named(project: Project, new_tag: str, names: str) -> list[Path]:
    """The files artifacts/<new_tag>_<names>.h5 there are (`_own`)."""
    own = _own(new_tag, names)
    return [f for f in (project.work_dir / "artifacts").glob(f"{new_tag}_*.h5") if own.fullmatch(f.name)]


def _of(left: Iterable[str], new_tag: str, names: str) -> list[str]:
    """The files of `left` named <new_tag>_<names>.h5."""
    own = _own(new_tag, names)
    return [f for f in left if own.fullmatch(Path(f).name)]


def _kept_of(mine: Iterable[str | Path | None]) -> set[Path]:
    return {Path(q).resolve() for q in mine if q}


def _left(
    project: Project, new_tag: str, names: str, mine: Iterable[str | Path | None], left: list[str] | None
) -> list[str]:
    """The files artifacts/<new_tag>_<names>.h5 an earlier run left, by their
    real paths (`write_target`), which an overwriting run removes, but
    `mine`, which it writes or is seeded with: `left`, those its bind found,
    else, of params no bind filled in, those there are now. An earlier run
    of more rounds or cycles left them where an overwriting one writes
    fewer, and they would pass for its own. Refused where one of them is no
    such file, as one a link leads to elsewhere, or a directory."""
    kept = _kept_of(project.work_dir / q for q in mine if q)
    at, own = (project.work_dir / "artifacts").resolve(), _own(new_tag, names)
    named = _named(project, new_tag, names) if left is None else list(map(Path, left))
    found = [(f, q) for f in named if (q := write_target(project, f)) not in kept]
    if bad := [(f, q) for f, q in found if q.parent != at or not own.fullmatch(q.name) or q.is_dir()]:
        f, q = bad[0]
        raise Refused(f"left: {f}{'' if f == q else f' leads to {q}, which'} is no file of a run into {new_tag}")
    return list(dict.fromkeys(str(q) for _, q in found))


def _clear_left(project: Project, left: Iterable[str | Path], mine: Iterable[str | Path | None]) -> None:
    """Removes the files of `left` there are, by their real paths, but `mine`."""
    kept = _kept_of(mine)
    for f in left:
        if (q := write_target(project, f)) not in kept:
            q.unlink(missing_ok=True)


def _profile(ctx: Context, volume: str, span: tuple[float, float], what: str) -> np.ndarray:
    """The focus of every slice of `volume`."""
    return _within(ctx, "volume.focus_by_z", {"volume": volume}, span, what).arrays["focus"]


def _band_focus(profile: np.ndarray, z: tuple[int, int]) -> float:
    """The mean of a volume's slice focus over its rows [z0, z1): what the
    loop's gain and the climb's report compare, as the scans score a band."""
    return float(np.mean(profile[z[0] : z[1]]))


def _bound(p: LoopParams, bin: int) -> LoopParams:
    """`p` with its stop rule's defaults filled in, the curve rule's limits
    for a scan binned by `bin`; what is given stays as it is."""
    limits = {"max_update_px": MAX_UPDATE_SCAN_PX * bin, "stall_px": STALL_SCAN_PX * bin, "min_gain": 0.001, "max_center_px": 0.3}
    if p.stop_rule == "change":
        for k in limits:
            if getattr(p, k) is not None:
                raise Refused(f'{k}: only the curve rule reads it; pass stop_rule "curve"')
        limits = {"pin_translation": False, "mpe_after": 0}
    else:
        limits |= {"pin_translation": True, "mpe_after": 3}
    return p.model_copy(update={k: v for k, v in limits.items() if getattr(p, k) is None})


def _bind_loop(p: LoopParams, project: Project) -> LoopParams:
    _bind_start(p, project)
    p = p.model_copy(update={"left": _loop_left(p, project)})
    if p.stop_rule == "change":
        return _bound(p, 1)
    s = project.reload().find_scan(p.tag)
    if s is None:
        raise Refused(f"no scan {p.tag}")
    return _bound(p, s.bin)


def _rms(u: np.ndarray) -> float:
    """RMS over frames of each frame's shift length, `u` [frame, (dy, dx)]."""
    return float(np.sqrt(np.mean(np.sum(np.asarray(u, np.float64) ** 2, axis=1))))


def _cosine(u: np.ndarray, v: np.ndarray) -> float | None:
    """The cosine between shifts `u` and `v` over every frame and axis; None
    when either is zero."""
    a, b = np.ravel(u), np.ravel(v)
    n = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / n if n > 0 else None


def _tail(q: float | None, cos_prev: float | None) -> Tail | None:
    """What a round's `q` and `cos_prev` say of the loop at it (Tail). The
    cosine is read with q: a loop that keeps the object's move contracts at
    a cosine near +0.8."""
    if q is None or cos_prev is None:
        return None
    if q < STALL_Q:
        return "contracting"
    return "cycle" if cos_prev < CYCLE_COS else "drift" if cos_prev > DRIFT_COS else "floor"


def _mpe(xs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
    """Minimal polynomial extrapolation of the iterates `xs` of a fixed-point
    iteration: its fixed point as the sum of gamma_i x_i over all but the
    last iterate (flattened), the weights gamma summing to 1, found by least
    squares on the iterates' differences. None for under three iterates, or
    weights that do not sum (an iteration moving by the same step every
    time has no fixed point to find). Exact for a linear iteration whose
    error has at most len(xs) - 2 modes."""
    if len(xs) < 3:
        return None
    x = np.array([np.ravel(a) for a in xs], np.float64)
    u = np.diff(x, axis=0).T
    m = u.shape[1] - 1
    c, *_ = np.linalg.lstsq(u[:, :m], -u[:, m], rcond=None)
    c = np.append(c, 1.0)
    if not np.isfinite(c).all() or abs(c.sum()) < 1e-6 * np.abs(c).sum():
        return None
    gamma = c / c.sum()
    return gamma @ x[: m + 1], gamma


def _converged(
    pending: float | None,
    applied: float | None,
    gain: float | None,
    center_step: float | None,
    max_update_px: float,
    min_gain: float,
    max_center_px: float,
) -> bool:
    """Whether a round with these numbers ends a loop under the curve rule:
    the update its frames were moved by and the one its curve still asks
    for, both less the object's move, under `max_update_px`, its focus gain
    under `min_gain` (a fall counts) and its center step under
    `max_center_px`. The pending one too, because the frames are then moved
    by it unmeasured: a 261109 pouch loop (SOC100, 8365 eV) passed on an
    applied 0.0011 bin-4 px with 0.0110 pending at q 0.98."""
    if pending is None or applied is None or gain is None or center_step is None:
        return False
    return pending < max_update_px and applied < max_update_px and gain < min_gain and center_step < max_center_px


def _turned(cos: float | None) -> bool:
    """Whether a pending curve of this cosine with the round before's has
    turned back on it."""
    return cos is not None and cos < CYCLE_COS


def _stalled(
    pending: tuple[float | None, float | None], q: tuple[float | None, float | None], stall_px: float, cos_prev: float | None
) -> bool:
    """Whether a round and the one before it both left under `stall_px`
    pending at `q` STALL_Q or more: small, and no longer shrinking. Not a
    round whose pending curve turned back on the one before's (`cos_prev`):
    a flip is not a stall, however small, and the round after says which
    it is. Frames flipping by 0.039 px RMS, under a stall of 0.03, passed
    as a stall the round before the second cosine fell under CYCLE_COS."""
    small = all(x is not None and x < stall_px for x in pending) and all(x is not None and x >= STALL_Q for x in q)
    return small and not _turned(cos_prev)


class _Path:
    """A curve loop's rounds as its stop rule reads them, the GPU's work left
    to the loop: what each round's frames were moved by and what it measured
    and, from those, the round's numbers, why the loop stops at it and what
    the next round's frames are moved by. Curves are [frame, (dy, dx)] in
    full-resolution px at angles `theta`. The rounds `on` the loop's path
    are all but an extrapolated round that was not kept: a round's numbers
    are against the last one on the path before it. A round's numbers and
    the object's move are of the frames it is given as registered."""

    def __init__(self, theta: np.ndarray, tilt: float | None, p: LoopParams) -> None:
        self.theta, self.tilt, self.p = theta, tilt, p
        self.rounds: list[dict[str, Any]] = []  # each round's numbers
        self.on: list[int] = []
        self.knee: int | None = None
        self.mpe: LoopMpe | None = None
        self.mpe_skipped_q: float | None = None
        # The round whose curve is extrapolated: a round must follow the extrapolated one.
        self.mpe_from = p.mpe_after if p.mpe_after and p.mpe_after + 2 <= p.max_rounds else None
        # What the frames were last handed on moved by: the round it is of, and how far from its curve as measured.
        self.handed: tuple[int, np.ndarray | None] | None = None
        self._applied: list[np.ndarray] = []  # what each round's frames were moved by
        self._smooth: list[np.ndarray] = []  # its smooth curve
        self._pending: list[np.ndarray] = []  # that against what its frames were moved by, less the object's move
        self._hand: list[tuple[dict[str, np.ndarray], np.ndarray | None, float]] = []
        self._pin: np.ndarray | None = None  # the move of the object every round is handed on with
        self._keep: np.ndarray | None = None  # the frames the last round registered; None: all
        self.applied = np.zeros((theta.size, 2))  # the smooth curve the next round's frames are moved by

    def start(self, dy: np.ndarray, dx: np.ndarray) -> None:
        """Round 0's frames are moved by (dy, dx): a seed's."""
        self.applied = np.column_stack([dy, dx])

    def add(
        self,
        a: dict[str, np.ndarray],
        band_focus: float,
        center: float,
        next_center: float,
        keep: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """The next round: curve `a` (`align.curve_measure`'s arrays) measured
        against a band of focus `band_focus` at `center`, which puts the next
        center at `next_center`; frames `keep` (default: all) registered.
        Its numbers, as LoopRound names them. The others' shifts are the
        bridge's, not measurements: the object's move is fitted to the kept
        frames and the numbers are over them. A move fitted through the
        failed frames of the 261109 SOC100 scans left their volumes 1.4-3.8
        voxel from where the object had been."""
        applied = self.applied
        smooth = np.column_stack([a["dy_smooth"], a["dx_smooth"]])
        over = slice(None) if keep is None else keep
        self._keep = keep
        pending = _move(self.theta, smooth - applied, self.tilt, keep)[1]
        r: dict[str, Any] = {
            "gain": None,
            "change_px": None,
            "applied_px": None,
            "applied_nonrigid_px": None,
            "pending_nonrigid_px": _rms(pending[over]),
            "q": None,
            "cos_prev": None,
            "focus_vs_start": band_focus / self.rounds[0]["band_focus"] - 1 if self.rounds else 0.0,
            "mpe": False,
            "on_path": True,
            "pin_step_px": None,
            "n_failed": None if keep is None else int(keep.size - keep.sum()),
        }
        k = len(self.rounds)
        if self.on:
            b = self.rounds[self.on[-1]]
            moved = applied - self._applied[self.on[-1]]
            r["gain"] = band_focus / b["band_focus"] - 1
            r["change_px"] = _rms(smooth - self._smooth[self.on[-1]])
            r["applied_px"] = _rms(moved[over])
            r["applied_nonrigid_px"] = _rms(_move(self.theta, moved, self.tilt, keep)[1][over])
            r["q"] = r["pending_nonrigid_px"] / b["pending_nonrigid_px"] if b["pending_nonrigid_px"] > 0 else None
            r["cos_prev"] = _cosine(pending[over], self._pending[self.on[-1]][over])
        if self.mpe is not None and self.mpe.round == k:
            # Kept only if it left less to move than the round it was extrapolated from.
            kept = r["pending_nonrigid_px"] < self.mpe.pending_before_px
            self.mpe = self.mpe.model_copy(update={"pending_after_px": r["pending_nonrigid_px"], "kept": kept})
            r["mpe"], r["on_path"] = True, kept
        step = None
        if self.p.pin_translation:
            part = _move(self.theta, smooth, self.tilt, keep)[0]
            if self._pin is None:
                # The first curve any frames are moved by: the seed, or round 0's as it is measured.
                self._pin = _move(self.theta, applied, self.tilt, keep)[0] if applied.any() else part
            if self._pin is not part:
                step = self._pin - part
            r["pin_step_px"] = 0.0 if step is None else _rms(step)
        if r["on_path"]:
            if self.knee is None and self.p.stall_px is not None and r["pending_nonrigid_px"] < self.p.stall_px:
                self.knee = k
            self.on.append(k)
        self.rounds.append(r | {"band_focus": band_focus, "center_step_px": abs(next_center - center)})
        self._applied.append(applied)
        self._smooth.append(smooth)
        self._pending.append(pending)
        self._hand.append((a, step, next_center))
        return r

    def reason(self) -> StopReason | None:
        """Why the loop stops at its last round, if it does (StopReason).
        The focus only ever ends the loop where it is: it picks no round."""
        p, k, r = self.p, len(self.rounds) - 1, self.rounds[-1]
        if not r["on_path"]:
            return None
        if p.stop_rule == "change":
            if r["change_px"] is not None and r["change_px"] < p.max_change_px:
                return "converged"
        else:
            numbers = r["pending_nonrigid_px"], r["applied_nonrigid_px"], r["gain"], r["center_step_px"]
            if _converged(*numbers, p.max_update_px, p.min_gain, p.max_center_px):
                return "converged"
            if len(self.on) >= 3:
                b = self.rounds[self.on[-2]]
                if _turned(r["cos_prev"]) and _turned(b["cos_prev"]):
                    return "cycle"
                pending, q = (r["pending_nonrigid_px"], b["pending_nonrigid_px"]), (r["q"], b["q"])
                if self._calm(r) and _stalled(pending, q, p.stall_px, r["cos_prev"]):
                    return "stalled"
            if self.knee is not None and k > self.knee and r["band_focus"] < self.rounds[self.knee]["band_focus"] * (1 - FOCUS_FALL):
                return "focus fell"
        return "budget" if k == p.max_rounds else None

    def next(self, stop: bool) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """What the next round's frames or, with `stop`, the loop's own are
        moved by, their center, and whether that center is still to be
        looked for near the one given. It is the curve of the last round on
        the path as it was measured; with `pin_translation`, its move of
        the object put back to the first curve's; and once, after round
        `mpe_after` of a loop still contracting, stepped on to the
        extrapolation of the rounds so far, which has no measured center."""
        k = self.on[-1]
        a, step, center = self._hand[k]
        jump = self._extrapolated() if not stop and k == self.mpe_from == len(self.rounds) - 1 else None
        if jump is not None:
            step = jump if step is None else step + jump
        self.handed = k, step
        if step is None:
            self.applied = self._smooth[k]
            return a["dy_px"], a["dx_px"], center, False
        self.applied = self._smooth[k] + step
        return a["dy_px"] + step[:, 0], a["dx_px"] + step[:, 1], center, jump is not None

    def _extrapolated(self) -> np.ndarray | None:
        """The step from the last round's curve to the extrapolation (`_mpe`)
        of the rounds' curves less the object's move, noted as `mpe`; None
        when the loop no longer contracts (noted as `mpe_skipped_q`: there
        is no fixed point near to step to, and on the 261109 pouch loops
        such steps only added to what was left), or when the extrapolation
        is none or steps MPE_MAX_STEP times the last round's update."""
        last = self.rounds[-1]
        if last["q"] is not None and last["q"] >= STALL_Q:
            self.mpe_skipped_q = last["q"]
            return None
        x = [_move(self.theta, u, self.tilt, self._keep)[1] for u in self._smooth]
        # The weights are those of the frames that registered: the others' curves are bridges.
        over = slice(None) if self._keep is None else self._keep
        got = _mpe([u[over] for u in x])
        if got is None:
            return None
        if self._keep is None:
            step = got[0].reshape(x[-1].shape) - x[-1]
        else:
            step = np.tensordot(got[1], np.array(x[: len(got[1])]), 1) - x[-1]
        if _rms(step[over]) >= MPE_MAX_STEP * _rms((x[-1] - x[-2])[over]):
            return None
        self.mpe = LoopMpe(
            round=len(self.rounds),
            gamma=got[1].tolist(),
            step_nonrigid_px=_rms(step[over]),
            pending_before_px=last["pending_nonrigid_px"],
        )
        return step

    def _calm(self, r: dict[str, Any]) -> bool:
        """Whether round `r`'s focus gain and center step are in bounds."""
        return r["gain"] is not None and r["gain"] < self.p.min_gain and r["center_step_px"] < self.p.max_center_px

    def converged(self, reason: StopReason | None) -> bool:
        """Whether a loop that stopped for `reason` stopped within its rule.
        A cycle and a used-up budget are outside the curve rule; a focus
        that fell is within it only past the stall, with the gain and the
        center step in bounds as for any stop."""
        if self.p.stop_rule == "change":
            return reason == "converged"
        r = self.rounds[-1]
        return reason in ("converged", "stalled") or (reason == "focus fell" and r["pending_nonrigid_px"] < self.p.stall_px and self._calm(r))

    def record(self, reason: StopReason | None) -> dict[str, Any]:
        """Where the loop stopped, for its volume's loop record."""
        p, last = self.p, self.rounds[-1]
        before = self.rounds[self.on[-2]] if len(self.on) >= 2 and last["on_path"] else {}
        knee = None if self.knee is None else last["band_focus"] / self.rounds[self.knee]["band_focus"] - 1
        ours = ("gain", "center_step_px", "applied_nonrigid_px", "pending_nonrigid_px", "q", "cos_prev", "focus_vs_start")
        limits = ("min_gain", "max_center_px", "max_update_px", "stall_px", "max_change_px", "pin_translation", "fail_cc")
        each = ("pending_nonrigid_px", "q", "cos_prev", "band_focus", "focus_vs_start", "on_path")
        return (
            {"stop_rule": p.stop_rule, "stop_reason": reason, "converged": self.converged(reason), "rounds": len(self.rounds) - 1}
            | {k: last[k] for k in ours}
            | {"pending_before_px": before.get("pending_nonrigid_px"), "q_before": before.get("q"), "cos_before": before.get("cos_prev")}
            | {"tail": _tail(last["q"], last["cos_prev"]), "knee_round": self.knee, "focus_vs_knee": knee}
            | {k: getattr(p, k) for k in limits}
            | {"mpe": None if self.mpe is None else self.mpe.model_dump(), "mpe_skipped_q": self.mpe_skipped_q}
            | {"per_round": {k: [r[k] for r in self.rounds] for k in each}}
        )


def _record(volume: str | Path, d: dict[str, Any]) -> None:
    """`d` as volume `volume`'s loop record: attribute `loop` of its
    provenance, which a reconstruction of the file again does not carry.
    Written in a copy put in the volume's place: a job writes no file a
    reader may have open, and HDF5 refuses either while the other has it."""
    with written(volume) as part:
        shutil.copy2(volume, part)
        with h5py.File(part, "r+") as f:
            dxchange.record(f, "provenance", write=True).attrs["loop"] = json.dumps(d)


def _recorded(volume: str | Path) -> dict[str, Any] | None:
    """Volume `volume`'s loop record, None when it has none."""
    loop = provenance(volume).get("loop")
    return None if loop is None else json.loads(loop)


def _loop_files(project: Project, new_tag: str) -> tuple[Path, Path]:
    """A loop into `new_tag`'s planes and its pinned curve."""
    return write_target(project, f"artifacts/{new_tag}_rounds.h5"), write_target(project, f"artifacts/{new_tag}_applied.h5")


def _loop_left(p: LoopParams, project: Project) -> list[str]:
    """What an earlier loop into `new_tag` left (`_left`): rounds' curves past `max_rounds`."""
    return _left(project, p.new_tag, r"curve\d+", (p.seed, *_round_curves(project, p.new_tag, p.max_rounds)), p.left)


def _loop_writes(p: LoopParams, project: Project) -> tuple[list[str], list[Path]]:
    left = _loop_left(p, project)
    return [], _loop_written(project, p.new_tag, p.max_rounds, p.pin_translation, p.overwrite, p.seed, left)


@op(
    "align.curve_loop",
    cost="job",
    params=LoopParams,
    result=LoopResult,
    gpu=True,
    default_out=_loop_out,
    bind=_bind_loop,
    prepare=_build_cli,
    writes_scan="new_tag",
    also_writes=_loop_writes,
    scans=("tag", "new_tag"),
    open_ended=True,
)
@_whole(lambda ctx, p: [p.out, p.volume_out, *_loop_writes(p, ctx.project)[1]])
def curve_loop(ctx: Context, p: LoopParams, given: tuple[str | None, ...] = ()) -> LoopResult:
    """The shift curve's rounds in one job, the frames held on the GPU or,
    without `frames_on_gpu`, in host memory: each round back-projects one band of scan `tag`'s frames moved by the newest
    curve, at that curve's `next_center_px`, and measures `tag`'s frames
    against the band's reprojection as `align.curve_measure` does. A round's
    `next_center_px` is the center, within 2 px of where its mean dx puts
    it, at which the band of the frames moved by its curve has the most
    focus: on a half of the 261031 Quartz scan the mean dx came to zero at
    1047.01 with the band sharpest at 1046.76, `align.curve_climb`'s 1046.77. Round 0's
    band is of the frames as they are at `volume`'s center; `volume` also
    gives the tilt, the recipe and, without `z`, the band. Stops once a
    round moves the smooth curve by under `max_change_px` (`change_px`, RMS
    over frames), `converged`, or after `max_rounds`, not. Then the frames
    moved by the last round's curve are written as `new_tag` and
    reconstructed by the recipe at that round's `next_center_px` into
    `volume_out`; `band_focus` is their band's, to read against the
    rounds'. The bands are back-projected with the recipe's filter but
    by linerec, whatever the recipe's algorithm; refused for a recipe with
    stripe or phase prep, which the band's back-projection does not apply.
    Each round's curve is kept as artifacts/<new_tag>_curve<round>.h5, and
    `curve` is the one to pass to `align.roll_scan` and `align.roll_apply`.
    In a tomo project, of a scan whose frames are pairs half a turn apart,
    the rounds find only the dx such a pair shares and the dy it differs
    by: the dx they differ by and the dy they share stay as they
    are. Unowned, those grew without end on the 251030 LFP scans, 25 px of
    dy in 58 rounds with the focus, by the score before tomoxide 0.16, where
    it began; their centers of mass, which give that dx for an object alone
    in the field, tore those
    volumes, the sample reaching the field's edge.
    `planes` holds a layer and an xz plane of each round's band and, last,
    of the band `band_focus` is of: `layer` [round, y, x], the row round
    0's band is sharpest at, and `xz` [round, z, x], the band's rows
    through the middle row. A curve and a center move the sample in the
    band, so a later band's pair is of the row that shows round 0's layer,
    moved back onto it: its meta names each band's `slice`, `shift_px`
    and `match`, the correlation the row was found by, low where it was
    not. A loop that fails or is cancelled leaves `new_tag`, `volume_out`
    and the rounds' files as it found them, an earlier loop's or none: a
    run again of one that left none needs no `overwrite`.
    Every round measures one band, so their `cc_median` compare; read each
    as `align.curve_measure`'s. The band's focus can stop rising while
    the curve still moves, so the rounds do not stop on it: on a half of
    the 261031 Quartz scan the focus rose 1.1% at round 9 and under 0.5%
    from round 11, with the curve still moving 0.16 and 0.10 px a round,
    0.94 and 0.83 px from `align.curve_climb`'s, and 27 rounds on it was
    0.80 px from it, moving 0.07 px a round, where per-frame rounds got to
    0.04. On the 261003 toothpick
    volumes, bands of cc 0.16-0.22, the focus stopped rising, by the score
    before tomoxide 0.16, with the curve still moving 1.7 and 4.1 px. On the
    261105 SOC20 fly scans, rounds past
    the third still moved the curve but matched other scans of the region
    no better. `align.curve_climb` gets the curve without measuring against
    a reprojection, climbing the band's focus instead.

    With `seed`, round 0's band is of the frames moved by it: the stage's
    repeatable runout (`align.stage_curve`) taken out before the first
    measurement. Every round still measures the whole shift on the original
    frames, so the seed only starts the loop nearer; `seed_gain` says how
    much nearer, a negative one that it started farther.

    With `roll_deg` the frames are turned by it about their middle, as
    `align.curve_apply` turns them, before round 0: every round's band is
    of the turned frames and every round measures them, and `new_tag` is
    the original frames turned and moved by the last round's curve in one
    interpolation. The turn resamples every frame, and the scan is held in
    memory twice while it is made.

    With `stop_rule` "curve" the rounds stop by the curve rule instead, for
    the volume of each energy a 3D-XANES map is fitted from; `max_change_px`
    is then not read. A map reads a curve's error as chemistry: on the nine
    repeats of the 261109 LIB 5C scans at bin 4, a bin-4 px of curve change
    moved the white-line map by 0.10 eV at 8340 eV, 0.32-0.45 at 8346-8351
    and 1.04 at 8365, and loops stopped at round 3-4 still had 0.04-0.14 px
    to move, with nothing left for the structure to gain. Each round is
    read less the object's in-plane move (dx = a cos + b sin, dy =
    sin(tilt) (b cos - a sin)), which the volume takes up and no round
    sees: `pending_nonrigid_px` is its smooth curve against the curve its
    frames were moved by, `applied_nonrigid_px` how far its frames were
    moved from the round before's, `q` the pending one over the round
    before's and `cos_prev` the cosine between the two. `stop_reason` says
    why the rounds ended. "converged": a round's pending and applied
    updates are both under `max_update_px`, its `gain` under `min_gain` (a
    fall counts) and its center step under `max_center_px`. "stalled", also
    `converged`: the second round in a row with under `stall_px` pending at
    q 0.8 or more, its gain and center step in bounds and its `cos_prev`
    not under -0.8. "focus fell": past `knee_round`, the first round with
    under `stall_px` pending, the band's focus is 0.1% under that round's;
    `converged` if under `stall_px` is pending with the gain and the center
    step in bounds. "cycle", not `converged`: two rounds in a row with
    `cos_prev` under -0.8, frames that flip between two registrations,
    which more rounds do not fix, however small the flip: a round that
    turns back is never a stall. "budget": `max_rounds` used up. The focus only ends
    the loop at the round it is in and picks no round. `max_update_px` and
    `stall_px` default to 0.005 and 0.015 px of the scan (0.02 and 0.06
    full px at bin 4), `min_gain` to 0.1% and `max_center_px` to 0.3. The
    rounds and verdicts below are by the score before tomoxide 0.16, against
    which `min_gain` was set. The rule took 7-13 rounds where the loops had
    stopped at 3 (8365 eV, nine loops), which is why it is not the default.
    Those numbers were measured
    with an earlier implementation of the rule, which also left one free
    turn of each axis out of a round's update: this one's are no smaller.
    On one of those loops this one took 13 rounds too, 11 with the pinned
    move and the extrapolated round below.
    Give the loops of a map's energies one `z`: the curve a loop ends at
    is its band's. Left to the loops, the band came out 100-300 for two
    of the five 261109 SOC100 energies and 200-400 for three, and a loop
    run on each (8348 eV) ended 0.25 bin-4 px apart, both inside the rule;
    0.12 for bands 100-300 and 161-361 of the SOC0 scan at 8350 eV, and
    0.027 for 200-400 and 162-362 of a LIB scan at 8365 eV.
    Under either rule `volume_out` carries a loop record, attribute `loop`
    of its provenance: the rule, why the rounds ended, the last round's
    numbers and the limits. `align.loop_report` reads it, and with `gate`
    refuses the volumes of a map whose loops are outside the curve rule.

    With `pin_translation`, on under the curve rule, every round after the
    first is handed its curve with the object's move put back to that of
    the first curve any frames were moved by, the seed's or round 0's. No
    round measures that move, so unpinned rounds walk it on, and a walk
    alone changes a map: the 261109 pouch loops walked the object by 0.50
    voxel (median; 1.66 at most), 0.012-0.064 bin-4 px of curve a round,
    without settling, and a move of 0.20 bin-4 px of curve by itself
    changed a map by 0.079 eV where the same curve applied again changed
    it by 0.0013. Pinned, the fifteen SOC0, SOC25 and SOC75 loops
    converged in 5-8 rounds with the object within 0.009 voxel. Only the
    move is pinned, dx and dy tied by the tilt; the rest of one turn is a
    misalignment and stays measured. A round's `pin_step_px` is how far
    its curve was put back. The frames are then moved not by the last
    round's curve but by artifacts/<new_tag>_applied.h5, an
    `align.curve_measure` artifact whose meta names the round it is
    `from`: it is `curve`, the last of the artifacts, and what `new_tag`'s
    mark names. To go on with a loop, pass its `volume_out` as `volume`
    and its `curve` as `seed`.

    With `mpe_after`, 3 under the curve rule and 0 for none, the frames of
    the round after that one are moved by the minimal polynomial
    extrapolation of the rounds' curves, less the object's move, to their
    fixed point (`mpe`), at the center their band is sharpest at. The
    round is kept only if it leaves less pending than the round before
    it. If not, it is off the loop's path (`on_path`): the loop does not
    end at it, the next round starts from the round before it, and later
    rounds' numbers are against that one. A loop that no longer contracts
    at round `mpe_after`, q 0.8 or more, extrapolates nothing
    (`mpe_skipped_q`). On 36 of the 261109 LIB loops the extrapolated
    round left 0.38 of the pending update (median; none more), and the
    fifteen pinned pouch loops kept theirs.

    With `fail_cc` every round's measurement bridges runs of frames whose
    correlation is under it, as `align.curve_measure` does, and those
    frames are left out of the rule's numbers and of the fit of the
    object's move, the pinned one too: `n_failed` counts them in each
    round and `failed_frames` lists the last round's. Without it three of
    the five 261109 SOC100 loops ended in a cycle on their failed frames;
    with two windows chosen by hand bridged, 56 frames, four converged and
    one stalled (an earlier implementation). With `fail_cc` 0.5 finding
    them, 30-52 frames, four converged and one stalled as well, in 6-8
    rounds. A frame that failed in one round stays failed in the rounds
    after it: one frame of 33, in and out of its run by turns, ended a
    loop of the 8348 eV scan in a cycle. The frames
    are still back-projected, in the rounds' bands and in `volume_out`.
    It has no default: see `align.curve_measure` for the value."""
    prov = provenance(p.volume)
    missing = f"{p.volume} has no provenance: the rounds start at its center and tilt"
    if "center_px" not in prov:
        raise Refused(missing)
    tilt_of(prov, missing)
    recipe = _start_recipe(ctx.project, prov)
    measure = REGISTRY["align.curve_measure"]

    def params(k: int, z: tuple[int, int] | None) -> MeasureParams:
        own = {"tag": p.tag, "volume": p.volume, "z": z, "roll_deg": p.roll_deg, "out": _round_curve(p.new_tag, k)}
        own |= {"overwrite": p.overwrite, "per_frame": p.per_frame, "fail_cc": p.fail_cc}
        return validate(measure, own, ctx.project)

    s, c = _sight(ctx.project, params(0, p.z))
    planes, applied = map(str, _loop_files(ctx.project, p.new_tag))
    z = p.z or _best_band(ctx, p.volume, s.depth, s.path, s.index, s.theta, s.geometry(c), p.roll_deg)
    _inside(z, s.depth)
    ctx.progress(0.0, f"loading scan {p.tag}")
    stack = _core.Stack(s.path)
    if p.roll_deg:
        ctx.progress(0.0, "turning the frames")
        none = [0.0] * s.theta.size
        stack = stack.moved(none, none, p.roll_deg)
    if stack.depth(s.tilt) != s.depth:
        raise Refused(f"{p.volume} is {s.depth} rows deep; scan {p.tag} reconstructs {stack.depth(s.tilt)} deep at its tilt")
    owned = None
    if ctx.project.data.geometry.kind == "tomo" and (h := _half_turn(s.theta)):
        # A frame and its half-turn partner see the same line integrals: the
        # volume hands back whatever dx they differ by and dy they share, and
        # round on round that only piles up the measurement's bias.
        owned = lambda c: np.column_stack([_paired(c[:, 0], h)[1], _paired(c[:, 1], h)[0]])
    ctx.progress(0.0, "holding the frames")
    bf = stack.band_focus(json.dumps(recipe), s.tilt, (z[0], z[1] - 1), p.frames_on_gpu)

    def band(dy: np.ndarray, dx: np.ndarray, center: float) -> np.ndarray:
        """Slices `z` of the frames moved by full-resolution (dy, dx)."""
        at = units.center_for_scan(s.scan, center)
        return np.asarray(bf.band((dy / s.scan.bin).tolist(), (dx / s.scan.bin).tolist(), at))

    def focus(slices: np.ndarray) -> float:
        return float(np.mean(_core.focus_by_z(slices)))

    def sharpest(dy: np.ndarray, dx: np.ndarray, near: float) -> float:
        """The center within CENTER_REACH_PX of `near` at which the band of
        the frames moved by (dy, dx) has the most focus."""
        moved = (dy / s.scan.bin).tolist(), (dx / s.scan.bin).tolist()
        blur = lambda center: -float(np.mean(bf.profile(*moved, units.center_for_scan(s.scan, center))))
        reach = near - CENTER_REACH_PX, near + CENTER_REACH_PX
        return float(minimize_scalar(blur, bounds=reach, method="bounded", options={"xatol": CENTER_TOL_PX}).x)

    layers: list[np.ndarray] = []
    xz: list[np.ndarray] = []
    shown: dict[str, Any] = {"tag": p.tag, "new_tag": p.new_tag, "z": z, "center_px": [], "band_focus": []}
    shown |= {"slice": [], "shift_px": [], "match": []}

    def keep(slices: np.ndarray, center: float, sharp: float) -> None:
        """A band's layer and xz plane added to `planes`: round 0's the row
        its band is sharpest at and the band's rows through the middle row,
        a later band's the same layer of the sample, found by `same_layer`
        and moved back onto round 0's. Copies: a view would hold the band."""
        if not layers:
            row, dy, dx, peak = int(np.argmax(_core.focus_by_z(slices))), 0, 0, 1.0
        else:
            row, dy, dx, peak = same_layer(layers[0], slices)
        shown["slice"].append(z[0] + row)
        shown["shift_px"].append([dy, dx])
        shown["match"].append(peak)
        layers.append(np.roll(slices[row], (-dy, -dx), (0, 1)))
        xz.append(np.roll(slices[:, (slices.shape[1] // 2 + dy) % slices.shape[1]], -dx, 1))
        shown["center_px"].append(center)
        shown["band_focus"].append(sharp)
        save_h5(planes, shown, layer=np.stack(layers), xz=np.stack(xz))

    n = p.max_rounds + 1
    dy = dx = np.zeros(s.theta.size)
    seed_gain = None
    unseeded = focus(band(dy, dx, c)) if p.seed else None
    path = _Path(s.theta, s.tilt, p)
    if p.seed:
        _, dy, dx = _seed_curve(p.seed, s.theta)
        path.start(dy, dx)
    rounds: list[LoopRound] = []
    known = None  # fail_cc: the measured frames that failed in a round so far
    for k in range(n):
        lo, hi = 0.7 * k / n, 0.7 * (k + 1) / n
        mp = params(k, z)
        ctx.progress(lo, f"round {k}: reconstructing slices {z[0]}-{z[1]}")
        slices = band(dy, dx, c)
        sharp = focus(slices)
        keep(slices, c, sharp)
        rp = _core.LaminoReprojector(slices - slices.mean(axis=(1, 2), keepdims=True), z[0], s.depth, *s.geometry(c))
        del slices
        sub = replace(ctx, progress=lambda f, m, lo=lo, hi=hi, k=k: ctx.progress(lo + (hi - lo) * f, f"round {k}: {m}"))
        m = _fitted(mp, s, z, c, _registered(sub, s, rp, stack.frames), sharpest, owned, known)
        del rp
        failed = m.arrays.get("failed")
        if failed is not None:
            # A frame that failed in one round stays failed: in and out of a run by turns, it turns the curve back and forth.
            known = failed[s.index]
        if p.seed and not rounds:
            seed_gain = sharp / unseeded - 1
        rounds.append(
            LoopRound(
                center_px=c,
                band_focus=sharp,
                cc_median=m.cc_median,
                mean_dx_px=m.mean_dx_px,
                next_center_px=m.next_center_px,
                curve=m.artifacts[0],
                **path.add(m.arrays, sharp, c, m.next_center_px, ~failed if failed is not None else None),
            )
        )
        change = rounds[-1].change_px
        moved = "" if change is None else f", curve moved {change:.2f} px"
        if p.stop_rule == "curve":
            moved += f", {rounds[-1].pending_nonrigid_px:.3f} px less the object's move pending"
        ctx.progress(hi, f"round {k}: focus {sharp:.4g}, next center {m.next_center_px:.2f} px{moved}")
        reason = path.reason()
        dy, dx, c, look = path.next(reason is not None)
        if look:
            ctx.progress(hi, f"round {k}: looking for the extrapolated curve's center")
            c = sharpest(dy, dx, c)
        if reason:
            break
    slices = band(dy, dx, c)
    sharp = focus(slices)
    keep(slices, c, sharp)
    del slices, bf, stack
    curves = [r.curve for r in rounds]
    moved_by = curves[-1]
    of, step = path.handed
    if step is not None:
        # The frames are not moved by a round's curve as it was measured: by this one.
        meta = {"tag": p.tag, "kind": "applied", "from": _relative(ctx, curves[of]), "pin_step_px": rounds[of].pin_step_px}
        meta |= {"roll_deg": p.roll_deg, "center_px": rounds[of].center_px, "tilt_deg": s.tilt, "next_center_px": c}
        meta |= {"z": z, "per_frame": p.per_frame, "cc_median": rounds[of].cc_median}
        smooth = path.applied
        arrays = {"theta_deg": s.theta, "dy_px": dy, "dx_px": dx, "dy_smooth": smooth[:, 0], "dx_smooth": smooth[:, 1]}
        save_h5(applied, meta, **arrays, **({} if failed is None else {"failed": failed}))
        moved_by = applied
    elif p.overwrite and Path(applied) not in _kept_of((p.seed, *given)):
        # An earlier loop's, which would name frames this one replaced; not the curve this loop was seeded with,
        # nor a file of `given`, the seed of the op this loop is a part of.
        Path(applied).unlink(missing_ok=True)
    last = {"tag": p.tag, "curve": moved_by, "new_tag": p.new_tag, "roll_deg": p.roll_deg, "out": p.out}
    _within(ctx, "align.curve_apply", last | {"overwrite": p.overwrite}, (0.7, 0.85), "moving the frames")
    run = {"tag": p.new_tag, "center_px": c, "recipe": recipe, "out": p.volume_out} | _at(s.tilt)
    _within(ctx, "recon.run", run | {"overwrite": p.overwrite}, (0.85, 1.0), "reconstructing")
    record = path.record(reason)
    made = {"op": "align.curve_loop", "tag": p.tag, "new_tag": p.new_tag, "bin": s.scan.bin, "curve": _relative(ctx, moved_by)}
    made["z"] = list(z)
    made["failed_frames"] = None if failed is None else np.flatnonzero(failed).tolist()
    _record(p.volume_out, made | record)
    if p.overwrite:
        # Not the curve this loop was seeded with.
        _clear_left(ctx.project, [*p.left, *_round_curves(ctx.project, p.new_tag, p.max_rounds)], (*curves, p.seed, *given))
    return LoopResult(
        rounds=rounds,
        converged=record["converged"],
        z=z,
        curve=moved_by,
        center_px=c,
        band_focus=sharp,
        planes=planes,
        seed_gain=seed_gain,
        stop_rule=p.stop_rule,
        stop_reason=reason,
        tail=record["tail"],
        knee_round=record["knee_round"],
        mpe=path.mpe,
        mpe_skipped_q=path.mpe_skipped_q,
        failed_frames=made["failed_frames"],
        artifacts=[p.out, p.volume_out, planes, *curves, *([applied] if moved_by == applied else [])],
    )


class LoopReportParams(Params):
    volumes: list[str] = Field(min_length=1)  # the volumes a map is to be fitted from: curve loops' volume_out, in the work dir
    max_update_px: float | None = Field(None, gt=0)  # full px; default 0.005 px of each volume's scan
    stall_px: float | None = Field(None, gt=0)  # full px; default 0.015 px of each volume's scan
    min_gain: float = Field(0.001, ge=0)
    max_center_px: float = Field(0.3, gt=0)
    gate: bool = False  # refused when a loop is outside the rule or not known
    strict: bool = False  # a stall or a fallen focus does not meet the rule: only both updates under max_update_px do (BL7C's finals)


class LoopState(BaseModel):
    volume: str
    tag: str | None  # the moved scan its loop wrote
    read_from: Literal["record", "none"]  # the volume's loop record, or nothing
    z: tuple[int, int] | None  # the band its rounds measured
    stop_rule: str | None  # the loop's own: change or curve, or an earlier form of the rule's
    stop_reason: StopReason | None
    rounds: int | None
    converged: bool | None  # by the loop's own rule and limits
    applied_nonrigid_px: float | None  # its last round's, as the next four
    pending_nonrigid_px: float | None
    q: float | None
    cos_prev: float | None
    tail: Tail | None
    gain: float | None
    center_step_px: float | None
    max_update_px: float | None  # what this report judged the updates by
    stall_px: float | None  # and the stall
    meets: bool  # within the curve rule at this report's limits
    why: str  # what is outside it


class LoopReportResult(Result):
    min_gain: float
    max_center_px: float
    loops: list[LoopState]
    outside: list[str]  # the volumes whose loop is outside the rule or not known
    bands: list[tuple[int, int]]  # the bands the loops measured, each once: a map's energies are to share one


def _outside(s: dict[str, Any], limit: float | None, stall: float | None, min_gain: float, max_center_px: float, strict: bool = False) -> str:
    """What keeps a loop with record `s` outside the curve rule at these
    limits; empty when it is within. It is judged again from the record's
    numbers, so a loop under another rule or other limits is judged by
    these: a cycle too, by its last two cosines, which a loop under the
    change rule never stops for (one that ran to its budget on frames
    flipping by 0.039 px RMS read as a stall); and by the loop's own stop,
    for a record without them. `strict`: a stall and a fallen focus are
    outside too."""
    nr, pend, gain, step = (s.get(k) for k in ("applied_nonrigid_px", "pending_nonrigid_px", "gain", "center_step_px"))
    cos = s.get("cos_prev")
    if s.get("stop_reason") == "cycle" or _turned(cos) and _turned(s.get("cos_before")):
        at = "" if cos is None else f" (cosine {cos:+.2f})"
        return f"its pending curve flips back and forth{at}: frames that do not register, which more rounds do not fix"

    def under(x: float | None, lim: float | None) -> bool:
        return x is not None and lim is not None and x < lim

    q = s.get("q"), s.get("q_before")
    stalled = _stalled((pend, s.get("pending_before_px")), q, stall, cos) if stall is not None else False
    fell = s.get("stop_reason") == "focus fell" and under(pend, stall)
    outside = []
    if strict and (stalled or fell) and not (under(nr, limit) and under(pend, limit)):
        what = "stalled" if stalled else "its focus fell"
        bar = "" if limit is None else f", not under {limit:.4g}"
        outside.append(f"{what} with {pend:.4f} px pending{bar}: run the loop again from its curve")
    elif not (under(nr, limit) and under(pend, limit) or stalled or fell):
        if nr is None or pend is None or limit is None:
            outside.append("no non-rigid update known")
        else:
            at = "" if q[0] is None else f" (q {q[0]:.2f})"
            stop = "" if stall is None else f", and no stall under {stall:.4g}"
            outside.append(f"non-rigid update {nr:.4f} px applied and {pend:.4f} px pending, not both under {limit:.4g}{stop}{at}")
    if gain is None or gain >= min_gain:
        outside.append("no focus gain known" if gain is None else f"focus gain {gain:+.3%}, not under {min_gain:.2%}")
    if step is None or step >= max_center_px:
        outside.append("no center step known" if step is None else f"center step {step:.3f} px, not under {max_center_px:g}")
    return "; ".join(outside)


@op("align.loop_report", cost="instant", params=LoopReportParams, result=LoopReportResult)
def loop_report(ctx: Context, p: LoopReportParams) -> LoopReportResult:
    """Where the curve loop behind each of `volumes` stopped, judged by
    `align.curve_loop`'s curve rule at this report's limits
    (`max_update_px`, `stall_px`, `min_gain`, `max_center_px`), whatever
    rule and limits the loop ran under: its rounds, why it stopped, the
    update its last round applied and the one it left pending, both less
    the object's move, how that compared with the round before's (`q`,
    `cos_prev`, `tail`), its last focus gain and center step. A loop
    `meets` the rule when both updates are under `max_update_px`, or it
    stalled under `stall_px`, or its focus fell with under `stall_px`
    pending, and its gain and center step are in bounds; a loop that
    cycled does not, whether it stopped for that or its last two rounds'
    cosines are both under -0.8, and `why` says what is outside. With
    `strict` (BL7C's rule for the finals of a 3D-XANES map, 2026-12-19) a
    stall and a fallen focus are outside as well: such an energy's loop is
    run again from its curve until both updates are under `max_update_px`,
    and the new final replaces the first everywhere after it (registered
    and stacked again). A curve
    loop's own `converged` is this judgement at its own limits. It is read from the
    loop record `align.curve_loop` leaves in its `volume_out`, and from
    nothing else: a volume without one, reconstructed again since its
    loop or never made by one, is not known and is outside. With `gate`,
    refused when any loop is outside the rule: call it before fitting a
    3D-XANES map, with the volume of every energy of the map together.
    On the 261109 LIB scans the edge and post-edge energies had to
    converge together (0.32-1.04 eV of map per bin-4 px of curve at
    8346-8365 eV), and converging 8365 eV alone made two of nine repeats
    worse; a pre-edge volume (0.10 at 8340 eV) can be judged by looser
    limits in a call of its own. All 45 loops those scans' maps were first
    made of, stopped at 3-4 rounds, were outside (by an earlier form of
    this report). The report does not look at the map: the checks after
    registration between energies (the dipoles' local R², the residual
    shift) are the analysis's. Nor does it refuse loops that measured
    different bands: `bands` lists them, and the energies of one map are
    to show one (`align.curve_loop`'s `z`)."""
    states = []
    for v in p.volumes:
        volume = (ctx.project.work_dir / v).resolve()
        if not volume.exists():
            raise Refused(f"volumes: {volume} does not exist")
        try:
            s = _recorded(volume)
            b = (s or {}).get("bin", provenance(volume).get("bin"))
        except OSError as e:
            raise Refused(f"volumes: {volume} is not a volume's h5 file ({e})") from e
        limit = p.max_update_px if p.max_update_px is not None else None if b is None else MAX_UPDATE_SCAN_PX * b
        stall = p.stall_px if p.stall_px is not None else None if b is None else STALL_SCAN_PX * b
        if s is None:
            why = "no loop record: reconstructed again since its loop, or never by align.curve_loop"
        else:
            why = _outside(s, limit, stall, p.min_gain, p.max_center_px, p.strict)
        s = s or {}
        ours = ("stop_rule", "stop_reason", "rounds", "converged", "applied_nonrigid_px", "pending_nonrigid_px")
        states.append(
            LoopState(
                volume=str(volume),
                tag=s.get("new_tag"),
                read_from="record" if s else "none",
                z=s.get("z"),
                **{k: s.get(k) for k in (*ours, "q", "cos_prev", "tail", "gain", "center_step_px")},
                max_update_px=limit,
                stall_px=stall,
                meets=not why,
                why=why,
            )
        )
    outside = [x.volume for x in states if not x.meets]
    if p.gate and outside:
        raise Refused("loops outside the curve rule: " + "; ".join(f"{x.volume}: {x.why}" for x in states if not x.meets))
    bands = sorted({x.z for x in states if x.z is not None})
    return LoopReportResult(min_gain=p.min_gain, max_center_px=p.max_center_px, loops=states, outside=outside, bands=bands)


# The climb's levels: (the frames binned by this over the scan's, L-BFGS-B's
# evaluations, what it climbs with the center), each started from the best
# curve of the one before.
LEVELS = ((4, 300, "harmonics"), (2, 100, "harmonics"), (1, 30, "harmonics"), (1, 60, "frames"))
# The climbed curve's harmonics of the stage angle, and how far the climb may
# take each harmonic from the seed's and each frame from the harmonics' curve
# (px). The center may go as far as the nearer edge of the frames.
HARMONICS = 32
HARMONIC_BOUND_PX = 20.0
FRAME_BOUND_PX = 20.0
# How far the climb may take the stage's drift over the scan, first frame to
# last (px): 49 px in dx on the 261031 tape scan.
DRIFT_BOUND_PX = 100.0
# `_agreed` averages a frequency's signal and noise over those within this
# share of it.
AGREE_WINDOW = 0.35
# A climb level L-BFGS-B stopped at its cap has converged all the same once
# its best focus rose under the curve rule's min_gain over its last
# PLATEAU_EVALS evaluations: two of its longest line searches (maxls 10), so
# one search that finds nothing higher is not read as flat.
PLATEAU_GAIN = 0.001
PLATEAU_EVALS = 20


class ClimbParams(_Moved):
    tag: str  # the scan with the original frames
    volume: InPath  # a reconstruction of it, or of a scan moved from it: the center, tilt and recipe the climb starts at
    new_tag: Tag  # the frames moved by the climbed curve
    z: ZRange | None = None  # [z0, z1) of `volume` the climb sharpens; default: align.curve_measure's band
    seed: OptInPath = None  # an `align.stage_curve`, or any scan's curve, that the climbed harmonics add to
    frames_on_gpu: bool = True  # the whole stack on the GPU; off: in host memory, a chunk of angles uploaded at a time
    roll_deg: float = 0.0  # the frames turned by this before the climb, as align.curve_apply turns them
    drift: bool = False  # also climb the stage's drift over the scan (`_ramp`)
    out: OptOutPath = None  # default h5/<new_tag>_bin<bin>.h5
    volume_out: OptOutPath = None  # default final_<new_tag>_bin<bin>.h5
    curve_out: OptOutPath = None  # default artifacts/<new_tag>_curve.h5


class ClimbLevel(BaseModel):
    bin: int  # of the frames climbed on: the scan's times the level's
    climbed: Literal["harmonics", "frames"]  # with the center: the curve's harmonics, or each frame's own shift
    z: tuple[int, int]  # [z0, z1) of their reconstruction scored
    focus: list[float]  # each evaluation's band focus, the first the level's start
    center_px: float  # of the level's best evaluation
    converged: bool  # L-BFGS-B's climb ended where it can climb no further, or at its evaluations' cap with the focus flat (`_settled`)
    message: str  # L-BFGS-B's
    tail_gain: float | None = None  # its best focus over its best before its last PLATEAU_EVALS evaluations, less 1; None for a level of no more
    railed: list[str]  # the parameters it climbed that the best evaluation left at a bound


class ClimbResult(Result):
    levels: list[ClimbLevel]  # coarsest first
    converged: bool  # the last level's climb converged with no parameter at a bound
    z: tuple[int, int]  # [z0, z1) of `volume` scored
    center_px: float  # the climbed center, `volume_out`'s
    curve: str  # `curve_out`: for align.roll_scan and align.roll_apply
    start_focus: float  # `volume`'s mean slice focus over `z`
    end_focus: float  # `volume_out`'s
    seed_gain: float | None = None  # seeded only: the coarsest level's band focus with the seed over without, less 1
    own_px: tuple[float, float]  # RMS over frames of the frames' own climbed dy, dx
    kept_px: tuple[float, float]  # of the part of them the even and odd frames agree on: what the frames were moved by
    drift_px: tuple[float, float] | None = None  # with `drift`, of a scan that tells it: the drift climbed, dy, dx, first frame to last


def _climb_out(p: ClimbParams, project: Project) -> dict[str, str]:
    return _loop_out(p, project) | {"curve_out": _climb_curve(p.new_tag)}


def _climb_curve(new_tag: str) -> str:
    return f"artifacts/{new_tag}_curve.h5"


def _ramp(theta: np.ndarray, h: int = 0) -> tuple[np.ndarray, np.ndarray] | None:
    """A drift over the scan of frames at angles `theta`, taken in turn at an
    even pace, as a column of dx and of dy: -1/2 at the first frame, 1/2 at
    the last; with `h` (`_half_turn`), in parallel beam, the part a frame
    and its half-turn partner share of dx and differ by of dy, as `_basis`'s
    harmonics. None where the scan does not tell it from the stage's runout:
    that repeats each turn and the drift does not, which shows only in a
    scan that comes round to its first angle (`_closed`), and there only in
    the part of the drift's jump past the climb's harmonics, of which a scan
    of fewer than 4·HARMONICS frames has too little."""
    if not _closed(theta) or theta.size < 4 * HARMONICS:
        return None
    r = np.linspace(-0.5, 0.5, theta.size)
    return (_paired(r, h)[0], _paired(r, h)[1]) if h else (r, r)


def _basis(
    theta: np.ndarray, h: int = 0, drift: bool = False
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, tuple[tuple[float, np.ndarray], tuple[float, np.ndarray]] | None]:
    """The climbed curve at angles `theta` as columns of dx and of dy, the
    names of the climb's parameters, the center's offset first, how far
    the climb may take each of the others, and, with a drift, of dx and of
    dy the drift one unit of its parameter is: px first frame to last, and
    its part of the curve. dx's harmonics k = 2..HARMONICS and dy's
    k = 1..HARMONICS, each a cos or sin of k·θ less its mean, go
    HARMONIC_BOUND_PX; then, with `drift` and of a scan that tells it
    (`_ramp`), each one's drift over the scan less what `_fixed` leaves to
    the others, DRIFT_BOUND_PX: the harmonics repeat each turn, and a drift
    read as them was 32 px off at the 261031 tape scan's first frames. The
    drift's column is its part past the harmonics, as long as a harmonic's:
    its part within them was theirs too, and the climb stopped with 3.8 px of
    a 6 px dy drift read. dx's first harmonic is left out: with the sine of
    the tilt times it in dy it is an in-plane move of the object
    (`_less_move`), which moves the band without blurring it. With `h`
    (`_half_turn`), of a full turn in parallel beam: dx's even k and dy's odd
    only, the parts a frame and its half-turn partner share of dx and differ
    by of dy (`align.curve_loop`)."""
    t = np.radians(theta)

    def axis(
        a: str, first: int, q: np.ndarray, drift: np.ndarray | None
    ) -> tuple[np.ndarray, list[str], list[float], tuple[float, np.ndarray] | None]:
        ks = range(first, HARMONICS + 1, 1 + bool(h))
        m = np.column_stack([f(k * t) for k in ks for f in (np.cos, np.sin)])
        m, names = m - m.mean(axis=0), [f"{a} {f}{k}" for k in ks for f in ("cos", "sin")]
        bound = [HARMONIC_BOUND_PX] * len(names)
        if drift is None:
            return m, names, bound, None
        r = _less(q, drift)
        w = _less(np.linalg.qr(m)[0], r)
        px = float(np.linalg.norm(m[:, 0]) / np.linalg.norm(w))
        return np.column_stack([m, px * w]), [*names, f"{a} drift"], [*bound, DRIFT_BOUND_PX / px], (px, px * r)

    ramp, (qx, qy) = _ramp(theta, h) if drift else None, _fixed(theta)
    x, x_names, x_bound, x_unit = axis("dx", 2, qx, None if ramp is None else ramp[0])
    y, y_names, y_bound, y_unit = axis("dy", 1, qy, None if ramp is None else ramp[1])
    return x, y, ["center", *x_names, *y_names], np.array(x_bound + y_bound), None if ramp is None else (x_unit, y_unit)


def _fixed(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal columns at angles `theta` of what a frame's own shift
    leaves to the rest of the climb, of dx and of dy: the means, which are
    the center and the band's height, and dx's first harmonic (`_basis`)."""
    t = np.radians(theta)
    qx = np.linalg.qr(np.column_stack([np.ones(t.size), np.cos(t), np.sin(t)]))[0]
    return qx, np.full((t.size, 1), t.size**-0.5)


def _less(q: np.ndarray, w: np.ndarray) -> np.ndarray:
    """`w` less its part in the span of orthonormal columns `q`."""
    return w - q @ (q.T @ w)


def _agreed(w: np.ndarray) -> np.ndarray:
    """`w`, the frames' own climbed shift in scan order, with each frequency
    along the scan scaled by the share of it that is the stage's and not the
    frame's noise: s / (s + n), s the power the even and the odd frames have
    in common there and n the noise's, from their difference, both averaged
    over the frequencies within `AGREE_WINDOW` of it. The stage moves both
    alike; a frame's noise is its own. Nothing is kept past the frequency the
    even frames alone can carry, where the two cannot be compared. On the
    261031 Quartz scan's halves the curve of one, so scaled, sharpened the
    other +662.4% and +658.9%; all of it, which no cut at a harmonic
    bettered, +663.4% and +659.4%, and the harmonics alone +574% and +571%."""
    n, m = w.size, w.size // 2
    if m < 8:
        return w
    even, odd = np.fft.rfft(w[0 : 2 * m : 2]), np.fft.rfft(w[1 : 2 * m : 2])
    j = np.arange(even.size)
    odd = odd * np.exp(-1j * np.pi * j / m)  # half a step back, onto the even frames
    signal, noise = np.real(even * np.conj(odd)), np.abs(even - odd) ** 2 / 4
    share = np.zeros(even.size)
    for i in range(1, even.size):
        a, b = max(1, int(i * (1 - AGREE_WINDOW))), min(even.size, int(i * (1 + AGREE_WINDOW)) + 2)
        s = max(float(signal[a:b].mean()), 0.0)
        share[i] = s / (s + float(noise[a:b].mean()) or 1.0)
    return np.fft.irfft(np.fft.rfft(w) * np.interp(np.fft.rfftfreq(n), j / (2 * m), share, right=0.0), n)


def _rows(z: tuple[int, int], depth: int, f: int, depth_f: int) -> tuple[int, int]:
    """Rows [z0, z1) of a `depth`-deep reconstruction as the inclusive rows of
    the `depth_f`-deep one of the frames binned `f`: both sit about the
    detector's middle row."""

    def at(r: int) -> int:
        return round((r - depth / 2) / f + depth_f / 2)

    z0 = min(max(at(z[0]), 0), depth_f - 1)
    return z0, min(max(at(z[1]) - 1, z0), depth_f - 1)


def _levels_bar(z: tuple[int, int], cols: int) -> Callable[[int, float], float]:
    """`_bar` over LEVELS climbing band `z` of frames `cols` wide: a level's
    evaluation back-projects every frame into the band's rows binned by its
    factor, each (cols // factor)² pixels."""
    return _bar([((z[1] - z[0]) / f * (cols // f) ** 2, cap) for f, cap, _ in LEVELS])


def _climb(
    score: Callable[[np.ndarray], tuple[float, np.ndarray]],
    q0: np.ndarray,
    bound: np.ndarray,
    maxfun: int,
    on_eval: Callable[[float], None],
) -> tuple[list[tuple[float, np.ndarray]], Any]:
    """L-BFGS-B up `score`, a focus and its gradient, from `q0` within
    ±`bound` in at most about `maxfun` evaluations: each evaluation's focus
    and parameters, the first `q0`'s, and L-BFGS-B's result. `on_eval` gets
    each evaluation's focus over the start's."""
    start = score(q0)
    tried: list[tuple[float, np.ndarray]] = []
    # With every parameter bounded, L-BFGS-B's first step is the gradient
    # itself: 1.4e-4 px long on the ncm scan's frames level, gaining under
    # ftol, which ended the climb there. Climbing q / s makes it 1 px long,
    # as L-BFGS-B takes it unbounded.
    norm = float(np.linalg.norm(start[1])) / start[0]
    s = 1 / np.sqrt(norm) if norm > 0 else 1.0
    y0 = q0 / s

    def fg(y: np.ndarray) -> tuple[float, np.ndarray]:
        # L-BFGS-B's first call is the start, scored already.
        first = not tried and np.array_equal(y, y0)
        q = q0 if first else s * y
        F, g = start if first else score(q)
        tried.append((F, q.copy()))
        on_eval(F / start[0])
        return -F / start[0], -s * g / start[0]

    opts = {"maxfun": maxfun, "maxiter": maxfun, "ftol": 1e-6, "gtol": 1e-8, "maxls": 10}
    r = minimize(fg, y0, jac=True, method="L-BFGS-B", bounds=list(zip(-bound / s, bound / s)), options=opts)
    r.x, r.jac, r.hess_inv = s * r.x, r.jac / s, s**2 * r.hess_inv
    return tried, r


def _tail_gain(focus: list[float]) -> float | None:
    """How much a level's best focus rose over its last `PLATEAU_EVALS`
    evaluations, as a share; None for a level of no more."""
    if len(focus) <= PLATEAU_EVALS:
        return None
    return max(focus) / max(focus[:-PLATEAU_EVALS]) - 1


def _settled(r: Any, focus: list[float]) -> bool:
    """Whether L-BFGS-B's climb `r`, of evaluations' focus `focus`, ended
    where it can climb no further: at its own tolerance, with a line search
    that found nothing higher than where it stood, or at its evaluations'
    cap with its `_tail_gain` under `PLATEAU_GAIN`. At a focus's top the
    gradient is the size of the focus's rounding, and the search along it
    ends that way as often as not: a level that began at its top is not one
    that ran out of evaluations."""
    gain = _tail_gain(focus)
    return bool(r.success) or r.status == 2 or (gain is not None and gain < PLATEAU_GAIN)


@op(
    "align.curve_climb",
    cost="job",
    params=ClimbParams,
    result=ClimbResult,
    gpu=True,
    default_out=_climb_out,
    bind=_bind_start,
    prepare=_build_cli,
    writes_scan="new_tag",
    scans=("tag", "new_tag"),
    open_ended=True,
    max_gpus=lambda p, project: _climb_gpus(project, p.tag, p.z),
)
@_whole(lambda ctx, p: [p.out, p.volume_out, p.curve_out])
def curve_climb(ctx: Context, p: ClimbParams) -> ClimbResult:
    """The shift curve and the center in one job, climbed on the focus of one
    band: from `volume`'s center, the per-frame shift curve of scan `tag`
    (harmonics 1-32 of the stage angle, then each frame's own shift beyond
    them) and the center that make the band of `volume`'s rows `z`
    sharpest; then the frames moved by it, written as `new_tag`,
    reconstructed at that center and `volume`'s tilt and recipe into
    `volume_out`. Each evaluation back-projects only the band from the
    frames moved by a curve, with the recipe's filter but by linerec,
    whatever the recipe's algorithm, and gives its focus with the exact
    derivative by every frame's shift and the center, which L-BFGS-B climbs.
    The harmonics are climbed on the frames binned 4, 2 and 1 times over the
    scan's in turn, then each frame's own shift on the scan's, each level
    starting from the best curve of the one before: the coarse levels take
    the curve far cheaply, the finer sharpen it. A frame's own climbed shift
    is the stage's and its own noise's; the frames are moved by the part of
    it the even and the odd frames agree on (`_agreed`; `own_px` climbed,
    `kept_px` of it kept), so `volume_out` is a little less sharp than the
    climb's best and the curve sharpens frames it was not climbed on more. `converged` is the last
    level's climb converging with no parameter at a bound (`railed`: the
    center at an edge of the frames, a harmonic 20 px from where it
    started, the drift 100 px, a frame 20 px from the harmonics' curve). A
    level's climb converges where L-BFGS-B does, or where it stopped at the
    level's cap of evaluations (`message`) with the best focus up under 0.1%
    over its last 20 (`tail_gain`): the Quartz step3600 scan's frames level
    ran its 60 out with its last 20 adding 0.022%, where at evaluation 40
    the 20 before had added 0.41%. Refused for a recipe with stripe or phase
    prep, which the band's back-projection does not apply.
    In a tomo project the band is back-projected in parallel beam and
    `volume_out` reconstructed so; of a scan whose frames
    are pairs half a turn apart only what `align.curve_loop` finds there is
    climbed, the dx such a pair shares and the dy it differs by. The rest the focus
    barely tells: climbed too, it came to 16 px of dx on the 251030 LFP
    scan at 7123 eV, whose volume then sat 10.6 voxels from its neighbours'.

    `curve_out` is an `align.curve_measure` artifact of `tag` at the climbed
    center, its `dy_px`, `dx_px` each frame's shift as moved and `dy_smooth`,
    `dx_smooth` the harmonics' curve: pass it to `align.roll_scan`,
    `align.roll_apply` and `align.stage_keep`. Without `z` the band is the
    one `align.curve_measure` would pick. On the 261031 Quartz scan the
    harmonics took the center from 1055.5 to 1046.75 and the focus +570% in
    2.4 minutes (8 harmonics +267%, 24 +547%, 48 +619%) and the frames' own
    shifts to +668% in 7.4, where `align.curve_loop`'s rounds reached +628%
    in 5.8; the frames' own shifts (1.3 px rms in dx, 0.6 in dy, by the
    score before tomoxide 0.16), smoothed over 1°, correlated 0.90 in dx and
    0.92 in dy with the rounds' past the harmonics.

    With `seed`, the climbed curve is the seed's plus the harmonics, so the
    climb starts with the stage's repeatable runout taken out; `seed_gain`
    says how much the seed alone sharpened the band, a negative one that it
    blurred it.

    With `drift`, of a whole turn of 128 frames or more (`_ramp`), it also
    climbs the stage's drift over the scan, which the harmonics, repeating
    each turn, would read as runout: `drift_px` is how far, `curve_out`'s
    `dy_drift`, `dx_drift` its part of the smooth curve, which a stage curve
    leaves out (`runout`). On the 261031 tape scan, whose curve jumps 17.9 px
    in dy and 47.3 in dx where the turn starts, it read a drift of 17.1 and
    45.1 and the band focused 15.9% more, against 0.2% without it. Off by
    default: of the 261031 Quartz scan, whose frame at 360° sat 12.4 px from
    its first in dy and 0.6 in dx, it read 13.2 and 3.7. These readings and
    gains are by the score before tomoxide 0.16.

    With `roll_deg` the frames are turned by it about their middle, as
    `align.curve_apply` turns them, before the climb, and `new_tag` is the
    original frames turned and moved by the climbed curve in one
    interpolation. The turn resamples every frame, and the scan is held in
    memory twice while it is made.

    A climb that fails or is cancelled leaves `new_tag`, `volume_out` and
    `curve_out` as it found them, there or not."""
    scan, path = scans.find(ctx.project, p.tag)
    _refuse_corrected(path, p.tag)
    prov = provenance(p.volume)
    if prov.get("bin", scan.bin) != scan.bin:
        raise Refused(f"{p.volume} is bin {prov['bin']}; scan {p.tag} is bin {scan.bin}")
    _refuse_part(p.volume, prov)
    missing = f"{p.volume} has no provenance: the climb starts at its center and tilt"
    if "center_px" not in prov:
        raise Refused(missing)
    center, tilt = float(prov["center_px"]), tilt_of(prov, missing)
    recipe = _start_recipe(ctx.project, prov)
    theta = _angles(path, p.tag)
    with h5py.File(path, "r") as f:
        rows, cols = f["exchange/data"].shape[1:]
    with h5py.File(p.volume, "r") as f:
        depth, *across = f["exchange/data"].shape
    if across != [cols, cols]:
        raise Refused(f"{p.volume} is {tuple(across)} across; scan {p.tag}'s frames are {cols} wide")
    # The center is climbed as far as the nearer edge of the frames.
    at_scan = units.center_for_scan(scan, center)
    center_bound = scan.bin * min(at_scan, cols - 1 - at_scan)
    if center_bound < 0:
        on = f"{units.center_full(scan, 0):g} to {units.center_full(scan, cols - 1):g}"
        raise Refused(f"center {center:g} px is not on scan {p.tag}'s frames, whose columns are at {on} px: the climb keeps it on them")
    start = _profile(ctx, p.volume, (0.0, 0.02), "the volume")
    if p.z is None:
        geometry = (tilt, units.center_for_scan(scan, center), rows)
        picking = replace(ctx, progress=lambda x, msg: ctx.progress(0.02 + 0.03 * x, msg))
        z = _best_band(picking, p.volume, depth, path, list(range(theta.size)), theta, geometry, p.roll_deg)
    else:
        z = p.z
    if not 0 <= z[0] < z[1] - 1 < depth:
        raise Refused(f"z {z}: not inside the volume's {depth} rows")
    # The parameters: the center's offset, the harmonics (and drift) of dx
    # and of dy, and each frame's own dx and dy, less what `_fixed` leaves to
    # the others.
    h = _half_turn(theta) if ctx.project.data.geometry.kind == "tomo" else 0
    dx_cols, dy_cols, names, harmonic_bound, drift_unit = _basis(theta, h, p.drift)
    qx, qy = _fixed(theta)

    def own_x(w: np.ndarray) -> np.ndarray:
        w = _less(qx, w)
        return _paired(w, h)[0] if h else w

    def own_y(w: np.ndarray) -> np.ndarray:
        w = _less(qy, w)
        return _paired(w, h)[1] if h else w

    n, mx, my = theta.size, dx_cols.shape[1], dy_cols.shape[1]
    names += [f"{a} frame {j}" for a in ("dx", "dy") for j in range(n)]
    harmonics, frames = np.arange(1, 1 + mx + my), np.arange(1 + mx + my, 1 + mx + my + 2 * n)
    bound = np.concatenate([[center_bound], harmonic_bound, np.full(2 * n, FRAME_BOUND_PX)])
    seed_dy = seed_dx = np.zeros(n)
    if p.seed:
        _, seed_dy, seed_dx = _seed_curve(p.seed, theta)

    def curve(q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The center, the smooth dy, dx and each frame's."""
        a, b, u, v = np.split(q[1:], np.cumsum([mx, my, n]))
        dy, dx = seed_dy + dy_cols @ b, seed_dx + dx_cols @ a
        return center + q[0], dy, dx, dy + own_y(v), dx + own_x(u)

    ctx.progress(0.05, f"loading scan {p.tag}")
    stack = _core.Stack(path)
    if p.roll_deg:
        ctx.progress(0.05, "turning the frames")
        stack = stack.moved([0.0] * n, [0.0] * n, p.roll_deg)
    q = np.zeros(len(names))
    levels: list[ClimbLevel] = []
    seed_gain = None
    lo, hi, bar = 0.05, 0.6, _levels_bar(z, cols)
    for level, (factor, maxfun, climbed) in enumerate(LEVELS):
        free = np.r_[0, harmonics if climbed == "harmonics" else frames]
        binned = stack.binned(factor) if factor > 1 else stack
        band = _rows(z, depth, factor, binned.depth(tilt))
        at = scan.model_copy(update={"bin": scan.bin * factor})
        name = f"bin {at.bin} {climbed}"
        evals = count(1)
        ctx.progress(lo + (hi - lo) * bar(level, 0), f"{name}: holding the frames")
        bf = binned.band_focus(json.dumps(recipe), tilt, band, p.frames_on_gpu)
        del binned

        def score(x: np.ndarray) -> tuple[float, np.ndarray]:
            whole = q.copy()
            whole[free] = x
            c, _, _, dy, dx = curve(whole)
            prof, g, gc = bf.gradient((dy / at.bin).tolist(), (dx / at.bin).tolist(), units.center_for_scan(at, c))
            gx, gy = g[:, 0], g[:, 1]
            grad = np.concatenate([[gc], dx_cols.T @ gx, dy_cols.T @ gy, own_x(gx), own_y(gy)])
            return float(np.mean(prof)), grad[free] / at.bin

        def on_eval(gain: float) -> None:
            ctx.progress(lo + (hi - lo) * bar(level, next(evals)), f"{name}: band focus {gain:.4f}× the level's start")

        tried, r = _climb(score, q[free], bound[free], maxfun, on_eval)
        if p.seed and not levels:
            none = [0.0] * n
            seed_gain = tried[0][0] / float(np.mean(bf.profile(none, none, units.center_for_scan(at, center)))) - 1
        del bf
        best = max(tried, key=lambda t: t[0])[1]
        q[free] = best
        focus = [t[0] for t in tried]
        levels.append(
            ClimbLevel(
                bin=at.bin,
                climbed=climbed,
                z=(band[0], band[1] + 1),
                focus=focus,
                center_px=center + q[0],
                converged=_settled(r, focus),
                message=str(r.message),
                tail_gain=_tail_gain(focus),
                railed=[names[i] for i, v in zip(free, best) if abs(v) >= bound[i] - 1e-6],
            )
        )
    del stack
    c, dy_smooth, dx_smooth, dy, dx = curve(q)
    own = dy - dy_smooth, dx - dx_smooth
    kept = own_y(_agreed(own[0])), own_x(_agreed(own[1]))
    dy, dx = dy_smooth + kept[0], dx_smooth + kept[1]
    meta = {"tag": p.tag, "center_px": c, "next_center_px": c, "tilt_deg": tilt, "roll_deg": p.roll_deg, "z": z}
    if p.seed:
        meta["seed"] = _relative(ctx, p.seed)
    drift: dict[str, np.ndarray] = {}
    drift_px = None
    if drift_unit is not None:
        # Each axis's last parameter. Its part of the curve is the whole drift,
        # not its column's part past the harmonics, so the runout repeats each turn.
        a, b = np.split(q[1 : 1 + mx + my], [mx])
        (x_px, x_curve), (y_px, y_curve) = drift_unit
        drift = {"dy_drift": y_curve * b[-1], "dx_drift": x_curve * a[-1]}
        drift_px = (float(y_px * b[-1]), float(x_px * a[-1]))
    save_h5(p.curve_out, meta, theta_deg=theta, dy_px=dy, dx_px=dx, dy_smooth=dy_smooth, dx_smooth=dx_smooth, **drift)
    moved = {"tag": p.tag, "curve": p.curve_out, "new_tag": p.new_tag, "roll_deg": p.roll_deg, "out": p.out}
    _within(ctx, "align.curve_apply", moved | {"overwrite": p.overwrite}, (0.6, 0.7), "moving the frames")
    run = {"tag": p.new_tag, "center_px": c, "recipe": recipe, "out": p.volume_out} | _at(tilt)
    _within(ctx, "recon.run", run | {"overwrite": p.overwrite}, (0.7, 0.97), "reconstructing")
    end = _profile(ctx, p.volume_out, (0.97, 1.0), "scoring")
    return ClimbResult(
        levels=levels,
        converged=levels[-1].converged and not levels[-1].railed,
        z=z,
        center_px=c,
        curve=p.curve_out,
        start_focus=_band_focus(start, z),
        end_focus=_band_focus(end, z),
        seed_gain=seed_gain,
        own_px=(float(np.std(own[0])), float(np.std(own[1]))),
        kept_px=(float(np.std(kept[0])), float(np.std(kept[1]))),
        drift_px=drift_px,
        artifacts=[p.out, p.volume_out, p.curve_out],
    )


class HoldoutParams(OutputParams):
    tag: str  # the scan with the original frames
    volume: InPath  # a reconstruction of it: the center, tilt and recipe both halves start at
    new_tag: Tag  # names the scans it writes: <new_tag>_even, <new_tag>_odd and each one's <half>_moved
    method: Literal["climb", "loop"] = "climb"  # each half through align.curve_climb or align.curve_loop
    per_frame: bool = False  # the loop's
    z: ZRange | None = None  # [z0, z1) both halves align and are scored on; default: the even half's pick
    frames_on_gpu: bool = True  # the halves' alignment's, and the scoring's
    left: Annotated[dict[str, list[str]] | None, _Housekeeping] = None  # method loop: by half, its loop's `left`; default: those at the submit


class HoldoutHalf(BaseModel):
    tag: str  # the half the curve was made on
    held: str  # the half it was not
    curve: str  # `tag`'s, from its alignment
    center_px: float  # the curve's
    converged: bool  # the alignment's
    own_gain: float  # `tag`'s band moved by the curve at its center, over unmoved at `volume`'s, less 1
    held_gain: float  # the same of `held`'s band, the curve taken at `held`'s angles
    center_gain: float  # of `held`'s band unmoved at the curve's center: the center's part of `held_gain`


class HoldoutResult(Result):
    method: Literal["climb", "loop"]
    z: tuple[int, int]  # the band scored
    halves: list[HoldoutHalf]  # the even frames' curve, then the odd frames'


def _half_frames(theta: np.ndarray, h: int) -> list[np.ndarray]:
    """The frames of the even and of the odd half of a scan at angles
    `theta`: every other frame, a frame `h` on (`_half_turn`) with the frame
    it is the half-turn partner of, so that a half of paired frames is one
    of paired frames."""
    j = np.arange(theta.size)
    return [j[(j % h if h else j) % 2 == first] for first in (0, 1)]


def _halves(p: HoldoutParams) -> list[str]:
    return [f"{p.new_tag}_even", f"{p.new_tag}_odd"]


def _half_files(project: Project, p: HoldoutParams) -> list[Path]:
    b = scans.find(project, p.tag)[0].bin
    return [project.work_dir / f"h5/{t}_bin{b}.h5" for t in _halves(p)]


def _alignment(p: HoldoutParams, half: str, z: tuple[int, int] | None) -> dict[str, Any]:
    """The params of scan `half`'s alignment, on band `z`."""
    own = {"tag": half, "volume": p.volume, "new_tag": f"{half}_moved", "z": z, "frames_on_gpu": p.frames_on_gpu}
    if p.method == "loop":
        own |= {"per_frame": p.per_frame, "left": None if p.left is None else p.left.get(half)}
    return own | {"overwrite": p.overwrite}


def _bind_holdout(p: HoldoutParams, project: Project) -> HoldoutParams:
    _bind_start(p, project)
    if p.method != "loop":
        return p
    left = {h: _loop_left(LoopParams.model_validate(_alignment(p, h, p.z)), project) for h in _halves(p)}
    return p.model_copy(update={"left": left})


def _holdout_writes(p: HoldoutParams, project: Project) -> tuple[list[str], list[Path]]:
    """The halves and their moved scans, the halves' files, and what each
    alignment writes besides its scan: its outs and a climb's curve or a
    loop's rounds."""
    b = scans.find(project, p.tag)[0].bin
    # A half's file that is no scan's is someone's all the same.
    files = _half_files(project, p)
    for half in _halves(p):
        own = _alignment(p, half, p.z)
        files += [project.work_dir / x for x in _moved_outs(own["new_tag"], b).values()]
        if p.method == "climb":
            files.append(project.work_dir / _climb_curve(own["new_tag"]))
        else:
            files += _loop_writes(_bound(LoopParams.model_validate(own), b), project)[1]
    return [t + more for t in _halves(p) for more in ("", "_moved")], files


def _write_half(path: Path, dst: Path, frames: np.ndarray) -> None:
    """Scan file `path` copied to `dst` with its `frames` and their angles."""
    with h5py.File(path, "r") as f, h5py.File(dst, "w") as g:
        src = f["exchange/data"]
        ex = _copied(f, g, {"data", "theta"})
        ex["theta"] = f["exchange/theta"][()][frames]
        d = ex.create_dataset("data", (frames.size, *src.shape[1:]), dtype=src.dtype)
        for s in range(0, frames.size, 64):
            d[s : s + 64] = src[frames[s : s + 64]]
    dxchange.conform(dst)


@op(
    "align.curve_holdout",
    cost="job",
    params=HoldoutParams,
    result=HoldoutResult,
    gpu=True,
    bind=_bind_holdout,
    prepare=_build_cli,
    also_writes=_holdout_writes,
    scans=lambda p, _: [p.tag, *(h + moved for h in _halves(p) for moved in ("", "_moved"))],
    open_ended=True,
    max_gpus=lambda p, project: _climb_gpus(project, p.tag, p.z, every=2) if p.method == "climb" else 1,
)
@_whole(lambda ctx, p: _half_files(ctx.project, p), _halves)
def curve_holdout(ctx: Context, p: HoldoutParams) -> HoldoutResult:
    """Whether an alignment of scan `tag` finds the stage's motion or fits
    the frames it was run on: the even and the odd frames are written as
    scans `<new_tag>_even` and `<new_tag>_odd`, each aligned on its own from
    `volume` by `method` (`align.curve_climb`, or `align.curve_loop` with
    `per_frame`) on one band `z`, and each half's curve, taken at the other
    half's angles, is scored on that other half, whose frames it never saw.
    The score is the band's mean slice focus, back-projected as the loop's
    and the climb's bands are, over the same frames unmoved at `volume`'s
    center, less 1: `own_gain` on the half the curve was made on,
    `held_gain` on the other, and `center_gain` on the other with the
    curve's center alone. The stage moves neighbouring frames alike, a
    frame's noise is its own: a curve that is the stage's has `held_gain`
    near `own_gain` and well over `center_gain`; one fitted to its frames'
    noise has it under `own_gain`, down to `center_gain` or below. A half
    has twice the scan's angle step, so its curve is somewhat worse than the
    whole scan's: the test bounds the whole scan's from below. Of a full
    turn in parallel beam a half keeps each frame with its half-turn
    partner, so that it is aligned as the whole scan is (`_basis`).
    On the 261031 Quartz scan the climb's curves gave +665-669% own,
    +659-662% held and -16% by the center alone; the per-frame loop's
    +666-672%, +655-658% and -16%.

    The halves are not in `tag`'s group. Each alignment also writes its
    moved half, `<half>_moved`, and that one's volume, as it does for any
    scan: with the halves, about twice the scan's size and one volume more
    than a run on the scan. An existing scan of one of those tags, or
    file where a half goes, is replaced only with `overwrite`. A holdout
    that fails or is cancelled leaves those scans and files as it found
    them, there or not."""
    scan, path = scans.find(ctx.project, p.tag)
    _refuse_corrected(path, p.tag)
    prov = provenance(p.volume)
    missing = f"{p.volume} has no provenance: the halves start at its center and tilt"
    if "center_px" not in prov:
        raise Refused(missing)
    center, tilt = float(prov["center_px"]), tilt_of(prov, missing)
    recipe = _start_recipe(ctx.project, prov)
    theta = _angles(path, p.tag)
    frames = _half_frames(theta, _half_turn(theta) if ctx.project.data.geometry.kind == "tomo" else 0)
    tags, files = _halves(p), _half_files(ctx.project, p)
    for first, (t, out) in enumerate(zip(tags, files)):
        ctx.progress(0.03 * first, f"writing scan {t}")
        with _import_lock(ctx, t):
            refuse_record(ctx.project, "new_tag", out, {t})
            with staged(out) as part:
                _write_half(path, part, frames[first])
                entry = Scan(tag=t, kind=scan.kind, raw=scan.raw, h5=_relative(ctx, str(out)), bin=scan.bin)
                ctx.project.commit(lambda f, entry=entry: _put(f, entry, p.overwrite), {out: part})
    name = {"climb": "align.curve_climb", "loop": "align.curve_loop"}[p.method]
    z, runs = p.z, []
    with ExitStack() as held:
        for k, t in enumerate(tags):
            own = _alignment(p, t, z)
            # The alignment's own step, by its own params, open to the holdout's end.
            held.enter_context(REGISTRY[name].fn.step(ctx, validate(REGISTRY[name], own, ctx.project)))
            r = _within(ctx, name, own, (0.06 + 0.42 * k, 0.48 + 0.42 * k), t)
            z = r.z
            runs.append((r, *load_h5(r.curve)))
        # Each half's band: unmoved, moved by its own curve, by the other's, and
        # unmoved at the other's center.
        focus: list[dict[str, float]] = []
        for k, t in enumerate(tags):
            ctx.progress(0.9 + 0.05 * k, f"scoring scan {t}")
            stack = _core.Stack(files[k])
            bf = stack.band_focus(json.dumps(recipe), tilt, (z[0], z[1] - 1), p.frames_on_gpu)
            theta = scans.theta_deg(files[k])

            def at(c: float, by: dict[str, np.ndarray] | None = None) -> float:
                """The band's focus at center `c`, the frames moved by curve `by`,
                read between the frames taken before and after: not round the turn,
                over which the stage drifts."""
                dy, dx = (np.interp(theta, by["theta_deg"], by[a]) / scan.bin if by else np.zeros(theta.size) for a in ("dy_px", "dx_px"))
                return float(np.mean(bf.profile(dy.tolist(), dx.tolist(), units.center_for_scan(scan, c))))

            (_, mine, own), (_, others, other) = runs[k], runs[1 - k]
            focus.append(
                {
                    "start": at(center),
                    "own": at(mine["next_center_px"], own),
                    "held": at(others["next_center_px"], other),
                    "center": at(others["next_center_px"]),
                }
            )
            del bf, stack
        halves = [
            HoldoutHalf(
                tag=t,
                held=tags[1 - k],
                curve=r.curve,
                center_px=meta["next_center_px"],
                converged=r.converged,
                own_gain=focus[k]["own"] / focus[k]["start"] - 1,
                held_gain=focus[1 - k]["held"] / focus[1 - k]["start"] - 1,
                center_gain=focus[1 - k]["center"] / focus[1 - k]["start"] - 1,
            )
            for k, (t, (r, meta, _)) in enumerate(zip(tags, runs))
        ]
        return HoldoutResult(method=p.method, z=z, halves=halves, artifacts=[h.curve for h in halves])


class RollApplyParams(_Moved):
    tag: str  # the scan with the original frames
    curve: InPath  # an `align.curve_measure` artifact of it: align.curve_loop's or align.curve_climb's `curve`
    new_tag: Tag
    roll_deg: float | None = None  # default: the project's decided roll
    recipe: Recipe | None = None  # default: the project's [recon]
    out: OptOutPath = None  # default h5/<new_tag>_bin<bin>.h5
    volume_out: OptOutPath = None  # default final_<new_tag>_bin<bin>.h5


class RollApplyResult(Result):
    tag: str
    center_px: float  # the curve's next_center_px
    tilt_deg: float  # the curve's
    roll_deg: float


def _roll_gpus(p: RollApplyParams, project: Project) -> int:
    """`recon_gpus` of its reconstruction, at the curve's tilt."""
    with h5py.File(p.curve, "r") as f:
        tilt = json.loads(f.attrs["meta"])["tilt_deg"]
    return recon_gpus(p.recipe, stack_shape(project, p.tag), tilt, cli=True)


def _bind_roll(p: RollApplyParams, project: Project) -> RollApplyParams:
    upd: dict[str, Any] = {}
    geometry = project.reload().geometry
    if p.roll_deg is None:
        if geometry.roll_deg is None:
            raise Refused("the project has no decided roll: pass roll_deg")
        upd["roll_deg"] = geometry.roll_deg
    # In a lamino project, as this op is, recon.run reconstructs at a tilt.
    tilt = _tilt(project, None)
    upd["recipe"] = _project_recipe(project, tilt) if p.recipe is None else _recipe_at(p.recipe, tilt)
    return p.model_copy(update=upd)


@op(
    "align.roll_apply",
    cost="job",
    params=RollApplyParams,
    result=RollApplyResult,
    gpu=True,
    default_out=_loop_out,
    bind=_bind_roll,
    prepare=_build_cli,
    writes_scan="new_tag",
    kinds=LAMINO,
    scans=("tag", "new_tag"),
    max_gpus=_roll_gpus,
)
@_whole(lambda ctx, p: [p.out, p.volume_out])
def roll_apply(ctx: Context, p: RollApplyParams) -> RollApplyResult:
    """A curve loop's next round with the detector's roll, in one job: write
    the frames of scan `tag` moved by `curve` and turned by `roll_deg` as new
    scan `new_tag`, and reconstruct it at the curve's `next_center_px` and
    tilt into `volume_out`. The roll is the project's: another group's loop
    or climb takes it as its `roll_deg` and needs neither this nor a roll
    scan of its own. Failed or cancelled, it leaves `new_tag` and
    `volume_out` as it found them, there or not."""
    meta, _ = _curve(p.curve, p.curve, "an align.curve_measure artifact", ("next_center_px", "tilt_deg"))
    center, tilt = meta["next_center_px"], meta["tilt_deg"]
    moved = {"tag": p.tag, "curve": p.curve, "new_tag": p.new_tag, "roll_deg": p.roll_deg, "out": p.out}
    _within(ctx, "align.curve_apply", moved | {"overwrite": p.overwrite}, (0.0, 0.5), "moving the frames")
    run = {"tag": p.new_tag, "center_px": center, "tilt_deg": tilt, "recipe": p.recipe, "out": p.volume_out}
    _within(ctx, "recon.run", run | {"overwrite": p.overwrite}, (0.5, 1.0), "reconstructing")
    return RollApplyResult(
        tag=p.new_tag, center_px=center, tilt_deg=tilt, roll_deg=p.roll_deg, artifacts=[p.out, p.volume_out]
    )


def _increasing(r: list[float]) -> list[float]:
    if np.any(np.diff(r) <= 0):
        raise ValueError("list them increasing, each once")
    return r


class RollParams(OutputParams):
    tag: str  # the scan with the original frames
    curve: InPath  # an `align.curve_measure` artifact of it, applied with every roll
    rolls_deg: Annotated[list[float], AfterValidator(_increasing)] = Field(
        default_factory=lambda: [-0.4, -0.2, 0.0, 0.2, 0.4], min_length=3
    )
    center_px: float | None = None  # default: the curve's next_center_px
    tilt_deg: float | None = None  # default: the curve's
    out: OptOutPath = None  # default artifacts/<tag>_roll_r<lo>-<hi>_<digest>.h5


class RollFocus(BaseModel):
    roll_deg: float
    focus: float
    z_peak: int
    slice: int  # the layer shown: the band middle, one plane at every roll


class RollVerdict(BaseModel):
    kind: Literal["resolved", "railed", "ambiguous", "flat"]
    index: int
    rivals: list[float]  # rolls close behind the best


class RollScanResult(Result):
    center_px: float
    tilt_deg: float
    band: tuple[int, int] | None
    depth: int
    rolls: list[RollFocus]
    verdict: RollVerdict
    roll_deg: float | None  # resolved only: the vertex through the best roll and its neighbours


def _roll_out(p: RollParams, _: Project) -> dict[str, str]:
    r = p.rolls_deg
    return {"out": f"artifacts/{p.tag}_roll_r{_stem(min(r))}-{_stem(max(r))}_{_digest(p)}.h5"}


@op(
    "align.roll_scan",
    cost="job",
    params=RollParams,
    result=RollScanResult,
    gpu=True,
    default_out=_roll_out,
    kinds=LAMINO,
    scans=("tag",),
)
def roll_scan(ctx: Context, p: RollParams) -> RollScanResult:
    """Move the frames of scan `tag` by `curve`, turn them by each roll in
    turn, reconstruct each fully and score it by the mean slice focus over the
    group's z band, as `align.tilt_scan` scores a tilt. Roll is the detector's turn
    about the beam, in scipy.ndimage.rotate's sign: decide the found one for
    the project, which `align.roll_apply` then applies. `roll_deg` is given
    only for a resolved verdict; railed means move the range toward the edge
    it ran out at, ambiguous to compare the rivals' slices by eye. On the
    261031 Quartz scan the focus over -0.4 to 0.2 peaked at -0.23, by the
    score before tomoxide 0.16. The scan is held in memory twice, as loaded
    and as moved; each roll costs a resampling
    of its frames and a full reconstruction, with the GPU held throughout.
    Arrays in `out`: `layer` [roll, y, x], `xz` [roll, z, x] and `focus_by_z`
    [roll, z]."""
    scan, path = scans.find(ctx.project, p.tag)
    _refuse_corrected(path, p.tag)
    meta, dy, dx = _shifts(scan, path, p.curve)
    center = p.center_px if p.center_px is not None else meta["next_center_px"]
    tilt = p.tilt_deg if p.tilt_deg is not None else meta["tilt_deg"]
    group = scans.group_of(ctx.project, scan)
    n = len(p.rolls_deg)
    foci: list[dict] = []
    zs: list[int] = []
    layers: list[np.ndarray] = []
    xz: list[np.ndarray] = []

    def on_tilt(_: str, z: int, layer: np.ndarray, plane: np.ndarray) -> None:
        zs.append(z)
        layers.append(layer)
        xz.append(plane)

    ctx.progress(0.0, f"loading scan {p.tag}")
    stack = _core.Stack(path)
    band = _band_as_read(stack, scan, group)
    for i, roll in enumerate(p.rolls_deg):
        ctx.progress(i / n, f"roll {roll:g}: moving the frames")
        moved = stack.moved(dy.tolist(), dx.tolist(), roll)
        (f,) = json.loads(moved.tilt_scan(units.center_for_scan(scan, center), [tilt], band, ctx.cancel, on_tilt))
        del moved
        foci.append(f)
        ctx.progress((i + 1) / n, f"roll {roll:g}: focus {f['focus']:.4g}, peak z {f['z_peak']}")
    curves = [f.pop("focus_by_z") for f in foci]
    focus = [f["focus"] for f in foci]
    v = json.loads(_core.judge_sweep(p.rolls_deg, focus))
    roll_deg = None
    if v["kind"] == "resolved":
        k = v["index"]
        a, b, _ = np.polyfit(p.rolls_deg[k - 1 : k + 2], focus[k - 1 : k + 2], 2)
        roll_deg = float(-b / (2 * a))
    r = RollScanResult(
        center_px=center,
        tilt_deg=tilt,
        band=foci[0]["band"],
        depth=foci[0]["depth"],
        rolls=[
            RollFocus(roll_deg=x, focus=f["focus"], z_peak=f["z_peak"], slice=z)
            for x, f, z in zip(p.rolls_deg, foci, zs)
        ],
        verdict=RollVerdict(kind=v["kind"], index=v["index"], rivals=[p.rolls_deg[x["index"]] for x in v["rivals"]]),
        roll_deg=roll_deg,
        artifacts=[p.out],
    )
    arrays = {"layer": np.stack(layers), "xz": np.stack(xz), "focus_by_z": np.stack(curves)}
    save_h5(p.out, r.model_dump(mode="json", exclude={"artifacts"}) | {"tag": p.tag}, **arrays)
    return r.with_arrays(**arrays)


def _odd(n: int) -> int:
    if n % 2 == 0:
        raise ValueError("must be odd: the range is the cycle's value and as many either side")
    return n


class GeometryParams(_Moved):
    tag: str  # the scan with the original frames
    volume: InPath  # a reconstruction of it turned by `roll_deg`: the center, tilt and recipe cycle 1 starts at
    new_tag: Tag  # the frames moved by the newest cycle's curve and turned by its roll
    method: Literal["climb", "rounds"] = "climb"  # each cycle's curve: align.curve_climb's or align.curve_loop's
    z: ZRange | None = None  # [z0, z1) of `volume` every cycle's curve sharpens; default: the band cycle 1 picks
    roll_deg: float = 0.0  # the roll cycle 1 runs at
    max_cycles: int = Field(4, ge=1)
    max_rounds: int = Field(12, ge=1)  # align.curve_loop's, as the next two: only method rounds reads them
    max_change_px: float = Field(0.1, gt=0)
    per_frame: bool = False
    seed: OptInPath = None  # cycle 1's; a later cycle's is the curve of the cycle before
    left: Annotated[list[str] | None, _Housekeeping] = None  # an earlier run's files of its names it writes none of, removed with overwrite; default: those at the submit
    frames_on_gpu: bool = True  # align.curve_climb's and align.curve_loop's
    drift: bool = False  # align.curve_climb's: only method climb reads it
    roll_step_deg: float = Field(0.2, gt=0)  # rolls scanned: the cycle's own and `points // 2` either side
    tilt_step_deg: float | None = Field(None, gt=0)  # tilts likewise; default: no tilt scan, the tilt stays `volume`'s
    points: Annotated[int, AfterValidator(_odd)] = Field(5, ge=3)
    roll_tol_deg: float = Field(0.02, ge=0)  # a cycle that moves the roll by no more than this
    tilt_tol_deg: float = Field(0.05, ge=0)  # and a scanned tilt by no more than this ends the loop
    max_moves: int = Field(2, ge=0)  # a railed scan's range moved to around its best value at most this often
    min_move_gain: float = Field(0.005, ge=0)  # a roll or tilt moves only if its best focus beats the cycle's own by this
    out: OptOutPath = None  # default h5/<new_tag>_bin<bin>.h5
    volume_out: OptOutPath = None  # default final_<new_tag>_bin<bin>.h5


class GeometryScan(BaseModel):
    values_deg: list[float]  # the last range scanned
    focus: list[float]
    verdict: Literal["resolved", "railed", "ambiguous", "flat"]
    found_deg: float | None  # resolved only: the vertex through the best value and its neighbours
    moves: int  # how often a railed range was moved
    gain: float  # the best focus scanned over the cycle's own value's, less 1
    moved: bool  # resolved, with gain at least min_move_gain
    reconstructed: int  # reconstructions this scan ran, every range's
    reused: int  # values it took from a reconstruction the cycle had already made
    artifact: str


class GeometryCycle(BaseModel):
    tilt_deg: float  # this cycle's curve was found at these
    roll_deg: float
    z: tuple[int, int]  # the band its curve sharpened, in rows of the volume at its tilt
    center_px: float  # its curve's next_center_px
    curve_converged: bool  # align.curve_climb's or align.curve_loop's `converged`
    band_focus: float  # of the frames moved by its curve: align.curve_climb's end_focus, align.curve_loop's band_focus
    seed_gain: float | None  # its curve step's: for a cycle after the first, what the curve of the cycle before gave it
    drift_px: tuple[float, float] | None = None  # method climb: align.curve_climb's
    curve: str  # artifacts/<new_tag>_cycle<k>-curve.h5
    planes: str | None  # method rounds only: align.curve_loop's `planes`, kept as artifacts/<new_tag>_cycle<k>-rounds.h5
    tilt: GeometryScan | None  # None without tilt_step_deg
    roll: GeometryScan
    next_tilt_deg: float  # the found_deg of a scan that moved, else this cycle's
    next_roll_deg: float


class GeometryResult(Result):
    cycles: list[GeometryCycle]
    converged: bool  # the last cycle moved the roll, and a scanned tilt, by no more than the tolerances, no range run out
    z: tuple[int, int]  # the last cycle's: the band every cycle's curve sharpened, in rows of `volume_out`
    center_px: float  # the last cycle's, which `volume_out` is at
    tilt_deg: float  # likewise
    roll_deg: float  # the last cycle's, which `new_tag` is turned by
    curve: str  # the last cycle's, which `new_tag` was moved by


def _around(x: float, step: float, points: int) -> list[float]:
    h = points // 2
    return [round(x + k * step, 6) for k in range(-h, points - h)]


def _judged(values: list[float], focus: list[float]) -> tuple[str, int, float | None, list[int]]:
    """align.center_sweep's verdict on a scan of `values`, a resolved one's
    vertex, and an ambiguous one's rivals (indices)."""
    v = json.loads(_core.judge_sweep(values, focus))
    found = None
    if v["kind"] == "resolved":
        k = v["index"]
        a, b, _ = np.polyfit(values[k - 1 : k + 2], focus[k - 1 : k + 2], 2)
        found = float(-b / (2 * a))
    return v["kind"], v["index"], found, [x["index"] for x in v["rivals"]]


# One reconstruction of a geometry cycle: its tilt_scan entry less focus_by_z,
# the layer it is shown at, that layer, its xz plane and its focus_by_z.
_Recon = tuple[dict, int, np.ndarray, np.ndarray, list[float]]


class _Recons:
    """A geometry cycle's reconstructions by tilt and roll (to 1e-6°), all of
    `stack`'s frames moved by the cycle's curve (`dy`, `dx`, scan px) and at
    its center (`center`, scan px). The tilt and roll scans take each value
    from here: one already made, a moved range's overlap with the range
    before or, after a tilt scan, the roll scan's middle at a tilt that did
    not move, is not reconstructed again. The frames turned by the roll last
    reconstructed at are kept, one turned copy of the scan at a time."""

    def __init__(self, stack: Any, dy: np.ndarray, dx: np.ndarray, center: float, band: Any, cancel: Any) -> None:
        self.stack, self.dy, self.dx = stack, dy.tolist(), dx.tolist()
        self.center, self.band, self.cancel = center, band, cancel
        self.done: dict[tuple[float, float], _Recon] = {}
        self.turned: tuple[float, Any] | None = None

    def at(
        self, tilts: list[float], roll: float, on_one: Callable[[float, float, dict, bool], None]
    ) -> tuple[list[_Recon], int]:
        """Each of `tilts` at `roll`, and how many of them were reconstructed
        now. `on_one(tilt, roll, focus, now)` runs for each, those already
        made first."""

        def key(t: float) -> tuple[float, float]:
            return round(t, 6), round(roll, 6)

        todo = [t for t in tilts if key(t) not in self.done]
        for t in tilts:
            if key(t) in self.done:
                on_one(t, roll, self.done[key(t)][0], False)
        if todo:
            if self.turned is None or self.turned[0] != roll:
                self.turned = None  # freed before the next is made
                self.turned = (roll, self.stack.moved(self.dy, self.dx, roll))
            got: list[tuple[int, np.ndarray, np.ndarray]] = []

            def on_tilt(f: str, z: int, layer: np.ndarray, plane: np.ndarray) -> None:
                got.append((z, layer, plane))
                on_one(todo[len(got) - 1], roll, json.loads(f), True)

            foci = json.loads(self.turned[1].tilt_scan(self.center, todo, self.band, self.cancel, on_tilt))
            for t, f, g in zip(todo, foci, got):
                by_z = f.pop("focus_by_z")
                self.done[key(t)] = (f, *g, by_z)
        return [self.done[key(t)] for t in tilts], len(todo)


def _ranged(
    at: Callable[[list[float]], tuple[list[_Recon], int]], x: float, step: float, p: GeometryParams, artifact: str
) -> tuple[GeometryScan, list[_Recon], int, list[int]]:
    """A geometry cycle's scan of the tilt or of the roll: `p.points` values
    `step` apart around `x`, the cycle's own, each reconstructed by `at`, the
    range moved to around the value a railed verdict names. One that names
    the range's own middle moves nothing: the same range would come again.
    The scan, its last range's reconstructions, and the verdict's index and
    rivals in it."""
    values = _around(x, step, p.points)
    moves = made = 0
    base = None
    while True:
        got, now = at(values)
        made += now
        focus = [g[0]["focus"] for g in got]
        base = focus[p.points // 2] if base is None else base
        kind, k, found, rivals = _judged(values, focus)
        if kind != "railed" or moves >= p.max_moves or k == p.points // 2:
            break
        moves += 1
        values = _around(values[k], step, p.points)
    gain = max(focus) / base - 1
    scan = GeometryScan(
        values_deg=values,
        focus=focus,
        verdict=kind,
        found_deg=found,
        moves=moves,
        gain=gain,
        moved=found is not None and gain >= p.min_move_gain,
        reconstructed=made,
        reused=len(values) * (moves + 1) - made,
        artifact=artifact,
    )
    return scan, got, k, rivals


def _scan_arrays(got: list[_Recon]) -> dict[str, np.ndarray]:
    """A scan's `layer`, `xz` and `focus_by_z`, as `align.tilt_scan` keeps them."""
    layers, xz, by_z = zip(*(g[2:] for g in got))
    return {"layer": np.stack(layers), "xz": _padded(xz), "focus_by_z": _padded(by_z)}


_KEPT = ("curve", "rounds", "tilts", "rolls")


def _kept(project: Project, new_tag: str, k: int, what: str) -> Path:
    """Geometry loop cycle `k`'s `what` file, one of `_KEPT`: named without
    an underscore past `new_tag`'s, as `_named` finds it."""
    return write_target(project, f"artifacts/{new_tag}_cycle{k}-{what}.h5")


# A geometry loop's files in `_named`'s pattern: each cycle's, and its curve loop's.
_GEOMETRY_NAMES = rf"cycle\d+-({'|'.join(_KEPT)})|curve\d+|rounds"


def _geometry_own(p: GeometryParams, project: Project) -> list[Path]:
    """The files of `_GEOMETRY_NAMES` it writes: each cycle's kept files
    and, with method rounds, its curve loops' planes and rounds' curves."""
    files = [_kept(project, p.new_tag, k, w) for k in range(1, p.max_cycles + 1) for w in _KEPT]
    if p.method == "rounds":
        files += [_loop_files(project, p.new_tag)[0], *_round_curves(project, p.new_tag, p.max_rounds)]
    return files


def _geometry_left(p: GeometryParams, project: Project) -> list[str]:
    """What an earlier geometry loop into `new_tag` left (`_left`)."""
    return _left(project, p.new_tag, _GEOMETRY_NAMES, (p.seed, *_geometry_own(p, project)), p.left)


def _bind_geometry(p: GeometryParams, project: Project) -> GeometryParams:
    _bind_start(p, project)
    return p.model_copy(update={"left": _geometry_left(p, project)})


def _geometry_writes(p: GeometryParams, project: Project) -> tuple[list[str], list[Path]]:
    """Each cycle's kept files; with method rounds, what its curve loops
    write or remove, every cycle's after the first overwriting; with
    `overwrite`, an earlier run's files it removes."""
    left = _geometry_left(p, project)
    files = _geometry_own(p, project)
    if p.method == "rounds":
        # Its loops stop by the change rule, which pins no curve, and keep `seed` (`given`).
        more = _of(left, p.new_tag, r"curve\d+")
        files += _loop_written(project, p.new_tag, p.max_rounds, False, p.overwrite or p.max_cycles > 1, p.seed, more)
    if p.overwrite:
        files += map(Path, left)
    return [], list(dict.fromkeys(write_target(project, f) for f in files))


@op(
    "align.geometry_loop",
    cost="job",
    params=GeometryParams,
    result=GeometryResult,
    gpu=True,
    default_out=_loop_out,
    bind=_bind_geometry,
    prepare=_build_cli,
    writes_scan="new_tag",
    also_writes=_geometry_writes,
    kinds=LAMINO,
    scans=("tag", "new_tag"),
    open_ended=True,
    max_gpus=lambda p, project: _climb_gpus(project, p.tag, p.z) if p.method == "climb" else 1,
)
def geometry_loop(ctx: Context, p: GeometryParams) -> GeometryResult:
    """The shift curve, then the roll, until the roll stops moving, in one
    job. Cycle 1 runs at `volume`'s center, tilt and recipe and at
    `roll_deg`, `volume` a reconstruction of the frames turned by it, and
    with `seed` its curve starts from that one. A cycle finds the curve and
    the center of scan `tag` at its tilt and roll, by `align.curve_climb`
    or, with method rounds, by `align.curve_loop`; then, on the frames
    moved by that curve, it reconstructs every roll of `points` around its
    own (`roll_step_deg` apart), scored as `align.roll_scan` scores them.
    The roll moves only on a resolved verdict whose best focus beats the
    cycle's own roll's by `min_move_gain`, to the vertex; a railed range is
    moved to around its best value, up to `max_moves` times, and an
    ambiguous or flat one leaves the roll. A cycle's ranges so reach
    `points // 2` steps times 1 + `max_moves` from its roll, 1.2 degrees at
    the defaults, and a roll within a step of that end stays railed.
    A cycle that moves the roll by no more than `roll_tol_deg` ends the
    loop with `new_tag` and `volume_out` as its curve left them. Otherwise
    the frames moved by its curve and turned by the new roll are written as
    `new_tag` and reconstructed at its center into `volume_out`, which the
    next cycle starts at.

    `converged` is the roll's and, with a tilt scan, the tilt's too: the
    last cycle left each where it was, neither scan left railed with that
    gain. A roll scan railed so stopped short of the roll: start again
    with `roll_deg` the value of `cycles[-1].roll.values_deg` with the
    best `focus` and `volume` a reconstruction at that roll
    (`align.roll_apply`'s), or with a wider `roll_step_deg`. Read each
    cycle's `roll.verdict` before trusting the values. The curve's own
    stop is the last cycle's `curve_converged`, the climb's or the curve
    loop's `converged`: read it before keeping `curve` with
    `align.stage_keep`.

    With `tilt_step_deg` a cycle scans the tilt first: every tilt of
    `points` around its own, that far apart and at its roll, scored as
    `align.tilt_scan` scores them. The tilt then moves as the roll does,
    the roll scan runs at the cycle's `next_tilt_deg`, the next cycle's
    volume is at it, and the loop ends only once the tilt too moves by no
    more than `tilt_tol_deg`. That tilt is the focus's pick, not a decision:
    `align.tilt_scan` says why the focus does not pick a tilt. Read each
    cycle's `tilt.verdict` too, look at
    artifacts/<new_tag>_cycle<k>-tilts.h5 as at a tilt scan's `out` and
    decide the tilt by eye, with `geometry.decide`. Do not follow a railed
    tilt range. Without `tilt_step_deg` the tilt stays `volume`'s and a
    cycle's `tilt` is None.

    One pass, the curve, then the roll, keeps a center found at the wrong
    roll: the center follows the roll it was measured at. A curve found at
    one roll is a seed at another, not that roll's curve, so every cycle
    after the first is seeded with the curve of the cycle before
    (`seed_gain`) and finds its own on the frames turned by its roll. Every
    cycle's curve sharpens one band of the sample, `z` or the one cycle 1
    picks, carried to a tilt that moved as `align.tilt_scan` carries a
    band, so their `band_focus` compare. The scans score the group's z
    band, or for a group without one that band. Decide the group's band
    before scanning the tilt if that band is the volume's whole depth: the
    mean over it steps as a tilt changes the depth, and the tilt scan
    follows the steps.

    A cycle reconstructs each roll and tilt once (`reconstructed`,
    `reused`): a moved range's overlap with the range before and, after a
    tilt scan, the roll scan's own roll at a tilt that did not move are
    taken from those it made. Each is a full reconstruction and each roll a
    resampling of the frames besides, with the scan held in memory twice,
    as loaded and as moved, after the curve has let go of its own.

    Each cycle keeps its curve as artifacts/<new_tag>_cycle<k>-curve.h5, its
    roll scan as _cycle<k>-rolls.h5 in `align.roll_scan`'s format, a tilt
    scan as _cycle<k>-tilts.h5 in `align.tilt_scan`'s and, with method
    rounds, `align.curve_loop`'s planes as _cycle<k>-rounds.h5. The curve
    loop's own files, artifacts/<new_tag>_curve<round>.h5 and _rounds.h5,
    stay for the last cycle only, whose `new_tag` names the last of those
    curves. With `overwrite`, files of these names an earlier run left are
    removed once cycle 1's curve is found, all but `seed`: a call that
    curve's op refuses, or a loop cancelled before then, removes none. A
    cancelled loop leaves those of the steps it finished, and `new_tag`
    and `volume_out` as the last step that ended left them: a cycle's
    curve, or the move to the next cycle's tilt and roll. After
    `max_cycles` without converging, `new_tag` and `volume_out` are the
    last cycle's, at its `tilt_deg` and `roll_deg`, and its
    `next_tilt_deg` and `next_roll_deg` say where its scans pointed."""
    scan, path = scans.find(ctx.project, p.tag)
    group = scans.group_of(ctx.project, scan)
    prov = provenance(p.volume)
    recipe = _start_recipe(ctx.project, prov)

    def kept(k: int, what: str) -> str:
        return str(_kept(ctx.project, p.new_tag, k, what))

    roll, volume, z, seed = p.roll_deg, p.volume, p.z, p.seed
    cycles: list[GeometryCycle] = []
    n = p.max_cycles
    for c in range(n):
        what = f"cycle {c + 1}"

        def span(a: float, b: float) -> tuple[float, float]:
            return (c + a) / n, (c + b) / n

        curve = kept(c + 1, "curve")
        fit = {
            "tag": p.tag,
            "volume": volume,
            "new_tag": p.new_tag,
            "z": z,
            "seed": seed,
            "frames_on_gpu": p.frames_on_gpu,
            "roll_deg": roll,
            "out": p.out,
            "volume_out": p.volume_out,
            "overwrite": p.overwrite or c > 0,
        }
        if p.method == "climb":
            r = _within(ctx, "align.curve_climb", fit | {"curve_out": curve, "drift": p.drift}, span(0.0, 0.6), what)
            sharp, planes, inner, drift_px = r.end_focus, None, [], r.drift_px
        else:
            rounds = {"max_rounds": p.max_rounds, "max_change_px": p.max_change_px, "per_frame": p.per_frame}
            rounds["left"] = _of(p.left, p.new_tag, r"curve\d+")
            # A later cycle's loop overwrites, seeded with the cycle's before: this one's seed is not its to remove.
            r = _within(ctx, "align.curve_loop", fit | rounds, span(0.0, 0.6), what, given=(p.seed,))
            sharp, planes, inner, drift_px = r.band_focus, kept(c + 1, "rounds"), [r.planes, *(x.curve for x in r.rounds)], None
            for src, dst in ((r.curve, curve), (r.planes, planes)):
                meta, arrays = load_h5(src)
                save_h5(dst, meta, **arrays)
        if c == 0 and p.overwrite:
            # A run of more cycles or rounds left files this one may not write over. They go once cycle 1's curve
            # is found: a call its op refuses removes none. Not the curve it was seeded with.
            _clear_left(ctx.project, [*p.left, *_geometry_own(p, ctx.project)], (curve, planes, *inner, p.seed))
        z, seed = r.z, curve
        meta, dy, dx = _shifts(scan, path, curve)
        center, tilt = float(meta["next_center_px"]), float(meta["tilt_deg"])

        ctx.progress(span(0.6, 0.6)[0], f"{what}: loading scan {p.tag}")
        stack = _core.Stack(path)
        band = _band_as_read(stack, scan, group) or ((z[0], z[1] - 1), tilt)
        recons = _Recons(stack, dy, dx, units.center_for_scan(scan, center), band, ctx.cancel)

        def shown(lo: float, hi: float, by: str) -> Callable[[float, float, dict, bool], None]:
            """Progress from `lo` to `hi` of the cycle over a scan's at most
            `points` times 1 + `max_moves` values, each named by its tilt or
            its roll."""
            done, of = count(1), p.points * (p.max_moves + 1)

            def on_one(t: float, x: float, f: dict, now: bool) -> None:
                again = "" if now else ", made already"
                at = span(lo, lo + (hi - lo) * next(done) / of)[1]
                ctx.progress(at, f"{what}: {by} {t if by == 'tilt' else x:g}, focus {f['focus']:.4g}{again}")

            return on_one

        tscan, next_tilt, rolls_from = None, tilt, 0.6
        if p.tilt_step_deg is not None:
            on_tilt, rolls_from = shown(0.6, 0.75, "tilt"), 0.75

            def tilts_at(tilts: list[float]) -> tuple[list[_Recon], int]:
                return recons.at(tilts, roll, on_tilt)

            tscan, got, _, _ = _ranged(tilts_at, tilt, p.tilt_step_deg, p, kept(c + 1, "tilts"))
            tilts = TiltScanResult(center_px=center, tilts=[TiltFocus(**g[0], slice=g[1]) for g in got])
            about = {"tag": p.tag, "roll_deg": roll}
            save_h5(tscan.artifact, tilts.model_dump(mode="json", exclude={"artifacts"}) | about, **_scan_arrays(got))
            if tscan.moved:
                next_tilt = tscan.found_deg
        on_roll = shown(rolls_from, 0.9, "roll")

        def rolls_at(rolls: list[float]) -> tuple[list[_Recon], int]:
            made = [recons.at([next_tilt], x, on_roll) for x in rolls]
            return [g for (g,), _ in made], sum(now for _, now in made)

        rscan, got, k, rivals = _ranged(rolls_at, roll, p.roll_step_deg, p, kept(c + 1, "rolls"))
        depth, next_depth = stack.depth(tilt), stack.depth(next_tilt)
        del recons, stack
        rolls = RollScanResult(
            center_px=center,
            tilt_deg=next_tilt,
            band=got[0][0]["band"],
            depth=got[0][0]["depth"],
            rolls=[
                RollFocus(roll_deg=x, focus=g[0]["focus"], z_peak=g[0]["z_peak"], slice=g[1])
                for x, g in zip(rscan.values_deg, got)
            ],
            verdict=RollVerdict(kind=rscan.verdict, index=k, rivals=[rscan.values_deg[i] for i in rivals]),
            roll_deg=rscan.found_deg,
        )
        about = {"tag": p.tag}
        save_h5(rscan.artifact, rolls.model_dump(mode="json", exclude={"artifacts"}) | about, **_scan_arrays(got))
        next_roll = rscan.found_deg if rscan.moved else roll
        cycles.append(
            GeometryCycle(
                tilt_deg=tilt,
                roll_deg=roll,
                z=z,
                center_px=center,
                curve_converged=r.converged,
                band_focus=sharp,
                seed_gain=r.seed_gain,
                drift_px=drift_px,
                curve=curve,
                planes=planes,
                tilt=tscan,
                roll=rscan,
                next_tilt_deg=next_tilt,
                next_roll_deg=next_roll,
            )
        )
        to = f"next tilt {next_tilt:.3f}, " if tscan else ""
        ctx.progress(span(0.9, 0.9)[0], f"{what}: {to}next roll {next_roll:.3f}")
        settled = abs(next_tilt - tilt) <= p.tilt_tol_deg and abs(next_roll - roll) <= p.roll_tol_deg
        # A scan left railed with that gain stopped short of its value.
        ran_out = [s for s in (tscan, rscan) if s and s.verdict == "railed" and s.gain >= p.min_move_gain]
        converged = settled and not ran_out
        if settled or c == n - 1:
            break
        roll = next_roll
        # The band's rows in the next cycle's volume, as deep as its tilt makes it.
        lo, hi = _core.band_at((z[0], z[1] - 1), depth, tilt, next_tilt, next_depth)
        z = (lo, hi + 1)
        moved = {"tag": p.tag, "curve": curve, "new_tag": p.new_tag, "roll_deg": roll, "out": p.out}
        # The move to the next cycle's tilt and roll, done or not: volume_out's record names new_tag's curve.
        with ctx.project.whole([p.new_tag], [Path(f) for f in (p.out, p.volume_out, *inner)]):
            _within(ctx, "align.curve_apply", moved | {"overwrite": True}, span(0.9, 0.93), what)
            # new_tag names this cycle's curve now, and the next cycle's rounds may be fewer.
            for f in inner:
                os.unlink(f)
            run = {"tag": p.new_tag, "center_px": center, "tilt_deg": next_tilt, "recipe": recipe, "out": p.volume_out}
            _within(ctx, "recon.run", run | {"overwrite": True}, span(0.93, 1.0), what)
        volume = p.volume_out
    last = cycles[-1]
    return GeometryResult(
        cycles=cycles,
        converged=converged,
        z=z,
        center_px=last.center_px,
        tilt_deg=last.tilt_deg,
        roll_deg=last.roll_deg,
        curve=last.curve,
        artifacts=[
            p.out,
            p.volume_out,
            *(x.curve for x in cycles),
            *(x.planes for x in cycles if x.planes),
            *(x.tilt.artifact for x in cycles if x.tilt),
            *(x.roll.artifact for x in cycles),
            *inner,
        ],
    )


# Spacing of a stage curve's angles, and the largest gap a curve it is made
# from may leave in its turn.
STAGE_STEP_DEG = 0.5
STAGE_GAP_DEG = 10.0


def _turn(theta: np.ndarray, u: np.ndarray, at: np.ndarray) -> np.ndarray:
    """`u`, sampled at angles `theta`, at angles `at`, both taken modulo one
    turn; an angle met twice (0 and 360) keeps its first sample."""
    a, i = np.unique(np.mod(theta, 360.0), return_index=True)
    return np.interp(np.mod(at, 360.0), a, u[i], period=360.0)


def _gap(theta: np.ndarray) -> float:
    a = np.unique(np.mod(theta, 360.0))
    return float(np.diff(np.append(a, a[0] + 360.0)).max())


def _uncovered(theta: np.ndarray, at: np.ndarray) -> tuple[float, float]:
    """Of angles `at`, the one farthest round the turn from the nearest of
    `theta`, and how far: what `_turn` reads there is a line across a gap."""
    a = np.unique(np.mod(theta, 360.0))
    a = np.concatenate([[a[-1] - 360.0], a, [a[0] + 360.0]])
    x = np.mod(at, 360.0)
    i = np.searchsorted(a, x)
    off = np.minimum(x - a[i - 1], a[i] - x)
    return float(at[off.argmax()]), float(off.max())


def _move(
    theta: np.ndarray, u: np.ndarray, tilt: float | None, keep: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Curve `u` [frame, (dy, dx)] at angles `theta` as what an in-plane move
    (a, b) of the object makes of it, dx = a cos + b sin and dy = s (b cos -
    a sin), s the sine of the tilt (0 in parallel beam), as tomoxide
    projects, fitted by least
    squares to frames `keep` (default: all); and the rest. The volume takes
    the move up, so no curve measures it as the stage's and no round of a
    loop sees it."""
    t, s = np.radians(theta), 0.0 if tilt is None else np.sin(np.radians(tilt))
    move = np.stack([np.concatenate([-s * np.sin(t), np.cos(t)]), np.concatenate([s * np.cos(t), np.sin(t)])], axis=1)
    both = np.concatenate([u[:, 0], u[:, 1]])
    rows = slice(None) if keep is None else np.concatenate([keep, keep])
    part = move @ np.linalg.lstsq(move[rows], both[rows], rcond=None)[0]
    return part.reshape(2, -1).T, (both - part).reshape(2, -1).T


def _less_move(theta: np.ndarray, u: dict[str, np.ndarray], tilt: float | None) -> dict[str, np.ndarray]:
    """Curve `u` at angles `theta` less its object's in-plane move (`_move`)."""
    rest = _move(theta, np.column_stack([u["dy_px"], u["dx_px"]]), tilt)[1]
    return {"dy_px": rest[:, 0], "dx_px": rest[:, 1]}


def runout(a: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """A curve's smooth dy, dx: `dy_smooth`, `dx_smooth` where it has them (an
    `align.curve_measure` artifact, whose `dy_px`, `dx_px` are the frames' own
    shifts with per_frame), less the drift `align.curve_climb` climbed with
    `drift` (`dy_drift`, `dx_drift`), else `dy_px`, `dx_px` (a stage curve).
    What repeats from scan to scan is the smooth curve; a frame's own jump is
    its run's, and the drift its scan's."""
    if {"dy_smooth", "dx_smooth"} <= set(a):
        return {f"{k}_px": a[f"{k}_smooth"] - a.get(f"{k}_drift", 0.0) for k in ("dy", "dx")}
    return {"dy_px": a["dy_px"], "dx_px": a["dx_px"]}


def _seed_curve(seed: str, theta: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """`seed`, a stage curve or any scan's curve (its smooth one): its meta,
    and its dy, dx at angles `theta`, each less its mean. Refused when it
    leaves one of them further from its own angles than a stage curve may
    leave unmeasured: half a turn's curve is none of the other half."""
    meta, a = _curve(seed, f"seed {seed}", "a stage curve or a curve")
    at, off = _uncovered(a["theta_deg"], theta)
    if off > STAGE_GAP_DEG / 2:
        raise Refused(f"seed {seed}: {off:.1f}° from its nearest angle at the scan's {at:.1f}°; it does not cover the scan's angles")
    smooth = runout(a)
    dy, dx = (_turn(a["theta_deg"], smooth[k], theta) for k in ("dy_px", "dx_px"))
    return meta, dy - dy.mean(), dx - dx.mean()


def shelf() -> Path:
    """The folder of curves kept for later stage curves, outside every
    project: the stage's runout outlives a beamtime."""
    home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    kept, was = home / "tomo-pal" / "stage", home / "lamino-pal" / "stage"
    if was.is_dir() and not kept.exists():
        # Kept under the program's first name: they come along, once.
        kept.parent.mkdir(parents=True, exist_ok=True)
        was.rename(kept)
    return kept


def _whole_turn(path: Path, name: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Curve `path`, given as `name`, refused unless an `align.curve_measure`
    artifact over a whole turn: what a stage curve is made of."""
    if not path.exists():
        raise Refused(f"{name}: {path} does not exist")
    meta, a = _curve(path, name, "an align.curve_measure artifact", ("tilt_deg",))
    if (gap := _gap(a["theta_deg"])) > STAGE_GAP_DEG:
        raise Refused(f"{name}: leaves {gap:.1f}° of the turn unmeasured; a stage curve needs a whole turn")
    return meta, a


def _stage_part(meta: dict[str, Any], a: dict[str, np.ndarray], grid: np.ndarray) -> dict[str, np.ndarray]:
    """What a stage curve averages of curve (`meta`, `a`): its smooth part at
    angles `grid`, less its object's move, mean removed."""
    u = {k: _turn(a["theta_deg"], v, grid) for k, v in runout(a).items()}
    u = _less_move(grid, u, meta["tilt_deg"])
    return {k: v - v.mean() for k, v in u.items()}


def stage_mean(parts: list[dict[str, np.ndarray]]) -> tuple[dict, dict, list[tuple[float, float]]]:
    """The stage curve of `parts`, curves on one grid of angles as
    `_stage_part` gives them: their mean, their scatter about it at each
    angle, and each one's correlation with it in dy and dx."""
    mean = {k: np.mean([u[k] for u in parts], axis=0) for k in ("dy_px", "dx_px")}
    spread = {k: np.std([u[k] for u in parts], axis=0) for k in ("dy_px", "dx_px")}

    def r(u: np.ndarray, v: np.ndarray) -> float:
        return float(np.corrcoef(u, v)[0, 1]) if u.std() and v.std() else 0.0

    return mean, spread, [(r(u["dy_px"], mean["dy_px"]), r(u["dx_px"], mean["dx_px"])) for u in parts]


class StageParams(OutputParams):
    curves: list[str] = Field(min_length=1)  # `align.curve_measure` artifacts, each a whole turn: loops' last curves
    step_deg: float = Field(STAGE_STEP_DEG, gt=0, le=5)  # the spacing of the stage curve's angles
    out: OptOutPath = None  # default artifacts/stage_curve_<digest>.h5


class StageSource(BaseModel):
    curve: str
    tag: str | None
    cc_median: float | None
    r_dy: float  # correlation with the mean curve over the turn
    r_dx: float


class StageResult(Result):
    n_curves: int
    rms_dy_px: float  # of the stage curve
    rms_dx_px: float
    spread_dy_px: float  # rms over the turn of the curves' scatter about it; 0 for one curve
    spread_dx_px: float
    sources: list[StageSource]


def _stage_out(p: StageParams, _: Project) -> dict[str, str]:
    return {"out": f"artifacts/stage_curve_{_digest(p)}.h5"}


@op("align.stage_curve", cost="instant", params=StageParams, result=StageResult, default_out=_stage_out)
def stage_curve(ctx: Context, p: StageParams) -> StageResult:
    """The rotation stage's repeatable runout: the mean of the shift curves of
    several scans, any mount or energy, each the last curve of a converged
    loop, as a function of the stage angle over one turn (full-resolution px
    of this detector, mean removed). Pass it as `seed` to `align.curve_loop`
    or `align.curve_climb` for a later scan, to start with the runout taken
    out. It does not replace the loop: what the mount and the run add (the
    one-per-turn offset, the stutter jumps that grow with speed) is measured
    there, so each curve's smooth part (`dy_smooth`, `dx_smooth`) is averaged,
    less the drift a climb with `drift` read (`runout`) and the once-per-turn
    shift an in-plane move of its object makes at its tilt: the volume takes
    that up, wherever the mount put the object. Read
    `r_dx` and `r_dy` first: a curve far from the others (under about 0.8) is of another
    stage or another detector, or did not converge. On BL7C (PI U-651.03) the
    SOC20 fly, SOC20 step and pristine step scans, each another mount, agreed
    to within a few pixels of ±20 px in dx and ±10 px in dy, the
    two-per-turn term the largest. Arrays in `out`: `theta_deg` over [0, 360),
    `dy_px`, `dx_px`, and `spread_dy_px`, `spread_dx_px` the curves' scatter
    at each angle. Curves kept on the shelf (`align.stage_shelf`) are
    passed by their paths there."""
    wd = ctx.project.work_dir
    grid = np.arange(0.0, 360.0, p.step_deg)
    paths = [(wd / c).resolve() for c in p.curves]
    loaded = [_whole_turn(path, c) for path, c in zip(paths, p.curves)]
    mean, spread, rs = stage_mean([_stage_part(meta, a, grid) for meta, a in loaded])
    sources = [
        StageSource(
            curve=_relative(ctx, str(path)),
            tag=meta.get("tag"),
            cc_median=meta.get("cc_median"),
            r_dy=r_dy,
            r_dx=r_dx,
        )
        for path, (meta, _), (r_dy, r_dx) in zip(paths, loaded, rs)
    ]
    res = StageResult(
        n_curves=len(loaded),
        rms_dy_px=float(mean["dy_px"].std()),
        rms_dx_px=float(mean["dx_px"].std()),
        spread_dy_px=float(np.sqrt(np.mean(spread["dy_px"] ** 2))),
        spread_dx_px=float(np.sqrt(np.mean(spread["dx_px"] ** 2))),
        sources=sources,
        artifacts=[p.out],
    )
    arrays = {
        "theta_deg": grid,
        "dy_px": mean["dy_px"],
        "dx_px": mean["dx_px"],
        "spread_dy_px": spread["dy_px"],
        "spread_dx_px": spread["dx_px"],
    }
    save_h5(p.out, res.model_dump(mode="json", exclude={"artifacts"}) | {"kind": "stage_curve"}, **arrays)
    return res.with_arrays(**arrays)


class KeepParams(Params):
    curve: InPath  # the last curve of a converged loop: `align.curve_loop`'s or `align.curve_climb`'s `curve`


class KeepResult(Result):
    kept: str  # its file on the shelf
    new: bool  # False: the shelf held it already


@op("align.stage_keep", cost="instant", params=KeepParams, result=KeepResult)
def stage_keep(ctx: Context, p: KeepParams) -> KeepResult:
    """Keep `curve`, the last curve of a converged loop, on the shelf: a
    folder outside every project ($XDG_DATA_HOME/tomo-pal/stage, by
    default ~/.local/share/tomo-pal/stage), so the stage curve of a later
    beamtime can be made of it (`align.stage_shelf`). The file kept is the
    curve, with where it came from added (`kept_from`, `kept_project`,
    `kept_at`); a curve kept already is not kept twice. Keep curves of one
    stage and detector only: a stage curve's pixels are its detector's."""
    path = Path(p.curve)
    meta, a = _whole_turn(path, "curve")
    h = hashlib.sha1()
    for k in sorted(a):
        h.update(k.encode() + np.ascontiguousarray(a[k]).tobytes())
    kept = shelf() / f"curve_{h.hexdigest()[:10]}.h5"
    if kept.exists():
        return KeepResult(kept=str(kept), new=False)
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    save_h5(kept, meta | {"kept_from": str(path), "kept_project": str(ctx.project.work_dir), "kept_at": now}, **a)
    return KeepResult(kept=str(kept), new=True)


class ShelfParams(Params):
    pass


class ShelfCurve(BaseModel):
    curve: str  # its file: pass it in `align.stage_curve`'s `curves`
    tag: str | None
    tilt_deg: float | None  # None: in parallel beam
    cc_median: float | None
    kept_from: str | None
    kept_project: str | None
    kept_at: str | None


class ShelfResult(Result):
    shelf: str
    curves: list[ShelfCurve]  # oldest first
    left_out: list[str] = []  # the shelf's files that are no whole turn's curve, each with why


@op("align.stage_shelf", cost="instant", params=ShelfParams, result=ShelfResult)
def stage_shelf(ctx: Context, p: ShelfParams) -> ShelfResult:
    """The curves kept on the shelf (`align.stage_keep`), oldest first, to
    choose those of `align.stage_curve` from. Arrays: `theta_deg`, the stage
    curve's angles, and `dy_px`, `dx_px` [curve, angle], each curve as
    `align.stage_curve` averages it: its smooth part less its object's move,
    mean removed. A file on the shelf that `align.stage_curve` would refuse
    is not listed: `left_out` names it."""
    grid = np.arange(0.0, 360.0, STAGE_STEP_DEG)
    loaded, left_out = [], []
    # A scratch name of a keep still writing starts with a dot.
    for path in shelf().glob("[!.]*.h5"):
        try:
            loaded.append((path, *_whole_turn(path, path.name)))
        except Refused as e:
            left_out.append(str(e))
        except OSError as e:
            left_out.append(f"{path.name}: {e}")
    # By the moment kept, not its text: a text's offset is its machine's.
    loaded.sort(key=lambda x: (datetime.fromisoformat(x[1].get("kept_at", "0001-01-01T00:00+00:00")), x[0].name))
    curves = [
        ShelfCurve(
            curve=str(path),
            tag=meta.get("tag"),
            tilt_deg=meta["tilt_deg"],
            cc_median=meta.get("cc_median"),
            kept_from=meta.get("kept_from"),
            kept_project=meta.get("kept_project"),
            kept_at=meta.get("kept_at"),
        )
        for path, meta, _ in loaded
    ]
    parts = [_stage_part(meta, a, grid) for _, meta, a in loaded]
    arrays = {k: np.array([u[k] for u in parts]).reshape(len(parts), grid.size) for k in ("dy_px", "dx_px")}
    return ShelfResult(shelf=str(shelf()), curves=curves, left_out=sorted(left_out)).with_arrays(theta_deg=grid, **arrays)
