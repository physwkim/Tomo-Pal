"""Energy series (XANES): one sample's scans at every energy across an
absorption edge, and the reference energy among them."""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
from pydantic import BaseModel, Field
from scipy import fft as sfft
from scipy import ndimage

from tomo_pal import Exists, Refused, _core, dxchange, scans, units
from tomo_pal.artifacts import load_h5, save_h5, staged, written
from tomo_pal.dispatch import Context, refuse_record
from tomo_pal.ops.curve import _apply_out, _centered, _moved_from, _refuse_corrected, _refuse_rederived, _shifts, _write_moved
from tomo_pal.ops.registry import OptInPath, OptOutPath, OutputParams, Params, Result, op, series_file, series_meta
from tomo_pal.ops.scan import _import_lock, _put, _relative
from tomo_pal.ops.volume import provenance, tilt_of
from tomo_pal.project import Project, ProjectFile, Scan, Tag


class SeriesParams(Params):
    tags: list[str] = Field(min_length=1)
    series: Tag | None  # None takes the scans out of their series
    energies_ev: list[float] | None = None  # one per tag; default: each scan file's
    replace: bool = False  # a scan of `series` at one of these energies leaves it, for the one put there at its energy


class SeriesResult(Result):
    energies_ev: list[float] | None  # the scans', in `tags` order
    replaced: list[str] = Field(default_factory=list)  # with `replace`, the scans that left the series for them


def _recorded(ctx: Context, tags: list[str]) -> list[float]:
    """Each scan's energy as its import recorded it in the file's /tomo_pal:
    a step scan's E0 setpoint, a fly scan's readback."""
    out, missing = [], []
    for t in tags:
        _, path = scans.find(ctx.project, t)
        with h5py.File(path, "r") as f:
            ev = dxchange.attrs(f).get("energy_ev")
        if ev is None:
            missing.append(t)
        else:
            out.append(float(ev))
    if missing:
        raise Refused(f"scans {missing} have no energy_ev in their file's /tomo_pal: pass energies_ev")
    return out


@op("energy.series", cost="instant", params=SeriesParams, result=SeriesResult, xanes=True)
def series(ctx: Context, p: SeriesParams) -> SeriesResult:
    """Put the scans `tags` in energy series `series`, each at its
    `energies_ev`, by default the energy its import recorded: a step scan's
    E0 setpoint, a fly scan's readback. A series holds each energy once:
    with `replace`, a scan of the series at one of these energies (to 0.01 eV,
    as a stack names them) leaves it and the scan put there takes its exact
    energy, which is how a scan energy.apply or energy.light made is swapped
    back for the one it was made from, the reference energy's too. `series`
    None takes the scans out of theirs."""
    dup = sorted({t for t in p.tags if p.tags.count(t) > 1})
    if dup:
        raise Refused(f"tags: {dup} repeated")
    energies = p.energies_ev
    if p.series is None:
        if energies is not None:
            raise Refused("energies_ev: scans taken out of their series have none")
    elif energies is None:
        energies = _recorded(ctx, p.tags)
    elif len(energies) != len(p.tags):
        raise Refused(f"energies_ev: {len(energies)} for {len(p.tags)} tags")

    replaced: list[str] = []
    put: list[float] | None = None if energies is None else list(energies)

    def mutate(f: ProjectFile) -> None:
        missing = [t for t in p.tags if f.find_scan(t) is None]
        if missing:
            raise Refused(f"no scan {missing}")
        replaced.clear()
        at = None if energies is None else list(energies)
        if p.replace and at is not None:
            for i in range(len(p.tags)):
                for s in f.scan:
                    if s.tag not in p.tags and s.series == p.series and f"{s.energy_ev:.2f}" == f"{at[i]:.2f}":
                        # Its place, at its energy: the reference, if it was, stays held.
                        at[i] = s.energy_ev
                        s.series = s.energy_ev = None
                        replaced.append(s.tag)
        for i, t in enumerate(p.tags):
            s = f.find_scan(t)
            s.series, s.energy_ev = p.series, None if at is None else at[i]
        if at is not None:
            put[:] = at

    ctx.project.commit(mutate)
    return SeriesResult(energies_ev=put, replaced=replaced)


class ReferenceParams(Params):
    ref_ev: float | None  # None: undecided


class ReferenceResult(Result):
    previous_ev: float | None


@op("energy.reference", cost="instant", params=ReferenceParams, result=ReferenceResult, xanes=True)
def reference(ctx: Context, p: ReferenceParams) -> ReferenceResult:
    """Make `ref_ev`, an energy a series holds, the reference energy: where
    the sample band is decided, and what every other energy is registered
    to. None leaves it undecided. Every energy's scan has its own center."""
    previous = None

    def mutate(f: ProjectFile) -> None:
        nonlocal previous
        # Rechecked under the lock: the dispatcher read the project before it.
        if f.energy is None:
            raise Refused("the project has no [energy]: its scans form no energy series")
        previous = f.energy.ref_ev
        f.energy.ref_ev = p.ref_ev

    ctx.project.commit(mutate)
    return ReferenceResult(previous_ev=previous)


def scales(f: ProjectFile, series: str) -> dict[str, float]:
    """Each scan of `series` by the scale `s` bringing it to the reference
    energy's magnification, its frames read at c + s (o - c) about the
    optical axis c (below 1 enlarges): tomoxide's correction factor at its
    energy over the reference's, the factors over the series' energies.
    Empty while the magnification or the reference is unstated, or the
    series lacks the reference."""
    e = f.energy
    at = {s.tag: s.energy_ev for s in f.scan if s.series == series}
    if e is None or e.magnification is None or e.ref_ev not in at.values():
        return {}
    evs = sorted(at.values())
    fac = dict(zip(evs, _core.magnification_factors(evs, e.magnification)))
    return {t: fac[ev] / fac[e.ref_ev] for t, ev in at.items()}


def off_reference(project: Project, series: str) -> list[str]:
    """The scans of `series` whose frames are not at the reference energy's
    magnification: the scale energy.apply wrote them at, 1 where it wrote
    none, is not the one `scales` has for them. None while `scales` is
    empty: nothing says what they should be at."""
    out = []
    for tag, s in scales(project.data, series).items():
        mark = scans.moved_mark(scans.find(project, tag)[1]) or {}
        if not math.isclose(mark.get("scale", 1.0), s, rel_tol=1e-9):
            out.append(tag)
    return sorted(out)


class OpticsParams(Params):
    magnification: float | None = Field(gt=1)  # a series' at its lowest energy; None: unstated
    optical_axis_px: tuple[float, float] | None  # full-resolution detector (x, y); None: the detector middle


class OpticsResult(Result):
    previous_magnification: float | None
    previous_optical_axis_px: tuple[float, float] | None


@op("energy.optics", cost="instant", params=OpticsParams, result=OpticsResult, xanes=True)
def optics(ctx: Context, p: OpticsParams) -> OpticsResult:
    """State the zone plate's nominal `magnification`, a series' at its
    lowest energy, and `optical_axis_px`, where its optical axis meets the
    detector in full-resolution (x, y): the focal length grows with energy,
    so each energy is scaled about that point to the reference's
    magnification. None leaves the magnification unstated, the axis at the
    detector middle."""
    previous = None, None

    def mutate(f: ProjectFile) -> None:
        nonlocal previous
        # Rechecked under the lock: the dispatcher read the project before it.
        if f.energy is None:
            raise Refused("the project has no [energy]: its scans form no energy series")
        previous = f.energy.magnification, f.energy.optical_axis_px
        f.energy.magnification, f.energy.optical_axis_px = p.magnification, p.optical_axis_px

    ctx.project.commit(mutate)
    return OpticsResult(previous_magnification=previous[0], previous_optical_axis_px=previous[1])


class ApplyParams(OutputParams):
    tag: str  # a series' scan at one energy
    new_tag: Tag  # its frames at the reference's magnification: it takes the energy's place in the series
    curve: OptInPath = None  # an `align.curve_measure` of the original frames: each moved too
    roll_deg: float | None = None  # default: the project's decided roll, else 0
    out: OptOutPath = None  # default h5/<new_tag>_bin<bin>.h5


class ApplyResult(Result):
    tag: str
    h5: str
    shape: tuple[int, int, int]
    source: str  # the scan whose original frames were read
    scale: float
    roll_deg: float
    center_px: float | None  # the new scan's: its source's, the curve's with one, where the scaling puts it; None: undecided


def _bind_apply(p: ApplyParams, project: Project) -> ApplyParams:
    _source(project, p)
    if p.roll_deg is not None:
        return p
    return p.model_copy(update={"roll_deg": project.data.geometry.roll_deg or 0.0})


def _scale(f: ProjectFile, scan: Scan) -> float:
    if scan.series is None:
        raise Refused(f"scan {scan.tag} is in no energy series")
    e = f.energy
    if e.magnification is None:
        raise Refused("the zone-plate magnification is unstated: state it with energy.optics")
    if e.ref_ev is None:
        raise Refused("the reference energy is undecided: decide it with energy.reference")
    s = scales(f, scan.series)
    if scan.tag not in s:
        raise Refused(f"series {scan.series} does not hold the reference energy {e.ref_ev:g} eV")
    return s[scan.tag]


def _source(project: Project, p: ApplyParams) -> tuple[ProjectFile, Scan, float, str, Scan, Path]:
    """What energy.apply moves: the project's file, scan `tag`, its scale,
    and the scan that keeps the original frames, by tag, entry and file."""
    f = project.reload()
    scan, path = scans.find(project, p.tag)
    _refuse_rederived(path, p.tag)
    s = _scale(f, scan)
    source = _moved_from(path) or p.tag
    if p.new_tag == source:
        raise Refused(f"new_tag: scan {source} keeps the original frames; name the moved ones")
    orig, opath = scans.find(project, source)
    _refuse_corrected(opath, source)
    return f, scan, s, source, orig, opath


def _apply_scans(p: Any, project: Project) -> list[str]:
    """`tag`, and the scan its frames were moved from: output o reads that one's."""
    scan = project.reload().find_scan(p.tag)
    return [p.tag] if scan is None else [p.tag, _moved_from(scans.file(project, scan)) or p.tag]


@op(
    "energy.apply",
    cost="job",
    params=ApplyParams,
    result=ApplyResult,
    default_out=_apply_out,
    bind=_bind_apply,
    writes_scan="new_tag",
    xanes=True,
    scans=_apply_scans,
)
def apply(ctx: Context, p: ApplyParams) -> ApplyResult:
    """Write series scan `tag`'s energy at the reference energy's
    magnification as new scan `new_tag`, which takes `tag`'s place in the
    series. Output o reads the original frames, `tag`'s or those it was
    moved from, at M (c + s (o - c) + d - m) + m, with s the energy's scale,
    c the optical axis, M the roll `roll_deg` about the frame middle m as
    `align.curve_apply` turns frames, and d each frame's shift by `curve`,
    0 without one. The scale and the roll are one spline resampling; the
    shift is `align.curve_apply`'s, which blurs nothing, by d / s after it.
    The scaling carries an axis at column a to c + (a - c) / s: that is the
    new scan's own center, from the curve's `next_center_px` with one, else
    from the center decided for the scan the frames are read from, undecided
    while that one's is."""
    f, scan, s, source, orig, opath = _source(ctx.project, p)
    with h5py.File(opath, "r") as h:
        n, rows, cols = h["exchange/data"].shape
    mid = np.array([(rows - 1) / 2, (cols - 1) / 2])
    th = np.deg2rad(p.roll_deg)
    M = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    xy = f.energy.optical_axis_px
    axis = mid if xy is None else np.array([units.center_for_scan(orig, xy[1]), units.center_for_scan(orig, xy[0])])
    c = (axis - mid) @ M + mid  # the optical axis in the turned frame
    d = np.zeros((n, 2))

    def carried(full: float) -> float:
        return units.center_full(orig, c[1] + (units.center_for_scan(orig, full) - c[1]) / s)

    by_curve = None
    if p.curve is not None:
        meta, dy, dx = _shifts(orig, opath, p.curve)
        d = np.stack([dy, dx], 1)
        by_curve = _centered(ctx, carried(float(meta["next_center_px"])), p.curve)

    def center_of(o: Scan) -> dict[str, Any]:
        """The new scan's center from the curve, else from `o`, the scan the
        frames are read from as the project holds it when they are committed."""
        if by_curve is not None:
            return by_curve
        if o.center_px is None:
            return {}
        was = o.center_px
        return {
            "center_px": carried(was),
            "decisions": [
                x.model_copy(update={"value": carried(was), "note": f"scan {source}'s {was:g} px at scale {s:.6g}"})
                for x in o.decisions[-1:]
            ],
        }
    a = (s * M)[None]
    t = (((1 - s) * c - mid) @ M.T + mid)[None]
    still = s == 1 and not p.roll_deg

    def move(fr: np.ndarray, i: int, j: int) -> np.ndarray:
        fr = fr if still else _core.warp_frames(fr, np.repeat(a, j - i, 0), np.repeat(t, j - i, 0))
        return _core.move_frames(fr, (d[i:j, 0] / s).tolist(), (d[i:j, 1] / s).tolist(), 0.0)

    def place(f: ProjectFile) -> Scan:
        """`tag`'s entry, whose place in the series `new_tag` may take."""
        cur = f.find_scan(p.tag)
        if cur is None or (cur.series, cur.energy_ev) != (scan.series, scan.energy_ev):
            raise Refused(f"scan {p.tag} left series {scan.series} at {scan.energy_ev:g} eV while it was moved")
        old = f.find_scan(p.new_tag)
        if old is not None and old is not cur and old.series is not None:
            raise Refused(f"new_tag: scan {p.new_tag} is series {old.series}'s at {old.energy_ev:g} eV")
        return cur

    out = Path(p.out)
    with _import_lock(ctx, p.new_tag):
        # Rechecked under the lock; the dispatcher checked the tag before it.
        if ctx.project.reload().find_scan(p.new_tag) and not p.overwrite:
            raise Exists(f"scan {p.new_tag}")
        refuse_record(ctx.project, "out", out, {p.new_tag})
        # Before a frame is written; the commit checks it again.
        place(ctx.project.data)
        mark = {
            "source": source,
            "curve": None if p.curve is None else _relative(ctx, p.curve),
            "roll_deg": p.roll_deg,
            "energy_ev": scan.energy_ev,
            "scale": s,
            "optical_axis_px": xy,
        }
        with staged(out) as part:
            shape = _write_moved(
                opath,
                part,
                move,
                mark,
                lambda e, n: ctx.progress(e / n, f"{e}/{n} frames"),
            )
            h5 = _relative(ctx, p.out)
            def mutate(f: ProjectFile) -> None:
                # Rechecked under the lock: the series could have changed while the frames were written.
                cur = place(f)
                # A center decided of the frames' scan meanwhile goes with them.
                put.append(
                    Scan(
                        tag=p.new_tag,
                        kind=orig.kind,
                        raw=orig.raw,
                        h5=h5,
                        bin=orig.bin,
                        group=cur.group,
                        series=scan.series,
                        energy_ev=scan.energy_ev,
                        **center_of(f.find_scan(source) or orig),
                    )
                )
                cur.series = cur.energy_ev = None
                _put(f, put[-1], p.overwrite)

            put: list[Scan] = []
            ctx.project.commit(mutate, {out: part})
    return ApplyResult(
        tag=p.new_tag,
        h5=h5,
        shape=shape,
        source=source,
        scale=s,
        roll_deg=p.roll_deg,
        center_px=put[-1].center_px,
        artifacts=[p.out],
    )


SIDE = 96  # voxels a side the reference's object is found at
REG_SIDE = 256  # voxels a side at most two volumes are registered at
MESH = 6  # B-spline patches the deformation has at most along y and x; one along z
LATTICE = 33  # points an axis at most the deformation is kept at
UPSAMPLE = 20  # the residual's shifts are found to 1/UPSAMPLE of the voxels correlated
LEVEL = 0.3  # the object is where a volume exceeds this fraction of its 99.5th percentile
REGISTERING = 4  # energies registered at a time
BLOCK = 32  # cubes a side of the blocks whose shifts fit the stretch
BLOCKS = 256  # of them at most
LOWPASS = 0.16  # cycles a cube a block's correlation is low-passed at
ROUNDS = 3  # times the blocks' shifts are fitted between two volumes of one energy

Matrix = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
UNIT: Matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


class RegisterParams(OutputParams):
    series: Tag
    residual_limit_vox: float = Field(0.5, gt=0)  # an energy whose residual exceeds it reads "check"
    finals: dict[str, str] | None = None  # by tag, the final volumes it registers; default: those recorded at the submit


class Registered(BaseModel):
    tag: str
    energy_ev: float
    volume: str  # its final volume
    stamp: tuple[int, int]  # the volume's mtime_ns and size as read
    # The reference's voxel p (x, y, z) lies at matrix (p + field(p)) + offset in this volume.
    # Row-major: scale times a rotation times stretch.
    matrix: tuple[float, float, float, float, float, float, float, float, float]
    offset: tuple[float, float, float]
    scale: float
    turn_deg: float
    particles: int  # those found in it and the reference that scale and turn are fitted to; 0: neither is
    # What the blocks' shifts still fit after those, (x, y, z): a magnification by axis, a shear, a turn.
    stretch: Matrix = UNIT
    bend_vox: float  # the longest displacement of its field
    shift_vox: tuple[float, float, float]  # (x, y, z): what the middle of the registered band moves by
    # RMS of the shifts left: in the blocks held out of the fit, or, of an object
    # that cuts into none, in the quarters of its outline; None: under four.
    residual_vox: float | None
    residual_by: Literal["blocks", "outline"] | None = None
    state: Literal["reference", "registered", "check", "unmeasured"]


class RegisterResult(Result):
    series: str
    reference: str  # the reference energy's scan
    z: tuple[int, int]  # the slices registered, inclusive
    lattice: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]  # (z, y, x) voxels its first and last points lie at
    scans: list[Registered]  # in energy order; dataset `field` holds each one's [3 (x, y, z), z, y, x] voxels
    light_taken_as_none: list[str] = []  # scans whose light no commit recorded, their files gone (`scans.known_marks`): energy.state_light states it


def register_path(project: Project, series: str) -> Path:
    """Where energy.register leaves series `series`' registration: its one
    place, where the ops after it read it."""
    return series_file(project, series, "register")


def _register_reads(p: RegisterParams, project: Project) -> list[str]:
    """The final volumes `finals`; of params no bind filled in, those of
    series `series` there are now."""
    if p.finals is not None:
        return list(p.finals.values())
    out = []
    for s in project.data.scan:
        if s.series == p.series:
            try:
                out.append(str(scans.final_of(project, s)))
            except Refused:
                pass  # its submit is refused
    return out


def registered_volumes(project: Project, series: str) -> dict[str, Path]:
    """By tag, the final volumes series `series`' registration file names:
    those a stack of it is made of; none while there is no file, refused for
    one that is not its registration (`series_meta`)."""
    got = series_meta(project, series, "register", RegisterResult)
    if got is None:
        return {}
    return {e.tag: project.work_dir / e.volume for e in got[0].scans}


def _stamp(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_mtime_ns, st.st_size


def _block(d: h5py.Dataset, f: int, box: list[tuple[int, int]]) -> np.ndarray:
    """Means of `f`-voxel cubes of volume `d` over `box`, [start, stop) per
    axis cut to whole cubes, read 256 MB at a time; a voxel past the volume
    reads its nearest, NaN reads 0."""
    n = [(b - a) // f for a, b in box]
    at = [np.clip(np.arange(a, a + m * f), 0, s - 1) for (a, _), m, s in zip(box, n, d.shape)]
    out = np.empty(n, np.float32)
    per = max(1, (256 << 20) // (4 * f**3 * n[1] * n[2]))
    for i in range(0, n[0], per):
        j = min(n[0], i + per)
        ix = [at[0][i * f : j * f], at[1], at[2]]
        v = np.asarray(d[tuple(slice(k[0], k[-1] + 1) for k in ix)], np.float32)[np.ix_(*(k - k[0] for k in ix))]
        out[i:j] = np.nan_to_num(v).reshape(j - i, f, n[1], f, n[2], f).mean((1, 3, 5))
    return out


def _top(v: np.ndarray, whose: str) -> float:
    """`v`'s 99.5th percentile, what the object's level is a fraction of."""
    top = float(np.percentile(v, 99.5))
    if not top > 0:
        raise Refused(f"{whose} final volume holds no object: its 99.5th percentile is {top:g}")
    return top


def _object(d: h5py.Dataset, box: list[tuple[int, int]], whose: str) -> tuple[np.ndarray, np.ndarray]:
    """The (z, y, x) [lo, hi) voxels of the f-voxel cubes of volume `d` over
    `box` that exceed LEVEL of their 99.5th percentile, f the fewest that
    keep SIDE a side: the object."""
    ext = np.array([b - a for a, b in box])
    f = max(1, min(math.ceil(ext.max() / SIDE), ext.min()))
    coarse = _block(d, f, box)
    obj = np.argwhere(coarse > LEVEL * _top(coarse, whose))
    start = np.array([a for a, _ in box])
    return start + obj.min(0) * f, start + (obj.max(0) + 1) * f


def _taper(shape: tuple[int, ...]) -> np.ndarray:
    """1 over the middle half of each axis, falling to 0 at its ends."""
    t = np.ones(shape, np.float32)
    for ax, n in enumerate(shape):
        x = (np.arange(n) + 0.5) / n
        w = np.sin(np.pi / 2 * np.minimum(1, 4 * np.minimum(x, 1 - x))) ** 2
        t *= w.reshape([-1 if i == ax else 1 for i in range(len(shape))]).astype(np.float32)
    return t


def _mask(v: np.ndarray, level: float, taper: np.ndarray) -> np.ndarray:
    """Where `v` exceeds `level`, smoothed by a voxel, mean removed and
    tapered: the object's outline, which an absorption edge leaves in place
    while it changes the values, with no peak of the window's edges."""
    m = ndimage.gaussian_filter((v > level).astype(np.float32), 1.0)
    return (m - m.mean()) * taper


def _shift(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The k, in voxels to 1/UPSAMPLE, with b(o + k) most like a(o): the
    cross-correlation's peak, refined by an upsampled DFT about it
    (Guizar-Sicairos 2008)."""
    R = np.conj(sfft.fftn(a, workers=-1)) * sfft.fftn(b, workers=-1)
    c = np.abs(sfft.ifftn(R, workers=-1))
    p = np.unravel_index(np.argmax(c), c.shape)
    m = math.ceil(1.5 * UPSAMPLE)
    start = [(q if q < n // 2 else q - n) - (m // 2) / UPSAMPLE for q, n in zip(p, a.shape)]
    up = R
    for ax, n in enumerate(a.shape):
        k = start[ax] + np.arange(m) / UPSAMPLE
        up = np.moveaxis(np.tensordot(np.exp(2j * np.pi * np.outer(k, sfft.fftfreq(n))), up, (1, ax)), 0, ax)
    q = np.unravel_index(np.argmax(np.abs(up)), up.shape)
    return np.array([s + i / UPSAMPLE for s, i in zip(start, q)])


def _white(v: np.ndarray, window: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Block `v` windowed, every frequency at one amplitude, low-passed:
    two of them correlate by their phases alone, which an absorption edge
    that changes the values leaves."""
    F = sfft.rfftn((v - v.mean()) * window, workers=-1)
    return sfft.irfftn(F / (np.abs(F) + 1e-9 * np.abs(F).max()) * low, v.shape, workers=-1).astype(np.float32)


def _carried(e: Registered, lattice, field: np.ndarray, p) -> np.ndarray:
    """The (z, y, x) voxels of `e`'s volume that the reference's voxels `p`,
    (z, y, x) arrays of one shape, lie at; `field` is `e`'s over `lattice`,
    read between its points linearly and past them as at the nearest."""
    x = np.stack([p[2], p[1], p[0]]).astype(np.float64)
    if field.any():
        at = [
            (c - a) / (b - a) * (n - 1) if n > 1 else np.zeros(x.shape[1:])
            for c, (a, b), n in zip(p, lattice, field.shape[1:])
        ]
        for i in range(3):
            x[i] += ndimage.map_coordinates(field[i], at, order=1, mode="nearest")
    q = np.tensordot(np.array(e.matrix).reshape(3, 3), x, 1)
    return (q + np.array(e.offset).reshape(3, *[1] * (x.ndim - 1)))[::-1]


class _Reference:
    """The reference volume's side of every registration, read once: its
    sample band in f-voxel cubes, f the fewest that keep REG_SIDE a side."""

    def __init__(self, d: h5py.Dataset, z: tuple[int, int]):
        box = [(z[0], z[1] + 1), (0, d.shape[1]), (0, d.shape[2])]
        ext = [b - a for a, b in box]
        self.f = f = max(1, min(math.ceil(max(ext) / REG_SIDE), min(ext)))
        self.box = [(a, a + (b - a) // f * f) for a, b in box]
        self.v = _block(d, f, self.box)
        self.top = _top(self.v, "the reference's")
        n = self.v.shape
        self.points = tuple(min(LATTICE, k) for k in n)
        self.mesh = (1, *(min(MESH, max(1, k // 16)) for k in n[1:]))
        # Cube c (z, y, x) is voxel first + f c.
        self.first = np.array([a for a, _ in self.box]) + (f - 1) / 2
        self.lattice = tuple((float(a), float(a + f * (k - 1))) for a, k in zip(self.first, n))
        self.side = side = tuple(min(BLOCK, k) for k in n)
        w = np.ix_(*(np.hanning(k) for k in side))
        self.window = (w[0] * w[1] * w[2]).astype(np.float32)
        k = np.ix_(sfft.fftfreq(side[0]), sfft.fftfreq(side[1]), sfft.rfftfreq(side[2]))
        # Each of the two correlated carries half of it.
        self.low = np.exp(-sum(x * x for x in k) / (4 * LOWPASS**2)).astype(np.float32)
        full = self.v > LEVEL * self.top
        at = [
            s
            for s in itertools.product(*(range(0, a - m + 1, max(1, m // 2)) for a, m in zip(n, side)))
            if full[self._cut(s)].mean() > 0.15
        ]
        # A block under 16 cubes thick holds no shift to a fraction of one.
        at = at[:: -(-len(at) // BLOCKS)] if at and min(side) >= 16 else []
        # Every third is held out of the fit: what those still find is the residual.
        # Under 12, an object in particles apart or a thin band, leave under 4 to hold
        # out or under 8 to fit: none are cut, and the object's outline is the residual.
        blocks = [(s, _white(self.v[self._cut(s)], self.window, self.low)) for s in at] if len(at) >= 12 else []
        self.checks, self.blocks = blocks[1::3], [b for i, b in enumerate(blocks) if i % 3 != 1]
        self.quarters = [] if blocks else self._quarters()
        self.masks = [_mask(self.v[q], LEVEL * self.top, t) for q, t in self.quarters]

    def _quarters(self) -> list:
        """The y, x quarters of the object, each with its taper."""
        obj = np.argwhere(self.v > LEVEL * self.top)
        lo, hi = obj.min(0), obj.max(0) + 1
        cut = [[(lo[i], (lo[i] + hi[i]) // 2), ((lo[i] + hi[i]) // 2, hi[i])] for i in (1, 2)]
        quarters = [(slice(lo[0], hi[0]), slice(*y), slice(*x)) for y in cut[0] for x in cut[1]]
        # A quarter the object leaves almost empty has nothing to register.
        return [
            (q, _taper(self.v[q].shape))
            for q in quarters
            if min(self.v[q].shape) >= 2 and (self.v[q] > LEVEL * self.top).mean() >= 0.02
        ]

    def _cut(self, s: tuple) -> tuple:
        return tuple(slice(a, a + m) for a, m in zip(s, self.side))

    def _moved(self, blocks: list, seen: np.ndarray) -> np.ndarray:
        """The shift, (z, y, x) in voxels, each of `blocks`, the reference's,
        still finds of `seen`, a volume's cubes read through its transform."""
        return self.f * np.array(
            [_shift(w, _white(seen[self._cut(at)], self.window, self.low)) for at, w in blocks]
        ).reshape(-1, 3)

    def _stretch(self, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(S, s), (z, y, x) in voxels: one magnification, the same along
        every axis as the optics', with a small turn and a shift, that the
        blocks' shifts `k` fit by least squares, the blocks farthest from it
        left out; the reference's voxel o is like the volume read at S o + s."""
        c = self.first + self.f * (np.array([at for at, _ in self.blocks]) + (np.array(self.side) - 1) / 2)
        d = c - c.mean(0)
        # A block at d moved by a d + w x d + t: the columns are a, w and t.
        turn = np.cross(np.eye(3)[:, None], d)  # [i, block] = e_i x d
        X = np.concatenate([d[None], turn, np.broadcast_to(np.eye(3)[:, None], (3, *d.shape))]).transpose(1, 2, 0)
        ok = np.ones(len(c), bool)
        for _ in range(3):
            co = np.linalg.lstsq(X[ok].reshape(-1, 7), k[ok].ravel(), rcond=None)[0]
            r = np.linalg.norm(k - X @ co, axis=1)
            ok = r <= max(3 * np.median(r), 0.3)
        A = co[0] * np.eye(3) + np.cross(co[1:4], np.eye(3)).T
        return np.eye(3) + A, co[4:] - A @ c.mean(0)

    def _seen(self, e: Registered, field: np.ndarray, v: np.ndarray) -> np.ndarray:
        """`v`, a volume's cubes, read through `e`'s transform and `field`
        at the reference's cubes."""
        f = self.f
        p = np.meshgrid(*(a + f * np.arange(k) for a, k in zip(self.first, v.shape)), indexing="ij")
        at = [(c - a) / f for c, a in zip(_carried(e, self.lattice, field, p), self.first)]
        return ndimage.map_coordinates(v, at, order=3, mode="nearest")

    def register(self, d: h5py.Dataset, e: Registered, whose: str) -> tuple[Registered, np.ndarray]:
        """`e` with the transform that carries the reference's voxels onto
        `d`'s, and its field over the lattice: `_core.register_volume`'s, of
        cubes, in voxels, and on it the stretch its blocks' shifts fit,
        kept where the blocks held out of the fit, read through it, find less
        left. Its residual is the RMS of the shifts those still find; of an
        object that cuts into no blocks, of the shifts the object masks of
        the reference and of `d` read through the transform still find in the
        quarters of the object, None for under four."""
        f, v = self.f, _block(d, self.f, self.box)
        top = _top(v, whose)
        levels = (LEVEL * self.top, LEVEL * top)
        found, field = _core.register_volume(self.v, v, levels, self.mesh[::-1], self.points[::-1])
        found = json.loads(found)
        m, o = np.array(found["matrix"]).reshape(3, 3), self.first[::-1]
        field = field * np.float32(f)
        e = e.model_copy(
            update=dict(
                matrix=tuple(float(k) for k in m.ravel()),
                offset=tuple(float(k) for k in o - m @ o + f * np.array(found["offset"])),
                scale=found["scale"],
                turn_deg=found["turn_deg"],
                particles=found["particles"],
                bend_vox=float(np.sqrt((field**2).sum(0)).max()),
            )
        )
        seen = self._seen(e, field, v)
        if self.checks:
            left = self._moved(self.checks, seen)
            more = self._stretch(self._moved(self.blocks, seen))
            # Read at S o + s, the transform's matrix and offset take both in; the field's
            # part moves by under a voxel of a field that bends over many.
            S, s = more[0][::-1, ::-1], more[1][::-1]
            m, o = np.array(e.matrix).reshape(3, 3), np.array(e.offset)
            stretched = e.model_copy(
                update=dict(
                    matrix=tuple(float(k) for k in (m @ S).ravel()),
                    offset=tuple(float(k) for k in m @ s + o),
                    stretch=tuple(tuple(float(k) for k in row) for row in S),
                )
            )
            # Blocks of two phases that moved apart fit a map of neither: it leaves the
            # blocks it was not fitted to no less.
            after = self._moved(self.checks, self._seen(stretched, field, v))
            if np.sum(np.square(after)) < np.sum(np.square(left)):
                e, left = stretched, after
        else:
            left = [
                f * _shift(mask, _mask(seen[w], LEVEL * top, t)) for mask, (w, t) in zip(self.masks, self.quarters)
            ]
        mid = [np.array([(a + b) / 2]) for a, b in self.lattice]
        moved = (_carried(e, self.lattice, field, mid)[:, 0] - np.concatenate(mid))[::-1]
        res = None if len(left) < 4 else float(np.sqrt(np.mean(np.sum(np.square(left), 1))))
        by = None if res is None else "blocks" if self.checks else "outline"
        return e.model_copy(
            update=dict(shift_vox=tuple(float(k) for k in moved), residual_vox=res, residual_by=by)
        ), field

    def again(self, d: h5py.Dataset, e: Registered, whose: str) -> Registered:
        """`e` with the transform that carries the reference's voxels onto
        those of `d`, the same object measured again at the same energy: the
        shift the phases of the whole band find, then ROUNDS times the
        magnification, small turn and shift its blocks' still fit
        (`_stretch`). The two hold the same values, so nothing is matched by
        outlines and no field bends: what single particles moved by is left.
        Its residual is the RMS of the shifts the blocks held out of the fit
        still find; None of an object that cuts into none, which is only
        shifted."""
        f, v = self.f, _block(d, self.f, self.box)
        _top(v, whose)
        n = v.shape
        w, k = np.ix_(*(np.hanning(a) for a in n)), np.ix_(sfft.fftfreq(n[0]), sfft.fftfreq(n[1]), sfft.rfftfreq(n[2]))
        window = (w[0] * w[1] * w[2]).astype(np.float32)
        low = np.exp(-sum(x * x for x in k) / (4 * LOWPASS**2)).astype(np.float32)
        none = np.zeros((3, 1, 1, 1), np.float32)

        def through(e: Registered, S: np.ndarray, s: np.ndarray) -> Registered:
            """`e` read at S o + s, both (z, y, x)."""
            m, o = np.array(e.matrix).reshape(3, 3), np.array(e.offset)
            return e.model_copy(
                update=dict(matrix=tuple(float(a) for a in (m @ S[::-1, ::-1]).ravel()), offset=tuple(float(a) for a in m @ s[::-1] + o))
            )

        e = through(e, np.eye(3), f * _shift(_white(self.v, window, low), _white(v, window, low)))
        for _ in range(ROUNDS if self.blocks else 0):
            e = through(e, *self._stretch(self._moved(self.blocks, self._seen(e, none, v))))
        left = self._moved(self.checks, self._seen(e, none, v)) if self.checks else None
        m = np.array(e.matrix).reshape(3, 3)
        scale = float(np.cbrt(np.linalg.det(m)))
        mid = [np.array([(a + b) / 2]) for a, b in self.lattice]
        return e.model_copy(
            update=dict(
                scale=scale,
                turn_deg=float(np.degrees(np.arccos(np.clip((np.trace(m) / scale - 1) / 2, -1, 1)))),
                shift_vox=tuple(float(a) for a in (_carried(e, self.lattice, none, mid)[:, 0] - np.concatenate(mid))[::-1]),
                residual_vox=None if left is None else float(np.sqrt(np.mean(np.sum(np.square(left), 1)))),
                residual_by=None if left is None else "blocks",
            )
        )


def _refuse_mixed_light(project: Project, series: str, members: list[Scan]) -> list[str]:
    """Refused unless every scan of series `series` had the same light taken
    off (energy.light) or none did: a step on some energies alone moves their
    white lines against the others' by as much as it corrects. The scans it
    took as none had, their marks unknown (`scans.known_marks`)."""
    known = scans.known_marks(project, members)
    took = {t: None if m is None else m.light for t, m in known.items()}
    gone = [t for t, m in known.items() if m is None]
    for s in members:
        if took[s.tag] == "unreadable":
            raise Refused(f"scan {s.tag}'s file {s.h5} has a light mark no scan wrote: what was taken off its frames is unknown")
    if len(set(took.values())) > 1:
        stated = [t for t, m in known.items() if m is not None and m.stated]

        def told(t: str, v: tuple[float, float] | None) -> str:
            if t in gone:
                return "not recorded, its file gone"
            light = "none" if v is None else f"fraction {v[0]:g}, keep {v[1]:g}"
            return f"stated: {light}" if t in stated else light

        said = ", ".join(f"{t} ({told(t, v)})" for t, v in took.items())
        # energy.light needs the file a scan unrecorded or stated has gone.
        advice = ", stating that of a scan whose file is gone with energy.state_light" if gone or stated else ""
        raise Refused(f"series {series}'s scans differ in the light taken off them: {said}: take the same off every energy with energy.light{advice}")
    return gone


def _to_register(
    project: Project, series: str, finals: dict[str, str] | None
) -> tuple[list[Scan], Scan, dict[str, Path], tuple[int, int], list[str]]:
    """Series `series`' scans in energy order, the reference energy's one,
    their final volumes, `finals` (`scans.submitted_final`), the slices
    registered and the scans taken as having had no light taken off
    (`_refuse_mixed_light`); refused while one is missing or the volumes'
    shapes differ: at energy.register's submit and again at its run."""
    f = project.reload()
    members = sorted((s for s in f.scan if s.series == series), key=lambda s: s.energy_ev)
    if not members:
        raise Refused(f"no series {series}")
    gone = _refuse_mixed_light(project, series, members)
    if f.energy is None or f.energy.ref_ev is None:
        raise Refused("the reference energy is undecided: decide it with energy.reference")
    ref = next((s for s in members if s.energy_ev == f.energy.ref_ev), None)
    if ref is None:
        raise Refused(f"series {series} does not hold the reference energy {f.energy.ref_ev:g} eV")
    if finals is not None and set(finals) != {s.tag for s in members}:
        raise Refused(f"series {series} holds {', '.join(s.tag for s in members)} now, not the scans submitted: submit it again")
    vols = {s.tag: scans.submitted_final(project, s, None if finals is None else finals[s.tag]) for s in members}
    shapes = {}
    for s in members:
        with h5py.File(vols[s.tag], "r") as h:
            shapes[s.tag] = h["exchange/data"].shape
    shape = shapes[ref.tag]
    for s in members:
        if shapes[s.tag] != shape:
            raise Refused(f"scan {s.tag}'s final volume is {shapes[s.tag]}; the reference's is {shape}")
    return members, ref, vols, _band(project, ref, vols[ref.tag], shape[0]), gone


def _bind_register(p: RegisterParams, project: Project) -> RegisterParams:
    vols = _to_register(project, p.series, p.finals)[2]
    return p.model_copy(update={"finals": {t: str(v) for t, v in vols.items()}})


@op(
    "energy.register",
    cost="job",
    params=RegisterParams,
    result=RegisterResult,
    also_writes=lambda p, project: ([], [register_path(project, p.series)]),
    bind=_bind_register,
    xanes=True,
    reads=_register_reads,
    scans=(),
)
def register(ctx: Context, p: RegisterParams) -> RegisterResult:
    """Register every energy of series `series` to the reference energy in
    3D, final volume to final volume, over the reference group's sample band
    once decided, on sitk: a translation by correlation, then a turn and one
    magnification about the band's middle and a B-spline deformation of at
    most 6 patches along y and x, both from where the particles lie, each
    volume's connected pieces above 0.3 of its 99.5th percentile, paired
    between the two. Chemistry that varies across a particle changes how large
    it looks and leaves its middle in place, so values are not fitted. Under 8
    pairs fit the translation alone, `particles` 0; a patch holds 8 at least.
    Read through that, the shifts 32-cube blocks of the object still show
    against the reference's, by the phases of their values, fit `stretch`:
    the magnification an energy changes where the particles touch into one,
    the same along every axis, and a turn. Every third block is held out of
    that fit: it is kept only where those, read through it, show less.
    The volumes are read in cubes that keep 256 voxels a side.
    `scale`, `turn_deg` and `bend_vox`, the field's longest
    displacement, say what was found; `shift_vox` what the band's middle
    moves by. `residual_vox`, the RMS of the shifts the held-out blocks
    still find once read through the transform, checks it on what it was
    not fitted to, `residual_by` blocks; an object that cuts into under 12
    blocks, particles apart or a thin band, is fitted no `stretch` and
    checked by the shifts object masks still find in the quarters of the
    reference's object, `residual_by` outline: at most `residual_limit_vox` reads
    "registered", more "check"; with under four quarters as well the
    residual is unmeasured, and reads "unmeasured"."""
    members, ref, vols, z, gone = _to_register(ctx.project, p.series, p.finals)
    stamps = {t: _stamp(v) for t, v in vols.items()}
    with h5py.File(vols[ref.tag], "r") as h:
        reference = _Reference(h["exchange/data"], z)

    def one(s: Scan) -> tuple[Registered, np.ndarray]:
        e = Registered(
            tag=s.tag,
            energy_ev=s.energy_ev,
            volume=_relative(ctx, str(vols[s.tag])),
            stamp=stamps[s.tag],
            matrix=(1, 0, 0, 0, 1, 0, 0, 0, 1),
            offset=(0, 0, 0),
            scale=1,
            turn_deg=0,
            particles=0,
            bend_vox=0,
            shift_vox=(0, 0, 0),
            residual_vox=None,
            state="reference",
        )
        if s is ref:
            return e, np.zeros((3, *reference.points), np.float32)
        with h5py.File(vols[s.tag], "r") as h:
            e, field = reference.register(h["exchange/data"], e, f"scan {s.tag}'s")
        if e.residual_vox is None:
            state = "unmeasured"
        else:
            state = "registered" if e.residual_vox <= p.residual_limit_vox else "check"
        return e.model_copy(update=dict(state=state)), field

    with ThreadPoolExecutor(REGISTERING) as pool:
        jobs = [pool.submit(one, s) for s in members]
        try:
            for i, _ in enumerate(as_completed(jobs)):
                ctx.progress((i + 1) / len(members), f"{i + 1} of {len(members)} energies")
        except BaseException:
            # A cancel raises here: the energies still queued are not run.
            pool.shutdown(cancel_futures=True)
            raise
        out = [j.result() for j in jobs]
    r = RegisterResult(
        series=p.series,
        reference=ref.tag,
        z=z,
        lattice=reference.lattice,
        scans=[e for e, _ in out],
        light_taken_as_none=gone,
        artifacts=[str(register_path(ctx.project, p.series))],
    )
    save_h5(r.artifacts[0], r.model_dump(mode="json", exclude={"artifacts"}), field=np.stack([k for _, k in out]))
    return r


def _band(project: Project, ref: Scan, volume: Path, depth: int) -> tuple[int, int]:
    """The slices of reference scan `ref`'s final volume a series is
    registered in: its group's z band, or all `depth`."""
    g = scans.group_of(project, ref)
    if g is None or g.z_band is None:
        return 0, depth - 1
    prov = provenance(volume)
    return units.band_for(g.z_band, prov.get("bin", ref.bin), tilt_of(prov), depth)


def registration(project: Project, series: str) -> tuple[RegisterResult, set[str]] | None:
    """Series `series`' registration as `energy.register` last wrote it, and
    the tags in it it no longer holds for: all when the reference energy's
    scan changed or its group's z band reads other slices than were
    registered; one that left the series or changed energy, whose final
    volume is now another file, or whose volume was rewritten since. None
    while there is none; refused for a file that is not it (`series_meta`)."""
    got = series_meta(project, series, "register", RegisterResult)
    if got is None:
        return None
    r = got[0]
    f = project.data
    now = {s.tag: s for s in f.scan if s.series == series}
    ref_ev = None if f.energy is None else f.energy.ref_ev
    if next((t for t, s in now.items() if s.energy_ev == ref_ev), None) != r.reference:
        return r, {e.tag for e in r.scans}
    stale = set()
    try:
        vol = scans.final_of(project, now[r.reference])
        with h5py.File(vol, "r") as h:
            if tuple(_band(project, now[r.reference], vol, h["exchange/data"].shape[0])) != tuple(r.z):
                return r, {e.tag for e in r.scans}
    except Refused:  # no final volume, or a band it cannot be read in
        stale.add(r.reference)
    for e in r.scans:
        try:
            final = scans.final_of(project, now[e.tag]) if e.tag in now else None
        except Refused:
            final = None
        vol = project.work_dir / e.volume
        if final is None or now[e.tag].energy_ev != e.energy_ev or final != vol.resolve() or _stamp(vol) != e.stamp:
            stale.add(e.tag)
    return r, stale


STACK_ROWS = 32  # slices of an energy moved and written at a time
STACK_VOXELS = 1 << 21  # voxels of those slices whose coordinates in the energy's volume are held at once
HALO = 8  # voxels read past what a block reads for the spline: its prefilter's tail is below 3e-5 there
MARGIN = 24  # full-resolution voxels the stack keeps about the reference's object


class StackParams(OutputParams):
    series: Tag


class Stacked(BaseModel):
    tag: str
    energy_ev: float
    shift_vox: tuple[float, float, float]  # (x, y, z): what its registration moves the band's middle by


class StackResult(Result):
    series: str
    reference: str
    box: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]  # (z, y, x) [start, stop) of the reference's voxels
    registration: tuple[int, int]  # the registration file's mtime_ns and size as read
    scans: list[Stacked]  # in energy order


def _held(project: Project, series: str) -> tuple[RegisterResult, tuple[int, int]]:
    """Series `series`' registration and its file's stamp, while it holds for
    every scan of the series and reads registered for every energy but the
    reference; refused otherwise."""
    reg = registration(project, series)
    if reg is None:
        raise Refused(f"series {series} is not registered: register it with energy.register")
    r, stale = reg
    left = sorted(stale | ({s.tag for s in project.data.scan if s.series == series} - {e.tag for e in r.scans}))
    if left:
        raise Refused(f"series {series}'s registration does not hold for {', '.join(left)}: register it again")
    unmeasured = [e.tag for e in r.scans if e.state == "unmeasured"]
    if unmeasured:
        raise Refused(
            f"{', '.join(unmeasured)} of series {series} read unmeasured: the reference's object in slices "
            f"{r.z[0]}-{r.z[1]} cuts into under 12 blocks and 4 quarters, so nothing checked their registration"
        )
    check = [e.tag for e in r.scans if e.state == "check"]
    if check:
        raise Refused(
            f"{', '.join(check)} of series {series} read check: register again with a larger residual_limit_vox"
        )
    return r, _stamp(register_path(project, series))


def stack_keys(energies_ev: list[float], whose: str) -> list[str]:
    """Each energy's name under a stack's `reconstructions`, to 0.01 eV;
    refused where two of `whose` energies take one name."""
    keys = [f"{e:.2f}" for e in energies_ev]
    for k in keys:
        if keys.count(k) > 1:
            twice = ", ".join(repr(float(e)) for e, n in zip(energies_ev, keys) if n == k)
            raise Refused(f"{whose} holds {twice} eV: a stack names its energies to 0.01 eV, and these are one, {k}")
    return keys


def stack_path(project: Project, series: str) -> Path:
    """Where energy.stack leaves series `series`' stack: its one place,
    where the ops after it read it."""
    return series_file(project, series, "stack")


def _bind_stack(p: StackParams, project: Project) -> StackParams:
    r, _ = _held(project, p.series)
    stack_keys([e.energy_ev for e in r.scans], f"series {p.series}")
    return p


def _stack_reads(p: StackParams, project: Project) -> list[str]:
    """Series `series`' registration and the final volumes it names."""
    reg = register_path(project, p.series)
    return [*map(str, registered_volumes(project, p.series).values()), str(reg)]


@op(
    "energy.stack",
    cost="job",
    params=StackParams,
    result=StackResult,
    also_writes=lambda p, project: ([], [stack_path(project, p.series)]),
    bind=_bind_stack,
    xanes=True,
    reads=_stack_reads,
    scans=(),
)
def stack(ctx: Context, p: StackParams) -> StackResult:
    """Every energy of series `series` read at where its registration
    carries the reference's voxels (translation, turn, magnification and
    deformation at once), by one cubic spline, and written as
    reconstructions/<energy eV> beside `energies` (the xanes_tools layout):
    what chem.fit reads. It keeps the reference's object in the registered
    band and 24 full-resolution voxels about it, and only voxels every
    energy's volume holds. Refused while the registration is missing, does
    not hold for a scan of the series, or reads check or unmeasured for one."""
    f = ctx.project.reload()
    r, stamp = _held(ctx.project, p.series)
    keys = stack_keys([e.energy_ev for e in r.scans], f"series {p.series}")
    reg = register_path(ctx.project, p.series)
    fields = load_h5(reg)[1]["field"]
    vol = ctx.project.work_dir / next(e.volume for e in r.scans if e.tag == r.reference)
    with h5py.File(vol, "r") as h:
        n = h["exchange/data"].shape
        band = [(r.z[0], r.z[1] + 1), (0, n[1]), (0, n[2])]
        lo, hi = _object(h["exchange/data"], band, "the reference's")
    m = round(MARGIN / provenance(vol).get("bin", f.find_scan(r.reference).bin))
    box = [(int(max(a, u - m)), int(min(b, v + m))) for (a, b), u, v in zip(band, lo, hi)]
    # A voxel o of the stack reads o + u of an energy's volume: u is the
    # transform's part without the field, widest at the box's corners, and
    # the field's, widest at a point of its lattice.
    corners = np.array(list(np.ndindex(2, 2, 2))).T
    at = [np.array(k)[c].astype(float) - c for k, c in zip(box, corners)]
    none = np.zeros((3, 1, 1, 1), np.float32)
    us = []
    for e, field in zip(r.scans, fields):
        u = _carried(e, r.lattice, none, at) - at
        bent = np.tensordot(np.array(e.matrix).reshape(3, 3), field.astype(float), 1)[::-1].reshape(3, -1)
        us.append((u.min(1) + bent.min(1), u.max(1) + bent.max(1)))
    least, most = np.min([u for u, _ in us], 0), np.max([u for _, u in us], 0)
    box = [(int(max(a, np.ceil(-i))), int(min(b, k - np.ceil(j)))) for (a, b), i, j, k in zip(box, least, most, n)]
    if any(b <= a for a, b in box):
        raise Refused(f"series {p.series}'s registration leaves no voxel of the reference's object in every volume")
    shape = tuple(b - a for a, b in box)
    path = stack_path(ctx.project, p.series)
    with written(path) as part, h5py.File(part, "w") as out:
        g = out.create_group("reconstructions")
        for i, (e, field) in enumerate(zip(r.scans, fields)):
            ds = g.create_dataset(keys[i], shape, np.float32, compression="lzf", chunks=True)
            with h5py.File(ctx.project.work_dir / e.volume, "r") as h:
                d = h["exchange/data"]
                for a in range(0, shape[0], STACK_ROWS):
                    b = min(shape[0], a + STACK_ROWS)
                    rows = [(box[0][0] + a, box[0][0] + b), *box[1:]]
                    ds[a:b] = _block(d, 1, rows) if e.tag == r.reference else _resampled(e, r.lattice, field, d, rows)
                    ctx.progress((i * shape[0] + b) / (len(r.scans) * shape[0]), f"{e.tag} at {e.energy_ev:g} eV")
        out["energies"] = np.array([e.energy_ev for e in r.scans])
        res = StackResult(
            series=p.series,
            reference=r.reference,
            box=tuple(box),
            registration=stamp,
            scans=[Stacked(tag=e.tag, energy_ev=e.energy_ev, shift_vox=e.shift_vox) for e in r.scans],
            artifacts=[str(path)],
        )
        out.attrs["meta"] = json.dumps(res.model_dump(mode="json", exclude={"artifacts"}))
    return res


def _resampled(e: Registered, lattice, field: np.ndarray, d: h5py.Dataset, rows: list[tuple[int, int]]) -> np.ndarray:
    """Energy `e`'s volume `d` at the reference's voxels `rows`."""
    return read_at(d, rows, lambda p: _carried(e, lattice, field, p))


def slabs_of(rows: list[tuple[int, int]]) -> Iterator[tuple[slice, list[np.ndarray]]]:
    """The voxels `rows`, (z, y, x) [start, stop), STACK_VOXELS at a time:
    each slab's slices of them and its voxels' (z, y, x) arrays."""
    grid = [np.arange(*k) for k in rows]
    per = max(1, STACK_VOXELS // (len(grid[1]) * len(grid[2])))
    for i in range(0, len(grid[0]), per):
        yield slice(i, i + per), np.meshgrid(grid[0][i : i + per], *grid[1:], indexing="ij")


def read_at(d: h5py.Dataset, rows: list[tuple[int, int]], carry: Callable[[list[np.ndarray]], np.ndarray]) -> np.ndarray:
    """Volume `d` where `carry` puts the voxels `rows`, (z, y, x)
    [start, stop), by one cubic spline over what they reach and HALO more.
    Their coordinates are made STACK_VOXELS at a time, once for the reach
    and again to read at: each voxel reads as it does with all of them at once."""

    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for _, p in slabs_of(rows):
        q = carry(p).reshape(3, -1)
        lo, hi = np.minimum(lo, q.min(1)), np.maximum(hi, q.max(1))
    read = [(int(np.floor(a)) - HALO, int(np.ceil(b)) + HALO + 1) for a, b in zip(lo, hi)]
    # map_coordinates' own prefilter, which pads by 12 as the nearest and adds 12 to the coordinates.
    coeffs = ndimage.spline_filter(np.pad(_block(d, 1, read), 12, mode="edge"), 3, output=np.float64, mode="nearest")
    out = np.empty([b - a for a, b in rows], np.float32)
    for s, p in slabs_of(rows):
        q = carry(p)
        q -= np.array([k for k, _ in read]).reshape(3, 1, 1, 1)
        q += 12
        out[s] = ndimage.map_coordinates(coeffs, q, np.float32, order=3, mode="nearest", prefilter=False)
    return out


def stacked(project: Project, series: str) -> tuple[StackResult, Path]:
    """Series `series`' stack as `energy.stack` last wrote it, and its path;
    refused while there is none, the file there is not it (`series_meta`),
    the registration does not hold, or the stack was written from another
    registration file."""
    none = f"series {series} has no stack: stack it with energy.stack"
    if not stack_path(project, series).is_file():
        raise Refused(none)
    _, stamp = _held(project, series)  # before the stack is read: its refusal is said, an OSError not
    got = series_meta(project, series, "stack", StackResult)
    if got is None:
        raise Refused(none)
    s, path = got
    if s.registration != stamp:
        raise Refused(f"series {series}'s stack is of an earlier registration: stack it again with energy.stack")
    return s, path
