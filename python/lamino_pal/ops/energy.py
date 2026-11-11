"""Energy series (XANES): one sample's scans at every energy across an
absorption edge, and the reference energy among them."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from pydantic import Field

from lamino_pal import Refused, _core, scans, units
from lamino_pal.artifacts import written
from lamino_pal.dispatch import Context, refuse_scan_file
from lamino_pal.ops.curve import _apply_out, _moved_from, _refuse_corrected, _shifts, _write_moved
from lamino_pal.ops.registry import OptInPath, OptOutPath, OutputParams, Params, Result, op
from lamino_pal.ops.scan import _import_lock, _put, _relative
from lamino_pal.project import Project, ProjectFile, Scan, Tag


class SeriesParams(Params):
    tags: list[str] = Field(min_length=1)
    series: Tag | None  # None takes the scans out of their series
    energies_ev: list[float] | None = None  # one per tag; default: each scan file's


class SeriesResult(Result):
    energies_ev: list[float] | None  # the scans', in `tags` order


def _recorded(ctx: Context, tags: list[str]) -> list[float]:
    """Each scan's energy as its import recorded it in the file's /lamino_pal:
    a step scan's E0 setpoint, a fly scan's readback."""
    out, missing = [], []
    for t in tags:
        _, path = scans.find(ctx.project, t)
        with h5py.File(path, "r") as f:
            ev = f["lamino_pal"].attrs.get("energy_ev") if "lamino_pal" in f else None
        if ev is None:
            missing.append(t)
        else:
            out.append(float(ev))
    if missing:
        raise Refused(f"scans {missing} have no energy_ev in their file's /lamino_pal: pass energies_ev")
    return out


@op("energy.series", cost="instant", params=SeriesParams, result=SeriesResult, xanes=True)
def series(ctx: Context, p: SeriesParams) -> SeriesResult:
    """Put the scans `tags` in energy series `series`, each at its
    `energies_ev`, by default the energy its import recorded: a step scan's
    E0 setpoint, a fly scan's readback. A series holds each energy once.
    `series` None takes the scans out of theirs."""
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

    def mutate(f: ProjectFile) -> None:
        missing = [t for t in p.tags if f.find_scan(t) is None]
        if missing:
            raise Refused(f"no scan {missing}")
        for i, t in enumerate(p.tags):
            s = f.find_scan(t)
            s.series, s.energy_ev = p.series, None if energies is None else energies[i]

    ctx.project.commit(mutate)
    return SeriesResult(energies_ev=energies)


class ReferenceParams(Params):
    ref_ev: float | None  # None: undecided


class ReferenceResult(Result):
    previous_ev: float | None


@op("energy.reference", cost="instant", params=ReferenceParams, result=ReferenceResult, xanes=True)
def reference(ctx: Context, p: ReferenceParams) -> ReferenceResult:
    """Make `ref_ev`, an energy a series holds, the reference energy: where
    the center and sample band are decided, and what every other energy is
    registered to. None leaves it undecided."""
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
    curve: OptInPath = None  # an `align.curve_measure` of the original frames: each moved too, its axis to the center
    roll_deg: float | None = None  # default: the project's decided roll, else 0
    out: OptOutPath = None  # default h5/<new_tag>_bin<bin>.h5


class ApplyResult(Result):
    tag: str
    h5: str
    shape: tuple[int, int, int]
    source: str  # the scan whose original frames were read
    scale: float
    roll_deg: float
    shift_px: float  # full-resolution columns: what put the curve's axis on the group's center; 0 without a curve


def _bind_roll(p: ApplyParams, project: Project) -> ApplyParams:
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


@op(
    "energy.apply",
    cost="job",
    params=ApplyParams,
    result=ApplyResult,
    default_out=_apply_out,
    bind=_bind_roll,
    writes_scan="new_tag",
    xanes=True,
)
def apply(ctx: Context, p: ApplyParams) -> ApplyResult:
    """Write series scan `tag`'s energy at the reference energy's
    magnification as new scan `new_tag`, which takes `tag`'s place in the
    series. The original frames, `tag`'s or those it was moved from, are
    resampled once: output o reads M (c + s (o + e - c) + d - m) + m, with s
    the energy's scale, c the optical axis, M the roll `roll_deg` about the
    frame middle m as `align.curve_apply` turns frames. With `curve`, d is
    each frame's shift and e puts the curve's axis, scaled, on the group's
    center; without, both are 0 and the axis stays where the reference's is."""
    f = ctx.project.reload()
    scan, path = scans.find(ctx.project, p.tag)
    s = _scale(f, scan)
    source = _moved_from(path) or p.tag
    if p.new_tag == source:
        raise Refused(f"new_tag: scan {source} keeps the original frames; name the moved ones")
    orig, opath = scans.find(ctx.project, source)
    _refuse_corrected(opath, source)
    with h5py.File(opath, "r") as h:
        n, rows, cols = h["exchange/data"].shape
    mid = np.array([(rows - 1) / 2, (cols - 1) / 2])
    th = np.deg2rad(p.roll_deg)
    M = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    xy = f.energy.optical_axis_px
    axis = mid if xy is None else np.array([units.center_for_scan(orig, xy[1]), units.center_for_scan(orig, xy[0])])
    c = (axis - mid) @ M + mid  # the optical axis in the turned frame
    d, ex = np.zeros((n, 2)), 0.0
    if p.curve is not None:
        meta, dy, dx = _shifts(orig, opath, p.curve)
        g = scans.group_of(ctx.project, scan)
        if g is None or g.center_px is None:
            raise Refused(f"scan {p.tag}'s group has no center for the curve's axis: decide it at the reference energy")
        d = np.stack([dy, dx], 1)
        c_e, c_ref = units.center_for_scan(orig, meta["next_center_px"]), units.center_for_scan(orig, g.center_px)
        ex = c[1] + (c_e - c[1]) / s - c_ref
    a = s * M
    t = ((1 - s) * c + s * np.array([0.0, ex]) + d - mid) @ M.T + mid
    out = Path(p.out)
    with _import_lock(ctx, p.new_tag):
        # Rechecked under the lock; the dispatcher checked the tag before it.
        if ctx.project.reload().find_scan(p.new_tag) and not p.overwrite:
            raise Refused(f"scan {p.new_tag} exists; pass overwrite to replace it")
        refuse_scan_file(ctx.project, "out", out, p.new_tag)
        mark = {
            "source": source,
            "curve": None if p.curve is None else _relative(ctx, p.curve),
            "roll_deg": p.roll_deg,
            "energy_ev": scan.energy_ev,
            "scale": s,
            "optical_axis_px": xy,
            "shift_px": ex * orig.bin,
        }
        with written(out) as part:
            shape = _write_moved(
                opath,
                part,
                lambda fr, i, j: _core.warp_frames(fr, np.repeat(a[None], j - i, 0), t[i:j]),
                mark,
                lambda e, n: ctx.progress(e / n, f"{e}/{n} frames"),
            )
        h5 = _relative(ctx, p.out)
        entry = Scan(
            tag=p.new_tag,
            kind=orig.kind,
            raw=orig.raw,
            h5=h5,
            bin=orig.bin,
            group=scan.group,
            series=scan.series,
            energy_ev=scan.energy_ev,
        )

        def mutate(f: ProjectFile) -> None:
            # Rechecked under the lock: the series could have changed while the frames were written.
            cur = f.find_scan(p.tag)
            if cur is None or (cur.series, cur.energy_ev) != (scan.series, scan.energy_ev):
                raise Refused(f"scan {p.tag} left series {scan.series} at {scan.energy_ev:g} eV while it was moved")
            old = f.find_scan(p.new_tag)
            if old is not None and old is not cur and old.series is not None:
                raise Refused(f"new_tag: scan {p.new_tag} is series {old.series}'s at {old.energy_ev:g} eV")
            cur.series = cur.energy_ev = None
            _put(f, entry, p.overwrite)

        ctx.project.commit(mutate)
    return ApplyResult(
        tag=p.new_tag,
        h5=h5,
        shape=shape,
        source=source,
        scale=s,
        roll_deg=p.roll_deg,
        shift_px=ex * orig.bin,
        artifacts=[p.out],
    )
