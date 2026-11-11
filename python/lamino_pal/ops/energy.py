"""Energy series (XANES): one sample's scans at every energy across an
absorption edge, and the reference energy among them."""

from __future__ import annotations

import h5py
from pydantic import Field

from lamino_pal import Refused, _core, scans
from lamino_pal.dispatch import Context
from lamino_pal.ops.registry import Params, Result, op
from lamino_pal.project import ProjectFile, Tag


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
    optical_axis_px: tuple[float, float] | None  # full-resolution detector (x, y); None: unstated


class OpticsResult(Result):
    previous_magnification: float | None
    previous_optical_axis_px: tuple[float, float] | None


@op("energy.optics", cost="instant", params=OpticsParams, result=OpticsResult, xanes=True)
def optics(ctx: Context, p: OpticsParams) -> OpticsResult:
    """State the zone plate's nominal `magnification`, a series' at its
    lowest energy, and `optical_axis_px`, where its optical axis meets the
    detector in full-resolution (x, y): the focal length grows with energy,
    so each energy is scaled about that point to the reference's
    magnification. None leaves either unstated."""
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
