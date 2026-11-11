"""Energy series (XANES): one sample's scans at every energy across an
absorption edge, and the reference energy among them."""

from __future__ import annotations

import h5py
from pydantic import Field

from lamino_pal import Refused, scans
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
