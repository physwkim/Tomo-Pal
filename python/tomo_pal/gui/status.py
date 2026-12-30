"""A group's progress, computed from the project each time it is shown."""

from __future__ import annotations

from dataclasses import dataclass

from tomo_pal import Refused
from tomo_pal.ops.chem import fit_holds, fits
from tomo_pal.ops.energy import registration
from tomo_pal.ops.source import repeat_path
from tomo_pal.project import TILTED, Decision, Geometry, Group, Project, Scan
from tomo_pal.scans import final_of


def latest(owner: Group | Geometry | Scan, field: str) -> Decision | None:
    return next((d for d in reversed(owner.decisions) if d.field == field), None)


def source(owner: Group | Geometry | Scan, field: str) -> str | None:
    """How `field` of a scan, a group or the project's geometry was decided: None
    while it is not, "file" when no decision records its value, "agent" for an
    agent's still to be confirmed, else its method or "user"."""
    value = getattr(owner, field)
    if value is None:
        return None
    d = latest(owner, field)
    if d is None or d.value != value:
        return "file"
    if d.by == "agent":
        return "agent"
    return d.method or "user"


def unconfirmed(owner: Group | Geometry | Scan) -> list[Decision]:
    """The agent's decisions that still stand."""
    fields = dict.fromkeys(d.field for d in owner.decisions)
    return [d for f in fields if source(owner, f) == "agent" for d in [latest(owner, f)]]


def finals(project: Project, group: Group) -> tuple[int, int]:
    """How many of the group's scans have their final volume, of how many."""
    members = [s for s in project.data.scan if s.group == group.name]
    done = 0
    for s in members:
        try:
            final_of(project, s)
        except Refused:
            continue
        done += 1
    return done, len(members)


def _series(project: Project, group: Group) -> set[str]:
    """The energy series of the group's scans, but those placed on another of
    them as a repeat (chem.place), which is neither registered nor fitted.
    One that others are placed on is a first run however it was placed
    itself: two placed each on the other are both asked for."""
    names = {s.series for s in project.data.scan if s.group == group.name and s.series is not None}
    placed = {(s, t) for s in names for t in names - {s} if repeat_path(project, s, t).is_file()}
    return {t for t in names if not any(r == t for _, r in placed) or any(s == t for s, _ in placed)}


def registered(project: Project, group: Group) -> bool:
    """Whether every energy series of the group's scans (`_series`) is
    registered whole, and its registration still holds."""
    scans = project.data.scan
    for series in _series(project, group):
        try:
            reg = registration(project, series)
        except (Refused, OSError, KeyError, ValueError):  # one that does not read, or is not the series', is none
            reg = None
        held = set() if reg is None else {e.tag for e in reg[0].scans} - reg[1]
        if {s.tag for s in scans if s.series == series} - held:
            return False
    return True


def fitted(project: Project, group: Group) -> bool:
    """Whether every energy series of the group's scans (`_series`) has a
    fit of its stack as that stands."""
    series = _series(project, group)
    try:
        return all(any(fit_holds(project, f) for f in fits(project, s)) for s in series)
    except (OSError, KeyError, ValueError):  # a fit that does not read holds for none
        return False


@dataclass(frozen=True)
class GroupStatus:
    centers: tuple[int, int]  # how many of the group's scans have their center, of how many
    tilt: str | None
    roll: str | None
    z_band: str | None
    finals: tuple[int, int]
    next_tab: str
    next_why: str  # what is to be done there


def status(project: Project, group: Group | None) -> GroupStatus:
    if group is None:
        return GroupStatus((0, 0), None, None, None, (0, 0), "Data", "pick or make a group")
    z_band = source(group, "z_band")
    mine = [s for s in project.data.scan if s.group == group.name]
    without = [s.tag for s in mine if s.center_px is None]
    geo = project.data.geometry
    tilt = source(geo, "tilt_deg")
    n, m = finals(project, group)
    energy = project.data.energy
    serial = any(s.series is not None for s in mine)
    more = f" and {len(without) - 1} more" if len(without) > 1 else ""
    unset = [(f"scan {without[0]}'s center{more}" if without else "", bool(without)), ("tilt", tilt is None and geo.kind in TILTED)]
    undecided = [w for w, none in unset if none]
    if m == 0:
        nxt = "Data", "assign scans"
    elif energy is not None and not serial:
        nxt = "Data", "put the scans in an energy series"
    elif energy is not None and energy.ref_ev is None:
        # The sample band is decided at it.
        nxt = "Energy", "pick the reference energy"
    elif undecided:
        nxt = "Align", "decide " + " and ".join(undecided)
    elif z_band is None:
        # The band is read off a volume at the decided geometry.
        nxt = ("Volume", "read the z band") if n else ("Batch", "reconstruct a volume")
    elif n < m:
        nxt = "Batch", "reconstruct the finals"
    elif energy is not None and not registered(project, group):
        again = geo.kind in TILTED and len({s.series for s in mine if s.series is not None}) > 1
        nxt = "Energy", "register the energies to the reference" + (", or place a run measured again on the first (chem.place)" if again else "")
    elif energy is not None and not fitted(project, group):
        nxt = "Chemistry", "fit the spectra"
    else:
        nxt = "Export", "export the finals"
    return GroupStatus((len(mine) - len(without), len(mine)), tilt, source(geo, "roll_deg"), z_band, (n, m), *nxt)
