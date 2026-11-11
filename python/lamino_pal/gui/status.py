"""A group's progress, computed from the project each time it is shown."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from lamino_pal import LaminoPalError, dispatch
from lamino_pal.ops.registry import REGISTRY
from lamino_pal.project import TILTED, Decision, Geometry, Group, Project

FIELDS = ("center_px", "z_band")


def latest(owner: Group | Geometry, field: str) -> Decision | None:
    return next((d for d in reversed(owner.decisions) if d.field == field), None)


def source(owner: Group | Geometry, field: str) -> str | None:
    """How `field` of a group or of the project's geometry was decided: None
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


def unconfirmed(owner: Group | Geometry) -> list[Decision]:
    """The agent's decisions that still stand."""
    fields = dict.fromkeys(d.field for d in owner.decisions)
    return [d for f in fields if source(owner, f) == "agent" for d in [latest(owner, f)]]


def finals(project: Project, group: Group) -> tuple[int, int]:
    """How many of the group's scans have their final volume, of how many: a
    scan `recon.run` refuses to name one for has none."""
    tags = [s.tag for s in project.data.scan if s.group == group.name]
    done = 0
    for t in tags:
        try:
            p = dispatch.resolve(REGISTRY["recon.run"], {"tag": t}, project)
        except (LaminoPalError, ValidationError):
            continue
        done += Path(p.out).exists()
    return done, len(tags)


@dataclass(frozen=True)
class GroupStatus:
    center: str | None
    tilt: str | None
    roll: str | None
    z_band: str | None
    finals: tuple[int, int]
    next_tab: str


def status(project: Project, group: Group | None) -> GroupStatus:
    if group is None:
        return GroupStatus(None, None, None, None, (0, 0), "Data")
    s = {f: source(group, f) for f in FIELDS}
    geo = project.data.geometry
    tilt = source(geo, "tilt_deg")
    n, m = finals(project, group)
    if m == 0:
        nxt = "Data"
    elif s["center_px"] is None or (tilt is None and geo.kind in TILTED):
        nxt = "Align"
    elif s["z_band"] is None:
        # The band is read off a volume at the decided geometry.
        nxt = "Volume" if n else "Batch"
    elif n < m:
        nxt = "Batch"
    else:
        nxt = "Export"
    return GroupStatus(s["center_px"], tilt, source(geo, "roll_deg"), s["z_band"], (n, m), nxt)
