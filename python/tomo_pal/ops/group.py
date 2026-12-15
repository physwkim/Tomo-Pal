"""Decisions, each with its evidence: a scan's center, a mount group's
sample band, the project's tilt and roll."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from tomo_pal import Refused
from tomo_pal.dispatch import AGENTS, Context
from tomo_pal.ops.registry import Params, Result, op
from tomo_pal.project import CenterDecision, Decision, GeometryDecision, Method, ProjectFile, ZBand, is_under


class ZBandValue(ZBand):
    # Said, not left out: stored, a parallel-beam band has no tilt (TOML has no null).
    tilt_deg: float | None


class DecideParams(Params):
    group: str
    field: Literal["z_band"]
    value: ZBandValue  # rows of the volume it was read from
    evidence: list[str] = Field(min_length=1)  # files under the work directory
    method: Method | None = None
    note: str = ""


class DecideResult(Result):
    previous: float | ZBand | None
    by: Literal["user", "agent"]


def _recorded(ctx: Context, evidence: list[str]) -> tuple[list[str], Literal["user", "agent"]]:
    """The evidence as work-directory paths, and who decides."""
    wd = ctx.project.work_dir
    out = []
    for e in evidence:
        path = (wd / e).resolve()
        if not is_under(path, wd) or not path.exists():
            raise Refused(f"evidence {e}: no such file under the work directory {wd}")
        out.append(path.relative_to(wd.resolve()).as_posix())
    return out, "agent" if ctx.caller in AGENTS else "user"


@op("group.decide", cost="instant", params=DecideParams, result=DecideResult)
def decide(ctx: Context, p: DecideParams) -> DecideResult:
    """Set mount group `group`'s z_band and record the decision with its
    evidence: the images or artifacts it was read from, under the work
    directory, and how it was read: `method` eye or focus. `value`'s tilt_deg
    is that volume's, null in parallel beam: it is not left out. A decision
    made over MCP is recorded as the agent's, for a person to confirm. A
    center is a scan's: `scan.decide`; the tilt and roll are the project's:
    `geometry.decide`."""
    evidence, by = _recorded(ctx, p.evidence)
    band = ZBand(**p.value.model_dump())
    previous = None

    def mutate(f: ProjectFile) -> None:
        nonlocal previous
        g = next((g for g in f.group if g.name == p.group), None)
        if g is None:
            raise Refused(f"no group {p.group}")
        previous = g.z_band
        g.z_band = band
        g.decisions.append(Decision(field=p.field, value=band, by=by, evidence=evidence, method=p.method, note=p.note))

    ctx.project.commit(mutate)
    return DecideResult(previous=previous, by=by)


class CenterParams(Params):
    tag: str
    field: Literal["center_px"]
    value: float  # full resolution
    evidence: list[str] = Field(min_length=1)  # files under the work directory
    method: Method | None = None
    note: str = ""


@op("scan.decide", cost="instant", params=CenterParams, result=DecideResult)
def scan_decide(ctx: Context, p: CenterParams) -> DecideResult:
    """Set scan `tag`'s center_px, read off its own frames, and record the
    decision as `group.decide` does: `method` rings, vo, pc, halves, sweep,
    eye, focus or curve. Every scan has its own, the energies of a series
    too: one mount's scans do not share a center."""
    evidence, by = _recorded(ctx, p.evidence)
    previous = None

    def mutate(f: ProjectFile) -> None:
        nonlocal previous
        s = f.find_scan(p.tag)
        if s is None:
            raise Refused(f"no scan {p.tag}")
        previous = s.center_px
        s.center_px = p.value
        s.decisions.append(
            CenterDecision(field=p.field, value=p.value, by=by, evidence=evidence, method=p.method, note=p.note)
        )

    ctx.project.commit(mutate)
    return DecideResult(previous=previous, by=by)


class GeometryParams(Params):
    field: Literal["tilt_deg", "roll_deg"]
    value: float
    evidence: list[str] = Field(min_length=1)  # files under the work directory
    method: Method | None = None
    note: str = ""


@op("geometry.decide", cost="instant", params=GeometryParams, result=DecideResult)
def geometry_decide(ctx: Context, p: GeometryParams) -> DecideResult:
    """Set the project's tilt_deg (the stage's) or roll_deg (the detector's,
    `align.roll_apply`'s default roll), one for every mount group, and record
    the decision as `group.decide` does."""
    evidence, by = _recorded(ctx, p.evidence)
    previous = None

    def mutate(f: ProjectFile) -> None:
        nonlocal previous
        previous = getattr(f.geometry, p.field)
        setattr(f.geometry, p.field, p.value)
        f.geometry.decisions.append(
            GeometryDecision(field=p.field, value=p.value, by=by, evidence=evidence, method=p.method, note=p.note)
        )

    ctx.project.commit(mutate)
    return DecideResult(previous=previous, by=by)
