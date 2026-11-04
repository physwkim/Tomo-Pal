"""Decisions, each with its evidence: a mount group's center and sample band,
the project's tilt and roll."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from lamino_pal import Refused
from lamino_pal.dispatch import Context
from lamino_pal.ops.registry import Params, Result, op
from lamino_pal.project import Decision, GeometryDecision, Method, ProjectFile, ZBand, is_under


class DecideParams(Params):
    group: str
    field: Literal["center_px", "z_band"]
    value: float | ZBand  # center_px full resolution; z_band rows of the volume it was read from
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
    return out, "agent" if ctx.caller == "mcp" else "user"


@op("group.decide", cost="instant", params=DecideParams, result=DecideResult)
def decide(ctx: Context, p: DecideParams) -> DecideResult:
    """Set mount group `group`'s center_px or z_band and record the decision
    with its evidence: the images or artifacts it was read from, under the
    work directory, and how it was read: `method` rings, sweep, eye or focus.
    A decision made over MCP is recorded as the agent's, for a person to
    confirm. The tilt and roll are the project's: `geometry.decide`."""
    if (p.field == "z_band") != isinstance(p.value, ZBand):
        raise Refused(f"{p.field} takes {'a z band' if p.field == 'z_band' else 'a number'}")
    evidence, by = _recorded(ctx, p.evidence)
    previous = None

    def mutate(f: ProjectFile) -> None:
        nonlocal previous
        g = next((g for g in f.group if g.name == p.group), None)
        if g is None:
            raise Refused(f"no group {p.group}")
        previous = getattr(g, p.field)
        setattr(g, p.field, p.value)
        g.decisions.append(Decision(field=p.field, value=p.value, by=by, evidence=evidence, method=p.method, note=p.note))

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
