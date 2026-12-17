"""The project's workflow: its geometry, tomo or lamino, and whether its scans
form energy series (XANES). The GUI's tabs and Align sections follow it.
Also the GPUs its GPU ops and jobs may take."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from tomo_pal.dispatch import Context
from tomo_pal.ops.registry import Params, Result, op
from tomo_pal.project import Energy, Kind, ProjectFile


class WorkflowParams(Params):
    kind: Kind
    xanes: bool


class WorkflowResult(Result):
    previous_kind: Kind
    previous_xanes: bool


@op("project.workflow", cost="instant", params=WorkflowParams, result=WorkflowResult)
def workflow(ctx: Context, p: WorkflowParams) -> WorkflowResult:
    """Set the project's geometry `kind` and whether it is XANES. Going to
    tomo clears the tilt; its decisions stay as the record. Leaving XANES is
    invalid while a scan is in an energy series."""
    previous: tuple[Kind, bool] = ("lamino", False)

    def mutate(f: ProjectFile) -> None:
        nonlocal previous
        previous = (f.geometry.kind, f.energy is not None)
        if p.kind == "tomo":
            f.geometry.tilt_deg = None
        f.geometry.kind = p.kind
        if p.xanes != (f.energy is not None):
            f.energy = Energy() if p.xanes else None

    ctx.project.commit(mutate)
    return WorkflowResult(previous_kind=previous[0], previous_xanes=previous[1])


class GpusParams(Params):
    # As nvidia-smi numbers the machine's cards; None: every one.
    cards: Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1)] | None


class GpusResult(Result):
    previous: list[int] | None


@op("project.gpus", cost="instant", params=GpusParams, result=GpusResult)
def set_gpus(ctx: Context, p: GpusParams) -> GpusResult:
    """Set the GPUs the project's GPU ops and jobs may take ([gpu] cards):
    `cards`, else every one. A GPU op takes the first of them free when it
    starts; a job queued keeps the GPUs it was submitted for."""
    previous: list[int] | None = None

    def mutate(f: ProjectFile) -> None:
        nonlocal previous
        previous = f.gpu.cards
        f.gpu.cards = None if p.cards is None else sorted(set(p.cards))

    ctx.project.commit(mutate)
    return GpusResult(previous=previous)
