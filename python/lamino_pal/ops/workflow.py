"""The project's workflow: its geometry, tomo or lamino, and whether its scans
form energy series (XANES). The GUI's tabs and Align sections follow it."""

from __future__ import annotations

from typing import Literal

from lamino_pal.dispatch import Context
from lamino_pal.ops.registry import Params, Result, op
from lamino_pal.project import Energy, ProjectFile


class WorkflowParams(Params):
    kind: Literal["tomo", "lamino"]
    xanes: bool


class WorkflowResult(Result):
    previous_kind: Literal["tomo", "lamino"]
    previous_xanes: bool


@op("project.workflow", cost="instant", params=WorkflowParams, result=WorkflowResult)
def workflow(ctx: Context, p: WorkflowParams) -> WorkflowResult:
    """Set the project's geometry `kind` and whether it is XANES. Going to
    tomo clears the tilt; its decisions stay as the record. Leaving XANES is
    invalid while a scan is in an energy series."""
    previous: tuple[Literal["tomo", "lamino"], bool] = ("lamino", False)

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
