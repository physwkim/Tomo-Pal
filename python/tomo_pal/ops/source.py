"""The stacks of a laminography 3D-XANES series between energy.stack and
chem.correct, each of one step and in its one place:
artifacts/<series>_stack_<step>.h5 of chem.repeats, and
artifacts/<series>_repeats/<series>_repeat_<repeat>.h5 of the repeats
chem.place puts on its grid.

Each says in its record what it was made from: the series' stack and the
particle table (the grid and the labels) and the step it read, by the files'
mtime_ns and size as read. A step names the step it reads, never a file:
another series' stack of the same energies, one of another shape or one a
step already went over cannot be taken for the one it means. It is refused
while any file back to energy.stack's is not the one the next was made
from, so a step made again asks for those after it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import h5py

from tomo_pal import Refused, scans
from tomo_pal.ops import planeair
from tomo_pal.ops.energy import StackParams, _stack_reads, _stamp, stack_path, stacked
from tomo_pal.ops.registry import REGISTRY, series_file, series_meta
from tomo_pal.project import Project

Step = Literal["stack", "repeats"]
OP = {"stack": "energy.stack", "repeats": "chem.repeats"}  # in the order they are made
PLACE = "chem.place"


def step_path(project: Project, series: str, step: str) -> Path:
    """Where step `step` leaves series `series`' stack."""
    return stack_path(project, series) if step == "stack" else series_file(project, series, f"stack_{step}")


def repeat_path(project: Project, series: str, repeat: str) -> Path:
    """Where chem.place leaves series `repeat`'s energies on series `series`'
    grid: in a folder of the series', which no tag reaches (a tag holds no
    '/'), as `a`'s repeat `b_stack` would otherwise be series `a_repeat_b`'s
    stack."""
    return project.work_dir / f"artifacts/{series}_repeats/{series}_repeat_{repeat}.h5"


def meta_of(path: Path) -> dict:
    with h5py.File(path, "r") as h:
        return json.loads(h.attrs["meta"])


def layer_slope(path: Path) -> planeair.Slope:
    """How the particle layer lies over the slices of the stack `path`, as
    the step that wrote it took it. Only a step that reads energy.stack's
    stack asks the air (planeair.slope), by its own air_gap_vox, air_min_vox
    and z_margin_um; those after it take what it took: one layer for the
    whole chain."""
    dy, dx = meta_of(path)["layer_slope"]
    return dy, dx


def _of_these(path: Path, meta: dict, op: str, series: str, grid: Path, table: tuple[int, int]) -> None:
    """Refused unless the file `path` with record `meta`, that `op` made, is
    of series `series`' stack file `grid` and of the particle table of stamp
    `table` as they are now."""
    if tuple(meta["stack"]) != _stamp(grid):
        raise Refused(f"{path.name} is of an earlier stack of series {series}: make it again with {op}")
    if tuple(meta["table"]) != tuple(table):
        raise Refused(f"{path.name} is of another particle table, or of this one as it was before: make it again with {op}")


def source(project: Project, series: str, step: str, table: tuple[int, int]) -> tuple[Path, tuple[str, ...]]:
    """The stack step `step` left of series `series` and the steps it went
    through, energy.stack's first; refused while there is none, or it or one
    before it was made from another file than the one that is there now or on
    another particle table than the one of stamp `table`."""
    if step not in OP:  # a record of a build with other steps (BL7C's own chem.radial, chem.face)
        raise Refused(f"series {series} has no step {step} in this build: make again what was made from its stack")
    _, grid = stacked(project, series)
    if step == "stack":
        return grid, ("stack",)
    got = _record(project, series, step)
    if got is None:
        raise Refused(f"series {series} has no stack of {OP[step]}: run it first")
    m, path = got
    _of_these(path, m, OP[step], series, grid, table)
    before, chain = source(project, series, m["source"], table)
    if tuple(m["source_stamp"]) != _stamp(before):
        raise Refused(f"{path.name} was made from {before.name} as it was before: make it again with {OP[step]}")
    for tag, stamp in m.get("repeats", {}).items():
        placed, _ = repeat(project, series, tag, table)
        if tuple(stamp) != _stamp(placed):
            raise Refused(f"{path.name} averages {placed.name} as it was before: make it again with {OP[step]}")
    return path, (*chain, step)


def _record(project: Project, series: str, step: str) -> tuple[dict, Path] | None:
    """Step `step`'s record of series `series` and its file (`series_meta`);
    None while there is none. Refused for one made from no step before it:
    its chain would never reach energy.stack's."""
    if series_meta(project, series, f"stack_{step}", REGISTRY[OP[step]].result) is None:
        return None
    path = step_path(project, series, step)
    m = meta_of(path)
    if m["source"] in OP and list(OP).index(m["source"]) >= list(OP).index(step):
        raise Refused(f"{path.name} names the stack of {OP[m['source']]} as the one it was made from: make it again with {OP[step]}")
    return m, path


def repeat(project: Project, series: str, tag: str, table: tuple[int, int]) -> tuple[Path, dict]:
    """Repeat `tag`'s stack on series `series`' grid, as chem.place left it,
    and its record; refused as `source` is, and while a scan of the repeat
    has another energy or final volume than the one it was made of."""
    _, grid = stacked(project, series)
    op = PLACE
    path = repeat_path(project, series, tag)
    if not path.is_file():
        raise Refused(f"series {series} has no repeat {tag} on its grid: make it with {op}")
    m = meta_of(path)
    _of_these(path, m, op, series, grid, table)
    now = {s.tag: s for s in project.data.scan if s.series == tag}
    for e in m["scans"]:
        s, vol = now.get(e["tag"]), project.work_dir / e["volume"]
        final = None if s is None else scans.final_of(project, s)
        if final is None or s.energy_ev != e["energy_ev"] or final != vol.resolve() or tuple(e["stamp"]) != _stamp(vol):
            raise Refused(f"{path.name} does not hold for scan {e['tag']} as it is now: make it again with {op}")
    return path, m


def reads(project: Project, series: str, step: str = "stack") -> list[str]:
    """The files a step reading step `step`'s stack of series `series` reads
    or holds the record against."""
    out = [*_stack_reads(StackParams(series=series), project), str(stack_path(project, series))]
    while step != "stack":
        if step not in OP:
            break  # a step of another build: its submit is refused (`source`)
        out.append(str(step_path(project, series, step)))
        got = _record(project, series, step)
        if got is None:
            break  # its submit is refused
        m, _ = got
        for tag in m.get("repeats", {}):
            out += repeat_reads(project, series, tag)
        step = m["source"]
    return out


def repeat_reads(project: Project, series: str, tag: str) -> list[str]:
    """The files that reading repeat `tag` on series `series`' grid reads or
    holds its record against."""
    path = repeat_path(project, series, tag)
    vols = [str(project.work_dir / e["volume"]) for e in meta_of(path)["scans"]] if path.is_file() else []
    return [*vols, str(path)]
