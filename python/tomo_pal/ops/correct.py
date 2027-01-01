"""Laminography 3D-XANES before and after the fit: the stack corrected for
the plane-mean loss and the particles' motion between energies
(chem.correct), and the edge shift of every voxel and particle in the valid
region with the checks it is read by (chem.shift).

Order (the BL7C rules of 2026-12-17): on energy.stack's stack, or on the
average of its repeats (`source`; chem.repeats), the slice median if asked,
the plane's
air to 0 (`planeair`), each particle moved back onto the reference energy
(`drift`), then the fit; maps and every number over the valid region only,
particles cut by its boundary left out whole (they are still moved: a cut
particle left where it was skews its neighbours' cells)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
from pydantic import Field, model_validator
from scipy import ndimage

from tomo_pal import Refused
from tomo_pal.artifacts import save_h5, written
from tomo_pal.dispatch import Context
from tomo_pal.ops import drift, planeair, shiftfit, source
from tomo_pal.ops.energy import StackResult, _stamp, registered_volumes, stack_keys, stacked
from tomo_pal.ops.particles import _table
from tomo_pal.ops.registry import LAMINO, InPath, OutputParams, Result, op, series_file, series_meta
from tomo_pal.ops.source import Step
from tomo_pal.ops.volume import _seen
from tomo_pal.project import Project, Tag

Z_MARGIN_UM = 1.62  # the stack's first and last slices this deep are not mapped (6 voxels at bin 2)


class ValidParams(OutputParams):
    """The valid region both ops map and count in."""

    z_margin_um: float = Field(Z_MARGIN_UM, ge=0)  # slices this deep at the stack's top and bottom are left out
    full_disk: bool = True  # leave out the slices whose valid disk is narrower than the widest (laminography's caps)


class CorrectParams(ValidParams):
    series: Tag
    table: InPath  # particles.table of the series' stack: its particles' labels on the stack's voxels
    source: Step = "stack"  # the stack corrected: energy.stack's, or chem.repeats' average of it on this table
    median_px: int = Field(0, ge=0)  # first of all, each energy's slices under a square median of this many px, odd; 0 or 1: none
    plane_air: bool = True  # the air's median to 0, per energy and height along the particle layer (per slice, where it lies along them)
    air_gap_vox: int | None = Field(None, ge=1)  # air: this far from every particle; default 2.16 um (4 voxels of 0.54 um)
    air_min_vox: int | None = Field(None, ge=1)  # a height with no more air takes its neighbours' level; default 500 voxels of 0.54 um, the same area
    align: Literal["none", "line", "per_energy"] = "none"  # particles moved back between energies: each takes part of a real top/bottom difference
    ref_ev: float | None = None  # the energy the particles are moved onto; default: the series' reference
    reach_um: float = Field(drift.REACH_UM, gt=0)  # neighbours a particle takes the median of
    max_shift_vox: float | None = Field(None, gt=0)  # a particle's match gives up past this; default 2.16 um (4 voxels of 0.54 um)
    fit_min: float = Field(drift.FIT_MIN, ge=0, lt=1)  # r^2 of a particle's match for its shift to count

    @model_validator(mode="after")
    def _odd(self) -> CorrectParams:
        if self.median_px > 1 and self.median_px % 2 == 0:
            raise ValueError("median_px is odd")
        return self


class CorrectResult(Result):
    series: str
    stack: tuple[int, int]  # energy.stack's file's mtime_ns and size as read
    table: tuple[int, int]
    source: str = "stack"  # the step whose stack was corrected
    source_stamp: tuple[int, int] | None = None  # its file's; None: of before other steps could be named, energy.stack's
    chain: list[str] = ["stack"]  # the steps that stack went through, in order, this one's not among them
    energies_ev: list[float]
    ref_ev: float | None  # None: nothing moved
    plane_air: bool
    layer_slope: tuple[float, float] = planeair.FLAT  # dz/dy and dz/dx of the particle layer, along which the air was brought to 0, or the repeats' chem.repeats took; (0, 0): slice by slice, or not asked (plane_air false on energy.stack's stack)
    # What the air said of the plane through the particles' centres (planeair.slope): its slope (`plane`), how far off 0 the air lies by a level
    # `per_slice` and by levels `along` it. None: not asked, as where the slope is that of the step before.
    layer_air: dict | None = None
    air_step: float | None  # median over the heights of the last energy's air level less the first's: what the layer's planes lost
    thin_air_slices: int | None  # slices, or heights along the layer, with particles and no more than air_min_vox air voxels: their level is their neighbours' (BL7C v1: none)
    air_gap_vox: int  # as used: the param, or BL7C v1's um at this voxel
    air_min_vox: int
    max_shift_vox: float
    align: str
    particles: int  # labels on the stack
    inside: int  # whole in the valid region (within the segmentation's disc too): matched on their cells
    cut: int  # cut by its boundary, the segmentation's disc or the stack's: matched on their own voxels, moved, not mapped
    sources: dict[str, int]  # what moved the particles (drift.SOURCES)
    shift_rms_vox: list[tuple[float, float, float] | None]  # per energy, (z, y, x) over the inside particles' measured shifts; None: none measured
    shift_median_vox: list[tuple[float, float, float] | None]
    layer_slices: tuple[int, int] | None = None  # the first and last slice the particle layer (5 % of its peak's labelled share and more, along the plane through the particles; no label with nothing under it) reaches
    layer_margin_slices: tuple[int, int] | None = None  # slices of the stack's full disk beyond it, below and above; negative: they cut the layer
    layer_shift_slices: int | None = None  # the largest median z shift between energies, rounded up: the room the layer needs; None: an energy unmeasured
    layer_held: bool | None = None  # planeair.held (BL7C v2, step 0: the stack holds the whole particle layer); None: only the unmeasured room would tell


def corrected_path(project: Project, series: str) -> Path:
    """Where chem.correct leaves series `series`' corrected stack."""
    return series_file(project, series, "stack_corrected")


def corrected(project: Project, series: str) -> tuple[CorrectResult, Path]:
    """Series `series`' corrected stack and its path; refused while there is
    none, or it was made from another stack than the one that holds, from
    its particle table as that was before it was made again, or from a
    step's stack (`source`) that was made again or no longer holds."""
    _, stack = stacked(project, series)
    got = series_meta(project, series, "stack_corrected", CorrectResult)
    if got is None:
        raise Refused(f"series {series} has no corrected stack: correct it with chem.correct")
    r, path = got
    with h5py.File(path, "r") as h:
        table = Path(json.loads(h.attrs["params"])["table"])
    if r.stack != _stamp(stack):
        raise Refused(f"series {series}'s corrected stack is of an earlier stack: correct it again with chem.correct")
    if not table.is_file() or _stamp(table) != r.table:
        raise Refused(f"series {series}'s corrected stack is of an earlier particle table {table.name}: correct it again with chem.correct")
    if r.source_stamp is not None:
        src, _ = source.source(project, series, r.source, r.table)
        if _stamp(src) != r.source_stamp:
            raise Refused(f"series {series}'s corrected stack was made from {src.name} as it was before: correct it again with chem.correct")
    return r, path


def _checked_table(project: Project, series: str, table: str, shape: tuple[int, ...]) -> tuple[float, tuple[int, int]]:
    """particles.table `table`'s voxel and stamp; refused where the table is
    of another series or an earlier stack, or its labels are not of the
    stack's `shape`. Reads no label: a submit checks this."""
    meta = _table(Path(table))
    if meta["series"] != series:
        raise Refused(f"{Path(table).name} is a table of series {meta['series']}, not {series}")
    _, path = stacked(project, series)
    if list(_stamp(path)) != list(meta["stack"]):
        raise Refused(f"{Path(table).name} is of an earlier stack of series {series}: table it again with particles.table")
    with h5py.File(table, "r") as f:
        if "labels" not in f:
            raise Refused(f"{Path(table).name} holds no labels")
        if "field" not in f:
            raise Refused(f"{Path(table).name} does not say where its segmentation looked for particles: table it again with particles.table")
        got = f["labels"].shape
    if got != tuple(shape):
        raise Refused(f"{Path(table).name}'s labels are {got}, the stack {tuple(shape)}: table it again with particles.table")
    return float(meta["voxel_um"]), _stamp(Path(table))


def _labels(table: str) -> tuple[np.ndarray, np.ndarray]:
    """particles.table `table`'s labels on its stack, and where its
    segmentation looked for particles: past that a particle has no label."""
    with h5py.File(table, "r") as f:
        return f["labels"][()].astype(np.int32), f["field"][()].astype(bool)


def _lean(plane_air: bool, source: str, slope: planeair.Slope) -> planeair.Slope | None:
    """The slope chem.shift lays the air's levels along on a corrected stack:
    the one chem.correct took where it zeroed the air or read a step's, else
    None, and chem.shift asks the air itself (planeair.slope)."""
    return slope if plane_air or source != "stack" else None


def _filled(lab: np.ndarray, first: np.ndarray, air: np.ndarray, least: int, lean: planeair.Slope | None, ncm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[n] the labels of `lab` with material under them (shiftfit.filled),
    and the grey they are read on: the first energy `first` with its `air`
    at 0 along `lean`, or with None along what the air takes (planeair.slope).
    chem.shift and chem.correct's step 0 read a label as air by it alike."""
    try:
        grey = planeair.zeroed(first, air, least, planeair.slope(lab, first, air, least)[0] if lean is None else lean)[0]
    except ValueError:
        grey = first
    on = lab > 0
    return shiftfit.filled(lab[on], grey[on], len(ncm), ncm), grey


def table_ncm(table: str, n: int) -> np.ndarray:
    """[n] per label of particles.table's file `table`: flagged NCM (its
    `ok`: enough core voxels, the Ni edge jump, a sane index)."""
    out = np.zeros(n, bool)
    with h5py.File(table, "r") as f:
        ok = f["ok"][()].astype(bool)
        labels = f["label"][()].astype(np.int64) if "label" in f else np.arange(1, len(ok) + 1)
    use = labels < n
    out[labels[use]] = ok[use]
    return out


def valid_region(project: Project, series: str, stack: StackResult, voxel_um: float, z_margin_um: float, full_disk: bool) -> np.ndarray:
    """[z, y, x] of the stack: what every projection saw (volume.valid_fov's
    disk of each slice of the reference's volume), less `z_margin_um` at the
    stack's top and bottom, and with `full_disk` less the slices whose disk is
    narrower than the widest the detector allows (the caps)."""
    ref = registered_volumes(project, series)[stack.reference]
    *_, lateral, radius = _seen(project, ref, None, None, None)
    with h5py.File(ref, "r") as h:
        _, ny, nx = h["exchange/data"].shape
    (z0, z1), (y0, y1), (x0, x1) = stack.box
    r = np.array(radius[z0:z1], float)
    if full_disk:
        r[r < lateral - 1e-6] = -1.0
    y, x = np.ogrid[y0:y1, x0:x1]
    valid = np.hypot(y - ny / 2, x - nx / 2)[None] <= r[:, None, None]
    m = int(round(z_margin_um / voxel_um))
    if m:
        valid[:m] = False
        valid[max(0, valid.shape[0] - m) :] = False
    return valid


def corrected_reads(project: Project, series: str) -> list[str]:
    """The files that reading series `series`' corrected stack reads or holds
    its record against."""
    got = series_meta(project, series, "stack_corrected", CorrectResult)
    return [*source.reads(project, series, "stack" if got is None else got[0].source), str(corrected_path(project, series))]


def _shift_reads(p: ShiftParams, project: Project) -> list[str]:
    out = source.reads(project, p.series)
    # chem.correct's measured shifts for the motion check, even where the plain stack is mapped
    if p.corrected or corrected_path(project, p.series).is_file():
        out = corrected_reads(project, p.series)
    # ... and, mapping the corrected one, the plain stack's map for v1's 5 % rule (_raw_slope)
    raw = shift_path(project, p.series, False)
    return [*out, str(raw)] if p.corrected and raw.is_file() else out


def shift_path(project: Project, series: str, corrected: bool) -> Path:
    """Where chem.shift leaves series `series`' map of the corrected stack, or
    of the plain one."""
    return series_file(project, series, f"chem_shift{'' if corrected else '_raw'}")


def views_path(project: Project, series: str, corrected: bool) -> Path:
    """Where chem.shift leaves the planes its map is judged by (`views`)."""
    return series_file(project, series, f"chem_shift{'' if corrected else '_raw'}_views")


def views(dE: np.ndarray, contact: np.ndarray) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
    """The planes map `dE` [z, y, x] (NaN off it) is judged by: `slice`, the
    slice with the most mapped voxels, and `xz`, the plane through the row with
    the most, each with its `contact` voxels; `above`, the mean along z of
    every column's voxels less those, where what is tied to the rotation axis
    adds up. With the slice's z and the plane's y."""
    on = np.isfinite(dE)
    z, y = int(on.sum((1, 2)).argmax()), int(on.sum((0, 2)).argmax())
    free = on & ~contact
    with np.errstate(invalid="ignore"):
        above = (np.where(free, dE, 0).sum(0) / free.sum(0)).astype(np.float32)
    planes = {"slice": dE[z], "slice_contact": contact[z], "xz": dE[:, y], "xz_contact": contact[:, y], "above": above}
    return planes, (z, y)


def _energies(path: Path) -> tuple[np.ndarray, list[str]]:
    with h5py.File(path, "r") as h:
        E = h["energies"][()]
    return E, stack_keys(E.tolist(), path.name)


def _ref_index(project: Project, stack: StackResult, E: np.ndarray, ref_ev: float | None) -> int:
    want = next(s.energy_ev for s in stack.scans if s.tag == stack.reference) if ref_ev is None else ref_ev
    i = int(np.argmin(np.abs(E - want)))
    if abs(E[i] - want) > 0.005:
        raise Refused(f"ref_ev {want:g} is none of the stack's energies, {', '.join(f'{e:g}' for e in E)} eV")
    return i


def _to_correct(project: Project, p: CorrectParams) -> tuple[StackResult, Path, tuple[str, ...], float, tuple[int, int], int]:
    """The series' stack, the file corrected and the steps it went through,
    the table's voxel and stamp and the reference energy's index."""
    stack, grid = stacked(project, p.series)
    E, keys = _energies(grid)
    with h5py.File(grid, "r") as h:
        shape = h[f"reconstructions/{keys[0]}"].shape
    voxel_um, tstamp = _checked_table(project, p.series, p.table, shape)
    path, chain = source.source(project, p.series, p.source, tstamp)
    return stack, path, chain, voxel_um, tstamp, _ref_index(project, stack, E, p.ref_ev)


def _bind_correct(p: CorrectParams, project: Project) -> CorrectParams:
    _to_correct(project, p)
    return p


def _read(path: Path, key: str, median_px: int) -> np.ndarray:
    with h5py.File(path, "r") as h:
        v = np.asarray(h[f"reconstructions/{key}"][()], np.float32)
    v = np.nan_to_num(v)
    return ndimage.median_filter(v, (1, median_px, median_px), mode="nearest") if median_px > 1 else v


@op(
    "chem.correct",
    cost="job",
    params=CorrectParams,
    result=CorrectResult,
    also_writes=lambda p, project: ([], [corrected_path(project, p.series)]),
    bind=_bind_correct,
    kinds=LAMINO,
    xanes=True,
    reads=lambda p, project: source.reads(project, p.series, p.source),
    scans=(),
)
def correct(ctx: Context, p: CorrectParams) -> CorrectResult:
    """Series `series`' stack corrected for what laminography 3D-XANES adds
    before any fit, on the particles of `table` (particles.table of this
    stack; every label on the stack is moved, the valid region decides which
    are matched on their cells). `source` names the stack corrected:
    energy.stack's, or chem.repeats' average of it and its repeats, refused
    unless it and every step before it was
    made of this stack and table as they are now; the result's `chain` tells
    them. First, with `median_px`, each slice's median.
    `plane_air`: per energy and height along the particle layer, the median of
    the air (`air_gap_vox` from every particle, in the valid region and as far
    inside where the table's segmentation looked for particles) subtracted: the
    missing cone loses the mean of the layer's planes, so the air reads an
    upside-down particle spectrum and low-density voxels read reduced. How the
    layer lies (`layer_slope`, planeair.slope) is the plane through the
    particles' centres where levels along it bring the lowest energy's air
    closer to 0 than a level per slice does (`layer_air` has both), or what
    the step before took; else a height is a slice. One with too little air
    takes its neighbours' level, and `thin_air_slices` counts those with
    particles (BL7C's method v1 asks for none). Unless given, the air's gap,
    a height's least air and the largest shift are BL7C v1's um (2.16 um,
    146 um^2, 2.16 um: 4, 500 and 4 voxels of 0.54 um). `align`: each
    particle's rigid shift
    against energy `ref_ev`, measured in this run (Gauss-Newton, gain and
    offset nuisance) on its cell (inside particles) or its own voxels (cut
    ones), none by default: each mode takes out part of a real difference.
    `per_energy` (BL7C's method v1) moves each by its own
    shift at each energy (the robust affine fit of the others' where its own
    failed): it takes out 99 % of a planted motion and leaves untouched
    particles alone, but also part of a real top/bottom chemistry difference,
    which looks like a z shift at the edge energies (57 % kept, 54.6 % on a
    thick slab): its top/bottom differences are lower bounds. `line` moves each by the median,
    over the particles within `reach_um`, of their straight lines over the
    energies in order: it kept 96 % of such a difference on an amorphous run
    but took out only 74 % of a core-shell powder's motion and moved untouched
    particles by -0.17 eV. Every particle moves, by one cubic
    resampling per energy; no whole-volume warp. The match's and the lines'
    constants are set on 0.54 um voxels and mean the same um on finer ones
    (shiftfit.per_bin4). `layer_held` is BL7C's method v2 step 0
    (planeair.layer, planeair.held): the particle layer (5 % of its peak's
    labelled share and more, of the labels with material under them, along
    the plane through their centres, whether or not the air was zeroed along
    it) lies in the stack's full disk with the largest
    median z shift between energies and 3 slices of 0.54 um more to spare
    at both ends (`layer_margin_slices` against `layer_shift_slices`), as
    v2 asks, whatever `z_margin_um` and `full_disk` the map takes. Where it
    is false the stack is too thin: stack a thicker z range (energy.stack)
    before any map is read. With no slice of the stack in the full disk it
    is false: stack a z range inside the full disk, where the volume has
    one.
    Where an energy has no inside particle's shift measured (with `align`
    none, any), the room is unknown (None), and so is `layer_held` unless
    the margins and the measured energies' room decide it.
    Written in energy.stack's layout, which chem.fit (`corrected`) and
    chem.shift read, with the air levels, the measured and applied shifts and
    where each came from."""
    ctx.project.reload()
    stack, path, chain, voxel_um, tstamp, ir = _to_correct(ctx.project, p)
    lab, field = _labels(p.table)
    E, keys = _energies(path)
    valid = valid_region(ctx.project, p.series, stack, voxel_um, p.z_margin_um, p.full_disk) & field
    n = int(lab.max()) + 1
    present = np.bincount(lab.ravel(), minlength=n) > 0
    present[0] = False
    inside = shiftfit.whole_inside(lab, valid, field)
    cut = present & ~inside
    gap = p.air_gap_vox if p.air_gap_vox is not None else planeair.gap_vox(voxel_um)
    least = p.air_min_vox if p.air_min_vox is not None else planeair.min_vox(voxel_um)
    smax = p.max_shift_vox if p.max_shift_vox is not None else drift.MAX_SHIFT_UM / voxel_um
    fb = shiftfit.per_bin4(voxel_um)
    air = planeair.air_mask(lab, valid, gap, field) if p.plane_air else None
    slope, said = planeair.FLAT, None
    if p.source != "stack":
        slope = source.layer_slope(path)
    elif air is not None:
        slope, said = planeair.slope(lab, _read(path, keys[int(np.argmin(E))], p.median_px), air, least)
    levels = np.zeros((len(E), planeair.heights(lab.shape, slope)), np.float32)

    def prepared(i: int) -> np.ndarray:
        v = _read(path, keys[i], p.median_px)
        if air is None:
            return v
        try:
            v, levels[i] = planeair.zeroed(v, air, least, slope)
        except ValueError:
            raise Refused(
                f"no slice of series {p.series}'s stack, or height along its layer, has more than {least} air voxels {gap} from every particle"
            ) from None
        return v

    S = np.full((len(E), n, 3), np.nan, np.float32)
    ok = np.zeros((len(E), n), bool)
    L = np.zeros((len(E), n, 3), np.float32)
    src = np.zeros(n, np.int8)
    if p.align != "none":
        own, rest = drift.cells(lab, inside, valid)
        # One match per energy: the cells and the cut particles' voxels are disjoint, and so are their labels.
        zones, ids = own + rest, np.flatnonzero(present)
        A = prepared(ir)
        for i in range(len(E)):
            ctx.progress(0.6 * i / len(E), f"particle shifts at {E[i]:g} eV")
            if i == ir:
                continue
            B = prepared(i)
            m = drift.particle_shifts(A, B, zones, ids, n, smooth=drift.SMOOTH_VOX * fb, smax=smax)
            w = drift.good(m, p.fit_min)
            S[i, ids] = m["shift"][ids]
            ok[i, ids] = w[ids]
            del B
        del A, zones
        S[ir, present] = 0.0
        ok[ir, present] = True
        com = np.full((n, 3), np.nan)
        if n > 1:
            com[1:] = np.array(ndimage.center_of_mass(lab > 0, lab, np.arange(1, n)))
        L, src = drift.regularised(S, ok, np.flatnonzero(inside), np.flatnonzero(cut), ir, com, voxel_um, p.align, p.reach_um, smax, fb)
    dest = corrected_path(ctx.project, p.series)
    with written(dest) as part, h5py.File(part, "w") as out:
        g = out.create_group("reconstructions")
        for i, k in enumerate(keys):
            ctx.progress(0.6 + 0.4 * i / len(E), f"writing {E[i]:g} eV")
            v = prepared(i)
            if p.align != "none" and i != ir:
                v = drift.warp(v, drift.field(own, rest, L[i]))
            g.create_dataset(k, data=v, compression="lzf", chunks=True)
            if i == 0:
                first = v  # moved, as chem.shift reads it of this stack: unmoved, a small particle lies off its label
        out["energies"] = E
        stats = [np.flatnonzero(ok[i] & inside) for i in range(len(E))]
        medians = [tuple(float(x) for x in np.median(S[i, j], 0)) if j.size else None for i, j in enumerate(stats)]
        disk = valid_region(ctx.project, p.series, stack, voxel_um, 0.0, True)
        # Of the labels with material under them, as chem.shift reads them: a plane through particles few enough to lean by chance takes faint
        # smear beside the layer into it. And along the layer's shape, not the air's verdict on it: by the slices a leaning layer's corners
        # fall under 5 % and the margins grow.
        around = air if air is not None else planeair.air_mask(lab, valid, gap, field)
        filled, _ = _filled(lab, first, around, least, _lean(p.plane_air, p.source, slope), table_ncm(p.table, n))
        del first
        solid = np.where(filled[lab], lab, 0)
        lay = planeair.layer(solid, disk, slope=planeair.plane(solid))
        room = int(np.ceil(max((abs(m[0]) for m in medians if m is not None), default=0.0) - 1e-9))
        known = None not in medians
        held = planeair.held(lay["margin"] if lay else None, room, planeair.spare_slices(voxel_um), known, bool(disk.any()))
        res = CorrectResult(
            series=p.series,
            stack=_stamp(source.step_path(ctx.project, p.series, "stack")),
            table=tstamp,
            source=p.source,
            source_stamp=_stamp(path),
            chain=list(chain),
            energies_ev=E.tolist(),
            ref_ev=float(E[ir]) if p.align != "none" else None,
            plane_air=p.plane_air,
            layer_slope=slope,
            layer_air=said,
            air_step=float(np.median(levels[-1] - levels[0])) if p.plane_air else None,
            thin_air_slices=planeair.thin_slices(air, lab, valid, least, slope) if air is not None else None,
            air_gap_vox=gap,
            air_min_vox=least,
            max_shift_vox=float(smax),
            align=p.align,
            particles=int(present.sum()),
            inside=int(inside.sum()),
            cut=int(cut.sum()),
            sources={drift.SOURCES[s]: int((src[present] == s).sum()) for s in drift.SOURCES},
            shift_rms_vox=[tuple(float(x) for x in np.sqrt((S[i, j] ** 2).mean(0))) if j.size else None for i, j in enumerate(stats)],
            shift_median_vox=medians,
            layer_slices=lay["slices"] if lay else None,
            layer_margin_slices=lay["margin"] if lay else None,
            layer_shift_slices=room if known else None,
            layer_held=held,
            artifacts=[str(dest)],
        )
        for k, a in dict(plane_air=levels, measured=S, measured_ok=ok.astype(np.uint8), shift=L, source=src,
                         inside=inside.astype(np.uint8), valid=valid.astype(np.uint8)).items():
            out.create_dataset(k, data=a, compression="lzf")
        out.attrs["meta"] = json.dumps(res.model_dump(mode="json", exclude={"artifacts"}))
        out.attrs["params"] = p.model_dump_json(exclude={"overwrite"})
    return res


class ShiftParams(ValidParams):
    series: Tag
    table: InPath  # particles.table of the series' stack
    corrected: bool = True  # read chem.correct's stack; False: energy.stack's as it is
    template: list[float] | None = None  # normalised, 0 at its first energy and 1 at its last; None: this run's own
    template_ev: list[float] | None = None  # template's energies; default the stack's
    template_from: str | None = None  # where a given template came from, for the record: the data it was made from
    big_um: float = Field(5.0, gt=0)  # particles this big and more enter the checks
    template_um: float = Field(6.0, gt=0)  # ... and make the run's own template
    deep_um: float = Field(1.75, gt=0)  # deep: at least this far below the surface
    edge_ev: tuple[float, float] | None = None  # the edge energies of the motion check, from-to; None: the template's rising edge
    bl7c_v1: bool = False  # also judge the map by BL7C's method v1 (v1_checks): one beamline's acceptance rule

    @model_validator(mode="after")
    def _template(self) -> ShiftParams:
        if self.template_ev is not None and (self.template is None or len(self.template_ev) != len(self.template)):
            raise ValueError("template_ev needs a template of as many values")
        if self.template is not None and len(self.template) < 4:
            raise ValueError("a template needs 4 energies at least")
        if self.edge_ev is not None and not self.edge_ev[0] < self.edge_ev[1]:
            raise ValueError("edge_ev runs from a lower energy to a higher")
        return self


class ShiftResult(Result):
    series: str
    source: tuple[int, int]  # the corrected or plain stack's mtime_ns and size as read
    table: tuple[int, int] | None = None  # the particle table's, as read
    corrected: bool
    energies_ev: list[float]
    template: list[float]  # at the stack's energies
    own_template: bool  # made from this run's big particles' deep voxels
    template_from: str | None = None  # a given template's origin as told (`template_from`); "own" for the run's own
    voxels: int  # mapped: of the particles whole in the valid region with material under them
    failed: float  # share of the mapped voxels whose fit stuck at a bound
    particles: int  # the mapped ones
    dropped_particles: int  # cut by the region's boundary, the segmentation's disc or the stack's: not mapped, not counted
    dropped_voxels: int  # theirs
    voxel_dE_ev: tuple[float, float, float] | None  # 1st percentile, median, 99th of the map
    big: int  # particles of big_um and more, whole and counted: the checks' and the particle numbers'
    not_counted: int = 0  # whole labels left out of the template and the checks: not NCM by the table, or nothing under them (shiftfit.counted)
    empty: int = 0  # of those, the ones with nothing under them (shiftfit.filled): air, not mapped; the others are mapped
    empty_voxels: int = 0  # theirs
    interior_dE_ev: float | None  # median over the big particles of their interior's dE
    interior_sd_ev: float | None  # spread between them
    rim_minus_deep_ev: float | None  # median over the big particles
    bottom_minus_top_ev: tuple[float, float, int] | None  # direction-wise surface dE: mean, SE, particles
    cap_ev: tuple[float, float] | None  # (top + bottom) / 2 - equator: mean, SE
    every_dipole: dict[str, dict]  # bottom - top of every big particle: whole ones, cut ones
    density_slope_ev: tuple[float, float, int] | None  # dE per 10 % density at the same exact depth (BL7C v2's cells): slope, SE, particles
    density_slope_no_walls_ev: tuple[float, float, int] | None  # the same without the pore walls' voxels
    density_slope_bins_ev: tuple[float, float, int] | None = None  # the same within depth bins (v1's cells), a record: no check reads it
    wall_minus_body_ev: tuple[float, int, int] | None  # pore walls less their particle's body at the same depth: median, voxels, particles
    pore_fraction: float | None  # of the big particles' voxels 1.5 voxels deep and more: pore (density under 0.5)
    cap_depth: dict[str, dict]  # per surface-depth bin (um): top - equator, bottom - equator, S, A (shiftfit.cap_depth)
    edge_ev: list[float]  # the energies motion_pattern took as the edge's
    motion_pattern: dict | None  # A against each particle's edge z shift, S against its jitter; None: no chem.correct shifts
    v1_checks: dict[str, bool | None] | None = None  # with bl7c_v1, BL7C method v1's pass/fail of the map: A_max, A_slope, density (shiftfit.v1_checks)
    raw_A_slope: float | None  # the plain stack's A slope (an earlier chem.shift corrected=False of this stack and table, on this map's particles), v1's 5 % rule
    # what the contact mask hides (shiftfit.contact_share): shares of the mapped voxels, their outer 0.54 um, their surface; particles touching
    contact_share: dict | None = None
    surface_ev: dict[str, dict] = Field(default_factory=dict)  # surface dE less the particle's deep median: all, free, contact (shiftfit.surface_split)
    # the same by zone, own depth and distance to another particle, paired against the particle's free surface (shiftfit.contact_table)
    contact: dict[str, dict] = Field(default_factory=dict)
    views: str | None = None  # the map from above and from the side (`views`), kept small beside it: the op's figure is drawn from it
    views_at: tuple[int, int] | None = None  # its slice's z, its xz plane's y


def _to_shift(project: Project, p: ShiftParams) -> tuple[StackResult, Path, float, tuple[int, int, planeair.Slope | None] | None]:
    """The stack chem.shift maps, its path, the table's voxel and the air
    rule (air_gap_vox, air_min_vox, layer_slope) chem.correct took on it, the
    slope None where it had none to take: energy.stack's stack, its air left
    as it was; None for the plain stack."""
    stack, path = stacked(project, p.series)
    air = None
    if p.corrected:
        r, path = corrected(project, p.series)
        air = r.air_gap_vox, r.air_min_vox, _lean(r.plane_air, r.source, r.layer_slope)
        if list(r.table) != list(_stamp(Path(p.table))):
            raise Refused(
                f"series {p.series}'s corrected stack moved the particles of another table than {Path(p.table).name}: "
                "correct it again with chem.correct on this one"
            )
        with h5py.File(path, "r") as h:
            was = json.loads(h.attrs["params"])  # read by name: a file of another version's params still holds these
        zm, fd = float(was.get("z_margin_um", Z_MARGIN_UM)), bool(was.get("full_disk", True))
        if (zm, fd) != (p.z_margin_um, p.full_disk):
            # Its particles whole in that region were matched on their cells, the others on their own voxels.
            raise Refused(
                f"series {p.series}'s corrected stack was aligned on the valid region of z_margin_um {zm:g}, "
                f"full_disk {str(fd).lower()}: map it on the same"
            )
    E, keys = _energies(path)
    with h5py.File(path, "r") as h:
        shape = h[f"reconstructions/{keys[0]}"].shape
    voxel_um, _ = _checked_table(project, p.series, p.table, shape)
    if p.template is not None:
        at = np.array(p.template_ev if p.template_ev is not None else E)
        if p.template_ev is None and len(p.template) != len(E):
            raise Refused(f"the template has {len(p.template)} values, the stack {len(E)} energies: give template_ev")
        if not (at[0] <= E[0] + 1 and at[-1] >= E[-1] - 1):
            raise Refused(f"the template's energies {at[0]:g}..{at[-1]:g} eV do not span the stack's {E[0]:g}..{E[-1]:g} eV")
    return stack, path, voxel_um, air


def _raw_slope(project: Project, series: str, table: str, valid: np.ndarray, mask: np.ndarray, pattern) -> float | None:
    """The A slope of series `series`' plain-stack chem.shift (corrected=False,
    its default output) as `pattern` (this run's shiftfit.motion_pattern of a
    dE) reads its map on `mask`: on the same particles, edge energies and
    shifts as the corrected map's, not the plain run's own. None without a
    pattern, or while that map is not of the stack that holds, of table
    `table` and of the valid region `valid`."""
    if pattern is None:
        return None
    _, stack = stacked(project, series)
    got = series_meta(project, series, "chem_shift_raw", ShiftResult)
    if got is None:
        return None
    meta, path = got
    with h5py.File(path, "r") as h:
        held = tuple(meta.source) == _stamp(stack) and tuple(meta.table or ()) == _stamp(Path(table))
        if not held or "valid" not in h or h["dE"].shape != mask.shape or not np.array_equal(h["valid"][()].astype(bool), valid):
            return None
        raw = h["dE"][()][mask].astype(np.float64)
    raw[~np.isfinite(raw)] = shiftfit.BOUND_EV  # off the plain map: not fitted
    return pattern(raw)["A_vs_edge_shift"].get("slope")


def _bind_shift(p: ShiftParams, project: Project) -> ShiftParams:
    _to_shift(project, p)
    if p.corrected:
        series_meta(project, p.series, "chem_shift_raw", ShiftResult)  # _raw_slope's, refused now rather than after the fit
    return p


def _measured(project: Project, series: str, table: str, E: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray] | None:
    """chem.correct's measured shifts of series `series` [nE, n, 3] and
    which held, if it measured them on table `table` at energies `E`."""
    try:
        r, path = corrected(project, series)
    except Refused:
        return None
    if r.align == "none" or list(r.table) != list(_stamp(Path(table))) or len(r.energies_ev) != len(E) or not np.allclose(r.energies_ev, E):
        return None
    with h5py.File(path, "r") as h:
        S, ok = h["measured"][()], h["measured_ok"][()].astype(bool)
    return (S, ok) if S.shape[1] == n and ok.any() else None


@op(
    "chem.shift",
    cost="job",
    params=ShiftParams,
    result=ShiftResult,
    also_writes=lambda p, project: ([], [f(project, p.series, p.corrected) for f in (shift_path, views_path)]),
    bind=_bind_shift,
    kinds=LAMINO,
    xanes=True,
    reads=_shift_reads,
    scans=(),
)
def shift(ctx: Context, p: ShiftParams) -> ShiftResult:
    """The edge shift dE of every particle voxel of series `series` (the
    stack chem.correct made, or energy.stack's with `corrected` false), on the
    particles of `table`: mu(E) = a T(E - dE) + b, T one template moved along
    energy (not a linear combination): `template` at `template_ev`, else the
    run's own, the median normalised spectrum of the deep voxels (`deep_um`)
    of its particles of `template_um` and more: made from the data the fit
    sees, as BL7C's rule asks (a template made before a step that changes
    the white line's height, energy.light, reads the map low; in a
    comparison each map takes its own, and `template_from` names a given
    one's origin in the result). Mapped and counted are the
    particles whole in the valid region (volume.valid_fov's disk less
    `z_margin_um` at the stack's ends and, with `full_disk`, the narrower
    slices) and off the edge of the segmentation's own disc and slices; the
    cut ones are left out whole and counted. So are the labels with nothing
    under them (`empty`: pre-edge grey under a quarter of the NCM labels'),
    whose fit is noise: they are air here, no neighbour of a particle and no
    part of the depth below its surface. The template and the checks take
    only what the table calls NCM (`not_counted`: the rest), but the map
    holds every particle: the table reads the stack before chem.correct
    aligns each one, where a small particle that moves between the energies
    has no spectrum of its own (BL7C core-shell powder: 29 of 204 whole ones
    fail it, each a particle the final analysis maps). Per particle: dE of
    the mean spectrum of all, the interior (1.5 voxels deep and more), the
    rim and the deep voxels. The checks, on the big particles (`big_um`),
    BL7C's order before any pattern inside particles is called dichroism:
    bottom - top of the surface dE (a z shift between energies makes it; it
    must be about 0 before any rim or core is read), the half-moon cap, the
    same skew for every big particle cut ones included; per surface depth the
    pole cones against the equator, split into the symmetric part S (the
    same sign at both poles: dichroism, missing-cone blur) and the
    antisymmetric A (opposite signs: a motion), to be read against an
    amorphous sample's floor from the same chain; each particle's A against
    its own z shift at the edge energies (`edge_ev`; chem.correct's measured
    shifts, also for the plain stack); the slope of dE on the particle's own
    density at the same depth (the plane-mean loss makes it) with the pore
    walls in and out, and the walls less their particle's body; `v1_checks`,
    asked by `bl7c_v1`, is BL7C method v1's pass/fail of them (|A| <= 0.05
    eV at every depth, the A slope under 5 % of an earlier plain-stack run's,
    the density slope under 0.02 eV per +10 %; a slope over its bound fails
    past 3 SE and is None within it, as is an A slope with no plain-stack
    run). From method
    v2 on the density slope is taken within one exact depth value of one particle
    (shiftfit.density_slope_exact; the depth bins' slope stays as
    `density_slope_bins_ev`), and the surface is read apart by what it
    faces: `contact` voxels are a particle's own surface (own depth under
    1.08 um) within 1.1 um of another particle, `free` ones have none within
    3.4 um. A face that looks at a neighbour carries a neighbour term, not
    chemistry (paired within particles, +0.13 to +0.18 eV on a core-shell
    powder and -0.03 to -0.1 eV on an amorphous one), so a display shows the
    contact voxels grey and surface numbers are quoted for the free surface.
    The constants set in voxels mean the same um on finer voxels
    (shiftfit.per_bin4). Writes the map (NaN off it), the amplitude, the
    contact mask with each surface voxel's distance to another particle and
    every voxel's own depth, the particle table and the checks, and `views`:
    a slice, an xz plane and the mean of every column along z, which the
    figure shows."""
    ctx.project.reload()
    stack, path, voxel_um, air = _to_shift(ctx.project, p)
    lab, field = _labels(p.table)
    stamp = _stamp(path)
    E, keys = _energies(path)
    valid = valid_region(ctx.project, p.series, stack, voxel_um, p.z_margin_um, p.full_disk) & field
    n = int(lab.max()) + 1
    present = np.bincount(lab.ravel(), minlength=n) > 0
    present[0] = False
    inside = shiftfit.whole_inside(lab, valid, field)
    deq = shiftfit.d_eq(lab, voxel_um)
    size = np.bincount(lab.ravel(), minlength=n)
    # Density: the first energy's grey with the air at 0, by chem.correct's air rule on its stack.
    first = _read(path, keys[0], 0)
    gap, least, lean = air or (planeair.gap_vox(voxel_um), planeair.min_vox(voxel_um), None)
    around = planeair.air_mask(lab, valid, gap, field)
    ncm = table_ncm(p.table, n)
    filled, grey = _filled(lab, first, around, least, lean, ncm)
    counted = filled & ncm
    # A label with nothing under it is air from here on: not mapped, no neighbour, no part of the depth below the particles' surface.
    shown = inside & filled
    big = inside & counted & (deq >= p.big_um)
    lab = np.where(filled[lab], lab, 0)
    ctx.progress(0.03, "geometry")
    g = shiftfit.geometry(lab, n)
    m, labm, depth = g["mask"], g["lab"], g["depth"]
    rho_grey = grey[m]
    del grey
    fb = shiftfit.per_bin4(voxel_um)
    rim_vox, shell = shiftfit.RIM_VOX * fb, (shiftfit.SHELL_VOX[0] * fb, shiftfit.SHELL_VOX[1] * fb)
    V = np.empty((len(E), int(m.sum())), np.float32)
    V[0] = first[m]
    del first
    for i, k in enumerate(keys[1:], start=1):
        ctx.progress(0.05 + 0.25 * i / len(E), f"reading {E[i]:g} eV")
        V[i] = _read(path, k, 0)[m]
    if p.template is not None:
        at = np.array(p.template_ev if p.template_ev is not None else E, float)
        T, _ = shiftfit.template(at, np.array(p.template, float)[:, None])
        own = False
    else:
        use = inside & counted & (deq >= p.template_um)
        deep = use[labm] & (depth * voxel_um >= p.deep_um)
        cnt = np.bincount(labm[deep], minlength=n)
        S = np.stack([np.bincount(labm[deep], V[e][deep], minlength=n) for e in range(len(E))]) / np.maximum(cnt, 1)
        S = S[:, cnt >= shiftfit.MIN_ZONE]
        if not S.shape[1]:
            raise Refused(f"no particle of {p.template_um:g} um or more of series {p.series} is whole in the valid region with deep voxels: give a template")
        T, _ = shiftfit.template(E, S)
        own = True
    tpl = T(E)
    ctx.progress(0.35, "fitting the voxels")
    d, a = shiftfit.shift_fit_chunked(E, V, T)
    ctx.progress(0.8, "particles")
    zones = {"whole": np.ones(labm.size, bool), "interior": depth >= rim_vox, "rim": depth < rim_vox,
             "deep": depth * voxel_um >= p.deep_um}
    parts = shiftfit.zone_fits(E, V, labm, zones, T, n)
    del V
    ctx.progress(0.9, "checks")
    dip = shiftfit.surface_dipole(d, g, big, shell, interior=shiftfit.INTERIOR_VOX * fb)
    every = shiftfit.every_dipole(d, g, present & (deq >= p.big_um), {"whole": shown, "cut": filled & ~inside}, shell)
    df = shiftfit.fitted(d)
    ib = big[labm] & (depth >= rim_vox)
    medp = shiftfit.medians(rho_grey[ib], labm[ib], np.flatnonzero(big), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = rho_grey / np.where(medp[labm] > 0, medp[labm], np.nan)
    sel = big[labm] & np.isfinite(df) & (rho > 0.5) & (rho < 1.5)
    slope = shiftfit.density_slope_exact(df, rho, sel, labm, depth).get("all")
    slope_bins = shiftfit.density_slope(df, rho, sel, labm, depth, scale=fb).get("all")
    pore, wall = shiftfit.pores(rho, g, big, fb)
    slope_nw = shiftfit.density_slope_exact(df, rho, sel & ~wall, labm, depth).get("all")
    walls = shiftfit.wall_minus_body(d, rho, g, big, pore, wall, fb)
    deep_b = big[labm] & (depth >= rim_vox)
    capd = shiftfit.cap_depth(d, g, big, voxel_um)
    edge = (E >= p.edge_ev[0]) & (E <= p.edge_ev[1]) if p.edge_ev is not None else shiftfit.edge_energies(E, tpl)
    moved = _measured(ctx.project, p.series, p.table, E, n)
    pattern = None
    if moved is not None and edge.any() and (~edge).any():
        pattern = shiftfit.motion_pattern(d, g, big, voxel_um, moved[0][..., 0], moved[1], edge)
    again = (lambda raw: shiftfit.motion_pattern(raw, g, big, voxel_um, moved[0][..., 0], moved[1], edge)) if pattern is not None else None  # noqa: E731
    raw_slope = _raw_slope(ctx.project, p.series, p.table, valid, m, again) if p.corrected else None
    mapped = shown[labm]
    ctx.progress(0.93, "contact")
    other, own_depth = shiftfit.contact(lab, voxel_um)
    om, wm = other[m], own_depth[m].astype(np.float32)
    dm = df[mapped]
    good_d = dm[np.isfinite(dm)]
    it, rim, deep_ = (parts[k][big] for k in ("interior", "rim", "deep"))
    bt = dip["bottom_minus_top"]
    finite = lambda v: v[np.isfinite(v)]  # noqa: E731
    dest, seen = (f(ctx.project, p.series, p.corrected) for f in (shift_path, views_path))
    at = np.flatnonzero(m.ravel())[mapped]

    def on_grid(val: np.ndarray) -> np.ndarray:
        full = np.full(m.size, np.nan, np.float32)
        full[at] = val[mapped]
        return full.reshape(lab.shape)

    # BL7C v2's display rule: these voxels grey (the mapped particles' own surface within CONTACT_UM of another particle)
    touching = np.zeros(m.size, bool)
    touching[at[om[mapped] <= shiftfit.CONTACT_UM]] = True
    touching = touching.reshape(lab.shape)
    planes, views_at = views(on_grid(df), touching)
    res = ShiftResult(
        series=p.series,
        source=stamp,
        table=_stamp(Path(p.table)),
        corrected=p.corrected,
        energies_ev=E.tolist(),
        template=[float(x) for x in tpl],
        own_template=own,
        template_from="own" if own else p.template_from,
        voxels=int(mapped.sum()),
        failed=float(shiftfit.failed(d[mapped]).mean()) if mapped.any() else 0.0,
        particles=int(shown.sum()),
        dropped_particles=int((present & ~inside).sum()),
        dropped_voxels=int(size[present & ~inside].sum()),
        voxel_dE_ev=tuple(float(x) for x in np.percentile(good_d, (1, 50, 99))) if good_d.size else None,
        big=int(big.sum()),
        not_counted=int((inside & ~counted).sum()),
        empty=int((inside & ~filled).sum()),
        empty_voxels=int(size[inside & ~filled].sum()),
        interior_dE_ev=float(np.median(finite(it))) if finite(it).size else None,
        interior_sd_ev=float(np.std(finite(it))) if finite(it).size else None,
        rim_minus_deep_ev=float(np.median(finite(rim - deep_))) if finite(rim - deep_).size else None,
        bottom_minus_top_ev=(bt["mean"], bt["se"], bt["n"]) if bt["n"] else None,
        cap_ev=(dip["cap"]["mean"], dip["cap"]["se"]) if dip["cap"]["n"] else None,
        every_dipole=every,
        density_slope_ev=(slope["per10"], slope["se"], slope["particles"]) if slope else None,
        density_slope_no_walls_ev=(slope_nw["per10"], slope_nw["se"], slope_nw["particles"]) if slope_nw else None,
        density_slope_bins_ev=(slope_bins["per10"], slope_bins["se"], slope_bins["particles"]) if slope_bins else None,
        wall_minus_body_ev=(walls["median"], walls["n"], walls["particles"]) if walls["median"] is not None else None,
        pore_fraction=float(pore.sum() / deep_b.sum()) if deep_b.any() else None,
        cap_depth=capd,
        edge_ev=E[edge].tolist(),
        motion_pattern=pattern,
        v1_checks=shiftfit.v1_checks(capd, pattern, (slope["per10"], slope["se"], slope["particles"]) if slope else None, raw_slope) if p.bl7c_v1 else None,
        raw_A_slope=raw_slope,
        contact_share=shiftfit.contact_share(g, mapped, big, om, wm) if mapped.any() else None,
        surface_ev=shiftfit.surface_split(df, g, big, om, wm, voxel_um),
        contact=shiftfit.contact_table(df, a, g, big, om, wm, voxel_um),
        views=str(seen),
        views_at=views_at,
        artifacts=[str(dest), str(seen)],
    )
    shape = lab.shape
    with written(dest) as part, h5py.File(part, "w") as out:
        out["energies"] = E
        out["template"] = tpl
        for k, val in (("dE", df), ("amplitude", a)):
            out.create_dataset(k, data=on_grid(val), compression="lzf", chunks=(1, *shape[1:]))
        out.create_dataset("valid", data=valid.astype(np.uint8), compression="lzf")
        out.create_dataset("contact", data=touching.astype(np.uint8), compression="lzf", chunks=(1, *shape[1:]))
        out.create_dataset("other_um", data=other, compression="lzf", chunks=(1, *shape[1:]))  # inf: not a particle's own surface; 99: none near
        out.create_dataset("own_depth_um", data=own_depth.astype(np.float32), compression="lzf", chunks=(1, *shape[1:]))
        labs = np.flatnonzero(present)
        out["label"] = labs
        out["d_eq"] = deq[labs]
        out["inside"] = inside[labs].astype(np.uint8)
        out["mapped"] = shown[labs].astype(np.uint8)
        out["z"], out["y"], out["x"] = (g["com"][labs, q] for q in range(3))
        for k, x in parts.items():
            out[f"dE_{k}"] = x[labs]
        out["dipole_profile"] = np.array(dip["profile_mean"])
        out.attrs["meta"] = json.dumps(res.model_dump(mode="json", exclude={"artifacts"}) | {"surface_dipole": dip})
        out.attrs["params"] = p.model_dump_json(exclude={"overwrite"})
    save_h5(seen, res.model_dump(mode="json", exclude={"artifacts"}), **planes)
    return res
