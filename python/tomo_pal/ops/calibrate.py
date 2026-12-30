"""Laminography 3D-XANES: what the steps between energy.stack and
chem.correct share. A series measured more than once takes chem.place and
chem.repeats there (`place`), and chem.correct then reads the average
(`source` repeats). Each reads the series' stack and particle table and
leaves its own in its one place, in energy.stack's layout."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from pydantic import Field
from scipy import ndimage

from tomo_pal import Refused
from tomo_pal.ops import planeair, shiftfit
from tomo_pal.ops.correct import ValidParams, _checked_table, _energies, _labels, table_ncm, valid_region
from tomo_pal.ops.energy import StackResult, _stamp, stacked
from tomo_pal.ops.registry import InPath, Result
from tomo_pal.project import Project, Tag


class CalParams(ValidParams):
    series: Tag
    table: InPath  # particles.table of the series' stack: its particles' labels on the stack's voxels
    air_gap_vox: int | None = Field(None, ge=1)  # air: this far from every particle; default 2.16 um
    air_min_vox: int | None = Field(None, ge=1)  # a height with no more air takes its neighbours' level; default 146 um^2


class CalResult(Result):
    series: str
    stack: tuple[int, int]  # the series' stack file's mtime_ns and size as read: the grid
    table: tuple[int, int]  # the particle table's: the labels
    source: str  # the step it was made from
    source_stamp: tuple[int, int]  # its file's
    energies_ev: list[float]
    layer_slope: tuple[float, float] = planeair.FLAT  # dz/dy and dz/dx of the particle layer, along which the air is brought to 0; (0, 0): slice by slice
    # What the air said of the plane through the particles' centres (planeair.slope): its slope (`plane`), how far off 0 the air lies by a level
    # `per_slice` and by levels `along` it. None: no plane, or no air, to ask.
    layer_air: dict | None = None
    particles: int  # labels whole in the valid region, NCM by the table and with grey under them: those the checks read
    left_out: int = 0  # whole labels not counted: not NCM by the table, or no grey under them (shiftfit.filled)


def to_calibrate(project: Project, p: CalParams) -> tuple[StackResult, Path, float, tuple[int, int]]:
    """The series' stack and its file, the table's voxel and stamp; refused
    while one is missing or not of the others: at a submit and again at the
    run."""
    info, grid = stacked(project, p.series)
    _, keys = _energies(grid)
    with h5py.File(grid, "r") as h:
        shape = h[f"reconstructions/{keys[0]}"].shape
    voxel_um, tstamp = _checked_table(project, p.series, p.table, shape)
    return info, grid, voxel_um, tstamp


class Setup:
    """What the ops share: the series' stack and grid, the labels, the
    valid region, the air and the whole particles."""

    def __init__(self, project: Project, p: CalParams):
        self.info, self.grid, self.voxel_um, self.tstamp = to_calibrate(project, p)
        self.lab, field = _labels(p.table)
        self.E, self.keys = _energies(self.grid)
        self.valid = valid_region(project, p.series, self.info, self.voxel_um, p.z_margin_um, p.full_disk) & field
        self.gap = p.air_gap_vox if p.air_gap_vox is not None else planeair.gap_vox(self.voxel_um)
        self.least = p.air_min_vox if p.air_min_vox is not None else planeair.min_vox(self.voxel_um)
        self.air = planeair.air_mask(self.lab, self.valid, self.gap, field)
        lowest = int(np.argmin(self.E))
        self.slope, self.said = planeair.slope(self.lab, self.read(lowest), self.air, self.least)
        self.series = p.series
        # The particles the checks read: whole in the valid region, NCM by the table and with grey under the label.
        self.inside = inside = shiftfit.whole_inside(self.lab, self.valid, field)
        n = len(inside)
        m = self.lab > 0
        ncm = table_ncm(p.table, n)
        try:
            filled = shiftfit.filled(self.lab[m], self.zeroed(lowest)[0][m], n, ncm)
        except Refused:  # no air to set the grey against: every label holds material, the table's flag alone counts
            filled = np.bincount(self.lab.ravel(), minlength=n) > 0
            filled[0] = False
        counted = filled & ncm
        # A label with nothing under it is air, as in chem.shift: no particle the checks read, no part of the depth below the particles' surface.
        self.filled = filled
        self.depth = ndimage.distance_transform_edt(filled[self.lab]).astype(np.float32)
        self.whole = inside & counted
        self.left_out = int((inside & ~counted).sum())

    def read(self, i: int) -> np.ndarray:
        """Energy `i` of the stack."""
        with h5py.File(self.grid, "r") as h:
            return np.nan_to_num(np.asarray(h[f"reconstructions/{self.keys[i]}"][()], np.float32))

    def zeroed(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Energy `i` (`read`) with the air at 0 along the layer (planeair),
        and the levels taken off."""
        return self.level(self.read(i), self.air)

    def level(self, v: np.ndarray, air: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Volume `v` on this grid with its `air` at 0 along the layer, and
        the levels taken off."""
        try:
            return planeair.zeroed(v, air, self.least, self.slope)
        except ValueError:
            raise Refused(f"no slice of series {self.series}'s stack, or height along its layer, has more than {self.least} air voxels {self.gap} from every particle") from None

    def base(self) -> dict:
        return dict(series=self.series, stack=_stamp(self.grid), table=self.tstamp, source="stack", source_stamp=_stamp(self.grid),
                    energies_ev=self.E.tolist(), layer_slope=self.slope, layer_air=self.said, particles=int(self.whole.sum()), left_out=self.left_out)


def write_record(out: h5py.File, E: np.ndarray, res: Result, p: CalParams, **arrays: np.ndarray) -> None:
    out["energies"] = E
    for k, a in arrays.items():
        out.create_dataset(k, data=a, compression="lzf")
    out.attrs["meta"] = json.dumps(res.model_dump(mode="json", exclude={"artifacts"}))
    out.attrs["params"] = p.model_dump_json(exclude={"overwrite"})
