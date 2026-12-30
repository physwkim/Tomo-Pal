"""Light the optics add to every pixel of a laminography 3D-XANES scan
(BL7C's uniform light step of 2026-12-19): a fraction of the open beam,
taken off the projections and the flats before the flat-field.

A thick sample's darkest rays reach the detector with a few per cent of the
open beam, so light that does not go through the sample (scatter in the
scintillator and the optics) is a large share of them, most at the white
line, where the sample is darkest: the white line is squashed in the dark
rays and the edge reads shifted. On BL7C's thick core-shell sample
(transmission 0.05 at the top energy) taking 0.2 % of the open beam off
raised the deep white line of the particles from 1.414 to 1.63 of the edge
jump, more than halved the voxels whose fit fails (1.88 -> 0.68 %) and
halved the slope of the edge shift against density (0.050 -> 0.025 eV per
+10 %); on a thin one (0.19) it changed nothing (map mean +0.245 -> +0.245
eV, fit fails 0.65 -> 0.62 %): the known answer it was adopted on. The
0.2 % is a bound from the darkest pixels, not a measured constant, and
explains about half of the squash.

A frame's pixel loses `fraction` x the mean dark-subtracted flat; so does
each flat frame, so T = (D - g) / (W - g). No pixel loses more than
1 - KEEP of its signal over the dark: the pixels so held are counted.

A fit template made from data before this step must not be used after it:
the step changes the white line's height, and the old template reads the
new map low (0.23 eV on the sample above)."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from pydantic import Field

from tomo_pal import Exists, Refused, dxchange, scans
from tomo_pal.artifacts import staged
from tomo_pal.dispatch import Context, refuse_record
from tomo_pal.ops.curve import LIGHT, _apply_out, _copied, _moved_from, lit_from
from tomo_pal.ops.registry import OptOutPath, OutputParams, Params, Result, op
from tomo_pal.ops.scan import _import_lock, _put, _relative
from tomo_pal.project import Marks, Project, ProjectFile, Scan, Tag, holds_file

KEEP = 0.3  # a pixel keeps this share of its signal over the dark at least
CHUNK = 16  # frames read at once: about 0.7 GB of work at 2048 x 2048


def added_light(flat: np.ndarray, fraction: float) -> np.ndarray:
    """What every frame loses: `fraction` of the mean dark-subtracted flat
    `flat` [rows, cols], 0 where it is not positive."""
    return (float(fraction) * np.maximum(np.asarray(flat, np.float64), 0)).astype(np.float32)


def subtracted(frames: np.ndarray, dark: np.ndarray, light: np.ndarray, keep: float = KEEP) -> tuple[np.ndarray, int]:
    """Frames `frames` [n, rows, cols] less `light`, none under the mean dark
    `dark` + `keep` of its signal over it, nor under itself where it has none
    (below the dark), in their own dtype; and the pixels over the dark held
    at `keep`."""
    x = frames.astype(np.float32)
    floor = x - dark[None]
    some = floor > 0
    floor *= np.float32(keep)
    floor += dark[None]
    np.minimum(floor, x, out=floor)
    x -= light[None]
    low = x < floor
    np.copyto(x, floor, where=low)
    del floor
    if np.issubdtype(frames.dtype, np.integer):
        r = np.iinfo(frames.dtype)
        np.rint(x, out=x)
        np.clip(x, r.min, r.max, out=x)
    return x.astype(frames.dtype), int((low & some).sum())


class LightParams(OutputParams):
    tag: str  # a series' scan at one energy
    new_tag: Tag  # the scan less the added light: it takes the energy's place in the series
    fraction: float = Field(gt=0, lt=0.2)  # of the open beam; no default: BL7C's 0.002 is a bound for its setup, not a constant
    keep: float = Field(KEEP, gt=0, le=1)  # a pixel keeps this share of its signal over the dark at least
    out: OptOutPath = None  # default h5/<new_tag>_bin<bin>.h5


class LightResult(Result):
    tag: str
    h5: str
    source: str
    series: str
    energy_ev: float
    fraction: float
    keep: float
    light_counts: float  # the median of what a lit pixel lost, counts
    frames: int
    flats: int
    floored_frames: float  # share of the projections' pixels held at `keep`
    floored_flats: float
    center_px: float | None  # the source's, kept: no frame moves


def _scan(project: Project, p: LightParams) -> tuple[Scan, Path]:
    project.reload()
    scan, path = scans.find(project, p.tag)
    if lit_from(path) is not None:
        raise Refused(f"scan {p.tag} is already less the added light")
    if scan.series is None:
        raise Refused(f"scan {p.tag} is in no energy series")
    if p.new_tag == p.tag:
        raise Refused(f"new_tag: scan {p.tag} keeps the measured frames; name the scan less the added light")
    if p.new_tag == _moved_from(path):
        raise Refused(f"new_tag: scan {p.new_tag} keeps the original frames {p.tag}'s were moved from; name the scan less the added light")
    return scan, path


def _bind(p: LightParams, project: Project) -> LightParams:
    _scan(project, p)
    return p


@op(
    "energy.light",
    cost="job",
    params=LightParams,
    result=LightResult,
    default_out=_apply_out,
    bind=_bind,
    writes_scan="new_tag",
    xanes=True,
    scans=("tag",),
)
def light(ctx: Context, p: LightParams) -> LightResult:
    """Write series scan `tag` as new scan `new_tag` less the light the
    optics add to every pixel; `new_tag` takes `tag`'s place in the series.
    Every projection and every flat frame loses `fraction` of the mean
    dark-subtracted flat (BL7C's bound: 0.002 of the open beam at 2 mm), so the
    transmission is (D - g) / (W - g); no pixel loses more than 1 - `keep` of
    its signal over the dark, and `floored_frames` is the share of the
    projections' pixels held there (BL7C: 0.74 % at the white line of a
    sample of transmission 0.05, none on one of 0.19). THE PROJECTIONS
    CHANGE HERE: the file's record names the
    source scan, the fraction and the pixels held, and keeps the light image.
    Darks, angles, the center and what was decided of the scan are copied: no
    frame moves, so run it on the aligned scan of each energy's final and
    reconstruct with that final's center and recipe; a registration measured
    on the plain finals then holds for these. A scan this op wrote is
    refused. What it is for: the darkest rays of a
    thick sample carry the white line squashed by this light; on a thin
    sample it changes nothing (BL7C's known answer). The spectrum fit's
    template must be made from the stacks of these scans (chem.shift's own
    template does that): one made before this step reads the map low."""
    scan, path = _scan(ctx.project, p)

    def place(f: ProjectFile) -> Scan:
        cur = f.find_scan(p.tag)
        if cur is None or (cur.series, cur.energy_ev) != (scan.series, scan.energy_ev):
            raise Refused(f"scan {p.tag} left series {scan.series} at {scan.energy_ev:g} eV while its frames were written")
        old = f.find_scan(p.new_tag)
        if old is not None and old is not cur and old.series is not None:
            raise Refused(f"new_tag: scan {p.new_tag} is series {old.series}'s at {old.energy_ev:g} eV")
        return cur

    out = Path(p.out)
    with _import_lock(ctx, p.new_tag):
        if ctx.project.reload().find_scan(p.new_tag) and not p.overwrite:
            raise Exists(f"scan {p.new_tag}")
        refuse_record(ctx.project, "out", out, {p.new_tag})
        place(ctx.project.data)
        with staged(out) as part:
            with h5py.File(path, "r") as src, h5py.File(part, "w") as dst:
                ex0 = src["exchange"]
                if any(k not in ex0 or not ex0[k].shape[0] for k in ("data_white", "data_dark")):
                    raise Refused(f"scan {p.tag} has no flat or no dark frames")
                ex = _copied(src, dst, {"data", "data_white"})
                dark = ex0["data_dark"][()].astype(np.float32).mean(0)
                g = added_light(ex0["data_white"][()].astype(np.float32).mean(0) - dark, p.fraction)
                held, total = {}, {}
                n_all = ex0["data"].shape[0] + ex0["data_white"].shape[0]
                done = 0
                for name in ("data", "data_white"):
                    s = ex0[name]
                    d = ex.create_dataset(name, s.shape, s.dtype, chunks=s.chunks, compression=s.compression)
                    for k, v in s.attrs.items():
                        d.attrs[k] = v
                    held[name] = 0
                    for i in range(0, s.shape[0], CHUNK):
                        x, low = subtracted(s[i : i + CHUNK], dark, g, p.keep)
                        d[i : i + CHUNK] = x
                        held[name] += low
                        done += x.shape[0]
                        ctx.progress(0.95 * done / n_all, f"{done}/{n_all} frames")
                    total[name] = int(np.prod(s.shape))
                frames, flats = int(ex0["data"].shape[0]), int(ex0["data_white"].shape[0])
                mark = {
                    "source": p.tag,
                    "moved_from": _moved_from(path),  # the frames lit were moved from this scan's: None, they were not
                    "fraction": p.fraction,
                    "keep": p.keep,
                    "projections_changed": True,
                    "floored_frames": held["data"],
                    "floored_flats": held["data_white"],
                }
                r = dxchange.record(dst, LIGHT, write=True)
                r.attrs[LIGHT] = json.dumps(mark)
                r.create_dataset("light", data=g, compression="gzip")
            h5 = _relative(ctx, p.out)
            entry = Scan(
                tag=p.new_tag,
                kind=scan.kind,
                raw=scan.raw,
                h5=h5,
                bin=scan.bin,
                group=scan.group,
                series=scan.series,
                energy_ev=scan.energy_ev,
                center_px=scan.center_px,
                decisions=list(scan.decisions),
            )

            def mutate(f: ProjectFile) -> None:
                cur = place(f)
                # What was decided of `tag` while its frames were written goes with them.
                put.append(entry.model_copy(update={"group": cur.group, "center_px": cur.center_px, "decisions": list(cur.decisions)}))
                cur.series = cur.energy_ev = None
                _put(f, put[-1], p.overwrite)

            put: list[Scan] = []
            ctx.project.commit(mutate, {out: part})
    return LightResult(
        tag=p.new_tag,
        h5=h5,
        source=p.tag,
        series=scan.series,
        energy_ev=scan.energy_ev,
        fraction=p.fraction,
        keep=p.keep,
        light_counts=float(np.median(g[g > 0])) if (g > 0).any() else 0.0,
        frames=frames,
        flats=flats,
        floored_frames=held["data"] / max(total["data"], 1),
        floored_flats=held["data_white"] / max(total["data_white"], 1),
        center_px=put[-1].center_px,
        artifacts=[p.out],
    )


class StateLightParams(Params):
    tag: str  # a scan whose file is gone, its marks recorded by no commit
    fraction: float | None = Field(gt=0, lt=0.2)  # what energy.light took off its frames; None: none
    keep: float = Field(KEEP, gt=0, le=1)  # the keep it took it off with


class StateLightResult(Result):
    tag: str
    light: tuple[float, float] | None  # (fraction, keep); None: none taken off


@op("energy.state_light", cost="instant", params=StateLightParams, result=StateLightResult, xanes=True)
def state_light(ctx: Context, p: StateLightParams) -> StateLightResult:
    """State the light energy.light took off scan `tag`'s frames, `fraction`
    and `keep`, or none (fraction None), where its file is gone before any
    commit recorded its marks: a project an earlier version kept, whose
    files were deleted before this version opened it. energy.register and
    chem.place take such a scan as having had none taken off and name it
    (light_taken_as_none) until it is stated; stated, it may be stated
    again. Refused where a commit recorded what its file's marks say or its
    file is there: they are read from that."""
    light = None if p.fraction is None else (p.fraction, p.keep)

    def mutate(f: ProjectFile) -> None:
        s = f.find_scan(p.tag)
        if s is None:
            raise Refused(f"no scan {p.tag}")
        if s.marks is not None and not s.marks.stated:
            raise Refused(f"scan {p.tag}'s marks are recorded from its file: what they say stands")
        there = holds_file(path := ctx.project.work_dir / s.h5)
        if there is None:
            raise Refused(f"scan {p.tag}'s file {path} may be there, which a stat of it cannot tell: make its directories searchable")
        if there:
            raise Refused(f"scan {p.tag}'s file {path} is there: its marks are read from it")
        s.marks = Marks(light=light, stated=True)

    ctx.project.commit(mutate)
    return StateLightResult(tag=p.tag, light=light)
