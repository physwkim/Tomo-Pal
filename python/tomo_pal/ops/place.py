"""A laminography 3D-XANES series measured more than once without the sample
taken off (BL7C's chain of 2026-12-22): each repeat put on the series' grid
particle by particle (chem.place) and averaged with the series voxel by voxel
(chem.repeats); then chem.correct and chem.shift go on as for one scan.
`repeats` holds the maths.

A repeat is another series of the same project: the same energies, the same
light taken off its scans (energy.light), reconstructed as this one's. It
needs neither energy.register nor energy.stack: each of its energies is
registered to the series' own volume of that energy, which looks the same."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from pydantic import BaseModel, Field, field_validator
from scipy import ndimage

from tomo_pal import Refused, _core, scans
from tomo_pal.artifacts import load_h5, written
from tomo_pal.dispatch import Context
from tomo_pal.ops import drift, repeats, shiftfit, source
from tomo_pal.ops.calibrate import CalParams, CalResult, Setup, to_calibrate, write_record
from tomo_pal.ops.energy import (
    STACK_ROWS,
    Registered,
    RegisterResult,
    _carried,
    _held,
    _Reference,
    _refuse_mixed_light,
    _stamp,
    read_at,
    register_path,
    slabs_of,
)
from tomo_pal.ops.registry import LAMINO, op
from tomo_pal.ops.scan import _relative
from tomo_pal.ops.volume import _seen, provenance
from tomo_pal.project import Project, Scan, Tag

PLACING = 4  # energies placed at a time, of a stack of PLACING_VOXELS and less
PLACING_VOXELS = 60_000_000
MATCHED_MIN = 0.5  # share of the big particles that find themselves in a repeat of the same place
HOW_ONLY = ("backend", "nsino_per_chunk")  # a recipe's fields that say how a volume was made, not what it is
INTERIOR_UM = 0.81  # a particle's interior, where sharpness is read against: this deep and more (1.5 voxels of 0.54 um)


# ------------------------------------------------------------------- chem.place
class PlaceParams(CalParams):
    repeat: Tag  # the series of the same place measured again
    match_ev: float = Field(0.1, gt=0)  # a repeat's energy is the series' nearest within this: nothing takes what they differ by out (BL7C's repeats: 0.05 eV and less)
    line: bool = True  # a particle's shift is the straight line over the energies through its own; False: each energy's own, where they were not measured in order
    reach_um: float = Field(drift.REACH_UM, gt=0)  # neighbours a small, badly matched or odd particle takes the median of
    max_shift_vox: float | None = Field(None, gt=0)  # a particle's match gives up past this; default 2.16 um (4 voxels of 0.54 um)
    fit_min: float = Field(drift.FIT_MIN, ge=0, lt=1)  # r^2 of a particle's match for its shift to count
    finals: dict[str, str] | None = None  # by tag, the repeat's final volumes; default: those recorded at the submit


class Placed(BaseModel):
    """One energy of the repeat on the series' grid."""

    tag: str
    energy_ev: float  # the repeat's own
    volume: str  # its final volume
    stamp: tuple[int, int]  # the volume's mtime_ns and size as read
    shift_vox: tuple[float, float, float]  # (x, y, z): what the middle of the band lies off the series' volume of that energy by
    scale: float
    turn_deg: float
    residual_vox: float | None  # RMS of the shifts blocks held out of that still find: the particles' own motion; None: too few blocks
    matched: float  # share of the big particles matched, of those what every projection of the repeat saw holds
    grey: float  # the spread of a matched big particle's grey over that in the series, median: 1 where both were measured and reconstructed alike
    shift_rms_vox: tuple[float, float, float]  # (z, y, x): what the particles are moved by past it
    left_rms_vox: tuple[float, float, float]  # ... and what the big ones' own measured shifts are off that by


class PlaceResult(CalResult):
    repeat: str
    scans: list[Placed]  # one per energy of the series, in its order
    breaks_ev: list[float]  # the energies before which the whole layer jumped against the series: the lines break there
    sources: dict[str, int]  # shifts over the energies, by where they came from (repeats.SOURCES)
    covered: float  # share of the labelled voxels the repeat measured at every energy
    light_taken_as_none: list[str] = []  # scans of either series whose light no commit recorded, their files gone (`scans.known_marks`): energy.state_light states it


def _recipe(path: Path) -> dict | None:
    """What volume `path` was reconstructed by, tomoxide's defaults filled in,
    less HOW_ONLY; None where its provenance does not say (scan.adopt's)."""
    prov = provenance(path)
    if "recipe" not in prov:
        return None
    return {k: v for k, v in json.loads(_core.recipe_config(prov["recipe"])).items() if k not in HOW_ONLY}


def _again(project: Project, p: PlaceParams, energies_ev: list[float], tags: list[str]) -> tuple[list[Scan], list[Path], list[str]]:
    """Per energy of the series, scan and final volume of the repeat's
    measurement of it, and the scans of either series taken as having had no
    light taken off (`_refuse_mixed_light`); refused while one is missing, is another shape or bin
    than the series' or made by another recipe, or the two series' frames were
    not corrected alike."""
    if p.repeat == p.series:
        raise Refused(f"series {p.series} is no repeat of itself")
    members = [s for s in project.data.scan if s.series == p.repeat]
    if not members:
        raise Refused(f"no series {p.repeat}: tag the scans that measured the place again as one series with energy.series")
    out = []
    for e in energies_ev:
        s = min(members, key=lambda s: abs(s.energy_ev - e))
        if abs(s.energy_ev - e) > p.match_ev:
            raise Refused(f"series {p.repeat} has no energy within {p.match_ev:g} eV of series {p.series}'s {e:g} eV")
        if s in out:
            raise Refused(f"scan {s.tag} of series {p.repeat} is the nearest to two energies of series {p.series}: give a smaller match_ev")
        out.append(s)
    if p.finals is not None and set(p.finals) != {s.tag for s in out}:
        raise Refused(f"series {p.repeat} measured {', '.join(s.tag for s in out)} again, not the scans submitted: submit it again")
    vols = [scans.submitted_final(project, s, None if p.finals is None else p.finals[s.tag]) for s in out]
    own = [next(s for s in project.data.scan if s.tag == t) for t in tags]
    gone = _refuse_mixed_light(project, f"{p.series} and its repeat {p.repeat}", [*own, *out])
    for s, t, v in zip(own, out, vols):
        a, b = scans.final_of(project, s), v
        with h5py.File(a, "r") as h, h5py.File(b, "r") as g:
            made = [(k["exchange/data"].shape, provenance(f).get("bin", c.bin)) for k, f, c in ((h, a, s), (g, b, t))]
        if made[0] != made[1]:
            raise Refused(f"scan {t.tag}'s final volume is {made[1][0]} at bin {made[1][1]}; scan {s.tag}'s is {made[0][0]} at bin {made[0][1]}")
        x, y = _recipe(a), _recipe(b)
        if x is not None and y is not None and x != y:
            off = ", ".join(f"{k} {y.get(k)} against {x.get(k)}" for k in sorted(x.keys() | y.keys()) if x.get(k) != y.get(k))
            raise Refused(f"scan {t.tag}'s final volume was reconstructed by another recipe than scan {s.tag}'s: {off}")
    return out, vols, gone


def _to_place(project: Project, p: PlaceParams) -> tuple[RegisterResult, list[Scan], list[Path], list[str]]:
    project.reload()
    to_calibrate(project, p)
    r, _ = _held(project, p.series)
    return r, *_again(project, p, [e.energy_ev for e in r.scans], [e.tag for e in r.scans])


def _bind_place(p: PlaceParams, project: Project) -> PlaceParams:
    _, again, vols, _ = _to_place(project, p)
    return p.model_copy(update={"finals": {s.tag: str(v) for s, v in zip(again, vols)}})


class _Energy:
    """One energy of the repeat and the way to it from the stack's voxels:
    the series' registration of the energy, then the repeat's onto it."""

    def __init__(self, s: Setup, r: RegisterResult, field: np.ndarray, i: int, scan: Scan, vol: Path, own: Path, full_disk: bool, project: Project):
        self.box, self.lattice, self.e, self.field, self.vol = s.info.box, r.lattice, r.scans[i], field, vol
        blank = Registered(tag=scan.tag, energy_ev=scan.energy_ev, volume=str(vol), stamp=_stamp(vol), matrix=(1, 0, 0, 0, 1, 0, 0, 0, 1), offset=(0, 0, 0),
                           scale=1, turn_deg=0, particles=0, bend_vox=0, shift_vox=(0, 0, 0), residual_vox=None, state="registered")
        with h5py.File(own, "r") as h, h5py.File(vol, "r") as g:
            self.to = _Reference(h["exchange/data"], r.z).again(g["exchange/data"], blank, f"scan {scan.tag}'s")
            self.shape = g["exchange/data"].shape
        *_, lateral, radius = _seen(project, vol, scan.tag, None, None)
        self.radius = np.where(np.array(radius) < lateral - 1e-6, -1.0, radius) if full_disk else np.array(radius)

    def carry(self, p, moved: np.ndarray | None = None) -> np.ndarray:
        """The (z, y, x) voxels of the repeat's volume that the reference's
        voxels `p` lie at, read at p less what the particles moved by."""
        q = np.stack([np.asarray(a, float) for a in p])
        if moved is not None:
            q = q - moved[(slice(None), *(a - b for a, (b, _) in zip(p, self.box)))]
        q = _carried(self.e, self.lattice, self.field, q)
        return _carried(self.to, self.lattice, np.zeros((3, 1, 1, 1), np.float32), q)

    def read(self, moved: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The repeat on the stack's grid, resampled once, and which of its
        voxels every projection of the repeat saw."""
        shape = tuple(b - a for a, b in self.box)
        v, seen = np.empty(shape, np.float32), np.empty(shape, bool)
        nz, ny, nx = self.shape
        with h5py.File(self.vol, "r") as h:
            for a in range(0, shape[0], STACK_ROWS):
                b = min(shape[0], a + STACK_ROWS)
                rows = [(self.box[0][0] + a, self.box[0][0] + b), *self.box[1:]]
                v[a:b] = read_at(h["exchange/data"], rows, lambda p: self.carry(p, moved))
                for part, p in slabs_of(rows):
                    q = self.carry(p, moved)
                    z = np.rint(q[0]).astype(int)
                    seen[a:b][part] = (z >= 0) & (z < nz) & (np.hypot(q[1] - ny / 2, q[2] - nx / 2) <= self.radius[np.clip(z, 0, nz - 1)])
        return np.nan_to_num(v), seen


@op(
    "chem.place",
    cost="job",
    params=PlaceParams,
    result=PlaceResult,
    also_writes=lambda p, project: ([], [source.repeat_path(project, p.series, p.repeat)]),
    bind=_bind_place,
    kinds=LAMINO,
    xanes=True,
    reads=lambda p, project: [*source.reads(project, p.series), *(p.finals or {}).values()],
    scans=(),
)
def place(ctx: Context, p: PlaceParams) -> PlaceResult:
    """Series `repeat`, series `series` measured again without the sample
    taken off, put on that series' grid particle by particle, for
    chem.repeats. Its scans had the same light
    taken off (energy.light) and have final volumes made as the series', by
    the same recipe from as many angles (`grey`); it is neither registered nor
    stacked itself.
    Per energy of the series (the repeat's is the nearest within `match_ev`),
    volume against volume of the one energy, so the contrast is the same: a
    shift, small turn and magnification of the whole layer by the phases of
    its blocks (`residual_vox`: what blocks held out of the fit still find,
    the single particles' motion); then each particle of `table` by its own
    rigid shift on its cell, as chem.correct matches between energies. Two
    runs of BL7C's thick core-shell sample differ by 0.13-0.25 voxel (z) and
    0.07-0.19 (y, x) rms particle by particle, single ones by a voxel and
    more. One energy's shift carries 0.1-0.2 voxel of noise: with `line` a
    particle takes the straight line over the energies through its own
    (broken where the whole layer jumped, `breaks_ev`), then a particle under
    2.5 um, badly matched or, under 5 um, far off its neighbours takes the
    median of theirs within `reach_um`. `line` false keeps each energy's own:
    for runs whose energies were not measured in order. Every voxel is
    resampled once, from the repeat's final volume, by a cubic spline.
    Refused where, of the particles of 5 um and more in what every projection
    of the repeat saw, under half find themselves in it: it is not of the same
    place. Written in energy.stack's layout under the series' energies, with
    `covered` (the voxels every projection of the repeat saw, at every energy)."""
    r, again, vols, gone = _to_place(ctx.project, p)
    s = Setup(ctx.project, p)
    fields = load_h5(register_path(ctx.project, p.series))[1]["field"]
    nE, n = len(s.E), len(s.inside)
    d_um = shiftfit.d_eq(s.lab, s.voxel_um)
    present = np.bincount(s.lab.ravel(), minlength=n) > 0
    present[0] = False
    solid = present & s.filled
    ids = np.flatnonzero(solid)
    com = np.full((n, 3), np.nan)
    if n > 1:
        com[1:] = np.array(ndimage.center_of_mass(s.lab > 0, s.lab, np.arange(1, n)))
    # A label with nothing under it is air: no cell of its own, which would keep the edge of the particle it touches where it was.
    own, rest = drift.cells(np.where(solid[s.lab], s.lab, 0), s.inside, s.valid)
    zones = own + rest
    fb = shiftfit.per_bin4(s.voxel_um)
    smax = p.max_shift_vox if p.max_shift_vox is not None else drift.MAX_SHIFT_UM / s.voxel_um
    big = solid & (d_um >= repeats.BIG_UM)
    big = big if big.any() else solid
    workers = max(1, min(PLACING, PLACING * PLACING_VOXELS // s.lab.size))

    def measured(i: int) -> tuple[_Energy, dict[str, np.ndarray]]:
        at = _Energy(s, r, fields[i], i, again[i], vols[i], ctx.project.work_dir / r.scans[i].volume, p.full_disk, ctx.project)
        v, seen = at.read()
        A, _ = s.zeroed(i)
        B, _ = s.level(v, s.air & seen)
        return at, drift.particle_shifts(A, B, np.where(seen, zones, 0), ids, n, smooth=drift.SMOOTH_VOX * fb, smax=smax)

    S, ok, r2, gain = np.full((nE, n, 3), np.nan, np.float32), np.zeros((nE, n), bool), np.zeros((nE, n), np.float32), np.full((nE, n), np.nan, np.float32)
    ways: list[_Energy] = []
    with ThreadPoolExecutor(workers) as pool:
        try:
            for i, (at, m) in enumerate(pool.map(measured, range(nE))):
                ctx.progress(0.7 * (i + 1) / nE, f"particle shifts at {s.E[i]:g} eV")
                S[i], ok[i], r2[i], gain[i] = m["shift"], m["ok"], np.nan_to_num(m["r2"]), m["gain"]
                ways.append(at)
        except BaseException:
            pool.shutdown(cancel_futures=True)  # a cancel raises here: the energies still queued are not run
            raise
        # A particle with a shift, taken or given up, had the voxels to be matched; one off the repeat's disk or in the caps says nothing about it.
        there = big & np.isfinite(S).all(2)
        found = there & ok & (r2 >= p.fit_min)
        matched = found.sum(1) / np.maximum(there.sum(1), 1)
        if matched.min() < MATCHED_MIN:
            i = int(np.argmin(matched))
            raise Refused(
                f"of series {p.series}'s {int(big.sum())} big particles {int(there[i].sum())} lie in what every projection of scan {again[i].tag} of series {p.repeat} saw "
                f"and {int(found[i].sum())} find themselves in it, at {s.E[i]:g} eV: it does not show the same place"
            )
        at = repeats.breaks(S, ok, big, com, fb) if p.line else []
        L = repeats.over_energies(S, ok, at, fb) if p.line else S
        # The match's gain alone reads under 1 by the noise of the volume it is fitted to; over r the two noises stand alike.
        spread = gain / np.sqrt(np.maximum(r2, 1e-6))
        used, src = np.zeros_like(S), np.zeros((nE, n), np.int8)
        for i in range(nE):
            use, src[i] = repeats.settled(L[i], ok[i], r2[i], np.where(solid, d_um, 0), com * s.voxel_um, p.reach_um, p.fit_min, fb)
            used[i] = use
        dest = source.repeat_path(ctx.project, p.series, p.repeat)
        covered = np.ones(s.lab.shape, bool)
        with written(dest) as part, h5py.File(part, "w") as out:
            g = out.create_group("reconstructions")
            for a in range(0, nE, workers):
                some = range(a, min(nE, a + workers))
                for i, (v, seen) in zip(some, pool.map(lambda i: ways[i].read(drift.field(own, rest, used[i])), some)):
                    ctx.progress(0.7 + 0.3 * (i + 1) / nE, f"writing {s.E[i]:g} eV")
                    g.create_dataset(s.keys[i], data=v, compression="lzf", chunks=True)
                    covered &= seen
            rms = lambda x: tuple(float(k) for k in np.sqrt((x**2).mean(0)))  # noqa: E731
            res = PlaceResult(
                **s.base(),
                repeat=p.repeat,
                scans=[
                    Placed(
                        tag=t.tag, energy_ev=t.energy_ev, volume=_relative(ctx, str(v)), stamp=w.to.stamp, shift_vox=w.to.shift_vox,
                        scale=w.to.scale, turn_deg=w.to.turn_deg, residual_vox=w.to.residual_vox, matched=float(matched[i]), grey=float(np.median(spread[i, found[i]])),
                        shift_rms_vox=rms(used[i, ids]), left_rms_vox=rms((S[i] - used[i])[found[i]]),
                    )
                    for i, (t, v, w) in enumerate(zip(again, vols, ways))
                ],
                breaks_ev=[float(s.E[i]) for i in at],
                sources={name: int((src == k).sum()) for k, name in repeats.SOURCES.items()},
                covered=float(covered[s.lab > 0].mean()),
                light_taken_as_none=gone,
                artifacts=[str(dest)],
            )
            write_record(
                out, s.E, res, p, covered=covered.astype(np.uint8), measured=S, measured_ok=ok.astype(np.uint8), measured_r2=r2, shift=used, source=src,
            )
    return res


# ----------------------------------------------------------------- chem.repeats
class RepeatsParams(CalParams):
    repeats: list[Tag] = Field(min_length=1)  # the series measured again, each put on this one's grid (chem.place)

    @field_validator("repeats")
    @classmethod
    def _once(cls, v: list[str]) -> list[str]:
        if len(set(v)) < len(v):
            raise ValueError("repeats names a series twice")
        return v


class RepeatsResult(CalResult):
    repeats: dict[str, tuple[int, int]]  # per repeat, its file's mtime_ns and size as read
    repeat_energies_ev: list[list[float]]  # per energy, each measurement's own (the series' first)
    sigma_air: list[list[float]]  # per energy, each measurement's air spread
    weights: list[list[float]]  # per energy, each measurement's share
    sigma_air_average: list[float]
    sharpness_top: list[float]  # at the top energy: each measurement's boundary gradient over the interior median
    sharpness_top_average: float | None  # as sharp as the best single one when the repeats are on one grid
    sharp: bool | None  # the average's sharpness is 0.98 of the best one's and more; None: no particle's interior to read it on
    held_out: list[dict]  # per measurement: white line less pre-edge against the others' mean and against each other alone
    agrees: bool | None  # none is over repeats.STANDS_OUT times as far off the others' mean as the median one; None under three


def _to_average(project: Project, p: RepeatsParams) -> list[tuple[Path, dict]]:
    *_, tstamp = to_calibrate(project, p)
    return [source.repeat(project, p.series, t, tstamp) for t in p.repeats]


def _bind_repeats(p: RepeatsParams, project: Project) -> RepeatsParams:
    _to_average(project, p)
    return p


@op(
    "chem.repeats",
    cost="job",
    params=RepeatsParams,
    result=RepeatsResult,
    also_writes=lambda p, project: ([], [source.step_path(project, p.series, "repeats")]),
    bind=_bind_repeats,
    kinds=LAMINO,
    xanes=True,
    reads=lambda p, project: [*source.reads(project, p.series), *(f for t in p.repeats for f in source.repeat_reads(project, p.series, t))],
    scans=(),
)
def average(ctx: Context, p: RepeatsParams) -> RepeatsResult:
    """The voxel-weighted average of series `series` and its `repeats`
    (chem.place put each on its grid): per energy, the air at 0 (planeair), each measurement weighing
    1 / sigma^2 of its air (1.4826 MAD) over the voxels it covers. Voxels,
    never particle means. Written in energy.stack's layout under the series'
    energies, the air at 0, for chem.correct (`source` repeats). `sharp`: the average is as sharp at the particles' boundaries
    as the best single measurement (BL7C: 0.2178 against 0.2175-0.2179); it
    is not when they are not on one grid. `agrees`: of three and more, none
    lies over 1.5 times as far off the mean of the others as the median one
    does (`held_out`; BL7C: 1.2-1.3 times, r 0.992-0.997); one that does was
    changed, moved or made otherwise."""
    ctx.project.reload()
    s = Setup(ctx.project, p)
    placed = [source.repeat(ctx.project, p.series, t, s.tstamp) for t in p.repeats]
    stamps = {t: _stamp(f) for t, (f, _) in zip(p.repeats, placed)}
    files: list[Path | None] = [None, *(f for f, _ in placed)]
    own = [m["scans"] for _, m in placed]
    covered: list[np.ndarray | None] = [None]
    for f, _ in placed:
        with h5py.File(f, "r") as h:
            covered.append(h["covered"][()].astype(bool))
    airs = [s.air if c is None else s.air & c for c in covered]
    m = s.filled[s.lab]
    use = s.whole[s.lab] & s.valid
    for c in covered[1:]:
        use &= c  # the checks read what every measurement holds
    interior = m & use & (s.depth >= INTERIOR_UM / s.voxel_um - 1e-6)
    boundary = m & ~ndimage.binary_erosion(m, iterations=1) & use
    E = s.E
    ref, top = int(np.argmin(E)), int(np.argmax(E))
    sig, shares, sig_avg = [], [], []
    held: dict[str, list[np.ndarray]] = {}  # every measurement's interior voxels at the pre-edge and at the white line
    sharp: list[float] = []
    sharp_avg = None
    wl, wl_level = ref, -np.inf

    def level(i: int, k: int) -> np.ndarray:
        with h5py.File(files[k] or s.grid, "r") as h:
            return s.level(np.nan_to_num(h[f"reconstructions/{s.keys[i]}"][()].astype(np.float32)), airs[k])[0]

    dest = source.step_path(ctx.project, p.series, "repeats")
    with written(dest) as part, h5py.File(part, "w") as out:
        g = out.create_group("reconstructions")
        for i, key in enumerate(s.keys):
            ctx.progress(i / len(E), f"averaging {E[i]:g} eV")
            W = [level(i, k) for k in range(len(files))]
            sg = [repeats.sigma_air(w, a) for w, a in zip(W, airs)]
            avg = repeats.average(W, sg, covered)
            g.create_dataset(key, data=avg, compression="lzf", chunks=True)
            sig.append(sg)
            shares.append(repeats.weights(sg))
            sig_avg.append(repeats.sigma_air(avg, s.air))
            grey = float(np.median(avg[interior])) if interior.any() else 0.0
            if i == ref:
                held["ref"] = [w[interior] for w in W]
            elif i != top and grey > wl_level:
                wl, wl_level, held["wl"] = i, grey, [w[interior] for w in W]
            if i == top and interior.any() and boundary.any():
                sharp = [repeats.sharpness(w, boundary, interior) for w in W]
                sharp_avg = repeats.sharpness(avg, boundary, interior)
        ho = repeats.held_out([a - b for a, b in zip(held["wl"], held["ref"])], shares[wl]) if interior.any() and wl != ref else []
        res = RepeatsResult(
            **s.base(),
            repeats=stamps,
            repeat_energies_ev=[[float(E[i]), *(float(q[i]["energy_ev"]) for q in own)] for i in range(len(E))],
            sigma_air=sig,
            weights=shares,
            sigma_air_average=sig_avg,
            sharpness_top=sharp,
            sharpness_top_average=sharp_avg,
            sharp=bool(sharp_avg >= 0.98 * max(sharp)) if sharp else None,
            held_out=ho,
            agrees=repeats.agree(ho) if ho else None,
            artifacts=[str(dest)],
        )
        write_record(out, E, res, p)
    return res
