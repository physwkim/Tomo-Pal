"""Alignment, in the order of tomoxide's `docs/LAMINOGRAPHY_ALIGNMENT.md`:
rings estimate, center sweep, tilt scan by eye.

Centers in params and results are full-resolution detector columns, as a
scan stores them; slices and z rows are rows of the scan's own
reconstruction, or of center_sweep's at its `bin`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

import h5py
import numpy as np
from pydantic import AfterValidator, BaseModel, Field

from tomo_pal import Refused, _core, dxchange, scans, units
from tomo_pal.artifacts import save_h5
from tomo_pal.dispatch import Context
from tomo_pal.ops.registry import LAMINO, TOMO, OptOutPath, OutputParams, Params, Result, Rows, op
from tomo_pal.project import Group, Project, Scan

DEFAULT_TILT_DEG = 20.0


# How a scan file is read is Tomo-Pal's too: the previews read its own files
# their one way, and only the CLI would heed these.
OWNED = ("file_name", "rotation_axis", "lamino_angle", "output", "save_format", "backend", "file_format", "data_path")
OWNED += ("image_key_path", "exchange_rank", "ind_tomo", "ind_flat", "ind_dark", "first_deg", "last_deg")
# The core and the CLI it builds have no distortion feature.
DISTORTION = ("distortion_file", "distortion_center", "distortion_coeffs", "distortion_crop_edges")


def _checked(recipe: dict[str, Any]) -> dict[str, Any]:
    owned = sorted(set(recipe) & set(OWNED))
    if owned:
        raise Refused(f"recipe: Tomo-Pal sets {owned[0]} itself")
    if bent := sorted(set(recipe) & set(DISTORTION)):
        raise Refused(f"recipe: {bent[0]}: Tomo-Pal corrects no distortion")
    if unset := sorted(k for k, v in recipe.items() if v is None):
        raise Refused(f"recipe: {unset[0]} is null: leave it out for tomoxide's default")
    _core.recipe_config(json.dumps(recipe))
    return recipe


Recipe = Annotated[dict[str, Any], AfterValidator(_checked)]


def _recipe_at(recipe: dict[str, Any], tilt: float | None) -> dict[str, Any]:
    """`recipe` checked for a reconstruction at `tilt` (None: in parallel beam)."""
    _checked(recipe)
    if tilt is not None and recipe.get("remove_ring"):
        raise Refused("recipe: remove_ring is not supported with a laminography tilt")
    return recipe


# tomoxide's cuda::MIN_PART_WORK: the least voxel-angle updates (output
# voxels x projections) a laminography back-projection or a band focus
# gives a device of its own, splitting its rows.
MIN_PART_WORK = 1 << 28


def recon_gpus(
    recipe: dict[str, Any], shape: tuple[int, int, int], tilt: float | None, cli: bool = False, depth: int | None = None
) -> int:
    """How many GPUs tomoxide spreads a reconstruction by `recipe` of a stack
    of `shape` (projections, rows, columns) at `tilt` over, to its gain,
    here or with `cli` as recon.run's `tomoxide recon` writing h5 (`depth`
    its --lamino_rh): laminography fbp or linerec as many as its rows give
    MIN_PART_WORK each, and the CLI's parallel-beam fbp or linerec with
    phase retrieval one per row. The rest count one: laminography
    fourierrec, the default, the CLI's parallel-beam stream, parallel-beam
    fbp here, gridrec and sirt split but ran no faster on several; lprec
    and parallel-beam fourierrec here split, unmeasured."""
    c = json.loads(_core.recipe_config(json.dumps(recipe)))
    if c["algorithm"].strip() not in ("fbp", "linerec"):
        return 1
    if tilt is None:
        return shape[1] if cli and c["retrieve_phase_method"].lower() != "none" else 1
    rows = depth or _core.lamino_depth(shape[1], tilt)
    return max(1, min(rows, rows * shape[2] ** 2 * shape[0] // MIN_PART_WORK))


def stack_shape(project: Project, tag: str) -> tuple[int, int, int]:
    """Scan `tag`'s frames' (projections, rows, columns)."""
    with h5py.File(scans.find(project, tag)[1], "r") as f:
        return f["exchange/data"].shape


def _project_recipe(project: Project, tilt: float | None) -> dict[str, Any]:
    """The project's [recon] as its file has it now, checked at `tilt`."""
    return _recipe_at(dict(project.reload().recon), tilt)


def _tilt(project: Project, tilt_deg: float | None) -> float | None:
    """The tilt to reconstruct at: `tilt_deg`, else the project's, else 20;
    in a tomo project None, parallel beam, and a stated tilt refused."""
    if project.data.geometry.kind == "tomo":
        if tilt_deg is not None:
            raise Refused("a tomo project reconstructs in parallel beam: drop tilt_deg")
        return None
    if tilt_deg is not None:
        return tilt_deg
    if project.data.geometry.tilt_deg is not None:
        return project.data.geometry.tilt_deg
    return DEFAULT_TILT_DEG


def _band(stack: _core.Stack, scan: Scan, group: Group | None, tilt: float | None) -> tuple[int, int] | None:
    """The group's sample band as rows of this scan's volume at `tilt` (None:
    in parallel beam)."""
    zb = group.z_band if group else None
    if zb is None:
        return None
    return units.band_for(zb, scan.bin, tilt, stack.depth(tilt))


def _band_as_read(stack: _core.Stack, scan: Scan, group: Group | None) -> tuple[tuple[int, int], float] | None:
    """The group's sample band as rows of this scan's volume at the tilt it was
    read at, and that tilt, for tomoxide's tilt scan to carry to each tilt; a
    band read in parallel beam at tilt 0, as tomoxide reads a missing tilt."""
    zb = group.z_band if group else None
    if zb is None:
        return None
    t = 0.0 if zb.tilt_deg is None else zb.tilt_deg
    return units.band_for(zb, scan.bin, t, stack.depth(t)), t


def _slice(stack: _core.Stack, scan: Scan, group: Group | None, tilt: float | None, slice: int | None) -> int:
    if slice is not None:
        return slice
    return stack.default_slice(tilt, _band(stack, scan, group, tilt))


class RingsParams(Params):
    tag: str
    step: int = Field(10, ge=1)  # every `step`th projection
    bands: int = Field(4, ge=1)  # row bands checked on their own


class RingBand(BaseModel):
    rows: tuple[int, int]  # [r0, r1) of the scan's detector rows
    center_px: float
    prominence: float


class RingsResult(Result):
    center_px: float
    prominence: float
    trustworthy: bool
    bands: list[RingBand]
    band_spread_px: float  # largest minus smallest band center


@op("align.rings", cost="interactive", params=RingsParams, result=RingsResult, kinds=LAMINO)
def rings(ctx: Context, p: RingsParams) -> RingsResult:
    """The rotation axis read off the rings of the mean projection over one
    full turn, with its prominence (trustworthy at 8 or more) and the center
    each row band gives on its own. A first estimate for the center sweep,
    not a decision. Refused for a scan short of a full turn: its rings are
    open arcs (the 261003 half turns read 462–467 against 504 at bin 2).
    Array: `mean`."""
    scan, path = scans.find(ctx.project, p.tag)
    t = scans.turn(path)
    if t.kind != "full":
        raise Refused(
            f"scan {p.tag} is a {t.kind} turn: its rings are open arcs and miss the "
            f"axis; use the center of a full-turn scan of its mount"
        )
    mean = _core.mean_projection(path, p.step)
    whole = json.loads(_core.rings_from_mean(mean))
    bands = []
    for rows in np.array_split(np.arange(mean.shape[0]), p.bands):
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        b = json.loads(_core.rings_from_mean(mean[r0:r1]))
        bands.append(
            RingBand(
                rows=(r0, r1),
                center_px=units.center_full(scan, b["center"]),
                prominence=b["prominence"],
            )
        )
    c = [b.center_px for b in bands]
    return RingsResult(
        center_px=units.center_full(scan, whole["center"]),
        prominence=whole["prominence"],
        trustworthy=whole["trustworthy"],
        bands=bands,
        band_spread_px=max(c) - min(c),
    ).with_arrays(mean=mean)


Estimator = Literal["vo", "entropy", "pc"]


class EstimateParams(Params):
    tag: str
    method: Estimator = "vo"
    slices: Rows | None = None  # vo, entropy: inclusive; default: the group's z band, else the middle 10
    search_px: float = Field(50.0, gt=0)  # vo: the coarse search about the middle column


class EstimateResult(Result):
    method: Estimator
    center_px: float
    slices: tuple[int, int] | None  # the slices read (vo, entropy), inclusive
    pair_deg: tuple[float, float] | None  # pc: the angles of the projections registered


def _opposite(tag: str, path: Path) -> tuple[int, int]:
    """The first projection and the one nearest 180 deg from it."""
    t, step = scans.theta_deg(path), scans.turn(path).step_deg
    j = int(np.argmin(np.abs(t - (t[0] + 180))))
    if abs(t[j] - t[0] - 180) > 1.5 * step:
        raise Refused(f"scan {tag} has no projection 180° from its first ({t[0]:g}°): the nearest is {t[j]:g}°")
    return 0, j


@op("align.center_estimate", cost="interactive", params=EstimateParams, result=EstimateResult, kinds=TOMO)
def center_estimate(ctx: Context, p: EstimateParams) -> EstimateResult:
    """The rotation axis of scan `tag` without a reconstruction, in parallel
    beam: `vo` (Vo's sinogram Fourier method, the workhorse; its coarse pass
    searches ±search_px about the middle column), `entropy` (the entropy
    minimum of the gridrec slice, Nelder-Mead from the middle column) or `pc`
    (phase correlation of the first projection with the mirror of the one
    180° from it). vo and entropy read the mean sinogram of `slices`. A first
    estimate for the center sweep, not a decision. pc is refused for a scan
    with no projection within a step and a half of 180° from its first."""
    scan, path = scans.find(ctx.project, p.tag)
    ctx.progress(0.0, f"{p.method} estimate")
    pair = _opposite(p.tag, path) if p.method == "pc" else None
    stack = scans.stack(path)
    if pair is not None:
        t = scans.theta_deg(path)
        return EstimateResult(
            method="pc",
            center_px=units.center_full(scan, stack.center_pc(pair)),
            slices=None,
            pair_deg=(float(t[pair[0]]), float(t[pair[1]])),
        )
    z = p.slices or _band(stack, scan, scans.group_of(ctx.project, scan), None)
    if z is None:
        mid, nz = stack.default_slice(None, None), stack.depth(None)
        z = (max(0, mid - 5), min(nz - 1, mid + 4))
    c = stack.center_vo(z, p.search_px / scan.bin) if p.method == "vo" else stack.center_entropy(z)
    return EstimateResult(method=p.method, center_px=units.center_full(scan, c), slices=z, pair_deg=None)


class HalvesParams(OutputParams):
    tag: str
    center_px: float | None = None  # where the search starts; default: pc's estimate (the first projection's pair)
    search_px: float = Field(4.0, gt=0)  # the first grid, start ± search_px (two scan pixels or more) in steps of one
    slices: Rows | None = None  # inclusive; default: the group's z band, else the middle 10
    recipe: Recipe | None = None  # default: the project's [recon]
    out: OptOutPath = None  # default artifacts/<tag>_halves_c<start>_<digest>.h5


class HalvesResult(Result):
    method: Literal["halves"] = "halves"
    center_px: float
    start_px: float
    start_from: Literal["params", "pc"]
    slices: tuple[int, int]
    pair_deg: None = None  # as center_estimate's result, for the GUI
    candidates_px: list[float]  # every center scored, ascending
    agreement: list[float]  # the halves' correlation at each
    agreement_at_start: float | None  # at start_px, when it was on the grid
    trustworthy: bool  # the best agreement is TRUST_HALVES or more


# Below it the halves hold different objects, not one object off its axis:
# 261129 YH_A / YH_B 360° agree at 0.89 / 0.77, YH_C (moved 43 px across and
# 18 px up between 0° and 360°) at 0.09 (0.36 once its drift was taken out).
TRUST_HALVES = 0.3


def _halves(theta: np.ndarray, tag: str) -> tuple[list[int], list[int]]:
    """The projections of the first half turn and of the second."""
    t = theta - theta[0]
    step = float(np.median(np.diff(theta)))
    if t[-1] + step < 360 - step / 2:
        raise Refused(
            f"scan {tag} covers {t[-1]:g}°: two half turns need a full turn; use pc or vo for a half turn"
        )
    h1 = np.flatnonzero(t < 180 - step / 2)
    h2 = np.flatnonzero((t >= 180 - step / 2) & (t < 360 - step / 2))
    return h1.tolist(), h2.tolist()


def _halves_out(p: HalvesParams, _: Project) -> dict[str, str]:
    c = "pc" if p.center_px is None else _stem(p.center_px)
    return {"out": f"artifacts/{p.tag}_halves_c{c}_{_digest(p)}.h5"}


def _bind_halves(p: HalvesParams, project: Project) -> HalvesParams:
    # p keeps recipe None: the run reads the project's by then.
    if p.recipe is None:
        _project_recipe(project, None)
    return p


def _bar(stages: list[tuple[float, float]]) -> Callable[[int, float], float]:
    """How far through `stages`, run in turn, stage `k` is after `done` of
    its steps, 0 to 1. Each stage, (what a step costs, the steps it may
    take), has the share of the bar its steps may cost: one that stops
    short leaves the rest of its share, and the next starts at its own."""
    cost = [c * n for c, n in stages]
    before = np.cumsum([0.0, *cost])
    return lambda k, done: float((before[k] + cost[k] * min(done / stages[k][1], 1.0)) / before[-1])


@op(
    "align.center_halves",
    cost="job",
    params=HalvesParams,
    result=HalvesResult,
    gpu=True,
    default_out=_halves_out,
    bind=_bind_halves,
    kinds=TOMO,
    scans=("tag",),
    open_ended=True,
)
def center_halves(ctx: Context, p: HalvesParams) -> HalvesResult:
    """The rotation axis of a full-turn scan `tag` where its two half turns,
    each reconstructed alone in parallel beam on `slices`, agree best: the
    correlation of the middle 56 % of their slices. One projection pair (pc)
    reads the axis at one moment; a sample that moves during the scan puts
    that pair off the axis the volume needs, and the halves of a volume made
    at it sit apart (261129 YH_B 360°: pc 795.33 px, halves 792.33 px, the
    halves 6-8 px apart at 795.33, correlation 0.43 there and 0.77 at the
    best). The search starts at `center_px` (default: pc's), steps one scan
    pixel over ± search_px (two scan pixels or more), moves on while the best is at an edge (up to
    four times), then a quarter pixel over ± 0.75. The start must lie on the
    agreement's peak, about as wide as the sample's features (a phantom of
    3-4 px blobs: ± 3 scan px; off it the correlation has side lobes a walk
    can climb), which pc's estimate does. Refused for a scan short of a full
    turn, and for slices with nothing in them. Below an agreement of
    TRUST_HALVES the result is not trustworthy: the sample moved between the
    halves, and its drift comes out first. A job: every center is two
    reconstructions of the band (304-429 s on the 261129 scans). Arrays in
    `out`: `candidates_px` and `agreement`."""
    scan, path = scans.find(ctx.project, p.tag)
    h1, h2 = _halves(scans.theta_deg(path), p.tag)
    if p.center_px is None:
        c0, src = center_estimate(ctx, EstimateParams(tag=p.tag, method="pc")).center_px, "pc"
    else:
        c0, src = p.center_px, "params"
    recipe = json.dumps(p.recipe if p.recipe is not None else _project_recipe(ctx.project, None))
    stack = scans.stack(path)
    z = p.slices or _band(stack, scan, scans.group_of(ctx.project, scan), None)
    if z is None:
        mid, nz = stack.default_slice(None, None), stack.depth(None)
        z = (max(0, mid - 5), min(nz - 1, mid + 4))
    ctx.progress(0.05, "selecting the half turns")
    a, b = stack.select(h1), stack.select(h2)
    n = stack.shape[2]
    q = slice(n // 2 - int(0.28 * n), n // 2 + int(0.28 * n))
    score: dict[float, float] = {}

    def at(c: float, done: float) -> None:
        c = round(float(c), 4)
        if c in score:
            return
        ctx.progress(0.1 + 0.85 * done, f"center {units.center_full(scan, c):.2f} px")
        x = np.asarray(a.band(recipe, c, None, z))[:, q, q].ravel()
        y = np.asarray(b.band(recipe, c, None, z))[:, q, q].ravel()
        if x.std() == 0 or y.std() == 0:
            # Their correlation is NaN, which no center is better or worse than.
            raise Refused(f"scan {p.tag}: a half turn's slices {z[0]}-{z[1]} are flat; nothing for the halves to agree on")
        score[c] = float(np.corrcoef(x, y)[0, 1])

    s0 = units.center_for_scan(scan, c0)
    # In steps of one a grid narrower than two a side has no inside: a scan
    # binned 8 or more would start on one or two centers, all of them edges.
    w = max(p.search_px / scan.bin, 2.0)
    first = np.arange(s0 - w, s0 + w + 1e-6, 1.0)
    # Every center is two reconstructions of the band: the first grid, four moves of one, the quarter-pixel grid.
    bar = _bar([(1, first.size), (1, 4 * first.size), (1, 7)])
    for i, c in enumerate(first):
        at(c, bar(0, i))
    for move in range(4):
        best = max(score, key=score.__getitem__)
        if best not in (min(score), max(score)):
            break
        for i, c in enumerate(np.arange(best - w, best + w + 1e-6, 1.0)):
            at(c, bar(1, move * first.size + i))
    best = max(score, key=score.__getitem__)
    for i, c in enumerate(np.arange(best - 0.75, best + 0.76, 0.25)):
        at(c, bar(2, i))
    best = max(score, key=score.__getitem__)
    cands = sorted(score)
    r = HalvesResult(
        center_px=units.center_full(scan, best),
        start_px=c0,
        start_from=src,
        slices=(int(z[0]), int(z[1])),
        candidates_px=[units.center_full(scan, c) for c in cands],
        agreement=[score[c] for c in cands],
        agreement_at_start=score.get(round(float(s0), 4)),
        trustworthy=score[best] >= TRUST_HALVES,
        artifacts=[p.out],
    )
    arrays = {"candidates_px": np.array(r.candidates_px), "agreement": np.array(r.agreement)}
    save_h5(p.out, r.model_dump(mode="json", exclude={"artifacts", "candidates_px", "agreement"}), **arrays)
    return r.with_arrays(**arrays)


# The finest binning a center sweep reconstructs at unless told (`center_sweep`).
SWEEP_BIN = 2


class SweepParams(Params):
    tag: str
    center_px: float | None = None  # default: the scan's own, else the rings (lamino) or vo (tomo) estimate
    half_width_px: float = Field(24.0, ge=0)
    step_px: float = Field(1.0, gt=0)
    tilt_deg: float | None = None  # default: the project's, else 20; none in tomo
    slice: int | None = Field(None, ge=0)  # the slice shown; default: the group's z_band middle
    bin: int | None = Field(None, ge=1)  # reconstruct at this binning, a multiple of the scan's; default: the scan's, at least 2


class Rival(BaseModel):
    index: int
    center_px: float
    prominence: float
    deficit: float  # its focus below the winner's, relative


class Verdict(BaseModel):
    kind: Literal["resolved", "railed", "ambiguous", "flat"]
    index: int
    center_px: float
    rivals: list[Rival]


class SweepResult(Result):
    center_from: Literal["params", "scan", "rings", "vo"]
    tilt_deg: float | None  # None: in parallel beam
    bin: int  # the binning reconstructed at, whose rows slice, scored and depth are
    slice: int  # the slice of `frames`
    scored: tuple[int, int]  # the slices `focus` is the mean over, inclusive
    depth: int
    candidates_px: list[float]
    focus: list[float]
    verdict: Verdict


def _verdict(scan: Scan, v: dict) -> Verdict:
    full = lambda c: units.center_full(scan, c)  # noqa: E731
    return Verdict(
        kind=v["kind"],
        index=v["index"],
        center_px=full(v["value"]),
        rivals=[
            Rival(index=r["index"], center_px=full(r["value"]), prominence=r["prominence"], deficit=r["deficit"])
            for r in v["rivals"]
        ],
    )


@op("align.center_sweep", cost="interactive", params=SweepParams, result=SweepResult, gpu=True)
def center_sweep(ctx: Context, p: SweepParams) -> SweepResult:
    """Score scan `tag` at every center of center_px ± half_width_px by its
    mean focus over the group's z band (each slice peaks at its own center by
    what it holds), without a band on `slice` alone, and judge the curve:
    resolved, railed (the peak is at the edge: widen), ambiguous (rivals close
    behind: compare them by eye) or flat (the slices hold no sample: check the
    z band). A band takes minutes: one back-projection of it per candidate.
    Centers are full-resolution columns; the grid is cut in the pixels of
    `bin`, by default the scan's own and at least SWEEP_BIN, and `slice` and
    the band are rows of that volume. Noise hides the sample of a scan whose
    pixels are finer than what it resolves: the bin-1 TXM Needle railed on
    its slice 800, and at bin 2 resolved 790.75 on its slice 400.
    A tomo project sweeps in parallel beam about Vo's estimate on a scan
    without a center. Array: `frames`, slice `slice` per candidate."""
    scan, path = scans.find(ctx.project, p.tag)
    group = scans.group_of(ctx.project, scan)
    tilt = _tilt(ctx.project, p.tilt_deg)
    if p.center_px is not None:
        c, src = p.center_px, "params"
    elif scan.center_px is not None:
        c, src = scan.center_px, "scan"
    elif tilt is None:
        c, src = center_estimate(ctx, EstimateParams(tag=p.tag)).center_px, "vo"
    else:
        ctx.progress(0.0, "rings estimate")
        c, src = rings(ctx, RingsParams(tag=p.tag)).center_px, "rings"
    b = max(scan.bin, SWEEP_BIN) if p.bin is None else p.bin
    if b % scan.bin:
        raise Refused(f"scan {p.tag} is bin {scan.bin}: bin must be a multiple of it")
    at = scan.model_copy(update={"bin": b})
    cands = _core.grid(units.center_for_scan(at, c), p.half_width_px / b, p.step_px / b)
    ctx.progress(0.1, "loading the stack")
    stack = scans.stack(path)
    if b != scan.bin:
        stack = stack.binned(b // scan.bin)
    z = _band(stack, at, group, tilt)
    s = stack.default_slice(tilt, z) if p.slice is None else p.slice
    lo, hi = z or (s, s)
    ctx.progress(0.3, f"{len(cands)} candidates on slices {lo}..{hi}")
    frames, focus, scored = stack.center_sweep(
        tilt, s, z, cands, ctx.cancel, lambda done, of: ctx.progress(0.3 + 0.7 * done / of, f"candidate {done}/{of}")
    )
    return SweepResult(
        center_from=src,
        tilt_deg=tilt,
        bin=b,
        slice=s,
        scored=scored,
        depth=stack.depth(tilt),
        candidates_px=[units.center_full(at, x) for x in cands],
        focus=focus,
        verdict=_verdict(at, json.loads(_core.judge_sweep(cands, focus))),
    ).with_arrays(frames=frames)


def _decided_center(scan: Scan, center_px: float | None) -> float:
    if center_px is not None:
        return center_px
    if scan.center_px is None:
        raise Refused(f"scan {scan.tag} has no decided center: decide it with scan.decide, or pass center_px")
    return scan.center_px


def _stem(x: float) -> str:
    return f"{x:g}".replace(".", "p").replace("-", "m")


def _digest(p: OutputParams, unless_none: tuple[str, ...] = ()) -> str:
    """Of every param but the output's, for an output name that shows only
    some: params that differ elsewhere name another file, not one a submit
    is refused for as existing. Params `unless_none` are left out while
    None: ones added since, so that outputs keep the names they had."""
    d = p.model_dump(mode="json", exclude={"out", "overwrite"})
    s = json.dumps({k: v for k, v in d.items() if v is not None or k not in unless_none}, sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:6]


class TiltScanParams(OutputParams):
    tag: str
    center_px: float | None = None  # default: the scan's decided center
    tilts_deg: list[float] = Field(default_factory=lambda: [16.0, 18.0, 20.0, 22.0, 24.0], min_length=1)
    out: OptOutPath = None  # default artifacts/<tag>_tilts_c<center>_t<lo>-<hi>_<digest>.h5


class TiltFocus(BaseModel):
    tilt_deg: float
    focus: float
    z_peak: int
    band: tuple[int, int] | None
    depth: int
    slice: int  # the layer shown: the band middle, one plane at every tilt


class TiltScanResult(Result):
    center_px: float
    tilts: list[TiltFocus]


def _tilt_scan_out(p: TiltScanParams, _: Project) -> dict[str, str]:
    c = "scan" if p.center_px is None else _stem(p.center_px)
    t = p.tilts_deg
    return {"out": f"artifacts/{p.tag}_tilts_c{c}_t{_stem(min(t))}-{_stem(max(t))}_{_digest(p)}.h5"}


def _bind_tilt_scan(p: TiltScanParams, project: Project) -> TiltScanParams:
    # p keeps center_px None: the run reads the center decided by then.
    _decided_center(scans.find(project, p.tag)[0], p.center_px)
    return p


@op(
    "align.tilt_scan",
    cost="job",
    params=TiltScanParams,
    result=TiltScanResult,
    gpu=True,
    default_out=_tilt_scan_out,
    bind=_bind_tilt_scan,
    kinds=LAMINO,
    scans=("tag",),
)
def tilt_scan(ctx: Context, p: TiltScanParams) -> TiltScanResult:
    """Reconstruct scan `tag` fully at each tilt, score it by the mean slice
    focus over the group's z band carried to that tilt (`z_peak` is the band's
    sharpest slice), and keep the slice through the band's middle (`slice`:
    the same layer at every tilt, where `z_peak` wanders) and the xz plane through the middle row. Decide the
    tilt by eye on the slices and xz planes in `out`: the focus value does not
    pick it, as on the 261003 sample, by the score before tomoxide 0.16, it
    rose from 16 to 24 degrees in one run and fell from 20 to 24 in the next.
    Arrays in `out`: `layer` [tilt, y, x],
    `xz` [tilt, z, x] and `focus_by_z` [tilt, z], each tilt's first `depth`
    rows and NaN below them."""
    scan, path = scans.find(ctx.project, p.tag)
    group = scans.group_of(ctx.project, scan)
    c = _decided_center(scan, p.center_px)
    ctx.progress(0.0, "loading the stack")
    stack = scans.stack(path)
    band = _band_as_read(stack, scan, group)
    zs: list[int] = []
    layers: list[np.ndarray] = []
    xz: list[np.ndarray] = []

    def on_tilt(f: str, z: int, layer: np.ndarray, plane: np.ndarray) -> None:
        zs.append(z)
        layers.append(layer)
        xz.append(plane)
        f = json.loads(f)
        ctx.progress(len(layers) / len(p.tilts_deg), f"tilt {f['tilt_deg']:g}: slice {z}, peak z {f['z_peak']}")

    foci = json.loads(stack.tilt_scan(units.center_for_scan(scan, c), p.tilts_deg, band, ctx.cancel, on_tilt))
    curves = [f.pop("focus_by_z") for f in foci]
    r = TiltScanResult(center_px=c, tilts=[TiltFocus(**f, slice=z) for f, z in zip(foci, zs)], artifacts=[p.out])
    arrays = {"layer": np.stack(layers), "xz": _padded(xz), "focus_by_z": _padded(curves)}
    save_h5(p.out, r.model_dump(mode="json", exclude={"artifacts"}), **arrays)
    return r.with_arrays(**arrays)


def _padded(rows: list[Any]) -> np.ndarray:
    """`rows` stacked, each NaN-padded along its first axis to the longest."""
    rows = [np.asarray(x) for x in rows]
    out = np.full((len(rows), max(len(x) for x in rows), *rows[0].shape[1:]), np.nan, rows[0].dtype)
    for o, x in zip(out, rows):
        o[: len(x)] = x
    return out


class CompareParams(OutputParams):
    tag: str
    centers_px: list[float] = Field(min_length=2)
    tilt_deg: float | None = None  # default: the project's, else 20; none in tomo
    out: OptOutPath = None  # default artifacts/<tag>_centers_<c0>-<c1>[_t<tilt>]_<digest>.h5


class CenterFocus(BaseModel):
    center_px: float
    focus: float
    z_peak: int
    band: tuple[int, int] | None
    slice: int  # the layer shown: the band middle, the same for every center


class CompareResult(Result):
    tilt_deg: float | None  # None: in parallel beam
    centers: list[CenterFocus]


def _compare_out(p: CompareParams, project: Project) -> dict[str, str]:
    c = p.centers_px
    t = "" if project.data.geometry.kind == "tomo" else f"_t{'project' if p.tilt_deg is None else _stem(p.tilt_deg)}"
    return {"out": f"artifacts/{p.tag}_centers_{_stem(min(c))}-{_stem(max(c))}{t}_{_digest(p)}.h5"}


# The tilt scan's: the analytic path tomoxide scores a tilt's focus on.
SCORE_RECIPE = json.dumps({"algorithm": "fourierrec", "filter_name": "parzen"})


def _parallel_focus(
    stack: _core.Stack, center: float, band: tuple[int, int] | None, step: Callable[[float], None]
) -> tuple[dict[str, Any], int, np.ndarray]:
    """One center scored in parallel beam as tomoxide's tilt scan scores one
    tilt: the mean slice focus over `band`, else over every slice, and the
    sharpest slice; with the slice through its middle and that slice. Only
    the band's rows are made, so `focus_by_z` is NaN outside them. `step`
    gets the fraction done after each block of rows."""
    depth = stack.depth(None)
    z0, z1 = band or (0, depth - 1)
    focus, z, layer = stack.focus_rows(SCORE_RECIPE, center, None, (z0, z1), lambda done, total: step(done / total))
    by_z = np.full(depth, np.nan)
    by_z[z0 : z1 + 1] = focus
    f = {
        "focus": float(np.mean(focus)),
        "z_peak": z0 + int(np.argmax(focus)),
        "band": band,
        "focus_by_z": by_z.tolist(),
    }
    return f, z, layer


def _bind_compare(p: CompareParams, project: Project) -> CompareParams:
    # p keeps tilt_deg None: the run reads the tilt decided by then.
    _tilt(project, p.tilt_deg)
    return p


@op(
    "align.center_compare",
    cost="job",
    params=CompareParams,
    result=CompareResult,
    gpu=True,
    default_out=_compare_out,
    bind=_bind_compare,
    scans=("tag",),
)
def center_compare(ctx: Context, p: CompareParams) -> CompareResult:
    """Reconstruct scan `tag` fully at each center of `centers_px` and keep
    each one's slice through the middle of the group's z band (`slice`, one
    layer for every center), to compare by eye the candidates a sweep left (an
    ambiguous verdict's rivals), each image on its own p0.5–p99.5 window. A
    tomo project reconstructs in parallel beam only the band's rows, all of
    them without a band. Arrays in `out`: `layer` [center, y, x] and
    `focus_by_z` [center, z]."""
    scan, path = scans.find(ctx.project, p.tag)
    group = scans.group_of(ctx.project, scan)
    tilt = _tilt(ctx.project, p.tilt_deg)
    ctx.progress(0.0, "loading the stack")
    stack = scans.stack(path)
    shown: list[tuple[int, np.ndarray]] = []
    curves: list[list[float]] = []
    centers = []
    n = len(p.centers_px)
    for i, c in enumerate(p.centers_px):
        at = units.center_for_scan(scan, c)
        if tilt is None:
            band = _band(stack, scan, group, None)
            f, z, layer = _parallel_focus(stack, at, band, lambda frac: ctx.progress((i + frac) / n, f"center {c:g}"))
            shown.append((z, layer))
        else:
            band = _band_as_read(stack, scan, group)
            f = json.loads(stack.tilt_scan(at, [tilt], band, ctx.cancel, lambda f, z, s, xz: shown.append((z, s))))[0]
        z = shown[-1][0]
        curves.append(f["focus_by_z"])
        centers.append(CenterFocus(center_px=c, focus=f["focus"], z_peak=f["z_peak"], band=f["band"], slice=z))
        ctx.progress(len(centers) / n, f"center {c:g}: slice {z}, peak z {f['z_peak']}")
    r = CompareResult(tilt_deg=tilt, centers=centers, artifacts=[p.out])
    arrays = {"layer": np.stack([s for _, s in shown]), "focus_by_z": np.array(curves)}
    save_h5(p.out, r.model_dump(mode="json", exclude={"artifacts"}), **arrays)
    return r.with_arrays(**arrays)


def slipped(theta: np.ndarray, slip_deg: float) -> np.ndarray:
    """`theta` stretched about its first angle until its last has moved
    `slip_deg`: the turn of a stage that ran at another speed than a fly
    scan's angles, its exposures cut evenly, say."""
    theta = np.asarray(theta, "f8")
    return theta + slip_deg * (theta - theta[0]) / (theta[-1] - theta[0])


def _as_imported(path: Path) -> tuple[np.ndarray, float]:
    """Scan file `path`'s angles as imported, and the slip applied to them."""
    with h5py.File(path, "r") as f:
        ex = f["exchange"]
        theta = ex["theta_imported" if "theta_imported" in ex else "theta"][()]
        applied = dxchange.attrs(f).get("angle_slip_deg", 0.0)
    return theta.astype("f8"), float(applied)


class AngleSweepParams(OutputParams):
    tag: str
    center_px: float | None = None  # default: the scan's decided center
    tilt_deg: float | None = None  # default: the project's, else 20; none in tomo
    half_width_deg: float = Field(1.5, gt=0)
    step_deg: float = Field(0.25, gt=0)
    slices: Rows | None = None  # inclusive; default: the group's z band, else 51 about the middle
    out: OptOutPath = None  # default artifacts/<tag>_angles_c<center>_w<half_width>_<digest>.h5


class AngleSweepResult(Result):
    center_px: float
    tilt_deg: float | None  # None: in parallel beam
    slices: tuple[int, int]
    applied_deg: float  # the slip the scan's angles carry: 0 as imported
    candidates_deg: list[float]  # slips against the angles as imported
    focus: list[float]
    verdict: Literal["resolved", "railed", "ambiguous", "flat"]
    slip_deg: float  # the best, refined by the parabola through it and its neighbours


def _angle_out(p: AngleSweepParams, _: Project) -> dict[str, str]:
    c = "scan" if p.center_px is None else _stem(p.center_px)
    return {"out": f"artifacts/{p.tag}_angles_c{c}_w{_stem(p.half_width_deg)}_{_digest(p)}.h5"}


def _angle_gpus(p: AngleSweepParams, project: Project) -> int:
    tilt = _tilt(project, p.tilt_deg)
    return recon_gpus(_project_recipe(project, tilt), stack_shape(project, p.tag), tilt)


def _bind_angle_sweep(p: AngleSweepParams, project: Project) -> AngleSweepParams:
    # p keeps center_px and tilt_deg None: the run reads those decided by then.
    _decided_center(scans.find(project, p.tag)[0], p.center_px)
    _project_recipe(project, _tilt(project, p.tilt_deg))
    return p


@op(
    "align.angle_sweep",
    cost="job",
    params=AngleSweepParams,
    result=AngleSweepResult,
    gpu=True,
    default_out=_angle_out,
    bind=_bind_angle_sweep,
    max_gpus=_angle_gpus,
    scans=("tag",),
)
def angle_sweep(ctx: Context, p: AngleSweepParams) -> AngleSweepResult:
    """How far scan `tag`'s stage turned from its angles: reconstruct it with
    the angles as imported stretched about the first until the last has moved
    each slip of ± half_width_deg, step_deg apart, and score each by the mean
    focus of `slices` with the project's recipe. A fly scan's angles are its
    exposures cut evenly at the speed asked for. `slip_deg` is the best
    candidate refined by the parabola through it and its neighbours;
    `align.angle_apply` writes it into the scan. On synthetic 360° scans it
    reads the true slip within 0.35° (−0.00 at none, +2.01 at +2, −1.65 at
    −2), and as poorly as 1° with noise like the 261003 scans'. Those scans
    (0.54–0.90° a step) read −0.11 to −0.36°; N667's sweep railed, at a
    center whose sweep railed too.
    A job: one reconstruction per candidate, 4 s at bin 2 for N571. Arrays
    in `out`: `candidates_deg`, `focus`, and `layer` [candidate, y, x], the
    middle slice of `slices`."""
    scan, path = scans.find(ctx.project, p.tag)
    group = scans.group_of(ctx.project, scan)
    tilt = _tilt(ctx.project, p.tilt_deg)
    c = _decided_center(scan, p.center_px)
    theta, applied = _as_imported(path)
    recipe = json.dumps(_project_recipe(ctx.project, tilt))
    cands = [float(x) for x in _core.grid(0.0, p.half_width_deg, p.step_deg)]
    n = len(cands)
    z = p.slices
    focus: list[float] = []
    layers: list[np.ndarray] = []
    for i, s in enumerate(cands):
        ctx.progress(i / n, f"slip {s:+g}°: loading the stack")
        stack = _core.Stack.with_theta(str(path), slipped(theta, s).tolist())
        if z is None:
            z = _band(stack, scan, group, tilt)
        if z is None:
            mid, depth = stack.default_slice(tilt, None), stack.depth(tilt)
            z = (max(0, mid - 25), min(depth - 1, mid + 25))

        def on_rows(done: int, total: int) -> None:
            ctx.progress((i + done / total) / n, f"slip {s:+g}°: row {done}/{total}")

        f, _, layer = stack.focus_rows(recipe, units.center_for_scan(scan, c), tilt, z, on_rows)
        del stack
        focus.append(float(np.mean(f)))
        layers.append(layer)
    v = json.loads(_core.judge_sweep(cands, focus))
    k = v["index"]
    best = cands[k]
    if 0 < k < n - 1:
        a, b, d = focus[k - 1], focus[k], focus[k + 1]
        curv = a - 2 * b + d
        if curv < 0:
            best += p.step_deg * 0.5 * (a - d) / curv
    r = AngleSweepResult(
        center_px=c,
        tilt_deg=tilt,
        slices=(int(z[0]), int(z[1])),
        applied_deg=applied,
        candidates_deg=cands,
        focus=focus,
        verdict=v["kind"],
        slip_deg=best,
        artifacts=[p.out],
    )
    arrays = {"candidates_deg": np.array(cands), "focus": np.array(focus), "layer": np.stack(layers)}
    save_h5(p.out, r.model_dump(mode="json", exclude={"artifacts", "candidates_deg", "focus"}), **arrays)
    return r.with_arrays(**arrays)


class AngleApplyParams(Params):
    tag: str
    slip_deg: float  # against the angles as imported: 0 restores them


class AngleApplyResult(Result):
    previous_deg: float
    slip_deg: float


@op("align.angle_apply", cost="instant", params=AngleApplyParams, result=AngleApplyResult)
def angle_apply(ctx: Context, p: AngleApplyParams) -> AngleApplyResult:
    """Write into scan `tag`'s file its angles as imported, stretched about
    the first until the last has moved `slip_deg` (`align.angle_sweep`'s),
    for every op after to read. The angles as imported stay in
    exchange/theta_imported: `slip_deg` is always against them, and 0 restores
    them. Scans made from this one before (`align.curve_apply`'s) keep the
    angles they were made with. The scan's final volume, made at its angles
    before, is no longer its final; its decided center stays."""
    from tomo_pal import jobs

    _, path = scans.find(ctx.project, p.tag)
    with jobs.claimed(ctx.project, f"align.angle_apply ({ctx.caller})", set(), {str(path.resolve())}):
        with scans.rewritten(ctx.project, p.tag) as at, h5py.File(at, "r+") as f:
            ex = f["exchange"]
            if "theta_imported" not in ex:
                ex["theta_imported"] = ex["theta"][()]
            lp = dxchange.record(f, write=True)
            previous = float(lp.attrs.get("angle_slip_deg", 0.0))
            ex["theta"][...] = slipped(ex["theta_imported"][()], p.slip_deg)
            lp.attrs["angle_slip_deg"] = p.slip_deg
    return AngleApplyResult(previous_deg=previous, slip_deg=p.slip_deg)
