"""Reconstruction: a preview, recipes side by side, the even/odd split and the
final volume.

A recipe is a table of tomoxide `Config` fields, read as `tomoxide recon
--config` reads its file; the project's `[recon]` is the default. Tomo-Pal
sets the scan, its geometry and the output itself.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

import h5py
import numpy as np
import tomli_w
from pydantic import AfterValidator, BaseModel, Field, model_validator

import tomo_pal
from tomo_pal import Refused, TomoPalError, _core, dxchange, locks, scans, units
from tomo_pal.artifacts import in_place, put, save_h5, scratch, staged, written
from tomo_pal.dispatch import Context
from tomo_pal.ops.align import _decided_center, _digest, _slice, _stem, _tilt
from tomo_pal.ops.registry import InPath, OptOutPath, OutputParams, Params, Result, op
from tomo_pal.project import Group, Project, ProjectFile, Scan, Tag, under
from tomo_pal.render import window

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


def _rect(r: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    y0, y1, x0, x1 = r
    if not (0 <= y0 < y1 and 0 <= x0 < x1):
        raise ValueError(f"rectangle {r} is not (y0, y1, x0, x1) with y0 < y1, x0 < x1")
    return r


Rect = Annotated[
    tuple[int, int, int, int],
    AfterValidator(_rect),
    Field(description="(y0, y1, x0, x1): rows [y0, y1) and columns [x0, x1) of the slice"),
]


class Setup(Params):
    tag: str
    center_px: float | None = None  # default: the scan's decided center
    tilt_deg: float | None = None  # default: the project's, else 20; none in tomo
    recipe: Recipe | None = None  # default: the project's [recon]


class Where(Params):
    z: int | None = Field(None, ge=0)  # default: the group's z_band middle
    y: int | None = Field(None, ge=0)  # default: the middle row


def _bind(p: Setup, project: Project, tilt_decided: bool = False) -> Setup:
    scan, _ = scans.find(project, p.tag)
    upd: dict[str, Any] = {}
    if p.center_px is None:
        upd["center_px"] = _decided_center(scan, None)
    geo = project.data.geometry
    if tilt_decided and p.tilt_deg is None and geo.kind == "lamino" and geo.tilt_deg is None:
        raise Refused("the project has no decided tilt: pass tilt_deg")
    upd["tilt_deg"] = _tilt(project, p.tilt_deg)
    if p.recipe is None:
        upd["recipe"] = _checked(dict(project.data.recon))
    if upd["tilt_deg"] is not None and upd.get("recipe", p.recipe).get("remove_ring"):
        raise Refused("recipe: remove_ring is not supported with a laminography tilt")
    return p.model_copy(update=upd)


def _stack(ctx: Context, tag: str) -> tuple[Scan, Group | None, _core.Stack]:
    scan, path = scans.find(ctx.project, tag)
    ctx.progress(0.0, "loading the stack")
    return scan, scans.group_of(ctx.project, scan), scans.stack(path)


def _at(
    stack: _core.Stack, scan: Scan, group: Group | None, p: Setup, z: int | None, y: int | None, x: int | None = None
) -> tuple[int, int, int]:
    n = stack.shape[2]
    z = _slice(stack, scan, group, p.tilt_deg, z)
    return z, n // 2 if y is None else y, n // 2 if x is None else x


def _planes(
    ctx: Context,
    stack: _core.Stack,
    scan: Scan,
    p: Setup,
    recipe: dict[str, Any],
    at: tuple[int, int, int],
    span: tuple[float, float],
    part: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The slice, xz and yz planes through `at`, reporting progress over
    `span` of the op's, as its `part` when given."""
    lo, hi = span

    def on_rows(done: int, rh: int) -> None:
        # Before any row: a laminography recipe of an iterative method, solved whole.
        msg = f"row {done}/{rh}" if done else f"all {rh} rows at once"
        ctx.progress(lo + (hi - lo) * done / rh, msg if part is None else f"{part}: {msg}")

    c = units.center_for_scan(scan, p.center_px)
    return stack.planes(json.dumps(recipe), c, p.tilt_deg, at, on_rows)


class PreviewParams(Setup, Where):
    x: int | None = Field(None, ge=0)  # default: the middle column


class PreviewResult(Result):
    center_px: float
    tilt_deg: float | None  # None: in parallel beam
    recipe: dict[str, Any]
    depth: int
    at: tuple[int, int, int]  # (z, y, x) the planes cross at
    window: tuple[float, float]  # the slice's p0.5–p99.5


@op("recon.preview", cost="interactive", params=PreviewParams, result=PreviewResult, gpu=True, bind=_bind)
def preview(ctx: Context, p: PreviewParams) -> PreviewResult:
    """Reconstruct scan `tag` with the recipe, as `recon.run` will, and keep
    the slice at z and the xz and yz planes through (z, y, x): the volume a
    final run writes, three planes of it, in seconds on a loaded stack; a
    laminography recipe of an iterative method solves the whole volume
    first, as long as its run takes, and cannot be stopped once it started.
    Arrays: `slice` [y, x], `xz` [z, x], `yz` [z, y]."""
    scan, group, stack = _stack(ctx, p.tag)
    at = _at(stack, scan, group, p, p.z, p.y, p.x)
    sl, xz, yz = _planes(ctx, stack, scan, p, p.recipe, at, (0.05, 1.0))
    return PreviewResult(
        center_px=p.center_px,
        tilt_deg=p.tilt_deg,
        recipe=p.recipe,
        depth=xz.shape[0],
        at=at,
        window=window(sl),
    ).with_arrays(slice=sl, xz=xz, yz=yz)


DEFAULT_VARIANTS: list[dict[str, Any]] = [
    {},
    {"filter_name": "shepp"},
    {"filter_name": "ramp"},
    {"remove_stripe_method": "vo-all"},
]


class RecipesParams(Setup, Where, OutputParams):
    # Each variant's fields laid over the recipe. Paganin is not a default: its
    # pixel size, distance and energy belong to the data.
    variants: list[Recipe] = Field(default_factory=lambda: [dict(v) for v in DEFAULT_VARIANTS], min_length=1)
    signal: Rect | None = None
    background: Rect | None = None
    out: OptOutPath = None  # default artifacts/<tag>_recipes_c<center>[_t<tilt>]_<digest>.h5

    @model_validator(mode="after")
    def _both_rois(self) -> RecipesParams:
        if (self.signal is None) != (self.background is None):
            raise ValueError("signal and background go together")
        return self


def _inside(r: Rect, shape: tuple[int, ...]) -> None:
    if r[1] > shape[0] or r[3] > shape[1]:
        raise Refused(f"rectangle {r} leaves the {shape[0]} x {shape[1]} slice")


def _bind_recipes(p: RecipesParams, project: Project) -> RecipesParams:
    p = _bind(p, project)
    for v in p.variants:
        _checked({**p.recipe, **v})
    if p.signal is not None:
        with h5py.File(scans.find(project, p.tag)[1], "r") as h:
            n = h["exchange/data"].shape[2]
        for r in (p.signal, p.background):
            _inside(r, (n, n))
    return p


class Variant(BaseModel):
    label: str
    fields: dict[str, Any]  # laid over the recipe
    window: tuple[float, float]
    signal_mean: float | None
    background_mean: float | None
    background_std: float | None
    cnr: float | None  # |signal − background| / background std


class RecipesResult(Result):
    center_px: float
    tilt_deg: float | None  # None: in parallel beam
    recipe: dict[str, Any]
    at: tuple[int, int]  # (z, y) of the slice and the xz plane
    variants: list[Variant]


def _t(tilt_deg: float | None) -> str:
    """An output name's tilt part; none in parallel beam."""
    return "" if tilt_deg is None else f"_t{_stem(tilt_deg)}"


def _recipes_out(p: RecipesParams, _: Project) -> dict[str, str]:
    return {"out": f"artifacts/{p.tag}_recipes_c{_stem(p.center_px)}{_t(p.tilt_deg)}_{_digest(p)}.h5"}


def _label(v: dict[str, Any]) -> str:
    return ",".join(f"{k}={x}" for k, x in v.items()) or "recipe"


def _roi(a: np.ndarray, r: Rect) -> np.ndarray:
    y0, y1, x0, x1 = r
    _inside(r, a.shape)
    return a[y0:y1, x0:x1]


@op(
    "recon.compare",
    cost="job",
    params=RecipesParams,
    result=RecipesResult,
    gpu=True,
    default_out=_recipes_out,
    bind=_bind_recipes,
    scans=("tag",),
)
def compare(ctx: Context, p: RecipesParams) -> RecipesResult:
    """Reconstruct scan `tag` once per variant (fields laid over the recipe:
    by default the recipe itself, the shepp and ramp filters and vo-all
    stripe removal) and keep each
    one's slice at z and xz plane at y, to compare by eye. With a signal and
    a background rectangle of the slice, each variant's CNR = |μs − μb| / σb,
    none over a background that does not vary.
    Arrays in `out`: `slice` [variant, y, x], `xz` [variant, z, x]."""
    scan, group, stack = _stack(ctx, p.tag)
    z, y, x = _at(stack, scan, group, p, p.z, p.y)
    slices, xzs, variants = [], [], []
    k = len(p.variants)
    for i, v in enumerate(p.variants):
        span = (0.05 + 0.95 * i / k, 0.05 + 0.95 * (i + 1) / k)
        sl, xz, _ = _planes(ctx, stack, scan, p, {**p.recipe, **v}, (z, y, x), span, _label(v))
        stats: dict[str, float | None] = dict.fromkeys(["signal_mean", "background_mean", "background_std", "cnr"])
        if p.signal is not None:
            s, b = _roi(sl, p.signal), _roi(sl, p.background)
            stats.update(
                signal_mean=float(s.mean()), background_mean=float(b.mean()), background_std=float(b.std())
            )
            if stats["background_std"]:
                stats["cnr"] = abs(stats["signal_mean"] - stats["background_mean"]) / stats["background_std"]
        variants.append(Variant(label=_label(v), fields=v, window=window(sl), **stats))
        slices.append(sl)
        xzs.append(xz)
    r = RecipesResult(
        center_px=p.center_px,
        tilt_deg=p.tilt_deg,
        recipe=p.recipe,
        at=(z, y),
        variants=variants,
        artifacts=[p.out],
    )
    arrays = {"slice": np.stack(slices), "xz": np.stack(xzs)}
    save_h5(p.out, r.model_dump(mode="json", exclude={"artifacts"}), **arrays)
    return r.with_arrays(**arrays)


class SplitParams(Setup, Where, OutputParams):
    out: OptOutPath = None  # default artifacts/<tag>_split_c<center>[_t<tilt>]_<digest>.h5


class SplitResult(Result):
    center_px: float
    tilt_deg: float | None  # None: in parallel beam
    recipe: dict[str, Any]
    at: tuple[int, int]  # (z, y) of the slices and the xz planes
    nproj: tuple[int, int]  # (even, odd)
    left_out: int | None  # the closing projection at first + 360, which repeats the first's angle
    radius_px: float  # of the disk every projection saw at z
    correlation: float  # Pearson, inside the disk
    resolution_px: float | None  # 1 / the first frequency below 1/7


def _split_out(p: SplitParams, _: Project) -> dict[str, str]:
    return {"out": f"artifacts/{p.tag}_split_c{_stem(p.center_px)}{_t(p.tilt_deg)}_{_digest(p)}.h5"}


FRC_THRESHOLD = 1 / 7
TAPER_PX = 16.0


def frc(a: np.ndarray, b: np.ndarray, radius: float) -> tuple[np.ndarray, float]:
    """The Fourier ring correlation of square slices `a` and `b` inside the
    disk of `radius` about the middle (raised-cosine edge, so the shared edge
    does not correlate), and their Pearson correlation inside it."""
    n = a.shape[0]
    yy, xx = np.indices(a.shape)
    d = np.hypot(yy - n / 2, xx - n / 2)
    inside = d < radius
    taper = np.clip((radius - d) / TAPER_PX, 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * taper)
    pearson = float(np.corrcoef(a[inside], b[inside])[0, 1])
    a = (a - a[inside].mean()) * w
    b = (b - b[inside].mean()) * w
    fa, fb = np.fft.fftshift(np.fft.fft2(a)), np.fft.fftshift(np.fft.fft2(b))
    ring = np.rint(np.hypot(yy - n // 2, xx - n // 2)).astype(int).ravel()
    m = n // 2
    num = np.bincount(ring, (fa * fb.conj()).real.ravel(), m + 1)[:m]
    pa = np.bincount(ring, (abs(fa) ** 2).ravel(), m + 1)[:m]
    pb = np.bincount(ring, (abs(fb) ** 2).ravel(), m + 1)[:m]
    den = np.sqrt(pa * pb)
    return num / np.where(den > 0, den, 1), pearson


def closing_projection(path: Path) -> int | None:
    """The last projection of the scan at `path` where it is at first + 360,
    as a step scan's is, and even as the first is: it repeats the first's
    angle a turn later, and the even half would hold both. Odd, it is the
    odd half's own, which holds no other at that angle."""
    t = scans.turn(path)
    return t.turn_index if t.turn_index == t.nproj - 1 and t.turn_index % 2 == 0 else None


@op("recon.split", cost="job", params=SplitParams, result=SplitResult, gpu=True, default_out=_split_out, bind=_bind, scans=("tag",))
def split(ctx: Context, p: SplitParams) -> SplitResult:
    """Reconstruct scan `tag` from its even and from its odd projections and
    compare the two slices at z inside the disk every projection saw: what
    both halves show is the sample, what one shows is noise or artifact.
    Reports their Pearson correlation and Fourier ring correlation, with the
    resolution where it falls below 1/7. A step scan's closing projection at
    first + 360 is left out (`left_out`) where it is even: it repeats the
    first's angle a turn later, and both would be even. Kept, it took the 261105 SOC20 step
    scan's even/odd SNR from 124 to 108, with the same resolution against
    other scans of the region. Arrays in `out`: `slice` [half, y, x], `xz`
    [half, z, x], `frc` [ring], ring k at k/n cycles per pixel."""
    scan, group, stack = _stack(ctx, p.tag)
    nproj, nz, n = stack.shape
    closing = closing_projection(ctx.project.work_dir / scan.h5)
    used = nproj if closing is None else closing
    z, y, x = _at(stack, scan, group, p, p.z, p.y)
    fov = json.loads(_core.valid_fov(n, nz, units.center_for_scan(scan, p.center_px), p.tilt_deg))
    if z >= fov["depth"]:
        raise Refused(f"slice {z} is outside the {fov['depth']}-slice volume")
    radius = fov["radius"][z]
    if radius < 2 * TAPER_PX:
        raise Refused(f"slice {z} is outside the field of view every projection saw (radius {radius:.0f} px)")
    slices, xzs, counts = [], [], []
    for i, first in enumerate((0, 1)):
        half = stack.select(list(range(first, used, 2)))
        counts.append(half.shape[0])
        span = (0.05 + 0.475 * i, 0.05 + 0.475 * (i + 1))
        sl, xz, _ = _planes(ctx, half, scan, p, p.recipe, (z, y, x), span, f"{('even', 'odd')[i]} half")
        del half
        slices.append(sl)
        xzs.append(xz)
    curve, pearson = frc(slices[0], slices[1], radius)
    below = np.flatnonzero(curve[1:] < FRC_THRESHOLD)
    r = SplitResult(
        center_px=p.center_px,
        tilt_deg=p.tilt_deg,
        recipe=p.recipe,
        at=(z, y),
        nproj=tuple(counts),
        left_out=closing,
        radius_px=radius,
        correlation=pearson,
        resolution_px=n / (below[0] + 1) if below.size else None,
        artifacts=[p.out],
    )
    arrays = {"slice": np.stack(slices), "xz": np.stack(xzs), "frc": curve}
    save_h5(p.out, r.model_dump(mode="json", exclude={"artifacts"}), **arrays)
    return r.with_arrays(**arrays)


class RunParams(Setup, OutputParams):
    # tilt_deg defaults to the project's decided tilt only: a final volume is
    # not made at a guessed one.
    # Only this many slices about the middle of the whole volume (tomoxide's
    # --lamino_rh): an even number, so they are the whole volume's own.
    depth: int | None = Field(None, gt=0)
    # Which projections: all, or the even / odd ones only (two halves that
    # share no photons: what both show is the sample, what one shows is noise).
    frames: Literal["all", "even", "odd"] = "all"
    # Angle windows (from, to: deg within 0..360, a window whose `to` is below
    # its `from` goes through 0) whose projections are left out, e.g. ones the
    # registration failed on; the rest keep their angles.
    exclude_deg: list[tuple[Annotated[float, Field(ge=0, le=360)], Annotated[float, Field(ge=0, le=360)]]] = []
    out: OptOutPath = None  # default final_<tag>_bin<b>_c<center>[_t<tilt>][_d<depth>][_even|_odd][_x]_<algorithm>_<filter>.h5


class RunResult(Result):
    center_px: float
    tilt_deg: float | None  # None: in parallel beam
    recipe: dict[str, Any]
    shape: tuple[int, int, int]
    secs: float  # the reconstruction's own wall clock


def whole_depth(project: Project, tag: str, center_px: float, tilt_deg: float) -> int:
    """The slices a whole reconstruction of scan `tag` at `tilt_deg` holds."""
    scan, path = scans.find(project, tag)
    with h5py.File(path, "r") as f:
        _, rows, cols = f["exchange/data"].shape
    return json.loads(_core.valid_fov(cols, rows, units.center_for_scan(scan, center_px), tilt_deg))["depth"]


def _bind_run(p: RunParams, project: Project) -> RunParams:
    p = _bind(p, project, tilt_decided=True)
    if p.depth is not None:
        if p.tilt_deg is None:
            raise Refused("depth is laminography's: a tomo project reconstructs every row")
        whole = whole_depth(project, p.tag, p.center_px, p.tilt_deg)
        if p.depth % 2 or p.depth > whole:
            raise Refused(f"depth {p.depth}: an even number of slices, at most the whole volume's {whole}")
    return p


def _final_out(p: RunParams, project: Project) -> dict[str, str]:
    scan, _ = scans.find(project, p.tag)
    c = json.loads(_core.recipe_config(json.dumps(p.recipe)))
    name = f"final_{p.tag}_bin{scan.bin}_c{_stem(p.center_px)}{_t(p.tilt_deg)}"
    if p.depth is not None:
        name += f"_d{p.depth}"
    if p.frames != "all":
        name += f"_{p.frames}"
    if p.exclude_deg:
        name += "_x"
    return {"out": f"{name}_{c['algorithm']}_{c['filter_name']}.h5"}


def frame_subset(src: Path, dst: Path, frames: str, exclude_deg: list[tuple[float, float]]) -> tuple[int, int]:
    """Copy of DXchange file `src` at `dst` with the projections `frames`
    keeps (all / even / odd) outside the `exclude_deg` windows (from, to:
    upward from the one to the other, through 0 when `to` is the lower), every other
    dataset and attribute as it is. The even half is without a step scan's
    closing projection, as recon.split's is. Returns (kept, of)."""
    closing = closing_projection(src) if frames == "even" else None
    with h5py.File(src, "r") as a:
        th = a["exchange/theta"][()]
        keep = np.ones(th.size, bool)
        if frames == "even":
            keep[1::2] = False
        elif frames == "odd":
            keep[0::2] = False
        if closing is not None:
            keep[closing] = False
        deg = np.mod(th.astype(np.float64), 360.0)
        for lo, hi in exclude_deg:
            # From `lo` upward to `hi`: one rule for a window through 0 too.
            keep &= np.mod(deg - lo, 360.0) > (hi - lo if hi >= lo else hi - lo + 360.0)
        if keep.sum() < 2:
            raise Refused(f"{frames} frames outside {exclude_deg} leave {int(keep.sum())} projections")
        with h5py.File(dst, "w") as b:
            b.attrs.update(dict(a.attrs))

            def cp(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Group):
                    b.require_group(name).attrs.update(dict(obj.attrs))
                    return
                if name in ("exchange/data", "exchange/theta") and obj.shape[:1] == th.shape:
                    d = b.create_dataset(name, data=obj[np.flatnonzero(keep)], chunks=obj.chunks, compression=obj.compression)
                else:
                    d = b.create_dataset(name, data=obj[()])
                d.attrs.update(dict(obj.attrs))

            a.visititems(cp)
    return int(keep.sum()), int(th.size)


# python/tomo_pal/__init__.py -> the source tree with the tomoxide submodule.
SOURCE = Path(tomo_pal.__file__).resolve().parents[2]
# The CLI by tomoxide commit and CUDA arches: a job runs this copy, which no
# cargo build in whatever CARGO_TARGET_DIR it inherits can replace or leave cold.
CLI_CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tomo-pal"
# A built package's own CLI, made with its core, and tomoxide.json, the commit
# and arches it was built from.
BUNDLED = Path(tomo_pal.__file__).parent / "bin"


def tomoxide_cli() -> Path:
    """The tomoxide CLI of the core's own tomoxide commit and CUDA arches: the
    package's own in `BUNDLED`, else built by cargo from the submodule once
    and kept in `CLI_CACHE`."""
    arch = _core.cuda_arch()
    # Windows runs only what its name says is a program.
    name = "tomoxide.exe" if os.name == "nt" else "tomoxide"
    if (BUNDLED / name).is_file():
        made = json.loads((BUNDLED / "tomoxide.json").read_text(encoding="utf-8"))
        if (made["rev"], made["arch"]) != (_core.tomoxide_rev(), arch):
            raise Refused(
                f"{BUNDLED / name} is tomoxide {made['rev']} for arches {made['arch'] or 'default'}, the core "
                f"{_core.tomoxide_rev()} for {arch or 'default'}: install the package again"
            )
        return BUNDLED / name
    exe = CLI_CACHE / _core.tomoxide_rev() / f"sm_{arch.replace(';', '_') or 'default'}" / name
    if exe.is_file():
        # Only a build that passed the checks below is kept.
        return exe
    tox = SOURCE / "lib" / "tomoxide"
    if not (tox / "Cargo.toml").is_file():
        raise Refused(f"recon.run builds the tomoxide CLI from {tox}, which is missing")
    rev = subprocess.run(
        ["git", "-C", str(tox), "describe", "--tags", "--always", "--dirty", "--abbrev=12"],
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout.strip()
    if rev.endswith("-dirty"):
        raise Refused(f"{tox} has uncommitted changes ({rev}): the CLI and the core cannot be shown to match")
    if rev != _core.tomoxide_rev():
        raise Refused(f"the core was built from tomoxide {_core.tomoxide_rev()}, {tox} is at {rev}: rebuild the core")
    exe.parent.mkdir(parents=True, exist_ok=True)
    # Jobs that start together build it once.
    with locks.locked(exe.parent / ".build.lock"):
        if not exe.is_file():
            with written(exe) as part:
                shutil.copy2(_cargo_build(tox, arch), part)
    return exe


def _cargo_build(tox: Path, arch: str) -> Path:
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    argv = [cargo, "build", "--release", "--features", "cuda", "-p", "tomoxide-cli"]
    argv += ["--manifest-path", str(tox / "Cargo.toml"), "--message-format=json-render-diagnostics"]
    # The core's arches, not this process's; unset is tomoxide's default.
    env = {k: v for k, v in os.environ.items() if k != "TOMOXIDE_CUDA_ARCH"}
    if arch:
        env["TOMOXIDE_CUDA_ARCH"] = arch
    try:
        r = subprocess.run(argv, capture_output=True, encoding="utf-8", stdin=subprocess.DEVNULL, env=env)
    except FileNotFoundError:
        raise Refused(f"recon.run builds the tomoxide CLI with cargo, which is not at {cargo}") from None
    if r.returncode != 0:
        raise TomoPalError(f"building the tomoxide CLI failed:\n{r.stderr[-4000:]}")
    for line in r.stdout.splitlines():
        m = json.loads(line)
        if m.get("reason") == "compiler-artifact" and m["target"]["name"] == "tomoxide" and m.get("executable"):
            return Path(m["executable"])
    raise TomoPalError("cargo built no tomoxide executable")


def _makes_final(p: RunParams) -> str | None:
    """The scan whose final volume a run makes: one of every slice and the
    frames `exclude_deg` keeps."""
    return p.tag if p.depth is None and p.frames == "all" else None


def _recorded(tag: str, final: str) -> Callable[[ProjectFile], None]:
    def record(f: ProjectFile) -> None:
        s = f.find_scan(tag)
        if s is None:
            raise Refused(f"no scan {tag}")
        s.final = final

    return record


def _build_cli(ctx: Context, _: RunParams) -> None:
    ctx.progress(0.0, "building the tomoxide CLI")
    tomoxide_cli()


@op(
    "recon.run",
    cost="job",
    params=RunParams,
    result=RunResult,
    gpu=True,
    default_out=_final_out,
    bind=_bind_run,
    prepare=_build_cli,
    scans=("tag",),
    records_final=_makes_final,
)
def run(ctx: Context, p: RunParams) -> RunResult:
    """Reconstruct scan `tag` whole with `tomoxide recon` (the CLI built from
    the core's own tomoxide commit) at the decided center and tilt, into an
    h5 volume `out` (`exchange/data` [z, y, x]) with its provenance in
    `/tomo_pal/provenance`: geometry kind, center, tilt (lamino), recipe,
    source, tomoxide commit and command line. A tomo project's is in
    parallel beam. With `depth`, only that many slices about the middle,
    which `z0` and `whole_depth` in the provenance place in the whole
    volume: a smaller file in nearly the same time, and not a volume to
    measure a curve on (align.curve_measure refuses it). With `frames`
    even or odd, from that half of the projections only; `exclude_deg`
    leaves out the projections in those angle windows (from, to within
    0..360; through 0 when `to` is the lower). Both
    read a temporary copy of the scan that keeps only those projections.
    A volume of every slice and the frames `exclude_deg` keeps is the scan's
    final volume, which the project records with it."""
    scan, path = scans.find(ctx.project, p.tag)
    subset = p.frames != "all" or bool(p.exclude_deg)
    exe = tomoxide_cli()
    # The job's out.log names the build that ran.
    sys.stdout.write(subprocess.run([str(exe), "--version"], capture_output=True, encoding="utf-8", check=True).stdout)
    out = Path(p.out)
    tail: deque[str] = deque(maxlen=40)
    done = (0, 1, 0.0)
    # The part ends in .h5, which the CLI keeps instead of appending one.
    with staged(out) as part, scratch(part.with_suffix(".toml")) as config, scratch(part.with_suffix(".frames.h5")) as sub:
        kept = None
        if subset:
            ctx.progress(0.01, f"{p.frames} frames")
            kept = frame_subset(path, sub, p.frames, p.exclude_deg)
        argv = [str(exe), "--backend", "cuda", "recon", str(sub if subset else path), "--config", str(config)]
        argv += ["--center", repr(units.center_for_scan(scan, p.center_px))]
        if p.tilt_deg is not None:
            argv += ["--lamino_angle", repr(p.tilt_deg)]
        argv += ["--save_format", "h5", "--output", str(part), "--progress_json"]
        if p.depth is not None:
            argv += ["--lamino_rh", str(p.depth)]
        config.write_text(tomli_w.dumps(p.recipe), encoding="utf-8")
        proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8"
        )
        try:
            ctx.progress(0.05, "reconstructing")
            for line in proc.stdout:
                # The job's out.log keeps the CLI's own account.
                sys.stdout.write(line)
                if line.startswith("{"):
                    j = json.loads(line)
                    done = (j["end"], j["total"], j["secs"])
                    ctx.progress(0.05 + 0.95 * j["end"] / j["total"], f"row {j['end']}/{j['total']}")
                else:
                    tail.append(line.rstrip())
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if rc != 0:
            raise TomoPalError(f"tomoxide recon exited {rc}:\n" + "\n".join(tail))
        with h5py.File(in_place(part), "r+") as f:
            shape = f["exchange/data"].shape
            prov = dxchange.record(f, "provenance", write=True)
            prov.attrs.update(
                tag=p.tag,
                bin=scan.bin,
                kind="tomo" if p.tilt_deg is None else "lamino",
                center_px=p.center_px,
                recipe=json.dumps(p.recipe),
                source=str(path),
                tomoxide=_core.tomoxide_rev(),
                argv=json.dumps(argv),
            )
            if p.tilt_deg is not None:
                prov.attrs["tilt_deg"] = p.tilt_deg
            if p.depth is not None:
                whole = whole_depth(ctx.project, p.tag, p.center_px, p.tilt_deg)
                prov.attrs.update(z0=(whole - p.depth) // 2, whole_depth=whole)
            if kept is not None:
                prov.attrs.update(frames=p.frames, exclude_deg=json.dumps(p.exclude_deg), projections=json.dumps(kept))
        dxchange.conform_volume(part)
        if _makes_final(p):
            ctx.project.commit(_recorded(p.tag, under(out, ctx.project.work_dir)), {out: part})
        else:
            put(part, out)
    return RunResult(
        center_px=p.center_px,
        tilt_deg=p.tilt_deg,
        recipe=p.recipe,
        shape=tuple(shape),
        secs=done[2],
        artifacts=[p.out],
    )


class AdoptFinalParams(Params):
    tag: Tag
    volume: InPath


class AdoptFinalResult(Result):
    tag: str
    final: str


@op("recon.adopt", cost="instant", params=AdoptFinalParams, result=AdoptFinalResult)
def adopt(ctx: Context, p: AdoptFinalParams) -> AdoptFinalResult:
    """Record `volume`, a whole volume recon.run made of scan `tag` before
    the project recorded final volumes, as the scan's final volume, which
    the energy, texture and chemistry ops read: one whose provenance names
    the scan and its bin, every slice and every frame. Refused while a job
    writes `volume`: it would record the file that job replaces."""
    from tomo_pal import jobs

    scan = ctx.project.reload().find_scan(p.tag)
    if scan is None:
        raise Refused(f"no scan {p.tag}")
    with jobs.claimed(ctx.project, f"recon.adopt ({ctx.caller})", {p.volume}, set()):
        if why := scans.why_not_final(Path(p.volume), scan):
            raise Refused(f"{p.volume} {why}")
        final = under(p.volume, ctx.project.work_dir)
        ctx.project.commit(_recorded(p.tag, final))
    return AdoptFinalResult(tag=p.tag, final=final)
