"""Chemistry (XANES): per-voxel edge metrics of a series' registered stack,
as the reference xanes_fit.py fits them, with or without each voxel's linear
dichroism."""

from __future__ import annotations

import json
import os
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
from pydantic import Field, model_validator
from scipy import ndimage, signal
from scipy.interpolate import CubicSpline

from tomo_pal import Refused, _core
from tomo_pal.artifacts import written
from tomo_pal.dispatch import Context
from tomo_pal.ops import cap, correct
from tomo_pal.ops.energy import StackParams, _stack_reads, _stamp, registered_volumes, stack_keys, stack_path, stacked
from tomo_pal.ops.registry import OutputParams, Result, op, series_file, series_meta
from tomo_pal.ops.volume import seen
from tomo_pal.project import Project, Tag

BUDGET = 512 << 20  # bytes of every energy's slices held at a time
KERNEL_STEP = 0.01  # eV between the points a kernel-smoothed spectrum is evaluated at
HIST_BINS = 400  # of the white line's histogram, across wl_range_ev


Box = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


class FitParams(OutputParams):
    series: Tag
    box: Box | None = None  # (z, y, x) [start, stop) of the stack's voxels fitted, one grain's; None: all
    pre_below_ev: float  # the pre-edge: the energies below it, averaged
    post_above_ev: float  # the post-edge: the energies above it, averaged
    wl_range_ev: tuple[float, float]  # where the white line is looked for; concentration runs 0..1 across it
    mask_fraction: float = Field(0.25, gt=0, lt=1)  # of the edge jump's 99.5th percentile
    largest: bool = True  # only the mask's largest connected object
    neck_vox: int = Field(0, ge=0)  # largest: of what is left where the mask is cut this deep, grown back: a grain
    median_px: int = Field(0, ge=0)  # each energy's slices, first of all: a square median of this many px, odd; 0 or 1: none
    space: Literal["gaussian", "median"] = "gaussian"  # each energy in 3D, among the mask's voxels alone
    sigma_vox: float = Field(1.0, ge=0)  # gaussian; 0: none
    size: int = Field(3, ge=3, le=9)  # median: voxels across its cube, odd
    spectrum: Literal["none", "savgol", "median"] = "none"  # each spectrum, after its voxels
    width: int = Field(5, ge=3)  # savgol, median: energies in the window, odd
    wl: Literal["quadratic", "kernel"] = "quadratic"
    points: int = Field(5, ge=3)  # quadratic: energies fitted about the maximum, odd
    kernel_sigma_ev: float = Field(1.5, gt=0)  # kernel
    dichroism: bool = False  # each voxel's is taken out of its spectrum, by chem.texture_spectrum's coefficients
    corrected: bool = False  # fit chem.correct's stack (plane air at 0, particles moved back) instead of energy.stack's
    cap: bool = False  # the fitted maps lose the half-moon cap's direction term (ops.cap), before map_sigma_vox
    voxel_um: float | None = Field(None, gt=0)  # the stack's voxel; the cap needs it (its depths and sizes are in um)
    map_sigma_vox: float = Field(0.0, ge=0)  # last of all: a gaussian of the fitted maps reading the mask's voxels alone; 0: none

    @model_validator(mode="before")
    @classmethod
    def _one_smoothing(cls, v):
        """The params of a fit written when it smoothed one way, `smooth`."""
        if isinstance(v, dict) and "smooth" in v:
            v = dict(v)
            old = v.pop("smooth")
            v |= {"space": "gaussian"} if old == "gaussian" else {"space": "gaussian", "sigma_vox": 0.0, "spectrum": old}
        return v

    @model_validator(mode="after")
    def _ordered(self) -> FitParams:
        if not self.pre_below_ev <= self.post_above_ev:
            raise ValueError("pre_below_ev is above post_above_ev")
        if not self.wl_range_ev[0] < self.wl_range_ev[1]:
            raise ValueError("wl_range_ev is empty")
        if self.size % 2 == 0 or self.width % 2 == 0 or self.points % 2 == 0:
            raise ValueError("size, width and points are odd")
        if self.median_px > 1 and self.median_px % 2 == 0:
            raise ValueError("median_px is odd")
        if self.cap and self.voxel_um is None:
            raise ValueError("cap needs voxel_um")
        if self.box is not None and any(not 0 <= a < b for a, b in self.box):
            raise ValueError("box is empty on an axis")
        return self


class FitResult(Result):
    series: str
    energies_ev: list[float]
    stack: tuple[int, int]  # the stack file's mtime_ns and size as read
    box: Box | None = None  # (z, y, x) [start, stop) of the stack's voxels fitted; None, a fit from before it: all
    voxels: int  # in the mask
    objects: int  # connected objects over the mask's threshold, holes filled
    white_line_ev: tuple[float, float, float] | None  # 1st percentile, median, 99th of the mask's; None: none found
    e50_ev: tuple[float, float, float] | None
    cap_particles: int | None = None  # particles of 2 um and more the cap was fitted on; None: no cap correction
    cap_white_line_ev: tuple[float, float] | None = None  # top, bottom less equator at 0-0.4 um, 6 um and more: before
    cap_white_line_after_ev: tuple[float, float] | None = None  # and after (fitted on the same particles)


def fit_path(project: Project, p: FitParams) -> Path:
    """Where chem.fit leaves fit `p`: artifacts/<series>_chem_fit_wl_quad<points>.h5
    or _chem_fit_wl_kernel.h5; of a box, _z<a>-<b>_y<a>-<b>_x<a>-<b>.h5; with
    dichroism, _tex.h5; corrected, _cor before it. Its one place, where `fits`
    finds it: a fit asked again under other params of the same name replaces it."""
    how = f"quad{p.points}" if p.wl == "quadratic" else "kernel"
    box = "" if p.box is None else "".join(f"_{k}{a}-{b}" for k, (a, b) in zip("zyx", p.box))
    return series_file(project, p.series, f"chem_fit_wl_{how}{box}{'_cor' if p.corrected else ''}{'_tex' if p.dichroism else ''}")


def spectrum_path(project: Project, series: str) -> Path:
    """Where chem.texture_spectrum leaves series `series`' coefficients."""
    return series_file(project, series, "texture_spectrum")


def _fit_reads(p: FitParams, project: Project) -> list[str]:
    """The stack of series `series` and what it holds by; its dichroism's
    coefficients where they are used; its corrected stack where that is fitted."""
    s = StackParams(series=p.series)
    more = [str(spectrum_path(project, p.series))] if p.dichroism else []
    if p.corrected:
        return [*correct.corrected_reads(project, p.series), *more]
    return [*_stack_reads(s, project), str(stack_path(project, s.series)), *more]


def _coefficients(project: Project, series: str, E: np.ndarray) -> np.ndarray:
    """The dichroism's coefficient at each of the stack's energies `E`, as
    chem.texture_spectrum left them."""
    from tomo_pal.ops.texture import SpectrumResult  # it imports this module

    got = series_meta(project, series, "texture_spectrum", SpectrumResult)
    if got is None:
        raise Refused(f"series {series} has no texture spectrum: read it with chem.texture_spectrum")
    at, g = np.array(got[0].energies_ev), np.array(got[0].coefficient)
    if len(at) != len(E) or not np.allclose(at, E, atol=0.005):
        raise Refused(f"series {series}'s texture spectrum is of other energies than its stack: read it again")
    if len(E) < 4 or not g.any():
        raise Refused(f"series {series}'s texture spectrum names no dichroism to take out of {len(E)} energies")
    return g


def dichroic_part(E: np.ndarray, mean: np.ndarray, g: np.ndarray) -> np.ndarray:
    """[nE]: what, times a spectrum less its pre-edge, is the amplitude of
    the coefficients `g` in it: by least squares beside the normalised mean
    spectrum `mean` and that one's slope along energy. A spectrum that is the
    mean's, scaled or moved along energy, has none: a chemical shift stays."""
    basis = np.c_[mean, g, CubicSpline(E, mean).derivative()(E)]
    return np.linalg.pinv(basis)[1]


def e50(E: np.ndarray, mun: np.ndarray, pre_below: float) -> np.ndarray:
    """[nE, N] normalised spectra -> where each first rises through 0.5 above
    `pre_below`, linear between the bracketing energies; NaN for none."""
    out = np.full(mun.shape[1], np.nan, np.float32)
    k0 = int(np.searchsorted(E, pre_below))
    above = mun[k0:] >= 0.5
    if not len(above):
        return out
    k = np.argmax(above, 0) + k0
    cols = np.flatnonzero(above.any(0) & (k > k0))
    kk = k[cols]
    a, b = mun[kk - 1, cols], mun[kk, cols]
    out[cols] = E[kk - 1] + (0.5 - a) * (E[kk] - E[kk - 1]) / np.where(b > a, b - a, np.nan)
    return out


def white_line_quadratic(E: np.ndarray, mu: np.ndarray, wl: tuple[float, float], points: int) -> np.ndarray:
    """Vertex of the least-squares quadratic through each spectrum's maximum
    in `wl` and `points` // 2 energies each side, the window cut at the first
    energy and before the last (xanes_tools quadfit_mc_3d); NaN outside `wl`,
    where the quadratic has no maximum and where the cut window holds under
    three energies. Energies are taken from the maximum's, which keeps the
    system well conditioned."""
    i0, i1 = np.searchsorted(E, wl)
    h = points // 2
    k = i0 + np.argmax(mu[i0:i1], 0)
    out = np.full(mu.shape[1], np.nan, np.float32)
    for kk in np.unique(k):
        sel = k == kk
        w = slice(max(kk - h, 0), min(kk + h + 1, len(E) - 1))
        if w.stop - w.start < 3:
            continue  # two energies fit any vertex
        x = E[w] - E[kk]
        a, b, _ = np.linalg.pinv(np.c_[x * x, x, np.ones_like(x)]) @ mu[w][:, sel].astype(np.float64)
        # Opening upward, its vertex is a minimum: no white line.
        out[sel] = E[kk] - np.divide(b, 2 * a, out=np.full_like(b, np.nan), where=a < 0)
    return np.where((out >= wl[0]) & (out <= wl[1]), out, np.nan).astype(np.float32)


def white_line_kernel(E: np.ndarray, mu: np.ndarray, wl: tuple[float, float], sigma: float) -> np.ndarray:
    """Maximum over `wl` of each spectrum's Gaussian-kernel local quadratic
    regression (weights exp(-(E - c)^2 / 2 sigma^2), its value at c), on a
    10 meV grid refined by a parabola; NaN where it sits on a grid end.
    Unlike a window about the largest sample it does not jump when noise
    moves that sample."""
    grid = np.arange(wl[0], wl[1], KERNEL_STEP)
    L = np.empty((len(grid), len(E)))
    for g, c in enumerate(grid):
        x = E - c
        w = np.exp(-0.5 * (x / sigma) ** 2)
        X = np.c_[x * x, x, np.ones_like(x)]
        L[g] = (np.linalg.pinv(X.T @ (w[:, None] * X)) @ (X.T * w))[2]
    out = np.empty(mu.shape[1], np.float32)
    per = max(1, (256 << 20) // (8 * len(grid)))
    for s in range(0, mu.shape[1], per):
        f = L @ mu[:, s : s + per].astype(np.float64)
        k = np.argmax(f, 0)
        kk = np.clip(k, 1, len(grid) - 2)
        cols = np.arange(f.shape[1])
        a, b, c = f[kk - 1, cols], f[kk, cols], f[kk + 1, cols]
        d = (a - c) / (2 * (a - 2 * b + c)) * KERNEL_STEP
        v = grid[kk] + np.where(np.isfinite(d), d, 0.0)
        v[(k == 0) | (k == len(grid) - 1)] = np.nan
        out[s : s + per] = v
    return out


def _reach(p: FitParams) -> int:
    """Voxels past its own, along any axis, a voxel's smoothing in space
    reads: the slice median's reach and then the 3D smoothing's."""
    return (int(4 * p.sigma_vox + 0.5) if p.space == "gaussian" else p.size // 2) + p.median_px // 2


def _planar(v: np.ndarray, p: FitParams) -> np.ndarray:
    """`v`'s slices under `median_px`'s square median, among every voxel:
    single hot and dead voxels go before any smoothing spreads them."""
    return ndimage.median_filter(v, (1, p.median_px, p.median_px), mode="nearest") if p.median_px > 1 else v


def _map_smoothed(m: np.ndarray, sigma: float) -> np.ndarray:
    """Map `m` (NaN off what was fitted) under a gaussian of `sigma` voxels
    that reads the fitted voxels alone, sum(g m) / sum(g): nothing from off
    the mask comes in. NaN where `m` is."""
    ok = np.isfinite(m)
    num = ndimage.gaussian_filter(np.where(ok, m, 0).astype(np.float32), sigma)
    den = ndimage.gaussian_filter(ok.astype(np.float32), sigma)
    out = np.full(m.shape, np.nan, np.float32)
    out[ok] = num[ok] / den[ok]
    return out


def _spectra(v: np.ndarray, p: FitParams) -> np.ndarray:
    """`v`, energies first, each spectrum smoothed as `p` says."""
    if p.spectrum == "savgol":
        return signal.savgol_filter(v, p.width, 2, axis=0, mode="interp").astype(np.float32)
    if p.spectrum == "median":
        return ndimage.median_filter(v, (p.width,) + (1,) * (v.ndim - 1), mode="nearest")
    return v


def _median_gpu(ctx: Context, p: FitParams) -> AbstractContextManager[bool]:
    """Whether `p`'s median in space runs on a GPU through the block."""
    return ctx.spare_gpu() if p.space == "median" else nullcontext(False)


def _smoothed(V: list[h5py.Dataset], rows: tuple[int, int], p: FitParams, gpu: bool = False) -> np.ndarray:
    """[nE, rows, y, x] of the stack's energies `V`, smoothed as `p` says
    among every voxel: what the mask is found in. It reads past the rows by
    the smoothing's reach, so the rows come out as the whole volume's would."""
    a, b = max(0, rows[0] - _reach(p)), min(V[0].shape[0], rows[1] + _reach(p))
    out = np.empty((len(V), rows[1] - rows[0], *V[0].shape[1:]), np.float32)
    for i, d in enumerate(V):
        v = _planar(np.asarray(d[a:b], np.float32), p)
        if p.space == "median":
            v = _core.median3d(v, None, p.size) if gpu else ndimage.median_filter(v, p.size)
        elif p.sigma_vox > 0:
            v = ndimage.gaussian_filter(v, p.sigma_vox)
        out[i] = v[rows[0] - a : rows[1] - a]
    return _spectra(out, p)


def _within(
    V: list[h5py.Dataset], rows: tuple[int, int], mask: np.ndarray, p: FitParams, gpu: bool = False
) -> np.ndarray:
    """[nE, N] of the stack's energies `V` at the `mask`'s N voxels in the
    rows, smoothed in space as `p` says among the mask's voxels alone: a voxel
    at an object's rim is not thinned by the ground beside it."""
    a, b = max(0, rows[0] - _reach(p)), min(V[0].shape[0], rows[1] + _reach(p))
    m, own = mask[a:b], slice(rows[0] - a, rows[1] - a)
    idx = np.flatnonzero(m[own])
    out = np.empty((len(V), idx.size), np.float32)
    gauss = p.space == "gaussian" and p.sigma_vox > 0
    if gauss:
        weight = ndimage.gaussian_filter(m.astype(np.float32), p.sigma_vox)[own].ravel()[idx]
    elif p.space == "median" and not gpu:
        h = p.size // 2
        # Flat places in the rows padded by h each way: the mask's voxels, and a cube's about its middle.
        ny, nx = m.shape[1] + 2 * h, m.shape[2] + 2 * h
        z, y, x = np.nonzero(m[own])
        at = ((z + own.start + h) * ny + y + h) * nx + x + h
        dz, dy, dx = np.meshgrid(*[np.arange(-h, h + 1)] * 3, indexing="ij")
        cube = ((dz * ny + dy) * nx + dx).ravel()
        per = max(1, (64 << 20) // (4 * cube.size))
    for i, d in enumerate(V):
        v = _planar(np.asarray(d[a:b], np.float32), p)
        if gauss:
            out[i] = ndimage.gaussian_filter(v * m, p.sigma_vox)[own].ravel()[idx] / weight
        elif p.space == "median" and gpu:
            out[i] = _core.median3d(v, m.view(np.uint8), p.size)[own].ravel()[idx]
        elif p.space == "median":
            # Folded at the volume's ends, as scipy's filters and the GPU's median.
            flat = np.pad(np.where(m, v, np.nan), h, mode="symmetric").ravel()
            for s in range(0, at.size, per):
                near = np.sort(flat[at[s : s + per, None] + cube], 1)  # NaN, the voxels off the mask, last
                n = np.isfinite(near).sum(1)
                r = np.arange(n.size)
                out[i, s : s + per] = (near[r, (n - 1) // 2] + near[r, n // 2]) / 2
        else:
            out[i] = v[own].ravel()[idx]
    return out


class _Part:
    """`box` of the stack's energy `d`, read by its own rows as `d` is."""

    def __init__(self, d: h5py.Dataset, box: list[tuple[int, int]]):
        self.d, self.box = d, box
        self.shape = tuple(b - a for a, b in box)

    def __getitem__(self, rows: slice) -> np.ndarray:
        (z, _), *lat = self.box
        a, b, _ = rows.indices(self.shape[0])
        return self.d[(slice(z + a, z + b), *(slice(*s) for s in lat))]


def _largest(mask: np.ndarray, neck: int) -> np.ndarray:
    """`mask`'s largest connected object; with `neck`, the largest of what
    is left where the mask is cut `neck` voxels deep, grown back by one
    more within the mask: a grain without the neighbours it touches."""
    lab, n = ndimage.label(ndimage.binary_erosion(mask, iterations=neck) if neck else mask)
    if n == 0:
        return np.zeros_like(mask)
    big = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))
    return mask & ndimage.binary_dilation(big, iterations=neck + 1) if neck else big


def _spread(v: np.ndarray) -> tuple[float, float, float] | None:
    v = v[np.isfinite(v)]
    return None if v.size == 0 else tuple(float(x) for x in np.percentile(v, (1, 50, 99)))


def _to_fit(
    project: Project, p: FitParams
) -> tuple[Path, np.ndarray, list[tuple[int, int]], np.ndarray, np.ndarray | None]:
    """Series `series`' stack, its energies, the box of it fitted, which of
    the box's voxels every projection saw and the dichroism's coefficients
    (with `dichroism`); refused while the stack does not hold or the params
    ask what it cannot give: at chem.fit's submit and again at its run."""
    stack, path = stacked(project, p.series)
    if p.corrected:
        # Of the stack's voxels and energies, as chem.correct wrote it from the stack that holds.
        path = correct.corrected(project, p.series)[1]
    with h5py.File(path, "r") as h:
        E = h["energies"][()]
        full = h[f"reconstructions/{stack_keys(E.tolist(), path.name)[0]}"].shape
    box = [(0, n) if p.box is None else (ab[0], min(n, ab[1])) for n, ab in zip(full, p.box or full)]
    if any(b <= a for a, b in box):
        raise Refused(f"box {p.box} holds no voxel of series {p.series}'s stack, {full}")
    # The box alone, in the reference's final volume: a submit reads no more of it than the fit does.
    reference = registered_volumes(project, p.series)[stack.reference]
    disk = seen(project, reference, [(o + a, o + b) for (o, _), (a, b) in zip(stack.box, box)])
    if not disk.any():
        of = f"series {p.series}'s stack" if p.box is None else f"box {p.box} of series {p.series}'s stack"
        raise Refused(f"{of} lies outside what every projection saw")
    pre, post = E < p.pre_below_ev, E > p.post_above_ev
    if not pre.any() or not post.any():
        side = "below pre_below_ev" if not pre.any() else "above post_above_ev"
        raise Refused(f"series {p.series} has no energy {side}: its energies run {E[0]:g}..{E[-1]:g} eV")
    if p.wl == "quadratic" and not ((E >= p.wl_range_ev[0]) & (E < p.wl_range_ev[1])).any():
        lo, hi = p.wl_range_ev
        raise Refused(
            f"series {p.series} has no energy in wl_range_ev {lo:g}..{hi:g} eV, where a quadratic is fitted about"
            f" the largest: its energies are {', '.join(f'{e:g}' for e in E)} eV"
        )
    if p.spectrum != "none" and len(E) < p.width:
        raise Refused(f"series {p.series} has {len(E)} energies; a window of {p.width} needs as many")
    return path, E, box, disk, _coefficients(project, p.series, E) if p.dichroism else None


def _bind_fit(p: FitParams, project: Project) -> FitParams:
    _to_fit(project, p)
    return p


@op(
    "chem.fit",
    cost="job",
    params=FitParams,
    result=FitResult,
    also_writes=lambda p, project: ([], [fit_path(project, p)]),
    bind=_bind_fit,
    xanes=True,
    reads=_fit_reads,
    scans=(),
)
def fit(ctx: Context, p: FitParams) -> FitResult:
    """Per voxel of series `series`' stack: the edge jump J (post-edge mean
    less pre-edge mean), the spectrum normalised by it, e50 (where it first
    rises through 0.5 above the pre-edge) and the white line (the maximum in
    `wl_range_ev`, by a quadratic about the largest sample or a kernel
    regression), and the concentration, the white line's place across
    `wl_range_ev`, all over the mask: J over `mask_fraction` of its 99.5th
    percentile where every projection saw (volume.valid_fov's disk of the
    reference's volume), holes filled, its largest object. With `box`, only
    that box of the stack is fitted, the percentile its own; with `neck_vox`,
    the object is cut from those it touches: one grain of many. The maps stay
    on the stack's voxels. The mask is found in the
    energies smoothed among every voxel, and that J is the one written; the
    spectra fitted are smoothed among the mask's voxels alone and normalised
    by their own jump; a voxel of the mask whose own jump is not positive (a
    hole filled in) has no spectrum to normalise: its maps are NaN and the
    mean spectrum is without it. With `dichroism`, each voxel's spectrum, smoothed in
    space and less its pre-edge, first loses the part that follows
    chem.texture_spectrum's coefficients: its amplitude by least squares
    beside the mask's mean spectrum and that one's slope along energy, so
    that a white line moved along energy is not read as dichroism. Nothing
    is assumed of where a voxel lies in its particle. Written in the xanes_tools
    fitted layout with e50, the white line's histogram across `wl_range_ev`
    and the mask's mean normalised spectrum. With `corrected`, chem.correct's
    stack is fitted instead (the air at 0, every particle moved back onto
    one energy; laminography 3D-XANES), refused while it is missing or
    of an earlier stack. Refused while the stack does not hold."""
    ctx.project.reload()
    path, E, box, disk, g = _to_fit(ctx.project, p)
    stamp = _stamp(path)
    with h5py.File(path, "r") as h:
        whole = [h[f"reconstructions/{k}"] for k in stack_keys(E.tolist(), path.name)]
        full = whole[0].shape
        cut = tuple(slice(a, b) for a, b in box)
        # The box and the smoothing's reach about it: the box's voxels come out as the whole stack's would.
        wide = [(max(0, a - _reach(p)), min(n, b + _reach(p))) for (a, b), n in zip(box, full)]
        own = tuple(slice(a - w, b - w) for (a, b), (w, _) in zip(box, wide))
        W = [_Part(d, wide) for d in whole]
        V = [_Part(d, box) for d in whole]
        pre, post = E < p.pre_below_ev, E > p.post_above_ev
        shape = V[0].shape
        rows = max(1, BUDGET // (4 * len(E) * shape[1] * shape[2]))
        J = np.empty(W[0].shape, np.float32)
        # Spectra left as they are, the jump is of the edge's two sides alone.
        use = pre | post if p.spectrum == "none" else np.ones(len(E), bool)
        for a in range(0, len(J), rows):
            b = min(len(J), a + rows)
            with _median_gpu(ctx, p) as gpu:
                v = _smoothed([W[i] for i in np.flatnonzero(use)], (a, b), p, gpu)
            J[a:b] = v[post[use]].mean(0) - v[pre[use]].mean(0)
            ctx.progress(b / len(J) / 2, "edge jump")
        J = J[own]
        top = float(np.percentile(J[disk], 99.5))
        if not top > 0:
            raise Refused(f"series {p.series} shows no edge: its edge jump's 99.5th percentile is {top:g}")
        mask = ndimage.binary_fill_holes((J > p.mask_fraction * top) & disk)
        n = ndimage.label(mask)[1]
        if p.largest:
            mask = _largest(mask, p.neck_vox)
            if not mask.any():
                raise Refused(f"no object of series {p.series} is {2 * p.neck_vox + 1} voxels thick: lower neck_vox")
        amplitude = None
        if g is not None:
            cuts = range(0, shape[0], rows)
            m = np.array([sum(float(d[a : a + rows][mask[a : a + rows]].sum()) for a in cuts) for d in V])
            mean = (m - m[pre].mean()) / (m[post].mean() - m[pre].mean())
            amplitude = dichroic_part(E, mean, g).astype(np.float32)
        # A z slice a chunk: what the Chemistry tab reads.
        chunk = (1, *full[1:])
        dest = fit_path(ctx.project, p)
        with written(dest) as part, h5py.File(part, "w") as out:
            out["energies"] = E
            jump = out.create_dataset("edge_jump", full, np.float32, fillvalue=np.nan, compression="lzf", chunks=chunk)
            jump[cut] = J
            out.create_dataset("mask", full, np.uint8, compression="lzf", chunks=chunk)[cut] = mask
            maps = {
                k: out.create_dataset(k, full, np.float32, fillvalue=np.nan, compression="lzf", chunks=chunk)
                for k in ("e50", "peak_energies", "concentration")
            }
            found = {"e50": [], "peak_energies": []}
            lo, hi = p.wl_range_ev
            hist = np.zeros(HIST_BINS, np.int64)
            total, fitted = np.zeros(len(E)), 0
            for a in range(0, shape[0], rows):
                b = min(shape[0], a + rows)
                idx = np.flatnonzero(mask[a:b])
                if idx.size:
                    with _median_gpu(ctx, p) as gpu:
                        v = _within(V, (a, b), mask, p, gpu)
                    if amplitude is not None:
                        v -= np.outer(g, amplitude @ (v - v[pre].mean(0))).astype(np.float32)
                    v = _spectra(v, p)
                    base = v[pre].mean(0)
                    own_jump = v[post].mean(0) - base
                    # Over no jump, or a negative one, a spectrum is not normalised: inf, or upside down.
                    idx, v, base, own_jump = (x[..., own_jump > 0] for x in (idx, v, base, own_jump))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        mun = (v - base) / own_jump
                        got = {
                            "e50": e50(E, mun, p.pre_below_ev),
                            "peak_energies": white_line_quadratic(E, mun, p.wl_range_ev, p.points)
                            if p.wl == "quadratic"
                            else white_line_kernel(E, mun, p.wl_range_ev, p.kernel_sigma_ev),
                        }
                    got["concentration"] = np.clip((got["peak_energies"] - lo) / (hi - lo), 0, 1)
                    wl = got["peak_energies"]
                    hist += np.histogram(wl[np.isfinite(wl)], HIST_BINS, p.wl_range_ev)[0]
                    total += mun.sum(1, np.float64)
                    fitted += idx.size
                    for k, x in got.items():
                        m = np.full((b - a) * shape[1] * shape[2], np.nan, np.float32)
                        m[idx] = x
                        maps[k][(slice(box[0][0] + a, box[0][0] + b), *cut[1:])] = m.reshape(b - a, *shape[1:])
                        if k in found:
                            found[k].append(x)
                ctx.progress(0.5 + b / shape[0] / 2, "e50 and white line")
            capped = {}
            if p.cap or p.map_sigma_vox > 0:
                at = (slice(box[0][0], box[0][1]), *cut[1:])
                got = {k: maps[k][at] for k in found}
                if p.cap:
                    ctx.progress(1.0, "cap: particles")
                    lab = cap.particles(mask, p.voxel_um)
                    out.create_dataset("particles", full, np.int32, compression="lzf", chunks=chunk)[at] = lab
                    g = cap.geometry(lab, p.voxel_um)
                    del lab
                    ctx.progress(1.0, "cap: direction term")
                    for k, m in got.items():
                        v = m.ravel()[g["flat"]]
                        f = cap.fit(v, g)
                        vc = cap.correct(v, g, f)
                        m.ravel()[g["flat"]] = vc
                        out.create_dataset(f"cap_{k}", data=f.astype(np.float32))
                        if k == "peak_energies":
                            use = ~g["touch"]
                            capped = dict(
                                cap_particles=int(g["labels"].size),
                                cap_white_line_ev=cap.pole_equator(v, g, use),
                                cap_white_line_after_ev=cap.pole_equator(vc, g, use),
                            )
                    del g
                if p.map_sigma_vox > 0:
                    # The gaussian comes last: after the median, the fit and anything done to the maps.
                    got = {k: _map_smoothed(m, p.map_sigma_vox) for k, m in got.items()}
                for k, m in got.items():
                    maps[k][at] = m
                    found[k] = [m[np.isfinite(m)]]
                hist = np.histogram(found["peak_energies"][0], HIST_BINS, p.wl_range_ev)[0]
                maps["concentration"][at] = np.clip((got["peak_energies"] - lo) / (hi - lo), 0, 1)
            res = FitResult(
                series=p.series,
                energies_ev=E.tolist(),
                stack=stamp,
                box=tuple(box),
                voxels=int(mask.sum()),
                objects=n,
                white_line_ev=_spread(np.concatenate(found["peak_energies"])),
                e50_ev=_spread(np.concatenate(found["e50"])),
                **capped,
                artifacts=[str(dest)],
            )
            out["histogram"] = hist
            out["histogram_edges"] = np.linspace(lo, hi, HIST_BINS + 1)
            out["mean_spectrum"] = total / fitted if fitted else np.full(len(E), np.nan)
            out.attrs.update(
                pre_max=p.pre_below_ev,
                post_min=p.post_above_ev,
                wl_range=p.wl_range_ev,
                sigma=p.sigma_vox if p.space == "gaussian" else 0.0,
                mask_frac=p.mask_fraction,
                wl_method=f"quad{p.points}" if p.wl == "quadratic" else "kernel",
                wl_sigma=p.kernel_sigma_ev if p.wl == "kernel" else 0.0,
                input_file=os.path.relpath(path, dest.parent),
                meta=json.dumps(res.model_dump(mode="json", exclude={"artifacts"})),
                params=p.model_dump_json(exclude={"overwrite"}),
            )
            if p.median_px > 1:
                out.attrs["median"] = p.median_px
            if p.map_sigma_vox > 0:
                out.attrs["map_sigma"] = p.map_sigma_vox
            if p.cap:
                out.attrs.update(
                    cap=True,
                    cap_voxel_um=p.voxel_um,
                    cap_depth_um=cap.DEPTH_UM,
                    cap_size_um=cap.SIZE_UM[:-1],
                    cap_cos_bins=cap.COS_BINS,
                )
    return res


def fits(
    project: Project,
    series: str,
    dichroism: bool | None = None,
    box: Box | None | Literal["any"] = "any",
    corrected: bool | None = None,
) -> list[Path]:
    """Series `series`' fits, newest first; with `dichroism`, those that took
    it out, or those that left it in; with `box`, those asked for that box,
    None the whole stack; with `corrected`, those of chem.correct's stack, or
    those of energy.stack's."""
    head, found = f"{series}_chem_fit_wl_", []
    for q in (project.work_dir / "artifacts").glob(f"{head}*.h5"):
        # Another series' or a tag's files can be named <series>_chem_fit_wl_<more> too.
        try:
            if series_meta(project, series, f"chem_fit_wl_{q.name[len(head) : -3]}", FitResult) is not None:
                found.append(q)
        except Refused:
            pass
    found = sorted(found, key=lambda q: q.stat().st_mtime_ns, reverse=True)
    asked = {q: fit_params(q) for q in found}
    return [
        q
        for q in found
        if (dichroism is None or asked[q].dichroism == dichroism)
        and box in ("any", asked[q].box)
        and (corrected is None or asked[q].corrected == corrected)
    ]


def fit_params(path: Path) -> FitParams:
    """What fit `path` was asked."""
    with h5py.File(path, "r") as h:
        return FitParams.model_validate_json(h.attrs["params"])


def took_dichroism(path: Path) -> bool:
    """Whether fit `path` took each voxel's dichroism out."""
    return fit_params(path).dichroism


def fit_holds(project: Project, path: Path) -> bool:
    """Whether fit `path` is of its series' stack (or corrected stack) as
    that stands, and the stack holds."""
    with h5py.File(path, "r") as h:
        r = FitResult.model_validate_json(h.attrs["meta"])
    try:
        _, stack = correct.corrected(project, r.series) if fit_params(path).corrected else stacked(project, r.series)
    except Refused:
        return False
    return _stamp(stack) == r.stack
