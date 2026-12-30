"""Particles of a XANES electrode: segmentation, per-particle spectra, and the
same particles followed into another state (chemistry and physical motion).

Made from the 2026-11-18 in-situ ASSB pouch analysis (pristine -> SOC25,
bimodal NCM811), where each step was checked by eye against the volumes:
- particles.segment: small particles kept and touching ones split; the
  hollow cores of big particles are part of the particle but not of its
  solid (chemistry reads solid voxels only).
- particles.table: the particle's spectrum is the mean of its solid core
  voxels at every energy, after the 3x3 median and a local background;
  objects with little Ni (edge jump < `edge_min` of their own contrast
  below the edge) are flagged as not NCM (their normalised spectrum is noise).
- particles.pair: another state's stack read on this state's particles; a
  verdict whether the two scans show the same region at all; the change
  of each particle and its own displacement with the electrode's common
  deformation taken out.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from numpy.fft import irfftn, rfftn
from pydantic import Field, ValidationError
from scipy import ndimage

from tomo_pal import Refused
from tomo_pal.artifacts import load_h5, save_h5
from tomo_pal.dispatch import Context
from tomo_pal.ops.energy import StackParams, StackResult, _stack_reads, _stamp, registered_volumes, stack_keys, stack_path, stacked
from tomo_pal.ops.export import _within
from tomo_pal.ops.registry import InPath, OptOutPath, OutputParams, Result, ZRange, op
from tomo_pal.ops.shiftfit import on_edge
from tomo_pal.ops.volume import data
from tomo_pal.project import Project, Tag


# ---------------------------------------------------------------- helpers


def _mgauss(x: np.ndarray, m: np.ndarray, s: float) -> np.ndarray:
    """Gaussian mean of `x` over mask `m` only."""
    num = ndimage.gaussian_filter(np.where(m, x, 0).astype(np.float32), s)
    den = ndimage.gaussian_filter(m.astype(np.float32), s)
    return num / np.maximum(den, 1e-3)


def otsu(a: np.ndarray, bins: int = 512) -> float:
    """Otsu's threshold of the values `a` (between their 0.1 and 99.9
    percentiles): the split with the largest variance between its sides.
    Their top where they are all alike or not finite: nothing stands out."""
    lo, hi = np.percentile(a, (0.1, 99.9))
    if not (np.isfinite(hi - lo) and lo < hi):
        return float(hi)
    n, edge = np.histogram(a, bins, range=(lo, hi))
    mid = (edge[1:] + edge[:-1]) / 2
    below, total = np.cumsum(n), np.cumsum(n * mid)
    between = (total[-1] * below / below[-1] - total) ** 2 / np.maximum(below * (below[-1] - below), 1)
    return float(mid[np.argmax(between)])


# The particles' level still climbs by this at the second pass: the first mask was mostly something fainter. On 87 BL7C
# volumes (NCM electrodes and powders, solid-state cells) the second pass moves it by 0.79 to 1.12, and by 1.5 to 1.8 on
# the one powder this is for.
CLIMB = 1.25


def normalised(v: np.ndarray, valid: np.ndarray, sigma_px: float, start_pct: float = 80.0, by_otsu: bool | None = None) -> tuple[np.ndarray, bool]:
    """Volume `v` as x = (v - local background) / (local NCM - background):
    background 0, the bright phase (NCM below or above the edge) about 1.
    Levels are masked gaussians of the voxels well outside / inside a first
    mask (the top `100 - start_pct` %, or Otsu's with `by_otsu`), twice
    refined. Where particles fill far less than that, the top is mostly air
    and faint smear and two passes do not bring the level up to theirs (BL7C's
    thin core-shell powder, particles in 5 % of the volume: 0.0086 for 0.0206,
    and half of what was labelled lay on no particle). With `by_otsu` None the
    start is therefore Otsu's mask where the level still climbs at the second
    pass (CLIMB) and the passes, carried on until it rests, come to the level
    Otsu's mask gives: its split may also part a brighter phase from the
    particles, and then the two passes stand. So it is where they find no
    level at all (particles so dense that the top is speckle in them) and
    Otsu's mask does. Returns x and whether Otsu's mask was the start."""

    def passes(m: np.ndarray, most: int, level: list[float]) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros_like(v)
        while len(level) < most and not (len(level) > 1 and abs(level[-1] / level[-2] - 1) < 0.05):
            bg = _mgauss(v, valid & ~ndimage.binary_dilation(m, iterations=4), sigma_px)
            inner = ndimage.binary_erosion(m, iterations=3)
            nc = _mgauss(v, inner, sigma_px)
            den = ndimage.gaussian_filter(inner.astype(np.float32), sigma_px)
            con = np.where(den > 0.02, nc - bg, np.nan)
            cmed = float(np.nanmedian(con[m][:: max(1, m.sum() // 2_000_000)]))
            con = np.where(np.isfinite(con) & (con > 0.3 * cmed), con, cmed)
            x = (v - bg) / con
            m = _hysteresis(np.where(valid, x, 0), 0.42, 0.62)
            level.append(cmed)
        return x, m

    sample = v[valid][:: max(1, valid.sum() // 2_000_000)]
    top: list[float] = []
    split: list[float] = []
    if not by_otsu:
        x, m = passes((v > np.percentile(sample, start_pct)) & valid, 2, top)
        if by_otsu is False or top[1] <= CLIMB * top[0]:
            return x.astype(np.float32), False
    y, _ = passes((v > otsu(sample)) & valid, 2, split)
    if by_otsu:
        return y.astype(np.float32), True
    if np.isfinite(top[1]):
        passes(m, 10, top)
        same = len(top) < 10 and abs(split[1] / top[-1] - 1) < CLIMB - 1
    else:
        same = bool(np.isfinite(split[1]))
    return (y if same else x).astype(np.float32), same


def _hysteresis(x: np.ndarray, low: float, high: float) -> np.ndarray:
    lab, _ = ndimage.label(x > low)
    keep = np.zeros(lab.max() + 1, bool)
    keep[np.unique(lab[x > high])] = True
    keep[0] = False
    return keep[lab]


def _h_maxima_markers(d: np.ndarray, h: float) -> np.ndarray:
    """Labels of the regional maxima of `d` at least `h` high: the h-maxima
    transform by grey reconstruction (d - h dilated under d)."""
    seed = d - h
    prev = None
    rec = seed
    fp = ndimage.generate_binary_structure(3, 3)
    while prev is None or not np.array_equal(rec, prev):
        prev = rec
        rec = np.minimum(ndimage.grey_dilation(rec, footprint=fp), d)
    peaks = (d - rec) >= h - 1e-6
    lab, _ = ndimage.label(peaks, structure=fp)
    return lab


def _watershed(cost: np.ndarray, markers: np.ndarray, mask: np.ndarray, levels: int = 64) -> np.ndarray:
    """Markers flooded over `mask` in order of `cost` (low first), level by
    level; ties go to the larger label (enough for a distance transform)."""
    lab = markers.astype(np.int32).copy()
    lab[~mask] = 0
    fp = ndimage.generate_binary_structure(3, 1)
    lo, hi = float(cost[mask].min()), float(cost[mask].max())
    for t in np.linspace(lo, hi, levels + 1)[1:]:
        free = mask & (cost <= t) & (lab == 0)
        while free.any():
            grown = ndimage.grey_dilation(lab, footprint=fp)
            take = free & (grown > 0)
            if not take.any():
                break
            lab[take] = grown[take]
            free &= ~take
    left = mask & (lab == 0)
    if left.any():
        _, ind = ndimage.distance_transform_edt(lab == 0, return_indices=True)
        lab[left] = lab[tuple(i[left] for i in ind)]
    return lab


def segment_volume(v: np.ndarray, voxel_um: float, field: np.ndarray, *, h: float = 0.6, hole_um2: float = 6.0, min_um3: float = 0.3,
                   pore_rel: float = 0.6, pore_level: float = 0.6, pore_min_d_um: float = 6.0, by_otsu: bool | None = None) -> dict:
    """Particles of volume `v` (bright = particle) inside `field` [y, x]:
    labels, the solid mask (labels less their dark hollow cores and one
    voxel of blur around them), the normalised x, equivalent diameters."""
    v = ndimage.gaussian_filter(v.astype(np.float32), 0.8)
    inf = np.broadcast_to(field, v.shape)
    x, by_otsu = normalised(v, inf, sigma_px=3.2 / voxel_um, by_otsu=by_otsu)
    mask = _hysteresis(np.where(inf, x, 0), 0.42, 0.62)
    hole = hole_um2 / voxel_um**2
    for z in range(mask.shape[0]):
        f = ndimage.binary_fill_holes(mask[z])
        lab2, _ = ndimage.label(f & ~mask[z])
        small = np.bincount(lab2.ravel()) <= hole
        small[0] = False
        mask[z] |= small[lab2]
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_opening(mask, iterations=1)
    edt = ndimage.distance_transform_edt(mask).astype(np.float32)
    es = ndimage.gaussian_filter(edt, 0.7)
    try:  # scikit-image when installed (as the 2026-11-18 analysis ran); the same idea in scipy otherwise
        from skimage.morphology import h_maxima
        from skimage.segmentation import watershed

        markers, _ = ndimage.label(h_maxima(es, h))
        lab = watershed(-es, markers, mask=mask).astype(np.int32)
    except ImportError:
        markers = _h_maxima_markers(es, h)
        lab = _watershed(-es, markers, mask)
    cnt = np.bincount(lab.ravel())
    keep = cnt * voxel_um**3 >= min_um3
    keep[0] = False
    remap = np.zeros(cnt.size, np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1)
    lab = remap[lab]
    # hollow cores: inside (relative depth >= pore_rel) and dark (x < pore_level), in particles of pore_min_d_um or more
    n = lab.max() + 1
    cnt = np.bincount(lab.ravel(), minlength=n)
    d_eq = 2 * (3 * cnt * voxel_um**3 / (4 * np.pi)) ** (1 / 3)
    dist = ndimage.distance_transform_edt(lab > 0)
    dmax = np.zeros(n)
    if n > 1:
        dmax[1:] = ndimage.maximum(dist, lab, np.arange(1, n))
    rel = np.where(lab > 0, dist / np.maximum(dmax[lab], 1), 0)
    cl, _ = ndimage.label((lab > 0) & (rel >= pore_rel) & (ndimage.gaussian_filter(x, 0.6) < pore_level))
    sz = np.bincount(cl.ravel())
    pk = sz >= 4
    pk[0] = False
    pore = pk[cl] & (d_eq[lab] >= pore_min_d_um)
    solid = (lab > 0) & ~ndimage.binary_dilation(pore, iterations=1)
    return dict(labels=lab, solid=solid, x=x, d_eq=d_eq[1:], pore_vox=np.bincount(lab[pore], minlength=n)[1:], vox=cnt[1:], by_otsu=by_otsu)


def _xcorr(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Shift (sub-voxel) moving `b` onto `a` by circular cross-correlation,
    and the normalised peak."""
    A, B = rfftn(a - a.mean()), rfftn(b - b.mean())
    c = irfftn(A * np.conj(B), a.shape)
    k = np.unravel_index(np.argmax(c), c.shape)
    sh = []
    for ax, kk in enumerate(k):
        m1, p1 = list(k), list(k)
        m1[ax], p1[ax] = (kk - 1) % c.shape[ax], (kk + 1) % c.shape[ax]
        y0, ym, yp = c[k], c[tuple(m1)], c[tuple(p1)]
        den = ym - 2 * y0 + yp
        s = kk + (0.5 * (ym - yp) / den if den != 0 else 0.0)
        sh.append(s - c.shape[ax] if s > c.shape[ax] / 2 else s)
    nrm = np.sqrt(((a - a.mean()) ** 2).sum() * ((b - b.mean()) ** 2).sum())
    return np.array(sh), float(c[k] / nrm) if nrm > 0 else 0.0


def _turn(v: np.ndarray, deg: float) -> np.ndarray:
    return ndimage.rotate(v, deg, axes=(1, 2), reshape=False, order=1, mode="constant", cval=0)


def _pad(v: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    out = np.zeros(shape, np.float32)
    s = tuple(slice(0, min(a, b)) for a, b in zip(v.shape, shape))
    out[s] = v[s]
    return out


def _coords(shape: tuple[int, int, int], centre: tuple[float, float], deg: float, sh: np.ndarray, sign: int) -> list[np.ndarray]:
    nz, ny, nx = shape
    cy, cx = centre
    zz, yy, xx = np.mgrid[0:nz, 0:ny, 0:nx].astype(np.float32)
    t = sign * np.deg2rad(deg)
    qy, qx = yy - sh[1] - cy, xx - sh[2] - cx
    return [zz - sh[0], np.cos(t) * qy - np.sin(t) * qx + cy, np.sin(t) * qy + np.cos(t) * qx + cx]


def _tile_plane(fixed: np.ndarray, warped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tile shifts (z, y, x) moving `warped` onto `fixed`, and a plane
    a + b y + c x fitted to each component."""
    nz, ny, nx = fixed.shape
    size = max(64, min(ny, nx) // 4)
    step = max(32, int(size * 0.75))
    dz = min(64, nz)
    res = []
    for z0 in sorted({0, max(0, nz - dz)}):
        for y0 in range(0, ny - size + 1, step):
            for x0 in range(0, nx - size + 1, step):
                f = fixed[z0 : z0 + dz, y0 : y0 + size, x0 : x0 + size]
                m = warped[z0 : z0 + dz, y0 : y0 + size, x0 : x0 + size]
                if f.mean() > 0.05 and m.mean() > 0.05:
                    s, r = _xcorr(f, m)
                    if r > 0.3 and np.all(np.abs(s) < 6):
                        res.append([y0 + size / 2, x0 + size / 2, *s, r])
    res = np.array(res).reshape(-1, 6)
    if len(res) < 4:
        return np.zeros((3, 3)), res
    X = np.c_[np.ones(len(res)), res[:, 0] - ny / 2, res[:, 1] - nx / 2]
    return np.array([np.linalg.lstsq(X, res[:, 2 + k], rcond=None)[0] for k in range(3)]), res


def register_masks(fixed: np.ndarray, moving: np.ndarray, turn_max: float, ctx: Context | None = None) -> dict:
    """Map of `fixed`'s grid into `moving`'s (coordinates to sample `moving`
    at): the turn about z and shift that best overlap two particle masks
    (FFT cross-correlation per trial turn, padded so any z offset is found),
    then planes of tile shifts, three rounds. Also the overlap and the
    per-tile correlation of the result, which says whether the two show the
    same particles at all."""
    nz = fixed.shape[0] + moving.shape[0] + 16
    shape = (nz, max(fixed.shape[1], moving.shape[1]), max(fixed.shape[2], moving.shape[2]))
    centre = ((shape[1] - 1) / 2, (shape[2] - 1) / 2)  # both sit at the canvas origin; turns are about its middle
    F, Mv = _pad(fixed, shape), _pad(moving, shape)
    best = None
    for a in np.r_[np.arange(-turn_max, turn_max + 1e-6, 0.1)]:
        sh, r = _xcorr(F, _turn(Mv, a))
        if best is None or r > best[2]:
            best = (a, sh, r)
    for a in np.arange(best[0] - 0.1, best[0] + 0.101, 0.02):
        sh, r = _xcorr(F, _turn(Mv, a))
        if r > best[2]:
            best = (a, sh, r)
    if ctx:
        ctx.progress(0.5, "turn and shift found")
    pick = None
    for sign in (1, -1):
        cc = _coords(fixed.shape, centre, best[0], best[1], sign)
        on = ndimage.map_coordinates(moving, cc, order=1, cval=0)
        r = float(np.corrcoef(on.ravel()[::7], fixed.ravel()[::7])[0, 1])
        if pick is None or r > pick[0]:
            pick = (r, sign, cc)
    r0, sign, cc = pick
    ny, nx = fixed.shape[1:]
    Yg, Xg = np.mgrid[0:ny, 0:nx].astype(np.float32)
    Yg -= ny / 2
    Xg -= nx / 2
    for _ in range(3):
        on = ndimage.map_coordinates(moving, cc, order=1, cval=0)
        cf, _ = _tile_plane(fixed, on)
        for k in range(3):
            cc[k] -= (cf[k, 0] + cf[k, 1] * Yg + cf[k, 2] * Xg)[None]
    on = ndimage.map_coordinates(moving, cc, order=1, cval=-1)
    inside = on >= 0
    r1 = float(np.corrcoef(np.where(inside, on, 0).ravel()[::7], fixed.ravel()[::7])[0, 1])
    tiles = []
    t = min(max(32, min(ny, nx) // 4), min(ny, nx))
    for y0 in range(0, ny - t + 1, t):
        for x0 in range(0, nx - t + 1, t):
            sl = (slice(None), slice(y0, y0 + t), slice(x0, x0 + t))
            k = inside[sl]
            if k.mean() > 0.5 and fixed[sl][k].std() > 0:
                tiles.append(float(np.corrcoef(fixed[sl][k], on[sl][k])[0, 1]))
    if not tiles:  # a volume smaller than one tile: the whole overlap stands for it
        tiles = [r1]
    return dict(coords=cc, turn_deg=float(best[0]), shift=[float(s) for s in best[1]], sign=int(sign),
                overlap=[r0, r1], tile_r=tiles, inside=float(inside.mean()))


def corrected_stack(path: Path, median_px: int, bg_um: float, voxel_um: float, by_otsu: bool = False) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    """Energies, each energy's volume after a square in-plane median and less
    its local background (masked gaussian of the space well outside the
    particles, which are found on the lowest energy, from Otsu's mask where
    their segmentation was: `by_otsu`), the particle mask, and the voxels
    every energy covers."""
    with h5py.File(path, "r") as h:
        E = h["energies"][()]
        keys = stack_keys(E.tolist(), Path(path).name)
        V = {float(e): np.asarray(h[f"reconstructions/{k}"][()], np.float32) for e, k in zip(E, keys)}
    valid = np.ones(next(iter(V.values())).shape, bool)
    for v in V.values():
        valid &= np.isfinite(v) & (v != 0)
    if median_px > 1:
        for e in V:
            V[e] = ndimage.median_filter(np.nan_to_num(V[e]), (1, median_px, median_px), mode="nearest")
    x, _ = normalised(V[float(E[0])], valid, sigma_px=4.32 / voxel_um, start_pct=85.0, by_otsu=by_otsu)
    ncm = ndimage.binary_opening((x > 0.4) & valid, iterations=1)
    matrix = valid & ~ndimage.binary_dilation(ncm, iterations=2)
    C = {e: (v - _mgauss(v, matrix, bg_um / voxel_um)).astype(np.float32) for e, v in V.items()}
    return E, C, ncm, valid


def _cores(lab: np.ndarray, solid: np.ndarray, valid: np.ndarray, labs: np.ndarray) -> np.ndarray:
    """Each particle's core: one voxel in from its surface when that leaves
    20 voxels, else all of it; solid and valid voxels only."""
    core = np.zeros(lab.shape, np.int32)
    for b, s in zip(labs, (ndimage.find_objects(lab)[b - 1] for b in labs)):
        if s is None:
            continue
        s = tuple(slice(max(0, q.start - 1), q.stop + 1) for q in s)
        m = lab[s] == b
        e = ndimage.binary_erosion(m) if m.sum() > 40 else m
        core[s][e if e.sum() >= 20 else m] = b
    core[~(solid & valid)] = 0
    return core


def spectra(E: np.ndarray, C: dict, core: np.ndarray, labs: np.ndarray) -> dict:
    """Per particle: mean of each energy over its core, the edge jump (last -
    first), edge (the jump over the first energy's mean, the particle's
    contrast below the edge: blur and partial volume scale both alike, so it
    does not change with the particle's size), the normalised spectrum, index
    (mean of the inner energies' normalised values; lower = edge at higher
    energy = more oxidised), E05 and E08 (where the normalised spectrum first
    crosses 0.5, 0.8; linear between energies). Over a jump or a contrast
    that is not positive the ratio is NaN, not upside down."""
    m = np.stack([ndimage.mean(C[float(e)], core, labs) for e in E], 1)
    jump = m[:, -1] - m[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        nrm = np.where(jump[:, None] > 0, (m - m[:, :1]) / jump[:, None], np.nan)
        edge = np.where(m[:, 0] > 0, jump / m[:, 0], np.nan)
    out = dict(jump=jump, edge=edge, index=nrm[:, 1:-1].mean(1), n_core=np.bincount(core.ravel(), minlength=labs.max(initial=0) + 1)[labs])
    for lev, nm in ((0.5, "e05"), (0.8, "e08")):
        e = np.full(len(labs), np.nan)
        for i in range(len(labs)):
            k = np.flatnonzero(nrm[i] >= lev)
            if k.size and k[0] > 0:
                j = k[0]
                e[i] = E[j - 1] + (lev - nrm[i, j - 1]) * (E[j] - E[j - 1]) / (nrm[i, j] - nrm[i, j - 1])
        out[nm] = e
    return out


def particle_shift(A: np.ndarray, B: np.ndarray, m: np.ndarray, R: int = 3) -> tuple[np.ndarray, float]:
    """Sub-voxel shift (z, y, x) that moves the pattern of `A` inside mask `m`
    to where it sits in `B`: integer search (+-R voxels, normalised
    correlation), then Lucas-Kanade with a gain and offset (8 steps)."""
    zi, yi, xi = np.nonzero(m)
    av = A[m] - A[m].mean()
    best, bs = -2.0, (0, 0, 0)
    for dz in range(-R, R + 1):
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                z2, y2, x2 = zi + dz, yi + dy, xi + dx
                ok = (z2 >= 0) & (z2 < B.shape[0]) & (y2 >= 0) & (y2 < B.shape[1]) & (x2 >= 0) & (x2 < B.shape[2])
                if ok.mean() < 0.9:
                    continue
                v = B[z2[ok], y2[ok], x2[ok]]
                v = v - v.mean()
                c = (av[ok] * v).sum() / (np.sqrt((av[ok] ** 2).sum() * (v**2).sum()) + 1e-12)
                if c > best:
                    best, bs = c, (dz, dy, dx)
    d = np.array(bs, float)
    Bp = ndimage.spline_filter(B.astype(np.float64), order=3)
    g = np.gradient(B.astype(np.float64))
    for _ in range(8):
        cz, cy, cx = zi + d[0], yi + d[1], xi + d[2]
        v = ndimage.map_coordinates(Bp, [cz, cy, cx], order=3, prefilter=False, mode="nearest")
        G = np.stack([ndimage.map_coordinates(gk, [cz, cy, cx], order=1, mode="nearest") for gk in g], 1)
        X = np.c_[v, np.ones_like(v)]
        ab, *_ = np.linalg.lstsq(X, A[m], rcond=None)
        step, *_ = np.linalg.lstsq(ab[0] * G, A[m] - X @ ab, rcond=None)
        d += step
        if np.abs(step).max() < 1e-3 or np.abs(d).max() > R + 1:
            break
    return d, float(best)


def collective(pos: np.ndarray, disp: np.ndarray, good: np.ndarray, sigma: float, reach: float) -> np.ndarray:
    """At each particle, the gaussian-weighted (sigma, in-plane, within
    `reach`) mean displacement of the OTHER good particles: the electrode's
    common deformation there."""
    from scipy.spatial import cKDTree

    tr = cKDTree(pos)
    out = np.full(disp.shape, np.nan)
    for i, k in enumerate(tr.query_ball_point(pos, reach)):
        k = [j for j in k if j != i and good[j]]
        if len(k) >= 5:
            w = np.exp(-0.5 * ((pos[k] - pos[i]) ** 2).sum(1) / sigma**2)
            out[i] = (w[:, None] * disp[k]).sum(0) / w.sum()
    return out


# ---------------------------------------------------------------- ops


class SegmentParams(OutputParams):
    volume: InPath  # a reconstruction (exchange/data [z, y, x]); below the edge, particles brightest
    voxel_um: float = Field(gt=0)  # its voxel
    z: ZRange | None = None  # slices [start, stop); default: the particle layer (texture) +- 8 um
    field_frac: float = Field(0.84, gt=0, le=1)  # disc of this fraction of the half width, about the volume's middle
    h: float = Field(0.6, gt=0)  # voxels: distance-transform maxima at least this high split particles
    hole_um2: float = Field(6.0, ge=0)  # holes this small in a slice are filled (a hollow core); larger ones are the space between particles
    min_um3: float = Field(0.3, ge=0)
    pore_rel: float = Field(0.6, gt=0, lt=1)  # hollow core: at least this fraction of the particle's depth inside
    pore_level: float = Field(0.6, gt=0)  # ... and darker than this fraction of the particle level
    pore_min_d_um: float = Field(6.0, ge=0)  # ... in particles this big (thin small ones read dark)
    by_otsu: bool | None = None  # read the particles' level from Otsu's mask, not from the brightest fifth; default: where that is mostly not particles
    out: OptOutPath = None  # default artifacts/<volume stem>_segmentation.h5


class SegmentResult(Result):
    z: tuple[int, int]
    particles: int
    d_eq_um: tuple[float, float, float, float, float]  # 5th, 25th, 50th, 75th, 95th percentile
    hollow: int  # particles with a hollow core of 1 um or more
    pore_share: float  # of the particles' voxels
    by_otsu: bool = False  # their level was read from Otsu's mask, not from the brightest fifth (normalised)


def _segment_out(p: SegmentParams, _: Project) -> dict[str, str]:
    return {"out": f"artifacts/{Path(p.volume).stem}_segmentation.h5"}


def layer_rows(path: Path, margin: int) -> tuple[int, int]:
    """The slices with particle texture (std of every 8th voxel above a
    quarter of the way from the median to the peak), widened by `margin`."""
    with h5py.File(path, "r") as f:
        d = f["exchange/data"]
        t = np.array([np.asarray(d[z, ::8, ::8], np.float32).std() for z in range(d.shape[0])])
    b = np.median(t)
    r = np.flatnonzero(t > b + 0.25 * (t.max() - b))
    return max(0, int(r.min()) - margin), min(len(t), int(r.max()) + 1 + margin)


def _bind_segment(p: SegmentParams, project: Project) -> SegmentParams:
    if p.z is not None:
        _within(p.z, data(p.volume).shape[0])
    return p


@op("particles.segment", cost="job", params=SegmentParams, result=SegmentResult, default_out=_segment_out, bind=_bind_segment, scans=())
def segment(ctx: Context, p: SegmentParams) -> SegmentResult:
    """Particles of reconstruction `volume`, taken below the absorption edge
    where they are the brightest phase: x = (v - local background) /
    (local particle level - background) by masked gaussians (3.2 um) from
    the brightest fifth, or from Otsu's mask where that is mostly not
    particles, a sparse powder (`by_otsu` true where faint smear is labelled
    all the same, false where only grains brighter than the particles are:
    look at the labels over the volume); hysteresis 0.62 / 0.42; holes up to
    `hole_um2` filled in each slice and closed holes in 3-D (hollow cores, not
    the space between particles); touching particles split by a watershed of
    the distance transform from its maxima `h` voxels high; pieces under
    `min_um3` dropped. The hollow cores of particles of `pore_min_d_um` or
    more (inside `pore_rel` of their depth and darker than `pore_level`) stay
    in the label but leave the solid mask, with one voxel of blur. Writes
    labels, solid, x, z0 and the per-particle d_eq, voxels and pore voxels."""
    path = Path(p.volume)
    z = p.z or layer_rows(path, int(round(8.0 / p.voxel_um)))
    with h5py.File(path, "r") as f:
        v = np.asarray(f["exchange/data"][z[0] : z[1]], np.float32)
    ny, nx = v.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    field = np.hypot(yy - (ny - 1) / 2, xx - (nx - 1) / 2) <= p.field_frac * min(ny, nx) / 2
    ctx.progress(0.1, "segmenting")
    r = segment_volume(v, p.voxel_um, field, h=p.h, hole_um2=p.hole_um2, min_um3=p.min_um3, pore_rel=p.pore_rel,
                       pore_level=p.pore_level, pore_min_d_um=p.pore_min_d_um, by_otsu=p.by_otsu)
    pore_d = 2 * (3 * r["pore_vox"] * p.voxel_um**3 / (4 * np.pi)) ** (1 / 3)
    res = SegmentResult(z=tuple(z), particles=int(r["labels"].max()),
                        d_eq_um=tuple(float(q) for q in np.percentile(r["d_eq"], (5, 25, 50, 75, 95))) if len(r["d_eq"]) else (0.0,) * 5,
                        hollow=int((pore_d >= 1.0).sum()), pore_share=float(r["pore_vox"].sum() / max(r["vox"].sum(), 1)), by_otsu=r["by_otsu"],
                        artifacts=[p.out])
    save_h5(p.out, res.model_dump(mode="json", exclude={"artifacts"}) | {"voxel_um": p.voxel_um, "volume": str(path), "params": p.model_dump(mode="json")},
            labels=r["labels"], solid=r["solid"].astype(np.uint8), x=r["x"].astype(np.float16), field=field.astype(np.uint8),
            d_eq=r["d_eq"], vox=r["vox"], pore_vox=r["pore_vox"])
    return res


class TableParams(OutputParams):
    series: Tag
    segmentation: InPath  # particles.segment output of the same mount
    voxel_um: float = Field(gt=0)  # the stack's voxel
    median_px: int = Field(3, ge=0)
    bg_um: float = Field(6.5, gt=0)  # local background: gaussian of the space outside the particles
    turn_max_deg: float = Field(1.5, ge=0)  # searched turn between the segmentation and the stack
    edge_min: float = Field(0.3, ge=0)  # the jump over the contrast below the edge; below: little Ni, not NCM
    out: OptOutPath = None  # default artifacts/<series>_particle_table.h5


class TableResult(Result):
    series: str
    stack: tuple[int, int]
    particles: int
    ncm: int  # flagged ok (enough core voxels, enough Ni, a sane index)
    not_ncm: int  # little Ni
    cut: int = 0  # on the edge of the segmentation's disc or slices: they go on past it (`field`)
    by_otsu: bool = False  # the stack's particle mask starts from Otsu's, as the segmentation's did
    overlap: float  # of the segmentation's particles with the stack's, after registration
    turn_deg: float
    index_median: float | None
    e05_median_ev: float | None


def _table_out(p: TableParams, _: Project) -> dict[str, str]:
    # Not <series>_particles.h5: that is chem.particles' file, of another layout.
    return {"out": f"artifacts/{p.series}_particle_table.h5"}


def _table_reads(p: TableParams, project: Project) -> list[str]:
    s = StackParams(series=p.series)
    return [*_stack_reads(s, project), str(stack_path(project, s.series))]


def labels_on(
    seg: dict, arrays: dict, target: np.ndarray, at: tuple[int, int], ratio: int, turn_max: float, ctx: Context | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """A segmentation's labels, solid mask and field (where it looked for
    particles: its disc, over its slices) sampled on the grid of mask
    `target`, `ratio` segmentation voxels per target voxel; `at` is the
    (y, x) of the target's first voxel in the volume it was cut from."""
    lab, sol = arrays["labels"], arrays["solid"].astype(np.float32)
    r = ratio
    nz2 = lab.shape[0] // r * r
    ny2, nx2 = lab.shape[1] // r * r, lab.shape[2] // r * r
    occ = (lab[:nz2, :ny2, :nx2] > 0).reshape(nz2 // r, r, ny2 // r, r, nx2 // r, r).mean((1, 3, 5)).astype(np.float32)
    occ = _pad(occ[:, at[0] :, at[1] :], (occ.shape[0], *target.shape[1:]))
    reg = register_masks(target.astype(np.float32), occ, turn_max, ctx)
    cc = reg["coords"]
    q = [(c + o) * r + (r - 1) / 2 for c, o in zip(cc, (0, *at))]
    inside = (q[0] >= 0) & (q[0] <= lab.shape[0] - 1)
    q[0] = np.clip(q[0], 0, lab.shape[0] - 1)
    lab_t = np.where(inside, ndimage.map_coordinates(lab, q, order=0, cval=0), 0).astype(np.int32)
    sol_t = (ndimage.map_coordinates(sol, q, order=1, cval=0) >= 0.5) & (lab_t > 0)
    field_t = inside & (ndimage.map_coordinates(arrays["field"].astype(np.uint8), q[1:], order=0, cval=0) > 0)
    reg.pop("coords")
    return lab_t, sol_t, field_t, reg


def _segmentation(path: str) -> None:
    """Refused unless `path` is particles.segment's file, told by the result
    its meta records: a table holds voxel_um, labels and solid as well."""
    with h5py.File(path, "r") as f:
        held = json.loads(f.attrs.get("meta", "{}"))
    for by, result in (("particles.segment", SegmentResult), ("particles.table", TableResult), ("particles.pair", PairResult)):
        try:
            result.model_validate(held)
        except ValidationError:
            continue
        if by == "particles.segment":
            return
        raise Refused(f"{Path(path).name} is {by}'s file, not a segmentation of particles.segment")
    raise Refused(f"{Path(path).name} is not a segmentation of particles.segment")


def _bind_table(p: TableParams, project: Project) -> TableParams:
    _segmentation(p.segmentation)
    stacked(project, p.series)
    return p


@op("particles.table", cost="job", params=TableParams, result=TableResult, default_out=_table_out, bind=_bind_table, xanes=True, reads=_table_reads, scans=())
def table(ctx: Context, p: TableParams) -> TableResult:
    """Per particle of `segmentation`, from series `series`' stack: every
    energy after a `median_px` square median and less its local background,
    averaged over the particle's solid core (one voxel in, its hollow core
    out), normalised by the edge jump (last - first energy) -> index (mean
    of the inner energies; lower = more oxidised), E05, E08, the jump and
    edge (the jump over the particle's contrast at the first energy: below
    `edge_min` the object has little Ni and is flagged not NCM). The segmentation is
    registered onto the stack by its particle mask (turn within
    `turn_max_deg`, shift, planes). Writes the table, the labels and solid
    mask on the stack grid, the stack's particle mask and `field`, where the
    segmentation looked for particles (its `field_frac` disc over its
    slices): past it a particle has no label, and one on its edge (`cut`)
    is labelled in part."""
    ctx.project.reload()
    stack, path = stacked(ctx.project, p.series)
    stamp = _stamp(path)
    _segmentation(p.segmentation)
    meta, arr = load_h5(p.segmentation)
    ratio = int(round(p.voxel_um / meta["voxel_um"]))
    if ratio < 1 or abs(p.voxel_um / meta["voxel_um"] - ratio) > 0.05:
        raise Refused(f"the stack's voxel {p.voxel_um} um is not a whole multiple of the segmentation's {meta['voxel_um']} um")
    ctx.progress(0.05, "stack")
    by_otsu = bool(meta.get("by_otsu"))
    E, C, ncm, valid = corrected_stack(path, p.median_px, p.bg_um, p.voxel_um, by_otsu)
    ctx.progress(0.3, "registering the segmentation")
    lab, sol, field, reg = labels_on(meta, arr, ncm, (stack.box[1][0], stack.box[2][0]), ratio, p.turn_max_deg, ctx)
    labs = np.unique(lab)
    labs = labs[labs > 0]
    if labs.size == 0:
        raise Refused("no particle of the segmentation falls on the stack")
    core = _cores(lab, sol, valid, labs)
    sp = spectra(E, C, core, labs)
    d_eq = arr["d_eq"][labs - 1]
    ok = (sp["n_core"] >= 3) & (sp["edge"] >= p.edge_min) & (sp["index"] > 0) & (sp["index"] < 1.6)
    cz, cy, cx = (np.array(c) for c in zip(*ndimage.center_of_mass(np.ones_like(lab, np.uint8), lab, labs)))
    res = TableResult(series=p.series, stack=stamp, particles=int(labs.size), ncm=int(ok.sum()), not_ncm=int((sp["edge"] < p.edge_min).sum()),
                      cut=int(on_edge(lab, field)[labs].sum()), by_otsu=by_otsu,
                      overlap=reg["overlap"][1], turn_deg=reg["turn_deg"],
                      index_median=float(np.nanmedian(sp["index"][ok])) if ok.any() else None,
                      e05_median_ev=float(np.nanmedian(sp["e05"][ok])) if ok.any() else None, artifacts=[p.out])
    save_h5(p.out, res.model_dump(mode="json", exclude={"artifacts"}) | {"voxel_um": p.voxel_um, "registration": reg, "energies": E.tolist(),
                                                                         "segmentation": str(p.segmentation), "params": p.model_dump(mode="json")},
            label=labs, d_eq=d_eq, z=cz, y=cy, x=cx, n_core=sp["n_core"], jump=sp["jump"], edge=sp["edge"], index=sp["index"],
            e05=sp["e05"], e08=sp["e08"], ok=ok, labels=lab, solid=sol.astype(np.uint8), ncm=ncm.astype(np.uint8), valid=valid.astype(np.uint8),
            field=field.astype(np.uint8))
    return res


class PairParams(OutputParams):
    table: InPath  # particles.table of state A (its particles are followed); B is read at its voxel_um, median_px and bg_um
    series_b: Tag  # state B's series
    turn_max_deg: float = Field(3.0, ge=0)
    same_region_r: float = Field(0.5, gt=0, lt=1)  # median tile correlation of the two particle masks for 'the same region'
    motion: bool = True
    collective_sigma_um: float = Field(15.0, gt=0)
    out: OptOutPath = None  # default artifacts/<series A>_<series B>_pair.h5


class PairResult(Result):
    same_region: bool
    tile_r_median: float
    overlap: float
    turn_deg: float
    particles: int  # NCM particles of A read in B
    d_index_median: float | None  # B - A (negative: oxidised)
    d_e05_median_ev: float | None
    motion_median_um: float | None  # own displacement (common deformation out), 3-D
    motion_by_radius: list[tuple[float, float, float]] | None  # (r from, to (um), median um): grows outward = geometry, not motion


def _pair_out(p: PairParams, _: Project) -> dict[str, str]:
    # _particles: the table's default name before it was chem.particles' alone.
    a = Path(p.table).stem.replace("_particle_table", "").replace("_particles", "")
    return {"out": f"artifacts/{a}_{p.series_b}_pair.h5"}


def _table(path: Path) -> dict:
    """The meta of particles.table's file `path`; refused where it is another
    op's (chem.particles' ends in _particles.h5 too, as particles.segment's did)."""
    with h5py.File(path, "r") as f:
        held = json.loads(f.attrs.get("meta", "{}"))
        if not {"series", "stack", "energies"} <= held.keys() or "ok" not in f:
            raise Refused(f"{Path(path).name} is not a table of particles.table")
    return held


def _to_pair(project: Project, p: PairParams) -> tuple[dict, StackResult, Path, Path]:
    """Table `table`'s meta, A's StackResult and both states' stacks; refused while the table is
    of an earlier stack of A's or follows no NCM particle, or B's stack does
    not hold or is of other energies: at particles.pair's submit and again
    at its run."""
    meta = _table(p.table)
    stack_a, path_a = stacked(project, meta["series"])
    if list(_stamp(path_a)) != list(meta["stack"]):
        raise Refused(f"{Path(p.table).name} is of an earlier stack of series {meta['series']}: table it again with particles.table")
    with h5py.File(p.table, "r") as f:
        if not f["ok"][()].any():
            raise Refused(f"{Path(p.table).name} has no NCM particle to follow")
    _, path_b = stacked(project, p.series_b)
    with h5py.File(path_b, "r") as h:
        e_b = h["energies"][()]
    if e_b.shape != np.shape(meta["energies"]) or np.abs(e_b - meta["energies"]).max() >= 0.005:
        raise Refused(f"series {p.series_b}'s energies are not series {meta['series']}'s: the index compares the same energies")
    return meta, stack_a, path_a, path_b


def _bind_pair(p: PairParams, project: Project) -> PairParams:
    _to_pair(project, p)
    return p


def _pair_reads(p: PairParams, project: Project) -> list[str]:
    """Both states' stacks: B's, and A's the table was read from."""
    series = [p.series_b]
    if Path(p.table).is_file():
        series.append(_table(p.table)["series"])
    reads: list[str] = []
    for s in (StackParams(series=t) for t in series):
        reads += [*_stack_reads(s, project), str(stack_path(project, s.series))]
    return reads


@op("particles.pair", cost="job", params=PairParams, result=PairResult, default_out=_pair_out, bind=_bind_pair, xanes=True, reads=_pair_reads, scans=())
def pair(ctx: Context, p: PairParams) -> PairResult:
    """State B (series `series_b`) read on the particles of state A's
    `table`: B's stack is corrected as A's was (the table's voxel_um,
    median_px and bg_um) and registered onto A's grid
    by the two particle masks (turn within `turn_max_deg`, shift, planes).
    The median correlation of the masks in tiles decides whether the two
    scans show the same region (`same_region_r`); a remounted or moved
    sample that shows other particles is reported and nothing else is
    written. Otherwise, per NCM particle of A: B's spectrum over A's core ->
    index, E05, E08 and their changes. With `motion`, each particle's own
    3-D displacement: its post-edge pattern inside its mask matched into B
    (sub-voxel), less the common deformation (gaussian mean of the other
    particles' displacements, `collective_sigma_um`), with the field
    radius: displacements that grow toward the rim are a geometry
    difference of the two reconstructions, not motion. The measurement
    floor is the same pairing of two independent halves of one state
    (recon.run frames even / odd)."""
    ctx.project.reload()
    meta_a, stack_a, path_a, path_b = _to_pair(ctx.project, p)
    A = load_h5(p.table)[1]
    ok = A["ok"].astype(bool)
    # One correction for both states: the table's.
    voxel_um, corr = meta_a["voxel_um"], (meta_a["params"]["median_px"], meta_a["params"]["bg_um"], meta_a["voxel_um"], bool(meta_a.get("by_otsu")))
    ctx.progress(0.05, "stack B")
    Eb, Cb, ncm_b, valid_b = corrected_stack(path_b, *corr)
    ctx.progress(0.3, "registering B onto A")
    reg = register_masks(A["ncm"].astype(np.float32), ncm_b.astype(np.float32), p.turn_max_deg, ctx)
    tiles = reg["tile_r"]
    tr = float(np.median(tiles)) if tiles else 0.0
    same = tr >= p.same_region_r
    info = {k: v for k, v in reg.items() if k != "coords"}
    if not same:
        res = PairResult(same_region=False, tile_r_median=tr, overlap=reg["overlap"][1], turn_deg=reg["turn_deg"], particles=0,
                         d_index_median=None, d_e05_median_ev=None, motion_median_um=None, motion_by_radius=None, artifacts=[p.out])
        save_h5(p.out, res.model_dump(mode="json", exclude={"artifacts"}) | {"registration": info}, tile_r=np.array(tiles))
        return res
    cc = reg["coords"]
    vb = ndimage.map_coordinates(valid_b.astype(np.float32), cc, order=1, cval=0) > 0.99
    on = {e: ndimage.map_coordinates(c, cc, order=1, cval=0).astype(np.float32) for e, c in Cb.items()}
    lab, sol = A["labels"], A["solid"].astype(bool)
    labs = A["label"][ok]
    core = _cores(lab, sol, A["valid"].astype(bool) & vb, labs)
    sp = spectra(Eb, on, core, labs)
    ia = A["index"][ok]
    cols = dict(label=labs, d_eq=A["d_eq"][ok], z=A["z"][ok], y=A["y"][ok], x=A["x"][ok], index_a=ia, e05_a=A["e05"][ok], e08_a=A["e08"][ok],
                index_b=sp["index"], e05_b=sp["e05"], e08_b=sp["e08"], jump_b=sp["jump"], d_index=sp["index"] - ia, d_e05=sp["e05"] - A["e05"][ok])
    mm, mrad = None, None
    if p.motion:
        ctx.progress(0.6, "motion")
        # A's own post-edge, corrected as the table was, and B's on A's grid
        ea, Ca, _, _ = corrected_stack(path_a, *corr)
        pa, pb = Ca[float(ea[-1])], on[float(Eb[-1])]
        obj = ndimage.find_objects(lab)
        disp = np.full((labs.size, 3), np.nan)
        cc_ = np.full(labs.size, np.nan)
        for i, b in enumerate(labs):
            s = obj[b - 1]
            if s is None:
                continue
            s = tuple(slice(max(0, q.start - 6), min(n, q.stop + 6)) for q, n in zip(s, lab.shape))
            m = ndimage.binary_dilation(lab[s] == b)
            if m.sum() >= 8:
                d, c = particle_shift(pa[s], pb[s], m)
                disp[i], cc_[i] = d * voxel_um, c
        good = np.isfinite(disp).all(1) & (cc_ > 0.5) & (np.abs(disp) < 2.0).all(1)
        pos = np.c_[cols["y"], cols["x"]] * voxel_um
        com = collective(pos, disp, good, p.collective_sigma_um, 3 * p.collective_sigma_um)
        own = disp - com
        mag = np.where(good, np.linalg.norm(own, axis=1), np.nan)
        with h5py.File(registered_volumes(ctx.project, meta_a["series"])[stack_a.reference], "r") as h:
            ny, nx = h["exchange/data"].shape[1:]
        _, (y0, _), (x0, _) = stack_a.box
        rf = np.hypot(cols["y"] + y0 - (ny - 1) / 2, cols["x"] + x0 - (nx - 1) / 2) * voxel_um
        cols.update(dz=disp[:, 0], dy=disp[:, 1], dx=disp[:, 2], match=cc_, common_dz=com[:, 0], common_dy=com[:, 1], common_dx=com[:, 2], own_um=mag, r_um=rf)
        mm = float(np.nanmedian(mag)) if np.isfinite(mag).any() else None
        edges = np.linspace(0, np.nanmax(rf) + 1e-6, 6)
        mrad = [(float(a), float(b), float(np.nanmedian(mag[(rf >= a) & (rf < b)]))) for a, b in zip(edges[:-1], edges[1:]) if np.isfinite(mag[(rf >= a) & (rf < b)]).any()]
    res = PairResult(same_region=True, tile_r_median=tr, overlap=reg["overlap"][1], turn_deg=reg["turn_deg"], particles=int(labs.size),
                     d_index_median=float(np.nanmedian(cols["d_index"])), d_e05_median_ev=float(np.nanmedian(cols["d_e05"])),
                     motion_median_um=mm, motion_by_radius=mrad, artifacts=[p.out])
    save_h5(p.out, res.model_dump(mode="json", exclude={"artifacts"}) | {"registration": info, "table": str(p.table), "params": p.model_dump(mode="json")},
            tile_r=np.array(tiles), **{k: np.asarray(v) for k, v in cols.items()})
    return res
