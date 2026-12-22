"""Particles that move between the energies of one run, and moving them back.

A powder layer settles while a 3D-XANES run is measured, and its particles
do not all move alike. energy.register carries each energy onto the
reference with one transform and a smooth field, which cannot follow a
particle that moves against its neighbours. What is left shows as a
direction term: a particle's bottom surface (+z) reads another edge energy
than its top (-z), its sign the sign of the shift times the slope of the
spectrum. Seen 2026-12-17 (bin 4, 0.54 um voxels):
- amorphous LNM91, 2 mm run 1: 8333 and 8347 eV sit +0.22 voxel in z from
  8368 eV, falling in measurement order to 0; x and y do not move; even
  below the edge, so it is not chemistry. Bottom - top surface dE +0.56..
  +0.63 eV at 2-6 mm;
- a core-shell 400 C powder: the layer shrinks ~5 % in z over the run and
  the particles scatter about that by 0.19 -> 0.76 voxel; bottom - top +1.45 eV.
Two half turns of one energy agree within 0.13 voxel: nothing moves within
an energy, so the motion is between energies.

The correction, measured in each run itself (a reference run's shifts copied
to another run leave +0.001..+0.128 eV; its own -0.013..+0.046 eV):
1. per energy, each particle's rigid shift against the run's reference
   energy, by Gauss-Newton on B(p - s) = g A(p) + o over the particle's cell
   (the particle and the space nearer to it than to any other, in the valid
   region); the gain g and offset o are nuisance terms, so the contrast may
   change across the edge;
2. `per_energy` (BL7C's method v1): each particle's own shift at each
   energy, where it failed the energy's robust affine fit of the others'
   over (y, x) at its centre (a layer of particles is too thin for a z
   term: it read a particle off the layer at many voxels), not past the
   match's own bound; `line`: per particle a straight line over the energies in
   measurement order (outliers out), then the median of the lines of the
   particles within 15 um (for a creep coherent and linear in time);
3. every particle moves, also those cut by the valid region or the volume
   (they move their own voxels by their own shift where it was measured at
   enough energies, else their neighbours' median): left unmoved they kept
   their skew in the maps (289 of 391 big particles of the core-shell run);
4. each energy's volume is resampled once, by a cubic spline, at p - D(p).
Never a whole-volume affine warp: it stretches the particles (cap -0.50 eV).

Known answers planted in the real core-shell volumes (BL7C, 2026-12-17; 40
particles each): `per_energy` takes out 99 % of a planted motion (rigid z
0 -> 1.2 voxel over the run, 0.3 voxel scatter; the particles' bottom - top
error 3.31 -> 0.08 eV), untouched particles stay (-0.003 eV), and it keeps
57 % of a planted +-0.3 eV top/bottom gradient (on the thick slab, 133
untouched particles: 98.9 %, +0.001 eV, 54.6 %, these functions equal to
the kit; 50-55 % on the test phantom): at the edge energies a real top/bottom difference changes a
particle's shape like a z shift, and its own shift takes part of it, so its
top/bottom differences are lower bounds. `line` there took out 74 % of the
motion, kept 77 % of the gradient and moved untouched particles by
-0.17 eV; on the amorphous 2 mm run it kept 96 % (75 % with each particle's
own line alone), bottom - top after -0.013 +- 0.014 eV. On the real runs the
edge energies' residual shifts (0.12-0.19 voxel) move with the other
energies' (r 0.8-1.0, in z, y and x) and do not flip sign across the edge:
motion, not chemistry."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

REACH_UM = 15.0  # neighbours whose median a particle takes
MAX_SHIFT_VOX = 4.0  # a particle's match gives up past this
MAX_SHIFT_UM = 2.16  # BL7C's method v1: MAX_SHIFT_VOX on 0.54 um voxels, the same um at another voxel
SMOOTH_VOX = 0.5  # the gaussian the match takes its gradients under; on 0.54 um voxels (times shiftfit.per_bin4 on finer ones)
LINE_OFF_VOX = 0.3  # a shift this far off its particle's line is left out of the line; likewise
SHIFT_SLACK_VOX = 0.1  # a cut particle's own shift counts under the largest shift less this; likewise
FIT_MIN = 0.5  # r^2 of a particle's match for its shift to count
LINE_MIN = 5  # measured energies a particle's straight line needs
OWN_LINE_MIN = 6  # ... a particle cut by the valid region, to keep its own line
LINE_NEAR = 5  # particles within REACH_UM, itself included, to take their median line
FILL_NEAR = 3  # measured particles within REACH_UM a cut particle without a line takes the median of

# What moved a particle (`regularised`'s source).
NONE, OWN, NEIGHBOURS, NEAREST, AFFINE = 0, 1, 2, 3, 4
SOURCES = {NONE: "none", OWN: "own", NEIGHBOURS: "neighbours", NEAREST: "nearest", AFFINE: "affine"}

Mode = Literal["line", "per_energy"]


def cells(labels: np.ndarray, inside: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where each particle of `labels` is matched and moved. A particle with
    `inside[label]` (whole in the valid region) has its cell: every voxel of
    `valid` nearer to it than to any other particle (the space about it moves
    with it). The others have their own voxels. Returns the two label
    volumes, disjoint."""
    solid = labels > 0
    ind = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    near = np.where(solid, labels, labels[tuple(ind)])
    del ind
    inside = np.asarray(inside, bool)
    own = np.where(inside[near] & valid, near, 0).astype(np.int32)
    rest = np.where((own == 0) & solid, labels, 0).astype(np.int32)
    return own, rest


def particle_shifts(
    A: np.ndarray,
    B: np.ndarray,
    zones: np.ndarray,
    ids: np.ndarray | list[int],
    n: int | None = None,
    iters: int = 8,
    smooth: float = SMOOTH_VOX,
    smax: float = MAX_SHIFT_VOX,
) -> dict[str, np.ndarray]:
    """Per particle `i` of `ids`: the rigid shift s (z, y, x voxels) with
    B(p - s) = g A(p) + o over its zone (`zones` == i), by Gauss-Newton on
    s, g and o (gradients of B under a gaussian of `smooth` voxels; steps
    clipped to 1 voxel; stops under 0.005 voxel), and the r^2 of that match.
    A particle whose shift passes `smax` gives up (ok False). Arrays over
    labels 0..n-1: shift [n, 3] (NaN: not measured), r2, gain, ok."""
    A = np.asarray(A, np.float32)
    B = np.asarray(B, np.float32)
    n = int(zones.max()) + 1 if n is None else n
    out = dict(
        shift=np.full((n, 3), np.nan, np.float32),
        r2=np.full(n, np.nan, np.float32),
        gain=np.full(n, np.nan, np.float32),
        ok=np.zeros(n, bool),
    )
    Bs = ndimage.spline_filter(B, order=3, output=np.float32, mode="nearest")
    Bg = ndimage.gaussian_filter(B, smooth) if smooth else B
    gB = [g.astype(np.float32) for g in np.gradient(Bg)]
    objs = ndimage.find_objects(zones)
    for i in ids:
        i = int(i)
        if i - 1 >= len(objs) or objs[i - 1] is None:
            continue
        sl = objs[i - 1]
        sub = zones[sl] == i
        P = (np.argwhere(sub) + np.array([s.start for s in sl])).astype(np.float32)
        a = A[sl][sub]
        if len(a) < 30 or a.std() <= 0:
            continue
        s = np.zeros(3, np.float32)
        ok = True
        for _ in range(iters):
            q = (P - s).T
            b = ndimage.map_coordinates(Bs, q, order=3, mode="nearest", prefilter=False)
            G = [ndimage.map_coordinates(g, q, order=1, mode="nearest") for g in gB]
            cf, *_ = np.linalg.lstsq(np.stack([*G, a, np.ones_like(a)], 1), b, rcond=None)
            d = np.clip(cf[:3], -1.0, 1.0)
            s = s + d.astype(np.float32)
            if np.abs(s).max() > smax:
                ok = False
                break
            if np.abs(d).max() < 0.005:
                break
        b = ndimage.map_coordinates(Bs, (P - s).T, order=3, mode="nearest", prefilter=False)
        X = np.stack([a, np.ones_like(a)], 1)
        cf, *_ = np.linalg.lstsq(X, b, rcond=None)
        res = b - X @ cf
        out["shift"][i] = s
        out["r2"][i] = 1 - res.var() / max(b.var(), 1e-30)
        out["gain"][i] = cf[0]
        out["ok"][i] = ok
    return out


def good(m: dict[str, np.ndarray], fit_min: float = FIT_MIN) -> np.ndarray:
    """Which of `particle_shifts`' shifts count: converged, matched with
    r^2 over `fit_min`."""
    return m["ok"] & (m["r2"] > fit_min) & np.isfinite(m["shift"]).all(-1)


def lines(
    S: np.ndarray, ok: np.ndarray, ids, ref: int, pos_um: np.ndarray | None = None, reach_um: float = REACH_UM, off: float = LINE_OFF_VOX
) -> tuple[np.ndarray, np.ndarray]:
    """[nE, n, 3]: per particle of `ids` and axis, the straight line over
    the energy index through its shifts `S` [nE, n, 3] where `ok` [nE, n]
    (fitted again without the points off it by more than `off` voxel and three
    times the median; 0 with fewer than LINE_MIN), zero at energy `ref`. With
    positions `pos_um` [n, 3], each line is then the median of the own lines
    of the particles of `ids` within `reach_um` of it, itself included, where
    there are LINE_NEAR: a particle with no line of its own is none of them.
    And [n], where each particle's line came from: OWN, NEIGHBOURS or NONE."""
    nE = S.shape[0]
    x = np.arange(nE, dtype=float)
    L = np.zeros(S.shape, np.float32)
    how = np.full(S.shape[1], NONE, np.int8)
    for j in ids:
        fitted = 0
        for q in range(3):
            y = S[:, j, q].astype(float)
            w = ok[:, j] & np.isfinite(y)
            if w.sum() < LINE_MIN:
                continue
            cf = np.polyfit(x[w], y[w], 1)
            res = np.abs(y - np.polyval(cf, x))
            w2 = w & (res <= max(off, 3 * np.median(res[w])))
            if w2.sum() >= LINE_MIN:
                cf = np.polyfit(x[w2], y[w2], 1)
            L[:, j, q] = np.polyval(cf, x)
            fitted += 1
        if fitted == 3:
            how[j] = OWN
    L[ref] = 0.0
    if pos_um is None or reach_um <= 0:
        return L, how
    idl = np.array([j for j in ids if np.isfinite(pos_um[j]).all()], int)
    lined = idl[how[idl] == OWN] if idl.size else idl
    if not lined.size:
        return L, how
    tree = cKDTree(pos_um[lined])
    smoothed = L.copy()
    for j in idl:
        nb = lined[tree.query_ball_point(pos_um[j], reach_um)]
        if len(nb) >= LINE_NEAR:
            smoothed[:, j] = np.median(L[:, nb], axis=1)
            how[j] = NEIGHBOURS
    return smoothed, how


def _robust(X: np.ndarray, y: np.ndarray, it: int = 6) -> np.ndarray:
    """Least squares of y on X under Tukey's biweight (c 4.685), `it` rounds."""
    w = np.ones(len(y))
    for _ in range(it):
        cf, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
        r = y - X @ cf
        s = 1.4826 * np.median(np.abs(r)) + 1e-9
        w = np.clip(1 - (r / (4.685 * s)) ** 2, 0, None) ** 2
    return cf


def regularised(
    S: np.ndarray,
    ok: np.ndarray,
    inside,
    others,
    ref: int,
    pos_vox: np.ndarray,
    voxel_um: float,
    mode: Mode = "line",
    reach_um: float = REACH_UM,
    smax: float = MAX_SHIFT_VOX,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """The shift [nE, n, 3] each particle moves by at each energy, from the
    measured shifts `S` [nE, n, 3] where `ok`, and where each came from
    [n] (`SOURCES`). `inside`: the particles measured on their cells; `others`:
    those cut by the valid region, measured on their own voxels.
    - line: the inside particles' `lines` with the neighbours' median; a cut
      particle measured at OWN_LINE_MIN energies (within `smax` less
      SHIFT_SLACK_VOX) takes its line as `lines` gives it among the cut ones:
      the median of their own lines within `reach_um` where LINE_NEAR have
      one, else its own; else it takes the median line of the inside
      particles within `reach_um` (FILL_NEAR of them), else the nearest's.
    - per_energy: each particle's own shift where measured; else, at that
      energy, the robust affine fit of the inside particles' measured shifts
      over (y, x), at its centre; with fewer than 4 of them, or a fit of
      `smax` or more (no match reads that far), none (it stays there, and
      its source is NONE).
    `scale` (shiftfit.per_bin4): LINE_OFF_VOX and SHIFT_SLACK_VOX times it."""
    nE, n, _ = S.shape
    inside = [int(j) for j in inside]
    others = [int(j) for j in others]
    pos_um = pos_vox * voxel_um
    src = np.zeros(n, np.int8)
    oko = ok & (np.abs(np.nan_to_num(S, nan=np.inf)).max(-1) < smax - SHIFT_SLACK_VOX * scale)
    if mode == "line":
        L, how = lines(S, ok, inside, ref, pos_um, reach_um, LINE_OFF_VOX * scale)
        src[inside] = how[inside]
        # A cut particle without a line of its own takes those of the inside particles that hold one.
        idl = np.array([j for j in inside if how[j] != NONE and np.isfinite(pos_um[j]).all()], int)
        tree = cKDTree(pos_um[idl]) if idl.size else None
        if tree is not None:
            for j in others:
                if not np.isfinite(pos_um[j]).all():
                    continue
                nb = tree.query_ball_point(pos_um[j], reach_um)
                if len(nb) >= FILL_NEAR:
                    L[:, j] = np.median(L[:, idl[nb]], axis=1)
                    src[j] = NEIGHBOURS
                else:
                    L[:, j] = L[:, idl[tree.query(pos_um[j])[1]]]
                    src[j] = NEAREST
        Lo, how_o = lines(S, oko, others, ref, pos_um, reach_um, LINE_OFF_VOX * scale)
        for j in others:
            if oko[:, j].sum() >= OWN_LINE_MIN:
                L[:, j] = Lo[:, j]
                src[j] = how_o[j]
        return L, src
    L = np.zeros(S.shape, np.float32)
    ctr = np.nanmax(pos_vox, 0)[1:] / 2 if np.isfinite(pos_vox).any() else np.zeros(2)
    every = np.array([j for j in inside + others if np.isfinite(pos_vox[j]).all()], int)
    held = np.zeros((nE, n), bool)  # its shift there is known: measured, or filled
    held[ref] = True  # no particle moves there
    for i in range(nE):
        if i == ref:
            continue
        j = np.array([q for q in inside if ok[i, q] and np.isfinite(S[i, q]).all()], int)
        if j.size >= 4:
            X = np.c_[np.ones(j.size), pos_vox[j, 1:] - ctr]
            Xa = np.c_[np.ones(every.size), pos_vox[every, 1:] - ctr]
            fit = np.stack([Xa @ _robust(X, S[i, j, q].astype(float)) for q in range(3)], 1)
            near = np.abs(fit).max(1) < smax
            L[i, every[near]] = fit[near]
            held[i, every[near]] = True
        L[i, j] = S[i, j]
        w = [q for q in others if oko[i, q]]
        L[i, w] = S[i, w]
        held[i, j] = held[i, w] = True
    for q in inside + others:
        measured = ok[:, q] if q in set(inside) else oko[:, q]
        src[q] = OWN if measured.all() else AFFINE if (measured | held[:, q]).all() else NONE
    return L, src


def field(own: np.ndarray, rest: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """[3, nz, ny, nx]: at every voxel of a particle's cell (`own`) or own
    voxels (`rest`) that particle's shift `shift` [n, 3]; 0 elsewhere."""
    at = np.where(own > 0, own, rest)
    T = np.zeros((max(int(at.max()) + 1, len(shift)), 3), np.float32)
    T[: len(shift)] = np.nan_to_num(shift)
    T[0] = 0.0
    return np.moveaxis(T[at], -1, 0)


def warp(v: np.ndarray, D: np.ndarray, chunk: int = 8) -> np.ndarray:
    """Volume `v` read at p - D(p), D [3, nz, ny, nx] (z, y, x voxels), by
    one cubic spline (its coefficients made once), in chunks of slices."""
    nz, ny, nx = v.shape
    vf = ndimage.spline_filter(np.asarray(v, np.float32), order=3, output=np.float32, mode="nearest")
    yy, xx = np.mgrid[:ny, :nx].astype(np.float32)
    out = np.empty(v.shape, np.float32)
    for z0 in range(0, nz, chunk):
        z1 = min(nz, z0 + chunk)
        zz = np.arange(z0, z1, dtype=np.float32)[:, None, None]
        c = [zz - D[0, z0:z1], yy[None] - D[1, z0:z1], xx[None] - D[2, z0:z1]]
        out[z0:z1] = ndimage.map_coordinates(vf, c, order=3, mode="nearest", prefilter=False)
    return out
