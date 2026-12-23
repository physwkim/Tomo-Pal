"""A laminography 3D-XANES series measured more than once: how its repeats'
particles lie to the first measurement's (chem.place), and the voxel-weighted
average of the placed repeats (chem.repeats). BL7C's local_reg and rep_avg of
2026-12-17/18: repeats are averaged voxel by voxel, never as particle means,
after each was placed on one grid, particle by particle, and calibrated the
same way.

Between two runs a powder's particles do not all move alike: on BL7C's thick
core-shell sample they lay 0.13-0.25 voxel (z), 0.07-0.19 (y, x) rms about
one transform of the whole layer, single ones up to 1.2 voxel. Each is
measured per energy against the first run's volume of the same energy, whose
contrast is the same (`drift.particle_shifts`); a single value carries
0.1-0.2 voxel of noise, so a particle takes the straight line through its own
over the energies (`over_energies`), then a small, badly matched or odd one
its neighbours' median (`settled`).

In the average a repeat weighs 1 / sigma^2, sigma the spread of its air (1.4826 MAD of the
air voxels, the air at 0: `planeair`), over the voxels it covers. On BL7C's
three repeats of a thick core-shell sample the weights came out a third each
(the air's spread is streaks, the same in every repeat), the average was as
sharp at the particles' boundaries as the best single repeat (0.2178 against
0.2175-0.2179) and each repeat, held out, agreed with the mean of the others
at r 0.992-0.997 (the first and the last a little better with the middle one
alone: they drift)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial import cKDTree

SIGMA_SAMPLE = 2_000_000  # the air's spread is read on about this many voxels
# What moves a particle of a repeat; in voxels of 0.54 um where not said otherwise (times shiftfit.per_bin4 on finer ones).
LINE_MIN = 4  # energies a stretch of the line takes at least; fewer keep their own values
LINE_POINTS = 3  # measured ones its fit takes at least
LINE_OFF_VOX = 0.5  # a shift this far off its particle's line, and past three times the median, is left out of it
STEP_VOX = 0.25  # between two energies all big particles jump by this rms, by three times the median jump and together: the line breaks there
STEP_ALONE_VOX = 0.4  # ... or by this rms, together or not
TOGETHER = 0.4  # neighbours' jumps correlate by more than this
BIG_UM = 5.0  # a well matched particle of this size keeps its own shift whatever its neighbours do
SMALL_UM = 2.5  # one under this only where it is matched better than SMALL_FIT
SMALL_FIT = 0.9
ODD_VOX = 1.5  # a smaller one this far off its neighbours' median takes theirs
NEAR = 3  # neighbours a median is taken of at least
# A repeat this many times as far off the mean of the others as the median one stands out: of three, one that is off by 2.1
# times its own noise; 2 where the others are the same. BL7C's thick sample, whose runs drift: 1.2-1.3.
STANDS_OUT = 1.5
OWN, NEIGHBOURS, UNCHECKED = 1, 2, 3
SOURCES = {OWN: "own", NEIGHBOURS: "neighbours", UNCHECKED: "unchecked"}


def breaks(S: np.ndarray, ok: np.ndarray, big: np.ndarray, pos: np.ndarray, scale: float = 1.0) -> list[int]:
    """The energies of `S` [nE, n, 3] before which the whole layer jumped
    against the first run (the beam was lost, the sheet cracked): the rms step
    from the energy before of the particles `big` matched at both (`ok`
    [nE, n]; one match that gave up is no jump), over STEP_VOX and three times
    the median step where neighbours in the plane (`pos` [n, 3]) step
    together, or over STEP_ALONE_VOX."""
    w = ok & np.isfinite(S).all(2)
    step, together = np.zeros(max(len(S) - 1, 0)), np.zeros(max(len(S) - 1, 0))
    for k in range(len(step)):
        use = np.flatnonzero(big & w[k] & w[k + 1])
        if not use.size:
            continue
        d = S[k + 1, use].astype(float) - S[k, use]
        step[k] = np.sqrt((d**2).sum(1).mean())
        if use.size > 10:
            nn = cKDTree(pos[use][:, 1:]).query(pos[use][:, 1:], k=2)[1][:, 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.array([np.corrcoef(d[:, q], d[nn, q])[0, 1] for q in range(3)])
            together[k] = r[np.isfinite(r)].mean() if np.isfinite(r).any() else 0.0
    over = max(STEP_VOX * scale, 3 * float(np.median(step))) if step.size else 0.0
    return [k + 1 for k, v in enumerate(step) if (v > over and together[k] > TOGETHER) or v > STEP_ALONE_VOX * scale]


def over_energies(S: np.ndarray, ok: np.ndarray, at: list[int], scale: float = 1.0) -> np.ndarray:
    """[nE, n, 3]: per particle and axis the straight line over the energies,
    in order, through its measured shifts `S` where `ok` [nE, n], fitted
    twice, without the points off the first by LINE_OFF_VOX and three times the
    median; apart on each side of the energies `at` (`breaks`). A stretch of
    fewer than LINE_MIN energies, and a particle with fewer than LINE_POINTS
    points in it, keep what was measured."""
    out = S.astype(np.float64, copy=True)
    x = np.arange(len(S), dtype=float)
    w = ok & np.isfinite(S).all(2)
    for a, b in zip([0, *at], [*at, len(S)]):
        if b - a < LINE_MIN:
            continue
        for j in np.flatnonzero(w[a:b].sum(0) >= LINE_POINTS):
            for q in range(3):
                y, m = S[a:b, j, q].astype(float), w[a:b, j]
                cf = None
                for _ in range(2):
                    if m.sum() < LINE_POINTS:
                        break
                    cf = np.polyfit(x[a:b][m], y[m], 1)
                    off = np.abs(y - np.polyval(cf, x[a:b]))
                    m = w[a:b, j] & (off <= max(LINE_OFF_VOX * scale, 3 * np.median(off[m])))
                if cf is not None and m.sum() >= LINE_POINTS:
                    out[a:b, j, q] = np.polyval(cf, x[a:b])
    return out


def settled(
    s: np.ndarray, ok: np.ndarray, r2: np.ndarray, d_um: np.ndarray, pos_um: np.ndarray, reach_um: float, fit_min: float, scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """The shift [n, 3] each particle takes at one energy from its own `s`
    (`ok`: matched, `r2` how well; NaN: not measured) and where it came from
    [n] (`SOURCES`, 0 no particle: `d_um` 0). A particle of BIG_UM keeps its
    own; a smaller one, and one under SMALL_UM matched better than SMALL_FIT,
    unless it lies ODD_VOX off the median of the well matched particles within
    `reach_um`; the rest take that median, where there are NEAR of them."""
    n = len(s)
    out, src = np.zeros((n, 3), np.float64), np.zeros(n, np.int8)
    there = np.isfinite(pos_um).all(1) & (d_um > 0)
    seen = ok & np.isfinite(s).all(1) & there
    good = seen & (r2 >= fit_min) & (d_um >= SMALL_UM)
    of = np.flatnonzero(good)
    tree = cKDTree(pos_um[of]) if of.size else None
    for j in np.flatnonzero(there):
        med = None
        if tree is not None:
            nb = [m for m in of[tree.query_ball_point(pos_um[j], reach_um)] if m != j]
            if len(nb) >= NEAR:
                med = np.median(s[nb], 0)
        odd = seen[j] and med is not None and np.abs(s[j] - med).max() > ODD_VOX * scale
        small = seen[j] and d_um[j] < SMALL_UM and r2[j] >= SMALL_FIT
        if (good[j] and (d_um[j] >= BIG_UM or not odd)) or (small and not odd):
            out[j], src[j] = s[j], OWN
        elif med is not None:
            out[j], src[j] = med, NEIGHBOURS
        else:
            out[j], src[j] = (s[j] if seen[j] else 0.0), UNCHECKED
    return out, src


def sigma_air(w: np.ndarray, air: np.ndarray) -> float:
    """The spread of volume `w` over the voxels `air`: 1.4826 MAD."""
    a = w[air]
    a = a[:: max(1, a.size // SIGMA_SAMPLE)]
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def weights(sigmas: Sequence[float]) -> list[float]:
    """Each repeat's share of the average where all cover: 1 / sigma^2,
    summing to 1."""
    w = [1.0 / max(s, 1e-9) ** 2 for s in sigmas]
    return [x / sum(w) for x in w]


def average(W: Sequence[np.ndarray], sigmas: Sequence[float], covered: Sequence[np.ndarray | None] | None = None) -> np.ndarray:
    """The average of the repeats' volumes `W` (their air at 0, one
    grid), each weighing 1 / sigma^2 over the voxels it covers (`covered`,
    None: all); a voxel no repeat covers reads the first repeat's."""
    num = np.zeros(W[0].shape, np.float64)
    den = np.zeros(W[0].shape, np.float64)
    for i, (w, s) in enumerate(zip(W, sigmas)):
        wt = 1.0 / max(s, 1e-9) ** 2
        c = 1.0 if covered is None or covered[i] is None else covered[i]
        num += wt * c * w
        den += wt * c
    return np.where(den > 0, num / np.maximum(den, 1e-30), W[0]).astype(np.float32)


def sharpness(w: np.ndarray, boundary: np.ndarray, interior: np.ndarray) -> float:
    """The median gradient of volume `w` on the particles' `boundary` voxels
    over its median in their `interior`: an average of repeats that are not
    on one grid loses it."""
    gz, gy, gx = np.gradient(w)
    g = np.sqrt(gy**2 + gx**2 + gz**2)
    return float(np.median(g[boundary]) / np.median(w[interior]))


def held_out(D: Sequence[np.ndarray], share: Sequence[float]) -> list[dict]:
    """Per repeat, how its `D` (flat, for instance white line less pre-edge
    in the particles' interiors) agrees with the weighted mean of the others
    and with each other one alone: rms difference and correlation. Empty
    under three repeats."""
    out = []
    if len(D) < 3:
        return out
    for h in range(len(D)):
        others = [i for i in range(len(D)) if i != h]
        mean = sum(share[i] * D[i] for i in others) / sum(share[i] for i in others)
        out.append(dict(
            rms_mean_of_others=float(np.sqrt(np.mean((mean - D[h]) ** 2))),
            rms_single=[float(np.sqrt(np.mean((D[i] - D[h]) ** 2))) for i in others],
            r_mean_of_others=float(np.corrcoef(mean, D[h])[0, 1]),
            r_single=[float(np.corrcoef(D[i], D[h])[0, 1]) for i in others],
        ))
    return out


def agree(ho: Sequence[dict]) -> bool:
    """No repeat of `held_out`'s stands out: lies over STANDS_OUT times as far
    off the mean of the others as the median one does. (That each lie closer
    to the others' mean than to any one of them asks for repeats that differ
    by noise alone: a drift leaves the first and the last closest to the one
    between them.)"""
    off = [h["rms_mean_of_others"] for h in ho]
    return bool(max(off) <= STANDS_OUT * np.median(off))
