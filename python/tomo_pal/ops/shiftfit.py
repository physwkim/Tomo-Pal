"""The edge shift dE of a voxel or a particle against one template spectrum,
and the checks a laminography 3D-XANES map is read with.

dE: mu(E) = a T(E - dE) + b over every energy, T a normalised template (0 at
the first energy, 1 at the last), by Gauss-Newton on (a, a dE, b) about the
current dE (three rounds; a step at most STEP_EV, dE within BOUND_EV). It is
a template moved along energy, not a linear combination of standards. A fit
that ends on a bound, or of a spectrum with no edge to move, has failed
(`failed`).

The checks (made 2026-12-17 on the amorphous LNM91 SDD series):
- `surface_dipole`: the surface voxels (0.5-2.5 voxels deep) of each big
  particle less its interior median, by the direction of the surface
  (cos phi to z, 9 bins): bottom - top is what a z shift between energies
  makes, (top + bottom) / 2 - equator the half-moon cap. Bottom - top must be
  about 0 before any claim about rims or cores.
- `every_dipole`: bottom - top of every big particle, those cut by the valid
  region too (they are moved, not mapped).
- `density_slope`: within each (particle, depth) cell, dE against the
  particle's own density (its pre-edge grey over its interior median): what
  the plane-mean loss makes, near 0 once it is corrected; with the pore walls
  (`pores`) in and out, and the walls against their particle's body
  (`wall_minus_body`).
- `cap_depth`: per surface depth, each pole cone against the equator at the
  same depth, split into the symmetric part S (dichroism, missing-cone blur:
  the same sign at both poles) and the antisymmetric A (a motion: opposite
  signs). BL7C reads S and A against an amorphous sample's floor from the
  same chain instead of correcting the cap (rules 1.6, 1.7).
- `motion_pattern`: each particle's A against its own measured z shift at
  the edge energies, and S against its shifts' jitter: a pattern that
  follows the particle's motion is the motion."""

from __future__ import annotations

import warnings

import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

BOUND_EV = 4.0  # |dE| at most
BIN4_UM = 0.54  # BL7C's methods v1 and v2 set their voxel constants (the _VOX below, drift's) on this voxel, bin 4
# BL7C's method v1 pass criteria of a corrected map (kit v1_checks.py, practice 1, kept in practice 2):
V1_A_MAX_EV = 0.05  # |A| at every surface depth
V1_DENSITY_EV = 0.02  # same-depth density slope per +10 % density
V1_NSE = 3.0  # a slope over its bound fails this many SE from 0, and is undecided within
V1_RAW_FRAC = 0.05  # the A slope under this share of the plain stack's
STEP_EV = 1.5  # one Gauss-Newton step at most
GRID_EV = 0.02  # the template's fine grid
PAD_EV = 8.0  # it reaches this far past the first and last energy, held flat
SHELL_VOX = (0.5, 2.5)  # surface: depth below the particle's surface, voxels
INTERIOR_VOX = 3.0  # a particle's interior median: this deep and more
COS_EDGES = np.linspace(-1, 1, 10)  # -1: top (smaller z), +1: bottom
DEPTH_BINS_VOX = [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5), (5, 7), (7, 10), (10, 1e9)]
RIM_VOX = 1.5  # particle zones: rim under this depth, interior from it
MIN_ZONE = 20  # voxels of a particle zone for its spectrum to be fitted
CAP_DEPTH_UM = (0.0, 0.4, 0.8, 1.2, 1.8, 2.6)  # surface-depth bins of the cone check: (depth - 0.5 voxel) x voxel
POLE_COS = 0.556  # top cone cos < -this, bottom cone cos > this
EQUATOR_COS = 0.333  # equator band |cos| < this
CELL_MIN = 3  # voxels of a (particle, depth bin, cone) cell
GREY_MIN = 0.25  # a label's median grey under this share of the NCM labels' median: nothing under the label
PATTERN_UM = (0.4, 1.2)  # surface depth of the pattern against motion check
PORE_RHO = 0.5  # a voxel this deep (RIM_VOX) under this density is pore
WALL_VOX = 1.5  # pore wall: within this of a pore voxel
BODY_RHO = (0.9, 1.1)  # a particle's body: its voxels of this density
# BL7C's method v2 (2026-12-18, kit density_v1.py slope_exact, contact_util.py, contact_dist.py, grey_share.py):
DENSITY_CELL_MIN = 10  # voxels of a (particle, depth) cell of the density slope
DENSITY_DEPTH_VOX = 0.5  # ... at this depth and more
CONTACT_SURF_UM = 1.08  # a particle's own surface: its voxels under this own depth
CONTACT_PAD_UM = 3.5  # another particle is looked for this far around a particle's box
CONTACT_UM = 1.1  # contact: own-surface voxels this near another particle (shown grey, counted apart)
FREE_UM = 3.4  # free surface: no other particle this near
FREE = 99.0  # `contact`'s distance where no other particle is within CONTACT_PAD_UM
CONTACT_DEEP_UM = 1.35  # the contact table's deep voxels: own and union depth from this
CONTACT_DEPTH_UM = ((0.0, 0.54, "0-0.54"), (0.54, 1.08, "0.54-1.08"))  # own depth of the surface voxels
CONTACT_OTHER_UM = ((0.0, 0.6, "<=0.6"), (0.6, 1.1, "0.6-1.1"), (1.1, 1.7, "1.1-1.7"), (1.7, 2.3, "1.7-2.3"), (2.3, 3.4, "2.3-3.4"), (FREE_UM, 1e9, "free"))
CONTACT_ZONES = (("all", 0.0, 1.01), ("side", 0.0, 0.5), ("cap", 0.8, 1.01))  # |cos| of the direction from the particle's centre to z


def template(E: np.ndarray, S: np.ndarray):
    """The median of the spectra `S` [nE, N], each normalised by its own
    first and last energy, as a function of energy: monotone cubic (PCHIP)
    through the energies `E` on a GRID_EV grid, held flat PAD_EV past them.
    Returns the function and the normalised median [nE]."""
    with np.errstate(divide="ignore", invalid="ignore"):
        n = (S - S[0]) / (S[-1] - S[0])
    t = np.nanmedian(n, 1)
    fine = np.arange(E[0] - PAD_EV, E[-1] + PAD_EV, GRID_EV)
    tf = PchipInterpolator(E, t, extrapolate=True)(np.clip(fine, E[0], E[-1]))
    return (lambda x: np.interp(x, fine, tf)), t


def shift_fit(E: np.ndarray, Y: np.ndarray, T, iters: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spectra `Y` [nE, N] -> dE, a and the residual rms over |a| [N] of
    mu(E) = a T(E - dE) + b (module doc)."""
    E = np.asarray(E, float)
    N = Y.shape[1]
    d = np.zeros(N)
    a = np.ones(N)
    b = np.zeros(N)
    h = 0.05
    lost = np.zeros(N, bool)
    for _ in range(iters):
        x = E[:, None] - d[None]
        T0 = T(x)
        T1 = (T(x + h) - T(x - h)) / (2 * h)
        # Y = a T0 - a dd T1 + b: unknowns a, c = a dd and b per spectrum, by their 3x3 normal equations.
        S00, S01, S02 = (T0 * T0).sum(0), -(T0 * T1).sum(0), T0.sum(0)
        S11, S12, S22 = (T1 * T1).sum(0), -T1.sum(0), np.full(N, len(E), float)
        r = np.stack([(T0 * Y).sum(0), -(T1 * Y).sum(0), Y.sum(0)], -1)[..., None]
        M = np.stack([np.stack([S00, S01, S02], -1), np.stack([S01, S11, S12], -1), np.stack([S02, S12, S22], -1)], -2)
        a, c, b = np.linalg.solve(M + 1e-9 * np.eye(3), r)[..., 0].T
        flat = ~(np.abs(a) > 1e-12)
        lost |= flat
        dd = np.clip(c / np.where(flat, np.nan, a), -STEP_EV, STEP_EV)
        d = np.clip(d + np.nan_to_num(dd), -BOUND_EV, BOUND_EV)
    # A round with a 0 leaves d, so every round after repeats it: no edge, no dE; it reads as stuck at the bound.
    d[lost] = BOUND_EV
    res = Y - (a * T(E[:, None] - d[None]) + b)
    with np.errstate(divide="ignore", invalid="ignore"):  # a flat spectrum: a 0, its relative residual inf or NaN
        rel = np.sqrt((res**2).mean(0)) / np.abs(a)
    return d.astype(np.float32), a.astype(np.float32), rel.astype(np.float32)


def shift_fit_chunked(E: np.ndarray, Y: np.ndarray, T, chunk: int = 2_000_000) -> tuple[np.ndarray, np.ndarray]:
    """`shift_fit`'s dE and a of `Y` [nE, N], `chunk` spectra at a time."""
    d = np.empty(Y.shape[1], np.float32)
    a = np.empty(Y.shape[1], np.float32)
    for i in range(0, Y.shape[1], chunk):
        d[i : i + chunk], a[i : i + chunk], _ = shift_fit(E, np.asarray(Y[:, i : i + chunk], np.float64), T)
    return d, a


def failed(d: np.ndarray) -> np.ndarray:
    """Fits stuck at the bound, where shift_fit also puts a spectrum with no
    edge to move; NaN is not failed."""
    return np.abs(d) >= BOUND_EV - 0.001


def fitted(d: np.ndarray) -> np.ndarray:
    """`d` with its failed fits NaN."""
    d = np.asarray(d, np.float64).copy()
    d[failed(d)] = np.nan
    return d


def on_edge(labels: np.ndarray, field: np.ndarray) -> np.ndarray:
    """[n] which labels touch the space outside `field`, where their
    segmentation looked for particles: it cut them, and they go on past it."""
    n = int(labels.max()) + 1
    out = np.bincount(labels[ndimage.binary_dilation(~field, ndimage.generate_binary_structure(3, 3))].ravel(), minlength=n) > 0
    out[0] = False
    return out


def whole_inside(labels: np.ndarray, valid: np.ndarray, field: np.ndarray | None = None) -> np.ndarray:
    """[n] which labels lie wholly inside `valid` (0 never) and off the
    array's faces: the stack is a box of the volumes, and a label on its
    face may go on past it. So may one on the edge of `field`, where the
    segmentation looked for particles (`on_edge`): cut by its disc,
    such a label shows a flat face inside the particle as its surface (BL7C
    core-shell powder: 107 of 599)."""
    n = int(labels.max()) + 1
    off = ~valid
    off[[0, -1]] = off[:, [0, -1]] = off[:, :, [0, -1]] = True
    out = np.bincount(labels[off].ravel(), minlength=n) == 0
    out &= np.bincount(labels.ravel(), minlength=n) > 0
    if field is not None:
        out &= ~on_edge(labels, field)
    out[0] = False
    return out


def filled(labels: np.ndarray, grey: np.ndarray, n: int, ncm: np.ndarray | None = None) -> np.ndarray:
    """[n] the labels with material under them, of whatever kind: the median
    of `grey` (the pre-edge volume with the air at 0, on `labels`' voxels)
    a quarter (GREY_MIN) and more of the median of those flagged NCM by the
    particle table (`ncm` [n]; None or none of them: of every label). A
    segmentation labels faint smear too. A quarter leaves some of it in (24
    of 99 labels on none of the final analysis's particles, two BL7C
    powders); half would leave none, but takes hollow and dim particles with
    it: in the cathode of a BL7C all-solid-state cell, segmented in two
    states (4652 labels), 45 are under half and 3 under a quarter."""
    have = np.bincount(labels.ravel(), minlength=n) > 0
    have[0] = False
    if not have.any():
        return have
    med = np.zeros(n)
    idx = np.flatnonzero(have)
    med[idx] = ndimage.median(grey, labels, index=idx)
    of = have & np.asarray(ncm, bool) if ncm is not None else have
    typical = float(np.median(med[of if of.any() else have]))
    return have & (med >= GREY_MIN * typical) if typical > 0 else have


def counted(labels: np.ndarray, grey: np.ndarray, n: int, ncm: np.ndarray | None = None) -> np.ndarray:
    """[n] the labels a calibration or a check may count: flagged NCM by
    the particle table (`ncm` [n], None: every label) and with material
    under them (`filled`). A label without has no spectrum, its fit is noise
    and a ratio to its own grey has no bound (BL7C core-shell powder: one
    alone moved the motion check's slope from -0.18 to -0.33 eV per voxel,
    two the face check's mean from +1.2 to -2.4 %)."""
    out = filled(labels, grey, n, ncm)
    return out if ncm is None else out & np.asarray(ncm, bool)


def medians(values: np.ndarray, labels: np.ndarray, ids: np.ndarray, n: int) -> np.ndarray:
    """[n] the median of `values` over each label of `ids` (`labels`, one
    per value); NaN off `ids` and for a label with no value. scipy's own
    gives such a label another label's value."""
    out = np.full(n, np.nan)
    ids = np.asarray(ids, int)
    ids = ids[np.bincount(labels, minlength=n)[ids] > 0]
    if ids.size:
        out[ids] = ndimage.median(values, labels, index=ids)
    return out


def d_eq(labels: np.ndarray, voxel_um: float) -> np.ndarray:
    """[n] each label's equivalent sphere diameter, um."""
    return 2 * (3 * np.bincount(labels.ravel()) * voxel_um**3 / (4 * np.pi)) ** (1 / 3)


def geometry(labels: np.ndarray, n: int | None = None) -> dict[str, np.ndarray]:
    """Per voxel of the particles (labels > 0, flat order): its label, cos phi
    of the direction from its particle's centre to z (+1 larger z, the bottom
    of an xz image) and its depth below the particles' surface (voxels, the
    distance to the nearest voxel of no particle); the centres [n, 3] (`n`:
    the largest label and one)."""
    m = labels > 0
    n = n or int(labels.max()) + 1
    com = np.full((n, 3), np.nan)
    if n > 1:
        with np.errstate(invalid="ignore"):  # a label with no voxel: NaN
            com[1:] = np.array(ndimage.center_of_mass(m, labels, np.arange(1, n)))
    lab = labels[m]
    z, y, x = (np.broadcast_to(a, labels.shape)[m].astype(np.float32) for a in np.ogrid[: labels.shape[0], : labels.shape[1], : labels.shape[2]])
    dz, dy, dx = z - com[lab, 0], y - com[lab, 1], x - com[lab, 2]
    r = np.sqrt(dz**2 + dy**2 + dx**2)
    cos = np.where(r > 0, dz / np.maximum(r, 1e-6), 0).astype(np.float32)
    return dict(mask=m, lab=lab, cos=cos, depth=ndimage.distance_transform_edt(m).astype(np.float32)[m], com=com)


def _bootstrap_mean(v: np.ndarray, rng: np.random.Generator, n: int = 300) -> dict[str, float | int]:
    v = v[np.isfinite(v)]
    if not v.size:
        return dict(mean=float("nan"), median=float("nan"), se=float("nan"), n=0)
    se = float(np.std([np.mean(v[rng.integers(0, v.size, v.size)]) for _ in range(n)]))
    return dict(mean=float(np.mean(v)), median=float(np.median(v)), se=se, n=int(v.size))


def surface_dipole(d: np.ndarray, g: dict, big: np.ndarray, shell: tuple[float, float] = SHELL_VOX, seed: int = 11, interior: float = INTERIOR_VOX) -> dict:
    """Direction-resolved surface dE of the particles in `big` [n] from dE
    `d` at `geometry` g's voxels (failed fits out): each surface voxel less
    its particle's interior median (`interior` voxels deep and more; the surface:
    depth `shell`), a mean per particle and cos bin (5 voxels
    at least), particles with 7 of the 9 bins; top = the two bins nearest -z,
    bottom the two nearest +z, equator the middle three. Means over particles
    with bootstrap SE: bottom - top, the cap (top + bottom) / 2 - equator,
    top - equator, bottom - equator; the mean and median profile over cos."""
    d = fitted(d)
    lab, cos, depth = g["lab"], g["cos"], g["depth"]
    ids = np.flatnonzero(big)
    inner = big[lab] & (depth >= interior) & np.isfinite(d)
    med = medians(d[inner], lab[inner], ids, len(big))
    srf = big[lab] & (depth >= shell[0]) & (depth < shell[1]) & np.isfinite(d)
    dev = d[srf] - med[lab[srf]]
    nb = len(COS_EDGES) - 1
    key = lab[srf].astype(np.int64) * nb + np.clip(np.digitize(cos[srf], COS_EDGES) - 1, 0, nb - 1)
    s = np.bincount(key, dev, minlength=len(big) * nb).reshape(-1, nb)
    c = np.bincount(key, minlength=len(big) * nb).reshape(-1, nb)
    P = np.where(c >= 5, s / np.maximum(c, 1), np.nan)[ids]
    P = P[np.isfinite(P).sum(1) >= 7]
    rng = np.random.default_rng(seed)
    with np.errstate(all="ignore"):
        top, bot, eq = np.nanmean(P[:, :2], 1), np.nanmean(P[:, -2:], 1), np.nanmean(P[:, 3:6], 1)
        return dict(
            particles=int(len(P)),
            bottom_minus_top=_bootstrap_mean(bot - top, rng),
            cap=_bootstrap_mean((top + bot) / 2 - eq, rng),
            top_minus_equator=_bootstrap_mean(top - eq, rng),
            bottom_minus_equator=_bootstrap_mean(bot - eq, rng),
            profile_mean=[float(np.nanmean(P[:, k])) if len(P) else float("nan") for k in range(nb)],
            profile_median=[float(np.nanmedian(P[:, k])) if len(P) else float("nan") for k in range(nb)],
        )


def every_dipole(d: np.ndarray, g: dict, big: np.ndarray, groups: dict[str, np.ndarray], shell: tuple[float, float] = SHELL_VOX) -> dict:
    """Per particle of `big` [n]: the mean dE of its surface voxels facing
    the bottom (cos > 0.5) less that of those facing the top (cos < -0.5), 5
    voxels each at least; per group of `groups` (name -> [n] bool): count,
    mean, sd and median of the absolute value."""
    d = fitted(d)
    lab, cos, depth = g["lab"], g["cos"], g["depth"]
    surf = big[lab] & (depth >= shell[0]) & (depth < shell[1]) & np.isfinite(d)
    n = len(big)
    out = {}
    sides = {}
    for nm, s in (("bottom", surf & (cos > 0.5)), ("top", surf & (cos < -0.5))):
        c = np.bincount(lab[s], minlength=n)
        sides[nm] = np.where(c >= 5, np.bincount(lab[s], d[s], minlength=n) / np.maximum(c, 1), np.nan)
    skew = sides["bottom"] - sides["top"]
    for nm, w in groups.items():
        v = skew[w & big]
        v = v[np.isfinite(v)]
        out[nm] = dict(n=int(v.size), mean=float(v.mean()) if v.size else float("nan"), sd=float(v.std()) if v.size else float("nan"),
                       median_abs=float(np.median(np.abs(v))) if v.size else float("nan"))
    return out


def cones(d: np.ndarray, g: dict, big: np.ndarray, voxel_um: float, lo_um: float, hi_um: float, nmin: int = CELL_MIN) -> np.ndarray:
    """[n, 3] per label: the mean dE of its voxels at surface depth `lo_um`..
    `hi_um` ((depth - 0.5 voxel) x voxel: the surface lies half a voxel
    outside the last voxel's centre) in its top cone, its equator band and
    its bottom cone (POLE_COS, EQUATOR_COS; +cos: larger z, the bottom of an
    xz image); NaN off `big`, under `nmin` voxels or where the fit failed."""
    d = fitted(d)
    lab, cos = g["lab"], g["cos"]
    dum = (g["depth"] - 0.5) * voxel_um
    side = np.full(len(cos), -1, np.int8)
    side[cos < -POLE_COS] = 0
    side[np.abs(cos) < EQUATOR_COS] = 1
    side[cos > POLE_COS] = 2
    ok = big[lab] & np.isfinite(d) & (side >= 0) & (dum >= lo_um) & (dum < hi_um)
    n = len(big)
    key = lab[ok].astype(np.int64) * 3 + side[ok]
    s = np.bincount(key, d[ok], minlength=n * 3).reshape(n, 3)
    c = np.bincount(key, minlength=n * 3).reshape(n, 3)
    return np.where(c >= nmin, s / np.maximum(c, 1), np.nan)


def cap_depth(d: np.ndarray, g: dict, big: np.ndarray, voxel_um: float, seed: int = 17) -> dict[str, dict]:
    """The half-moon split by symmetry, per surface-depth bin (CAP_DEPTH_UM)
    over the particles of `big` with all three cells (`cones`): top -
    equator, bottom - equator, the symmetric part S = (top + bottom) / 2 -
    equator and the antisymmetric A = (bottom - top) / 2, each compared with
    the equator at the same depth. A motion between energies gives the poles
    opposite signs (A); dichroism, and missing-cone blur the plane-mean loss
    amplifies, the same sign (S). Mean, particle-bootstrap SE (300) and
    median; only the count under 5 particles."""
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero(big)
    out = {}
    for lo, hi in zip(CAP_DEPTH_UM[:-1], CAP_DEPTH_UM[1:]):
        P = cones(d, g, big, voxel_um, lo, hi)[ids]
        P = P[np.isfinite(P).all(1)]
        r: dict = dict(n=int(len(P)))
        if len(P) >= 5:
            top, eq, bot = P[:, 0], P[:, 1], P[:, 2]
            idx = rng.integers(0, len(P), (300, len(P)))
            q = dict(top_minus_eq=top - eq, bottom_minus_eq=bot - eq, symmetric=(top + bot) / 2 - eq, antisymmetric=(bot - top) / 2)
            for k, v in q.items():
                r[k] = dict(mean=float(v.mean()), se=float(v[idx].mean(1).std()), median=float(np.median(v)))
        out[f"{lo:g}-{hi:g}"] = r
    return out


def edge_energies(E: np.ndarray, tpl: np.ndarray) -> np.ndarray:
    """Which energies are on the rising edge: from the first whose
    template reaches half the step to the last before the template's
    maximum (Ni K at the BL7C 12-point grid: 8347-8351 eV)."""
    E = np.asarray(E, float)
    top = int(np.argmax(tpl))
    out = (np.arange(len(E)) < top) & (np.maximum.accumulate(tpl) >= 0.5)
    return out


def _ols(x: np.ndarray, y: np.ndarray) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10:
        return dict(n=int(len(x)))
    X = np.c_[np.ones(len(x)), x]
    cf, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ cf
    cov = (r @ r / (len(x) - 2)) * np.linalg.inv(X.T @ X)
    return dict(slope=float(cf[1]), se=float(np.sqrt(cov[1, 1])), intercept=float(cf[0]), r=float(np.corrcoef(x, y)[0, 1]), n=int(len(x)))


def motion_pattern(d: np.ndarray, g: dict, big: np.ndarray, voxel_um: float, shift_z: np.ndarray, ok: np.ndarray, edge: np.ndarray) -> dict:
    """Does a particle's pattern follow its own motion? Over the particles of
    `big`, at surface depth PATTERN_UM (`cones`): A = (bottom - top) / 2
    against zedge, its measured z shift (`shift_z` [nE, n] where `ok`, before
    any correction) at the `edge` energies less that at the others (a motion
    makes A follow zedge), and S = (top + bottom) / 2 - equator against zjit,
    the rms of its z shifts about its own straight line over the energies
    (6 at least). OLS slope (eV per voxel), its SE, intercept, r, count; the
    means of A and S. The correction must take most of the slope of A away
    (BL7C: amorphous 2 mm 3.65 -> 0.04 eV per voxel with per_energy,
    core-shell 400 C 3.51 -> 0.13)."""
    P = cones(d, g, big, voxel_um, *PATTERN_UM)
    A = (P[:, 2] - P[:, 0]) / 2
    S = (P[:, 0] + P[:, 2]) / 2 - P[:, 1]
    Sz = np.where(ok, shift_z, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a particle measured at none of the edge energies: NaN
        zedge = np.nanmean(Sz[edge], 0) - np.nanmean(Sz[~edge], 0)
    x = np.arange(len(Sz), dtype=float)
    zjit = np.full(Sz.shape[1], np.nan)
    for j in np.flatnonzero(big):
        w = np.isfinite(Sz[:, j])
        if w.sum() >= 6:
            cf = np.polyfit(x[w], Sz[w, j], 1)
            zjit[j] = float(np.sqrt(np.mean((Sz[w, j] - np.polyval(cf, x[w])) ** 2)))
    with np.errstate(all="ignore"):
        return dict(
            A_vs_edge_shift=_ols(zedge[big], A[big]),
            S_vs_jitter=_ols(zjit[big], S[big]),
            A_mean=float(np.nanmean(A[big])) if np.isfinite(A[big]).any() else float("nan"),
            S_mean=float(np.nanmean(S[big])) if np.isfinite(S[big]).any() else float("nan"),
        )


def pores(rho: np.ndarray, g: dict, big: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Per voxel of `g` in the particles of `big`: pore (density `rho` under
    PORE_RHO at RIM_VOX deep and more) and pore wall (within WALL_VOX of a
    pore voxel, not pore); both depths times `scale` (`per_bin4`)."""
    sel = big[g["lab"]]
    pore = sel & (rho < PORE_RHO) & (g["depth"] >= RIM_VOX * scale)
    P = np.zeros(g["mask"].shape, bool)
    flat = np.flatnonzero(g["mask"].ravel())
    P.ravel()[flat[pore]] = True
    if pore.any():
        near = ndimage.distance_transform_edt(~P).ravel()[flat] <= WALL_VOX * scale
    else:
        near = np.zeros(len(pore), bool)
    return pore, sel & near & ~pore


def wall_minus_body(d: np.ndarray, rho: np.ndarray, g: dict, big: np.ndarray, pore: np.ndarray, wall: np.ndarray, scale: float = 1.0) -> dict:
    """Median over the pore-wall voxels of their dE less the mean of their
    particle's body (density BODY_RHO, no wall, no pore) at the same depth
    bin (DEPTH_BINS_VOX times `scale`): voxels and particles counted. A
    low-density wall that reads reduced is the plane-mean loss or blur, not
    chemistry."""
    d = fitted(d)
    lab, depth = g["lab"], g["depth"]
    dbin = np.full(len(depth), -1)
    for k, (lo, hi) in enumerate(DEPTH_BINS_VOX):
        dbin[(depth >= lo * scale) & (depth < hi * scale)] = k
    good = np.isfinite(d)
    body = big[lab] & good & (rho >= BODY_RHO[0]) & (rho <= BODY_RHO[1]) & ~wall & ~pore
    cb = lab[body].astype(np.int64) * 16 + dbin[body]
    ub, ib = np.unique(cb, return_inverse=True)
    mb = np.bincount(ib, d[body]) / np.maximum(np.bincount(ib), 1)
    ww = wall & good
    cw = lab[ww].astype(np.int64) * 16 + dbin[ww]
    if not len(ub):
        return dict(median=None, n=0, particles=0)
    pos = np.searchsorted(ub, cw)
    hit = (pos < len(ub)) & (ub[np.minimum(pos, len(ub) - 1)] == cw)
    diff = d[ww][hit] - mb[pos[hit]]
    return dict(median=float(np.median(diff)) if diff.size else None, n=int(diff.size), particles=int(len(np.unique(lab[ww][hit]))))


def density_slope(d: np.ndarray, rho: np.ndarray, use: np.ndarray, lab: np.ndarray, depth: np.ndarray, boot: int = 200, seed: int = 0,
                  scale: float = 1.0) -> dict:
    """The slope of dE `d` on density `rho` within each (particle, depth bin)
    cell of 10 voxels or more (depth in voxels, DEPTH_BINS_VOX times
    `scale`), pooled over the cells, per 10 % of density, with a bootstrap SE
    over particles; for all depths and per depth bin (200 voxels at least).
    Over the voxels `use`. BL7C's method v1 check; v2 keeps it as a record
    and judges by `density_slope_exact`: a depth bin holds several depths, so
    the map's own depth structure reaches this slope (+0.009 eV per +10 % on
    0.27 um voxels with no density term in the map)."""
    dbin = np.full(len(depth), -1)
    for k, (lo, hi) in enumerate(DEPTH_BINS_VOX):
        dbin[(depth >= lo * scale) & (depth < hi * scale)] = k
    cell = lab[use].astype(np.int64) * 16 + dbin[use]
    y, x = d[use].astype(float), rho[use].astype(float)
    u, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= 10
    y, x, inv = y[keep], x[keep], inv[keep]
    ym = np.bincount(inv, y) / np.maximum(np.bincount(inv), 1)
    xm = np.bincount(inv, x) / np.maximum(np.bincount(inv), 1)
    dy, dx = y - ym[inv], x - xm[inv]
    part = (u[inv] // 16).astype(np.int64)
    db = dbin[use][keep]
    rng = np.random.default_rng(seed)
    out = {}
    for nm, sel in [("all", np.ones(len(dy), bool))] + [(f"depth{k}", db == k) for k in range(len(DEPTH_BINS_VOX))]:
        if sel.sum() < 200:
            continue
        pi, pinv = np.unique(part[sel], return_inverse=True)
        sxy, sxx = np.bincount(pinv, dx[sel] * dy[sel]), np.bincount(pinv, dx[sel] ** 2)
        bs = [sxy[k].sum() / sxx[k].sum() for k in (rng.integers(0, len(pi), len(pi)) for _ in range(boot))]
        out[nm] = dict(per10=float(0.1 * sxy.sum() / sxx.sum()), se=float(0.1 * np.std(bs)), voxels=int(sel.sum()), particles=int(len(pi)))
    return out


def per_bin4(voxel_um: float) -> float:
    """How many voxels of `voxel_um` one BIN4_UM voxel is, 1 at least: the
    factor the constants set in voxels take to mean the same um on a finer
    voxel (the kit's FB: 2 at bin 2). chem.correct and chem.shift pass it as
    `scale`."""
    return max(1.0, BIN4_UM / voxel_um)


def density_slope_exact(d: np.ndarray, rho: np.ndarray, use: np.ndarray, lab: np.ndarray, depth: np.ndarray, boot: int = 200, seed: int = 0) -> dict:
    """The slope of dE `d` on density `rho` within each (particle, one exact
    value of `depth`) cell of DENSITY_CELL_MIN voxels or more, DENSITY_DEPTH_VOX
    deep and more, pooled over the cells, per 10 % of density, with a
    bootstrap SE over particles: `all`, or nothing where no cell is left.
    BL7C's method v2 same-depth density check: a cell holds one depth value,
    so none of the map's own depth structure reaches the slope at any
    binning. `density_slope`'s depth bins read a map with no density term
    +0.009 eV per +10 % on 0.27 um voxels; these cells read 0.000 and a
    planted 0.020 as 0.017 to 0.020 (the kit's dens_kat.py)."""
    use = use & (depth >= DENSITY_DEPTH_VOX)
    cell = lab[use].astype(np.int64) * 1_000_000 + np.rint(depth[use] * 100).astype(np.int64)
    y, x = d[use].astype(float), rho[use].astype(float)
    u, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= DENSITY_CELL_MIN
    y, x, inv = y[keep], x[keep], inv[keep]
    if not len(y):
        return {}
    ym = np.bincount(inv, y) / np.maximum(np.bincount(inv), 1)
    xm = np.bincount(inv, x) / np.maximum(np.bincount(inv), 1)
    dy, dx = y - ym[inv], x - xm[inv]
    pi, pinv = np.unique((u[inv] // 1_000_000).astype(np.int64), return_inverse=True)
    sxy, sxx = np.bincount(pinv, dx * dy), np.bincount(pinv, dx**2)
    if not sxx.sum() > 0:
        return {}
    rng = np.random.default_rng(seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = [sxy[k].sum() / sxx[k].sum() for k in (rng.integers(0, len(pi), len(pi)) for _ in range(boot))]
    return {"all": dict(per10=float(0.1 * sxy.sum() / sxx.sum()), se=float(0.1 * np.nanstd(bs)), voxels=int(len(dy)), particles=int(len(pi)))}


def contact(labels: np.ndarray, voxel_um: float, surf_um: float = CONTACT_SURF_UM, pad_um: float = CONTACT_PAD_UM) -> tuple[np.ndarray, np.ndarray]:
    """Per voxel of the label volume `labels`: `other` (um), from each
    particle's own-surface voxel (own depth under `surf_um`) the distance to
    the nearest voxel of any other particle, FREE where none is within
    `pad_um` of the particle's box, inf for deeper voxels and off the
    particles; and `own` (um), each particle voxel's own depth: the distance
    to the nearest voxel not of its label, less half a voxel, NaN off the
    particles. Own depth, not the particles' union's (`geometry`'s): the neck
    of two touching particles is deep in the union and surface here. BL7C's
    method v2 shows the voxels with `other` <= CONTACT_UM grey and counts
    the free surface (`other` > FREE_UM) and the contact apart, because a
    face that looks at a neighbour carries a neighbour term (the kit's
    contact_util.py)."""
    pad = int(np.ceil(pad_um / voxel_um)) + 1
    other = np.full(labels.shape, np.inf, np.float32)
    own = np.full(labels.shape, np.nan, np.float16)
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        box = tuple(slice(max(s.start - pad, 0), min(s.stop + pad, n)) for s, n in zip(sl, labels.shape))
        sub = labels[box]
        mine = sub == i
        if not mine.any():
            continue
        od = (ndimage.distance_transform_edt(mine) - 0.5) * voxel_um
        own[box][mine] = od[mine].astype(np.float16)
        oth = (sub > 0) & ~mine
        if oth.any():
            dd = (ndimage.distance_transform_edt(~oth) * voxel_um).astype(np.float32)
            dd[dd > pad_um] = FREE
        else:
            dd = np.full(sub.shape, FREE, np.float32)
        srf = mine & (od < surf_um)
        other[box][srf] = dd[srf]
    return other, own


def contact_share(g: dict, mapped: np.ndarray, big: np.ndarray, other: np.ndarray, own: np.ndarray, contact_um: float = CONTACT_UM) -> dict:
    """What the contact grey hides: the share of the mapped particle voxels
    (`mapped`, per voxel of `g`) that are contact (`other` <= `contact_um`),
    the same of their outer 0.54 um and of their surface (CONTACT_SURF_UM),
    and the share of the particles of `big` [n] that touch another (the
    kit's grey_share.py). `other` and `own` per voxel of `g`."""
    con = (other <= contact_um) & mapped
    outer, srf = mapped & (own < BIN4_UM), mapped & (own < CONTACT_SURF_UM)
    touch = np.zeros(len(big), bool)
    touch[np.unique(g["lab"][con])] = True
    share = lambda a, b: float(a.sum() / max(int(b.sum()), 1))  # noqa: E731
    return dict(voxels=share(con, mapped), outer=share(con & outer, outer), surface=share(con & srf, srf),
                particles_touching=float(touch[big].mean()) if big.any() else None, particles=int(big.sum()))


def surface_split(d: np.ndarray, g: dict, big: np.ndarray, other: np.ndarray, own: np.ndarray, voxel_um: float, seed: int = 23) -> dict[str, dict]:
    """The surface dE of the particles of `big` [n], read apart by what the
    surface faces (BL7C's method v2): per particle the mean over its own
    surface voxels (own depth under CONTACT_SURF_UM) of dE less its deep
    median (own and union depth CONTACT_DEEP_UM and more), for `all` of
    them, the `free` ones (no other particle within FREE_UM) and the
    `contact` ones (another within CONTACT_UM), 5 voxels a particle at
    least; then the mean over the particles, its bootstrap SE, their median
    and count. `d` (failed fits NaN), `other` and `own` per voxel of `g`."""
    lab = g["lab"]
    n = len(big)
    ok = big[lab] & np.isfinite(d)
    deep = ok & ((g["depth"] - 0.5) * voxel_um >= CONTACT_DEEP_UM) & (own >= CONTACT_DEEP_UM)
    ids = np.flatnonzero(big)
    med = medians(d[deep], lab[deep], ids, n)
    surf = ok & (own < CONTACT_SURF_UM)
    rng = np.random.default_rng(seed)
    out = {}
    for nm, w in (("all", surf), ("free", surf & (other >= FREE_UM)), ("contact", surf & (other <= CONTACT_UM))):
        c = np.bincount(lab[w], minlength=n)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.bincount(lab[w], d[w], minlength=n) / c - med
        out[nm] = _bootstrap_mean(v[(c >= 5) & np.isfinite(v)], rng) | dict(voxels=int(w.sum()))
    return out


def contact_table(d: np.ndarray, a: np.ndarray, g: dict, big: np.ndarray, other: np.ndarray, own: np.ndarray, voxel_um: float) -> dict[str, dict]:
    """The surface dE of the particles of `big` [n] by how near another
    particle is (the kit's contact_dist.py). Per zone (CONTACT_ZONES: all,
    the sides, the caps), own depth of the surface voxel (CONTACT_DEPTH_UM)
    and distance to the nearest other particle (CONTACT_OTHER_UM; `free`
    beyond FREE_UM), key "zone|depth|other": the voxels `n` and, with 20 or
    more, their particles, the mean, median and 90th percentile of dE less
    the particle's deep median (own and union depth CONTACT_DEEP_UM and
    more), the mean over the particles' means, the median amplitude over the
    particle's deep median amplitude, and `paired_minus_free`: over the
    particles with 5 voxels or more both in this cell and on their own free
    surface of the same zone and depth (10 particles at least), the mean of
    cell less free, its SE and the particles. `d` (failed fits NaN), `a`,
    `other` and `own` per voxel of `g`. The paired number is a neighbour
    term, not chemistry: +0.13 to +0.18 eV on a core-shell powder, -0.03 to
    -0.1 eV on an amorphous one, growing with the sample-detector distance."""
    lab = g["lab"]
    n = len(big)
    ok = big[lab] & np.isfinite(d)
    deep = ok & ((g["depth"] - 0.5) * voxel_um >= CONTACT_DEEP_UM) & (own >= CONTACT_DEEP_UM)
    ids = np.flatnonzero(big)
    med, amed = medians(d[deep], lab[deep], ids, n), medians(a[deep], lab[deep], ids, n)
    surf = ok & (own < CONTACT_SURF_UM)
    lb = lab[surf]
    with np.errstate(divide="ignore", invalid="ignore"):
        res, arel = d[surf] - med[lb], a[surf] / amed[lb]
    zyx = np.argwhere(g["mask"])[surf]
    v = zyx - g["com"][lb]
    cz = np.abs(v[:, 0]) / np.maximum(np.sqrt((v**2).sum(1)), 1e-6)
    f = np.isfinite(res) & np.isfinite(arel)
    res, arel, do, du, lb, cz = res[f], arel[f], other[surf][f], own[surf][f].astype(np.float32), lb[f], cz[f]
    out: dict[str, dict] = {}
    for zn, zlo, zhi in CONTACT_ZONES:
        inz = (cz >= zlo) & (cz < zhi)
        for lo, hi, dn in CONTACT_DEPTH_UM:
            ind = inz & (du >= lo) & (du < hi)
            kf = ind & (do >= FREE_UM)
            for olo, ohi, on in CONTACT_OTHER_UM:
                k = ind & (do >= olo) & (do < ohi)
                r: dict = dict(n=int(k.sum()))
                out[f"{zn}|{dn}|{on}"] = r
                if r["n"] < 20:
                    continue
                pl = np.unique(lb[k])
                r.update(n_particles=int(len(pl)), mean=float(np.mean(res[k])), median=float(np.median(res[k])), p90=float(np.percentile(res[k], 90)),
                         mean_of_particles=float(np.mean(ndimage.mean(res[k], lb[k], index=pl))), a_rel_median=float(np.median(arel[k])))
                if on == "free" or kf.sum() < 20:
                    continue
                n1, s1 = np.bincount(lb[k], minlength=n), np.bincount(lb[k], res[k], minlength=n)
                n0, s0 = np.bincount(lb[kf], minlength=n), np.bincount(lb[kf], res[kf], minlength=n)
                both = (n1 >= 5) & (n0 >= 5)
                if both.sum() >= 10:
                    dd = s1[both] / n1[both] - s0[both] / n0[both]
                    r.update(paired_minus_free=float(np.mean(dd)), paired_se=float(np.std(dd) / np.sqrt(len(dd))), paired_n=int(both.sum()))
    return out


def zone_fits(E: np.ndarray, V: np.ndarray, lab: np.ndarray, zones: dict[str, np.ndarray], T, n: int) -> dict[str, np.ndarray]:
    """Per particle (labels 0..n-1) and zone (name -> which of the voxels):
    dE of the mean spectrum of its voxels in the zone, `V` [nE, voxels];
    NaN with fewer than MIN_ZONE voxels or a failed fit."""
    out = {}
    for nm, z in zones.items():
        cnt = np.bincount(lab[z], minlength=n)
        S = np.stack([np.bincount(lab[z], V[e][z], minlength=n) for e in range(len(E))]) / np.maximum(cnt, 1)
        x = shift_fit(E, S, T)[0].astype(np.float32)
        x[(cnt < MIN_ZONE) | failed(x)] = np.nan
        out[nm] = x
    return out


def _small(value: float, se: float, bound: float | None) -> bool | None:
    """True under `bound`; False over it by V1_NSE SE and more, or with no
    bound past V1_NSE SE from 0; None in between: a slope within its noise
    of 0 but not under the bound says nothing of its size."""
    if bound is not None and abs(value) < bound:
        return True
    return False if abs(value) >= V1_NSE * se else None


def v1_checks(capd: dict, pattern: dict | None, density: tuple[float, float, int] | None, raw_slope: float | None = None) -> dict[str, bool | None]:
    """BL7C's method v1 pass/fail of a map, kept by v2 (the kit's
    v1_checks.py), from `cap_depth`, `motion_pattern` and the same-depth
    density slope (per10, SE, particles; from method v2 on
    `density_slope_exact`'s, the depth bins' before):
    `A_max` |A| at every surface depth <= V1_A_MAX_EV; `A_slope` A against
    the particles' edge z shift under V1_RAW_FRAC of `raw_slope`, the plain
    stack's; `density` under V1_DENSITY_EV. A slope over its bound, or with
    no bound (no plain stack's), fails past V1_NSE SE and is None within it:
    the kit passed one within V1_NSE SE of 0, which a noisy map always is.
    None also where there is no number. The other two of v1 are
    chem.correct's `thin_air_slices` = 0 and the known-answer test."""
    a = [abs(v["antisymmetric"]["mean"]) for v in capd.values() if "antisymmetric" in v and np.isfinite(v["antisymmetric"]["mean"])]
    s = (pattern or {}).get("A_vs_edge_shift") or {}
    return dict(
        A_max=bool(max(a) <= V1_A_MAX_EV) if a else None,
        A_slope=_small(s["slope"], s["se"], None if raw_slope is None else V1_RAW_FRAC * abs(raw_slope)) if "slope" in s else None,
        density=_small(density[0], density[1], V1_DENSITY_EV) if density else None,
    )
