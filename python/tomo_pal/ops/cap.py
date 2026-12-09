"""The half-moon cap of laminography XANES maps, and its correction.

Big particles read a lower white line on their caps (the surface facing
+z or -z, along the rotation axis) than on their sides at the same depth
below the surface: the missing cone of laminography. In a uniform pristine
sheet it is -0.3 eV at the surface and fades by 2-3 um; its strength grows
with particle size. A real chemical state can depend on the depth below a
particle's surface (a core-shell) but has no reason to depend on which way
that surface faces. So per size class, depth bin and signed cos(phi) bin
(phi: the angle between z and the direction from the particle's centroid)
the mean deviation from each particle's mean is taken, made zero-mean over
the angles of its (size, depth) cell, and subtracted. The isotropic depth
profile and the particle means stay. Fitted and applied on the unsmoothed
map; any gaussian comes after it.

Checked on the 2026-11 SOC25 slow/fast bin-2 maps and a pristine sheet
(D:/work/xanes_b2/capfix.py): held-out pole - equator at the surface
-0.34 -> -0.04 eV (pristine), -4.4 -> -0.3 and -4.7 -> -0.1 %p (slow, fast),
particle means r 0.9998."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

DEPTH_UM = np.array([0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.2, 2.6, 3.2, 99.0])
SIZE_UM = np.array([2, 3, 4, 5, 6, 7, 8, np.inf])  # class edges of the equivalent diameter; below the first: not used
COS_BINS = np.array([-1.0001, -0.85, -0.7, -0.5, -0.3, 0.3, 0.5, 0.7, 0.85, 1.0001])  # top < 0 < bottom
MIN_CELL = 500  # voxels of a (size, depth) cell for its direction term to be fitted
MIN_BIN = 50  # voxels of every angle bin in it
SPLIT_UM = 1.08  # least distance between two particles' centres when the mask is split


def particles(mask: np.ndarray, voxel_um: float, step: float = 0.5) -> np.ndarray:
    """Mask -> int32 labels of its particles: a watershed of the distance
    transform from its local maxima at least SPLIT_UM apart, flooded down in
    `step` voxels of distance; pieces under 0.5 um^3 dropped."""
    dist = ndimage.distance_transform_edt(mask).astype(np.float32)
    r = max(1, int(round(SPLIT_UM / voxel_um)))
    peak = (dist == ndimage.maximum_filter(dist, size=2 * r + 1)) & (dist >= 1)
    lab, n = ndimage.label(peak)  # a flat top makes one marker
    lab = lab.astype(np.int32)
    ball = ndimage.generate_binary_structure(3, 1)
    for level in np.arange(float(dist.max()), -step, -step):
        free = mask & (dist >= level) & (lab == 0)
        while free.any():
            grown = ndimage.grey_dilation(lab, footprint=ball)
            take = free & (grown > 0)
            if not take.any():
                break
            lab[take] = grown[take]
            free &= ~take
    lab[~mask] = 0
    cnt = np.bincount(lab.ravel(), minlength=n + 1)
    keep = cnt >= 0.5 / voxel_um**3
    keep[0] = False
    remap = np.zeros(cnt.size, np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1)
    return remap[lab]


def geometry(lab: np.ndarray, voxel_um: float) -> dict:
    """Voxels of the particles of 2 um and more: flat index, particle row,
    depth below that particle's own surface (um), cos(phi), size class, and
    whether the particle touches a face of the volume."""
    cnt = np.bincount(lab.ravel())
    deq = 2 * (3 * cnt * voxel_um**3 / (4 * np.pi)) ** (1 / 3)
    parts = np.flatnonzero(deq >= SIZE_UM[0])
    parts = parts[parts > 0]
    faces = np.unique(
        np.concatenate([a.ravel() for a in (lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1])])
    )
    D = np.zeros(lab.shape, np.float32)
    obj = ndimage.find_objects(lab)
    for b in parts:
        s = obj[b - 1]
        s = tuple(slice(max(0, a.start - 1), a.stop + 1) for a in s)
        m = lab[s] == b
        D[s][m] = ndimage.distance_transform_edt(m)[m] * voxel_um
    sel = np.isin(lab, parts)
    cz, cy, cx = (np.asarray(a) for a in zip(*ndimage.center_of_mass(sel, lab, parts))) if parts.size else ([], [], [])
    row = np.full(cnt.size, -1, np.int64)
    row[parts] = np.arange(parts.size)
    flat = np.flatnonzero(sel)
    zz, yy, xx = np.unravel_index(flat, lab.shape)
    L = row[lab.ravel()[flat]]
    vz, vy, vx = zz - np.asarray(cz)[L], yy - np.asarray(cy)[L], xx - np.asarray(cx)[L]
    cos = (vz / (np.sqrt(vz**2 + vy**2 + vx**2) + 1e-6)).astype(np.float32)
    return dict(
        flat=flat,
        L=L,
        D=D.ravel()[flat],
        cos=cos,
        cls=np.digitize(deq[parts], SIZE_UM[1:-1]),
        touch=np.isin(parts, faces),
        labels=parts,
        deq=deq[parts],
    )


def fit(val: np.ndarray, g: dict, use: np.ndarray | None = None) -> np.ndarray:
    """Direction term [size class, depth bin, angle bin] of values `val` at
    the voxels of `g` (NaN: none), from the particles in `use` (default: not
    touching a face). Zero where a cell has too few voxels."""
    use = ~g["touch"] if use is None else use
    L = g["L"]
    ok = np.isfinite(val) & use[L]
    n = np.bincount(L[ok], minlength=g["labels"].size)
    s = np.bincount(L[ok], val[ok], minlength=g["labels"].size)
    dev = val - (s / np.maximum(n, 1))[L]
    db = np.clip(np.digitize(g["D"], DEPTH_UM) - 1, 0, len(DEPTH_UM) - 2)
    ab = np.clip(np.digitize(g["cos"], COS_BINS) - 1, 0, len(COS_BINS) - 2)
    cls = g["cls"][L]
    f = np.zeros((len(SIZE_UM) - 1, len(DEPTH_UM) - 1, len(COS_BINS) - 1))
    for c in range(f.shape[0]):
        for b in range(f.shape[1]):
            k = ok & (cls == c) & (db == b)
            if k.sum() < MIN_CELL:
                continue
            nn = np.bincount(ab[k], minlength=f.shape[2])
            if (nn < MIN_BIN).any():
                continue
            m = np.bincount(ab[k], dev[k], minlength=f.shape[2]) / nn
            f[c, b] = m - (nn * m).sum() / nn.sum()
    return f


def correct(val: np.ndarray, g: dict, f: np.ndarray) -> np.ndarray:
    """`val` less the direction term `f`, linear in depth between the depth
    bins' centres."""
    cen = 0.5 * (DEPTH_UM[:-1] + DEPTH_UM[1:])
    cen[-1] = DEPTH_UM[-2] + 0.5
    out = val.copy()
    cls = g["cls"][g["L"]]
    ab = np.clip(np.digitize(g["cos"], COS_BINS) - 1, 0, len(COS_BINS) - 2)
    for c in range(f.shape[0]):
        for j in range(f.shape[2]):
            k = (cls == c) & (ab == j)
            out[k] = val[k] - np.interp(g["D"][k], cen, f[c, :, j])
    return out


def pole_equator(val: np.ndarray, g: dict, use: np.ndarray, depth: tuple[float, float] = (0, 0.4), dmin: float = 6.0) -> tuple[float, float]:
    """Median over particles of d_eq >= `dmin` in `use` of (top - equator,
    bottom - equator) at `depth` below the surface: top cos < -0.8, bottom
    cos > 0.8, equator |cos| < 0.3. NaN where fewer than 10 particles."""
    L = g["L"]
    big = use & (g["deq"] >= dmin) & ~g["touch"]
    ok = np.isfinite(val) & big[L] & (g["D"] >= depth[0]) & (g["D"] < depth[1])
    m = {}
    for nm, s in (("top", g["cos"] < -0.8), ("bottom", g["cos"] > 0.8), ("eq", np.abs(g["cos"]) < 0.3)):
        k = ok & s
        c = np.bincount(L[k], minlength=g["labels"].size)
        m[nm] = np.where(c >= 5, np.bincount(L[k], val[k], minlength=g["labels"].size) / np.maximum(c, 1), np.nan)
    out = []
    for a in ("top", "bottom"):
        d = m[a] - m["eq"]
        d = d[np.isfinite(d)]
        out.append(float(np.median(d)) if d.size >= 10 else float("nan"))
    return out[0], out[1]
