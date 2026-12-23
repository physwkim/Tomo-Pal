"""The plane-mean loss of laminography XANES, and its correction (air = 0).

The missing cone of laminography holds k_xy = 0 at every k_z: each slice
across the rotation axis loses its own mean. Every voxel of slice z then
carries minus that slice's mean, and in a XANES stack minus the slice's
mean spectrum. Two things follow:
- the air between particles reads an upside-down copy of the particles'
  spectrum (-24..-41 % of their edge jump, up to -105 % in the middle of a
  layer);
- a voxel's departure from the slice's mean chemistry is amplified by
  rho / (rho - f): a low-density core of unchanged chemistry reads reduced,
  and fits stick at their bounds (10-13 % of the voxels of density 0.25-0.75).

The correction subtracts, per slice and energy, the median of the air
(voxels at least `gap` voxels from every particle, in the valid region)
before any fit. Checked 2026-12-17 on the amorphous LNM91 SDD series (bin 4):
- a phantom on the real particle geometry: +-0.30 eV reads +-0.43/0.53 eV as
  reconstructed and +-0.29/0.30 eV after, a density-0.5 core of -0.1 eV
  -0.39 -> -0.087 eV;
- the real 2 mm volumes with the lamino transfer: a core at half density with
  its chemistry kept -0.204 -> -0.002 eV, +0.297 eV planted in a pore wall
  +0.430 -> +0.283 eV;
- six real runs: failed fits 5 % -> 0.1 %, spread between particles 0.75 ->
  0.25 eV, rim - interior +0.21 -> +0.05..0.08 eV and no longer with SDD.

A layer seldom lies along the slices. Its normal, a few degrees off the
rotation axis, is inside the missing cone as the axis is, so what is lost is
the mean of the layer's own planes. BL7C's method v1 works on a slab cut
along the layer; here the levels are taken per height along it (`slope`).
Three BL7C powders of 2 mm, the levels taken in every other 34 um block and
read in the blocks between: with a level per slice the air at the worst
height of the layer still lay 12, 63 and 59 % of the particles' level off 0
(layers 3.5, 4.8 and 8.1 degrees off the slices, 31, 43 and 72 slices over
the field of view); along the layer under 1 % in all three. A layer that
does not lean keeps a level per slice."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

GAP_VOX = 4  # air: voxels at least this far from every particle
MIN_VOX = 500  # a height's air median needs more voxels than this; the others take their neighbours'
# BL7C's method v1 set both on 0.54 um voxels (bin 4) and means the same um at another voxel (kit V1_HOWTO.md):
GAP_UM = 2.16  # = GAP_VOX x 0.54 um
MIN_AREA_UM2 = MIN_VOX * 0.54**2  # a height's air area: 500 voxels at bin 4, 2000 at bin 2
LAYER_FRAC = 0.02  # a height "with particles": more than this share of its valid voxels labelled
LAYER_LEVEL = 0.05  # the particle layer: the slices, or heights along it, whose labelled share is this much of its peak and more (BL7C v2, step 0)
LAYER_SPARE_UM = 1.62  # and the full disk holds it, its z shift and 3 slices of 0.54 um more at each end (BL7C v2, step 0)
SLOPE_RISE = 1.0  # a slope that lifts the layer less than this many slices from the middle to a corner is none
SLOPE_MOST = 0.27  # steeper (15 degrees), the layer's normal nears the side of the missing cone
BLOCK = (4, 8)  # slices, and parts of the field each way: where `left` reads the air
LEAN = 0.95  # levels along the layer leave the air's blocks no more than this share of what a level per slice does

Slope = tuple[float, float]  # the layer's dz/dy and dz/dx, slices a voxel
FLAT: Slope = (0.0, 0.0)


def gap_vox(voxel_um: float) -> int:
    """GAP_UM in voxels of `voxel_um`."""
    return max(1, int(round(GAP_UM / voxel_um)))


def spare_slices(voxel_um: float) -> int:
    """LAYER_SPARE_UM in slices of `voxel_um`."""
    return max(1, int(round(LAYER_SPARE_UM / voxel_um)))


def min_vox(voxel_um: float) -> int:
    """MIN_AREA_UM2 in voxels of `voxel_um`."""
    return max(1, int(round(MIN_AREA_UM2 / voxel_um**2)))


def air_mask(labels: np.ndarray, valid: np.ndarray, gap: int = GAP_VOX, field: np.ndarray | None = None) -> np.ndarray:
    """The air of the label volume `labels` (0: no particle): `gap` voxels
    and more from every particle, inside `valid`; with `field`, where the
    segmentation looked for particles, as far from the rest, which may hold
    particles without a label (BL7C core-shell powder: 27 % of the air lay
    past the disc, and put the air's zero 3-4.5 % of the particles' level
    too high)."""
    solid = labels > 0
    if field is not None:
        solid = solid | ~field
    return ~solid & (ndimage.distance_transform_edt(~solid) >= gap) & valid


def plane(labels: np.ndarray) -> Slope:
    """dz/dy and dz/dx of the plane through the centres of the particles of
    the label volume `labels`, least squares, each by its voxels. FLAT under
    three of them, with all in one line, where it rises less than SLOPE_RISE
    slices and where it is steeper than SLOPE_MOST."""
    nz, ny, nx = labels.shape
    y, x = (a.ravel().astype(float) for a in np.indices((ny, nx)))
    n = int(labels.max()) + 1
    sums = np.zeros((4, n))  # voxels, and their z, y, x
    for z in range(nz):
        lab = labels[z].ravel()
        k = np.bincount(lab, minlength=n)
        sums += k, z * k, np.bincount(lab, y, n), np.bincount(lab, x, n)
    w, *c = sums[:, 1:][:, sums[0, 1:] > 0]
    if w.size < 3:
        return FLAT
    zc, yc, xc = (q / w for q in c)
    a = np.stack([yc - yc.mean(), xc - xc.mean(), np.ones_like(yc)], 1)
    if np.linalg.matrix_rank(a) < 3:
        return FLAT
    b = np.linalg.inv(a.T @ (a * w[:, None])) @ (a.T @ (w * zc))
    rise = (abs(b[0]) * (ny - 1) + abs(b[1]) * (nx - 1)) / 2
    if rise < SLOPE_RISE or np.hypot(b[0], b[1]) > SLOPE_MOST:
        return FLAT
    return float(b[0]), float(b[1])


def left(v: np.ndarray, air: np.ndarray, min_vox: int = MIN_VOX, slope: Slope = FLAT) -> float:
    """How far off 0 the air of volume `v` lies with its levels taken off
    (`zeroed`): rms over blocks of its median in each, BLOCK slices by an
    eighth of the field each way, by their air voxels, the blocks with more
    than `min_vox`; 0 with none. (Over a whole slice, or a whole height, the
    levels make the median 0 whether they are right or not.)"""
    w, _ = zeroed(v, air, min_vox, slope)
    nz, ny, nx = v.shape
    dz, dy, dx = BLOCK[0], -(-ny // BLOCK[1]), -(-nx // BLOCK[1])
    n, s = 0, 0.0
    for z in range(0, nz, dz):
        for y in range(0, ny, dy):
            for x in range(0, nx, dx):
                at = np.s_[z : z + dz, y : y + dy, x : x + dx]
                a = w[at][air[at]]
                if a.size > min_vox:
                    n, s = n + a.size, s + a.size * float(np.median(a)) ** 2
    return (s / n) ** 0.5 if n else 0.0


def slope(labels: np.ndarray, v: np.ndarray, air: np.ndarray, min_vox: int = MIN_VOX) -> tuple[Slope, dict | None]:
    """How the particle layer lies over the slices of volume `v`: the `plane`
    of the particles of `labels` where levels along it leave the `air` closer
    to 0 than a level per slice does (`left`, LEAN of it and less), else FLAT.
    And what the air said: that `plane`, and what is `left` by a level
    `per_slice` and by levels `along` it; None with no plane, or no air, to
    ask. The air decides, not the particles' scatter: the plane through a few
    particles of mixed sizes leans by chance (20 of them in a layer 40 slices
    thick that lies along the slices: 10 slices to the corners of a field of
    504 voxels, half the time more), and levels along a wrong slope cost as
    much as those along the right one save. Two things can hide a slope. A
    stack too thin for a leaning layer cuts it and reads less than its slope.
    A background over the field that is the same at every height is in both
    readings: one that reached half the particles' level at the field's edge
    had a layer of 2.6 degrees keep its level per slice, one of a quarter did
    not."""
    s = plane(labels)
    if s == FLAT:
        return FLAT, None
    try:
        said = dict(plane=s, per_slice=left(v, air, min_vox), along=left(v, air, min_vox, s))
    except ValueError:  # no slice or height has air enough
        return FLAT, None
    return (s if said["along"] < LEAN * said["per_slice"] else FLAT), said


def _rise(shape: tuple[int, ...], slope: Slope) -> np.ndarray:
    """[ny, nx] how many slices higher than in the middle of a volume of
    `shape` a layer of `slope` lies."""
    _, ny, nx = shape
    return slope[0] * (np.arange(ny) - (ny - 1) / 2)[:, None] + slope[1] * (np.arange(nx) - (nx - 1) / 2)[None]


def _spare(shape: tuple[int, ...], slope: Slope) -> int:
    """The heights below a volume's first slice and above its last."""
    return int(np.ceil((abs(slope[0]) * (shape[1] - 1) + abs(slope[1]) * (shape[2] - 1)) / 2 - 1e-9))


def heights(shape: tuple[int, ...], slope: Slope = FLAT) -> int:
    """How many levels a volume of `shape` has along a layer of `slope`: a
    slice each where it is FLAT."""
    return shape[0] + 2 * _spare(shape, slope)


def _first(shape: tuple[int, ...], slope: Slope) -> np.ndarray:
    """[ny, nx] the level nearest to each voxel of the first slice of a
    volume of `shape`; one higher in each slice after it."""
    return np.rint(_spare(shape, slope) - _rise(shape, slope)).astype(np.int16)


def _nearest(mask: np.ndarray, slope: Slope) -> np.ndarray:
    """The level nearest to each voxel of `mask`, in the volume's order."""
    low = _first(mask.shape, slope)
    return np.concatenate([low[m] + np.int16(z) for z, m in enumerate(mask)])


def _count(mask: np.ndarray, slope: Slope) -> np.ndarray:
    """The voxels of `mask` nearest to each level."""
    if slope == FLAT:
        return mask.reshape(mask.shape[0], -1).sum(1)
    return np.bincount(_nearest(mask, slope), minlength=heights(mask.shape, slope))


def plane_air(v: np.ndarray, air: np.ndarray, min_vox: int = MIN_VOX, slope: Slope = FLAT) -> np.ndarray:
    """[heights] the median of volume `v` over `air` in each slice, or in
    each height along a layer of `slope`; one with `min_vox` air voxels or
    fewer takes the value linear between the nearest that have more, the
    outermost's held past them. ValueError where none has enough air."""
    out = np.full(heights(v.shape, slope), np.nan, np.float32)
    if slope == FLAT:
        parts = (np.asarray(v[z], np.float32)[air[z]] for z in range(v.shape[0]))
    else:
        h = _nearest(air, slope)
        a = np.asarray(v, np.float32)[air][np.argsort(h, kind="stable")]
        parts = iter(np.split(a, np.cumsum(np.bincount(h, minlength=out.size))[:-1]))
    for i, a in enumerate(parts):
        if a.size > min_vox:
            out[i] = np.median(a)
    have = np.isfinite(out)
    if not have.any():
        raise ValueError(f"no slice, or height along the layer, has more than {min_vox} air voxels")
    z = np.arange(out.size)
    return np.interp(z, z[have], out[have]).astype(np.float32)


def spread(levels: np.ndarray, shape: tuple[int, ...], slope: Slope = FLAT) -> np.ndarray:
    """The `levels` (`plane_air`) of a volume of `shape` at each of its
    voxels, linear between two heights."""
    if slope == FLAT:
        return np.broadcast_to(levels[:, None, None], shape)
    up = _spare(shape, slope) - _rise(shape, slope)
    low = np.maximum(np.floor(up), 0).astype(np.intp)  # _spare's 1e-9 leaves a corner a hair under height 0, which take() would wrap
    f = (up - low).astype(np.float32)
    g = 1 - f
    ends = np.append(levels, levels[-1])  # past the last height, its own
    out = np.empty(shape, np.float32)
    for z in range(shape[0]):
        out[z] = g * ends[z:].take(low) + f * ends[z + 1 :].take(low)
    return out


def thin_slices(air: np.ndarray, labels: np.ndarray, valid: np.ndarray, min_vox: int = MIN_VOX, slope: Slope = FLAT) -> int:
    """How many slices, or heights along a layer of `slope`, with particles
    (more than LAYER_FRAC of their `valid` voxels labelled in `labels`) have
    `min_vox` air voxels or fewer in `air`, so that `plane_air` gives them
    their neighbours' level: BL7C's method v1 asks for none (the kit's
    air_check.py, planes_below_min_with_particles). The slivers a leaning
    layer's heights leave in the stack's corners, with no more than `min_vox`
    valid voxels, are none of them: no air would do."""
    nv = _count(valid, slope)
    f = _count((labels > 0) & valid, slope) / np.maximum(nv, 1)
    return int(((nv > (0 if slope == FLAT else min_vox)) & (f > LAYER_FRAC) & (_count(air, slope) <= min_vox)).sum())


def layer(labels: np.ndarray, valid: np.ndarray, level: float = LAYER_LEVEL, slope: Slope = FLAT) -> dict | None:
    """The particle layer of the label volume `labels` against the valid
    region `valid`: the slices whose labelled share (over the footprint of
    `valid`, every slice) is `level` of its peak and more, or with `slope`
    the heights along the layer. `slices`, the first and last its labels
    reach, over the footprint; `margin`, the valid slices beyond the layer
    below its first and above its last (negative: the layer reaches past the
    valid slices, so the valid region cuts it); `peak`, the largest share.
    None with no label or no valid voxel. BL7C's method v2 (step 0, the kit's
    slab_check.py, along the layer): the volume analysed holds the whole
    particle layer, with room for the particles' z shift between energies;
    where it does not, the valid region removes particles laminography could
    have used, and the layer's ends take their air from too few voxels."""
    foot = valid.any(0)
    zv = np.flatnonzero(valid.any((1, 2)))
    if not foot.any() or not zv.size:
        return None
    on = (labels > 0) & foot
    f = _count(on, slope) / foot.sum()
    if not f.max() > 0:
        return None
    at = np.flatnonzero(f >= level * f.max())
    low = _first(labels.shape, slope)
    in_it = [z for z, m in enumerate(on) if ((low[m] + z >= at[0]) & (low[m] + z <= at[-1])).any()]
    first, last = in_it[0], in_it[-1]
    return dict(slices=(first, last), margin=(int(first - zv[0]), int(zv[-1] - last)), peak=float(f.max()))


def held(margin: tuple[int, int] | None, least: int, spare: int, known: bool, disk: bool = True) -> bool | None:
    """BL7C's method v2 step 0: whether the layer's `margin` (`layer`, on the
    full disk) holds the room its z shift needs and `spare` slices more at
    both ends. The room is `least` slices, or with `known` false (an energy
    unmeasured) `least` and more. False with no slice in the full disk
    (`disk` false) or a margin under least + spare; None with no layer, or
    where only the unmeasured room would tell."""
    if not disk:
        return False
    if margin is None:
        return None
    if min(margin) < least + spare:
        return False
    return True if known else None


def zeroed(v: np.ndarray, air: np.ndarray, min_vox: int = MIN_VOX, slope: Slope = FLAT) -> tuple[np.ndarray, np.ndarray]:
    """Volume `v` less the air's level (`plane_air`) in each slice or, with
    `slope`, at each height along the layer, and those levels."""
    o = plane_air(v, air, min_vox, slope)
    return (np.asarray(v, np.float32) - spread(o, v.shape, slope)).astype(np.float32), o
