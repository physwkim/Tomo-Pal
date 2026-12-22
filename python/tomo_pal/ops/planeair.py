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
  0.25 eV, rim - interior +0.21 -> +0.05..0.08 eV and no longer with SDD."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

GAP_VOX = 4  # air: voxels at least this far from every particle
MIN_VOX = 500  # a slice's air median needs more voxels than this; other slices take their neighbours'
# BL7C's method v1 set both on 0.54 um voxels (bin 4) and means the same um at another voxel (kit V1_HOWTO.md):
GAP_UM = 2.16  # = GAP_VOX x 0.54 um
MIN_AREA_UM2 = MIN_VOX * 0.54**2  # a slice's air area: 500 voxels at bin 4, 2000 at bin 2
LAYER_FRAC = 0.02  # a slice "with particles": more than this share of its valid voxels labelled
LAYER_LEVEL = 0.05  # the particle layer: the slices whose labelled share is this much of its peak and more (BL7C v2, step 0)
LAYER_SPARE_UM = 1.62  # and the full disk holds it, its z shift and 3 slices of 0.54 um more at each end (BL7C v2, step 0)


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


def plane_air(v: np.ndarray, air: np.ndarray, min_vox: int = MIN_VOX) -> np.ndarray:
    """[nz] each slice's median of volume `v` over `air`; a slice with
    `min_vox` air voxels or fewer takes the value linear between the nearest
    slices that have more, the end slices' held past them. ValueError where
    no slice has enough air."""
    out = np.full(v.shape[0], np.nan, np.float32)
    for z in range(v.shape[0]):
        a = air[z]
        if a.sum() > min_vox:
            out[z] = np.median(np.asarray(v[z], np.float32)[a])
    have = np.isfinite(out)
    if not have.any():
        raise ValueError(f"no slice has more than {min_vox} air voxels")
    z = np.arange(v.shape[0])
    return np.interp(z, z[have], out[have]).astype(np.float32)


def thin_slices(air: np.ndarray, labels: np.ndarray, valid: np.ndarray, min_vox: int = MIN_VOX) -> int:
    """How many slices with particles (more than LAYER_FRAC of their `valid`
    voxels labelled in `labels`) have `min_vox` air voxels or fewer in `air`,
    so that `plane_air` gives them their neighbours' level: BL7C's method v1
    asks for none (the kit's air_check.py, planes_below_min_with_particles)."""
    nz = valid.shape[0]
    nv = valid.reshape(nz, -1).sum(1)
    f = ((labels > 0) & valid).reshape(nz, -1).sum(1) / np.maximum(nv, 1)
    n = air.reshape(nz, -1).sum(1)
    return int(((nv > 0) & (f > LAYER_FRAC) & (n <= min_vox)).sum())


def layer(labels: np.ndarray, valid: np.ndarray, level: float = LAYER_LEVEL) -> dict | None:
    """The particle layer of the label volume `labels` against the valid
    region `valid`: `slices`, the first and last slice whose labelled share
    (over the footprint of `valid`, every slice) is `level` of its peak and
    more; `margin`, the valid slices beyond the layer below its first and
    above its last (negative: the layer reaches past the valid slices, so the
    valid region cuts it); `peak`, the largest share. None with no label or
    no valid voxel. BL7C's method v2 (step 0, the kit's slab_check.py): the
    volume analysed holds the whole particle layer, with room for the
    particles' z shift between energies; where it does not, the valid region
    removes particles laminography could have used, and the layer's ends
    take the slices' air from too few voxels."""
    foot = valid.any(0)
    zv = np.flatnonzero(valid.any((1, 2)))
    if not foot.any() or not zv.size:
        return None
    f = ((labels > 0) & foot).reshape(labels.shape[0], -1).sum(1) / foot.sum()
    if not f.max() > 0:
        return None
    at = np.flatnonzero(f >= level * f.max())
    return dict(slices=(int(at[0]), int(at[-1])), margin=(int(at[0] - zv[0]), int(zv[-1] - at[-1])), peak=float(f.max()))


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


def zeroed(v: np.ndarray, air: np.ndarray, min_vox: int = MIN_VOX) -> tuple[np.ndarray, np.ndarray]:
    """Volume `v` less each slice's air median (`plane_air`), and those
    medians."""
    o = plane_air(v, air, min_vox)
    return (np.asarray(v, np.float32) - o[:, None, None]).astype(np.float32), o
