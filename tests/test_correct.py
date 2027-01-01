"""chem.correct and chem.shift: the plane-mean loss, the particles' motion
between energies, the valid region and the checks, by known answers on a
laminography phantom (its missing cone of 20 degrees and each slice's mean
removed, as tomoxide's reconstruction loses them)."""

import json
import re
import shutil
import tracemalloc
from pathlib import Path

import h5py
import numpy as np
import pytest
from pydantic import ValidationError
from scipy import ndimage
from test_chem import EV, FIT, _model, _mu, stacked  # noqa: F401  (stacked: the fixture)

from tomo_pal import Refused, dispatch
from tomo_pal.artifacts import load_h5, save_h5
from tomo_pal.ops import correct, drift, planeair, shiftfit, texture
from tomo_pal.ops.chem import fit_holds
from tomo_pal.ops.registry import REGISTRY
from tomo_pal.ops.correct import CorrectParams, ShiftParams, _raw_slope, corrected, corrected_path, valid_region
from tomo_pal.ops.energy import _stamp
from tomo_pal.ops.energy import stacked as stacked_of

# The amorphous LNM91 run's energies and its big particles' deep spectrum (2026-12-17).
E = np.array([8332.79, 8346.78, 8347.8, 8348.91, 8349.8, 8350.91, 8353.89, 8354.79, 8355.77, 8356.93, 8357.8, 8367.79])
TPL = np.array([0.0, 0.887, 1.012, 1.128, 1.212, 1.296, 1.327, 1.272, 1.193, 1.119, 1.071, 1.0])
T, _ = shiftfit.template(E, TPL[:, None])
VX = 0.54  # um, bin 4
SHAPE = (32, 96, 96)
R = 6.0  # voxels: 6.5 um particles
P0, A0 = 0.02, 0.02  # below the edge, the jump
REF = len(E) - 1  # the particles are moved onto the last energy


class Phantom:
    """25 textured spheres in a layer, 18 voxels apart: their centres,
    texture waves, labels (at the reference energy) and geometry."""

    def __init__(self, seed=3):
        rng = np.random.default_rng(seed)
        grid = 12 + 18 * np.arange(5)
        self.C = np.array([(16 + rng.uniform(-3, 3), y + rng.uniform(-1.5, 1.5), x + rng.uniform(-1.5, 1.5)) for y in grid for x in grid])
        self.W = []
        for _ in self.C:
            k = rng.normal(size=(6, 3))
            k /= np.linalg.norm(k, axis=1)[:, None]
            self.W.append((k * (2 * np.pi / rng.uniform(3.5, 6, 6))[:, None], rng.uniform(0, 2 * np.pi, 6)))
        z, y, x = np.indices(SHAPE)
        self.lab = np.zeros(SHAPE, np.int32)
        for j, c in enumerate(self.C):
            self.lab[(z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 <= R * R] = j + 1
        self.n = len(self.C) + 1
        self.valid = np.ones(SHAPE, bool)
        self.g = shiftfit.geometry(self.lab)
        self.big = shiftfit.d_eq(self.lab, VX) >= 5
        self.big[0] = False
        self.rng = rng

    def mu(self, e, shift, dE, core=None, make=None):
        """mu at energy e, particle j displaced by shift[j], chemistry dE(j, z from its centre); `make`(r) the
        pre-edge's and the edge step's own share of the density at r from the centre."""
        out = np.zeros(SHAPE, np.float32)
        for j, c in enumerate(self.C):
            c = c + shift[j]
            lo = np.maximum(np.floor(c - R - 3).astype(int), 0)
            hi = np.minimum(np.ceil(c + R + 4).astype(int), SHAPE)
            lz, ly, lx = np.broadcast_arrays(
                np.arange(lo[0], hi[0])[:, None, None] - c[0],
                np.arange(lo[1], hi[1])[None, :, None] - c[1],
                np.arange(lo[2], hi[2])[None, None, :] - c[2],
            )
            r = np.sqrt(lz**2 + ly**2 + lx**2)
            k, ph = self.W[j]
            tex = 1 + 0.15 * np.cos(np.tensordot(k, np.stack([lz, ly, lx]), 1) + ph[:, None, None, None]).sum(0) / np.sqrt(len(ph))
            rho = tex / (1 + np.exp(2 * (r - R)))
            if core is not None and core[j]:
                rho = rho * np.where(r < 0.6 * R, 0.5, 1.0)
            pre, step = (1.0, 1.0) if make is None else make(r)
            out[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] += rho * (P0 * pre + A0 * step * T(e - dE(j, lz, r)))
        return out

    def stack(self, shifts=None, dE=None, core=None, make=None):
        """Every energy through the laminography transfer, with a little noise."""
        shifts = np.zeros((len(E), len(self.C), 3)) if shifts is None else shifts
        dE = dE or (lambda j, lz, r: np.zeros_like(r))
        return [lamino(self.mu(e, shifts[i], dE, core, make)) + 3e-4 * np.random.default_rng(i).standard_normal(SHAPE).astype(np.float32) for i, e in enumerate(E)]

    def zeroed(self, V):
        air = planeair.air_mask(self.lab, self.valid)
        return [planeair.zeroed(v, air)[0] for v in V]

    def measured(self, V):
        """Plane air to 0, then each particle's shift against REF on its cell."""
        V = self.zeroed(V)
        inside = shiftfit.whole_inside(self.lab, self.valid)
        own, rest = drift.cells(self.lab, inside, self.valid)
        ids = np.flatnonzero(inside)
        S = np.full((len(E), self.n, 3), np.nan, np.float32)
        ok = np.zeros((len(E), self.n), bool)
        for i in range(len(E)):
            if i != REF:
                m = drift.particle_shifts(V[REF], V[i], own, ids, self.n)
                S[i, ids], ok[i, ids] = m["shift"][ids], drift.good(m)[ids]
        S[REF, ids], ok[REF, ids] = 0.0, True
        return V, S, ok, own, rest, ids

    def corrected(self, V, mode="line"):
        V, S, ok, own, rest, ids = self.measured(V)
        L, _ = drift.regularised(S, ok, ids, [], REF, self.g["com"], VX, mode)
        return [v if i == REF else drift.warp(v, drift.field(own, rest, L[i])) for i, v in enumerate(V)]

    def fit(self, V):
        return shiftfit.shift_fit_chunked(E, np.stack([v[self.g["mask"]] for v in V]), T)[0]

    def bottom_minus_top(self, d, which):
        return shiftfit.surface_dipole(d, self.g, which)["bottom_minus_top"]["mean"]


def lamino(v, half_angle=20.0):
    """`v` without the missing cone about k_z and without its mean."""
    F = np.fft.rfftn(v)
    kz = np.fft.fftfreq(v.shape[0])[:, None, None]
    kxy = np.hypot(np.fft.fftfreq(v.shape[1])[None, :, None], np.fft.rfftfreq(v.shape[2])[None, None, :])
    F *= np.degrees(np.arctan2(np.abs(kz), kxy + 1e-9)) <= 90 - half_angle
    F[0, 0, 0] = 0
    return np.fft.irfftn(F, s=v.shape).astype(np.float32)


@pytest.fixture(scope="module")
def ph():
    return Phantom()


def _drift(ph, coherent=True):
    """[nE, particles, 3]: z shifts falling linearly in measurement order to 0 at REF, coherent
    (growing across x, as a creeping layer) or each particle's own."""
    a = 0.3 + 0.3 * ph.C[:, 2] / SHAPE[2] if coherent else 0.5 + 0.15 * np.random.default_rng(5).standard_normal(len(ph.C))
    s = np.zeros((len(E), len(ph.C), 3))
    s[:, :, 0] = a[None] * (REF - np.arange(len(E)))[:, None] / REF
    return s


def _planted(ph, k=8, seed=1):
    out = np.zeros(ph.n, bool)
    out[1 + np.random.default_rng(seed).permutation(len(ph.C))[:k]] = True
    return out


def _apart(ph):
    """Four particles more than 15 um from each other, each with 8
    neighbours: as the KAT on the amorphous run planted 40 of 755, a planted
    particle's neighbours are not."""
    out = np.zeros(ph.n, bool)
    out[1 + np.array([6, 8, 16, 18])] = True  # (1, 1), (1, 3), (3, 1), (3, 3) of the 5 x 5
    return out


# ---------------------------------------------------------------- the pieces


def test_each_slices_air_median_goes_to_zero_and_a_slice_without_air_takes_its_neighbours():
    v = np.zeros((5, 40, 40), np.float32) + np.arange(5, dtype=np.float32)[:, None, None]
    lab = np.zeros(v.shape, np.int32)
    lab[:, 15:25, 15:25] = 1
    air = planeair.air_mask(lab, np.ones(v.shape, bool))
    assert not air[:, 13:27, 13:27].any() and air[:, :10].all() and air[:, 11, 15:25].all()
    air[2] = False  # slice 2 has no air: linear between 1 and 3
    air[4] = False  # the last none: held from 3
    z, o = planeair.zeroed(v, air)
    assert np.allclose(o, [0, 1, 2, 3, 3])
    assert np.allclose(z[:4], 0) and np.allclose(z[4], 1)
    valid = np.ones(v.shape, bool)
    assert planeair.thin_slices(air, lab, valid) == 2
    valid[4] = False  # a slice outside the valid region does not count
    assert planeair.thin_slices(air, lab, valid) == 1 and planeair.thin_slices(air, lab, valid, min_vox=10**6) == 4
    assert planeair.thin_slices(air, np.zeros_like(lab), valid) == 0  # nor one without particles (the kit's air_check)
    # BL7C v1's um: 4 and 500 voxels of 0.54 um, 8 and 2000 of 0.27 um
    assert (planeair.gap_vox(0.54), planeair.min_vox(0.54), planeair.gap_vox(0.27), planeair.min_vox(0.27)) == (4, 500, 8, 2000)
    with pytest.raises(ValueError, match="no slice"):
        planeair.plane_air(v, np.zeros(v.shape, bool))


def test_the_shift_fit_finds_the_template_moved_along_energy_and_flags_stuck_fits():
    d = np.array([-2.0, -0.31, 0.0, 0.27, 1.1])
    Y = 0.7 * T(E[:, None] - d[None]) + 0.05
    got, a, res = shiftfit.shift_fit(E, Y, T)
    assert np.allclose(got, d, atol=2e-3) and np.allclose(a, 0.7, atol=1e-3) and res.max() < 1e-3
    assert list(shiftfit.failed(np.array([4.0, -4.0, 1.5, -1.5, 1.49, 0.0, np.nan]))) == [True] * 2 + [False] * 5


def test_a_fit_of_one_clipped_step_holds_and_one_with_no_edge_fails():
    # 1.5 eV is one step clipped at STEP_EV: a fit that lands there has converged.
    d = np.array([1.5, -1.5])
    got = shiftfit.shift_fit(E, 0.7 * T(E[:, None] - d[None]) + 0.05, T)[0]
    assert np.allclose(got, d, atol=2e-3) and not shiftfit.failed(got).any()
    # A spectrum whose fitted amplitude is 0 has no edge to move: no dE.
    assert shiftfit.failed(shiftfit.shift_fit(E, np.zeros((len(E), 2)), T)[0]).all()


def test_a_label_cut_by_the_valid_region_is_not_whole_and_its_cell_is_its_own_voxels():
    lab = np.zeros((10, 30, 30), np.int32)
    lab[3:7, 3:7, 3:7] = 1
    lab[3:7, 3:7, 20:24] = 2
    valid = np.ones(lab.shape, bool)
    valid[:, :, 22:] = False  # cuts label 2
    inside = shiftfit.whole_inside(lab, valid)
    assert list(inside) == [False, True, False]
    own, rest = drift.cells(lab, inside, valid)
    assert set(np.unique(own)) == {0, 1} and (own[lab == 1] == 1).all()
    assert (own[valid & (lab == 0)][:5] == 1).all()  # the valid space nearer to 1 than to 2 moves with 1
    assert (rest == np.where(lab == 2, 2, 0)).all()


def test_a_label_on_the_stacks_face_is_cut_where_the_valid_region_reaches_it():
    # energy.stack's box cuts the volumes: a particle on its face may go on past it, valid there or not.
    lab = np.zeros((10, 30, 30), np.int32)
    lab[3:7, 3:7, 3:7] = 1
    lab[3:7, 0:4, 12:16] = 2
    lab[0:3, 12:16, 12:16] = 3
    lab[3:7, 20:24, 26:30] = 4
    inside = shiftfit.whole_inside(lab, np.ones(lab.shape, bool))
    assert list(inside) == [False, True, False, False, False]


SIX = [0, 3, 5, 6, 7, 11]  # of E: enough for the shifts


def _layer(shape, at, radii):
    """Particles of `radii` voxels about `at`, one that comes within a voxel of an earlier one left out: their labels, their
    density, and which are there."""
    grid = np.indices(shape, np.float32)
    lab, rho, there = np.zeros(shape, np.int32), np.zeros(shape, np.float32), []
    for j, (c, r) in enumerate(zip(at, radii)):
        s = tuple(slice(max(0, int(a - r) - 3), int(a + r) + 5) for a in c)
        d = np.sqrt(sum((g[s] - a) ** 2 for g, a in zip(grid, c)))
        if not lab[s][d <= r + 1].any():
            there.append(j)
            lab[s][d <= r] = len(there)
            rho[s] += 1 / (1 + np.exp(2 * (d - r)))
    return lab, rho, there


def _middle(a):
    """The middle half of a phantom each way: the transfer joins its opposite sides, where a layer that leans does not meet itself."""
    _, ny, nx = a.shape
    return a[:, ny // 4 : ny - ny // 4, nx // 4 : nx - nx // 4]


def _sheets(slope, shape=(72, 240, 240)):
    """Three sheets of particles of 5 voxels, gaps between them, in a layer of `slope` over the slices, each particle with an edge
    shift of +-0.3 eV of its own, through the laminography transfer at SIX energies: the volumes, the labels, the shifts, and
    the particles that are whole in the outer sheets and in the middle one."""
    rng = np.random.default_rng(2)
    mid = (np.array(shape) - 1) / 2
    at = [(mid[0] + h + slope[0] * (y - mid[1]) + slope[1] * (x - mid[2]), y, x, h) for h in (-13, 0, 13) for y in range(8, shape[1] - 7, 12) for x in range(8, shape[2] - 7, 12)]
    at = np.array([a for a in at if rng.uniform() > 0.3])
    lab, rho, there = _layer(shape, at[:, :3] + rng.uniform(-0.5, 0.5, (len(at), 3)), np.full(len(at), 5))
    dE = 0.3 * np.r_[0, rng.choice([-1, 1], len(there))]
    own = dE[lab[tuple(ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True))]]
    V = [_middle(lamino(rho * (P0 + A0 * T(e - own)).astype(np.float32))) for e in E[SIX]]
    whole = np.bincount(_middle(lab).ravel(), minlength=len(dE)) == np.bincount(lab.ravel())
    outer = np.r_[0, at[there, 3]] != 0
    whole[0] = False
    return V, _middle(lab), dE, whole & outer, whole & ~outer


def test_the_air_of_a_layer_that_leans_goes_to_zero_along_the_layer():
    """The missing cone holds the normal of a layer a few degrees off the slices: what is lost is the mean of the layer's planes."""

    def off(V, lab, dE, groups, slope):
        m = lab > 0
        W = [planeair.zeroed(v, air, 200, slope)[0][m] for v in V]
        d, _ = shiftfit.shift_fit_chunked(E[SIX], np.stack(W), T)
        d = np.bincount(lab[m], d, len(dE)) / np.maximum(np.bincount(lab[m], minlength=len(dE)), 1) - dE
        return [float(np.sqrt(np.mean(d[g] ** 2))) for g in groups]

    V, lab, dE, outer, middle = _sheets((0.10, -0.06))
    air = planeair.air_mask(lab, np.ones(lab.shape, bool))
    s, said = planeair.slope(lab, V[0], air, 200)
    assert s == said["plane"] == planeair.plane(lab) == pytest.approx((0.10, -0.06), abs=0.02)
    assert (said["per_slice"], said["along"]) == (planeair.left(V[0], air, 200), planeair.left(V[0], air, 200, s)) and said["along"] < 0.5 * said["per_slice"]
    by_slice, along = (off(V, lab, dE, (outer, middle), q) for q in (planeair.FLAT, s))
    assert by_slice[0] > 0.1 and by_slice[1] > 0.06 and max(along) < 0.035, (by_slice, along)  # the outer sheets, the middle one
    # As good as a layer along the slices, which keeps a level a slice.
    V, lab, dE, outer, middle = _sheets(planeair.FLAT)
    air = planeair.air_mask(lab, np.ones(lab.shape, bool))
    assert planeair.slope(lab, V[0], air, 200)[0] == planeair.FLAT
    flat = off(V, lab, dE, (outer, middle), planeair.FLAT)
    assert max(along) < 1.35 * max(flat), (along, flat)
    # A rise of 4 slices to the corners would cost what the right one saves.
    assert max(off(V, lab, dE, (outer, middle), (4 / 59.5, 0.0))) > 1.5 * max(flat)


def test_a_slope_the_particles_centres_read_by_chance_is_the_airs_to_refuse():
    """Few particles of mixed sizes in a layer along the slices: the plane through them leans. Taken or refused, the particles'
    grey is no worse than with a level a slice; the plane taken without asking the air is, in some."""
    ratio, rises, refused = [], [], 0
    for seed in range(200, 210):
        rng = np.random.default_rng(seed)
        shape = (48, 192, 192)
        radii = np.clip(5 * np.exp(0.4 * rng.normal(size=80)), 2.5, 9)
        yx = rng.uniform(0, 191, (80, 2))
        lab, rho, _ = _layer(shape, np.c_[23.5 + rng.uniform(-16, 16, 80), yx], radii)
        v = _middle(lamino(rho) + 0.02 * rng.standard_normal(shape).astype(np.float32))
        lab, rho = _middle(lab), _middle(rho)
        m, n = lab > 0, np.bincount(lab.ravel())
        big = np.flatnonzero(n[1:] > 100) + 1
        air = planeair.air_mask(lab, np.ones(lab.shape, bool))
        lies, (took, said) = planeair.plane(lab), planeair.slope(lab, v, air, 100)
        if lies != planeair.FLAT:  # a refusal shows
            assert said["plane"] == lies and took == (lies if said["along"] < planeair.LEAN * said["per_slice"] else planeair.FLAT)
            refused += took == planeair.FLAT
        off = [np.bincount(lab[m], (planeair.zeroed(v, air, 100, s)[0] - rho)[m], len(n))[big] / n[big] for s in (planeair.FLAT, lies, took)]
        by_slice, by_plane, taken = (np.sqrt(np.mean(q**2)) for q in off)
        ratio.append((by_plane / by_slice, taken / by_slice))
        rises.append(np.abs(lies).sum() * 95 / 2)
    ratio = np.array(ratio)
    assert np.median(rises) > 5 and refused >= 3, (rises, refused)
    assert ratio[:, 1].max() < 1.03 and ratio[:, 0].max() > 1.05, ratio
    assert np.sqrt(np.mean(ratio[:, 1] ** 2)) < 0.98, ratio


def test_the_plane_through_the_particles_centres():
    def beads(at, shape=(60, 200, 200)):
        lab = np.zeros(shape, np.int32)
        for n, (z, y, x) in enumerate(np.rint(at).astype(int), 1):
            lab[z - 1 : z + 2, y - 1 : y + 2, x - 1 : x + 2] = n
        return lab

    rng = np.random.default_rng(1)
    yx = np.stack(np.meshgrid(np.arange(10, 191, 20), np.arange(10, 191, 20), indexing="ij"), -1).reshape(-1, 2)
    on = lambda sl, spread, k=len(yx): np.c_[30 + sl * (yx[:, 0] - 99.5) + rng.uniform(-spread, spread, len(yx)), yx][:k]  # noqa: E731
    assert planeair.plane(beads(on(0.1, 3))) == pytest.approx((0.1, 0.0), abs=0.02)
    assert planeair.plane(beads(on(0.1, 0))) == pytest.approx((0.1, 0.0), abs=0.005)
    assert planeair.plane(beads(on(0.0075, 0))) == planeair.FLAT  # under a slice at the corners
    assert planeair.plane(beads(on(0.28, 0))) == planeair.FLAT  # past 15 degrees: out of the missing cone, or no layer
    line = on(0.1, 0)
    line[:, 2] = 100
    assert planeair.plane(beads(line[::2])) == planeair.FLAT  # in one line: across it they say nothing
    assert planeair.plane(beads(on(0.1, 0, 2))) == planeair.plane(np.zeros((4, 9, 9), np.int32)) == planeair.FLAT
    # No air to ask, and an air at 0 either way: a level a slice.
    lab = beads(on(0.1, 3))
    air = planeair.air_mask(lab, np.ones(lab.shape, bool))
    assert planeair.slope(lab, np.zeros(lab.shape, np.float32), air) == (planeair.FLAT, {"plane": planeair.plane(lab), "per_slice": 0.0, "along": 0.0})
    assert planeair.slope(lab, np.ones(lab.shape, np.float32), np.zeros(lab.shape, bool)) == planeair.slope(np.zeros_like(lab), np.ones(lab.shape, np.float32), air) == (planeair.FLAT, None)
    # What is left counts by the air it is read in: 1 in a quarter of a slice of air, 0 in the rest.
    v = np.zeros((4, 64, 64), np.float32)
    v[:, :32, :32] = 1
    assert planeair.left(v, np.ones(v.shape, bool), 100) == pytest.approx(0.5)
    half = np.ones(v.shape, bool)
    half[:, :32, :32:2] = False  # and with half its air gone
    assert planeair.left(v, half, 100) == pytest.approx((1 / 7) ** 0.5)


def test_a_corner_a_hair_under_the_first_height_takes_its_level():
    shape, slope = (6, 9, 5), (0.250000000001, 0.0)
    up = planeair._spare(shape, slope) - planeair._rise(shape, slope)
    assert up.min() < 0
    out = planeair.spread(np.arange(planeair.heights(shape, slope), dtype=np.float32), shape, slope)
    np.testing.assert_allclose(out, up[None] + np.arange(shape[0])[:, None, None], atol=1e-5)


def test_levels_along_a_leaning_layer_come_off_and_go_back():
    shape, s = (20, 41, 61), (0.1, -0.05)
    z, y, x = np.indices(shape)
    height = z - 0.1 * (y - 20) + 0.05 * (x - 30)
    v = (0.3 * height + 1).astype(np.float32)
    air = np.ones(shape, bool)
    assert planeair.heights(shape) == 20 and planeair.heights(shape, s) == 20 + 2 * 4  # 3.5 slices to a corner
    w, levels = planeair.zeroed(v, air, 5, s)
    inner = (height > 0) & (height < 19)
    assert levels.shape == (28,) and np.abs(w[inner]).max() < 0.02
    assert np.allclose(w + planeair.spread(levels, shape, s), v, atol=1e-5)
    flat, by_slice = planeair.zeroed(v, air, 5)
    assert np.array_equal(planeair.spread(by_slice, shape), np.broadcast_to(by_slice[:, None, None], shape)) and np.abs(flat[inner]).max() > 1
    # The layer's extent: the slices its labels reach.
    lab = ((height > 6.5) & (height < 11.5)).astype(np.int32)
    on = np.flatnonzero(lab.any((1, 2)))
    assert (on[0], on[-1]) == (4, 14)
    assert planeair.layer(lab, air, slope=s) == {"slices": (4, 14), "margin": (4, 5), "peak": pytest.approx(1, abs=0.01)}
    assert planeair.layer(lab, air)["slices"][0] > 4  # by its slices the corners' few particles are under 5 % of the peak
    # A layer that ends before the corners reaches no further than its particles.
    lab[:, :, :20] = lab[:, :, 41:] = 0
    on = np.flatnonzero(lab.any((1, 2)))
    assert planeair.layer(lab, air, slope=s)["slices"] == (on[0], on[-1]) and on[0] > 4
    # A height with particles and no air: counted along the layer, where no slice is short of it.
    lab = ((height > 9.5) & (height < 10.5)).astype(np.int32)
    assert planeair.thin_slices(lab == 0, lab, air, 200, s) == 1 and planeair.thin_slices(lab == 0, lab, air, 200) == 0
    # Of a stack full of particles every height but the corners' slivers, too small for a level whatever they hold.
    at = np.bincount(np.rint(height + 4).astype(int).ravel(), minlength=28)
    assert planeair.thin_slices(np.zeros(shape, bool), np.ones(shape, np.int32), air, 200, s) == (at > 200).sum() < 28


def test_a_label_its_segmentations_disc_cut_is_not_whole_and_nothing_past_the_disc_is_air():
    # particles.segment looks for particles in a disc inside what every projection saw (field_frac): one on the
    # disc's edge is labelled in part, and past it particles have no label.
    lab = np.zeros((10, 40, 40), np.int32)
    lab[3:7, 10:16, 4:10] = 1
    lab[3:7, 10:16, 24:30] = 2  # its particle goes on to x 36
    lab[8:10, 24:30, 4:10] = 3  # on the segmentation's last slice
    field = np.ones(lab.shape, bool)
    field[:, :, 30:] = False
    valid = np.ones(lab.shape, bool)
    assert list(shiftfit.on_edge(lab, field)) == [False, False, True, False]
    assert list(shiftfit.whole_inside(lab, valid, field)) == [False, True, False, False]
    assert shiftfit.whole_inside(lab, valid)[2]  # as it read before the table said where its segmentation looked
    slices = np.ones((14, 40, 40), bool)
    slices[10:] = False
    assert list(shiftfit.on_edge(np.pad(lab, ((0, 4), (0, 0), (0, 0))), slices)) == [False, False, False, True]
    v = np.zeros(lab.shape, np.float32)
    v[lab > 0] = 1.0
    v[:, :, 30:] = 1.0  # particles nobody labelled fill the space past the disc
    v[:, 20:, 30:] = 0.4
    v += np.linspace(0, 0.02, lab.shape[1], dtype=np.float32)[None, :, None]
    air = planeair.air_mask(lab, valid, 3, field)
    assert not air[:, :, 28:].any() and air[0, 30, 20] and planeair.air_mask(lab, valid, 3)[:, :, 33:].all()
    assert np.abs(planeair.plane_air(v, air, 100)).max() < 0.02
    assert np.abs(planeair.plane_air(v, planeair.air_mask(lab, valid, 3), 100)).max() > 0.01


def test_a_label_on_no_material_or_flagged_not_ncm_is_not_counted():
    """A segmentation labels faint objects too: a label with no grey under it
    has no spectrum and a ratio to its own grey no bound."""
    lab = np.zeros((6, 12, 70), np.int32)
    grey = np.zeros(lab.shape, np.float32)
    # 4: nothing under it; 5: smear, a fifth of the others; 7: a hollow particle
    for k, g in enumerate((1.0, 1.0, 1.1, 0.0, 0.15, 1.0, 0.4), start=1):
        lab[1:5, 2:10, 10 * (k - 1) + 1 : 10 * k - 1] = k
        grey[lab == k] = g
    grey += np.random.default_rng(0).normal(0, 0.02, lab.shape).astype(np.float32)
    m = lab > 0
    ncm = np.ones(9, bool)  # the table holds a label 8 that is not on the stack
    solid = [False, True, True, True, False, False, True, True, False]
    assert shiftfit.counted(lab[m], grey[m], 9, ncm).tolist() == solid
    ncm[6] = False
    assert shiftfit.counted(lab, grey, 9, ncm).tolist() == [k != 6 and s for k, s in enumerate(solid)]
    assert shiftfit.counted(lab, grey, 9).tolist() == solid
    # Material is under label 6 all the same, whatever the table calls it; where it calls none NCM, by every label's grey.
    for flags in (ncm, np.zeros(9, bool), None):
        assert shiftfit.filled(lab, grey, 9, flags).tolist() == solid
    # The centres keep a label's row that is not on the volume.
    a, b = shiftfit.geometry(np.where(lab == 7, 0, lab), 9), shiftfit.geometry(lab)
    assert a["com"].shape == (9, 3) and np.isnan(a["com"][7:]).all() and np.array_equal(a["com"][1:7], b["com"][1:7])
    # The empty label alone moves the motion check: its fit is noise, the others' A is 0.
    rng = np.random.default_rng(1)
    lab = np.zeros((14, 14, 14 * 30), np.int32)
    z, y, x = np.indices((14, 14, 14))
    ball = (z - 6.5) ** 2 + (y - 6.5) ** 2 + (x - 6.5) ** 2 <= 6.2**2
    for k in range(30):
        lab[:, :, 14 * k : 14 * k + 14][ball] = k + 1
    g = shiftfit.geometry(lab)
    grey = np.ones(g["lab"].size, np.float32)
    grey[g["lab"] == 30] = 0.0
    d = rng.normal(0, 0.05, g["lab"].size)
    d[g["lab"] == 30] = 3.0 * g["cos"][g["lab"] == 30]
    shift_z = np.zeros((4, 31))
    shift_z[:2] = rng.normal(0, 0.05, 31)
    shift_z[:2, 30] = 0.5
    ok, edge = np.ones((4, 31), bool), np.array([True, True, False, False])
    every = shiftfit.d_eq(lab, 0.54) >= 5
    every[0] = False
    counted = every & shiftfit.counted(g["lab"], grey, 31)
    assert every.sum() == 30 and counted.sum() == 29
    all_, kept = (shiftfit.motion_pattern(d, g, u, 0.54, shift_z, ok, edge)["A_vs_edge_shift"] for u in (every, counted))
    assert abs(all_["slope"]) > 3 * all_["se"] and abs(kept["slope"]) < 3 * kept["se"]


def test_the_tables_ncm_flag_is_read_by_label(tmp_path):
    from tomo_pal.ops.correct import table_ncm

    with h5py.File(tmp_path / "t.h5", "w") as f:
        f["label"] = np.array([2, 5, 6])
        f["ok"] = np.array([1, 0, 1], np.uint8)
    assert table_ncm(str(tmp_path / "t.h5"), 7).tolist() == [False, False, True, False, False, False, True]
    assert table_ncm(str(tmp_path / "t.h5"), 6).tolist() == [False, False, True, False, False, False]
    with h5py.File(tmp_path / "u.h5", "w") as f:  # no labels held: 1, 2, ... in order
        f["ok"] = np.array([1, 0], np.uint8)
    assert table_ncm(str(tmp_path / "u.h5"), 3).tolist() == [False, True, False]


def test_lines_take_the_neighbours_median_and_a_cut_particle_its_own_or_its_neighbours():
    nE, n = 8, 12
    pos = np.zeros((n, 3))
    pos[1:7, 2] = np.arange(6) * 2.0  # six particles 2 um apart: each has 5 within 15 um
    pos[7:9, 2] = [100.0, 102.0]  # two far away: their own lines
    pos[9:12, 2] = [3.0, 5.0, 150.0]  # cut ones
    x = np.arange(nE)[:, None]
    S = np.zeros((nE, n, 3), np.float32)
    S[:, 1:9, 0] = 0.1 * (nE - 1 - x)  # one coherent line ...
    S[:, 3, 0] += 0.5 * (nE - 1 - x[:, 0])  # ... one particle off it
    S[:, 8, 0] = 0.2 * (nE - 1 - x[:, 0])
    S[:, 9, 0] = -0.05 * (nE - 1 - x[:, 0])  # a cut particle measured at every energy
    ok = np.ones((nE, n), bool)
    ok[:, 10:] = False  # two cut particles not measured
    ok[:, 0] = False
    L, src = drift.regularised(S, ok, range(1, 9), [9, 10, 11], nE - 1, pos, 1.0, "line")
    assert np.allclose(L[:, 3, 0], 0.1 * (nE - 1 - x[:, 0]), atol=1e-5)  # the neighbours' median, not its own
    assert np.allclose(L[:, 8, 0], 0.2 * (nE - 1 - x[:, 0]), atol=1e-5) and src[8] == drift.OWN
    assert np.allclose(L[:, 9, 0], -0.05 * (nE - 1 - x[:, 0]), atol=1e-5) and src[9] == drift.OWN
    assert np.allclose(L[:, 10, 0], 0.1 * (nE - 1 - x[:, 0]), atol=1e-5) and src[10] == drift.NEIGHBOURS
    assert src[11] == drift.NEAREST and np.allclose(L[:, 11], L[:, 8])
    assert not L[nE - 1].any()


def test_a_particle_with_no_line_of_its_own_is_no_neighbour_of_a_median():
    # One measured particle among five unmeasured ones within 15 um, cut ones and inside ones alike:
    # the median of their lines was 0, the unmeasured ones' lines, and the measured one moved by it.
    nE, n = 8, 13
    x = np.arange(nE)
    pos = np.zeros((n, 3))
    pos[1:7, 2] = np.arange(6) * 1.0  # inside, 1 measured, 2..6 not
    pos[7:13, 2] = 50 + np.arange(6) * 1.0  # cut, 7 measured, 8..12 not
    S = np.zeros((nE, n, 3), np.float32)
    S[:, 1, 0] = 0.2 * (nE - 1 - x)
    S[:, 7, 0] = 0.3 * (nE - 1 - x)
    ok = np.zeros((nE, n), bool)
    ok[:, [1, 7]] = True
    L, src = drift.regularised(S, ok, range(1, 7), range(7, 13), nE - 1, pos, 1.0, "line")
    assert np.allclose(L[:, 1, 0], 0.2 * (nE - 1 - x), atol=1e-5) and src[1] == drift.OWN
    assert np.allclose(L[:, 7, 0], 0.3 * (nE - 1 - x), atol=1e-5) and src[7] == drift.OWN
    # The unmeasured inside ones have no five lines to take the median of: none, as said.
    assert (src[2:7] == drift.NONE).all() and not L[:, 2:7].any()


def test_per_energy_calls_a_particle_left_unmoved_at_an_energy_none():
    # Affine fills an unmeasured particle where 4 inside particles were measured; at an energy with 3 it stays.
    nE, n = 6, 8
    pos = np.random.default_rng(3).uniform(0, 30, (n, 3))
    pos[0] = np.nan
    x = np.arange(nE)[:, None]
    S = np.zeros((nE, n, 3), np.float32)
    S[..., 0] = 0.1 * (nE - 1 - x) + 0.01 * pos[:, 2]
    ok = np.ones((nE, n), bool)
    ok[:, 0] = False
    ok[2, 7] = False  # 6 measured at energy 2
    ok[3, 3:7] = False  # 3 measured at energy 3: 1, 2 and 7
    L, src = drift.regularised(S, ok, range(1, 8), [], nE - 1, pos, 1.0, "per_energy")
    assert src[1] == src[2] == drift.OWN
    assert src[7] == drift.AFFINE and L[2, 7, 0] == pytest.approx(S[2, 7, 0], abs=1e-4)
    assert (src[3:7] == drift.NONE).all() and not L[3, 3:7].any()


def test_per_energy_fills_by_depth_too_and_never_past_the_matchs_bound():
    # The layer is 64 slices deep and shrinks in z over a run: a fill over (y, x) alone read a particle near its top at the
    # layer's mean shift. A fill no match could read (smax and more) fills nothing.
    rng = np.random.default_rng(5)
    pos = np.r_[[[np.nan] * 3], np.c_[rng.uniform(-30, 30, 10), rng.uniform(0, 1000, 10), rng.uniform(0, 1000, 10)], [[28, 500, 500], [0, 5000, 500]]]
    S = np.zeros((2, 13, 3), np.float32)
    S[0, :, 0] = 0.5 - 0.025 * pos[:, 0] + 0.001 * (pos[:, 1] - 500)
    ok = np.zeros((2, 13), bool)
    ok[0, 1:11] = ok[1, 1:] = True
    L, src = drift.regularised(S, ok, range(1, 11), [11, 12], 1, pos, 0.54, "per_energy")
    assert src[11] == drift.AFFINE and L[0, 11, 0] == pytest.approx(-0.2, abs=1e-3)
    assert src[12] == drift.NONE and not L[:, 12].any()


def test_the_field_moves_a_particle_and_its_cell_back(ph):
    s = np.zeros((len(E), len(ph.C), 3))
    s[0, :, 0] = 0.4
    v = ph.mu(E[0], s[0], lambda j, lz, r: np.zeros_like(r))
    ref = ph.mu(E[0], s[REF], lambda j, lz, r: np.zeros_like(r))
    inside = shiftfit.whole_inside(ph.lab, ph.valid)
    own, rest = drift.cells(ph.lab, inside, ph.valid)
    m = drift.particle_shifts(ref, v, own, np.flatnonzero(inside), ph.n)
    assert np.allclose(m["shift"][1:, 0], -0.4, atol=0.01) and drift.good(m)[1:].all()
    back = drift.warp(v, drift.field(own, rest, m["shift"]))
    assert np.abs(back - ref).max() < 0.1 * np.abs(v - ref).max()


def test_the_surface_dipole_reads_a_gradient_down_z_as_bottom_minus_top(ph):
    d = 0.3 * np.clip((np.indices(SHAPE)[0] - ph.C[:, 0][ph.lab - 1])[ph.g["mask"]] / R, -1, 1)
    r = shiftfit.surface_dipole(d.astype(np.float32), ph.g, ph.big)
    assert r["particles"] == 25 and 0.3 < r["bottom_minus_top"]["mean"] < 0.6 and abs(r["cap"]["mean"]) < 0.05
    e = shiftfit.every_dipole(d.astype(np.float32), ph.g, ph.big, {"all": np.ones(ph.n, bool)})
    assert e["all"]["n"] == 25 and e["all"]["mean"] > 0.3


def test_the_density_slope_finds_dE_that_follows_density_at_one_depth():
    rng = np.random.default_rng(0)
    lab = np.repeat(np.arange(1, 41), 300)
    depth = np.tile(np.repeat([1.0, 2.0, 3.0], 100), 40)
    rho = rng.uniform(0.6, 1.4, lab.size)
    use = np.ones(lab.size, bool)
    flat = shiftfit.density_slope(0.01 * rng.standard_normal(lab.size), rho, use, lab, depth)["all"]
    assert abs(flat["per10"]) < 3 * flat["se"] + 1e-3
    found = shiftfit.density_slope(0.5 * (rho - 1) + 0.01 * rng.standard_normal(lab.size), rho, use, lab, depth)["all"]
    assert found["per10"] == pytest.approx(0.05, abs=0.005) and found["particles"] == 40


def test_the_exact_depth_cells_read_no_density_slope_where_the_depth_bins_do():
    """Method v2's known answer (the kit's dens_kat.py): dE and density both
    follow depth and nothing else. A depth bin holds several depths, so its
    slope reads the depth structure as density; one exact depth value cannot."""
    rng = np.random.default_rng(0)
    depths = np.array([1.0, 1.41, 1.73, 2.0, 2.24, 2.45, 2.83, 3.0, 3.16, 3.32], np.float32)
    lab = np.repeat(np.arange(1, 41), len(depths) * 40)
    depth = np.tile(np.repeat(depths, 40), 40)
    rho = 1 - 0.3 / depth + 0.05 * rng.standard_normal(lab.size)
    d = 0.4 / depth + 0.01 * rng.standard_normal(lab.size)  # no density term
    use = np.ones(lab.size, bool)
    bins = shiftfit.density_slope(d, rho, use, lab, depth)["all"]
    exact = shiftfit.density_slope_exact(d, rho, use, lab, depth)["all"]
    assert bins["per10"] < -0.02 and abs(bins["per10"]) > 10 * bins["se"]  # the bins call the depth structure a density slope
    assert abs(exact["per10"]) < 3 * exact["se"] + 5e-4 and exact["particles"] == 40
    planted = shiftfit.density_slope_exact(d + 0.2 * (rho - 1), rho, use, lab, depth)["all"]
    assert planted["per10"] == pytest.approx(0.02, abs=0.002)
    # A cell needs 10 voxels, and the surface's first half voxel is left out.
    assert shiftfit.density_slope_exact(d, rho, use & (np.arange(lab.size) % 40 < 9), lab, depth) == {}
    assert shiftfit.density_slope_exact(d, rho, use, lab, np.full(lab.size, 0.4, np.float32)) == {}
    # On finer voxels the bins are the same um: twice the depth in voxels with scale 2 is the same slope.
    assert shiftfit.density_slope(d, rho, use, lab, 2 * depth, scale=2.0)["all"] == bins
    assert shiftfit.per_bin4(0.54) == 1.0 and shiftfit.per_bin4(0.27) == 2.0 and shiftfit.per_bin4(1.08) == 1.0


def _pairs(n=12, r=7.0, gap=13.0, pitch=30):
    """`n` pairs of touching balls along y, the pairs `pitch` voxels apart
    along x (too far to see each other), and one lone ball: labels, centres."""
    shape = (24, 36, pitch * (n + 1))
    z, y, x = np.indices(shape)
    C = [(12.0, 11.0 + gap * k, 15.0 + pitch * j) for j in range(n) for k in (0, 1)] + [(12.0, 18.0, 15.0 + pitch * n)]
    D = np.stack([(z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 for c in C])
    lab = np.where(D.min(0) <= r * r, D.argmin(0) + 1, 0).astype(np.int32)
    return lab, np.array(C)


def test_contact_is_a_particles_own_surface_near_another_and_a_neck_is_surface():
    lab, C = _pairs()
    other, own = shiftfit.contact(lab, VX)
    solid = lab > 0
    assert np.isnan(own[~solid]).all() and np.isfinite(own[solid]).all() and np.isinf(other[~solid]).all()
    assert np.isinf(other[solid & (own >= shiftfit.CONTACT_SURF_UM)]).all()  # only a particle's own surface has a distance
    lone = lab == len(C)
    srf = solid & (own < shiftfit.CONTACT_SURF_UM)
    assert (other[lone & srf] == shiftfit.FREE).all()  # nothing within 3.5 um of the lone ball
    # The neck of a pair: deep in the union of the particles, surface in each particle's own depth.
    g = shiftfit.geometry(lab)
    union = np.zeros(lab.shape, np.float32)
    union[g["mask"]] = g["depth"]
    neck = (lab == 1) & (other <= 0.6)
    assert neck.sum() > 20 and (own[neck] < shiftfit.CONTACT_SURF_UM).all() and (union[neck].max() - 0.5) * VX > shiftfit.CONTACT_SURF_UM
    assert other[lab == 1][np.isfinite(other[lab == 1])].min() == pytest.approx(VX)  # the next voxel is the other ball's
    # What the mask hides: a few per cent of the voxels, more of the surface; every ball but the lone one touches another.
    mapped = np.ones(int(solid.sum()), bool)
    big = np.ones(len(C) + 1, bool)
    big[0] = False
    share = shiftfit.contact_share(g, mapped, big, other[solid], own[solid].astype(np.float32))
    assert 0.02 < share["voxels"] < share["surface"] < share["outer"] < 0.5
    assert share["particles"] == len(C) and share["particles_touching"] == pytest.approx((len(C) - 1) / len(C))
    off = shiftfit.contact_share(g, mapped, big, other[solid], own[solid].astype(np.float32), contact_um=0.0)
    assert off["voxels"] == 0 and off["particles_touching"] == 0


def test_a_particle_with_no_deep_voxel_has_no_deep_median_to_read_its_surface_against():
    # A hollow shell 2 voxels thick beside a solid ball: scipy's median gives the shell the ball's lowest deep dE.
    assert np.array_equal(shiftfit.medians(np.array([5.0, 1.0, 2.0]), np.array([1, 1, 2]), [1, 2, 3], 4), [np.nan, 3.0, 2.0, np.nan], equal_nan=True)
    z, y, x = np.ogrid[:40, :40, :80]
    ra, rb = np.sqrt((z - 20) ** 2 + (y - 20) ** 2 + (x - 18) ** 2), np.sqrt((z - 20) ** 2 + (y - 20) ** 2 + (x - 58) ** 2)
    lab = np.zeros((40, 40, 80), np.int32)
    lab[ra <= 7] = 1
    lab[(rb <= 11) & (rb > 9)] = 2
    g = shiftfit.geometry(lab)
    big = shiftfit.d_eq(lab, VX) >= 5
    big[0] = False
    other, own = shiftfit.contact(lab, VX)
    om, wm = other[g["mask"]], own[g["mask"]].astype(np.float32)
    d = np.where(g["lab"] == 1, 0.0, 0.1)
    d[np.argmax(g["depth"])] = -2.0  # the ball's deepest voxel
    split = shiftfit.surface_split(d, g, big, om, wm, VX)["all"]
    assert big[1:].all() and (split["n"], split["mean"]) == (1, 0.0)
    cells = shiftfit.contact_table(d, np.ones_like(d), g, big, om, wm, VX)
    assert cells["all|0-0.54|free"]["mean"] == 0.0 and all(c.get("mean") in (None, 0.0) for c in cells.values())


def test_a_contact_face_is_read_against_the_same_particles_free_surface():
    lab, C = _pairs()
    other, own = shiftfit.contact(lab, VX)
    g = shiftfit.geometry(lab)
    m = g["mask"]
    om, wm = other[m], own[m].astype(np.float32)
    big = np.ones(len(C) + 1, bool)
    big[0] = False
    rng = np.random.default_rng(2)
    level = rng.normal(0, 0.3, len(big))[g["lab"]]  # each particle's own chemistry: it must drop out
    d = level + 0.01 * rng.standard_normal(m.sum()) + np.where(om <= shiftfit.CONTACT_UM, 0.2, 0.0)  # +0.2 eV on the faces that look at a neighbour
    a = np.ones(m.sum(), np.float32)
    split = shiftfit.surface_split(d, g, big, om, wm, VX)
    assert split["free"]["mean"] == pytest.approx(0.0, abs=0.005) and split["free"]["n"] == len(C)
    assert split["contact"]["mean"] == pytest.approx(0.2, abs=0.005) and split["contact"]["n"] == len(C) - 1
    assert 0.005 < split["all"]["mean"] < 0.1  # mixed, the surface mean moves with how much of it touches
    t = shiftfit.contact_table(d, a, g, big, om, wm, VX)
    near_far = ("<=0.6", "0.6-1.1", "1.1-1.7", "1.7-2.3", "2.3-3.4", "free")
    assert set(t) == {f"{z}|{dp}|{o}" for z in ("all", "side", "cap") for dp in ("0-0.54", "0.54-1.08") for o in near_far}
    assert t["all|0.54-1.08|<=0.6"] == {"n": 0}  # two voxels deep in its own particle, a voxel is two voxels from the other at least
    for dp, o in (("0-0.54", "<=0.6"), ("0-0.54", "0.6-1.1"), ("0.54-1.08", "0.6-1.1")):
        near = t[f"all|{dp}|{o}"]
        assert near["paired_minus_free"] == pytest.approx(0.2, abs=0.01) and near["paired_n"] == len(C) - 1 and near["a_rel_median"] == 1.0
    for dp in ("0-0.54", "0.54-1.08"):
        assert t[f"all|{dp}|1.7-2.3"]["paired_minus_free"] == pytest.approx(0.0, abs=0.01)  # past the contact: the particle's own surface again
        assert "paired_minus_free" not in t[f"all|{dp}|free"] and t[f"all|{dp}|free"]["mean"] == pytest.approx(0.0, abs=0.005)
    # A failed fit (NaN) is no voxel of the table.
    d2 = d.copy()
    d2[(om <= 0.6) & (wm < 0.54)] = np.nan
    assert shiftfit.contact_table(d2, a, g, big, om, wm, VX)["all|0-0.54|<=0.6"] == {"n": 0}


def test_the_particle_layer_is_held_where_valid_slices_reach_past_it():
    lab = np.zeros((32, 20, 20), np.int32)
    lab[10:21, 5:15, 5:15] = 1
    lab[9, 9, 9] = 2  # under 5 % of the peak: not the layer
    valid = np.ones(lab.shape, bool)
    assert planeair.layer(lab, valid) == {"slices": (10, 20), "margin": (10, 11), "peak": 0.25}
    valid[:12] = False  # the valid region starts inside the layer: it cuts particles laminography could use
    assert planeair.layer(lab, valid)["margin"] == (-2, 11)
    assert planeair.layer(np.zeros_like(lab), valid) is None and planeair.layer(lab, np.zeros(lab.shape, bool)) is None


def test_step_0_is_decided_wherever_the_margins_decide_it():
    # With an energy unmeasured the room is the measured energies' and more: a margin under that and the spare fails.
    assert planeair.held((4, 9), 1, 3, True) is True and planeair.held((3, 9), 1, 3, True) is False
    assert planeair.held((3, 9), 1, 3, False) is False and planeair.held((4, 9), 1, 3, False) is None
    assert planeair.held((2, 9), 0, 3, False) is False and planeair.held((3, 9), 0, 3, False) is None
    assert planeair.held(None, 1, 3, True) is None and planeair.held(None, 0, 3, False, disk=False) is False


def test_pores_and_their_walls_keep_their_um_on_finer_voxels():
    lab = np.zeros((48, 48, 48), np.int32)
    z, y, x = np.indices(lab.shape)
    lab[(z - 24) ** 2 + (y - 24) ** 2 + (x - 24) ** 2 <= 20**2] = 1
    g = shiftfit.geometry(lab)
    rho = np.ones(g["lab"].size, np.float32)
    hole = ((z - 24) ** 2 + (y - 24) ** 2 + (x - 24) ** 2 <= 4**2)[g["mask"]]
    shallow = (g["depth"] >= 1.5) & (g["depth"] < 3.0)  # 1.5 to 3 voxels deep: pore on 0.54 um voxels, surface on 0.27 um
    rho[hole | shallow] = 0.3
    big = np.array([False, True])
    p1, w1 = shiftfit.pores(rho, g, big)
    p2, w2 = shiftfit.pores(rho, g, big, 2.0)
    assert p1[shallow].all() and not p2[shallow].any() and p1[hole].all() and p2[hole].all()
    d = np.where(w2, -0.3, 0.0) + 0.0 * rho
    assert w2.sum() > (w1 & ~shallow & (g["depth"] > 8)).sum()  # the wall is 3 voxels thick, not 1.5
    assert shiftfit.wall_minus_body(d, rho, g, big, p2, w2, 2.0)["median"] == pytest.approx(-0.3)


def _poles(ph, value):
    """Per voxel of the phantom's particles: value(j, sign of cos) on the pole cones, 0 elsewhere."""
    lab, cos = ph.g["lab"], ph.g["cos"]
    pole = np.abs(cos) > shiftfit.POLE_COS
    return np.where(pole, value(lab, np.sign(cos)), 0.0).astype(np.float32)


def test_the_cones_split_a_pole_pattern_into_its_symmetric_and_antisymmetric_parts(ph):
    shallow = (ph.g["depth"] - 0.5) * VX < 0.4  # the first surface-depth bin only
    same = np.where(shallow, _poles(ph, lambda j, sg: -0.2 + 0 * sg), 0)  # both poles alike: dichroism, blur
    r = shiftfit.cap_depth(same, ph.g, ph.big, VX)
    assert r["0-0.4"]["n"] == 25 and r["0-0.4"]["symmetric"]["mean"] == pytest.approx(-0.2, abs=1e-6)
    assert abs(r["0-0.4"]["antisymmetric"]["mean"]) < 1e-6 and r["0-0.4"]["top_minus_eq"]["mean"] == pytest.approx(-0.2, abs=1e-6)
    assert abs(r["1.2-1.8"]["symmetric"]["mean"]) < 1e-6  # deeper: nothing
    opposite = np.where(shallow, _poles(ph, lambda j, sg: 0.2 * sg), 0)  # a z shift: opposite signs
    r = shiftfit.cap_depth(opposite, ph.g, ph.big, VX)
    assert r["0-0.4"]["antisymmetric"]["mean"] == pytest.approx(0.2, abs=1e-6) and abs(r["0-0.4"]["symmetric"]["mean"]) < 1e-6
    assert r["0-0.4"]["bottom_minus_eq"]["mean"] == pytest.approx(0.2, abs=1e-6) and r["0-0.4"]["top_minus_eq"]["mean"] == pytest.approx(-0.2, abs=1e-6)


def test_a_pattern_that_follows_each_particles_own_edge_shift_is_the_motion(ph):
    edge = shiftfit.edge_energies(E, TPL)
    assert list(np.flatnonzero(edge)) == [1, 2, 3, 4, 5]  # 8347-8351 eV
    rng = np.random.default_rng(7)
    e = rng.normal(0, 0.3, ph.n)  # each particle's z shift at the edge energies
    z = np.zeros((len(E), ph.n))
    z[edge] = e[None]
    z += 0.02 * rng.standard_normal(z.shape)
    ok = np.ones(z.shape, bool)
    follows = _poles(ph, lambda j, sg: 0.5 * e[j] * sg)
    r = shiftfit.motion_pattern(follows, ph.g, ph.big, VX, z, ok, edge)
    assert r["A_vs_edge_shift"]["n"] == 25 and r["A_vs_edge_shift"]["slope"] == pytest.approx(0.5, abs=0.03) and r["A_vs_edge_shift"]["r"] > 0.99
    own = _poles(ph, lambda j, sg: 0.2 * rng.standard_normal(ph.n)[j] * sg)
    r = shiftfit.motion_pattern(own, ph.g, ph.big, VX, z, ok, edge)
    assert abs(r["A_vs_edge_shift"]["r"]) < 0.5


def test_pore_walls_are_found_and_read_apart_from_the_density_slope(ph):
    lab, depth = ph.g["lab"], ph.g["depth"]
    z, y, x = (np.indices(SHAPE)[k][ph.g["mask"]] for k in range(3))
    c = ph.C[lab - 1]
    r = np.sqrt((z - c[:, 0]) ** 2 + (y - c[:, 1]) ** 2 + (x - c[:, 2]) ** 2)
    hollow = _planted(ph, k=10, seed=8)[lab]
    pore = hollow & (r <= 2.0)
    P = np.zeros(SHAPE, bool)
    P[ph.g["mask"]] = pore
    from scipy import ndimage

    wall = hollow & ~pore & (ndimage.distance_transform_edt(~P)[ph.g["mask"]] <= shiftfit.WALL_VOX)
    rho = np.where(pore, 0.3, np.where(wall, 0.7, 1.0)) + 0.05 * np.random.default_rng(9).standard_normal(lab.size)
    d = (np.where(wall, 0.3, 0.0) + 0.01 * np.random.default_rng(10).standard_normal(lab.size)).astype(np.float32)
    found_pore, found_wall = shiftfit.pores(rho, ph.g, ph.big)
    assert (found_pore == pore).all() and (found_wall == wall).all()
    w = shiftfit.wall_minus_body(d, rho, ph.g, ph.big, found_pore, found_wall)
    assert w["median"] == pytest.approx(0.3, abs=0.01) and w["particles"] == 10
    use = ph.big[lab] & (rho > 0.5) & (rho < 1.5)
    walls_in = shiftfit.density_slope(d, rho, use, lab, depth)["all"]
    walls_out = shiftfit.density_slope(d, rho, use & ~found_wall, lab, depth)["all"]
    assert walls_in["per10"] < -0.02 and abs(walls_out["per10"]) < 3 * walls_out["se"] + 1e-3


# ---------------------------------------------------------------- known answers


def test_the_v1_checks_pass_and_fail_as_the_kit_does():
    A = lambda a: {"antisymmetric": {"mean": a, "se": 0.01, "median": a}}  # noqa: E731
    capd = {"0-0.4": A(0.04), "0.4-0.8": A(-0.03), "0.8-1.2": {"n": 2}}
    ok = shiftfit.v1_checks(capd, {"A_vs_edge_shift": {"slope": 0.05, "se": 0.02}}, (0.015, 0.001, 50), raw_slope=3.5)
    assert ok == {"A_max": True, "A_slope": True, "density": True}  # density: over 3 SE but under 0.02 eV
    bad = shiftfit.v1_checks({**capd, "1.2-1.8": A(-0.06)}, {"A_vs_edge_shift": {"slope": 0.5, "se": 0.1}}, (0.03, 0.005, 50))
    assert bad == {"A_max": False, "A_slope": False, "density": False}
    assert shiftfit.v1_checks({}, {"A_vs_edge_shift": {"n": 3}}, None) == {"A_max": None, "A_slope": None, "density": None}
    # The core-shell's v1 map: 0.128 +- 0.019 is over 3 SE but under 5 % of the plain stack's 3.507: it passes, as in the kit.
    cs = {"A_vs_edge_shift": {"slope": 0.128, "se": 0.019}}
    assert shiftfit.v1_checks(capd, cs, None)["A_slope"] is False and shiftfit.v1_checks(capd, cs, None, raw_slope=3.507)["A_slope"]


def test_a_slope_within_its_noise_of_0_but_over_its_bound_is_not_a_pass():
    # The kit passed any slope under 3 SE: a map with few particles or much noise passed whatever its size.
    capd = {"0-0.4": {"antisymmetric": {"mean": 0.01, "se": 0.01, "median": 0.01}}}
    noisy = shiftfit.v1_checks(capd, {"A_vs_edge_shift": {"slope": 0.5, "se": 0.4}}, (0.06, 0.05, 12), raw_slope=3.5)
    assert noisy == {"A_max": True, "A_slope": None, "density": None}
    # With no plain stack's slope there is no size to be under: within the noise says nothing.
    assert shiftfit.v1_checks(capd, {"A_vs_edge_shift": {"slope": 0.05, "se": 0.02}}, None)["A_slope"] is None
    # Small ones pass however noisy, and a clear one over the bound fails.
    assert shiftfit.v1_checks(capd, {"A_vs_edge_shift": {"slope": 0.1, "se": 0.4}}, (0.01, 0.05, 12), raw_slope=3.5)["A_slope"]
    assert shiftfit.v1_checks(capd, None, (0.03, 0.005, 50))["density"] is False


def test_a_planted_per_particle_shift_is_measured_in_the_run_itself(ph):
    s = _drift(ph)
    s[:, :, 1] = 0.2 * np.random.default_rng(2).standard_normal(len(ph.C))[None] * (REF - np.arange(len(E)))[:, None] / REF
    _, S, ok, *_ = ph.measured(ph.stack(s))
    # A particle displaced by s is moved back by -s.
    assert ok[:, 1:].all()
    assert np.sqrt(np.mean((S[:, 1:] + s) ** 2)) < 0.03


def test_a_drift_dipole_goes_and_a_planted_top_bottom_gradient_stays(ph):
    flat_drift = ph.stack(_drift(ph))
    before = ph.bottom_minus_top(ph.fit(ph.zeroed(flat_drift)), ph.big)
    after = ph.bottom_minus_top(ph.fit(ph.corrected(flat_drift)), ph.big)
    assert abs(before) > 0.5 and abs(after) < 0.05
    # +-0.3 eV top to bottom in particles apart: kept by the alignment, without drift and with it.
    plant = _apart(ph)
    grad = lambda j, lz, r: 0.3 * np.clip(lz / R, -1, 1) if plant[j + 1] else np.zeros_like(r)  # noqa: E731
    truth = ph.bottom_minus_top(ph.fit(ph.zeroed(ph.stack(None, grad))), ph.big & plant)
    assert truth > 0.25
    for shifts, least in ((None, 0.9), (_drift(ph), 0.9)):
        d = ph.fit(ph.corrected(ph.stack(shifts, grad)))
        assert least < ph.bottom_minus_top(d, ph.big & plant) / truth < 1.15
        assert abs(ph.bottom_minus_top(d, ph.big & ~plant)) < 0.05


def test_a_particle_planted_at_plus_0_3_ev_reads_it_and_the_others_zero(ph):
    plant = _planted(ph, seed=4)
    V = ph.corrected(ph.stack(_drift(ph), lambda j, lz, r: np.full_like(r, 0.3) if plant[j + 1] else np.zeros_like(r)))
    lab = ph.g["lab"]
    interior = shiftfit.zone_fits(E, np.stack([v[ph.g["mask"]] for v in V]), lab, {"i": ph.g["depth"] >= 1.5}, T, ph.n)["i"]
    assert 0.25 < np.median(interior[plant]) < 0.33
    assert abs(np.median(interior[ph.big & ~plant])) < 0.03


def test_a_half_density_core_of_unchanged_chemistry_reads_zero_once_each_slices_air_is_zero(ph):
    # The rest of the layer at +0.5 eV: the slice's mean spectrum is not the tested particles'.
    rest = _planted(ph, k=12, seed=6)
    chem = lambda j, lz, r: np.full_like(r, 0.5) if rest[j + 1] else np.zeros_like(r)  # noqa: E731
    core = ~rest[1:]
    tested = (~rest)[ph.g["lab"]] & (ph.g["depth"] >= 0.4 * R)  # the half-density cores
    hollow, dense = ph.stack(None, chem, core), ph.stack(None, chem)
    raw = shiftfit.fitted(ph.fit(hollow))[tested]
    fixed = shiftfit.fitted(ph.fit(ph.zeroed(hollow)))[tested]
    change = (shiftfit.fitted(ph.fit(ph.zeroed(hollow))) - shiftfit.fitted(ph.fit(ph.zeroed(dense))))[tested]
    assert np.nanmedian(raw) < -0.08  # as reconstructed: looks reduced
    assert abs(np.nanmedian(fixed)) < 0.03 and abs(np.nanmedian(change)) < 0.02


def test_per_energy_follows_each_particle_but_takes_part_of_a_top_bottom_gradient(ph):
    """The trade-off of the two modes: a particle's own shift at each energy
    follows particles that move unlike their neighbours, which the
    neighbours' median line cannot (the particles' bottom - top spreads);
    but at the edge energies a real top/bottom chemistry gradient looks like
    a z shift, and its own shift takes about half of it."""
    own = ph.stack(_drift(ph, coherent=False))
    spread = {}
    for mode in ("per_energy", "line"):
        d = ph.fit(ph.corrected(own, mode))
        spread[mode] = shiftfit.every_dipole(d, ph.g, ph.big, {"all": ph.big})["all"]["sd"]
        assert abs(ph.bottom_minus_top(d, ph.big)) < 0.05
    assert spread["per_energy"] < 0.7 * spread["line"]
    plant = _apart(ph)
    grad = lambda j, lz, r: 0.3 * np.clip(lz / R, -1, 1) if plant[j + 1] else np.zeros_like(r)  # noqa: E731
    V = ph.stack(None, grad)
    truth = ph.bottom_minus_top(ph.fit(ph.zeroed(V)), ph.big & plant)
    # BL7C's method v1 keeps about half (real core-shell 57 % thin slab, 54 % thick; here 55 %): a documented limit,
    # its top/bottom differences are lower bounds.
    assert 0.5 <= ph.bottom_minus_top(ph.fit(ph.corrected(V, "per_energy")), ph.big & plant) / truth < 0.75


def test_a_composition_that_changes_with_depth_reads_no_shift_and_a_planted_rim_stays(ph):
    """BL7C 2026-12-22: in its thick core-shell sample the Ni step over the pre-edge falls 2.06 deep -> 0.77 at the
    surface, so a particle's image changes shape between the energies with no change of the edge. The per-particle
    shift takes the motion alone; a size of its own per energy would fit that change of shape and write it into the
    surface's dE, which is why chem.correct has none."""

    def make(r):  # step over pre-edge: 1 deep, 0.45 at the surface
        deep = 1 / (1 + np.exp(2.5 * (r - 0.65 * R)))
        return 1.25 - 0.25 * deep, 0.55 + 0.45 * deep

    drift_z = np.zeros((len(E), len(ph.C), 3))
    drift_z[..., 0] = np.linspace(0, 1, len(E))[:, None] * np.random.default_rng(5).normal(0, 0.6, len(ph.C))
    drift_z -= drift_z[REF]
    lab, depth = ph.lab[ph.g["mask"]], ndimage.distance_transform_edt(ph.lab > 0)[ph.g["mask"]]

    def rim_less_deep(V):
        d = ph.fit(V)
        assert np.isfinite(d).mean() > 0.99
        ok = np.isfinite(d)
        return np.array([np.median(d[ok & (depth <= 1.5) & (lab == j)]) - np.median(d[ok & (depth >= 4) & (lab == j)]) for j in range(1, ph.n)]), d

    V = ph.stack(drift_z, make=make)
    moved, d0 = rim_less_deep(ph.zeroed(V))
    one_edge, d1 = rim_less_deep(ph.corrected(V, "per_energy"))
    assert ph.bottom_minus_top(d0, ph.big) < -0.3 and moved.mean() > 0.1  # the motion alone draws a shell and a dipole
    assert abs(one_edge.mean()) < 0.02 and one_edge.std() < 0.08 and abs(ph.bottom_minus_top(d1, ph.big)) < 0.03
    rim, _ = rim_less_deep(ph.corrected(ph.stack(drift_z, dE=lambda j, lz, r: np.where(r > R - 2, 0.3, 0.0), make=make), "per_energy"))
    assert 0.27 < rim.mean() < 0.33


def test_the_method_v1_takes_out_a_planted_motion_and_leaves_the_others_alone(ph):
    """BL7C's known-answer test of per_energy (rules 1.8), as planted in the
    real core-shell run: some particles moved rigidly in z at each energy
    (1.2 voxel over the run, 0.3 voxel scatter, at most 1.8), the others not.
    The kit's pass criteria (V1_HOWTO.md, kat_align): motion removed by 90 %
    and more, each moved particle's bottom - top within 0.15 eV rms of its
    own, the others changed by under 0.03 eV."""
    moved = _planted(ph, k=8, seed=11)
    rng = np.random.default_rng(12)
    s = np.zeros((len(E), len(ph.C), 3))
    for i in range(len(E)):
        if i != REF:
            s[i, moved[1:], 0] = np.clip(1.2 * (i - REF) / (len(E) - 1) + rng.normal(0, 0.3, moved.sum()), -1.8, 1.8)
    plain = ph.fit(ph.zeroed(ph.stack()))
    V = ph.stack(s)
    before, after = ph.fit(ph.zeroed(V)), ph.fit(ph.corrected(V, "per_energy"))
    truth, rest = ph.bottom_minus_top(plain, ph.big & moved), ph.bottom_minus_top(plain, ph.big & ~moved)
    planted = ph.bottom_minus_top(before, ph.big & moved) - truth
    assert abs(planted) > 0.5
    assert 1 - (ph.bottom_minus_top(after, ph.big & moved) - truth) / planted >= 0.9
    one = [np.arange(len(moved)) == j for j in np.flatnonzero(ph.big & moved)]
    assert np.sqrt(np.mean([(ph.bottom_minus_top(after, w) - ph.bottom_minus_top(plain, w)) ** 2 for w in one])) <= 0.15
    assert abs(ph.bottom_minus_top(after, ph.big & ~moved) - rest) < 0.03


# ---------------------------------------------------------------- the ops


def test_the_params_are_checked():
    c = CorrectParams(series="s", table="t.h5")
    assert c.align == "none"  # no particle moved unless asked: every mode takes out part of a real difference
    assert (c.air_gap_vox, c.air_min_vox, c.max_shift_vox) == (None, None, None)  # v1's um at the stack's voxel
    with pytest.raises(ValidationError, match="median_px is odd"):
        CorrectParams(series="s", table="t.h5", median_px=4)
    # Only energy.stack's stack is corrected: no other file stands in for it.
    with pytest.raises(ValidationError, match="stack"):
        CorrectParams(series="s", table="t.h5", stack="other.h5")
    with pytest.raises(ValidationError, match="template_ev needs"):
        ShiftParams(series="s", table="t.h5", template_ev=[1.0, 2.0])
    with pytest.raises(ValidationError, match="4 energies"):
        ShiftParams(series="s", table="t.h5", template=[0.0, 1.0])
    assert ShiftParams(series="s", table="t.h5").edge_ev is None  # the template's rising edge
    with pytest.raises(ValidationError, match="edge_ev runs from a lower energy"):
        ShiftParams(series="s", table="t.h5", edge_ev=(8351.5, 8346.5))


def _table(project, box, voxel_um=0.54, series="s", fourth="", ncm=(True, True, True, True)):
    """A particles.table file of the stack: the model's ball, bead and speck
    labelled on the stack's voxels and flagged `ncm`. A `fourth` label too:
    "smear", the air against one side of the bead, or "half", the bead's."""
    r, _, _, _ = _model()
    z, y, x = np.indices(r.shape)
    rb = np.sqrt((z - 16) ** 2 + (y - 32) ** 2 + (x - 52) ** 2)
    speck = np.sqrt((z - 3) ** 2 + (y - 32) ** 2 + (x - 50) ** 2)
    lab = np.zeros(r.shape, np.int32)
    lab[r <= 11] = 1
    lab[rb <= 3] = 2
    lab[speck <= 3] = 3
    if fourth == "smear":
        side = lab[14:19, 29:36, 44:52]
        side[side == 0] = 4
    elif fourth == "half":
        lab[(rb <= 3) & (x < 52)] = 4
    lab = lab[tuple(slice(a, b) for a, b in box)]
    ok = np.array(ncm[: 3 + bool(fourth)])
    stack = project.work_dir / "artifacts/s_stack.h5"
    st = stack.stat()
    path = project.work_dir / f"artifacts/s_particle_table{'' if ok.all() else '_' + ''.join(str(int(k)) for k in ok)}{fourth and '_' + fourth}.h5"
    save_h5(path, {"series": series, "stack": [st.st_mtime_ns, st.st_size], "energies": EV, "voxel_um": voxel_um},
            labels=lab, ok=ok, field=np.ones(lab.shape, np.uint8))
    return str(path), lab


@pytest.mark.slow
def test_a_label_with_nothing_under_it_is_air_and_one_not_ncm_is_mapped_but_not_counted(stacked, run_job):  # noqa: F811
    """Where particles are few a segmentation labels the faint smear beside
    them too: its fit is noise, and a particle that touches it is free. A
    particle the table does not call NCM is one all the same."""
    project, box = stacked
    mu = _mu(np.array(EV), 8350.0)
    q = {"series": "s", "z_margin_um": 0.0, "template": ((mu - mu[0]) / (mu[-1] - mu[0])).tolist(), "big_um": 2.0, "corrected": False, "overwrite": True}
    grids, rows = ("dE", "contact", "other_um", "own_depth_um"), ("label", "inside", "mapped", "dE_rim", "dE_interior")

    def mapped(**kw):
        table, lab = _table(project, box, **kw)
        s = run_job(project, "chem.shift", {**q, "table": table})
        assert s.voxels + s.dropped_voxels + s.empty_voxels == (lab > 0).sum()
        with h5py.File(s.artifacts[0], "r") as f:
            return s, lab, {k: f[k][()] for k in (*grids, *rows)}

    one, lab, a = mapped()
    s, lab4, b = mapped(fourth="smear")
    air, bead = lab4 == 4, lab4 == 2
    assert air.sum() > 100 and np.array_equal(lab4[~air], lab[~air])
    # The smear would be a contact of the bead's, and part of the depth below its surface.
    assert shiftfit.contact(lab4, 0.54)[0][bead].min() <= shiftfit.CONTACT_UM < a["other_um"][bead].min()
    assert not np.array_equal(*(ndimage.distance_transform_edt(q > 0)[bead] for q in (lab4, lab)))
    assert np.isfinite(a["dE"][bead]).all() and all(np.array_equal(a[k], b[k], equal_nan=True) for k in grids)
    assert (s.particles, s.dropped_particles, s.big, s.voxels) == (one.particles, one.dropped_particles, one.big, one.voxels) == (1, 2, 1, bead.sum())
    assert (s.empty, s.empty_voxels, s.not_counted) == (1, air.sum(), 1) and (one.empty, one.empty_voxels, one.not_counted) == (0, 0, 0)
    assert all(json.dumps(getattr(s, k)) == json.dumps(getattr(one, k)) for k in ("every_dipole", "surface_ev", "contact_share", "contact"))
    assert (list(b["label"]), list(b["inside"]), list(b["mapped"])) == ([1, 2, 3, 4], [0, 1, 0, 1], [0, 1, 0, 0])
    assert all(np.array_equal(b[k][:3], a[k], equal_nan=True) and np.isnan(b[k][3]) for k in ("dE_rim", "dE_interior"))
    # The bead in two halves: the one the table does not call NCM is mapped as before, and counted by no check.
    s, lab4, b = mapped(fourth="half")
    assert (s.particles, s.big, s.not_counted) == (2, 2, 0) and (b["other_um"][lab4 == 2] <= shiftfit.CONTACT_UM).any()
    s, _, c = mapped(fourth="half", ncm=(True, True, True, False))
    assert (s.particles, s.big, s.not_counted, s.empty) == (2, 1, 1, 0) and list(c["mapped"]) == [0, 1, 0, 1]
    assert np.isfinite(c["dE"][lab4 == 4]).all() and all(np.array_equal(b[k], c[k], equal_nan=True) for k in (*grids, *rows))
    # No whole label is NCM: the map holds each with material under it, the checks none.
    s, lab4, c = mapped(fourth="smear", ncm=(True, False, True, False))
    assert (s.particles, s.big, s.not_counted, s.empty, s.empty_voxels) == (1, 0, 2, 1, (lab4 == 4).sum())
    assert list(c["mapped"]) == [0, 1, 0, 0] and np.array_equal(a["dE"], c["dE"], equal_nan=True)


@pytest.mark.slow
def test_the_stack_is_corrected_and_mapped_in_the_valid_region_alone(stacked, run_job, monkeypatch):  # noqa: F811
    project, box = stacked
    table, lab = _table(project, box)
    with pytest.raises(Refused, match="no corrected stack"):
        run_job(project, "chem.shift", {"series": "s", "table": table})
    with pytest.raises(Refused, match="no corrected stack"):
        run_job(project, "chem.fit", {**FIT, "corrected": True})
    r = run_job(project, "chem.correct", {"series": "s", "table": table, "z_margin_um": 0.0, "align": "per_energy"})
    # The ball and the speck reach the caps, where the slices' disks are narrower than the widest: cut. The bead is whole.
    assert (r.particles, r.inside, r.cut) == (3, 1, 2)
    assert r.ref_ev == 8350.0 and len(r.shift_rms_vox) == len(EV) and r.plane_air and r.air_step is not None
    assert r.align == "per_energy"
    assert sum(r.sources.values()) == 3
    stack, _ = stacked_of(project, "s")
    caps = valid_region(project, "s", stack, 0.54, 0.0, True)
    disks = valid_region(project, "s", stack, 0.54, 0.0, False)
    assert (caps <= disks).all() and disks.any((1, 2)).sum() > caps.any((1, 2)).sum()
    path = corrected_path(project, "s")
    with h5py.File(path, "r") as f:
        assert sorted(f["reconstructions"]) == sorted(f"{e:.2f}" for e in EV)
        assert f["reconstructions/8350.00"].shape == lab.shape and f["shift"].shape == (len(EV), 4, 3)
        assert not f["shift"][list(EV).index(8350.0)].any()  # the reference energy does not move
        assert (f["valid"][()].astype(bool) == caps).all()
    assert r.thin_air_slices == planeair.thin_slices(planeair.air_mask(lab, caps), lab, caps)
    assert (r.air_gap_vox, r.air_min_vox, r.max_shift_vox) == (4, 500, 4.0)  # BL7C v1's um on 0.54 um voxels
    # BL7C v2, step 0: the particle layer against the valid slices. The ball and the speck reach the caps, so the stack does not hold it.
    assert r.layer_slices == planeair.layer(lab, caps)["slices"] and r.layer_margin_slices == planeair.layer(lab, caps)["margin"]
    assert r.layer_shift_slices >= 0 and r.layer_held == (min(r.layer_margin_slices) >= r.layer_shift_slices + 3) and not r.layer_held
    # The run's own template needs a big particle whole in the valid region: the bead is 3 um.
    with pytest.raises(Refused, match="give a template"):
        run_job(project, "chem.shift", {"series": "s", "table": table, "z_margin_um": 0.0})
    mu = _mu(np.array(EV), 8350.0)
    tpl = ((mu - mu[0]) / (mu[-1] - mu[0])).tolist()
    shift = {"series": "s", "table": table, "z_margin_um": 0.0, "template": tpl, "big_um": 3.0}
    with pytest.raises(Refused, match="aligned on the valid region of z_margin_um 0, full_disk true: map it on the same"):
        run_job(project, "chem.shift", {**shift, "z_margin_um": 1.62})
    s = run_job(project, "chem.shift", shift)
    assert s.corrected and not s.own_template and (s.particles, s.dropped_particles, s.big) == (1, 2, 1)
    assert s.voxels == int((lab == 2).sum()) and s.voxels + s.dropped_voxels == int((lab > 0).sum())
    assert set(s.cap_depth) == {"0-0.4", "0.4-0.8", "0.8-1.2", "1.2-1.8", "1.8-2.6"} and s.edge_ev
    assert s.motion_pattern is not None and s.motion_pattern["A_vs_edge_shift"]["n"] <= 1  # chem.correct's shifts; one big particle
    assert s.pore_fraction is not None and 0 <= s.pore_fraction < 0.05
    assert s.v1_checks is None and s.raw_A_slope is None  # one beamline's pass rule, unasked; no plain-stack map yet
    judged = run_job(project, "chem.shift", {**shift, "bl7c_v1": True, "overwrite": True})
    assert set(judged.v1_checks) == {"A_max", "A_slope", "density"}
    # BL7C v2: the surface by what it faces. Three particles apart: whatever of the bead's surface is near another is its contact.
    other, own = shiftfit.contact(lab, 0.54)
    assert set(s.surface_ev) == {"all", "free", "contact"} and len(s.contact) == 36
    assert set(s.contact_share) == {"voxels", "outer", "surface", "particles_touching", "particles"}
    assert s.contact_share["particles"] == 1 and s.contact_share["particles_touching"] in (0.0, 1.0)  # the bead is the one mapped big particle
    assert all(v is None or len(v) == 3 for v in (s.density_slope_ev, s.density_slope_no_walls_ev, s.density_slope_bins_ev))
    with h5py.File(s.artifacts[0], "r") as f:
        dE = f["dE"][()]
        assert np.isnan(dE[lab != 2]).all() and np.isfinite(dE[lab == 2]).mean() > 0.9
        assert abs(np.nanmedian(dE[lab == 2])) < 0.3  # the bead's white line is the template's
        assert list(f["label"][()]) == [1, 2, 3] and list(f["inside"][()]) == [0, 1, 0]
        touch = f["contact"][()].astype(bool)
        assert touch.shape == lab.shape and not touch[lab != 2].any()  # only mapped voxels are ever grey
        assert (touch == ((lab == 2) & (other <= shiftfit.CONTACT_UM))).all()
        assert s.contact_share["voxels"] == pytest.approx(touch.sum() / (lab == 2).sum())
        assert np.array_equal(f["other_um"][()], other) and np.array_equal(f["own_depth_um"][()], own.astype(np.float32), equal_nan=True)
    # What the map is judged by, kept beside it for the figure: its fullest slice, its fullest row's xz plane, the columns' means less the contact voxels.
    assert s.views == s.artifacts[1] and Path(s.views).name == "s_chem_shift_views.h5"
    seen, (z, y) = load_h5(s.views)[1], s.views_at
    on = np.isfinite(dE)
    assert on[z].sum() == on.sum((1, 2)).max() > 0 and on[:, y].sum() == on.sum((0, 2)).max()
    assert np.array_equal(seen["slice"], dE[z], equal_nan=True) and np.array_equal(seen["xz"], dE[:, y], equal_nan=True)
    assert (seen["slice_contact"] == touch[z]).all() and (seen["xz_contact"] == touch[:, y]).all()
    free = np.where(touch, np.nan, dE)
    assert (np.isfinite(seen["above"]) == np.isfinite(free).any(0)).all()
    up = np.isfinite(seen["above"])
    assert np.allclose(seen["above"][up], np.nanmean(free[:, up], axis=0), atol=1e-6)
    raw = run_job(project, "chem.shift", {**shift, "corrected": False})
    assert not raw.corrected and [Path(a).name for a in raw.artifacts] == ["s_chem_shift_raw.h5", "s_chem_shift_raw_views.h5"]
    # The corrected map reads it (v1's 5 % rule): a newer one is a newer input.
    assert raw.artifacts[0] in dispatch.reads(REGISTRY["chem.shift"], ShiftParams(**shift), project)
    assert raw.motion_pattern is not None  # the plain stack's map against the same measured shifts
    # v1's 5 % rule reads the plain stack's A slope off that map by the corrected map's pattern: its particles,
    # edge energies and shifts, never the plain run's own (one bead here: no slope; plant one).
    seen = []
    again = lambda d: seen.append(d) or {"A_vs_edge_shift": {"slope": 1.25}}  # noqa: E731
    with h5py.File(raw.artifacts[0], "r+") as h:
        meta = json.loads(h.attrs["meta"])
        meta["motion_pattern"]["A_vs_edge_shift"]["slope"] = 3.5
        h.attrs["meta"] = json.dumps(meta)
    assert _raw_slope(project, "s", table, caps, lab > 0, None) is None and _raw_slope(project, "s", table, caps, lab > 0, again) == 1.25
    assert seen[0].shape == ((lab > 0).sum(),) and np.isfinite(seen[0]).all() and (np.abs(seen[0][(lab != 2)[lab > 0]]) == shiftfit.BOUND_EV).all()
    # A plain map of another valid region or another table maps other particles: no slope to hold the corrected one to.
    assert _raw_slope(project, "s", table, disks, lab > 0, again) is None
    with h5py.File(raw.artifacts[0], "r+") as h:
        meta["table"] = [meta["table"][0] + 1, meta["table"][1]]
        h.attrs["meta"] = json.dumps(meta)
    assert _raw_slope(project, "s", table, caps, lab > 0, again) is None
    # The density's air is the one chem.correct zeroed its stack on, along the layer as it took it; the plain stack's is BL7C v1's, and asks its own.
    assert r.layer_slope == planeair.FLAT
    lean, other, asked, step0, layer = (0.05, -0.03), (-0.04, 0.02), [], [], planeair.layer
    said = {"plane": lean, "per_slice": 0.2, "along": 0.1}
    monkeypatch.setattr(planeair, "slope", lambda *a: asked.append(a) or (lean if len(asked) == 1 else other, said))
    monkeypatch.setattr(planeair, "plane", lambda labels: lean)
    monkeypatch.setattr(planeair, "layer", lambda *a, slope: step0.append(slope) or layer(*a, slope=slope))
    lower = {"series": "s", "table": table, "z_margin_um": 0.0, "air_gap_vox": 6, "air_min_vox": 300, "overwrite": True}
    c = run_job(project, "chem.correct", lower)
    assert (c.layer_slope, c.layer_air) == (lean, said) and c.thin_air_slices == planeair.thin_slices(planeair.air_mask(lab, caps, 6), lab, caps, 300, lean)
    assert step0 == [lean]  # the layer in the full disk's slices too
    with h5py.File(path, "r") as f, h5py.File(stacked_of(project, "s")[1], "r") as g:
        (labels, first, air, least), = asked  # the lowest energy as the stack holds it, and the air the levels are taken in
        assert np.array_equal(labels, lab) and np.array_equal(first, g[f"reconstructions/{EV[0]:.2f}"][()]) and np.array_equal(air, planeair.air_mask(lab, caps, 6)) and least == 300
        assert f["plane_air"].shape == (len(EV), planeair.heights(lab.shape, lean)) and planeair.heights(lab.shape, lean) > len(lab)
        a, b = f["reconstructions/8350.00"][()], g["reconstructions/8350.00"][()]
        assert np.allclose(a + planeair.spread(f["plane_air"][EV.index(8350.0)], lab.shape, lean), b, atol=1e-6)  # the reference energy, not moved
    used, zeroed = [], planeair.zeroed
    monkeypatch.setattr(planeair, "zeroed", lambda v, air, least, slope: used.append((air, least, slope)) or zeroed(v, air, least, slope))
    run_job(project, "chem.shift", {**shift, "overwrite": True})
    run_job(project, "chem.shift", {**shift, "corrected": False, "overwrite": True})
    monkeypatch.undo()
    assert [(np.array_equal(a, planeair.air_mask(lab, caps, g)), k, s) for (a, k, s), g in zip(used, (6, 4))] == [(True, 300, lean), (True, 500, other)]
    # A stack whose air was left as it is says nothing of its layer.
    c = run_job(project, "chem.correct", {**lower, "plane_air": False})
    assert (c.plane_air, c.layer_slope, c.layer_air, c.thin_air_slices, c.layer_slices) == (False, planeair.FLAT, None, None, r.layer_slices)
    run_job(project, "chem.correct", lower)
    f = run_job(project, "chem.fit", {**FIT, "corrected": True})
    assert Path(f.artifacts[0]).name == "s_chem_fit_wl_quad5_cor.h5" and fit_holds(project, Path(f.artifacts[0]))
    # A fit of the corrected stack is not chem.texture's base: that is the plain stack's.
    with pytest.raises(Refused, match="series s has fits of chem.correct's stack only: the texture builds on one of energy.stack's"):
        texture._base_fit(project, "s")
    # Another table than the one it moved: it maps on that one.
    other = shutil.copy(table, project.work_dir / "artifacts/other_table.h5")
    with pytest.raises(Refused, match="moved the particles of another table than other_table.h5"):
        run_job(project, "chem.shift", {**shift, "table": str(other), "overwrite": True})
    # The table made again: the corrected stack moved the particles of the one before, for every reader.
    _table(project, box)
    with pytest.raises(Refused, match="is of an earlier particle table s_particle_table.h5"):
        run_job(project, "chem.shift", {**shift, "overwrite": True})
    with pytest.raises(Refused, match="is of an earlier particle table s_particle_table.h5"):
        run_job(project, "chem.fit", {**FIT, "corrected": True, "overwrite": True})
    assert not fit_holds(project, Path(f.artifacts[0]))
    # Another stack: the corrected one is of an earlier stack, and so is the plain map, of this table.
    with h5py.File(raw.artifacts[0], "r+") as h:
        meta["table"] = list(_stamp(Path(table)))
        h.attrs["meta"] = json.dumps(meta)
    assert _raw_slope(project, "s", table, caps, lab > 0, again) == 1.25
    run_job(project, "energy.stack", {"series": "s", "overwrite": True})
    assert _raw_slope(project, "s", table, caps, lab > 0, again) is None
    with pytest.raises(Refused, match="of an earlier stack"):
        run_job(project, "chem.shift", {**shift, "overwrite": True})
    assert not fit_holds(project, Path(f.artifacts[0]))


@pytest.mark.slow
def test_a_shift_not_measured_is_unknown_not_zero(stacked, run_job):  # noqa: F811
    # No match held at an energy, or none was tried: its shift, and the room the layer needs, are unknown, not 0.
    project, box = stacked
    table, _ = _table(project, box)
    for more in ({"align": "none"}, {"fit_min": 0.9999}):
        r = run_job(project, "chem.correct", {"series": "s", "table": table, "z_margin_um": 0.0, "overwrite": True, **more})
        ref = None if r.ref_ev is None else r.energies_ev.index(r.ref_ev)
        assert all(m is None for i, m in enumerate(r.shift_median_vox) if i != ref) and None in r.shift_rms_vox, more
        # The full disk cuts this layer (margins under 0): it fails whatever the room is.
        assert min(r.layer_margin_slices) < 3 and (r.layer_shift_slices, r.layer_held) == (None, False), more


@pytest.mark.slow
def test_the_layer_is_held_with_3_slices_to_spare_in_the_full_disk_whatever_the_z_margin(stacked, run_job, monkeypatch):  # noqa: F811
    # BL7C v2 step 0: layer + z shift + 3 slices inside the full disk. The z margin cuts the stack's own ends, not the
    # disk's: where the disk ends inside the stack it gave none of the 3.
    project, box = stacked
    stack, path = stacked_of(project, "s")
    disk = np.flatnonzero(valid_region(project, "s", stack, 0.54, 0.0, True).any((1, 2)))
    z, y, x = np.indices(tuple(b - a for a, b in box))
    lab = (np.sqrt((z - disk[0] - 5) ** 2 + (y - 32) ** 2 + (x - 32) ** 2) <= 3).astype(np.int32)
    st = path.stat()
    table = project.work_dir / "artifacts/bead_table.h5"
    save_h5(table, {"series": "s", "stack": [st.st_mtime_ns, st.st_size], "energies": EV, "voxel_um": 0.54},
            labels=lab, ok=np.ones(1, bool), field=np.ones(lab.shape, np.uint8))
    for zm in (0.0, 1.62):
        r = run_job(project, "chem.correct", {"series": "s", "table": str(table), "z_margin_um": zm, "align": "per_energy", "overwrite": True})
        assert r.inside == 1 and r.layer_margin_slices[0] == 3 and r.layer_shift_slices <= 1, zm
        assert r.layer_held is False, zm
    # The first energy's match failing for every particle leaves the room unknown, but no less than the others' (1):
    # the 3 slices still fall short.
    good, calls = drift.good, []
    monkeypatch.setattr(drift, "good", lambda m, fit_min=drift.FIT_MIN: good(m, fit_min) & (calls.append(1) or len(calls) > 1))
    r = run_job(project, "chem.correct", {"series": "s", "table": str(table), "align": "per_energy", "overwrite": True})
    assert r.shift_median_vox[0] is None and max(abs(m[0]) for m in r.shift_median_vox if m) > 0
    assert (r.layer_margin_slices[0], r.layer_shift_slices, r.layer_held) == (3, None, False)


@pytest.mark.slow
def test_a_stack_with_no_slice_in_the_full_disk_does_not_hold_the_layer(stacked, run_job, monkeypatch):  # noqa: F811
    # A detector too short for its tilt: no slice's disk is the widest, and step 0 asks the layer inside the full disk.
    project, box = stacked
    table, _ = _table(project, box)
    seen = correct._seen
    monkeypatch.setattr(correct, "_seen", lambda *a: (*seen(*a)[:-1], np.minimum(seen(*a)[-1], seen(*a)[-2] - 1)))
    r = run_job(project, "chem.correct", {"series": "s", "table": table, "z_margin_um": 0.0, "full_disk": False, "align": "per_energy"})
    assert (r.layer_margin_slices, r.layer_held) == (None, False) and r.layer_shift_slices is not None


@pytest.mark.slow
def test_step_0_reads_the_layer_along_the_particles_plane_whatever_the_air_takes(stacked, run_job, monkeypatch):  # noqa: F811
    # A leaning layer read by its slices loses its corners under 5 % of the peak (test_levels_along_a_leaning_layer_come_off_and_go_back),
    # and its margins grow past the 3 slices to spare: step 0 takes the particles' plane, taken by the air or not.
    project, box = stacked
    table, lab = _table(project, box)
    lean, step0, layer = (0.148, 0.0), [], planeair.layer
    monkeypatch.setattr(planeair, "plane", lambda labels: lean)
    monkeypatch.setattr(planeair, "layer", lambda *a, slope: step0.append(slope) or layer(*a, slope=slope))
    base = {"series": "s", "table": table, "z_margin_um": 0.0, "overwrite": True}
    runs, said = {}, {"plane": lean, "per_slice": 0.2, "along": 0.1}
    for name, took, more in (("taken", lean, {}), ("refused", planeair.FLAT, {}), ("not asked", lean, {"plane_air": False})):
        monkeypatch.setattr(planeair, "slope", lambda *a, took=took: (took, said))
        runs[name] = run_job(project, "chem.correct", {**base, **more})
    assert [r.layer_slope for r in runs.values()] == [lean, planeair.FLAT, planeair.FLAT] and step0 == [lean] * 3
    along = layer(lab, valid_region(project, "s", stacked_of(project, "s")[0], 0.54, 0.0, True), slope=lean)
    assert all((r.layer_slices, r.layer_margin_slices) == (along["slices"], along["margin"]) for r in runs.values())


@pytest.mark.slow
def test_step_0_reads_no_label_with_nothing_under_it(stacked, run_job, monkeypatch):  # noqa: F811
    # Faint smear labelled beside the layer is air, as chem.shift reads it: a plane through particles few enough to lean by chance takes it in.
    project, box = stacked
    table, _ = _table(project, box, fourth="smear")
    seen, planes, firsts = [], [], []
    layer, plane, filled = planeair.layer, planeair.plane, correct._filled
    monkeypatch.setattr(planeair, "layer", lambda labels, *a, **k: seen.append(np.unique(labels).tolist()) or layer(labels, *a, **k))
    monkeypatch.setattr(planeair, "plane", lambda labels: planes.append(np.unique(labels).tolist()) or plane(labels))
    leans = []
    monkeypatch.setattr(correct, "_filled", lambda lab, first, air, least, lean, ncm: firsts.append(first.copy()) or leans.append(lean) or filled(lab, first, air, least, lean, ncm))
    run_job(project, "chem.correct", {"series": "s", "table": table, "z_margin_um": 0.0})
    assert seen == [[0, 1, 2, 3]] and planes[-1] == [0, 1, 2, 3]
    # The first energy as chem.shift reads it: moved back, as the corrected stack holds it.
    with h5py.File(corrected_path(project, "s"), "r") as f:
        assert np.array_equal(firsts[0], f[f"reconstructions/{f['energies'][0]:.2f}"][()])
    # Along the slope chem.shift lays the air on: the one taken where the air was zeroed; where it was left, what the air takes itself.
    run_job(project, "chem.correct", {"series": "s", "table": table, "z_margin_um": 0.0, "plane_air": False, "overwrite": True})
    assert leans == [planeair.FLAT, None]


@pytest.mark.slow
def test_a_corrected_stack_of_another_series_is_not_read_as_this_ones(stacked, run_job):  # noqa: F811
    project, box = stacked
    table, _ = _table(project, box)
    run_job(project, "chem.correct", {"series": "s", "table": table, "z_margin_um": 0.0})
    path = corrected_path(project, "s")
    with h5py.File(path, "r+") as f:
        f.attrs["meta"] = json.dumps(json.loads(f.attrs["meta"]) | {"series": "t"})
    said = f"{path} is not chem.correct's file of series s: move it away, then make it again"
    with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
        corrected(project, "s")


@pytest.mark.slow
def test_a_plain_map_that_is_not_chem_shifts_is_refused_at_submit(stacked, run_job):  # noqa: F811
    project, box = stacked
    table, _ = _table(project, box)
    run_job(project, "chem.correct", {"series": "s", "table": table, "z_margin_um": 0.0})
    raw = correct.shift_path(project, "s", False)
    save_h5(raw, {"series": "t"}, dE=np.zeros(1))
    said = f"{raw} is not chem.shift's file of series s: move it away, then make it again"
    with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
        dispatch.validate(REGISTRY["chem.shift"], {"series": "s", "table": table, "corrected": True, "z_margin_um": 0.0}, project)


@pytest.mark.slow
def test_a_planted_shift_of_one_energy_is_moved_back(stacked, run_job):  # noqa: F811
    # The whole stack of one energy 1 voxel down in z: chem.correct measures it on every particle
    # and writes that energy as it writes the unshifted stack's.
    project, box = stacked
    table, lab = _table(project, box)
    params = {"series": "s", "table": table, "z_margin_um": 0.0, "align": "per_energy"}
    run_job(project, "chem.correct", params)
    path = corrected_path(project, "s")
    k = f"{EV[-1]:.2f}"
    with h5py.File(path, "r") as f:
        want = f[f"reconstructions/{k}"][()]
    stack = project.work_dir / "artifacts/s_stack.h5"
    with h5py.File(stack, "r+") as f:
        v = f[f"reconstructions/{k}"]
        plain = v[()]
        v[...] = ndimage.shift(plain, (1.0, 0.0, 0.0), order=1, mode="nearest")
    table, _ = _table(project, box)
    r = run_job(project, "chem.correct", {**params, "table": table, "overwrite": True})
    with h5py.File(path, "r") as f:
        got, S, ok = f[f"reconstructions/{k}"][()], f["measured"][()], f["measured_ok"][()].astype(bool)
    i = list(EV).index(EV[-1])
    assert ok[i, 2] and S[i, 2] == pytest.approx([-1.0, 0.0, 0.0], abs=0.1)  # the bead, whole in the valid region
    near = ndimage.binary_dilation(lab == 2, iterations=2)
    moved = ndimage.shift(want, (1.0, 0.0, 0.0), order=1, mode="nearest")
    off, back = np.sqrt(((moved - want)[near] ** 2).mean()), np.sqrt(((got - want)[near] ** 2).mean())
    assert back < 0.2 * off
    assert r.inside == 1
    # Unless asked, no particle moves: the energy stays where it was planted.
    del params["align"]
    r = run_job(project, "chem.correct", {**params, "table": table, "overwrite": True})
    with h5py.File(path, "r") as f:
        kept = f[f"reconstructions/{k}"][()]
    assert r.ref_ev is None and np.sqrt(((kept - moved)[near] ** 2).mean()) < 0.2 * off


@pytest.mark.slow
def test_a_submit_checks_the_tables_labels_without_reading_them(stacked):  # noqa: F811
    # 800 MB of labels, none of it written: a submit that read them would hold it all.
    project, box = stacked
    table, _ = _table(project, box)
    with h5py.File(table, "r+") as f:
        del f["labels"]
        f.create_dataset("labels", (200, 1024, 1024), "i4", chunks=(1, 1024, 1024))
    for name, params in (("chem.correct", {}), ("chem.shift", {"corrected": False})):
        tracemalloc.start()
        with pytest.raises(Refused, match=r"labels are \(200, 1024, 1024\), the stack"):
            dispatch.validate(REGISTRY[name], {"series": "s", "table": table, **params}, project)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 50e6, name


@pytest.mark.slow
def test_a_table_of_another_series_or_stack_is_refused(stacked, run_job):  # noqa: F811
    project, box = stacked
    table, _ = _table(project, box, series="t")
    with pytest.raises(Refused, match="a table of series t, not s"):
        run_job(project, "chem.correct", {"series": "s", "table": table})
    with pytest.raises(Refused, match="ref_ev 8351 is none of the stack's energies"):
        run_job(project, "chem.correct", {"series": "s", "table": _table(project, box)[0], "ref_ev": 8351.0})
