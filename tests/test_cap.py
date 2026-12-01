import numpy as np
import pytest

from lamino_pal.ops import cap

VX = 0.27  # um


def _balls(shape=(34, 100, 132), r=13.5, extra=()):
    """Twelve balls of radius `r` voxels on a grid, apart: their labels."""
    z, y, x = np.indices(shape)
    lab = np.zeros(shape, np.int32)
    n = 0
    for cy in (18, 50, 82):
        for cx in (18, 50, 82, 114):
            n += 1
            lab[(z - 17) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= r * r] = n
    for c in extra:
        n += 1
        lab[(z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2 <= c[3] ** 2] = n
    return lab


def test_the_cap_goes_and_the_shell_and_the_particle_means_stay():
    lab = _balls()
    g = cap.geometry(lab, VX)
    assert g["labels"].size == 12 and not g["touch"].any()
    rng = np.random.default_rng(0)
    means = rng.normal(8350, 0.5, 12)
    shell = 0.2 * np.exp(-g["D"] / 0.6)  # isotropic: a real core-shell, kept
    caps = -0.3 * np.exp(-g["D"] / 0.8) * np.clip(np.abs(g["cos"]) - 0.5, 0, None) / 0.5  # on +-z only
    val = (means[g["L"]] + shell + caps + 0.02 * rng.standard_normal(g["L"].size)).astype(np.float32)
    top, bottom = cap.pole_equator(val, g, ~g["touch"])
    assert top < -0.1 and bottom < -0.1
    out = cap.correct(val, g, cap.fit(val, g))
    top, bottom = cap.pole_equator(out, g, ~g["touch"])
    assert abs(top) < 0.03 and abs(bottom) < 0.03
    # the depth profile over all directions stays (the shell, and the cap's own mean over directions, which no
    # direction term can tell from a shell)
    surf, deep = g["D"] < 0.4, g["D"] > 2.5
    assert out[surf].mean() - out[deep].mean() == pytest.approx(val[surf].mean() - val[deep].mean(), abs=0.01)
    assert out[surf].mean() - out[deep].mean() > 0.05  # the shell is there
    pm = lambda v: np.bincount(g["L"], v) / np.bincount(g["L"])  # noqa: E731
    assert np.abs(pm(out) - pm(val)).max() < 0.01


def test_a_uniform_map_is_left_as_it_is():
    lab = _balls()
    g = cap.geometry(lab, VX)
    val = np.full(g["L"].size, 8350.0, np.float32)
    assert np.allclose(cap.correct(val, g, cap.fit(val, g)), 8350.0, atol=1e-4)


def test_too_few_voxels_leave_a_cell_unfitted():
    lab = _balls(r=4.0)  # 2.2 um: a few hundred voxels a particle, one of them
    lab[lab > 1] = 0
    g = cap.geometry(lab, VX)
    f = cap.fit(np.random.default_rng(1).normal(0, 1, g["L"].size), g)
    assert not f.any()


def test_touching_balls_are_split_into_particles():
    shape = (40, 40, 70)
    z, y, x = np.indices(shape)
    m = ((z - 20) ** 2 + (y - 20) ** 2 + (x - 20) ** 2 <= 144) | ((z - 20) ** 2 + (y - 20) ** 2 + (x - 42) ** 2 <= 144)
    lab = cap.particles(m, VX)
    assert lab.max() == 2
    assert lab[20, 20, 20] != lab[20, 20, 42] and (lab > 0).sum() == m.sum()
