from dataclasses import replace

import h5py
import numpy as np
import pytest
from test_chem import EV, FIT, SHAPE, _mu
from test_energy import _blob, _decided, _final, _frames, run

from lamino_pal import Refused
from lamino_pal.artifacts import load_h5, save_h5
from lamino_pal.ops import texture as T

MIDDLE, RADIUS = (16, 32, 32), 13


def _ball():
    z, y, x = np.indices(SHAPE)
    r = np.sqrt((z - MIDDLE[0]) ** 2 + (y - MIDDLE[1]) ** 2 + (x - MIDDLE[2]) ** 2)
    return 1 / (1 + np.exp(2 * (r - RADIUS)))


@pytest.fixture(params=["lamino", "tomo"])
def fitted(project, run_job, request):
    """Series s at EV of one ball, its white line at 8350 eV throughout,
    registered, stacked and fitted, in a project of either kind."""
    kind = request.param
    run(project, "project.workflow", kind=kind, xanes=True)
    tags = [f"e{i}" for i in range(len(EV))]
    for t in tags:
        _frames(project, t, np.stack([_blob((24, 20))] * 4))
    run(project, "scan.assign_group", tags=tags, group="g")
    run(project, "energy.series", tags=tags, series="s", energies_ev=EV)
    run(project, "energy.reference", ref_ev=8350.0)
    if kind == "tomo":
        project.commit(lambda f: setattr(f.group[0], "center_px", 54.5))
    else:
        _decided(project)
    for i, (t, e) in enumerate(zip(tags, EV)):
        noise = 0.01 * np.random.default_rng(i).standard_normal(SHAPE)
        out = _final(project, t, (_ball() * _mu(e, 8350.0) + noise).astype("f4"))
        if kind == "tomo":
            with h5py.File(out, "r+") as f:
                del f["lamino_pal/provenance"].attrs["tilt_deg"]
                f["lamino_pal/provenance"].attrs["kind"] = "tomo"
    run_job(project, "energy.register", {"series": "s", "residual_limit_vox": 5.0})
    run_job(project, "energy.stack", {"series": "s"})
    run_job(project, "chem.fit", FIT)
    return project


def _one(s):
    """`s`'s particles as chem.particles holds them, of no volume."""
    lab, center, radius = T.segment(s)
    meta = T.ParticlesResult(
        series="s", reference="r", volume=(0, 0), bin=2, z=(0, len(s)), floor=0.0, particles=len(radius),
        radius_vox=(0, 0, 0), artifacts=[],
    )
    return T._Parts(meta, None, lab, center, radius, len(s), None, None)


def test_touching_balls_part_at_their_neck_each_about_its_deepest_voxel():
    z, y, x = np.indices((24, 40, 64))
    d = [np.sqrt((z - 12) ** 2 + (y - 20) ** 2 + (x - c) ** 2) for c in (20, 41)]
    s = ((d[0] < 11) | (d[1] < 11)).astype("f4")
    lab, center, radius = T.segment(s)
    assert len(radius) == 2 and (lab[s == 0] == 0).all() and (lab[s > 0] > 0).all()
    order = np.argsort(center[:, 2])
    np.testing.assert_allclose(center[order], [(12, 20, 20), (12, 20, 41)], atol=1)
    np.testing.assert_allclose(radius, 11, atol=1)
    assert lab[12, 20, 12] == order[0] + 1 and lab[12, 20, 50] == order[1] + 1
    assert (lab[:, :, :29][s[:, :, :29] > 0] == order[0] + 1).all()


def test_the_components_frames_are_the_dichroism_of_the_direction_along_the_radius():
    z, y, x = np.indices((24, 40, 40))
    s = (np.sqrt((z - 12) ** 2 + (y - 20) ** 2 + (x - 20) ** 2) < 10).astype("f4") * 2
    parts = _one(s)
    (c,), (rad,) = parts.center, parts.radius
    A, B, D = T.components(s, parts, np.array([[1.0, 2.0, 3.0, 4.0]]))

    def line(at, theta):
        return A[at] - np.cos(2 * theta) * B[at] - np.sin(2 * theta) * D[at]

    def strength(q):
        # The line through the first two nodes below the first, not below 0.
        return np.interp(q, [0, *T.NODES], [max(0.0, 1 - T.NODES[0] / (T.NODES[1] - T.NODES[0])), 1, 2, 3, 4])

    for off in ((0, 0, 5), (0, 4, 0), (3, 0, 0), (2, -3, 4), (0, 6, 6)):
        at = tuple(int(c[i]) + off[i] for i in range(3))
        g = np.array(at) - c
        n = np.linalg.norm(g)
        for theta in (0.0, 0.7, 2.1):
            along = (np.cos(theta) * g[2] + np.sin(theta) * g[1]) / n
            np.testing.assert_allclose(line(at, theta), 2 * strength(n / rad) * (1 / 6 - along**2 / 2), rtol=1e-5, atol=1e-7)
    middle = tuple(int(v) for v in c)
    assert (A[middle], B[middle], D[middle]) == (0, 0, 0)  # no direction there
    assert not A[s == 0].any()


@pytest.mark.gpu
def test_in_parallel_beam_a_slices_lines_fall_on_its_own_row_at_every_angle():
    z, y, x = np.indices((24, 40, 40))
    s = (np.sqrt((z - 9) ** 2 + (y - 14) ** 2 + (x - 25) ** 2) < 6).astype("f4")
    parts = replace(_one(s), column=19.5)
    theta = np.array([0.0, 60.0, 135.0, 270.0])
    tomo = T._Lines(parts, 24, s[None]).frames(0, theta)
    tilted = T._Lines(replace(parts, tilt=20.0), 24, s[None]).frames(0, theta)
    for f in tomo:  # each row holds its slice, whatever the angle
        np.testing.assert_allclose(f.sum(1), s.sum((1, 2)), rtol=2e-2, atol=0.5)
    assert np.abs(tilted.sum(2) - s.sum((1, 2))).max() > 5


def test_the_contrast_is_the_white_line_at_the_equator_less_that_at_mid_latitude_per_layer(tmp_path):
    z, y, x = np.indices((40, 48, 48))
    s = (np.sqrt((z - 20) ** 2 + (y - 24) ** 2 + (x - 24) ** 2) < 18).astype("f4")
    parts = _one(s)
    code = T.zones(parts)
    g = np.stack([z, y, x]) - parts.center[0][:, None, None, None]
    n = np.maximum(np.sqrt((g**2).sum(0)), 1e-6)
    q, nz2 = n / parts.radius[0], (g[0] / n) ** 2
    np.testing.assert_array_equal(code[(q > 0.6) & (q < 0.75) & (nz2 < 0.1) & (s > 0)], 3)
    np.testing.assert_array_equal(code[(q > 0.6) & (q < 0.75) & (nz2 > 0.35) & (nz2 < 0.55)], 4)
    assert not code[(nz2 > 0.65) | (q < 0.25) | (s == 0)].any()
    # A white line 0.4 eV higher at the equator of the second layer, 0.2 lower in the third's.
    wl = 8350 + np.where(nz2 < T.EQUATOR, np.select([code == 3, code == 5], [0.4, -0.2], 0.0), 0.0)
    box = ((2, 38), (1, 47), (0, 48))
    sl = tuple(slice(a, b) for a, b in box)
    mask = (s > 0)[sl]
    with h5py.File(tmp_path / "fit.h5", "w") as f:
        f["peak_energies"] = np.where(mask, wl[sl], np.nan)
        f["mask"] = mask.astype("u1")
    con, count = T.contrast(parts, tmp_path / "fit.h5", box)
    np.testing.assert_allclose(con, [[0, 0.4, -0.2, 0]], atol=1e-9)
    assert count.shape == (1, 4, 2) and (count[0, :3] >= T.VOXELS).all()
    assert count[0, 1].tolist() == [(code[sl] == 3).sum(), (code[sl] == 4).sum()]
    with pytest.raises(Refused, match="holds slices 2-50; the particles were found in 0-40"):
        T.contrast(parts, tmp_path / "fit.h5", ((2, 50), *box[1:]))


def test_a_layers_strength_is_where_the_line_through_its_runs_contrasts_crosses_zero():
    S = np.array([0.0, 0.5, 1.0])[:, None, None] * np.ones((3, 5, 2))
    C = np.empty((3, 5, 2))
    C[:, 0] = (0.3 - 0.4 * S[:, 0])  # crosses at 0.75
    C[:, 1] = (0.3 - 0.01 * S[:, 1])  # hardly falls
    C[:, 2] = (0.3 - 0.4 * S[:, 2]) + np.array([0.2, -0.4, 0.2])[:, None]  # off the line
    C[:, 3] = (2.0 - 0.4 * S[:, 3])  # crosses past the most
    C[:, 4] = (-0.1 - 0.4 * S[:, 4])  # overdone at 0 already
    ok = np.ones((5, 2), bool)
    ok[0, 1] = False
    new, own, slope, res = T.null(S, C, ok)
    assert own.tolist() == [[True, False], [False, False], [False, False], [True, True], [True, True]]
    np.testing.assert_allclose(new[own], [0.75, T.MOST, T.MOST, 0, 0])
    assert np.isnan(new[~own]).all()
    np.testing.assert_allclose(slope[[0, 3, 4]], -0.4)
    np.testing.assert_allclose(res[[0, 1, 3, 4]], 0, atol=1e-12)


def test_an_unmeasured_layer_moves_as_the_measured_of_its_size_class_did():
    radius = np.array([5.0] * 8 + [20.0] * 3)
    ok = np.array([[True]] * 6 + [[False]] * 2 + [[True], [True], [False]])
    last = np.full((11, 1), 0.5)
    new = np.where(ok, np.array([[0.25]] * 8 + [[1.0]] * 3), np.nan)
    out = T.spread(new, ok, last, radius, np.array([8.0]))
    # Six measured small ones halved theirs; the large class measures two, so every measured one's median.
    np.testing.assert_allclose(out[:, 0], [0.25] * 6 + [0.25] * 2 + [1.0, 1.0, 0.25])
    none = T.spread(np.full((11, 1), np.nan), np.zeros((11, 1), bool), last, radius, np.array([8.0]))
    np.testing.assert_array_equal(none, last)


def test_the_particles_are_those_of_the_references_volume_as_it_stands(fitted, run_job):
    p = fitted
    r = run_job(p, "chem.particles", {"series": "s"})
    assert (r.reference, r.bin, r.z, r.particles) == ("e9", 2, (0, SHAPE[0]), 1)
    assert r.artifacts == [str(p.work_dir / "artifacts/s_particles.h5")]
    assert r.radius_vox[1] == pytest.approx(RADIUS, abs=1.5)
    parts = T._parts(p, "s")
    np.testing.assert_allclose(parts.center, [MIDDLE], atol=1)
    np.testing.assert_array_equal(parts.labels > 0, parts.density() > 0)
    with pytest.raises(Refused, match="z: 4-40 is not slices of the volume's 32"):
        run_job(p, "chem.particles", {"series": "s", "z": (4, 40), "overwrite": True})
    with pytest.raises(Refused, match="no series t"):
        run_job(p, "chem.particles", {"series": "t"})
    with pytest.raises(Refused, match="names no center: its lines cannot be drawn"):
        T._Lines(parts, 40, parts.density()[None])
    _final(p, "e9", _ball().astype("f4"))
    with pytest.raises(Refused, match="series s's particles are of another reference volume: find them again"):
        T._parts(p, "s")


def test_the_strengths_come_of_the_fit_and_the_runs_contrasts(fitted, run_job):
    p = fitted
    run_job(p, "chem.particles", {"series": "s"})
    with pytest.raises(Refused, match="runs: a line and its residual take two runs"):
        run_job(p, "chem.texture_strengths", {"series": "s", "runs": ["a"]})
    with pytest.raises(Refused, match="series s has no run a: make it with chem.texture_run"):
        run_job(p, "chem.texture_strengths", {"series": "s", "runs": ["a", "b"]})
    parts = T._parts(p, "s")
    base, count = T.contrast(parts, T._base_fit(p, "s"), T.stacked(p, "s")[0].box)
    assert (count[0, :3] >= T.VOXELS).all() and np.abs(base[0, :3]).max() < 0.3
    for name, k in (("a", 0.5), ("b", 1.0)):
        fell = base - k * np.array([0.4, 0.2, 0.01, 0.4])
        many = np.where(np.arange(4)[:, None] < 3, 1000, 0) * np.ones((1, 4, 2), int)
        save_h5(
            p.work_dir / f"artifacts/s_texture_run_{name}.h5",
            {"series": "s", "new_series": "c", "name": name, "tags": [], "fit": "", "particles": [], "contrast_ev": []},
            strengths=np.full((1, 4), k), contrast=fell, count=many,
        )
    r = run_job(p, "chem.texture_strengths", {"series": "s", "runs": ["a", "b"]})
    # The third layer hardly falls, the fourth was read in too few voxels: they keep the last run's 1.
    assert (r.particles, r.own, r.artifacts) == (1, [1, 1, 0, 0], [str(p.work_dir / "artifacts/s_texture_strengths.h5")])
    want = np.clip(base[0, :2] / [0.4, 0.2], 0, T.MOST)
    np.testing.assert_allclose(r.strength[:2], want, atol=1e-6)
    assert r.strength[2:] == [None, None] and r.slope_ev[:2] == pytest.approx([-0.4, -0.2])
    np.testing.assert_allclose(load_h5(r.artifacts[0])[1]["strengths"], [[*want, 1, 1]], atol=1e-6)
    np.testing.assert_allclose(T._table(p, "s", parts), [[*want, 1, 1]], atol=1e-6)
    assert T.pair(p, "s") == T.pair(p, "c") == ("s", "c") and T.pair(p, "x") is None
