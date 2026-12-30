"""A laminography 3D-XANES series measured more than once: its repeats put
on its grid particle by particle (chem.place) and averaged voxel by voxel
(chem.repeats), on planted answers."""

import json
import os
import re
import tomllib

import h5py
import numpy as np
import pytest
import tomli_w
from pydantic import ValidationError
from scipy import ndimage
from test_chem import EV, SHAPE, _mu, stacked  # noqa: F401  (stacked: the fixture)
from test_correct import _table
from test_energy import _blob, _final, _frames, run

from tomo_pal import Refused, dispatch
from tomo_pal.ops import place, planeair, repeats, shiftfit, source
from tomo_pal.ops.calibrate import CalParams, Setup
from tomo_pal.ops.correct import CorrectParams, ShiftParams, _to_shift, corrected, corrected_path, corrected_reads, valid_region
from tomo_pal.ops.curve import LIGHT
from tomo_pal.ops.energy import Registered, _carried, _Reference, _stamp, register_path, stack_path
from tomo_pal.ops.energy import stacked as stacked_of
from tomo_pal.ops.place import PlaceParams, RepeatsParams
from tomo_pal.ops.registry import REGISTRY
from tomo_pal.project import ZBand


def test_repeats_weigh_by_their_air_and_only_where_they_cover():
    rng = np.random.default_rng(2)
    shape = (8, 40, 40)
    lab = np.zeros(shape, np.int32)
    lab[:, 14:26, 14:26] = 1
    air = planeair.air_mask(lab, np.ones(shape, bool), 3)
    truth = np.where(lab > 0, 2.0, 0.0).astype(np.float32)
    W = [truth + s * rng.standard_normal(shape).astype(np.float32) for s in (0.05, 0.05, 0.10)]
    sg = [repeats.sigma_air(w, air) for w in W]
    assert sg == pytest.approx([0.05, 0.05, 0.10], rel=0.1)
    share = repeats.weights(sg)
    assert share == pytest.approx([4 / 9, 4 / 9, 1 / 9], abs=0.03) and sum(share) == pytest.approx(1)
    avg = repeats.average(W, sg)
    assert float((avg - truth).std()) == pytest.approx(0.05 / np.sqrt(2.25), rel=0.1)  # 1 / sqrt(sum 1 / sigma^2)
    # Equal repeats: a third each, the noise down by the root of three.
    eq = [truth + 0.06 * rng.standard_normal(shape).astype(np.float32) for _ in range(3)]
    assert float((repeats.average(eq, [0.06] * 3) - truth).std()) == pytest.approx(0.06 / np.sqrt(3), rel=0.05)
    # A repeat that does not cover a voxel has no say there; one nobody covers reads the first repeat's.
    cov = [np.ones(shape, bool) for _ in range(3)]
    cov[2][:4] = False
    for c in cov:
        c[0, 0, 0] = False
    part = repeats.average(W, sg, cov)
    two = repeats.average(W[:2], sg[:2])
    assert np.allclose(part[1:4], two[1:4], atol=1e-6) and np.allclose(part[4:], avg[4:], atol=1e-6) and part[0, 0, 0] == W[0][0, 0, 0]


def test_an_average_of_repeats_off_the_grid_is_less_sharp_and_a_held_out_repeat_agrees_with_the_others_mean():
    rng = np.random.default_rng(3)
    z, y, x = np.indices((16, 48, 48))
    ball = (np.sqrt((z - 8) ** 2 + (y - 24) ** 2 + (x - 24) ** 2) <= 9).astype(np.float32)
    soft = ndimage.gaussian_filter(ball, 0.7)
    m = ball > 0
    boundary = m & ~ndimage.binary_erosion(m)
    interior = ndimage.distance_transform_edt(m) >= 3
    W = [soft + 0.003 * rng.standard_normal(soft.shape).astype(np.float32) for _ in range(3)]
    on = repeats.sharpness(repeats.average(W, [0.01] * 3), boundary, interior)
    assert on >= 0.98 * max(repeats.sharpness(w, boundary, interior) for w in W)
    off = [W[0], np.roll(W[1], 2, 2), np.roll(W[2], -2, 1)]
    assert repeats.sharpness(repeats.average(off, [0.01] * 3), boundary, interior) < 0.9 * on
    D = [w[interior] for w in W]
    ho = repeats.held_out(D, [1 / 3] * 3)
    assert len(ho) == 3 and all(h["rms_mean_of_others"] < min(h["rms_single"]) for h in ho)
    assert repeats.held_out(D[:2], [0.5, 0.5]) == []


def test_a_repeat_that_stands_out_is_told_from_repeats_that_drift():
    rng = np.random.default_rng(5)
    truth, other, third = 5 * rng.standard_normal(20000), rng.standard_normal(20000), [1 / 3] * 3
    own = lambda: truth + rng.standard_normal(20000)  # noqa: E731
    assert repeats.agree(repeats.held_out([own() for _ in range(3)], third)) and repeats.agree(repeats.held_out([truth] * 3, third))
    # A drift leaves the first and the last closest to the one between them; none of the three stands out.
    ho = repeats.held_out([own() + 3 * i * other for i in range(3)], third)
    assert [h["rms_mean_of_others"] > min(h["rms_single"]) for h in ho] == [True, False, True] and repeats.agree(ho)
    # One run that changed does, whichever it is, of three and of four.
    for n in (3, 4):
        for i in range(n):
            ho = repeats.held_out([own() + 4 * (k == i) * other for k in range(n)], [1 / n] * n)
            assert not repeats.agree(ho) and int(np.argmax([h["rms_mean_of_others"] for h in ho])) == i


# ------------------------------------------------------------------ what moves a particle


def test_a_particle_takes_the_line_over_the_energies_without_its_odd_ones_and_it_breaks_where_the_layer_jumped():
    rng = np.random.default_rng(1)
    nE, n = 12, 41
    pos = np.c_[np.zeros(n), rng.uniform(0, 100, (n, 2))]
    pos[2::2, 1:] = pos[1:-1:2, 1:] + 1  # pairs of neighbours
    big = np.ones(n, bool)
    big[0] = False
    drift = np.linspace(0, 0.3, nE)[:, None, None] * np.array([1.0, -0.5, 0.2])
    noise = 0.05 * rng.standard_normal((nE, n, 3))
    S = np.broadcast_to(drift, (nE, n, 3)) + noise
    ok = np.ones((nE, n), bool)
    S[4, 7] += 1.0  # one energy of one particle misread
    S[9, 8], ok[9, 8] = 3.9, False  # another's match gave up
    assert repeats.breaks(S, ok, big, pos) == []
    L = repeats.over_energies(S, ok, [])
    left = (L - drift)[:, 1:]
    assert left.std() < 0.5 * noise.std() and np.abs(left).max() < 0.12
    assert np.abs(L[:, 7] - drift[:, 0]).max() < 0.12 and np.abs(L[:, 8] - drift[:, 0]).max() < 0.12
    # Fewer energies than a line takes keep their own.
    np.testing.assert_array_equal(repeats.over_energies(S[:3], ok[:3], []), S[:3])
    # The sheet cracks before energy 8: neighbours jump together, and no line runs across it.
    jump = np.zeros((n, 3))
    jump[1:, 1:] = 0.35 * np.sign(pos[1:, 1:] - 50)
    J = S.copy()
    J[8:] += jump
    assert repeats.breaks(J, ok, big, pos) == [8]
    L = repeats.over_energies(J, ok, [8])
    truth = np.broadcast_to(drift, J.shape).copy()
    truth[8:] += jump
    assert np.abs((L - truth)[:8, 1:]).max() < 0.15 and np.abs((L - truth)[8:, 1:]).max() < 0.2
    assert np.abs((repeats.over_energies(J, ok, []) - truth)[:, 1:]).max() > 0.2
    # On finer voxels the same um: twice as many voxels.
    assert repeats.breaks(2 * J, ok, big, pos, scale=2.0) == [8]


def test_a_small_badly_matched_or_odd_particle_takes_its_neighbours_median():
    pos = np.array([[0, 0, 0], [0, 0, 0], [0, 5, 0], [0, 0, 5], [0, 5, 5], [0, 2, 2], [0, 3, 2], [0, 2, 3], [0, 4, 4], [0, 90, 90]], float)
    d = np.array([0, 8.0, 6.0, 5.5, 9.0, 3.0, 3.0, 2.0, 2.0, 1.5])
    s = np.tile(np.array([0.2, -0.1, 0.0]), (10, 1)) + 0.01 * np.arange(10)[:, None]
    r2 = np.array([0, 0.99, 0.99, 0.99, 0.3, 0.98, 0.98, 0.95, 0.80, 0.95])
    ok = np.ones(10, bool)
    s[1] += 2.0  # big and well matched, far off its neighbours: a cluster of its own
    s[6] += 2.0  # small and far off them
    out, src = repeats.settled(s, ok, r2, d, pos, 15.0, 0.5)
    med = lambda *j: np.median(s[list(j)], 0)  # noqa: E731
    assert [repeats.SOURCES.get(k) for k in src] == [None, "own", "own", "own", "neighbours", "own", "neighbours", "own", "neighbours", "own"]
    np.testing.assert_allclose(out[[1, 2, 3, 5, 7, 9]], s[[1, 2, 3, 5, 7, 9]])
    np.testing.assert_allclose(out[4], med(1, 2, 3, 5, 6))  # matched badly (r^2 0.3)
    np.testing.assert_allclose(out[6], med(1, 2, 3, 5))  # itself left out
    np.testing.assert_allclose(out[8], med(1, 2, 3, 5, 6))  # under 2.5 um and under r^2 0.9
    # A small one far from every other and not matched that well keeps what it has; one not matched stays where the layer is.
    r2[9] = 0.7
    out, src = repeats.settled(s, ok, r2, d, pos, 15.0, 0.5)
    assert (out[9] == s[9]).all() and repeats.SOURCES[src[9]] == "unchecked"
    s[9], ok[9] = np.nan, False
    out, src = repeats.settled(s, ok, r2, d, pos, 15.0, 0.5)
    assert (out[9] == 0).all() and repeats.SOURCES[src[9]] == "unchecked" and not out[0].any()


def _powder(shape, at, radii, level):
    """Soft balls at `at` [n, 3] in a volume of `shape`."""
    v = np.zeros(shape, np.float32)
    for c, r in zip(at, radii):
        lo = np.maximum(np.floor(c - r - 5).astype(int), 0)
        hi = np.minimum(np.ceil(c + r + 6).astype(int), shape)
        if (hi <= lo).any():
            continue
        g = np.meshgrid(*(np.arange(a, b) for a, b in zip(lo, hi)), indexing="ij")
        q = np.sqrt(sum((x - k) ** 2 for x, k in zip(g, c)))
        v[tuple(slice(a, b) for a, b in zip(lo, hi))] += (level / (1 + np.exp(2 * (q - r)))).astype(np.float32)
    return v


def test_the_same_object_measured_again_is_carried_by_the_phases_of_its_blocks(tmp_path):
    rng = np.random.default_rng(6)
    shape = (64, 200, 200)
    grid = np.stack(np.meshgrid(np.arange(6, 60, 11), np.arange(6, 196, 11), np.arange(6, 196, 11), indexing="ij"), -1).reshape(-1, 3)
    at = grid + rng.uniform(-3, 3, grid.shape)
    radii = rng.uniform(2.5, 5, len(at))
    turn = np.radians(0.3)
    mid = (np.array(shape) - 1) / 2
    R = np.array([[1, 0, 0], [0, np.cos(turn), -np.sin(turn)], [0, np.sin(turn), np.cos(turn)]])
    there = lambda p: 1.001 * (p - mid) @ R.T + mid + [2.3, -9.1, 5.7]  # noqa: E731
    noise = lambda: 0.03 * rng.standard_normal(shape).astype(np.float32)  # noqa: E731
    path = tmp_path / "v.h5"
    with h5py.File(path, "w") as h:
        h["a"] = _powder(shape, at, radii, 1.0) + noise()
        h["b"] = _powder(shape, there(at), radii, 1.02) + noise()
        h["none"] = np.zeros(shape, np.float32)
    blank = Registered(tag="b", energy_ev=1.0, volume="b", stamp=(0, 0), matrix=(1, 0, 0, 0, 1, 0, 0, 0, 1), offset=(0, 0, 0), scale=1, turn_deg=0,
                       particles=0, bend_vox=0, shift_vox=(0, 0, 0), residual_vox=None, state="registered")
    with h5py.File(path, "r") as h:
        r = _Reference(h["a"], (0, 63))
        e = r.again(h["b"], blank, "scan b's")
        with pytest.raises(Refused, match="scan b's final volume holds no object"):
            r.again(h["none"], blank, "scan b's")
    q = _carried(e, r.lattice, np.zeros((3, 1, 1, 1)), at.T)
    assert np.abs(q.T - there(at)).max() < 0.15 and np.sqrt(np.mean((q.T - there(at)) ** 2)) < 0.06
    assert e.scale == pytest.approx(1.001, abs=3e-4) and e.turn_deg == pytest.approx(0.3, abs=0.03)
    assert e.residual_by == "blocks" and e.residual_vox < 0.15


# ------------------------------------------------------------------ the ops

LAYER = np.array([0.4, -1.2, 0.7])  # (z, y, x) voxels: what the whole sample moved by between the two measurements
BEAD = np.array([0.3, 0.5, -0.4])  # ... and the bead past it


def _measured_again(project, series, layer, bead, off_ev=0.05, other=False, more_ev=(), grey=1.0, seed=100):
    """Series `series`: test_chem's model measured again at EV + `off_ev` and
    at `more_ev`, the sample moved by `layer`, its bead by `bead` more, its
    grey times `grey`; `other`: another object."""
    energies = [*EV, *more_ev]
    tags = [f"{series}{i}" for i in range(len(energies))]
    for t in tags:
        _frames(project, t, np.stack([_blob((24, 20), (30, 64))] * 4))
    run(project, "energy.series", tags=tags, series=series, energies_ev=[e + off_ev for e in energies])

    def set_(f):
        for s in f.scan:
            if s.series == series:
                s.center_px = 54.5

    project.commit(set_)
    z, y, x = np.indices(SHAPE).astype(float)
    dist = lambda c, m: np.sqrt((z - c[0] - m[0]) ** 2 + (y - c[1] - m[1]) ** 2 + (x - c[2] - m[2]) ** 2)  # noqa: E731
    r, rb, rs = dist((16, 32, 26), layer), dist((16, 32, 52), layer + bead), dist((3, 32, 50), layer)
    soft = lambda q, k: 1 / (1 + np.exp(2 * (q - k)))  # noqa: E731
    density = soft(r, 11) - soft(r, 3) + soft(rb, 3) + soft(rs, 3)
    wl = np.where(rb < 6, 8350.0, 8347 + 6 * np.minimum(r / 11, 1) ** 2)
    if other:
        density = ndimage.gaussian_filter(np.random.default_rng(9).standard_normal(SHAPE), 2) * 6
    return tags, [
        _final(project, t, (grey * density * _mu(e, wl) + 0.01 * np.random.default_rng(seed + i).standard_normal(SHAPE)).astype("f4"))
        for i, (t, e) in enumerate(zip(tags, energies))
    ]


@pytest.mark.slow
def test_a_repeat_is_put_on_the_series_grid_particle_by_particle_and_averaged(stacked, run_job):  # noqa: F811
    project, box = stacked
    table, lab = _table(project, box)
    art = project.work_dir / "artifacts"
    base = {"series": "s", "table": table, "z_margin_um": 0.0}
    for n in ("chem.place", "chem.repeats"):
        assert REGISTRY[n].xanes and REGISTRY[n].cost == "job" and REGISTRY[n].kinds == ("lamino",)
    submit = lambda name, **k: dispatch.validate(REGISTRY[name], {**base, **k}, project)  # noqa: E731
    with pytest.raises(Refused, match="no series again: tag the scans that measured the place again"):
        submit("chem.place", repeat="again")
    with pytest.raises(Refused, match="series s is no repeat of itself"):
        submit("chem.place", repeat="s")
    tags, finals = _measured_again(project, "again", LAYER, BEAD)
    with pytest.raises(Refused, match="series again has no energy within 0.01 eV of series s's 8300 eV"):
        submit("chem.place", repeat="again", match_ev=0.01)
    with pytest.raises(Refused, match=r"series s has no repeat again on its grid: make it with chem.place"):
        submit("chem.repeats", repeats=["again"])
    assert [p.split("\\")[-1].split("/")[-1] for p in submit("chem.place", repeat="again").finals.values()] == [os.path.basename(f) for f in finals]

    r = run_job(project, "chem.place", {**base, "repeat": "again"})
    placed = art / "s_repeats" / "s_repeat_again.h5"
    assert r.artifacts == [str(placed)] and r.repeat == "again" and [e.tag for e in r.scans] == tags and r.energies_ev == EV
    assert r.breaks_ev == [] and all(e.matched == 1.0 and e.residual_vox is None for e in r.scans)  # an object that cuts into no blocks
    assert [e.grey for e in r.scans] == pytest.approx([1.0] * len(EV), abs=0.01)
    assert r.scans[0].energy_ev == pytest.approx(EV[0] + 0.05)
    # Seen by every projection of the repeat: about what the series' own saw, whose caps' disks the ball reaches past.
    seen = valid_region(project, "s", stacked_of(project, "s")[0], 0.54, 0.0, True)[lab > 0].mean()
    assert 0.5 < r.covered < 1 and r.covered == pytest.approx(seen, abs=0.08)
    # The layer's shift and each particle's own add up to what each was moved by.
    with h5py.File(placed, "r") as f, h5py.File(art / "s_stack.h5", "r") as g:
        own = f["shift"][()]
        for i, e in enumerate(r.scans):
            layer = np.array(e.shift_vox)[::-1]
            np.testing.assert_allclose(layer - own[i, 1], LAYER, atol=0.12)
            np.testing.assert_allclose(layer - own[i, 2], LAYER + BEAD, atol=0.12)
        k, bead, ball = f"{8350.0:.2f}", lab == 2, lab == 1
        a, b, cov = g[f"reconstructions/{k}"][()], f[f"reconstructions/{k}"][()], f["covered"][()] > 0
        # What is left between the two is their noise (0.01 each) and what a cubic spline makes of it.
        for m in (bead, ball & cov):
            assert np.sqrt(np.mean((a - b)[m] ** 2)) < 0.035 < 0.5 * np.sqrt(np.mean((a - np.roll(a, 1, 1))[m] ** 2))

    # Averaged with the series.
    with pytest.raises(Refused, match="series s has no stack of chem.repeats: run it first"):
        submit("chem.correct", source="repeats")
    avg = run_job(project, "chem.repeats", {**base, "repeats": ["again"]})
    assert avg.artifacts == [str(art / "s_stack_repeats.h5")] and (avg.source, avg.source_stamp) == ("stack", avg.stack) and list(avg.repeats) == ["again"]
    assert avg.repeats["again"] == _stamp(placed)
    assert avg.agrees is None and avg.repeat_energies_ev[0] == pytest.approx([EV[0], EV[0] + 0.05])
    assert np.allclose(np.sum(avg.weights, 1), 1) and 0.2 < avg.weights[0][0] < 0.8
    assert np.median(np.array(avg.sigma_air_average) / np.array(avg.sigma_air)[:, 0]) < 0.85  # two like ones: 0.71
    # It is a step like the others: named, and held only while all before it hold.
    c = run_job(project, "chem.correct", {**base, "source": "repeats"})
    assert (c.source, c.chain, c.source_stamp) == ("repeats", ["stack", "repeats"], _stamp(art / "s_stack_repeats.h5"))
    corrected(project, "s")
    reads = REGISTRY["chem.correct"].reads(submit("chem.correct", source="repeats", overwrite=True), project)
    assert {str(placed), str(art / "s_stack_repeats.h5"), str(art / "s_stack.h5")} <= set(reads)
    assert {os.path.basename(f) for f in finals} <= {os.path.basename(f) for f in reads}
    # The average made again: what was made from it no longer holds.
    run_job(project, "chem.repeats", {**base, "repeats": ["again"], "overwrite": True})
    with pytest.raises(Refused, match="s_stack_repeats.h5 as it was before: correct it again"):
        corrected(project, "s")
    run_job(project, "chem.correct", {**base, "source": "repeats", "overwrite": True})
    corrected(project, "s")
    os.utime(finals[3], ns=(1, 1))
    with pytest.raises(Refused, match="s_repeat_again.h5 does not hold for scan again3 as it is now: make it again with chem.place"):
        corrected(project, "s")
    # The particle table made again: the average of the one before is not this one's; the plain stack's correction is.
    other, _ = _table(project, box)
    os.utime(other, ns=(1, 1))
    with pytest.raises(Refused, match="s_stack_repeats.h5 is of another particle table, or of this one as it was before: make it again with chem.repeats"):
        submit("chem.correct", source="repeats", table=other, overwrite=True)
    plain = run_job(project, "chem.correct", {**base, "table": other, "overwrite": True})
    assert (plain.source, plain.chain, plain.source_stamp) == ("stack", ["stack"], plain.stack)
    corrected(project, "s")
    # The stack made again, and its table: the average of the one before is not this one's.
    run_job(project, "energy.stack", {"series": "s", "overwrite": True})
    table, _ = _table(project, box)
    with pytest.raises(Refused, match="s_stack_repeats.h5 is of an earlier stack of series s: make it again with chem.repeats"):
        submit("chem.correct", source="repeats", table=table, overwrite=True)
    # A record made from its own step's stack: the chain would never reach energy.stack's.
    with h5py.File(art / "s_stack_repeats.h5", "r+") as f:
        f.attrs["meta"] = json.dumps(json.loads(f.attrs["meta"]) | {"source": "repeats"})
    said = "s_stack_repeats.h5 names the stack of chem.repeats as the one it was made from: make it again with chem.repeats"
    for read in (lambda: source.reads(project, "s", "repeats"), lambda: source.source(project, "s", "repeats", (0, 0))):
        with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
            read()


@pytest.mark.slow
def test_only_a_step_that_reads_energy_stacks_stack_asks_how_the_layer_lies(stacked, run_job, monkeypatch):  # noqa: F811
    """Those after it lay the levels along the layer as it took it."""
    project, box = stacked
    table, lab = _table(project, box)
    base = {"series": "s", "table": table, "z_margin_um": 0.0}
    _measured_again(project, "again", LAYER, BEAD)
    lean, asked, step0, layer = (0.05, -0.03), [], [], planeair.layer
    monkeypatch.setattr(planeair, "slope", lambda *a: asked.append(a) or (lean, {"plane": lean, "per_slice": 0.2, "along": 0.1}))
    monkeypatch.setattr(planeair, "plane", lambda labels: lean)
    monkeypatch.setattr(planeair, "layer", lambda *a, slope: step0.append(slope) or layer(*a, slope=slope))
    took = lambda name, **k: run_job(project, name, {**base, **k})  # noqa: E731
    first = [took("chem.place", repeat="again"), took("chem.repeats", repeats=["again"])]
    assert len(asked) == 2 and all(r.layer_slope == lean and r.layer_air["plane"] == lean for r in first)
    after = took("chem.correct", source="repeats")
    assert after.chain == ["stack", "repeats"] and (after.layer_slope, after.layer_air) == (lean, None)
    # With the air left as it is, the layer still lies as it was found to: for the density of chem.shift; step 0 reads the particles' plane.
    c = took("chem.correct", source="repeats", plane_air=False, align="none", overwrite=True)
    assert (c.plane_air, c.layer_slope, c.thin_air_slices) == (False, lean, None) and step0 == [lean, lean]
    assert _to_shift(project, ShiftParams(**base))[3][2] == lean
    assert len(asked) == 2


@pytest.mark.slow
def test_a_label_with_nothing_under_it_counts_toward_no_same_place_share(stacked, run_job, monkeypatch):  # noqa: F811
    # No particle is big: the share is read on every particle with material under it, never on faint smear that seldom finds itself.
    project, box = stacked
    table, lab = _table(project, box, fourth="smear")
    _measured_again(project, "again", LAYER, BEAD)
    monkeypatch.setattr(repeats, "BIG_UM", 1e3)
    r = run_job(project, "chem.place", {"series": "s", "table": table, "z_margin_um": 0.0, "repeat": "again"})
    assert [e.matched for e in r.scans] == [1.0] * len(EV)
    # Nor is it a particle that moves, or a neighbour another takes the median of.
    with h5py.File(r.artifacts[0], "r") as f, h5py.File(project.work_dir / "artifacts/s_stack.h5", "r") as g:
        assert not f["source"][:, 4].any() and not f["shift"][:, 4].any()
        # It owns no cell either: the bead's edge it touches moves with the bead, as without it.
        k, m = f"{8350.0:.2f}", (lab == 4) & (f["covered"][()] > 0)
        assert m.any() and np.sqrt(np.mean((g[f"reconstructions/{k}"][()] - f[f"reconstructions/{k}"][()])[m] ** 2)) < 0.035


@pytest.mark.slow
def test_a_placed_repeat_asks_for_no_registration_of_its_own(stacked, run_job):  # noqa: F811
    from tomo_pal.gui import status

    project, box = stacked
    table, _ = _table(project, box)
    tags, _ = _measured_again(project, "again", LAYER, BEAD)
    run(project, "scan.assign_group", tags=tags, group="g")
    group = lambda: next(g for g in project.reload().group if g.name == "g")  # noqa: E731
    assert not status.registered(project, group())
    run_job(project, "chem.place", {"series": "s", "table": table, "z_margin_um": 0.0, "repeat": "again"})
    assert status.registered(project, group())
    # The first run placed on the repeat too: either may be the first, so both are asked for.
    on = source.repeat_path(project, "again", "s")
    on.parent.mkdir(parents=True, exist_ok=True)
    on.write_bytes(b"")
    assert not status.registered(project, group())
    # A laminography group of two series: Energy names the other way for a run measured again (once the fixture's band is decided).
    project.commit(lambda f: setattr(next(g for g in f.group if g.name == "g"), "z_band", ZBand(z=(4, 28), bin=2, tilt_deg=20.0, depth=32)))
    assert status.status(project, group()).next_why.endswith(", or place a run measured again on the first (chem.place)")


@pytest.mark.slow
def test_a_series_whose_scan_files_went_before_their_light_was_recorded_has_its_repeat_placed_naming_them(stacked, run_job):  # noqa: F811
    # Placing reads the repeat's projections and the reference's (what every projection saw); the series' others were read as it was registered.
    project, box = stacked
    table, _ = _table(project, box)
    _measured_again(project, "again", LAYER, BEAD)
    own = [s.tag for s in sorted(project.reload().scan, key=lambda s: s.energy_ev) if s.series == "s" and s.energy_ev != 8350.0]
    data = tomllib.loads(project.path.read_text(encoding="utf-8"))
    for s in data["scan"]:
        if s["tag"] in own:
            del s["marks"]
    project.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    params = {"series": "s", "table": table, "z_margin_um": 0.0, "repeat": "again"}
    # Their light read from their files as the run starts, the files deleted as it places.
    files = [project.work_dir / project.reload().find_scan(t).h5 for t in own]
    gone = lambda *_: [f.unlink(missing_ok=True) for f in files]  # noqa: E731
    assert run_job(project, "chem.place", params, progress=gone).light_taken_as_none == []
    assert run_job(project, "chem.place", {**params, "overwrite": True}).light_taken_as_none == own


@pytest.mark.slow
def test_three_measurements_agree_and_one_reconstructed_at_another_grey_does_not(stacked, run_job, monkeypatch):  # noqa: F811
    project, box = stacked
    table, lab = _table(project, box)
    base = {"series": "s", "table": table, "z_margin_um": 0.0}
    _measured_again(project, "b", LAYER, BEAD)
    _measured_again(project, "c", -LAYER, -BEAD, more_ev=[8440.0], seed=200)  # an energy more than the series has
    _measured_again(project, "d", LAYER, -BEAD, grey=0.9, seed=300)  # as from fewer angles
    monkeypatch.setattr(repeats, "BIG_UM", 1.0)  # the speck in the caps, which no repeat sees with every projection, counts as big too
    r = {t: run_job(project, "chem.place", {**base, "repeat": t, "line": t != "c"}) for t in "bcd"}
    for t, grey in zip("bcd", (1.0, 1.0, 0.9)):
        assert r[t].energies_ev == EV and all(e.matched == 1.0 for e in r[t].scans)
        assert [e.grey for e in r[t].scans] == pytest.approx([grey] * len(EV), abs=0.02)
    assert [e.tag for e in r["c"].scans] == [f"c{i}" for i in range(len(EV))]
    # Without the line over the energies a particle keeps each energy's own shift.
    for t in "bc":
        with h5py.File(project.work_dir / f"artifacts/s_repeats/s_repeat_{t}.h5", "r") as f:
            measured, used = f["measured"][()], f["shift"][()]
        assert np.array_equal(used[:, 1:3], measured[:, 1:3]) == (t == "c")
    good = run_job(project, "chem.repeats", {**base, "repeats": ["b", "c"]})
    assert good.agrees is True and good.sharp is True and len(good.held_out) == 3 and list(good.repeats) == ["b", "c"]
    assert np.array(good.weights) == pytest.approx(np.full((len(EV), 3), 1 / 3), abs=0.12)
    assert np.median(np.array(good.sigma_air_average) / np.array(good.sigma_air)[:, 0]) < 0.75  # three like ones: 0.58
    off = run_job(project, "chem.repeats", {**base, "repeats": ["b", "d"], "overwrite": True})
    assert off.agrees is False and len(off.held_out) == 3


@pytest.mark.slow
def test_a_repeat_of_another_place_or_with_other_light_is_refused(stacked, run_job, monkeypatch):  # noqa: F811
    project, box = stacked
    table, _ = _table(project, box)
    base = {"series": "s", "table": table, "z_margin_um": 0.0}
    tags, _ = _measured_again(project, "else", np.zeros(3), np.zeros(3), other=True)
    again = lambda **k: dispatch.validate(REGISTRY["chem.place"], {**base, "repeat": "else", **k}, project)  # noqa: E731
    # Of another recipe: what a volume was made by, tomoxide's defaults filled in, but for how it was cut to fit the card.
    real, made = place.provenance, {"algorithm": "fourierrec", "nsino_per_chunk": 4}
    monkeypatch.setattr(place, "provenance", lambda v: {**real(v), "recipe": json.dumps({**made, "nsino_per_chunk": 16, "filter_name": "shepp"} if "else2" in str(v) else made)})
    with pytest.raises(Refused, match="scan else2's final volume was reconstructed by another recipe than scan e2's: filter_name shepp against parzen$"):
        again()
    made["filter_name"] = "shepp"
    again()
    monkeypatch.undo()
    run(project, "energy.series", tags=tags, series="else", energies_ev=[e + 0.2 for e in EV])
    with pytest.raises(Refused, match="series else has no energy within 0.1 eV of series s's 8300 eV"):
        again()
    again(match_ev=0.25)
    run(project, "energy.series", tags=tags, series="else", energies_ev=[e + 0.05 for e in EV])
    with pytest.raises(Refused, match="of series s's 1 big particles 1 lie in what every projection of scan else[0-9]+ of series else saw and 0 find themselves in it, at .* eV: it does not show the same place"):
        run_job(project, "chem.place", {**base, "repeat": "else"})
    with h5py.File(project.work_dir / "else2.h5", "a") as f:
        f.require_group(f"tomo_pal/{LIGHT}").attrs[LIGHT] = '{"source": "else2_measured", "fraction": 0.002, "keep": 0.0}'
    project.commit(lambda f: setattr(f.find_scan("else2"), "marks", None))
    with pytest.raises(Refused, match="series s and its repeat else's scans differ in the light taken off them: .*else2 .fraction 0.002"):
        again()


def test_a_series_is_averaged_with_each_repeat_once():
    with pytest.raises(ValidationError, match="names a series twice"):
        RepeatsParams(series="s", table="t.h5", repeats=["a", "a"])
    with pytest.raises(ValidationError):
        RepeatsParams(series="s", table="t.h5", repeats=[])
    assert shiftfit.per_bin4(0.54) == pytest.approx(1.0)


def test_no_op_takes_a_stack_by_its_path_or_its_own_output():
    more = (
        (CorrectParams, {"stack": "x.h5"}),
        (CorrectParams, {"source": "corrected"}),
        (PlaceParams, {"repeat": "r", "stack": "x.h5"}),
    )
    for model, k in more:
        with pytest.raises(ValidationError):
            model(series="s", table="t.h5", **k)


def test_no_repeat_file_is_another_series_file(project):
    named = {
        source.repeat_path(project, "a", "b_stack"): stack_path(project, "a_repeat_b"),
        source.repeat_path(project, "a", "b_register"): register_path(project, "a_repeat_b"),
        source.repeat_path(project, "a", "b_stack_repeats"): source.step_path(project, "a_repeat_b", "repeats"),
    }
    assert all(a != b for a, b in named.items())


@pytest.mark.slow
def test_a_label_with_nothing_under_it_is_no_part_of_the_depth_below_the_particles(stacked):  # noqa: F811
    project, box = stacked
    plain, smear = (Setup(project, CalParams(series="s", table=_table(project, box, fourth=k)[0], z_margin_um=0.0)) for k in ("", "smear"))
    assert np.array_equal(plain.depth, smear.depth)
    assert np.array_equal(plain.whole, smear.whole[:4]) and not smear.whole[4]
    assert smear.filled[1:4].all() and not smear.filled[4]


@pytest.mark.parametrize("step", ["face", "placed"])
def test_a_record_of_a_step_this_build_lacks_is_refused(project, step):
    with pytest.raises(Refused, match=f"^series s has no step {step} in this build: make again what was made from its stack$"):
        source.source(project, "s", step, (0, 0))
    # What a submit reads to be refused so: the stack's files alone.
    assert source.reads(project, "s", step) == source.reads(project, "s")


def test_what_a_step_reads_is_told_by_its_own_files_alone(project):
    for path, by, read in (
        (corrected_path(project, "s"), "chem.correct's", lambda: corrected_reads(project, "s")),
        (source.step_path(project, "s", "repeats"), "chem.repeats'", lambda: source.reads(project, "s", "repeats")),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f.attrs["meta"] = "{"
        said = f"{path} is not {by} file of series s: move it away, then make it again"
        with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
            read()
