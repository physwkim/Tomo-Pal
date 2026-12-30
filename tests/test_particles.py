import json
import shutil

import h5py
import numpy as np
import pytest
from scipy import ndimage
from test_chem import FIT, _model, _speck, stacked  # noqa: F401  (the stacked fixture)

from tomo_pal import Refused, dispatch
from tomo_pal.ops import REGISTRY
from tomo_pal.ops import particles as P
from tomo_pal.ops.recon import frame_subset

VX = 0.27


def _balls(shape, centres, radii, hollow=()):
    """Bright balls on a dark background, with dark cores of the given radii."""
    z, y, x = np.indices(shape)
    v = np.zeros(shape, np.float32)
    for (cz, cy, cx), r in zip(centres, radii):
        v[(z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= r * r] = 1.0
    for (cz, cy, cx), r in hollow:
        v[(z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= r * r] = 0.0
    return v


def test_small_and_big_particles_are_found_touching_ones_split_and_a_hollow_core_left_out_of_the_solid():
    shape = (48, 120, 120)
    centres = [(24, 30, 30), (24, 30, 52), (24, 80, 80), (24, 30, 90), (24, 90, 25)]
    radii = [9, 9, 16, 5, 4]                                  # two touching, one big hollow one, two small
    v = _balls(shape, centres, radii, hollow=[((24, 80, 80), 5)])
    v = ndimage.gaussian_filter(v, 1.0) + np.random.default_rng(0).normal(0, 0.03, shape)
    field = np.ones(shape[1:], bool)
    r = P.segment_volume(v.astype(np.float32), VX, field, pore_min_d_um=6.0)
    lab = r["labels"]
    assert lab.max() == 5
    ids = {lab[c] for c in centres[:2]}
    assert len(ids) == 2 and 0 not in ids                     # the touching pair split in two
    big = lab[24, 80, 70]
    assert lab[24, 80, 80] == big                              # the hollow core is in the particle ...
    assert not r["solid"][24, 80, 80] and r["solid"][24, 80, 68]   # ... but not in its solid
    assert r["pore_vox"][big - 1] > 0 and r["pore_vox"][lab[24, 30, 90] - 1] == 0
    d = np.sort(r["d_eq"])
    assert d[0] == pytest.approx(2 * 4 * VX, rel=0.25) and d[-1] == pytest.approx(2 * 16 * VX, rel=0.15)


def test_a_sparse_powder_is_segmented_without_the_faint_smear_beside_it():
    """Particles in 4 % of the volume in a smear whose level varies from place
    to place: the brightest fifth is mostly smear, and the level read under it
    still climbs at the second pass."""
    shape = (44, 128, 128)
    rng = np.random.default_rng(2)
    r, ball = 7, np.zeros(shape, bool)
    z, y, x = np.ogrid[-r : r + 1, -r : r + 1, -r : r + 1]
    while ball.mean() < 0.038:
        s = tuple(slice(c - r, c + r + 1) for c in (int(rng.integers(r + 1, n - r - 1)) for n in shape))
        ball[s] |= z**2 + y**2 + x**2 <= r * r
    q = ndimage.gaussian_filter(rng.normal(size=shape), 5)
    v = np.where(ball, 1.0, 0.03 * np.exp(0.95 * q / q.std()))
    v = (ndimage.gaussian_filter(v, 1.0) + rng.normal(0, 0.03, shape)).astype(np.float32)
    near = ndimage.binary_dilation(ball, iterations=2)
    before, now = (P.segment_volume(v, 0.54, np.ones(shape[1:], bool), by_otsu=by) for by in (False, None))
    assert (before["by_otsu"], now["by_otsu"]) == (False, True)
    off = [((q["labels"] > 0) & ~near).sum() / (q["labels"] > 0).sum() for q in (before, now)]
    assert off[0] > 0.3 and off[1] < 0.1 and (now["labels"] > 0)[ball].mean() > 0.99
    assert np.median(now["x"][ndimage.binary_erosion(ball, iterations=3)]) == pytest.approx(1.0, abs=0.05)  # a particle's level is a particle's


def test_the_start_is_the_users_where_the_level_does_not_tell():
    """A smear of one level holds the passes at it, as particles would beside
    grains of something brighter: which of the two the particles are is the
    user's to say (`by_otsu`)."""
    shape = (48, 160, 160)
    centres = [(24, 30, 30), (24, 30, 80), (24, 80, 30), (24, 130, 130), (24, 60, 130), (24, 130, 60)]
    v = _balls(shape, centres, [7] * 6)
    ball = v > 0
    for z, x in ((1, 40), (1, 110), (35, 75)):
        v[z : z + 10, 50:110, x : x + 45] += 0.15
    v = (ndimage.gaussian_filter(v, 1.0) + np.random.default_rng(0).normal(0, 0.03, shape)).astype(np.float32)
    field = np.ones(shape[1:], bool)
    r = P.segment_volume(v, 0.54, field)
    assert not r["by_otsu"] and r["labels"].max() > 6
    r = P.segment_volume(v, 0.54, field, by_otsu=True)
    lab = r["labels"]
    assert r["by_otsu"] and lab.max() == 6 and {int(lab[c]) for c in centres} == set(range(1, 7))
    assert not (lab[~ball] > 0).any() and (lab > 0).sum() > 0.95 * ball.sum()


def _powder(shape, share, seed, other=0.0, radius=4):
    """[bool] balls of 8 voxels in `share` of the volume, and of `radius`
    clear of them in `other` of it."""
    rng = np.random.default_rng(seed)
    out = []
    for want, r in ((share, 8), (other, radius)):
        m = np.zeros(shape, bool)
        z, y, x = np.ogrid[-r : r + 1, -r : r + 1, -r : r + 1]
        b = z**2 + y**2 + x**2 <= r * r
        while m.mean() < want:
            s = tuple(slice(c - r, c + r + 1) for c in (int(rng.integers(r + 1, n - r - 1)) for n in shape))
            if not (out and (out[0][s] & b).any()):
                m[s] |= b
        out.append(m)
    return out


@pytest.mark.parametrize(
    "share, other, level, radius, by_otsu",
    [
        (0.06, 0.012, 4.0, 5, False),  # grains four times as bright: Otsu's split is theirs, not the particles'
        (0.20, 0.30, 0.45, 7, False),  # a phase half as bright: Otsu's split may take it for particles
        (0.50, 0.0, 0.0, 4, True),  # so dense that the brightest fifth is speckle inside the particles
    ],
)
def test_a_sample_of_other_kinds_is_segmented_as_before(share, other, level, radius, by_otsu):
    shape = (44, 128, 128)
    ncm, more = _powder(shape, share, 1, other, radius)
    v = ndimage.gaussian_filter(ncm + level * (more & ~ncm), 1.0) + np.random.default_rng(1).normal(0, 0.05, shape)
    r = P.segment_volume(v.astype(np.float32), 0.54, np.ones(shape[1:], bool))
    lab = r["labels"] > 0
    assert r["by_otsu"] == by_otsu and lab[ncm].mean() > 0.95
    if level > 1:
        assert lab[more].mean() > 0.95
    elif level:
        assert lab[more & ~ncm].mean() < 0.2


def test_otsus_threshold_parts_a_few_bright_voxels_from_the_rest():
    rng = np.random.default_rng(0)
    for share in (0.02, 0.1, 0.5):  # of the voxels: particle
        a = np.where(rng.random(200_000) < share, 1.0, 0.0) + rng.normal(0, 0.08, 200_000)
        assert 0.3 < P.otsu(a) < 0.7
        assert P.otsu(5 * a - 3) == pytest.approx(5 * P.otsu(a) - 3, abs=0.02)
    assert P.otsu(np.full(100, 2.0)) == 2.0  # nothing above it
    assert np.isnan(P.otsu(np.array([0.0, 1.0, np.nan])))


def test_the_space_between_particles_is_not_filled_as_a_hole():
    shape = (24, 80, 80)
    z, y, x = np.indices(shape)
    ring = [(12, 40 + int(20 * np.sin(a)), 40 + int(20 * np.cos(a))) for a in np.linspace(0, 2 * np.pi, 9)[:-1]]
    v = _balls(shape, ring, [7] * 8)                           # eight balls walling a gap of about 26 voxels
    v = ndimage.gaussian_filter(v, 1.0)
    r = P.segment_volume(v, VX, np.ones(shape[1:], bool))
    assert r["labels"][12, 40, 40] == 0


@pytest.mark.slow
def test_a_known_turn_and_shift_are_found_and_other_particles_are_not_the_same_region():
    rng = np.random.default_rng(1)
    shape = (40, 160, 160)
    cs = [(rng.integers(12, 28), rng.integers(20, 140), rng.integers(20, 140)) for _ in range(60)]
    a = (ndimage.gaussian_filter(_balls(shape, cs, rng.integers(3, 8, 60)), 0.8) > 0.5).astype(np.float32)
    b = ndimage.shift(ndimage.rotate(a, 0.6, axes=(1, 2), reshape=False, order=1), (2.0, -3.5, 4.25), order=1)
    reg = P.register_masks(a, (b > 0.5).astype(np.float32), 1.5)
    on = ndimage.map_coordinates((b > 0.5).astype(np.float32), reg["coords"], order=1)
    assert np.corrcoef(on.ravel(), a.ravel())[0, 1] > 0.9
    assert np.median(reg["tile_r"]) > 0.8
    cs2 = [(rng.integers(12, 28), rng.integers(20, 140), rng.integers(20, 140)) for _ in range(60)]
    c = (ndimage.gaussian_filter(_balls(shape, cs2, rng.integers(3, 8, 60)), 0.8) > 0.5).astype(np.float32)
    assert np.median(P.register_masks(a, c, 1.5)["tile_r"]) < 0.5


def test_a_particle_shift_is_found_to_a_twentieth_of_a_voxel():
    rng = np.random.default_rng(2)
    A = ndimage.gaussian_filter(rng.normal(size=(30, 30, 30)), 1.5).astype(np.float32)
    true = np.array([0.4, -1.3, 0.75])
    B = ndimage.shift(A, true, order=3, mode="nearest")
    m = np.zeros(A.shape, bool)
    m[8:22, 8:22, 8:22] = True
    d, c = P.particle_shift(A, B, m)
    assert np.abs(d - true).max() < 0.05 and c > 0.5


def test_the_common_deformation_is_taken_out_and_a_lone_mover_stays():
    rng = np.random.default_rng(3)
    pos = rng.uniform(0, 200, (400, 2))
    disp = np.c_[0.01 * pos[:, 0], -0.005 * pos[:, 1], np.full(400, 0.2)]     # a smooth field
    disp[7] += [0.0, 0.5, 0.0]
    com = P.collective(pos, disp, np.ones(400, bool), 15.0, 45.0)
    own = np.linalg.norm(disp - com, axis=1)
    ok = np.isfinite(own)
    assert np.median(own[ok]) < 0.05 and own[7] > 0.4


def test_a_segmentation_is_read_where_the_stacks_box_lies_in_its_volume():
    # Balls of the volume's far corner, where the stack's box is; others fill the corner at its origin.
    far, near = [(12, 62, 60), (12, 80, 84), (12, 64, 82)], [(12, 14, 30), (12, 34, 12), (12, 30, 36)]
    lab = ndimage.label(_balls((24, 96, 96), far + near, [7, 6, 5, 6, 7, 5]))[0].astype(np.int32)
    box = (slice(None), slice(48, 96), slice(48, 96))
    field = np.zeros(lab.shape[1:], np.uint8)
    field[:, :78] = 1  # the segmentation looked for particles to x 78 of its volume, 30 of the box
    got, solid, looked, reg = P.labels_on({}, {"labels": lab, "solid": lab > 0, "field": field}, lab[box] > 0, (48, 48), 1, 0.2, None)
    assert reg["overlap"][1] > 0.95 and (got == lab[box]).mean() > 0.99
    np.testing.assert_array_equal(solid, got > 0)
    assert looked[:, 2:-2, 2:29].all() and not looked[:, :, 32:].any()


def test_the_edge_is_read_against_the_particles_own_contrast():
    # Mean of particles 1-4 at three energies: NCM; NCM at a fifth of the contrast
    # (small, blurred); no edge (debris); no contrast below the edge.
    E = np.array([8335.0, 8350.0, 8365.0])
    m = np.array([[1.0, 1.8, 2.0], [0.2, 0.36, 0.4], [1.0, 1.02, 0.95], [-0.1, 0.2, 0.3]])
    core = np.repeat(np.arange(1, 5, dtype=np.int32), 5)[None, None]
    C = {float(e): m[core[0, 0] - 1, i][None, None].astype(np.float32) for i, e in enumerate(E)}
    sp = P.spectra(E, C, core, np.arange(1, 5))
    assert sp["edge"][:2] == pytest.approx([1.0, 1.0]) and sp["index"][:2] == pytest.approx([0.8, 0.8])
    assert sp["edge"][2] < 0 and np.isnan([sp["index"][2], sp["e05"][2], sp["e08"][2]]).all()
    assert np.isnan(sp["edge"][3])


def test_even_odd_and_excluded_frames(tmp_path):
    src = tmp_path / "s.h5"
    th = np.arange(0, 360, 0.5)
    with h5py.File(src, "w") as f:
        f["exchange/data"] = np.arange(th.size)[:, None, None] * np.ones((1, 2, 3), "u2")
        f["exchange/theta"] = th
        f["exchange/data_white"] = np.ones((1, 2, 3), "u2")
        f.create_group("tomo_pal").attrs["binning"] = 4
    kept, of = frame_subset(src, tmp_path / "e.h5", "even", [])
    assert (kept, of) == (360, 720)
    with h5py.File(tmp_path / "e.h5", "r") as f:
        assert f["exchange/theta"][1] == 1.0 and f["exchange/data"][1, 0, 0] == 2 and f["exchange/data_white"].shape == (1, 2, 3)
        assert f["tomo_pal"].attrs["binning"] == 4
    # A step scan closes at first + 360: that projection is in neither half, as recon.split has it.
    step = tmp_path / "step.h5"
    with h5py.File(step, "w") as f:
        f["exchange/data"] = np.zeros((17, 2, 3), "u2")
        f["exchange/theta"] = np.arange(17) * 22.5
    assert frame_subset(step, tmp_path / "se.h5", "even", []) == (8, 17)
    assert frame_subset(step, tmp_path / "so.h5", "odd", []) == (8, 17)
    assert frame_subset(step, tmp_path / "sa.h5", "all", []) == (17, 17)
    with h5py.File(tmp_path / "se.h5", "r") as f:
        assert f["exchange/theta"][-1] == 315.0
    kept, _ = frame_subset(src, tmp_path / "x.h5", "all", [(54.0, 68.0), (150.0, 163.0)])
    with h5py.File(tmp_path / "x.h5", "r") as f:
        t = f["exchange/theta"][()]
    assert kept == 720 - 29 - 27 and not ((t >= 54) & (t <= 68)).any()
    # A window through 0 leaves out both its ends' projections.
    kept, _ = frame_subset(src, tmp_path / "w.h5", "all", [(350.0, 10.0)])
    with h5py.File(tmp_path / "w.h5", "r") as f:
        t = f["exchange/theta"][()]
    assert kept == 720 - 41 and t.min() == 10.5 and t.max() == 349.5


@pytest.mark.slow
def test_the_ops_follow_the_particles_of_a_series_into_itself(stacked, run_job, monkeypatch):
    """The test stack's ball and bead: segmented, tabled, and paired with the
    same series: the same region, no change, no motion. The speck not every
    projection saw is left out of the structure."""
    p, box = stacked
    *_, density, _ = _model()
    density = density - 1 / (1 + np.exp(2 * (_speck() - 3)))
    src = p.work_dir / "structure.h5"
    with h5py.File(src, "w") as f:
        f["exchange/data"] = density.astype("f4")
    seg = run_job(p, "particles.segment", {"volume": str(src), "voxel_um": VX, "z": (0, density.shape[0]), "field_frac": 1.0, "pore_min_d_um": 3.0})
    assert seg.particles == 2 and seg.hollow == 1
    # Two particles in the volume: their level read from Otsu's mask, and the stack's particle mask starts from it too.
    assert seg.by_otsu
    started, stack = [], P.corrected_stack
    took = lambda *a, **k: k["by_otsu"] if "by_otsu" in k else a[4] if len(a) > 4 else False  # noqa: E731
    monkeypatch.setattr(P, "corrected_stack", lambda *a, **k: started.append(took(*a, **k)) or stack(*a, **k))
    tab = run_job(p, "particles.table", {"series": "s", "segmentation": seg.artifacts[0], "voxel_um": VX, "bg_um": 3.0})
    assert tab.by_otsu and started == [True]
    # The bead, thirty core voxels, shows the ball's edge.
    assert tab.particles == tab.ncm == 2 and tab.overlap > 0.8
    # Not s_particles.h5, which is chem.particles'.
    assert tab.artifacts == [str(p.work_dir / "artifacts/s_particle_table.h5")]
    with pytest.raises(Refused, match="structure_segmentation.h5 is not a table of particles.table"):
        run_job(p, "particles.pair", {"table": seg.artifacts[0], "series_b": "s"})
    # A table holds voxel_um, labels and solid as a segmentation does; refused at its submit.
    with pytest.raises(Refused, match="s_particle_table.h5 is particles.table's file, not a segmentation of particles.segment"):
        dispatch.validate(REGISTRY["particles.table"], {"series": "s", "segmentation": tab.artifacts[0], "voxel_um": VX, "overwrite": True}, p)
    with h5py.File(tab.artifacts[0], "r") as f:
        assert f["labels"].shape == f["ncm"].shape and set(np.unique(f["labels"][()])) == {0, 1, 2}
        assert f["field"].shape == f["labels"].shape and f["field"][()].any() and not f["field"][()].all()  # the disc leaves the corners out
    pr = run_job(p, "particles.pair", {"table": tab.artifacts[0], "series_b": "s", "turn_max_deg": 0.5})
    assert len(started) > 1 and all(x is True for x in started)
    assert pr.same_region and pr.particles == tab.ncm and pr.artifacts == [str(p.work_dir / "artifacts/s_s_pair.h5")]
    old = p.work_dir / "artifacts/s_particles.h5"
    shutil.copy(tab.artifacts[0], old)
    assert P._pair_out(P.PairParams(table=str(old), series_b="s"), p) == {"out": "artifacts/s_s_pair.h5"}
    assert abs(pr.d_index_median) < 1e-3
    if pr.motion_median_um is not None:
        assert pr.motion_median_um < 0.02
    # The field radius is from the reconstruction's middle, not the stack's.
    with h5py.File(pr.artifacts[0], "r") as f:
        y, x, r = f["y"][()], f["x"][()], f["r_um"][()]
    np.testing.assert_allclose(r, np.hypot(y + box[1][0] - 31.5, x + box[2][0] - 31.5) * VX)


@pytest.mark.slow
def test_a_pair_is_refused_on_other_energies_or_a_table_of_an_earlier_stack(stacked, run_job):
    p, _ = stacked
    *_, density, _ = _model()
    src = p.work_dir / "structure.h5"
    with h5py.File(src, "w") as f:
        f["exchange/data"] = (density - 1 / (1 + np.exp(2 * (_speck() - 3)))).astype("f4")
    seg = run_job(p, "particles.segment", {"volume": str(src), "voxel_um": VX, "z": (0, density.shape[0]), "field_frac": 1.0, "pore_min_d_um": 3.0})
    tab = run_job(p, "particles.table", {"series": "s", "segmentation": seg.artifacts[0], "voxel_um": VX, "bg_um": 3.0}).artifacts[0]
    other = p.work_dir / "other.h5"
    shutil.copy(tab, other)
    with h5py.File(other, "a") as f:
        meta = json.loads(f.attrs["meta"])
        meta["energies"][0] += 1.0
        f.attrs["meta"] = json.dumps(meta)
    # Refused at its submit, as a job.
    op = REGISTRY["particles.pair"]
    with pytest.raises(Refused, match="series s's energies are not series s's"):
        dispatch.validate(op, {"table": str(other), "series_b": "s"}, p)
    with h5py.File(other, "a") as f:
        f["ok"][...] = False
    with pytest.raises(Refused, match="other.h5 has no NCM particle to follow"):
        dispatch.validate(op, {"table": str(other), "series_b": "s"}, p)
    with pytest.raises(Refused, match="series t has no stack: stack it with energy.stack"):
        dispatch.validate(op, {"table": tab, "series_b": "t"}, p)
    run_job(p, "energy.stack", {"series": "s", "overwrite": True})
    with pytest.raises(Refused, match="is of an earlier stack of series s: table it again with particles.table"):
        dispatch.validate(op, {"table": tab, "series_b": "s"}, p)
    (p.work_dir / "artifacts/s_stack.h5").unlink()
    with pytest.raises(Refused, match="series s has no stack: stack it with energy.stack"):
        dispatch.validate(REGISTRY["particles.table"], {"series": "s", "segmentation": seg.artifacts[0], "voxel_um": VX, "overwrite": True}, p)


@pytest.mark.slow
def test_a_table_and_a_pair_are_submitted_with_files_named_from_the_work_directory(stacked, run_job, tmp_path, monkeypatch):
    p, _ = stacked
    *_, density, _ = _model()
    src = p.work_dir / "structure.h5"
    with h5py.File(src, "w") as f:
        f["exchange/data"] = (density - 1 / (1 + np.exp(2 * (_speck() - 3)))).astype("f4")
    seg = run_job(p, "particles.segment", {"volume": str(src), "voxel_um": VX, "z": (0, density.shape[0]), "field_frac": 1.0, "pore_min_d_um": 3.0})
    tab = run_job(p, "particles.table", {"series": "s", "segmentation": seg.artifacts[0], "voxel_um": VX, "bg_um": 3.0}).artifacts[0]
    monkeypatch.chdir(tmp_path)
    t = dispatch.validate(REGISTRY["particles.table"], {"series": "s", "segmentation": "artifacts/structure_segmentation.h5", "voxel_um": VX, "overwrite": True}, p)
    assert t.segmentation == seg.artifacts[0]
    assert dispatch.validate(REGISTRY["particles.pair"], {"table": "artifacts/s_particle_table.h5", "series_b": "s"}, p).table == tab


def test_a_table_is_refused_a_file_that_is_no_segmentation(project):
    dispatch.run("project.workflow", {"kind": "lamino", "xanes": True}, project=project, caller="cli")
    bare = project.work_dir / "x_particles.h5"
    with h5py.File(bare, "w") as f:
        f["labels"] = np.zeros((2, 2, 2), np.int32)
    with pytest.raises(Refused, match="x_particles.h5 is not a segmentation of particles.segment"):
        dispatch.validate(REGISTRY["particles.table"], {"series": "s", "segmentation": str(bare), "voxel_um": VX}, project)


def test_a_segment_is_refused_slices_past_the_volume(project):
    vol = project.work_dir / "v.h5"
    with h5py.File(vol, "w") as f:
        f["exchange/data"] = np.zeros((6, 8, 8), np.float32)
    op = REGISTRY["particles.segment"]
    for z in ((10, 12), (4, 7)):
        with pytest.raises(Refused, match=rf"slices \[{z[0]}, {z[1]}\) are outside the 6-slice volume"):
            dispatch.validate(op, {"volume": str(vol), "voxel_um": VX, "z": z}, project)
    assert dispatch.validate(op, {"volume": str(vol), "voxel_um": VX, "z": (0, 6)}, project).z == (0, 6)


def test_a_particle_with_no_core_voxel_has_spectra_of_none():
    # The highest label's particle lies outside the core, here all of it.
    core = np.zeros((4, 4, 4), np.int32)
    core[0, 0, 0] = 1
    E = np.array([8330.0, 8340.0])
    C = {8330.0: np.ones((4, 4, 4), np.float32), 8340.0: np.full((4, 4, 4), 2, np.float32)}
    with np.errstate(invalid="ignore"):
        s = P.spectra(E, C, core, np.array([1, 2]))
    assert list(s["n_core"]) == [1, 0] and s["jump"][0] == 1 and np.isnan(s["jump"][1])

