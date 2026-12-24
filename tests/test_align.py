import json
import os
import re
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from conftest import JOB_S, band_at, phantom
from pydantic import ValidationError
from scipy import ndimage

from tomo_pal import Exists, Refused, _core, dispatch, dxchange, jobs, scans
from tomo_pal import project as project_file
from tomo_pal.artifacts import load_h5, save_h5
from tomo_pal.ops import REGISTRY, align, curve
from tomo_pal.project import Project, ZBand


def _scan(project, tag, theta, shape=(8, 16)):
    path = project.work_dir / f"{tag}.h5"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f["exchange/data"] = rng.integers(400, 600, (len(theta), *shape)).astype("u2")
        f["exchange/data_white"] = np.full((1, *shape), 1000, "u2")
        f["exchange/data_dark"] = np.zeros((1, *shape), "u2")
        f["exchange/theta"] = np.asarray(theta, "f4")
    run(project, "scan.adopt", tag=tag, h5=str(path), bin=2, kind="step")


def _phantom_scan(project, tag, theta, center, bin=2):
    path = phantom(project.work_dir / f"{tag}.h5", theta, center)
    run(project, "scan.adopt", tag=tag, h5=str(path), bin=bin, kind="step")


def run(project, name, caller="cli", **params):
    return dispatch.run(name, params, project=project, caller=caller)


def _group(project, tags, center_px=None, **fields):
    """Scans `tags` in group m, each at `center_px`, with the group's `fields`."""
    run(project, "scan.assign_group", tags=tags, group="m")

    def set_(f):
        for t in tags:
            f.find_scan(t).center_px = center_px
        for k, v in fields.items():
            setattr(f.group[0], k, v)

    project.commit(set_)


def test_rings_refuse_a_half_turn(project):
    _scan(project, "h", [0, 45, 90, 135])
    with pytest.raises(Refused, match="h is a half turn: its rings are open arcs"):
        run(project, "align.rings", tag="h")


@pytest.mark.gpu
def test_a_sweep_scores_a_z_band_of_another_binning_carried_to_its_own(project):
    _scan(project, "s", [0, 90, 180, 270])
    _group(project, ["s"], z_band=ZBand(z=(2, 6), bin=4, tilt_deg=20.0, depth=10))
    # Bin-4 rows 2..6 are bin-2 rows 4..13 of a volume 20 deep.
    r = run(project, "align.center_sweep", tag="s", center_px=15.5)
    assert (r.bin, r.scored) == (2, band_at((4, 13), 20, 20.0, 20.0, r.depth))


def test_geometry_loop_refuses_even_points_before_its_first_curve(project):
    _scan(project, "s", [0, 90, 180, 270])
    op = REGISTRY["align.geometry_loop"]
    ctx = dispatch.Context(project, "cli", lambda f, m: None, _core.CancelToken())

    def loop(**more):
        # The op itself, as a job runs it once it holds a GPU; s.h5 stands for a volume the refusal does not read.
        return op.fn(ctx, dispatch.validate(op, {"tag": "s", "volume": "s.h5", "new_tag": "s2", **more}, project))

    with pytest.raises(ValidationError, match="points\n.*must be odd: the range is the cycle's value and as many either side"):
        loop(points=4)
    assert project.reload().find_scan("s2") is None and not (project.work_dir / "final_s2_bin2.h5").exists()
    assert not (project.work_dir / "h5").exists() and not (project.work_dir / "artifacts").exists()


def test_an_overwriting_geometry_loop_its_first_curve_refuses_removes_none_of_an_earlier_runs_files(project):
    _scan(project, "s", [0, 90, 180, 270])
    earlier = project.work_dir / "artifacts/s2_cycle2-curve.h5"
    earlier.parent.mkdir()
    earlier.touch()
    op = REGISTRY["align.geometry_loop"]
    ctx = dispatch.Context(project, "cli", lambda f, m: None, _core.CancelToken())
    # s.h5 stands for a volume without provenance: cycle 1's climb refuses it before it reads a frame.
    p = dispatch.validate(op, {"tag": "s", "volume": "s.h5", "new_tag": "s2", "overwrite": True}, project)
    with pytest.raises(Refused, match="s.h5 has no provenance: the climb starts at its center and tilt"):
        op.fn(ctx, p)
    assert earlier.exists() and project.reload().find_scan("s2") is None


def test_the_curve_ops_refuse_a_scan_whose_angles_do_not_increase(project):
    # A full turn in decreasing angles: its half-turn partners and its curve's angles read backwards.
    _scan(project, "s", 360.0 - np.arange(16) * 22.5)
    run(project, "project.workflow", kind="tomo", xanes=False)
    with h5py.File(project.work_dir / "v.h5", "w") as f:
        f["exchange/data"] = np.zeros((8, 16, 16), "f4")
        f.create_group("tomo_pal/provenance").attrs.update(tag="s", bin=2, kind="tomo", center_px=16.5)
    ctx = dispatch.Context(project, "cli", lambda f, m: None, _core.CancelToken())
    for name in ("align.curve_climb", "align.curve_holdout", "align.curve_loop"):
        op = REGISTRY[name]
        p = dispatch.validate(op, {"tag": "s", "volume": "v.h5", "new_tag": "n"}, project)
        with pytest.raises(Refused, match="^scan s: the angles do not increase$"):
            op.fn(ctx, p)
    assert [s.tag for s in project.reload().scan] == ["s"]


def test_a_geometry_loops_files_and_its_curve_loops_are_no_other_scans(project):
    _scan(project, "a", [0.0, 90, 180, 270])
    save_h5(project.work_dir / "c.h5", {"tag": "a"}, theta_deg=np.zeros(4))
    artifacts = project.work_dir / "artifacts"
    artifacts.mkdir()
    # Scan g_cycle2's climb curve, g_cycle1's curve loop planes, g_curve7's round, and scan g's measured curve.
    climbed = dispatch.resolve(REGISTRY["align.curve_climb"], {"tag": "a", "volume": "c.h5", "new_tag": "g_cycle2"}, project)
    theirs = [Path(climbed.curve_out).name, "g_cycle1_rounds.h5", "g_curve7_curve3.h5", "g_curve_c5_0a1b2c.h5"]
    for name in theirs:
        (artifacts / name).touch()
    dispatch.validate(REGISTRY["align.geometry_loop"], {"tag": "a", "volume": "c.h5", "new_tag": "g", "method": "rounds"}, project)
    (artifacts / "g_curve7.h5").touch()
    left = curve._left(project, "g", r"curve\d+", (), None)
    assert [q.name for q in curve._loop_written(project, "g", 3, False, True, None, left) if q.exists()] == ["g_curve7.h5"]
    curve._clear_left(project, curve._left(project, "g", curve._GEOMETRY_NAMES, (), None), ())
    assert sorted(q.name for q in artifacts.iterdir()) == sorted(theirs)


@pytest.mark.gpu
def test_sweep_scores_the_z_band_by_its_mean(project):
    _scan(project, "s", [0, 90, 180, 270])
    one = run(project, "align.center_sweep", tag="s", center_px=15.5, half_width_px=2)
    assert one.scored == (one.slice, one.slice)
    _group(project, ["s"], z_band=ZBand(z=(1, 3), bin=2, tilt_deg=20.0, depth=one.depth))
    r = run(project, "align.center_sweep", tag="s", center_px=15.5, half_width_px=2)
    assert (r.scored, r.slice) == ((1, 3), 2)
    by_slice = [run(project, "align.center_sweep", tag="s", center_px=15.5, half_width_px=2, slice=z) for z in (1, 2, 3)]
    assert [x.slice for x in by_slice] == [1, 2, 3] and all(x.scored == (1, 3) for x in by_slice)
    assert by_slice[0].focus == pytest.approx(r.focus, rel=1e-6)
    assert not np.allclose(by_slice[0].arrays["frames"], by_slice[2].arrays["frames"])
    assert r.focus != pytest.approx(one.focus, rel=1e-3)


@pytest.mark.gpu
def test_a_tomo_sweep_without_a_center_sweeps_about_vos_estimate_in_parallel_beam(project):
    # Axis at column 60.5 of the bin-2 h5: full-resolution 121.5.
    _phantom_scan(project, "s", np.arange(180) * 2.0, 60.5)
    run(project, "project.workflow", kind="tomo", xanes=False)
    r = run(project, "align.center_sweep", tag="s", half_width_px=4)
    assert (r.center_from, r.tilt_deg, r.depth, r.slice, r.scored) == ("vo", None, 8, 4, (4, 4))
    assert r.candidates_px[len(r.candidates_px) // 2] == pytest.approx(121.5, abs=0.02)
    assert run(project, "align.center_sweep", tag="s", center_px=15.5, half_width_px=2).center_from == "params"


@pytest.mark.gpu
def test_a_sweep_at_a_coarser_bin_reconstructs_binned_on_the_same_full_resolution_grid(project):
    # Axis at column 60.5 of the bin-2 h5: full-resolution 121.5.
    _phantom_scan(project, "s", np.arange(180) * 2.0, 60.5)
    run(project, "project.workflow", kind="tomo", xanes=False)
    own = run(project, "align.center_sweep", tag="s", center_px=121.5, half_width_px=8, step_px=2)
    r = run(project, "align.center_sweep", tag="s", center_px=121.5, half_width_px=8, step_px=2, bin=4)
    assert (own.bin, own.depth, r.bin, r.depth, r.arrays["frames"].shape) == (2, 8, 4, 4, (9, 64, 64))
    assert r.candidates_px == pytest.approx(own.candidates_px)
    assert (r.verdict.kind, r.verdict.center_px) == ("resolved", pytest.approx(121.5))
    for b in (1, 3):
        with pytest.raises(Refused, match="scan s is bin 2: bin must be a multiple of it"):
            run(project, "align.center_sweep", tag="s", center_px=121.5, bin=b)


@pytest.mark.gpu
def test_a_sweep_of_a_bin_1_scan_reconstructs_at_bin_2_unless_told(project):
    # Noise hides the sample of a scan whose pixels are finer than what it resolves.
    _phantom_scan(project, "s", np.arange(180) * 2.0, 60.5, bin=1)
    run(project, "project.workflow", kind="tomo", xanes=False)
    r = run(project, "align.center_sweep", tag="s", center_px=60.5, half_width_px=8, step_px=2)
    own = run(project, "align.center_sweep", tag="s", center_px=60.5, half_width_px=8, step_px=2, bin=1)
    assert (r.bin, own.bin, 2 * r.depth) == (2, 1, own.depth)
    assert r.candidates_px == pytest.approx(own.candidates_px)
    assert (r.verdict.kind, r.verdict.center_px) == ("resolved", pytest.approx(60.5))


@pytest.mark.gpu
def test_a_sweep_at_the_binning_its_z_band_was_read_at_scores_the_band(project):
    _scan(project, "s", [0, 90, 180, 270])
    _group(project, ["s"], z_band=ZBand(z=(2, 6), bin=4, tilt_deg=20.0, depth=10))
    r = run(project, "align.center_sweep", tag="s", center_px=15.5, bin=4)
    assert (r.bin, r.scored) == (4, band_at((2, 6), 10, 20.0, 20.0, r.depth))


def test_a_tomo_center_estimate_reads_the_axis_in_full_resolution_columns(project):
    _phantom_scan(project, "s", np.arange(180) * 2.0, 60.5)
    run(project, "project.workflow", kind="tomo", xanes=False)
    vo = run(project, "align.center_estimate", tag="s")
    assert (vo.method, vo.slices, vo.pair_deg) == ("vo", (0, 7), None)
    assert vo.center_px == pytest.approx(121.5, abs=0.02)
    _group(project, ["s"], z_band=ZBand(z=(2, 5), bin=2, depth=8))
    entropy = run(project, "align.center_estimate", tag="s", method="entropy")
    assert entropy.slices == (2, 5) and entropy.center_px == pytest.approx(121.5, abs=0.5)
    pc = run(project, "align.center_estimate", tag="s", method="pc")
    assert (pc.slices, pc.pair_deg) == (None, (0.0, 180.0)) and pc.center_px == pytest.approx(121.5, abs=0.5)


def test_a_center_estimate_is_for_tomo_and_pc_needs_a_projection_opposite_the_first(project):
    # A step and a half of 180° is near enough: 170° is, 160° is not.
    _phantom_scan(project, "near", np.arange(18) * 10.0, 60.5)
    _phantom_scan(project, "far", np.arange(17) * 10.0, 60.5)
    with pytest.raises(Refused, match="align.center_estimate is for a tomo project; this one is lamino"):
        run(project, "align.center_estimate", tag="near")
    run(project, "project.workflow", kind="tomo", xanes=False)
    assert run(project, "align.center_estimate", tag="near", method="pc").pair_deg == (0.0, 170.0)
    with pytest.raises(Refused, match="scan far has no projection 180° from its first \\(0°\\): the nearest is 160°"):
        run(project, "align.center_estimate", tag="far", method="pc")


@pytest.mark.gpu
def test_center_halves_finds_the_axis_where_one_pair_misses_it(project, run_job):
    # A full turn about column 60.5 (full resolution 121.5), its first
    # projection taken with the sample 3 px off: the pair through it reads
    # the axis 1.5 px off, the two half turns agree at the axis.
    theta = np.arange(360) * 1.0
    path = phantom(project.work_dir / "s.h5", theta, 60.5)
    off = phantom(project.work_dir / "off.h5", theta[:1], 63.5)
    with h5py.File(path, "r+") as f, h5py.File(off, "r") as g:
        f["exchange/data"][0] = g["exchange/data"][0]
    run(project, "scan.adopt", tag="s", h5=str(path), bin=2, kind="step")
    run(project, "project.workflow", kind="tomo", xanes=False)
    pc = run(project, "align.center_estimate", tag="s", method="pc")
    assert pc.center_px == pytest.approx(124.5, abs=0.5)
    shown = []
    r = run_job(project, "align.center_halves", {"tag": "s"}, progress=lambda at, m: shown.append((at, m)))
    assert (r.method, r.start_from, r.slices) == ("halves", "pc", (0, 7))
    # Five centers and no move: the bar skips the four moves' 20 and shows the fine grid's six new of seven at 25-31 of 32.
    centers = [at for at, m in shown if m.startswith("center")]
    assert len(centers) == len(r.candidates_px) == 11 and centers == sorted(centers)
    np.testing.assert_allclose(centers, 0.1 + 0.85 * np.array([0, 1, 2, 3, 4, 25, 26, 27, 29, 30, 31]) / 32)
    assert r.start_px == pc.center_px and r.center_px == pytest.approx(121.5, abs=0.5)
    assert r.agreement[r.candidates_px.index(r.center_px)] == max(r.agreement) > r.agreement_at_start
    assert r.trustworthy
    _, kept = load_h5(r.artifacts[0])
    assert kept["candidates_px"].tolist() == r.candidates_px and kept["agreement"].tolist() == r.agreement
    # From a stated start 6 px off it walks past the first grid's edge to the same axis.
    far = run_job(project, "align.center_halves", {"tag": "s", "center_px": 127.5, "search_px": 2})
    assert far.start_from == "params" and far.center_px == pytest.approx(r.center_px, abs=0.01)
    assert min(far.candidates_px) < 125.5
    # A scan binned 16 is searched two of its pixels a side, not search_px / 16.
    copy = shutil.copy(path, project.work_dir / "b.h5")
    run(project, "scan.adopt", tag="b", h5=str(copy), bin=16, kind="step")
    b = run_job(project, "align.center_halves", {"tag": "b", "center_px": 63.5 * 16 + 7.5})
    assert b.center_px == pytest.approx(60.5 * 16 + 7.5, abs=4)


@pytest.mark.gpu
def test_center_halves_does_not_trust_halves_that_hold_different_objects(project, run_job):
    # The second half turn sees the sample 24 px over and flipped in depth: no
    # center makes the halves alike.
    theta = np.arange(360) * 1.0
    path = phantom(project.work_dir / "s.h5", theta, 60.5)
    other = phantom(project.work_dir / "o.h5", theta + 180, 84.5)
    with h5py.File(path, "r+") as f, h5py.File(other, "r") as g:
        f["exchange/data"][180:] = g["exchange/data"][180:]
    run(project, "scan.adopt", tag="s", h5=str(path), bin=2, kind="step")
    run(project, "project.workflow", kind="tomo", xanes=False)
    r = run_job(project, "align.center_halves", {"tag": "s", "center_px": 121.5})
    assert not r.trustworthy and max(r.agreement) < 0.3


@pytest.mark.gpu
def test_center_halves_refuses_slices_with_nothing_in_them(project, run_job):
    path = phantom(project.work_dir / "e.h5", np.arange(360) * 1.0, 60.5)
    with h5py.File(path, "r+") as f:
        f["exchange/data"][...] = 10000
    run(project, "scan.adopt", tag="e", h5=str(path), bin=2, kind="step")
    run(project, "project.workflow", kind="tomo", xanes=False)
    with pytest.raises(Refused, match="scan e: a half turn's slices 0-7 are flat"):
        run_job(project, "align.center_halves", {"tag": "e", "center_px": 121.5})


@pytest.mark.gpu
def test_center_halves_refuses_a_half_turn(project, run_job):
    _phantom_scan(project, "h", np.arange(180) * 1.0, 60.5)
    run(project, "project.workflow", kind="tomo", xanes=False)
    with pytest.raises(Refused, match="scan h covers 179°: two half turns need a full turn"):
        run_job(project, "align.center_halves", {"tag": "h"})


def test_center_halves_and_the_angle_sweep_refuse_a_recipe_at_submit(project):
    _scan(project, "s", np.arange(16) * 22.5)
    run(project, "project.workflow", kind="tomo", xanes=False)
    _group(project, ["s"], center_px=15.5)
    halves, sweep = REGISTRY["align.center_halves"], REGISTRY["align.angle_sweep"]
    with pytest.raises(Refused, match="Tomo-Pal sets rotation_axis itself"):
        dispatch.validate(halves, {"tag": "s", "recipe": {"rotation_axis": 3.0}}, project)
    with pytest.raises(Refused, match="tomoxide Config has no field filter"):
        dispatch.validate(halves, {"tag": "s", "recipe": {"filter": "shepp"}}, project)
    project.commit(lambda f: f.recon.update(save_format="h5"))
    for op in (halves, sweep):
        with pytest.raises(Refused, match="Tomo-Pal sets save_format itself"):
            dispatch.validate(op, {"tag": "s"}, project)
    # A recipe given is the halves' own: the project's is not read.
    assert dispatch.validate(halves, {"tag": "s", "recipe": {"algorithm": "fourierrec"}}, project).recipe == {"algorithm": "fourierrec"}
    # Nor the [recon] as this object last read it: as the file has it now.
    Project(project.path).commit(lambda f: f.recon.update(rotation_axis=1))
    for op in (halves, sweep):
        with pytest.raises(Refused, match="Tomo-Pal sets rotation_axis itself"):
            dispatch.validate(op, {"tag": "s"}, project)


def test_every_op_that_reconstructs_at_a_tilt_refuses_ring_removal_at_submit(project, monkeypatch):
    # Submit refuses a GPU op first on a core without CUDA; nothing here runs.
    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: True)
    theta = np.arange(16) * 22.5
    _scan(project, "s", theta)
    _group(project, ["s"], center_px=15.5)
    # No provenance: the curve ops start at the project's [recon].
    save_h5(project.work_dir / "c.h5", {"tag": "s", "next_center_px": 16.5, "tilt_deg": 20.0}, theta_deg=theta, dy_px=np.zeros(16), dx_px=np.zeros(16))
    curve_ops = [
        ("align.curve_loop", {"volume": "c.h5", "new_tag": "n"}),
        ("align.curve_climb", {"volume": "c.h5", "new_tag": "n"}),
        ("align.curve_holdout", {"volume": "c.h5", "new_tag": "n"}),
    ]
    tilted = [
        ("align.angle_sweep", {}),
        ("align.roll_apply", {"curve": "c.h5", "new_tag": "n", "roll_deg": 0.0}),
        ("align.geometry_loop", {"volume": "c.h5", "new_tag": "n"}),
        *curve_ops,
    ]
    with pytest.raises(Refused, match="remove_ring is not supported with a laminography tilt"):
        jobs.submit(project, "align.roll_apply", {"tag": "s", "curve": "c.h5", "new_tag": "n", "roll_deg": 0.0, "recipe": {"remove_ring": True}}, "cli")
    # Another process sets it: each submit reads the file as it is now.
    Project(project.path).commit(lambda f: f.recon.update(remove_ring=True))
    for name, more in tilted:
        with pytest.raises(Refused, match="remove_ring is not supported with a laminography tilt"):
            jobs.submit(project, name, {"tag": "s", **more}, "cli")
    # A volume whose recipe cannot be read is refused as well.
    (project.work_dir / "x.h5").touch()
    with pytest.raises(Refused, match="x.h5 does not read as an h5 volume"):
        jobs.submit(project, "align.curve_climb", {"tag": "s", "volume": "x.h5", "new_tag": "n"}, "cli")
    assert jobs.list_(project) == []
    # In parallel beam the rings are removed.
    run(project, "project.workflow", kind="tomo", xanes=False)
    for name, more in [("align.angle_sweep", {}), *curve_ops]:
        dispatch.validate(REGISTRY[name], {"tag": "s", **more}, project)


@pytest.mark.gpu
def test_a_tomo_center_compare_scores_only_the_bands_rows_in_parallel_beam(project, run_job):
    _scan(project, "s", np.arange(16) * 22.5, shape=(8, 32))
    run(project, "project.workflow", kind="tomo", xanes=False)
    _group(project, ["s"], z_band=ZBand(z=(2, 5), bin=2, depth=8))
    r = run_job(project, "align.center_compare", {"tag": "s", "centers_px": [62.0, 64.0]})
    assert r.tilt_deg is None
    assert re.search(r"artifacts/s_centers_62-64_[0-9a-f]{6}\.h5$", r.artifacts[0])
    assert [(c.band, c.slice) for c in r.centers] == [((2, 5), 3), ((2, 5), 3)]
    meta, arrays = load_h5(r.artifacts[0])
    assert meta["tilt_deg"] is None and arrays["layer"].shape == (2, 32, 32)
    f = arrays["focus_by_z"]
    assert f.shape == (2, 8) and np.isfinite(f[:, 2:6]).all() and np.isnan(f[:, [0, 1, 6, 7]]).all()
    for c, by_z in zip(r.centers, f):
        assert c.focus == pytest.approx(by_z[2:6].mean()) and c.z_peak == 2 + int(np.argmax(by_z[2:6]))


def test_tilt_scan_without_a_center_and_a_tomo_compare_at_a_tilt_are_refused_at_submit(project, monkeypatch):
    # Submit refuses a GPU op first on a core without CUDA; nothing here runs.
    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: True)
    _scan(project, "s", [0, 90, 180, 270])
    with pytest.raises(Refused, match="s has no decided center"):
        jobs.submit(project, "align.tilt_scan", {"tag": "s"}, caller="cli")
    # Queued without them, the center and tilt are read as the job runs.
    project.commit(lambda f: setattr(f.find_scan("s"), "center_px", 31.0))
    assert dispatch.validate(REGISTRY["align.tilt_scan"], {"tag": "s"}, project).center_px is None
    assert dispatch.validate(REGISTRY["align.center_compare"], {"tag": "s", "centers_px": [31.0, 32.0]}, project).tilt_deg is None
    run(project, "project.workflow", kind="tomo", xanes=False)
    with pytest.raises(Refused, match="a tomo project reconstructs in parallel beam: drop tilt_deg"):
        jobs.submit(project, "align.center_compare", {"tag": "s", "centers_px": [31.0, 32.0], "tilt_deg": 20.0}, caller="cli")
    assert jobs.list_(project) == []


@pytest.mark.gpu
def test_tilt_scan_and_center_compare_hand_tomoxide_the_jobs_cancel(project, run_job, monkeypatch):
    _scan(project, "s", np.arange(16) * 22.5, shape=(8, 32))
    load, given = scans.stack, []

    class Spy:
        def __init__(self, path):
            self.stack = load(path)

        def __getattr__(self, name):
            return getattr(self.stack, name)

        def tilt_scan(self, *args):
            given.append(args[3])
            return self.stack.tilt_scan(*args)

    monkeypatch.setattr(scans, "stack", Spy)
    cancel = _core.CancelToken()
    run_job(project, "align.tilt_scan", {"tag": "s", "center_px": 32.0, "tilts_deg": [20.0]}, cancel=cancel)
    run_job(project, "align.center_compare", {"tag": "s", "centers_px": [31.0, 32.0], "tilt_deg": 20.0}, cancel=cancel)
    assert len(given) == 3 and all(c is cancel for c in given)


def _blobs(shape, n=120, radius=40):
    """Round particles at random places within `radius` of the volume's axis,
    where every frame of `_curve_scan` holds them whole. One a frame cuts off
    makes the views disagree, and the band's focus then peaks off the curve."""
    rng = np.random.default_rng(1)
    zz, yy, xx = np.indices(shape, dtype="f4")
    v = np.zeros(shape, "f4")
    z, q, a = rng.uniform(0, shape[0], n), radius * np.sqrt(rng.uniform(0, 1, n)), rng.uniform(0, 2 * np.pi, n)
    for z, y, x, r in zip(z, shape[1] / 2 + q * np.sin(a), shape[2] / 2 + q * np.cos(a), rng.uniform(3, 7, n)):
        v += np.exp(-((zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2) / r**2)
    return v


def _curve_scan(
    project, n=90, size=128, center_b=66.0, tilt=20.0, roll=0.0, jitter_px=0.0, scrambled=(), depth=80, harmonics=(2, 3), drift=(0.0, 0.0)
):
    """A bin-2 scan whose frames are projections of a known volume, each moved
    by a known curve in full-resolution px and by `jitter_px` RMS of its own,
    then turned by `roll` degrees; frames `scrambled` have their pixels shuffled.
    Slices from `depth` on are empty. The curve is dy's and dx's `harmonics`
    of the stage angle, and `drift` px in each from the first frame to the last."""
    vol = _blobs((80, size, size))
    vol[depth:] = 0
    theta = np.arange(n) * 360.0 / n
    rng = np.random.default_rng(5)
    ramp = np.linspace(-0.5, 0.5, n)
    dy = 6 * np.sin(np.radians(harmonics[0] * theta)) + drift[0] * ramp + rng.normal(0, jitter_px, n)
    dx = 8 * np.cos(np.radians(harmonics[1] * theta)) + drift[1] * ramp + rng.normal(0, jitter_px, n)
    band = vol - vol.mean(axis=(1, 2), keepdims=True)
    frames = []
    with _core.Devices([0]):
        projected = _core.LaminoReprojector(band, 0, 80, tilt, center_b, size).project(theta.tolist())
    for f, y, x in zip(projected, dy / 2, dx / 2):
        f = ndimage.shift(f, (y, x), order=3, mode="nearest")
        frames.append(ndimage.rotate(f, roll, reshape=False, order=3, mode="nearest") if roll else f)
    frames = np.array(frames)
    for k in scrambled:
        frames[k] = rng.permutation(frames[k].ravel()).reshape(frames[k].shape)
    path = project.work_dir / "m.h5"
    with h5py.File(path, "w") as f:
        f["exchange/data"] = np.rint(np.exp(-0.5 * (frames - frames.min()) / np.ptp(frames)) * 60000).astype("u2")
        f["exchange/data_white"] = np.full((1, size, size), 60000, "u2")
        f["exchange/data_dark"] = np.zeros((1, size, size), "u2")
        f["exchange/theta"] = theta.astype("f4")
    run(project, "scan.adopt", tag="m", h5=str(path), bin=2, kind="step")
    with h5py.File(project.work_dir / "vol.h5", "w") as f:
        f["exchange/data"] = vol
    return band, 2 * center_b + 0.5, center_b, tilt, dy, dx


@pytest.mark.gpu
def test_curve_measure_recovers_a_known_curve_and_apply_removes_it(project, run_job, on_gpu):
    band, c, center_b, tilt, dy, dx = _curve_scan(project)
    params = {"tag": "m", "volume": "vol.h5", "center_px": c, "tilt_deg": tilt, "z": [0, 80]}
    r = run_job(project, "align.curve_measure", params | {"step_deg": 4.0, "smooth_deg": 0.0})
    _, a = load_h5(project.work_dir / r.artifacts[0])
    assert r.cc_median > 0.8
    assert np.sqrt(np.mean((a["dy_px"] - (dy - dy.mean())) ** 2)) < 0.5
    assert np.sqrt(np.mean((a["dx_px"] - (dx - dx.mean())) ** 2)) < 0.5
    assert r.next_center_px == pytest.approx(c + r.mean_dx_px)

    run(project, "scan.assign_group", tags=["m"], group="g")
    run_job(project, "align.curve_apply", {"tag": "m", "curve": r.artifacts[0], "new_tag": "m2"})
    s = project.reload().find_scan("m2")
    assert s.group == "g" and s.bin == 2
    path = project.work_dir / s.h5
    with h5py.File(path) as f:
        assert json.loads(f["tomo_pal"].attrs["curve"])["source"] == "m"
    at = [0, 22, 45]
    ref = _core.LaminoReprojector(band, 0, 80, tilt, center_b, 128).project(scans.theta_deg(path)[at].tolist())
    for r, g in zip(ref, np.asarray(_core.prep_frames(path, at))):
        y, x, cc = curve.register(curve._halved(r), curve._halved(g))
        assert abs(y + dy.mean() / 4) * 4 < 1.0 and abs(x + dx.mean() / 4) * 4 < 1.0 and cc > 0.8
    with pytest.raises(Refused, match="already moved: use the scan it was made from"):
        run_job(project, "align.curve_measure", params | {"tag": "m2"})


@pytest.mark.gpu
def test_curve_measure_moves_each_frame_by_its_own_shift_and_a_failed_one_by_the_curve(project, run_job):
    _, c, _, tilt, dy, dx = _curve_scan(project, jitter_px=1.5, scrambled=[40])
    params = {"tag": "m", "volume": "vol.h5", "center_px": c, "tilt_deg": tilt, "z": [0, 80], "smooth_deg": 8.0}
    r = run_job(project, "align.curve_measure", params | {"per_frame": True})
    _, a = load_h5(project.work_dir / r.artifacts[0])
    assert r.per_frame and r.n_measured == 90 and r.n_far == 1
    ok = np.arange(90) != 40

    def err(u, want):
        return np.sqrt(np.mean((u - want + want[ok].mean())[ok] ** 2))

    # The frames' own shifts, jitter and all; the smooth curve keeps only the slow part.
    for u, want in ((a["dy_px"], dy), (a["dx_px"], dx)):
        assert err(u, want) < 0.6
    assert err(a["dx_smooth"], dx) > 1.0
    assert r.off_curve_dx_px == pytest.approx(1.5, abs=0.5)
    # The scrambled frame is moved by the curve, and its neighbours by their own.
    assert (a["dy_px"][40], a["dx_px"][40]) == (a["dy_smooth"][40], a["dx_smooth"][40])
    assert a["dx_px"][39] != a["dx_smooth"][39] and a["dx_px"][41] != a["dx_smooth"][41]

    r = run_job(project, "align.curve_measure", params | {"per_frame": False, "overwrite": True})
    _, a = load_h5(project.work_dir / r.artifacts[0])
    assert not r.per_frame and np.array_equal(a["dx_px"], a["dx_smooth"])


def test_frame_shifts_bridge_a_failed_frame_instead_of_smoothing_it_into_its_neighbours():
    th = np.arange(600) * 0.6
    rng = np.random.default_rng(4)
    slow = np.column_stack([6 * np.sin(np.radians(2 * th)), 8 * np.cos(np.radians(3 * th))])
    m = slow + rng.normal(0, 0.4, slow.shape)
    m[300] += (100.0, -80.0)
    own, smooth, far = curve.frame_shifts(th, m, 1 / 0.6, 5.0)
    assert np.flatnonzero(far).tolist() == [300]
    keep = ~far
    np.testing.assert_allclose(own[keep], m[keep] - m[keep].mean(axis=0))
    np.testing.assert_array_equal(own[300], smooth[300])
    # The curve follows the slow motion through the failed frame, its neighbours untouched.
    want = slow - m[keep].mean(axis=0)
    assert np.abs(smooth[295:306] - want[295:306]).max() < 0.5
    assert np.sqrt(np.mean((smooth - want) ** 2)) < 0.2
    # Without a failed frame, no frame is far; with no smoothing, the curve is the frames.
    own, smooth, far = curve.frame_shifts(th, slow, 0.0, 5.0)
    assert not far.any() and np.array_equal(own, smooth)


def test_frame_shifts_read_a_scans_first_and_last_frame_against_their_neighbours():
    th = np.arange(360.0)
    slow = np.column_stack([6 * np.sin(np.radians(2 * th)), 8 * np.cos(np.radians(3 * th))])
    # A whole turn and half of one: both end, at the first frame taken and the last.
    for n in (360, 180):
        clean = curve.frame_shifts(th[:n], slow[:n], 4.0, 10.0)[1]
        for at in (0, 100, n - 1):
            m = slow[:n].copy()
            m[at, 1] += 300.0
            own, smooth, far = curve.frame_shifts(th[:n], m, 4.0, 10.0)
            assert np.flatnonzero(far).tolist() == [at]
            assert np.abs(smooth - clean).max() < 0.5
    # Never every frame: of frames that are all off their neighbours, one stays.
    odd = np.zeros((360, 2))
    odd[::2, 1] = 100.0
    assert (~curve.frame_shifts(th, odd, 0.0, 5.0)[2]).sum() == 1
    assert not curve.frame_shifts(th[:1], slow[:1], 4.0, 10.0)[2].any()


def test_a_whole_turns_first_frames_are_read_against_the_frames_taken_after_them_not_its_last():
    # As the 261031 tape scan: over its turn the stage drifted 19 px in dy and -49 px in dx, so its
    # first and last frames, at one angle, sat that far apart.
    th = np.arange(601) * 0.6
    slow, m = _slow(th)
    drift = np.linspace(0.0, 1.0, th.size)[:, None] * (19.0, -49.0)
    own, smooth, far = curve.frame_shifts(th, m + drift, 1 / 0.6, 5.0)
    assert not far.any()
    want = slow + drift - (m + drift).mean(axis=0)
    assert np.abs(smooth - want).max() < 1.0
    np.testing.assert_allclose(own, m + drift - (m + drift).mean(axis=0))
    # Failed registrations at the turn's end, which see the object alike, are one run; they are
    # bridged from the frames taken next to them.
    cc = np.full(th.size, 0.8)
    cc[[0, 1, 599, 600]] = 0.2
    own, smooth, far = curve.frame_shifts(th, m + drift, 1 / 0.6, 5.0, cc, 0.5)
    assert np.flatnonzero(far).tolist() == [0, 1, 599, 600]
    assert np.abs(smooth - (slow + drift - (m + drift)[~far].mean(axis=0))).max() < 1.0


def test_register_gives_a_blank_pair_no_correlation():
    blank = np.zeros((16, 16))
    shown = np.random.default_rng(0).normal(0, 1, (16, 16))
    for ref, mov in ((blank, blank), (blank, shown), (shown, blank), (np.ones((16, 16)), shown)):
        assert curve.register(ref, mov) == (0.0, 0.0, 0.0)
    # Under any limit, as a frame that failed to register.
    assert curve._runs(np.array([curve.register(blank, blank)[2]] * 3) < 0.5, 3).all()


@pytest.mark.gpu
def test_curve_measure_measures_the_band_the_frames_match_not_the_sharpest(project, run_job, monkeypatch):
    _, c, _, tilt, dy, dx = _curve_scan(project, depth=40)
    # The volume's slices 40-80 are sharp blocks the frames do not hold, and
    # sharper than the sample.
    blocks = np.random.default_rng(3).integers(0, 2, (40, 32, 32))
    with h5py.File(project.work_dir / "vol.h5", "r+") as f:
        f["exchange/data"][40:] = 2.0 * np.kron(blocks, np.ones((1, 4, 4))) - 1
    assert run(project, "volume.focus_by_z", volume="vol.h5").peak_z >= 40
    monkeypatch.setattr(curve, "BAND", 40)
    params = {"tag": "m", "volume": "vol.h5", "center_px": c, "tilt_deg": tilt, "step_deg": 4.0, "smooth_deg": 0.0}
    r = run_job(project, "align.curve_measure", params)
    _, a = load_h5(project.work_dir / r.artifacts[0])
    assert r.z == (0, 40) and r.cc_median > 0.8
    assert np.sqrt(np.mean((a["dx_px"] - (dx - dx.mean())) ** 2)) < 0.5


def test_move_frames_shifts_without_blur_and_rolls_as_scipy():
    f = ndimage.gaussian_filter(np.random.default_rng(2).uniform(0, 1, (3, 40, 56)), (0, 2, 2)).astype("f4")
    dy, dx = [0.3, -1.7, 2.25], [-0.6, 0.0, 3.4]
    none = [0.0] * 3

    # A roll is one scipy resampling, edges included.
    got = np.asarray(_core.move_frames(f, none, none, 1.5))
    want = np.stack([ndimage.rotate(a, 1.5, reshape=False, order=3, mode="nearest") for a in f])
    np.testing.assert_allclose(got, want, atol=1e-5 * np.ptp(f))

    # A shift puts what sat at o + d at o: a blob, which no edge cuts, is the
    # blob there.
    z, x = np.mgrid[:40, :56]

    def blob(y, c):
        return np.exp(-((z + y - 19.0) ** 2 + (x + c - 27.0) ** 2) / (2 * 3.0**2)).astype("f4")

    got = np.asarray(_core.move_frames(np.stack([blob(0, 0)] * 3), dy, dx, 0.0))
    np.testing.assert_allclose(got, np.stack([blob(y, c) for y, c in zip(dy, dx)]), atol=1e-4)

    # And keeps every frequency: noise moved by half a pixel holds its
    # variance, of which a cubic spline would leave about half.
    noise = np.random.default_rng(3).standard_normal((3, 40, 56)).astype("f4")
    got = np.asarray(_core.move_frames(noise, [0.5] * 3, [0.5] * 3, 0.0))
    assert got[:, 8:-8, 8:-8].var() > 0.9 * noise.var()


def test_curve_apply_refuses_another_scans_curve(project, run_job):
    _scan(project, "a", [0, 90, 180, 270])
    _scan(project, "b", [0, 90, 180, 270])
    theta = np.array([0.0, 90, 180, 270])
    save_h5(project.work_dir / "c.h5", {"tag": "a", "next_center_px": 16.5}, theta_deg=theta, dy_px=np.zeros(4), dx_px=np.zeros(4))
    with pytest.raises(Refused, match="measured on scan a, not b"):
        run_job(project, "align.curve_apply", {"tag": "b", "curve": "c.h5", "new_tag": "n"})
    with h5py.File(project.work_dir / "bare.h5", "w") as f:
        f.update({"theta_deg": theta, "dy_px": np.zeros(4), "dx_px": np.zeros(4)})
    with pytest.raises(Refused, match="bare.h5: not an align.curve_measure artifact \\(no meta\\)"):
        run_job(project, "align.curve_apply", {"tag": "b", "curve": "bare.h5", "new_tag": "n"})


def test_curve_apply_writes_a_float_scan_unrounded(project, run_job):
    theta = np.array([0.0, 90, 180, 270])
    data = np.random.default_rng(0).uniform(400, 600, (4, 8, 16)).astype("f4")
    with h5py.File(project.work_dir / "f.h5", "w") as f:
        f["exchange/data"] = data
        f["exchange/data_white"] = np.full((1, 8, 16), 1000, "f4")
        f["exchange/data_dark"] = np.zeros((1, 8, 16), "f4")
        f["exchange/theta"] = theta.astype("f4")
    run(project, "scan.adopt", tag="f", h5="f.h5", bin=2, kind="step")
    save_h5(project.work_dir / "c.h5", {"tag": "f", "next_center_px": 16.5}, theta_deg=theta, dy_px=np.zeros(4), dx_px=np.zeros(4))
    run_job(project, "align.curve_apply", {"tag": "f", "curve": "c.h5", "new_tag": "f2"})
    with h5py.File(project.work_dir / project.reload().find_scan("f2").h5) as f:
        assert f["exchange/data"].dtype == np.float32
        np.testing.assert_allclose(f["exchange/data"][()], data, rtol=1e-6)


def test_curve_apply_moves_the_transmission_under_each_frames_own_flat(project, run_job):
    """A scan that is its own drifting flat is transmission 1 everywhere, so
    moving it leaves the counts as they were."""
    theta = np.array([0.0, 90, 180, 270])
    x = np.arange(16, dtype="f4")
    before, after = 1000 + 10 * x, 2000 + 40 * x
    data = np.stack([before + (after - before) * i / 4 for i in range(4)])
    with h5py.File(project.work_dir / "d.h5", "w") as f:
        f["exchange/data"] = np.repeat(data[:, None, :], 8, axis=1)
        f["exchange/data_white"] = np.stack([np.tile(a, (8, 1)) for a in (before, after)])
        f["exchange/theta_white"] = np.array([0, 360], "f4")
        f["exchange/data_dark"] = np.zeros((1, 8, 16), "f4")
        f["exchange/theta"] = theta.astype("f4")
    run(project, "scan.adopt", tag="d", h5="d.h5", bin=2, kind="step")
    save_h5(project.work_dir / "c.h5", {"tag": "d", "next_center_px": 16.5}, theta_deg=theta, dy_px=np.zeros(4), dx_px=np.full(4, 4.0))
    run_job(project, "align.curve_apply", {"tag": "d", "curve": "c.h5", "new_tag": "d2"})
    with h5py.File(project.work_dir / project.reload().find_scan("d2").h5) as f:
        np.testing.assert_allclose(f["exchange/data"][:, :, 4:-4], data[:, None, 4:-4].repeat(8, 1), rtol=1e-5)
        assert f["exchange/theta_white"][()].tolist() == [0, 360]


def test_curve_apply_turns_the_frames_by_the_roll_the_curve_was_measured_at(project, run_job):
    theta = np.array([0.0, 90, 180, 270])
    _scan(project, "a", theta)
    still = {"theta_deg": theta, "dy_px": np.zeros(4), "dx_px": np.zeros(4)}
    save_h5(project.work_dir / "turned.h5", {"tag": "a", "roll_deg": -2.0, "next_center_px": 16.5}, **still)
    save_h5(project.work_dir / "c.h5", {"tag": "a", "next_center_px": 16.5}, **still)

    def applied(new_tag, **params):
        run_job(project, "align.curve_apply", {"tag": "a", "new_tag": new_tag, **params})
        with h5py.File(project.work_dir / project.reload().find_scan(new_tag).h5) as f:
            return f["exchange/data"][()], json.loads(f["tomo_pal"].attrs["curve"])["roll_deg"]

    with h5py.File(project.work_dir / "a.h5") as f:
        original = f["exchange/data"][()]
    own, roll = applied("own", curve="turned.h5")
    given, _ = applied("given", curve="turned.h5", roll_deg=-2.0)
    assert roll == -2.0 and np.array_equal(own, given) and not np.array_equal(own, original)
    # A roll given is the roll, and a curve that records none turns nothing.
    for new_tag, params in [("flat", {"curve": "turned.h5", "roll_deg": 0.0}), ("none", {"curve": "c.h5"})]:
        frames, roll = applied(new_tag, **params)
        assert roll == 0.0 and np.array_equal(frames, original)


def test_curve_apply_keeps_the_scans_it_does_not_write(project, run_job):
    theta = np.array([0.0, 90, 180, 270])
    _scan(project, "a", theta)
    _scan(project, "b", theta)
    save_h5(project.work_dir / "c.h5", {"tag": "a", "next_center_px": 16.5}, theta_deg=theta, dy_px=np.zeros(4), dx_px=np.zeros(4))
    before = (project.work_dir / "a.h5").read_bytes()
    with pytest.raises(ValidationError, match="new_tag: scan a keeps the original frames"):
        run_job(project, "align.curve_apply", {"tag": "a", "curve": "c.h5", "new_tag": "a", "out": "a.h5", "overwrite": True})
    for t in "ab":
        with pytest.raises(Refused, match=f"out: .*{t}.h5 is scan {t}'s file"):
            run_job(project, "align.curve_apply", {"tag": "a", "curve": "c.h5", "new_tag": "n", "out": f"{t}.h5", "overwrite": True})
    assert (project.work_dir / "a.h5").read_bytes() == before
    assert [(s.tag, s.h5) for s in project.reload().scan] == [("a", "a.h5"), ("b", "b.h5")]


def test_a_move_into_its_own_scan_and_rolls_out_of_order_are_refused_at_submit(project, monkeypatch):
    # Submit refuses a GPU op first on a core without CUDA; nothing here runs.
    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: True)
    _scan(project, "a", [0.0, 90, 180, 270])
    # Refused before the inputs, which none of these has, are looked for.
    for name, given in [
        ("align.curve_apply", {"curve": "c.h5"}),
        ("align.roll_apply", {"curve": "c.h5", "roll_deg": 0.0}),
        ("align.curve_loop", {"volume": "v.h5"}),
        ("align.curve_climb", {"volume": "v.h5"}),
        ("align.geometry_loop", {"volume": "v.h5"}),
    ]:
        with pytest.raises(ValidationError, match="new_tag: scan a keeps the original frames; name the moved ones"):
            jobs.submit(project, name, {"tag": "a", "new_tag": "a"} | given, caller="cli")
    with pytest.raises(ValidationError, match="rolls_deg\n.*list them increasing, each once"):
        jobs.submit(project, "align.roll_scan", {"tag": "a", "curve": "c.h5", "rolls_deg": [0, -1, 1]}, caller="cli")
    assert jobs.list_(project) == []


def _full(path, data):
    """In place of `project._write`, a commit's last step."""
    raise OSError("disk full")


def _failing(monkeypatch, name, nth=1):
    """An op in a curve op's job failing as it starts: the `nth` run of `name`."""
    within, ran = curve._within, []

    def fail(ctx, op, *rest):
        ran.append(op)
        if op == name and ran.count(name) == nth:
            raise OSError("disk full")
        return within(ctx, op, *rest)

    monkeypatch.setattr(curve, "_within", fail)


def _state(project, tag):
    """The project's scans, every file named for a scan `tag`*, and any file kept aside."""
    wd = project.work_dir
    named = [q for at in ("h5", ".", "artifacts") for q in wd.glob(f"{at}/*{tag}*.h5")]
    files = {str(q.relative_to(wd)): q.read_bytes() for q in [*named, *wd.rglob(".*.kept")]}
    return files | {"scans": [q.model_dump() for q in project.reload().scan]}


def test_a_curve_apply_whose_commit_fails_leaves_the_scan_it_was_to_replace(project, run_job, monkeypatch):
    theta = np.array([0.0, 90, 180, 270])
    _scan(project, "a", theta)
    for name, dx in [("c.h5", 0.0), ("d.h5", 2.0)]:
        curve = {"theta_deg": theta, "dy_px": np.zeros(4), "dx_px": np.full(4, dx)}
        save_h5(project.work_dir / name, {"tag": "a", "next_center_px": 16.5 + dx}, **curve)
    run_job(project, "align.curve_apply", {"tag": "a", "curve": "c.h5", "new_tag": "n"})
    out = project.work_dir / "h5/n_bin2.h5"
    frames, record = out.read_bytes(), project.path.read_bytes()
    monkeypatch.setattr(project_file, "_write", _full)
    for more in ({"new_tag": "n", "overwrite": True}, {"new_tag": "k"}):
        with pytest.raises(OSError, match="disk full"):
            run_job(project, "align.curve_apply", {"tag": "a", "curve": "d.h5"} | more)
        assert out.read_bytes() == frames
        assert project.path.read_bytes() == record
        assert [f.name for f in out.parent.iterdir()] == ["n_bin2.h5"]


def test_a_curve_op_refuses_an_existing_new_tag_when_submitted(project, monkeypatch):
    # Submit refuses a GPU op first on a core without CUDA; nothing here runs.
    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: True)
    theta = np.array([0.0, 90, 180, 270])
    _scan(project, "a", theta)
    _scan(project, "b", theta)
    save_h5(project.work_dir / "c.h5", {"tag": "a", "next_center_px": 16.5}, theta_deg=theta, dy_px=np.zeros(4), dx_px=np.zeros(4))
    # b's file is not the default out, so no output of the job exists yet.
    for name, more in [
        ("align.curve_apply", {"curve": "c.h5"}),
        ("align.curve_climb", {"volume": "c.h5"}),
        ("align.curve_loop", {"volume": "c.h5"}),
        ("align.geometry_loop", {"volume": "c.h5"}),
        ("align.roll_apply", {"curve": "c.h5", "roll_deg": 0.0}),
    ]:
        with pytest.raises(Refused, match="new_tag: scan b exists; pass overwrite"):
            jobs.submit(project, name, {"tag": "a", "new_tag": "b", **more}, "cli")
    with pytest.raises(Refused, match="the project has no decided roll: pass roll_deg"):
        jobs.submit(project, "align.roll_apply", {"tag": "a", "curve": "c.h5", "new_tag": "n"}, "cli")


def test_a_curve_op_refuses_the_files_and_scans_it_writes_besides_its_outputs_when_submitted(project, monkeypatch):
    # Submit refuses a GPU op first on a core without CUDA; nothing here runs.
    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: True)
    _scan(project, "a", [0.0, 90, 180, 270])
    _scan(project, "k_even_moved", [0.0, 90, 180, 270])
    save_h5(project.work_dir / "c.h5", {"tag": "a"}, theta_deg=np.zeros(4))
    (project.work_dir / "artifacts").mkdir()
    (project.work_dir / "h5").mkdir()
    for name, more, theirs in [
        ("align.curve_loop", {"new_tag": "l"}, "artifacts/l_rounds.h5"),
        ("align.curve_loop", {"new_tag": "p", "stop_rule": "curve"}, "artifacts/p_applied.h5"),
        ("align.geometry_loop", {"new_tag": "g"}, "artifacts/g_cycle4-tilts.h5"),
        ("align.curve_holdout", {"new_tag": "h"}, "h5/h_odd_bin2.h5"),
    ]:
        (project.work_dir / theirs).touch()
        params = {"tag": "a", "volume": "c.h5", **more}
        with pytest.raises(Exists, match=f"^{re.escape(str(project.work_dir / theirs))} exists; pass overwrite"):
            jobs.submit(project, name, params, "cli")
        dispatch.validate(REGISTRY[name], params | {"overwrite": True}, project)
    with pytest.raises(Exists, match="^scan k_even_moved exists; pass overwrite"):
        jobs.submit(project, "align.curve_holdout", {"tag": "a", "volume": "c.h5", "new_tag": "k"}, "cli")
    # A loop that pins no curve writes none.
    dispatch.validate(REGISTRY["align.curve_loop"], {"tag": "a", "volume": "c.h5", "new_tag": "p"}, project)
    assert jobs.list_(project) == []


def test_a_curve_op_declares_every_file_it_and_its_parts_write_or_remove(project):
    _scan(project, "a", [0.0, 90, 180, 270])
    save_h5(project.work_dir / "c.h5", {"tag": "a"}, theta_deg=np.zeros(4))
    artifacts = project.work_dir / "artifacts"
    artifacts.mkdir()
    # An earlier loop's round, which an overwriting loop removes, and its pinned curve.
    (artifacts / "n_curve20.h5").touch()
    (artifacts / "n_applied.h5").touch()

    def declared(name, **more):
        op = REGISTRY[name]
        p = dispatch.validate(op, {"tag": "a", "volume": "c.h5", "new_tag": "n"} | more, project)
        return {Path(x).relative_to(project.work_dir).as_posix() for x in dispatch.writes(op, p, project)}

    rounds = {f"artifacts/n_curve{k}.h5" for k in range(3)} | {"artifacts/n_rounds.h5"}
    removed = {"artifacts/n_curve20.h5", "artifacts/n_applied.h5"}
    loop = declared("align.curve_loop", max_rounds=2)
    assert rounds <= loop and not removed & loop
    assert rounds | removed <= declared("align.curve_loop", max_rounds=2, overwrite=True)
    # A geometry loop's later cycles overwrite: they remove what an earlier run left, refused without overwrite.
    one = declared("align.geometry_loop", method="rounds", max_rounds=2, max_cycles=1)
    assert rounds <= one and not removed & one
    with pytest.raises(Exists, match="n_applied.h5 exists; pass overwrite"):
        declared("align.geometry_loop", method="rounds", max_rounds=2, max_cycles=2)
    (artifacts / "n_cycle5-rolls.h5").touch()
    more = declared("align.geometry_loop", method="rounds", max_rounds=2, max_cycles=2, overwrite=True)
    assert rounds | removed | {"artifacts/n_cycle5-rolls.h5", "artifacts/n_cycle2-curve.h5"} <= more
    # What a loop is seeded with it keeps, an earlier round's curve or the pinned one.
    for seed in removed:
        assert seed not in declared("align.curve_loop", max_rounds=2, overwrite=True, seed=seed)
        assert seed not in declared("align.geometry_loop", method="rounds", max_rounds=2, max_cycles=2, overwrite=True, seed=seed)
    (artifacts / "n_applied.h5").unlink()
    assert "artifacts/n_curve20.h5" not in declared(
        "align.geometry_loop", method="rounds", max_rounds=2, max_cycles=2, seed="artifacts/n_curve20.h5"
    )
    # Each half's alignment writes its moved scan, its volume and its curves.
    moved = {f"{f}n_{h}_moved{s}" for h in ("even", "odd") for f, s in (("h5/", "_bin2.h5"), ("final_", "_bin2.h5"))}
    climbed = {f"artifacts/n_{h}_moved_curve.h5" for h in ("even", "odd")}
    assert moved | climbed <= declared("align.curve_holdout")
    looped = {f"artifacts/n_{h}_moved_{r}.h5" for h in ("even", "odd") for r in ("rounds", "curve0", "curve12")}
    assert moved | looped <= declared("align.curve_holdout", method="loop")
    # What an earlier run left is found at the submit: a file of its names written since is another call's.
    for name, more, theirs in [
        ("align.curve_loop", {"max_rounds": 2}, "n_curve30.h5"),
        ("align.geometry_loop", {"method": "rounds", "max_rounds": 2, "max_cycles": 2}, "n_curve30.h5"),
        ("align.curve_holdout", {"method": "loop"}, "n_even_moved_curve30.h5"),
    ]:
        op = REGISTRY[name]
        p = dispatch.validate(op, {"tag": "a", "volume": "c.h5", "new_tag": "n", "overwrite": True} | more, project)
        (artifacts / theirs).touch()
        assert str((artifacts / theirs).resolve()) not in dispatch.writes(op, p, project), name
        (artifacts / theirs).unlink()


def test_an_overwriting_loop_takes_what_an_earlier_run_left_by_its_real_path(project, monkeypatch):
    # Submit refuses a GPU op first on a core without CUDA; nothing here runs.
    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: True)
    _scan(project, "a", [0.0, 90, 180, 270])
    save_h5(project.work_dir / "c.h5", {"tag": "a"}, theta_deg=np.zeros(4))
    artifacts = project.work_dir / "artifacts"
    artifacts.mkdir()
    op = REGISTRY["align.curve_loop"]
    params = {"tag": "a", "volume": "c.h5", "new_tag": "n", "max_rounds": 2, "overwrite": True}
    # One of its names that leads to a file elsewhere, or to a directory, is no file of a run.
    link, elsewhere = artifacts / "n_curve21.h5", project.work_dir / "elsewhere.h5"
    elsewhere.touch()
    link.symlink_to(elsewhere)
    with pytest.raises(Refused, match=rf"^left: {re.escape(str(link))} leads to {re.escape(str(elsewhere))}, which is no file"):
        jobs.submit(project, "align.curve_loop", params, "cli")
    link.unlink()
    (artifacts / "n_curve24.h5").mkdir()
    link.symlink_to(artifacts / "n_curve24.h5")
    with pytest.raises(Refused, match=r"^left: .*n_curve2[14]\.h5.* is no file of a run into n$"):
        jobs.submit(project, "align.curve_loop", params, "cli")
    link.unlink()
    (artifacts / "n_curve24.h5").rmdir()
    assert jobs.list_(project) == []
    # One linked to another of its names is that file: declared, removed and put back as it.
    twin, target = artifacts / "n_curve22.h5", artifacts / "n_curve23.h5"
    target.write_text("earlier")
    twin.symlink_to(target)
    p = dispatch.validate(op, params, project)
    assert p.left == [str(target)] and str(target) in dispatch.writes(op, p, project)
    ctx = dispatch.Context(project, "cli", lambda f, m: None, _core.CancelToken())
    with pytest.raises(RuntimeError, match="after the removal"):
        with curve.curve_loop.step(ctx, p):
            curve._clear_left(project, p.left, ())
            assert not target.exists() and twin.is_symlink()
            raise RuntimeError("after the removal")
    assert target.read_text() == "earlier" and twin.resolve() == target


def test_a_curve_op_refuses_a_file_it_writes_or_removes_through_a_link_out_of_the_work_directory(project, monkeypatch):
    # Submit refuses a GPU op first on a core without CUDA; nothing here runs.
    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: True)
    _scan(project, "a", [0.0, 90, 180, 270])
    save_h5(project.work_dir / "c.h5", {"tag": "a"}, theta_deg=np.zeros(4))
    (project.work_dir / "artifacts").mkdir()
    (project.work_dir / "h5").mkdir()
    params = {"tag": "a", "volume": "c.h5", "new_tag": "n", "overwrite": True}
    geometry = {"method": "rounds", "max_rounds": 2, "max_cycles": 2}
    # The pinned curve an overwriting loop removes, the cycle 2 curve a geometry loop removes at cycle 1 and
    # writes after, a round's curve; and a half's file, by its real path alone.
    for name, more, link, named in [
        ("align.curve_loop", {"max_rounds": 2}, "artifacts/n_applied.h5", True),
        ("align.geometry_loop", geometry, "artifacts/n_cycle2-curve.h5", True),
        ("align.curve_loop", {"max_rounds": 2}, "artifacts/n_curve1.h5", True),
        ("align.curve_holdout", {}, "h5/n_even_bin2.h5", False),
    ]:
        outside = project.work_dir.parent / Path(link).name
        outside.write_text("theirs")
        (project.work_dir / link).symlink_to(outside)
        through = f"{re.escape(str(project.work_dir / link))} leads to " if named else ""
        refused = f"^{through}{re.escape(str(outside))}{', which' if named else ''} is outside the work directory"
        with pytest.raises(Refused, match=refused):
            jobs.submit(project, name, params | more, "cli")
        if named:
            # Its run checks again: the link may be made after its submit.
            with pytest.raises(Refused, match=refused):
                dispatch.run_job(name, params | more, project=project, caller="cli")
        assert outside.read_text() == "theirs"
        (project.work_dir / link).unlink()
    assert jobs.list_(project) == []


@pytest.mark.gpu
def test_an_overwriting_curve_loop_removes_what_an_earlier_run_left_at_its_submit_only(project, run_job):
    _, c, _, tilt, _, _ = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    earlier, theirs = project.work_dir / "artifacts/m2_curve20.h5", project.work_dir / "artifacts/m2_curve30.h5"
    earlier.parent.mkdir(exist_ok=True)
    earlier.touch()
    # A file of its names that is a link to another: it removes the file it leads to.
    twin, target = earlier.with_name("m2_curve22.h5"), earlier.with_name("m2_curve23.h5")
    target.touch()
    twin.symlink_to(target)
    made = []

    def measured(at, _):
        # Another call's curve, written once while the loop runs.
        if not made:
            theirs.touch()
            made.append(theirs)

    params = {"tag": "m", "volume": v, "new_tag": "m2", "max_rounds": 2, "overwrite": True}
    run_job(project, "align.curve_loop", params, progress=measured)
    assert not earlier.exists() and theirs.exists()
    assert twin.is_symlink() and not target.exists()


@pytest.mark.gpu
def test_a_done_curve_loop_answers_its_call_again_after_removing_what_an_earlier_run_left(project, run_job):
    _, c, _, tilt, _, _ = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    earlier = project.work_dir / "artifacts/m2_curve20.h5"
    earlier.parent.mkdir(exist_ok=True)
    earlier.touch()
    old = datetime.now().timestamp() - 60
    for f in [v, *(project.work_dir / s.h5 for s in project.data.scan)]:
        os.utime(f, (old, old))
    params = {"tag": "m", "volume": v, "new_tag": "m2", "max_rounds": 2}
    done = jobs.wait(project, jobs.submit(project, "align.curve_loop", params | {"overwrite": True}, "cli").id, JOB_S)
    assert done.status == "done" and not earlier.exists()
    assert jobs.answering(project, "align.curve_loop", params).id == done.id


@pytest.mark.gpu
def test_curve_loop_rounds_until_the_curve_stops_moving(project, run_job):
    _, c, _, tilt, dy, dx = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    r = run_job(project, "align.curve_loop", {"tag": "m", "volume": v, "new_tag": "m2"})
    assert r.converged and len(r.rounds) > 2 and r.curve == r.rounds[-1].curve
    assert r.rounds[0].center_px == c and r.rounds[0].gain is None and r.rounds[0].change_px is None
    for a, b in zip(r.rounds, r.rounds[1:]):
        assert b.center_px == a.next_center_px and b.gain == b.band_focus / a.band_focus - 1
        moved = [load_h5(q.curve)[1] for q in (a, b)]
        d = [moved[1][f"{axis}_smooth"] - moved[0][f"{axis}_smooth"] for axis in ("dy", "dx")]
        assert b.change_px == pytest.approx(np.sqrt(np.mean(d[0] ** 2 + d[1] ** 2)))
    assert r.rounds[-1].change_px < r.rounds[1].change_px
    assert [b.change_px < 0.1 for b in r.rounds[1:]] == [False] * (len(r.rounds) - 2) + [True]
    assert r.rounds[-1].band_focus > r.rounds[0].band_focus
    # The rounds' bands are back-projected by linerec; the recipe's reconstruction of the moved frames is sharper too.
    first, last = (run(project, "volume.focus_by_z", volume=q).arrays["focus"][r.z[0] : r.z[1]].mean() for q in (v, r.artifacts[1]))
    assert last > first
    assert {tuple(load_h5(q.curve)[0]["z"]) for q in r.rounds} == {r.z}
    # Each round's curve is nearer the one the frames were moved by.
    err = [np.sqrt(np.mean((load_h5(q.curve)[1]["dx_px"] - (dx - dx.mean())) ** 2)) for q in r.rounds]
    assert err[-1] < err[0] / 2
    # One moved scan, holding the last round's curve; its band's focus is no round's.
    assert r.center_px == r.rounds[-1].next_center_px and r.band_focus > r.rounds[0].band_focus
    # A round's next center is where its band is sharpest, the scan's, not where its mean dx puts it.
    assert r.center_px == pytest.approx(c, abs=0.01)
    # Every round whose mean dx is far enough from zero to tell the two apart shows it.
    told = [q for q in r.rounds if abs(q.mean_dx_px) > 0.05]
    assert r.rounds[0] in told and all(abs(q.next_center_px - (q.center_px + q.mean_dx_px)) > 0.01 for q in told)
    assert [s.tag for s in project.reload().scan] == ["m", "m2"]
    # The frames kept off the GPU round the same.
    host = run_job(project, "align.curve_loop", {"tag": "m", "volume": v, "new_tag": "m3", "frames_on_gpu": False})
    assert [q.center_px for q in host.rounds] == pytest.approx([q.center_px for q in r.rounds], abs=1e-3)
    with h5py.File(r.artifacts[0]) as f:
        assert json.loads(f["tomo_pal"].attrs["curve"])["curve"] == f"artifacts/m2_curve{len(r.rounds) - 1}.h5"
    with h5py.File(r.artifacts[1]) as f:
        assert (f["tomo_pal/provenance"].attrs["tag"], f["tomo_pal/provenance"].attrs["center_px"]) == (
            "m2",
            r.center_px,
        )
        volume = f["exchange/data"][()]
    # A layer and an xz plane of each round's band and, last, of the moved frames' band, to show the rounds by.
    whole, planes = load_h5(r.planes)
    bands = len(r.rounds) + 1
    assert r.artifacts[2] == r.planes and Path(r.planes).name == "m2_rounds.h5"
    assert planes["layer"].shape == (bands, *volume.shape[1:])
    assert planes["xz"].shape == (bands, r.z[1] - r.z[0], volume.shape[2]) and tuple(whole["z"]) == r.z
    assert whole["center_px"] == [q.center_px for q in r.rounds] + [r.center_px]
    assert whole["band_focus"] == [q.band_focus for q in r.rounds] + [r.band_focus]
    # The last layer is a row of the volume, moved onto round 0's; every round's lies on round 0's, sharper.
    last = np.roll(planes["layer"][-1], whole["shift_px"][-1], (0, 1))
    assert np.argmax([np.corrcoef(last.ravel(), a.ravel())[0, 1] for a in volume]) == whole["slice"][-1]
    assert len(whole["slice"]) == len(whole["match"]) == bands and whole["shift_px"][0] == [0, 0]
    for a in planes["layer"][1:]:
        dy, dx, _ = curve.register(planes["layer"][0], a)
        assert max(abs(dy), abs(dx)) < 0.75
    focus = _core.focus_by_z(planes["layer"])
    assert focus[-1] > focus[0]
    # The rounds' files are not replaced without overwrite.
    (project.work_dir / "artifacts/m5_rounds.h5").touch()
    with pytest.raises(Refused, match="m5_rounds.h5 exists; pass overwrite"):
        run_job(project, "align.curve_loop", {"tag": "m", "volume": v, "new_tag": "m5", "z": (40, 100)})
    params = {"tag": "m", "volume": v, "new_tag": "m2", "max_rounds": 2, "max_change_px": 1e-3}
    with pytest.raises(Refused, match="out: .*m2_bin2.h5 exists"):
        run_job(project, "align.curve_loop", params)
    r = run_job(project, "align.curve_loop", params | {"overwrite": True})
    assert len(r.rounds) == 3 and r.rounds[-1].change_px >= 1e-3 and not r.converged
    assert len(load_h5(r.planes)[1]["layer"]) == 4
    # The first loop went more rounds: their curves are not left beside this one's, but another tag's are.
    left = lambda tag: sorted(f.name for f in (project.work_dir / "artifacts").glob(f"{tag}_curve*.h5"))  # noqa: E731
    assert len(host.rounds) > 3 and left("m2") == [f"m2_curve{k}.h5" for k in range(3)]
    assert left("m3") == sorted(f"m3_curve{k}.h5" for k in range(len(host.rounds)))


# The frames level of align.curve_climb's job on the Quartz step3600 scan:
# each evaluation's band focus (1e-7), the first the level's start, until
# L-BFGS-B stopped at the level's cap of 60 evaluations.
FRAMES_FOCUS = [
    2.18562, 2.19276, 0.18229, 2.30415, 2.26734, 2.44941, 2.4595, 2.46043, 2.46049, 2.46069, 2.46396, 2.46966,
    2.48123, 2.49329, 2.50053, 2.50203, 2.50211, 2.50217, 2.50246, 2.50309, 2.50462, 2.50728, 2.50851, 2.5108,
    2.5125, 2.5127, 2.51272, 2.51273, 2.51276, 2.51283, 2.51302, 2.51338, 2.51391, 2.51434, 2.51451, 2.51473,
    2.51475, 2.51474, 2.51478, 2.51482, 2.51488, 2.51491, 2.51494, 2.51501, 2.51489, 2.51504, 2.51507, 2.5151,
    2.5151, 2.51506, 2.51511, 2.51513, 2.51522, 2.51021, 2.51524, 2.51527, 2.51532, 2.51536, 2.51543, 2.51541,
    2.51544,
]


def test_a_climb_level_stopped_at_its_cap_converged_only_once_its_focus_is_flat():
    capped = SimpleNamespace(success=False, status=1)
    # Its last 20 evaluations added 0.022%.
    assert curve._tail_gain(FRAMES_FOCUS) == pytest.approx(2.23e-4, abs=1e-6)
    assert curve._settled(capped, FRAMES_FOCUS)
    # Stopped at evaluation 40 it was still rising, 0.41% over its last 20.
    assert curve._tail_gain(FRAMES_FOCUS[:41]) == pytest.approx(4.10e-3, abs=1e-5)
    assert not curve._settled(capped, FRAMES_FOCUS[:41])
    # L-BFGS-B's own verdict stands whatever the focus did.
    assert curve._settled(SimpleNamespace(success=True, status=0), FRAMES_FOCUS[:41])


def test_a_climbs_levels_share_its_progress_by_what_their_evaluations_may_cost():
    # That job's levels, of bin-2 frames 1024 wide and band 400-600, ran 22, 7, 7 and 61 evaluations.
    at = curve._levels_bar((400, 600), 1024)
    shown = [at(k, done) for k, ran in enumerate((22, 7, 7, len(FRAMES_FOCUS))) for done in range(ran + 1)]
    assert shown == sorted(shown) and shown[-1] == 1.0
    # An evaluation back-projects the band's rows at the level's binning: 50 of 256², 100 of 512², 200 of 1024².
    cost = np.array([50 * 256**2 * 300, 100 * 512**2 * 100, 200 * 1024**2 * 30, 200 * 1024**2 * 60])
    starts = [at(k, 0) for k in range(4)]
    np.testing.assert_allclose(np.diff([*starts, 1.0]), cost / cost.sum())
    assert at(3, 30) == pytest.approx((starts[3] + 1) / 2)
    # A tick for each level and evaluation of the caps' 494 had put the frames level's start at 40 / 494, 0.081.
    assert starts[3] == pytest.approx(0.4402, abs=1e-4)


@pytest.mark.gpu
def test_curve_climb_climbs_the_curve_the_frames_were_moved_by(project, run_job):
    _, c, _, tilt, dy, dx = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    for params, error, why in [
        ({"new_tag": "m", "overwrite": True}, ValidationError, "new_tag: scan m keeps the original frames"),
        ({"new_tag": "m2", "z": (0, 10000)}, Refused, r"z \(0, 10000\): not inside the volume's \d+ rows"),
    ]:
        with pytest.raises(error, match=why):
            run_job(project, "align.curve_climb", {"tag": "m", "volume": v} | params)
    # A center off the frames has no room to be climbed in: refused, not handed to L-BFGS-B as a bound under zero.
    off = project.work_dir / "off.h5"
    off.write_bytes(Path(v).read_bytes())
    for at in (-3.0, 300.0):
        with h5py.File(off, "r+") as f:
            f["tomo_pal/provenance"].attrs["center_px"] = at
        with pytest.raises(Refused, match=rf"center {at:g} px is not on scan m's frames, whose columns are at 0.5 to 254.5 px"):
            run_job(project, "align.curve_climb", {"tag": "m", "volume": str(off), "new_tag": "m2"})
    shown = []
    r = run_job(project, "align.curve_climb", {"tag": "m", "volume": v, "new_tag": "m2"}, progress=lambda at, m: shown.append((at, m)))
    climbed = [(b.bin, b.climbed) for b in r.levels]
    assert climbed == [(8, "harmonics"), (4, "harmonics"), (2, "harmonics"), (2, "frames")]
    # The bar never goes back, and each level starts at the share of the levels' 0.05-0.6 the levels before it may cost.
    assert [at for at, _ in shown] == sorted(at for at, _ in shown)
    cost = np.cumsum([0, *((r.z[1] - r.z[0]) / f * (128 // f) ** 2 * cap for f, cap, _ in curve.LEVELS)])
    held = [at for at, m in shown if m.endswith("holding the frames")]
    np.testing.assert_allclose(held, 0.05 + 0.55 * cost[:-1] / cost[-1])
    assert r.converged and r.levels[-1].center_px == r.center_px
    assert max(r.levels[0].focus) > 1.1 * r.levels[0].focus[0] and r.end_focus > r.start_focus
    assert r.center_px == pytest.approx(c, abs=0.5)
    meta, a = load_h5(r.curve)
    assert (meta["tag"], meta["center_px"], meta["next_center_px"], meta["z"]) == ("m", r.center_px, r.center_px, list(r.z))
    # It climbs to the curve the frames were moved by.
    for axis, want in (("dy", dy), ("dx", dx)):
        for k in ("px", "smooth"):
            assert np.sqrt(np.mean((a[f"{axis}_{k}"] - (want - want.mean())) ** 2)) < 0.2
    # Each frame's own shift, past the harmonics' curve, moves neither the
    # center, the band's height nor the object in its plane.
    t = np.radians(a["theta_deg"])
    own_dx, own_dy = a["dx_px"] - a["dx_smooth"], a["dy_px"] - a["dy_smooth"]
    np.testing.assert_allclose([own_dx.sum(), own_dx @ np.cos(t), own_dx @ np.sin(t), own_dy.sum()], 0, atol=1e-9)
    # The frames were moved by the part of it their even and odd frames share.
    assert r.kept_px == pytest.approx((np.std(own_dy), np.std(own_dx)))
    # These frames have no shift of their own: the last level starts near the
    # focus's top, which in frames without noise sits 0.015 px rms off them.
    assert all(0 <= kept <= own < 0.02 for kept, own in zip(r.kept_px, r.own_px))
    assert [Path(x).name for x in r.artifacts] == ["m2_bin2.h5", "final_m2_bin2.h5", "m2_curve.h5"]
    assert [(s.tag, s.final) for s in project.reload().scan] == [("m", Path(v).name), ("m2", "final_m2_bin2.h5")]
    with h5py.File(r.artifacts[0]) as f:
        assert json.loads(f["tomo_pal"].attrs["curve"])["curve"] == "artifacts/m2_curve.h5"
    with h5py.File(r.artifacts[1]) as f:
        assert (f["tomo_pal/provenance"].attrs["tag"], f["tomo_pal/provenance"].attrs["center_px"]) == ("m2", r.center_px)
    with pytest.raises(Refused, match="out: .*m2_bin2.h5 exists"):
        run_job(project, "align.curve_climb", {"tag": "m", "volume": v, "new_tag": "m2"})


@pytest.mark.gpu
def test_an_overwriting_curve_op_that_fails_or_is_cancelled_leaves_the_scan_and_files_it_found(project, run_job, monkeypatch):
    _, c, _, tilt, _, _ = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    loop = {"tag": "m", "volume": v, "new_tag": "m2", "max_rounds": 2}
    r = run_job(project, "align.curve_loop", loop)
    run_job(project, "align.curve_climb", {"tag": "m", "volume": v, "new_tag": "m3"})
    run_job(project, "align.roll_apply", {"tag": "m", "curve": r.curve, "new_tag": "m4", "roll_deg": 0.0})
    before = {tag: _state(project, f"{tag}_") for tag in ("m2", "m3", "m4")}
    report = run(project, "align.loop_report", volumes=[r.artifacts[1]])
    # Each has moved its frames, another way, when its reconstruction fails.
    again = [
        ("align.curve_loop", loop | {"max_rounds": 1, "roll_deg": 1.0}),
        ("align.curve_climb", {"tag": "m", "volume": v, "new_tag": "m3", "roll_deg": 1.0}),
        ("align.roll_apply", {"tag": "m", "curve": r.curve, "new_tag": "m4", "roll_deg": 1.0}),
    ]
    for name, params in again:
        with monkeypatch.context() as m:
            _failing(m, "recon.run")
            with pytest.raises(OSError, match="disk full"):
                run_job(project, name, params | {"overwrite": True})
        assert _state(project, f"{params['new_tag']}_") == before[params["new_tag"]]
    # A loop stopped in a round has written that round's curve and bands over the first loop's.
    cancel = _core.CancelToken()
    stop = lambda _, m: cancel.cancel() if m.startswith("round 1: reconstructing") else None
    with pytest.raises(dispatch.Cancelled):
        run_job(project, "align.curve_loop", again[0][1] | {"overwrite": True}, progress=stop, cancel=cancel)
    assert _state(project, "m2_") == before["m2"]
    assert run(project, "align.loop_report", volumes=[r.artifacts[1]]) == report
    # Not so a loop that ends.
    run_job(project, "align.curve_loop", again[0][1] | {"overwrite": True})
    after = _state(project, "m2_")
    assert sorted(after) == sorted(set(before["m2"]) - {"artifacts/m2_curve2.h5"}) and after != before["m2"]


@pytest.mark.gpu
def test_a_curve_op_that_fails_or_is_cancelled_leaves_no_scan_or_file_where_it_found_none(project, run_job, monkeypatch):
    _, c, _, tilt, _, _ = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    before = {tag: _state(project, f"{tag}_") for tag in ("m2", "m3")}
    assert list(before["m2"]) == ["scans"]
    loop = {"tag": "m", "volume": v, "new_tag": "m2", "max_rounds": 1}

    def fails(name, params):
        # Its frames moved and their scan committed, when its reconstruction fails.
        with monkeypatch.context() as m:
            _failing(m, "recon.run")
            with pytest.raises(OSError, match="disk full"):
                run_job(project, name, params)
        assert _state(project, f"{params['new_tag']}_") == before[params["new_tag"]]

    fails("align.curve_loop", loop)
    fails("align.curve_climb", {"tag": "m", "volume": v, "new_tag": "m2"})
    cancel = _core.CancelToken()
    stop = lambda _, m: cancel.cancel() if m.startswith("round 1: reconstructing") else None
    with pytest.raises(dispatch.Cancelled):
        run_job(project, "align.curve_loop", loop, progress=stop, cancel=cancel)
    assert _state(project, "m2_") == before["m2"]
    # So the same call again is not refused.
    r = run_job(project, "align.curve_loop", loop)
    before["m3"] = _state(project, "m3_")
    fails("align.roll_apply", {"tag": "m", "curve": r.curve, "new_tag": "m3", "roll_deg": 1.0})


@pytest.mark.gpu
def test_curve_climb_climbs_the_stages_drift_over_a_whole_turn(project, run_job):
    # The 261031 tape scan's stage drifted 49 px in dx over its turn, which
    # harmonics of the stage angle repeat each turn and cannot follow.
    _, c, _, tilt, dy, dx = _curve_scan(project, n=180, drift=(6.0, -12.0))
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    r = run_job(project, "align.curve_climb", {"tag": "m", "volume": v, "new_tag": "m2", "drift": True})
    assert r.converged and r.center_px == pytest.approx(c, abs=0.5)
    _, a = load_h5(r.curve)
    # It climbs to the curve the frames were moved by, less what the volume
    # takes up: the means and an in-plane move of the object. Without
    # `drift`, the first and last frames were left 2 px off in dy and 4 in dx.
    off = curve._less_move(a["theta_deg"], {"dy_px": a["dy_smooth"] - dy, "dx_px": a["dx_smooth"] - dx}, tilt)
    assert all(u.std() < 0.2 and np.abs(u - u.mean()).max() < 1.0 for u in off.values())
    # Little is left to the frames: without `drift` their own shift was
    # 0.45 px rms in dx, with it 0.02.
    assert max(r.own_px) < 0.1
    # Only the frames where the turn starts tell the drift: while the drift's
    # column shared the harmonics' span, of dy's 6 px it read 3.8.
    assert r.drift_px == pytest.approx((6, -12), abs=0.3)
    # The stage's runout, carried to other scans, leaves out the drift read;
    # what was not read stays in it.
    t = np.radians(a["theta_deg"])
    u = curve.runout(a)
    off = curve._less_move(a["theta_deg"], {"dy_px": u["dy_px"] - 6 * np.sin(2 * t), "dx_px": u["dx_px"] - 8 * np.cos(3 * t)}, tilt)
    # dx's: the 0.6 px of its drift not read.
    assert np.abs(off["dx_px"] - off["dx_px"].mean()).max() < 0.7
    assert np.polyfit(np.linspace(-0.5, 0.5, t.size), off["dy_px"], 1)[0] == pytest.approx(6 - r.drift_px[0], abs=0.3)


@pytest.mark.gpu
@pytest.mark.parametrize("drift", [False, True])
def test_a_geometry_loops_climb_reads_the_stages_drift_only_with_drift(project, run_job, drift):
    _, c, _, tilt, _, _ = _curve_scan(project, n=180, drift=(6.0, -12.0))
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    params = {"tag": "m", "volume": v, "new_tag": "m2", "method": "climb", "max_cycles": 1, "drift": drift}
    (cycle,) = run_job(project, "align.geometry_loop", params).cycles
    _, a = load_h5(cycle.curve)
    if drift:
        assert cycle.drift_px[1] == pytest.approx(-12, abs=0.5) and "dx_drift" in a
    else:
        assert cycle.drift_px is None and "dx_drift" not in a


@pytest.mark.gpu
def test_curve_climb_in_a_tomo_project_climbs_in_parallel_beam(project, run_job):
    # In parallel beam a curve the frames half a turn apart share blurs
    # these blobs little: one they disagree on.
    _, c, _, _, dy, dx = _curve_scan(project, tilt=0.0, harmonics=(3, 2))
    run(project, "project.workflow", kind="tomo", xanes=False)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c}).artifacts[0]
    r = run_job(project, "align.curve_climb", {"tag": "m", "volume": v, "new_tag": "m2"})
    assert r.converged and r.end_focus > 1.1 * r.start_focus and r.center_px == pytest.approx(c, abs=0.5)
    meta, a = load_h5(r.curve)
    assert meta["tilt_deg"] is None
    for axis, want in (("dy", dy), ("dx", dx)):
        assert np.sqrt(np.mean((a[f"{axis}_px"] - (want - want.mean())) ** 2)) < 0.2
    with h5py.File(r.artifacts[1]) as f:
        prov = f["tomo_pal/provenance"].attrs
        assert (prov["tag"], prov["kind"], "tilt_deg" in prov) == ("m2", "tomo", False)


@pytest.mark.gpu
def test_curve_loop_in_a_tomo_project_rounds_in_parallel_beam(project, run_job):
    # The dy frames half a turn apart differ by and the dx they share: the rounds'.
    _, c, _, _, dy, dx = _curve_scan(project, tilt=0.0, harmonics=(3, 2))
    run(project, "project.workflow", kind="tomo", xanes=False)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c}).artifacts[0]
    r = run_job(project, "align.curve_loop", {"tag": "m", "volume": v, "new_tag": "m2"})
    assert r.converged and r.center_px == pytest.approx(c, abs=0.5)
    meta, a = load_h5(r.curve)
    assert meta["tilt_deg"] is None
    for axis, want in (("dy", dy), ("dx", dx)):
        assert np.sqrt(np.mean((a[f"{axis}_px"] - (want - want.mean())) ** 2)) < 0.5
    with h5py.File(r.artifacts[1]) as f:
        prov = f["tomo_pal/provenance"].attrs
        assert (prov["tag"], prov["kind"], "tilt_deg" in prov) == ("m2", "tomo", False)


@pytest.mark.gpu
def test_curve_loop_in_a_tomo_project_takes_a_volume_of_odd_rows(project, run_job):
    # Parallel beam reconstructs every row, where tilt 0 rounds an odd count up.
    _, c, _, _, _, _ = _curve_scan(project, size=127, tilt=0.0)
    run(project, "project.workflow", kind="tomo", xanes=False)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c}).artifacts[0]
    r = run_job(project, "align.curve_loop", {"tag": "m", "volume": v, "new_tag": "m2", "max_rounds": 1})
    assert load_h5(r.curve)[0]["tilt_deg"] is None


@pytest.mark.gpu
def test_curve_loop_in_a_tomo_project_leaves_what_half_turn_partners_hand_back(project, run_job):
    # The dy they share and the dx they differ by.
    _, c, _, _, _, _ = _curve_scan(project, tilt=0.0)
    run(project, "project.workflow", kind="tomo", xanes=False)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c}).artifacts[0]
    r = run_job(project, "align.curve_loop", {"tag": "m", "volume": v, "new_tag": "m3"})
    a = load_h5(r.curve)[1]
    assert r.converged and max(a["dy_px"].std(), a["dx_px"].std()) < 0.3


@pytest.mark.gpu
def test_curve_holdout_scores_each_halfs_curve_on_the_half_it_never_saw(project, run_job, monkeypatch):
    _, c, _, tilt, _, _ = _curve_scan(project, n=180)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    record = project.path.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(project_file, "_write", _full)
        with pytest.raises(OSError, match="disk full"):
            run_job(project, "align.curve_holdout", {"tag": "m", "volume": v, "new_tag": "h"})
    assert not list((project.work_dir / "h5").iterdir()) and project.path.read_bytes() == record
    # Nor does one that fails in the second half's alignment leave the halves or the first's.
    before = _state(project, "h_")
    with monkeypatch.context() as m:
        _failing(m, "recon.run", 2)
        with pytest.raises(OSError, match="disk full"):
            run_job(project, "align.curve_holdout", {"tag": "m", "volume": v, "new_tag": "h"})
    assert _state(project, "h_") == before and list(before) == ["scans"]
    # Whatever the alignment names its files: they are held by its own list of them.
    with monkeypatch.context() as m:
        name = "align.curve_climb"
        out = lambda p, _: {"out": f"h5/x_{p.new_tag}.h5", "volume_out": f"x_{p.new_tag}.h5", "curve_out": f"x_{p.new_tag}_c.h5"}
        m.setitem(REGISTRY, name, replace(REGISTRY[name], default_out=out))
        _failing(m, "recon.run", 2)
        with pytest.raises(OSError, match="disk full"):
            run_job(project, "align.curve_holdout", {"tag": "m", "volume": v, "new_tag": "h"})
    assert _state(project, "h_") == before
    r = run_job(project, "align.curve_holdout", {"tag": "m", "volume": v, "new_tag": "h"})
    assert [(h.tag, h.held) for h in r.halves] == [("h_even", "h_odd"), ("h_odd", "h_even")]
    assert [s.tag for s in project.reload().scan] == ["m", "h_even", "h_odd", "h_even_moved", "h_odd_moved"]
    with h5py.File(project.work_dir / "h5/h_odd_bin2.h5") as f, h5py.File(project.work_dir / "m.h5") as g:
        np.testing.assert_array_equal(f["exchange/theta"][()], g["exchange/theta"][1::2])
        np.testing.assert_array_equal(f["exchange/data"][()], g["exchange/data"][1::2])
        assert f["exchange/data_white"].shape == g["exchange/data_white"].shape
        assert f["process/acquisition/setup/number_of_projections"][()] == f["exchange/data"].shape[0]
    # The scan's curve is the stage's alone: it sharpens the frames it was
    # not made on as it does its own, and by more than its center does.
    for h in r.halves:
        assert h.converged and h.center_px == pytest.approx(c, abs=0.5)
        assert h.held_gain == pytest.approx(h.own_gain, rel=0.1) and h.held_gain > h.center_gain + 0.1
    with pytest.raises(Refused, match="scan h_even exists; pass overwrite"):
        run_job(project, "align.curve_holdout", {"tag": "m", "volume": v, "new_tag": "h"})
    # Nor is a file no scan owns where a half goes: refused before either half is written.
    theirs = project.work_dir / "h5/k_odd_bin2.h5"
    theirs.write_bytes(b"theirs")
    with pytest.raises(Refused, match=".*k_odd_bin2.h5 exists; pass overwrite"):
        run_job(project, "align.curve_holdout", {"tag": "m", "volume": v, "new_tag": "k"})
    assert theirs.read_bytes() == b"theirs" and not (project.work_dir / "h5/k_even_bin2.h5").exists()
    assert not project.reload().find_scan("k_even")
    again = {"tag": "m", "volume": v, "new_tag": "h", "method": "loop", "overwrite": True}
    before = _state(project, "h_")
    with monkeypatch.context() as m:
        _failing(m, "recon.run", 2)
        with pytest.raises(OSError, match="disk full"):
            run_job(project, "align.curve_holdout", again)
    assert _state(project, "h_") == before and len(before) == 9
    r = run_job(project, "align.curve_holdout", again)
    assert r.method == "loop" and all(h.converged and h.held_gain > h.center_gain + 0.1 for h in r.halves)
    assert len(project.reload().scan) == 5


@pytest.mark.gpu
def test_a_holdout_reads_a_halfs_curve_at_the_others_frames_in_scan_order(project, run_job):
    # The stage drifted 40 px over the turn. The even half's first frame and
    # the odd half's last lie past the other half's ends: read round the
    # turn, halfway between its first frame and its last, each was 20 px
    # off, and held fell 0.31 and 0.38 under own, against 0.06 at most here.
    _, c, _, tilt, _, _ = _curve_scan(project, n=180, drift=(0.0, -40.0))
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    r = run_job(project, "align.curve_holdout", {"tag": "m", "volume": v, "new_tag": "h", "method": "loop"})
    for h in r.halves:
        assert h.held_gain == pytest.approx(h.own_gain, abs=0.15)


def test_a_climb_that_starts_at_the_top_is_settled_and_one_out_of_evaluations_is_not():
    from tomo_pal.ops.curve import _climb, _settled

    # A top to the focus's rounding: the gradient there points nowhere higher.
    flat = lambda q: (1.0, np.array([1e-3, -1e-3]))
    tried, r = _climb(flat, np.zeros(2), np.ones(2), 40, lambda _: None)
    assert not r.success and _settled(r, [f for f, _ in tried])
    hill = lambda q: (2.0 - float(np.sum((q - 0.3) ** 2)), -2 * (q - 0.3))
    tried, r = _climb(hill, np.zeros(2), np.ones(2), 40, lambda _: None)
    assert r.success and _settled(r, [f for f, _ in tried])
    # A long valley: two evaluations do not reach its end.
    far = lambda q: (2.0 - float((q[0] - 0.9) ** 2 + 1e-3 * (q[1] - 0.9) ** 2), np.array([-2 * (q[0] - 0.9), -2e-3 * (q[1] - 0.9)]))
    tried, r = _climb(far, np.zeros(2), np.ones(2), 2, lambda _: None)
    assert not _settled(r, [f for f, _ in tried])


@pytest.mark.parametrize("steep", [1e-3, 1e-5])
def test_a_climb_reaches_the_top_however_little_the_focus_changes_per_parameter(steep):
    from tomo_pal.ops.curve import _climb, _settled

    # 50 parameters, the top 7.4 px from the start, as gentle as the frames
    # level's focus at 1e-5: its first step, the gradient itself, gained
    # under ftol.
    top = np.linspace(0.5, 1.5, 50)
    hill = lambda q: (1.0 - steep * float((q - top) @ (q - top)), -2 * steep * (q - top))
    tried, r = _climb(hill, np.zeros(50), np.full(50, 20.0), 60, lambda _: None)
    best = max(tried, key=lambda t: t[0])[1]
    assert _settled(r, [f for f, _ in tried]) and np.abs(best - top).max() < 1e-3
    np.testing.assert_allclose(r.x, best)


@pytest.mark.gpu
def test_curve_holdout_in_a_tomo_project_keeps_half_turn_partners_in_one_half(project, run_job):
    from tomo_pal.ops.curve import _half_turn

    # 93 frames to the half turn: every other frame would part each frame
    # from its partner.
    _, c, _, _, _, _ = _curve_scan(project, n=186, tilt=0.0, harmonics=(3, 2))
    run(project, "project.workflow", kind="tomo", xanes=False)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c}).artifacts[0]
    r = run_job(project, "align.curve_holdout", {"tag": "m", "volume": v, "new_tag": "h"})
    with h5py.File(project.work_dir / "m.h5") as g:
        theta = g["exchange/theta"][()]
    for half, first in (("h_even", 0), ("h_odd", 1)):
        with h5py.File(project.work_dir / f"h5/{half}_bin2.h5") as f:
            mine = f["exchange/theta"][()]
        np.testing.assert_array_equal(mine, np.r_[theta[first:93:2], theta[93 + first :: 2]])
        assert _half_turn(mine) == mine.size // 2
    for h in r.halves:
        assert h.converged and h.center_px == pytest.approx(c, abs=0.5)
        assert h.held_gain == pytest.approx(h.own_gain, rel=0.1) and h.held_gain > h.center_gain + 0.1


def test_a_frames_own_shift_has_no_mean_and_in_dx_no_first_harmonic():
    from tomo_pal.ops.curve import _fixed, _less

    theta = np.arange(90) * 4.0
    t, w = np.radians(theta), np.random.default_rng(0).normal(0, 1, 90)
    qx, qy = _fixed(theta)
    own_dx, own_dy = _less(qx, w), _less(qy, w)
    np.testing.assert_allclose([own_dx.sum(), own_dx @ np.cos(t), own_dx @ np.sin(t), own_dy.sum()], 0, atol=1e-12)
    assert np.std(own_dx) > 0.9 and abs(own_dy @ np.cos(t)) > 1


def test_a_frames_own_shift_keeps_what_its_even_and_odd_frames_share():
    from tomo_pal.ops.curve import _agreed

    rng = np.random.default_rng(0)
    t = np.arange(1801) * 2 * np.pi / 1800
    stage = 0.5 * np.sin(40 * t) + 0.3 * np.cos(90 * t + 1)
    noise = 0.3 * rng.standard_normal(t.size)
    rms = lambda v: float(np.sqrt(np.mean(v**2)))  # noqa: E731
    # The stage's motion stays, a frame's own noise goes.
    assert rms(_agreed(stage) - stage) < 0.01 * rms(stage)
    assert rms(_agreed(noise)) < 0.1 * rms(noise)
    # Together: nearer the stage's than as climbed, by most of the noise.
    assert rms(_agreed(stage + noise) - stage) < 0.4 * rms(noise)
    # Too few frames to compare: as climbed.
    np.testing.assert_array_equal(_agreed(noise[:15]), noise[:15])


@pytest.mark.gpu
def test_a_curve_climb_that_stops_short_or_at_a_bound_has_not_converged(project, run_job, monkeypatch):
    _, c, _, tilt, _, _ = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    params = {"tag": "m", "volume": v, "new_tag": "m2", "overwrite": True}
    monkeypatch.setattr(curve, "LEVELS", ((4, 3, "harmonics"),))
    r = run_job(project, "align.curve_climb", params)
    assert not r.converged and not r.levels[0].converged and r.levels[0].railed == []
    assert "LIMIT" in r.levels[0].message
    # The frames were moved 8 px by dx's 3rd harmonic and 6 px by dy's 2nd.
    monkeypatch.setattr(curve, "LEVELS", ((4, 40, "harmonics"),))
    monkeypatch.setattr(curve, "HARMONIC_BOUND_PX", 1.0)
    r = run_job(project, "align.curve_climb", params)
    assert not r.converged and {"dx cos3", "dy sin2"} <= set(r.levels[0].railed)
    # A frames level rails frames, never the harmonics it holds.
    monkeypatch.setattr(curve, "LEVELS", ((4, 10, "frames"),))
    monkeypatch.setattr(curve, "FRAME_BOUND_PX", 0.01)
    r = run_job(project, "align.curve_climb", params)
    railed = r.levels[0].railed
    assert not r.converged and railed and all(" frame " in x or x == "center" for x in railed)


def _turn_curve(path, tag, theta, dy, dx, **meta):
    save_h5(path, {"tag": tag, "cc_median": 0.8, "tilt_deg": 20.0} | meta, theta_deg=np.asarray(theta, "f8"), dy_px=dy, dx_px=dx)


def test_stage_curve_averages_whole_turns_on_their_own_angles(project):
    s = np.sin(np.radians(20.0))

    def runout(t):
        t = np.radians(t)
        # Its once-per-turn part is none a move of the object makes, so it stays.
        return 10 * np.sin(2 * t) + 3 * np.cos(3 * t) + 4 * np.sin(t), 20 * np.cos(2 * t + 0.4) + 4 * s * np.cos(t)

    def move(t, a, b):  # an in-plane move of the object, which the volume takes up
        t = np.radians(t)
        return s * (b * np.cos(t) - a * np.sin(t)), a * np.cos(t) + b * np.sin(t)

    rng = np.random.default_rng(1)
    a = np.arange(600) * 0.6  # a fly scan's angles, 0 to 359.4
    b = 0.0025 + np.arange(601) * 0.6  # a step scan's, its last at 360
    for name, t, off, ab in (("a.h5", a, 5.0, (6.0, -3.0)), ("b.h5", b, -2.0, (-4.0, 5.0))):
        dy, dx = runout(t)
        my, mx = move(t, *ab)
        noise = rng.normal(0, 0.3, (2, t.size))
        _turn_curve(project.work_dir / name, name[0], t, dy + my + off + noise[0], dx + mx - off + noise[1])
    r = run(project, "align.stage_curve", curves=["a.h5", "b.h5"], out="stage.h5")
    meta, arr = load_h5(project.work_dir / "stage.h5")
    assert meta["kind"] == "stage_curve" and r.n_curves == 2
    assert arr["theta_deg"][0] == 0 and arr["theta_deg"][-1] == 359.5
    dy, dx = runout(arr["theta_deg"])
    # Each curve's own mean and its object's move are removed; their noise averages down.
    assert np.abs(arr["dy_px"] - (dy - dy.mean())).max() < 1.0
    assert np.abs(arr["dx_px"] - (dx - dx.mean())).max() < 1.0
    assert all(s.r_dx > 0.99 and s.r_dy > 0.99 for s in r.sources) and r.spread_dx_px < 0.5
    assert [s.tag for s in r.sources] == ["a", "b"] and abs(r.rms_dx_px - dx.std()) < 0.3
    # A per-frame curve: dy_px, dx_px are the frames' own shifts, a jump every 50
    # frames of that run among them; dy_smooth, dx_smooth the runout, which is averaged.
    dy, dx = runout(a)
    jump = np.where(np.arange(a.size) % 50 == 0, 15.0, 0.0)
    save_h5(
        project.work_dir / "pf.h5", {"tag": "p", "cc_median": 0.8, "tilt_deg": 20.0}, theta_deg=a, dy_px=dy + jump, dx_px=dx - jump,
        dy_smooth=dy, dx_smooth=dx,
    )
    run(project, "align.stage_curve", curves=["pf.h5"], out="stage_pf.h5")
    _, pf = load_h5(project.work_dir / "stage_pf.h5")
    gy, gx = runout(pf["theta_deg"])
    assert np.abs(pf["dy_px"] - (gy - gy.mean())).max() < 0.05 and np.abs(pf["dx_px"] - (gx - gx.mean())).max() < 0.05
    _turn_curve(project.work_dir / "half.h5", "h", a[:300], *runout(a[:300]))
    with pytest.raises(Refused, match="unmeasured; a stage curve needs a whole turn"):
        run(project, "align.stage_curve", curves=["a.h5", "half.h5"])
    save_h5(project.work_dir / "x.h5", {}, layer=np.zeros(3))
    with pytest.raises(Refused, match="not an align.curve_measure artifact"):
        run(project, "align.stage_curve", curves=["x.h5"])


def test_a_stage_curve_leaves_out_the_drift_a_climb_read(project):
    # A climb with `drift` keeps the drift it read in its curve; its smooth
    # part goes from one end of that to the other and jumps back where the
    # turn starts.
    def runout(t):
        t = np.radians(t)
        return 10 * np.sin(2 * t) + 3 * np.cos(3 * t), 20 * np.cos(2 * t + 0.4) + 5 * np.sin(7 * t)

    t = np.arange(600) * 0.6
    gy, gx = runout(t)
    ry, rx = (d * np.linspace(-0.5, 0.5, t.size) for d in (19, -49))
    smooth = {"dy_px": gy + ry, "dx_px": gx + rx, "dy_smooth": gy + ry, "dx_smooth": gx + rx}
    save_h5(project.work_dir / "c.h5", {"tag": "c", "cc_median": 0.8, "tilt_deg": 20.0}, theta_deg=t, **smooth, dy_drift=ry, dx_drift=rx)
    run(project, "align.stage_curve", curves=["c.h5"], out="stage.h5")
    _, arr = load_h5(project.work_dir / "stage.h5")
    gy, gx = runout(arr["theta_deg"])
    assert np.abs(arr["dy_px"] - (gy - gy.mean())).max() < 0.05 and np.abs(arr["dx_px"] - (gx - gx.mean())).max() < 0.05
    # A curve without it, measured or climbed without `drift`, goes in as it is.
    u = curve.runout({"theta_deg": t, **smooth})
    assert np.array_equal(u["dy_px"], smooth["dy_smooth"]) and np.array_equal(u["dx_px"], smooth["dx_smooth"])


def test_the_climb_has_a_drift_to_climb_only_with_drift_and_of_a_whole_turn_of_128_frames():
    # A drift is told from the runout only by what the scan's ends differ by
    # past the climb's 32 harmonics: of a turn in 128 frames, not in 127, nor
    # of half a turn.
    for theta, told in ((np.arange(128) * 360 / 128, True), (np.arange(127) * 360 / 127, False), (np.arange(256) * 180 / 256, False)):
        assert ("dx drift" in curve._basis(theta, 0, True)[2]) == told
    assert not any("drift" in name for name in curve._basis(np.arange(128) * 360 / 128)[2])


def test_kept_curves_make_a_stage_curve_in_another_project(project, shelf_dir, tmp_path, monkeypatch):
    theta = np.arange(600) * 0.6
    t = np.radians(theta)
    _turn_curve(project.work_dir / "a.h5", "a", theta, 10 * np.sin(2 * t), 20 * np.cos(2 * t + 0.4))
    _turn_curve(project.work_dir / "b.h5", "b", theta, 9 * np.sin(2 * t) + 1, 21 * np.cos(2 * t + 0.3) - 2)
    # b kept after a, but stamped a day before it: the shelf lists by the moment kept.
    days = iter([datetime(2026, 11, 2, tzinfo=timezone.utc), datetime(2026, 11, 1, tzinfo=timezone.utc)])

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(days)

    monkeypatch.setattr(curve, "datetime", Clock)
    empty = run(project, "align.stage_shelf")
    assert empty.curves == [] and empty.arrays["dx_px"].shape == (0, 720)
    a = run(project, "align.stage_keep", curve="a.h5")
    b = run(project, "align.stage_keep", curve="b.h5")
    assert a.new and b.new and Path(a.kept).parent == shelf_dir
    assert not run(project, "align.stage_keep", curve="a.h5").new
    _turn_curve(project.work_dir / "half.h5", "h", theta[:300], *np.zeros((2, 300)))
    with pytest.raises(Refused, match="unmeasured; a stage curve needs a whole turn"):
        run(project, "align.stage_keep", curve="half.h5")
    r = run(project, "align.stage_shelf")
    assert [c.tag for c in r.curves] == ["b", "a"] and [c.curve for c in r.curves] == [b.kept, a.kept]
    assert r.curves[1].kept_from == str(project.work_dir / "a.h5") and r.curves[1].kept_project == str(project.work_dir)
    grid = r.arrays["theta_deg"]
    for i, name in enumerate(("b.h5", "a.h5")):
        part = curve._stage_part(*load_h5(project.work_dir / name), grid)
        assert all(np.array_equal(r.arrays[k][i], part[k]) for k in ("dy_px", "dx_px"))
    assert r.left_out == []
    # A file put on the shelf that is no whole turn's curve, or no h5, is left out and named; the others are listed.
    (shelf_dir / "half.h5").write_bytes((project.work_dir / "half.h5").read_bytes())
    (shelf_dir / "junk.h5").write_bytes(b"junk")
    with_more = run(project, "align.stage_shelf")
    assert with_more.curves == r.curves and with_more.arrays["dx_px"].shape == (2, 720)
    half, junk = with_more.left_out
    assert half.startswith("half.h5: leaves 180.6° of the turn unmeasured") and junk.startswith("junk.h5: ")
    # An h5 without the meta every curve has is left out too, and refused as a curve where it is passed.
    bare = shelf_dir / "bare.h5"
    with h5py.File(bare, "w") as f:
        f.update({"theta_deg": theta, "dy_px": np.zeros(theta.size), "dx_px": np.zeros(theta.size)})
    with h5py.File(shelf_dir / "odd.h5", "w") as f:
        f.attrs["meta"] = "not json"
    left_out = ["bare.h5: not an align.curve_measure artifact (no meta)", half, junk, "odd.h5: not an align.curve_measure artifact (no meta)"]
    assert run(project, "align.stage_shelf").left_out == left_out
    (shelf_dir / "odd.h5").unlink()
    with pytest.raises(Refused, match="not an align.curve_measure artifact \\(no meta\\)"):
        run(project, "align.stage_curve", curves=[a.kept, str(bare)])
    with pytest.raises(Refused, match=f"seed {re.escape(str(bare))}: not a stage curve or a curve \\(no meta\\)"):
        curve._seed_curve(str(bare), theta)
    bare.unlink()
    # Another beamtime's project makes its stage curve of them where they are.
    raw = tmp_path / "raw2"
    raw.mkdir()
    other = Project.create(tmp_path / "work2" / "project.toml", str(raw))
    s = run(other, "align.stage_curve", curves=[c.curve for c in r.curves], out="stage.h5")
    assert [x.curve for x in s.sources] == [b.kept, a.kept] and [x.tag for x in s.sources] == ["b", "a"]
    mean = curve.stage_mean([{k: r.arrays[k][i] for k in ("dy_px", "dx_px")} for i in range(2)])[0]
    _, arr = load_h5(other.work_dir / "stage.h5")
    assert all(np.allclose(arr[k], mean[k]) for k in ("dy_px", "dx_px"))


@pytest.mark.gpu
def test_a_stage_curve_leaves_out_all_of_an_objects_move_as_tomoxide_projects_it(on_gpu):
    # A blob off the axis: its frames' shifts over the turn are all a move of the object.
    z, y, x = np.mgrid[:80, :128, :128]
    vol = np.exp(-((z - 40) ** 2 + (y - 80) ** 2 + (x - 45) ** 2) / 8.0).astype(np.float32)
    theta = np.arange(72) * 5.0
    p = np.asarray(_core.LaminoReprojector(vol, 0, 80, 20.0, 66.0, 128).project(theta.tolist()))
    rows, cols = np.mgrid[:128, :128]
    u = {k: (p * at).sum(axis=(1, 2)) / p.sum(axis=(1, 2)) for k, at in (("dy_px", rows), ("dx_px", cols))}
    u = {k: v - v.mean() for k, v in u.items()}
    assert min(v.std() for v in u.values()) > 5
    assert all(np.abs(v).max() < 1e-3 for v in curve._less_move(theta, u, 20.0).values())
    # Coupled to dx the other way round, dy would stay.
    assert np.abs(curve._less_move(theta, u, -20.0)["dy_px"]).max() > 5


def test_a_seed_that_leaves_some_of_the_scans_angles_unmeasured_is_refused(tmp_path):
    seed, t = str(tmp_path / "seed.h5"), np.arange(360.0)
    u = 6 * np.sin(np.radians(2 * t))
    _turn_curve(seed, "other", t[:181], u[:181], u[:181])
    # Half a turn's curve is none of the other half: a line from its last frame round to its first.
    with pytest.raises(Refused, match=r"seed .*seed.h5: 90.0° from its nearest angle at the scan's 270.0°"):
        curve._seed_curve(seed, t)
    # On the angles it has, and a few degrees past them, it is a seed as any other.
    for theta in (t[:181], np.arange(0.25, 185, 0.5)):
        _, dy, _ = curve._seed_curve(seed, theta)
        assert np.ptp((dy - 6 * np.sin(np.radians(2 * theta)))[theta <= 180]) < 0.01
    # A whole turn's covers any scan, at whatever step.
    _turn_curve(seed, "other", t[::8], u[::8], u[::8])
    assert curve._seed_curve(seed, t)[1].shape == (360,)


@pytest.mark.gpu
def test_a_seeded_curve_loop_starts_near_the_stage_curve(project, run_job):
    _, c, _, tilt, dy, dx = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    # The stage curve of another scan on its own angles: the runout the frames were moved by.
    t = np.arange(720) * 0.5
    _turn_curve(project.work_dir / "other.h5", "other", t, 6 * np.sin(np.radians(2 * t)), 8 * np.cos(np.radians(3 * t)))
    stage = run(project, "align.stage_curve", curves=["other.h5"]).artifacts[0]
    r = run_job(project, "align.curve_loop", {"tag": "m", "volume": v, "new_tag": "m2", "seed": stage})
    assert r.converged and r.seed_gain > 0.05
    assert r.artifacts[-1] == r.curve and not (project.work_dir / "artifacts/m2_seed.h5").exists()
    # Round 0 measured against the seeded frames' band, at the volume's center: its curve is already the runout.
    assert r.rounds[0].center_px == c
    err0 = np.sqrt(np.mean((load_h5(r.rounds[0].curve)[1]["dx_px"] - (dx - dx.mean())) ** 2))
    assert err0 < 1.0
    unseeded = run_job(project, "align.curve_loop", {"tag": "m", "volume": v, "new_tag": "m3"})
    assert unseeded.seed_gain is None and len(r.rounds) <= len(unseeded.rounds)
    assert r.rounds[0].band_focus > unseeded.rounds[0].band_focus
    assert r.seed_gain == pytest.approx(r.rounds[0].band_focus / unseeded.rounds[0].band_focus - 1)


@pytest.mark.gpu
def test_a_seeded_curve_climb_climbs_from_the_stage_curve(project, run_job):
    _, c, _, tilt, dy, dx = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    # The stage curve of another scan on its own angles: the runout the frames were moved by.
    t = np.arange(720) * 0.5
    _turn_curve(project.work_dir / "other.h5", "other", t, 6 * np.sin(np.radians(2 * t)), 8 * np.cos(np.radians(3 * t)))
    stage = run(project, "align.stage_curve", curves=["other.h5"]).artifacts[0]
    r = run_job(project, "align.curve_climb", {"tag": "m", "volume": v, "new_tag": "m2", "seed": stage})
    assert r.converged and r.seed_gain > 0.05
    meta, a = load_h5(r.curve)
    assert meta["seed"] == f"artifacts/{Path(stage).name}"
    # From the seed, the climb goes on to the curve the frames were moved by.
    assert np.sqrt(np.mean((a["dx_px"] - (dx - dx.mean())) ** 2)) < 0.2
    unseeded = run_job(project, "align.curve_climb", {"tag": "m", "volume": v, "new_tag": "m3"})
    assert unseeded.seed_gain is None
    # Both climbs start on the same band at the volume's center, one with the seed, one without.
    assert r.levels[0].focus[0] == pytest.approx(unseeded.levels[0].focus[0] * (1 + r.seed_gain), rel=1e-6)
    # An existing curve is not replaced without overwrite, before any GPU work.
    (project.work_dir / "artifacts/m4_curve.h5").write_bytes(b"")
    with pytest.raises(Refused, match="m4_curve.h5 exists; pass overwrite"):
        run_job(project, "align.curve_climb", {"tag": "m", "volume": v, "new_tag": "m4", "seed": stage})


@pytest.mark.gpu
def test_a_reconstruction_of_fewer_slices_is_the_middle_of_the_whole(project, run_job):
    _, c, _, tilt, _, _ = _curve_scan(project)
    whole = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    part = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt, "depth": 60}).artifacts[0]
    assert "_d60_" in Path(part).name
    with h5py.File(whole) as f, h5py.File(part) as g:
        a, b = f["exchange/data"][()], g["exchange/data"][()]
        prov = dict(g["tomo_pal/provenance"].attrs)
    assert a.shape[0] == 138 and b.shape[0] == 60 and (prov["z0"], prov["whole_depth"]) == (39, 138)
    mid = a[39:99]
    assert np.sqrt(np.mean((b - mid) ** 2)) < 1e-3 * np.sqrt(np.mean(mid**2))
    with pytest.raises(Refused, match="depth 61: an even number of slices, at most the whole volume's 138"):
        run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt, "depth": 61})
    # A curve's band is rows of the whole volume: no curve op takes the part, and an overwriting geometry loop
    # so refused removes nothing an earlier run left.
    why = r"_d60_.* holds slices 39-98 of the whole volume's 138 \(recon.run's depth\): a curve's band is rows of"
    stale = project.work_dir / "artifacts/m2_cycle1-rolls.h5"
    stale.parent.mkdir(exist_ok=True)
    stale.touch()
    new = {"new_tag": "m2"}
    for op, own in [
        ("curve_measure", {}),
        ("curve_loop", new),
        ("curve_climb", new),
        ("geometry_loop", new | {"method": "climb", "overwrite": True}),
        ("geometry_loop", new | {"method": "rounds", "overwrite": True}),
    ]:
        with pytest.raises(Refused, match=why):
            run_job(project, f"align.{op}", {"tag": "m", "volume": part} | own)
    assert stale.exists() and [s.tag for s in project.reload().scan] == ["m"]
    # A depth that is the whole volume's makes the whole volume, which a curve op takes.
    every = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt, "depth": 138}).artifacts[0]
    assert "_d138_" in Path(every).name
    run_job(project, "align.curve_measure", {"tag": "m", "volume": every})


def test_a_layer_is_found_in_a_band_at_the_row_and_place_it_moved_to():
    rng = np.random.default_rng(0)
    band = ndimage.gaussian_filter(rng.normal(size=(9, 96, 96)), (0, 2, 2)).astype(np.float32)
    ref = np.roll(band[6], (-3, 5), (0, 1))
    row, dy, dx, peak = curve.same_layer(ref, band)
    assert (row, dy, dx) == (6, 3, -5) and peak > 0.9
    assert np.array_equal(np.roll(band[row], (-dy, -dx), (0, 1)), ref)
    # Searched coarsely first: a band wider than MATCH_SIDE finds the same.
    wide = np.kron(band, np.ones((1, 8, 8), np.float32))
    assert curve.same_layer(np.roll(wide[2], (16, -8), (0, 1)), wide)[:3] == (2, -16, 8)


def _roll_curve(project, tag, theta, c, tilt, dy, dx):
    meta = {"tag": tag, "next_center_px": c, "tilt_deg": tilt}
    save_h5(project.work_dir / "c.h5", meta, theta_deg=np.asarray(theta, "f4").astype("f8"), dy_px=dy, dx_px=dx)


@pytest.mark.gpu
def test_roll_scan_finds_the_roll_that_undoes_the_detectors(project, run_job):
    _, c, _, tilt, dy, dx = _curve_scan(project, roll=2.0)
    _roll_curve(project, "m", np.arange(90) * 4.0, c, tilt, dy, dx)
    r = run_job(project, "align.roll_scan", {"tag": "m", "curve": "c.h5", "rolls_deg": [-4, -3, -2, -1, 0]})
    assert r.verdict.kind == "resolved" and r.verdict.index == 2
    assert r.roll_deg == pytest.approx(-2.0, abs=0.3)
    assert (r.center_px, r.tilt_deg) == (c, tilt)
    assert re.search(r"/artifacts/m_roll_rm4-0_[0-9a-f]{6}\.h5$", Path(r.artifacts[0]).as_posix())
    meta, a = load_h5(r.artifacts[0])
    assert meta["tag"] == "m" and meta["roll_deg"] == r.roll_deg
    assert a["layer"].shape == (5, 128, 128) and a["xz"].shape[0] == 5 and a["focus_by_z"].shape == (5, r.depth)
    # Nothing but the artifact is written; the scan list is untouched.
    assert [q.name for q in (project.work_dir / "artifacts").iterdir()] == [Path(r.artifacts[0]).name]
    assert [s.tag for s in project.reload().scan] == ["m"]


@pytest.mark.gpu
def test_roll_apply_moves_turns_and_reconstructs_by_the_projects_roll(project, run_job):
    _, c, _, tilt, dy, dx = _curve_scan(project, roll=2.0)
    _roll_curve(project, "m", np.arange(90) * 4.0, c, tilt, dy, dx)
    project.commit(lambda f: setattr(f.geometry, "roll_deg", -2.0))
    r = run_job(project, "align.roll_apply", {"tag": "m", "curve": "c.h5", "new_tag": "m2"})
    assert (r.tag, r.center_px, r.tilt_deg, r.roll_deg) == ("m2", c, tilt, -2.0)
    assert [Path(a).name for a in r.artifacts] == ["m2_bin2.h5", "final_m2_bin2.h5"]
    assert [s.tag for s in project.reload().scan] == ["m", "m2"]
    with h5py.File(r.artifacts[0]) as f:
        assert json.loads(f["tomo_pal"].attrs["curve"])["roll_deg"] == -2.0
    with h5py.File(r.artifacts[1]) as f:
        prov = f["tomo_pal/provenance"].attrs
        assert (prov["tag"], prov["center_px"], prov["tilt_deg"]) == ("m2", c, tilt)
    # A roll passed wins over the project's; the project's undoes the detector's.
    r0 = run_job(project, "align.roll_apply", {"tag": "m", "curve": "c.h5", "new_tag": "m3", "roll_deg": 0.0})
    assert r0.roll_deg == 0.0
    focus = [run(project, "volume.focus_by_z", volume=x.artifacts[1]).peak_focus for x in (r, r0)]
    assert focus[0] > focus[1]


@pytest.mark.gpu
def test_roll_scan_refuses_rolls_out_of_order_another_scans_curve_and_a_moved_scan(project, run_job):
    theta = np.array([0.0, 90, 180, 270])
    _scan(project, "a", theta)
    _scan(project, "b", theta)
    _roll_curve(project, "a", theta, 16.0, 20.0, np.zeros(4), np.zeros(4))
    with pytest.raises(ValidationError, match="rolls_deg\n.*list them increasing, each once"):
        run_job(project, "align.roll_scan", {"tag": "a", "curve": "c.h5", "rolls_deg": [0, -1, 1]})
    with pytest.raises(Refused, match="measured on scan a, not b"):
        run_job(project, "align.roll_scan", {"tag": "b", "curve": "c.h5"})
    run_job(project, "align.curve_apply", {"tag": "a", "curve": "c.h5", "new_tag": "a2"})
    with pytest.raises(Refused, match="already moved: use the scan it was made from"):
        run_job(project, "align.roll_scan", {"tag": "a2", "curve": "c.h5"})


@pytest.mark.gpu
def test_curve_measure_registers_the_frames_turned_by_roll_deg_as_curve_apply_turns_them(project, run_job, on_gpu):
    _, c, center_b, tilt, dy, dx = _curve_scan(project, roll=2.0)
    path, none, at = project.work_dir / "m.h5", [0.0] * 90, [0, 22, 45]
    _roll_curve(project, "m", np.arange(90) * 4.0, c, tilt, np.zeros(90), np.zeros(90))
    turned = {"tag": "m", "curve": "c.h5", "new_tag": "m2", "roll_deg": -2.0}
    want = _core.Stack(run_job(project, "align.curve_apply", turned).artifacts[0])
    # What it reads is the scan curve_apply writes, to the rounding of that scan's counts,
    read = curve._prepped(path, at, -2.0)
    np.testing.assert_allclose(read, want.frames(at), atol=1e-4)
    # and what the loop and the climb hold: a stack turned in memory bins and scores a band as that scan's.
    held = _core.Stack(path).moved(none, none, -2.0)
    np.testing.assert_allclose(held.frames(at), read, atol=1e-5)
    np.testing.assert_allclose(held.binned(2).frames(at), want.binned(2).frames(at), atol=1e-4)
    depth = held.depth(tilt)
    assert depth == want.depth(tilt)
    recipe = json.dumps({"filter_name": "shepp"})
    focus = [s.band_focus(recipe, tilt, (1, depth - 2), True).profile(none, none, center_b) for s in (held, want)]
    np.testing.assert_allclose(*focus, rtol=0, atol=1e-4 * np.max(focus[1]))
    # Turned by the roll that undoes the detector's, the frames register nearer the curve they were moved by.
    params = {"tag": "m", "volume": "vol.h5", "center_px": c, "tilt_deg": tilt, "step_deg": 4.0, "smooth_deg": 0.0}
    r, r0 = (run_job(project, "align.curve_measure", params | {"roll_deg": roll}) for roll in (-2.0, 0.0))
    a, a0 = (load_h5(project.work_dir / x.artifacts[0]) for x in (r, r0))
    assert (r.roll_deg, a[0]["roll_deg"], a0[0]["roll_deg"]) == (-2.0, -2.0, 0.0)
    for axis, moved in (("dy", dy), ("dx", dx)):
        err = [np.sqrt(np.mean((x[1][f"{axis}_px"] - (moved - moved.mean())) ** 2)) for x in (a, a0)]
        assert err[0] < err[1]


@pytest.mark.gpu
def test_curve_loop_rounds_on_the_frames_turned_by_roll_deg(project, run_job):
    _, c, _, tilt, _, _ = _curve_scan(project, roll=2.0)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    params = {"tag": "m", "volume": v, "roll_deg": -2.0}
    r = run_job(project, "align.curve_loop", params | {"new_tag": "m2"})
    r0 = run_job(project, "align.curve_loop", params | {"new_tag": "m3", "roll_deg": 0.0, "z": r.z})
    # With the roll that undoes the detector's the rounds end at the scan's center, on a sharper band.
    assert abs(r.center_px - c) < 0.01 and abs(r0.center_px - c) > 0.05
    assert r.band_focus > 1.04 * r0.band_focus
    assert {load_h5(q.curve)[0]["roll_deg"] for q in r.rounds} == {-2.0}
    # The frames are written turned and moved at once, from the original ones.
    once = run_job(project, "align.curve_apply", {"tag": "m", "curve": r.curve, "new_tag": "m4", "roll_deg": -2.0})
    with h5py.File(r.artifacts[0]) as f, h5py.File(once.artifacts[0]) as g:
        assert json.loads(f["tomo_pal"].attrs["curve"])["roll_deg"] == -2.0
        assert np.array_equal(f["exchange/data"][()], g["exchange/data"][()])
    # The frames kept off the GPU are turned and round the same.
    host = run_job(project, "align.curve_loop", params | {"new_tag": "m5", "frames_on_gpu": False})
    assert [q.center_px for q in host.rounds] == pytest.approx([q.center_px for q in r.rounds], abs=1e-3)


@pytest.mark.gpu
def test_curve_climb_climbs_on_the_frames_turned_by_roll_deg(project, run_job):
    _, c, _, tilt, dy, dx = _curve_scan(project, roll=2.0)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    params = {"tag": "m", "volume": v, "roll_deg": -2.0}
    r = run_job(project, "align.curve_climb", params | {"new_tag": "m2"})
    r0 = run_job(project, "align.curve_climb", params | {"new_tag": "m3", "roll_deg": 0.0, "z": r.z})
    # With the roll that undoes the detector's it climbs to the scan's center and the curve the frames were
    # moved by, on a sharper band.
    assert abs(r.center_px - c) < 0.02 and abs(r0.center_px - c) > 0.05
    assert r.end_focus > 1.04 * r0.end_focus
    (meta, a), (_, a0) = load_h5(r.curve), load_h5(r0.curve)
    assert meta["roll_deg"] == -2.0
    # Nearer it, not on it: in frames without noise the focus's top sits 0.15
    # and 0.09 px rms off the curve even with no roll to undo.
    for axis, moved in (("dy", dy), ("dx", dx)):
        err = [np.sqrt(np.mean((x[f"{axis}_px"] - (moved - moved.mean())) ** 2)) for x in (a, a0)]
        assert err[0] < 0.75 * err[1]
    # The frames are written turned and moved at once, from the original ones.
    once = run_job(project, "align.curve_apply", {"tag": "m", "curve": r.curve, "new_tag": "m4", "roll_deg": -2.0})
    with h5py.File(r.artifacts[0]) as f, h5py.File(once.artifacts[0]) as g:
        assert json.loads(f["tomo_pal"].attrs["curve"])["roll_deg"] == -2.0
        assert np.array_equal(f["exchange/data"][()], g["exchange/data"][()])


class _Counted:
    """A `_core.Stack` that notes each (tilt, roll) its `tilt_scan` reconstructs."""

    def __init__(self, stack, calls, roll=0.0):
        self.stack, self.calls, self.roll = stack, calls, roll

    def moved(self, dy, dx, roll):
        return _Counted(self.stack.moved(dy, dx, roll), self.calls, roll)

    def tilt_scan(self, center, tilts, *rest):
        self.calls += [(t, self.roll) for t in tilts]
        return self.stack.tilt_scan(center, tilts, *rest)

    def __getattr__(self, name):
        return getattr(self.stack, name)


class _CountedCore:
    """`_core` as curve.py sees it, its stacks `_Counted`."""

    def __init__(self, calls):
        self.calls = calls

    def Stack(self, path):
        return _Counted(_core.Stack(path), self.calls)

    def __getattr__(self, name):
        return getattr(_core, name)


@pytest.mark.gpu
@pytest.mark.parametrize("overwrite", [False, True])
def test_a_geometry_loops_later_cycle_leaves_the_seed_named_as_a_round_of_its_curve_loop(project, run_job, overwrite):
    _, c, _, tilt, _, _ = _curve_scan(project, roll=2.0)
    _group(project, ["m"], z_band=ZBand(z=(40, 99), bin=2, tilt_deg=tilt, depth=138))
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    t = np.arange(720) * 0.5
    _turn_curve(project.work_dir / "other.h5", "other", t, 6 * np.sin(np.radians(2 * t)), 8 * np.cos(np.radians(3 * t)))
    stage = run(project, "align.stage_curve", curves=["other.h5"]).artifacts[0]
    # An earlier loop's round, of more rounds than any cycle here runs.
    seed = project.work_dir / "artifacts/m2_curve9.h5"
    save_h5(seed, *load_h5(stage)[:1], **load_h5(stage)[1])
    params = {"tag": "m", "volume": v, "new_tag": "m2", "method": "rounds", "roll_step_deg": 0.5, "max_rounds": 3}
    theirs, made = project.work_dir / "artifacts/m2_curve30.h5", []

    def measured(at, _):
        # Another call's curve, written once while the loop runs: its later cycles' curve loops overwrite.
        if not made:
            theirs.touch()
            made.append(theirs)

    r = run_job(project, "align.geometry_loop", params | {"seed": str(seed), "overwrite": overwrite}, progress=measured)
    assert len(r.cycles) > 1 and seed.exists() and theirs.exists()


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["climb", "rounds"])
def test_geometry_loop_finds_the_roll_and_its_curve_again_at_it(project, run_job, monkeypatch, method):
    _, c, _, tilt, _, _ = _curve_scan(project, roll=2.0)
    # The scans score the group's band, inside the sample; every curve sharpens the band cycle 1 picks.
    _group(project, ["m"], z_band=ZBand(z=(40, 99), bin=2, tilt_deg=tilt, depth=138))
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    calls = []  # every (tilt, roll) the scans reconstruct, in order
    monkeypatch.setattr(curve, "_core", _CountedCore(calls))
    params = {"tag": "m", "volume": v, "new_tag": "m2", "method": method, "roll_step_deg": 0.5}
    shown = []  # the job's progress, as its bar shows it
    r = run_job(project, "align.geometry_loop", params, progress=lambda at, _: shown.append(at))
    first, second = r.cycles
    # Cycle 1 ran at roll 0: its roll scan railed twice toward the roll that undoes the detector's and resolved
    # around it. No tilt scan unless asked for: the tilt stays the volume's.
    assert (first.roll_deg, first.tilt_deg, first.z, first.seed_gain) == (0.0, tilt, r.z, None)
    assert first.roll.verdict == "resolved" and first.roll.moves == 2 and first.roll.moved
    assert first.next_roll_deg == first.roll.found_deg == pytest.approx(-2.0, abs=0.15)
    assert first.tilt is None and first.next_tilt_deg == tilt
    # Cycle 2 found its curve at that roll, from cycle 1's: on a sharper band, at the scan's center, which one
    # pass, cycle 1's curve with the roll its scan found, is not at.
    assert (second.roll_deg, second.tilt_deg, second.z) == (first.next_roll_deg, tilt, r.z)
    assert [load_h5(x.curve)[0]["roll_deg"] for x in r.cycles] == [0.0, second.roll_deg]
    assert second.seed_gain > 0 and second.band_focus > 1.04 * first.band_focus
    assert abs(first.center_px - c) > 0.05 and abs(second.center_px - c) < 0.02
    # Its scan did not move the roll: converged, the scan and the volume as its curve left them.
    assert second.tilt is None and not second.roll.moved and second.roll.moves == 0
    assert r.converged and (r.roll_deg, r.tilt_deg, r.center_px) == (second.roll_deg, tilt, second.center_px)
    assert r.curve == second.curve and [Path(a).name for a in r.artifacts[:2]] == ["m2_bin2.h5", "final_m2_bin2.h5"]
    with h5py.File(r.artifacts[0]) as f, h5py.File(r.artifacts[1]) as g:
        prov = g["tomo_pal/provenance"].attrs
        assert json.loads(f["tomo_pal"].attrs["curve"])["roll_deg"] == r.roll_deg
        assert (prov["center_px"], prov["tilt_deg"]) == (r.center_px, tilt)
    # Each cycle keeps its curve, its roll scan as align.roll_scan's and, of the rounds, their planes.
    for k, x in enumerate(r.cycles, 1):
        names = [Path(q).name for q in (x.curve, x.roll.artifact)]
        assert names == [f"m2_cycle{k}-curve.h5", f"m2_cycle{k}-rolls.h5"]
        meta, a = load_h5(x.roll.artifact)
        assert (meta["tag"], meta["center_px"], meta["tilt_deg"]) == ("m", x.center_px, tilt)
        assert [(q["roll_deg"], q["focus"]) for q in meta["rolls"]] == list(zip(x.roll.values_deg, x.roll.focus))
        assert (meta["verdict"]["kind"], meta["roll_deg"], meta["band"]) == ("resolved", x.roll.found_deg, [40, 99])
        assert a["layer"].shape == (5, 128, 128) and a["focus_by_z"].shape == (5, meta["depth"])
        if method == "climb":
            assert x.planes is None
        else:
            assert Path(x.planes).name == f"m2_cycle{k}-rounds.h5"
            assert load_h5(x.planes)[0]["band_focus"][-1] == x.band_focus
    kept = [x.curve for x in r.cycles] + [x.planes for x in r.cycles if x.planes]
    # The rounds' own files are the last cycle's only, the last of its curves the one the scan's mark names.
    artifacts = project.work_dir / "artifacts"
    inner = [str(q) for q in [*artifacts.glob("m2_rounds.h5"), *sorted(artifacts.glob("m2_curve*.h5"))]]
    with h5py.File(r.artifacts[0]) as f:
        marked = json.loads(f["tomo_pal"].attrs["curve"])["curve"]
    if method == "climb":
        assert inner == [] and marked == "artifacts/m2_cycle2-curve.h5"
    else:
        rounds = len(load_h5(second.planes)[0]["band_focus"]) - 1
        assert [Path(q).name for q in inner] == ["m2_rounds.h5"] + [f"m2_curve{k}.h5" for k in range(rounds)]
        assert marked == f"artifacts/m2_curve{rounds - 1}.h5"
        assert [load_h5(q)[0]["roll_deg"] for q in inner[1:]] == [second.roll_deg] * rounds
    assert r.artifacts[2:] == kept + [x.roll.artifact for x in r.cycles] + inner
    assert not list(artifacts.glob("m2_cycle*-tilts.h5"))
    # A cycle reconstructs each roll once, at its tilt: a moved range takes what it has in common with the range
    # before, 3 values or 4.
    k = 0
    for x in r.cycles:
        assert x.roll.reused >= 3 * x.roll.moves and x.roll.reconstructed + x.roll.reused == 5 * (x.roll.moves + 1)
        n = x.roll.reconstructed
        assert len(set(calls[k : k + n])) == n and {t for t, _ in calls[k : k + n]} == {tilt}
        k += n
    assert k == len(calls)
    # The bar never steps back: a moved range's values are counted on from the range before.
    assert shown == sorted(shown) and shown[-1] <= 1


@pytest.mark.gpu
def test_a_geometry_cycle_that_moves_the_tilt_scans_the_roll_and_starts_the_next_cycle_at_the_tilt_found(
    project, run_job, monkeypatch
):
    _, c, _, tilt, _, _ = _curve_scan(project)
    d18, d20 = _core.lamino_depth(128, 18.0), _core.lamino_depth(128, tilt)
    _group(project, ["m"], z_band=ZBand(z=(40, 99), bin=2, tilt_deg=tilt, depth=d20))
    # A volume a depth step from the frames' tilt, so the band's rows differ at the tilt the scan finds.
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": 18.0}).artifacts[0]
    calls = []
    monkeypatch.setattr(curve, "_core", _CountedCore(calls))
    params = {"tag": "m", "volume": v, "new_tag": "m2", "z": (20, 120), "tilt_step_deg": 0.5, "min_move_gain": 0.0}
    r = run_job(project, "align.geometry_loop", params | {"max_cycles": 2})
    first, second = r.cycles
    # Cycle 1's tilt scan railed twice and resolved, on the frames' tilt.
    assert (first.tilt_deg, first.z, first.tilt.verdict, first.tilt.moves) == (18.0, (20, 120), "resolved", 2)
    assert first.tilt.moved and first.next_tilt_deg == first.tilt.found_deg == pytest.approx(tilt, abs=0.15)
    assert first.tilt.values_deg == [19.0, 19.5, 20.0, 20.5, 21.0]
    assert (first.tilt.reconstructed, first.tilt.reused) == (9, 6)
    assert calls[:9] == [(t, 0.0) for t in (17.0, 17.5, 18.0, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0)]
    # Its roll scan ran at that tilt, its own roll reconstructed again there.
    assert (first.roll.moves, first.roll.reconstructed, first.roll.reused) == (0, 5, 0)
    assert calls[9:14] == [(first.next_tilt_deg, x) for x in first.roll.values_deg]
    assert load_h5(first.roll.artifact)[0]["tilt_deg"] == first.next_tilt_deg
    # The tilt scan is kept as align.tilt_scan's.
    meta, a = load_h5(first.tilt.artifact)
    assert Path(first.tilt.artifact).name == "m2_cycle1-tilts.h5" and first.tilt.artifact in r.artifacts
    assert (meta["tag"], meta["center_px"], meta["roll_deg"]) == ("m", first.center_px, 0.0)
    assert [(q["tilt_deg"], q["focus"]) for q in meta["tilts"]] == list(zip(first.tilt.values_deg, first.tilt.focus))
    assert a["layer"].shape == (5, 128, 128) and a["xz"].shape[0] == a["focus_by_z"].shape[0] == 5
    # Cycle 2 ran at the tilt found, on a volume at it, its curve on the band carried to it: rows 20-121 there,
    # which the tilts taken the other way round (22-119) or the depths alone (21-120) do not give.
    lo, hi = band_at((20, 119), d18, 18.0, first.next_tilt_deg, _core.lamino_depth(128, first.next_tilt_deg))
    assert (lo, hi) == (20, 121)
    assert (second.tilt_deg, second.z, r.z) == (first.next_tilt_deg, (lo, hi + 1), (lo, hi + 1))
    assert load_h5(second.curve)[0]["tilt_deg"] == second.tilt_deg
    with h5py.File(r.artifacts[1]) as g:
        assert g["tomo_pal/provenance"].attrs["tilt_deg"] == r.tilt_deg == second.tilt_deg


def test_a_geometry_cycle_reconstructs_each_tilt_and_roll_once():
    calls, turns = [], []  # each (tilt, roll) reconstructed; how many turned copies were alive as each was made

    class Frames:
        """A stack and its turned copies; each focus is the tilt plus 10 times the roll."""

        alive = 0

        def __init__(self, roll=None):
            self.roll = roll
            Frames.alive += roll is not None

        def __del__(self):
            Frames.alive -= self.roll is not None

        def moved(self, dy, dx, roll):
            turns.append(Frames.alive)
            return Frames(roll)

        def tilt_scan(self, center, tilts, band, cancel, on_tilt):
            out = []
            for t in tilts:
                calls.append((t, self.roll))
                f = {"tilt_deg": t, "focus": t + 10 * self.roll, "z_peak": 2, "band": None, "depth": 4}
                out.append(f | {"focus_by_z": [0.0] * 4})
                on_tilt(json.dumps(out[-1]), 1, np.full((2, 2), t), np.zeros((4, 2)))
            return json.dumps(out)

    made = curve._Recons(Frames(), np.zeros(3), np.zeros(3), 66.0, None, None)
    seen = []

    def note(t, roll, f, now):
        seen.append((t, roll, f["focus"], now))

    got, n = made.at([19.5, 20.0, 20.5], 0.0, note)
    assert n == 3 and [g[0]["focus"] for g in got] == [19.5, 20.0, 20.5] and [g[1] for g in got] == [1, 1, 1]
    # A range moved toward its edge: only the new value is reconstructed, on the frames already turned.
    got, n = made.at([20.0, 20.5, 21.0], 0.0, note)
    assert n == 1 and calls[-1] == (21.0, 0.0) and len(turns) == 1
    assert seen[-3:] == [(20.0, 0.0, 20.0, False), (20.5, 0.0, 20.5, False), (21.0, 0.0, 21.0, True)]
    assert np.array_equal(got[0][2], np.full((2, 2), 20.0)) and "focus_by_z" not in got[0][0] and len(got[0][4]) == 4
    # A roll scan at that tilt: its middle, roll 0 to 1e-6°, is the tilt scan's; each other roll turns the frames
    # again, the copy before freed first.
    for roll in (-0.1, 1e-9, 0.1):
        made.at([20.0], roll, note)
    assert calls[-2:] == [(20.0, -0.1), (20.0, 0.1)] and seen[-2] == (20.0, 1e-9, 20.0, False)
    assert len(calls) == len(set(calls)) == 6 and turns == [0, 0, 0]


def test_a_geometry_scan_railed_at_the_middle_of_its_range_moves_no_further():
    def scanned(focus):
        """A scan of 5 values 1 apart around 2, `focus` by value, and the values it reconstructed."""
        made = []

        def at(values):
            new = [x for x in values if x not in made]
            made.extend(new)
            return [({"focus": focus[x]}, 0, None, None, []) for x in values], len(new)

        p = curve.GeometryParams(tag="s", volume="v.h5", new_tag="s2")
        return curve._ranged(at, 2.0, 1.0, p, "a.h5")[0], made

    # A top too flat to resolve, one step off the middle: the range moves to around it once. There the verdict
    # names the middle, the same range again: one move, not max_moves, and nothing counted as taken twice.
    s, made = scanned({0.0: 1.0, 1.0: 1.03, 2.0: 1.06, 3.0: 1.09, 4.0: 1.089, 5.0: 1.085})
    assert (s.verdict, s.values_deg, s.moves) == ("railed", [1.0, 2.0, 3.0, 4.0, 5.0], 1)
    assert (s.reconstructed, s.reused, made) == (6, 4, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    assert s.found_deg is None and not s.moved
    # Such a top at the cycle's own value: no move.
    s, made = scanned({0.0: 1.0, 1.0: 1.03, 2.0: 1.06, 3.0: 1.058, 4.0: 1.057})
    assert (s.verdict, s.moves, s.reconstructed, s.reused, s.gain) == ("railed", 0, 5, 0, 0.0)


@pytest.mark.gpu
def test_a_geometry_loop_out_of_cycles_out_of_range_or_cancelled_leaves_its_last_steps_scan(project, run_job, monkeypatch):
    _, c, _, tilt, _, _ = _curve_scan(project, roll=2.0)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    # No group band: the scans score the band the curves sharpen.
    params = {"tag": "m", "volume": v, "new_tag": "m2", "z": (40, 100), "roll_step_deg": 0.5}

    def left(tag):
        """The roll scan `tag` is turned by, and its volume's center and tilt."""
        work = project.work_dir
        with h5py.File(work / f"h5/{tag}_bin2.h5") as f, h5py.File(work / f"final_{tag}_bin2.h5") as g:
            prov = g["tomo_pal/provenance"].attrs
            return json.loads(f["tomo_pal"].attrs["curve"])["roll_deg"], prov["center_px"], prov["tilt_deg"]

    # Out of cycles: the scan and the volume are the last cycle's curve's, and its scans say where they pointed.
    r = run_job(project, "align.geometry_loop", params | {"max_cycles": 1})
    (only,) = r.cycles
    assert not r.converged and (r.roll_deg, r.tilt_deg, r.z) == (0.0, tilt, (40, 100))
    assert only.roll.moved and only.next_roll_deg == pytest.approx(-2.0, abs=0.15) and only.next_tilt_deg == tilt
    assert left("m2") == (0.0, r.center_px, tilt) and load_h5(only.roll.artifact)[0]["band"] == [40, 99]
    # A range still railed after its moves, the focus still rising: nothing moves, which is not converged.
    r = run_job(project, "align.geometry_loop", params | {"new_tag": "m3", "roll_step_deg": 0.1})
    (only,) = r.cycles
    assert only.roll.verdict == "railed" and only.roll.moves == 2 and only.roll.gain > 0.005 and not only.roll.moved
    assert not r.converged and only.next_roll_deg == 0.0 and left("m3") == (0.0, r.center_px, tilt)
    # Cancelled in cycle 2's roll scan, or as its curve starts: what the steps before kept, and the scan and
    # the volume at the roll cycle 1 found, as cycle 2's curve left them or the move to that roll.
    for new, at, last in (("m4", "cycle 2: roll", 2), ("m6", "cycle 2, align.curve_climb", 1)):
        cancel = _core.CancelToken()
        stop = lambda _, m: cancel.cancel() if m.startswith(at) else None
        with pytest.raises(dispatch.Cancelled):
            run_job(project, "align.geometry_loop", params | {"new_tag": new}, progress=stop, cancel=cancel)
        kept = sorted(q.name for q in (project.work_dir / "artifacts").glob(f"{new}_cycle*"))
        assert kept == [f"{new}_cycle1-curve.h5", f"{new}_cycle1-rolls.h5", f"{new}_cycle2-curve.h5"][: last + 1]
        found = load_h5(project.work_dir / f"artifacts/{new}_cycle1-rolls.h5")[0]["roll_deg"]
        meta, _ = load_h5(project.work_dir / f"artifacts/{new}_cycle{last}-curve.h5")
        assert found == pytest.approx(-2.0, abs=0.15) and left(new) == (found, meta["next_center_px"], tilt)
    # A move to cycle 1's roll that fails once the frames are turned leaves them and the volume as cycle 1's curve did.
    with monkeypatch.context() as m:
        _failing(m, "recon.run", 2)
        with pytest.raises(OSError, match="disk full"):
            run_job(project, "align.geometry_loop", params | {"new_tag": "m7"})
    meta, _ = load_h5(project.work_dir / "artifacts/m7_cycle1-curve.h5")
    assert left("m7") == (0.0, meta["next_center_px"], tilt) and not list(project.work_dir.rglob(".*.kept"))
    # A cycle's kept files are not replaced without overwrite.
    (project.work_dir / "artifacts/m5_cycle3-rolls.h5").touch()
    with pytest.raises(Refused, match="m5_cycle3-rolls.h5 exists; pass overwrite"):
        run_job(project, "align.geometry_loop", params | {"new_tag": "m5"})
    # With overwrite, what an earlier run of more cycles or rounds left under this loop's names goes once cycle
    # 1's curve is found, and nothing else: a later cycle's files and the rounds' would read as this run's.
    artifacts = project.work_dir / "artifacts"
    stale = ["m2_cycle2-curve.h5", "m2_cycle3-rolls.h5", "m2_cycle3-tilts.h5", "m2_curve7.h5", "m2_rounds.h5"]
    # Scan m2_cycle2's climb curve and m2_cycle1's loop planes are not this loop's.
    others = ["m2_curve.h5", "m2_cycle1_notes.h5", "m2_cycle2_curve.h5", "m2_cycle1_rounds.h5", "m20_cycle1-curve.h5", "m3_cycle1-curve.h5"]
    for name in stale + others[:5]:
        (artifacts / name).touch()
    run_job(project, "align.geometry_loop", params | {"max_cycles": 1, "overwrite": True})
    assert not any((artifacts / q).exists() for q in stale) and all((artifacts / q).exists() for q in others)
    assert {q.name for q in artifacts.glob("m2_*")} - set(others) == {"m2_cycle1-curve.h5", "m2_cycle1-rolls.h5"}


TURN = np.arange(720) * 0.5
_T = np.radians(TURN)


def _turns(k, a=1.0, b=0.0):
    return a * np.cos(k * _T) + b * np.sin(k * _T)


def _object_move(a, b, tilt=20.0):
    """[frame, (dy, dx)] over TURN: what an in-plane move (a, b) of the object makes of its frames."""
    s = np.sin(np.radians(tilt))
    return np.column_stack([s * (b * np.cos(_T) - a * np.sin(_T)), a * np.cos(_T) + b * np.sin(_T)])


# One turn in dy and dx that no move of the object makes at tilt 20: a misalignment, which a loop must measure.
UNTIED = np.column_stack([_turns(1, 0.04, 0.03), np.sin(np.radians(20.0)) * _turns(1, 0.03, -0.04)])
# The curve a made-up loop converges to; what every measurement adds to the object's move, which no round sees;
# a creep of the curve itself, 0.021 px a round; and a few frames whose registration flips.
STAR = np.column_stack([0.5 * _turns(2, 0, 1) + 0.2 * _turns(3), 0.4 * _turns(2) - 0.3 * _turns(5, 0, 1)]) + UNTIED
DRIFT = _object_move(0.012, 0.008)
CREEP = 0.015 * np.column_stack([_turns(3), _turns(3, 0, 1)]) / np.sqrt(0.5)
FLIP = np.column_stack([0 * TURN, np.where(np.abs(TURN - 157.0) < 2.0, 0.6, 0.0)])


def _rule(**params):
    """align.curve_loop's params as a bin-2 scan binds them."""
    return curve._bound(curve.LoopParams(tag="m", volume="v.h5", new_tag="m2", **params), 2)


# The curve rule by itself: every round's frames moved by the round before's curve as it was measured.
PLAIN = {"stop_rule": "curve", "pin_translation": False, "mpe_after": 0}


def _rounds(p, seed=None, slow=0.75, fast=0.5, creep=None, flip=None, fade=0.0):
    """`curve._Path` driven as align.curve_loop drives it, by a made-up scan: frames moved by a curve measure STAR
    (moved on by `creep` each round, `flip` added every other), plus the curve's error less the object's move shrunk
    `slow`x in its two-per-turn part and `fast`x in the rest, plus the curve's move of the object carried on by DRIFT,
    in a band of focus 1 - error², less `fade` of it each round. Round k puts the next center at 100 + k/1000, and a
    center looked for is found 0.5 px on. The path, why it stopped, each round's numbers with its measured `curve`
    and its `center`, and what each round's frames, and last the loop's, were moved by."""
    path = curve._Path(TURN, 20.0, p)
    applied = np.zeros_like(STAR)
    if seed is not None:
        applied = seed
        path.start(seed[:, 0], seed[:, 1])
    two = np.column_stack([_turns(2), _turns(2, 0, 1)])
    numbers, moved, center = [], [applied], 100.0
    for k in range(p.max_rounds + 1):
        star = STAR + (0 if creep is None else k * creep)
        move, rest = curve._move(TURN, applied - star, 20.0)
        slowest = two @ np.linalg.lstsq(two, rest, rcond=None)[0]
        c = star + slow * slowest + fast * (rest - slowest) + move + DRIFT + (flip if flip is not None and k % 2 else 0)
        focus = (1 - curve._rms(rest) ** 2) * (1 - fade) ** k
        a = {"dy_px": c[:, 0], "dx_px": c[:, 1], "dy_smooth": c[:, 0], "dx_smooth": c[:, 1]}
        more = {"band_focus": focus, "curve": c, "center": center}
        numbers.append(path.add(a, focus, center, 100.0 + k / 1000) | more)
        reason = path.reason()
        dy, dx, center, look = path.next(reason is not None)
        center += 0.5 * look
        applied = np.column_stack([dy, dx])
        moved.append(applied)
        if reason:
            break
    return path, reason, numbers, moved


def test_a_curves_move_of_the_object_is_taken_out_and_the_rest_of_one_turn_left():
    rest = np.column_stack([_turns(3, 0.2, 0.1), _turns(2, -0.1, 0.3)])
    move = _object_move(0.3, -0.2)
    u = move + UNTIED + rest
    got, left = curve._move(TURN, u, 20.0)
    assert np.allclose(got, move, atol=1e-12) and np.allclose(left, UNTIED + rest, atol=1e-12)
    # The move depends on the tilt: at 35 degrees the 20-degree one is not all a move.
    assert curve._rms(curve._move(TURN, move, 35.0)[1]) > 0.01
    assert np.allclose(curve._move(TURN, _object_move(0.3, -0.2, tilt=35.0), 35.0)[1], 0, atol=1e-12)
    # Fitted to the kept frames only: frames far off elsewhere do not turn it.
    keep = np.abs(TURN - 60.0) > 7.0
    off = np.where(keep[:, None], u, u + 50.0)
    assert np.allclose(curve._move(TURN, off, 20.0, keep)[0], curve._move(TURN, u, 20.0, keep)[0], atol=1e-12)
    assert curve._rms(curve._move(TURN, off, 20.0)[0] - move) > 1.0
    # A stage curve leaves out the same move.
    less = curve._less_move(TURN, {"dy_px": u[:, 0], "dx_px": u[:, 1]}, 20.0)
    assert np.array_equal(np.column_stack([less["dy_px"], less["dx_px"]]), left)


def test_a_rounds_q_and_cosine_say_how_a_loop_ends():
    assert curve._tail(0.6, 0.95) == "contracting"  # a slow mode dying away
    assert curve._tail(0.93, 0.6) == "drift"
    assert curve._tail(1.0, -0.5) == "floor"  # noise about a fixed point
    assert curve._tail(1.0, -0.99) == "cycle"  # frames flipping between two registrations
    assert curve._tail(None, 0.5) is None and curve._tail(0.9, None) is None
    assert curve._stalled((0.02, 0.025), (0.9, 0.85), 0.03, 0.5)
    assert not curve._stalled((0.02, 0.035), (0.9, 0.85), 0.03, 0.5)  # the round before still over the limit
    assert not curve._stalled((0.02, 0.025), (0.75, 0.85), 0.03, 0.5)  # still contracting
    assert not curve._stalled((0.02, 0.025), (0.9, None), 0.03, 0.5)
    assert curve._stalled((0.02, 0.025), (0.9, 0.85), 0.03, -0.5)  # noise about a fixed point
    assert not curve._stalled((0.02, 0.025), (0.9, 0.85), 0.03, -0.85)  # turned back: the next round says


def test_the_curve_rule_needs_the_applied_and_the_pending_update_under_its_limit():
    lim = {"max_update_px": 0.02, "min_gain": 0.001, "max_center_px": 0.3}
    assert curve._converged(0.015, 0.012, 0.0004, 0.01, **lim)
    assert curve._converged(0.015, 0.012, -0.002, 0.01, **lim)  # a focus that fell is no gain
    # The frames are moved by the pending update unmeasured: a small applied one is not enough.
    assert not curve._converged(0.044, 0.0044, 0.0004, 0.01, **lim)
    assert not curve._converged(0.015, 0.05, 0.0004, 0.01, **lim)
    assert not curve._converged(0.015, 0.012, 0.002, 0.01, **lim)
    assert not curve._converged(0.015, 0.012, 0.0004, 0.5, **lim)
    for k in range(4):
        numbers = [0.0, 0.0, 0.0, 0.0]
        numbers[k] = None
        assert not curve._converged(*numbers, **lim)


def test_each_stop_rule_binds_its_own_limits_in_full_px(project):
    for tag, bin in (("b4", 4), ("b2", 2)):
        with h5py.File(project.work_dir / f"{tag}.h5", "w") as f:
            f["exchange/data"] = np.full((4, 8, 16), 500, "u2")
            f["exchange/data_white"] = np.full((1, 8, 16), 1000, "u2")
            f["exchange/data_dark"] = np.zeros((1, 8, 16), "u2")
            f["exchange/theta"] = np.arange(4, dtype="f4") * 90
        run(project, "scan.adopt", tag=tag, h5=f"{tag}.h5", bin=bin, kind="step")
    h5py.File(project.work_dir / "v.h5", "w").close()
    op = REGISTRY["align.curve_loop"]
    limits = ("max_update_px", "stall_px", "min_gain", "max_center_px")

    def bound(tag="b4", **more):
        p = dispatch.resolve(op, {"tag": tag, "volume": "v.h5", "new_tag": "m2"} | more, project)
        return p, tuple(getattr(p, k) for k in limits)

    # The change rule reads none of them, and is the default; it neither pins nor extrapolates unless told to.
    p, got = bound()
    assert p.stop_rule == "change" and p.max_change_px == 0.1 and got == (None,) * 4
    assert (p.pin_translation, p.mpe_after) == (False, 0)
    p, _ = bound(pin_translation=True, mpe_after=2)
    assert (p.stop_rule, p.pin_translation, p.mpe_after) == ("change", True, 2)
    for k in limits:
        with pytest.raises(Refused, match=f'{k}: only the curve rule reads it; pass stop_rule "curve"'):
            bound(**{k: 0.01})
    # 0.005 and 0.015 px of the scan.
    p, got = bound(stop_rule="curve")
    assert got == (0.02, 0.06, 0.001, 0.3) and (p.pin_translation, p.mpe_after) == (True, 3)
    plain, _ = bound(**PLAIN)
    assert (plain.pin_translation, plain.mpe_after) == (False, 0)
    assert bound("b2", stop_rule="curve")[1] == (0.01, 0.03, 0.001, 0.3)
    explicit = {"max_update_px": 0.03, "stall_px": 0.05, "min_gain": 0.002, "max_center_px": 0.1}
    assert bound(stop_rule="curve", **explicit)[1] == (0.03, 0.05, 0.002, 0.1)
    # A job validates its bound params again.
    assert dispatch.resolve(op, p, project) == p
    with pytest.raises(Refused, match="no scan none"):
        bound("none", stop_rule="curve")


def test_the_change_rule_stops_with_the_curve_less_its_move_still_moving_and_the_curve_rule_does_not():
    path, reason, loose, _ = _rounds(_rule())
    assert reason == "converged" and path.converged(reason) and loose[-1]["change_px"] < 0.1 and len(loose) < 5
    assert loose[-1]["pending_nonrigid_px"] > 0.05 and path.knee is None  # five of the curve rule's limit at bin 2
    path, reason, r, moved = _rounds(_rule(**PLAIN, max_rounds=8))
    assert reason == "budget" and not path.converged(reason) and len(r) == 9
    assert curve._tail(r[-1]["q"], r[-1]["cos_prev"]) == "contracting"
    # Every round's numbers are its curves': its frames were moved by the round before's curve.
    sm = [x["curve"] for x in r]
    rest = lambda u: curve._rms(curve._move(TURN, u, 20.0)[1])  # noqa: E731
    first = r[0]
    assert (first["gain"], first["applied_px"], first["applied_nonrigid_px"], first["q"], first["cos_prev"]) == (None,) * 5
    assert first["pending_nonrigid_px"] == pytest.approx(rest(sm[0])) and first["focus_vs_start"] == 0.0
    for k in range(1, len(r)):
        was = sm[k - 2] if k > 1 else 0 * STAR
        assert np.array_equal(moved[k], sm[k - 1])
        assert r[k]["applied_px"] == pytest.approx(curve._rms(sm[k - 1] - was))
        assert r[k]["applied_nonrigid_px"] == pytest.approx(rest(sm[k - 1] - was))
        assert r[k]["pending_nonrigid_px"] == pytest.approx(rest(sm[k] - sm[k - 1]))
        assert r[k]["q"] == pytest.approx(r[k]["pending_nonrigid_px"] / r[k - 1]["pending_nonrigid_px"]) and r[k]["q"] < 0.8
        assert r[k]["cos_prev"] > 0.9 and r[k]["gain"] == r[k]["band_focus"] / r[k - 1]["band_focus"] - 1
        assert r[k]["focus_vs_start"] == r[k]["band_focus"] / r[0]["band_focus"] - 1
        # The object walks on, in the update the rule leaves out.
        assert np.allclose(curve._move(TURN, sm[k] - sm[k - 1], 20.0)[0], DRIFT, atol=1e-12)
        assert r[k]["change_px"] > r[k]["pending_nonrigid_px"]
    pending = [x["pending_nonrigid_px"] for x in r]
    assert all(b < a for a, b in zip(pending, pending[1:])) and pending[-1] > 0.01
    # With rounds enough it converges, both updates under 0.01 px, and hands on its last curve as measured.
    path, reason, r, moved = _rounds(_rule(**PLAIN))
    assert reason == "converged" and path.converged(reason) and len(r) > 9
    assert r[-1]["pending_nonrigid_px"] < r[-1]["applied_nonrigid_px"] < 0.01 < r[-2]["applied_nonrigid_px"]
    assert np.array_equal(moved[-1], r[-1]["curve"])


def test_a_curve_that_creeps_on_stops_at_its_stall():
    # The curve itself creeps 0.021 px a round: the pending update settles there, over max_update_px.
    path, reason, r, _ = _rounds(_rule(**PLAIN), creep=CREEP)
    last, before = r[-1], r[-2]
    assert reason == "stalled" and path.converged(reason) and curve._tail(last["q"], last["cos_prev"]) == "drift"
    assert 0.01 < last["pending_nonrigid_px"] < 0.03 and before["pending_nonrigid_px"] < 0.03 and min(last["q"], before["q"]) >= 0.8
    assert path.knee is not None and path.knee < len(r) - 1 < 12
    # Without the stall it runs to its budget, never under max_update_px.
    path, reason, r, _ = _rounds(_rule(**PLAIN, stall_px=1e-6), creep=CREEP)
    assert reason == "budget" and not path.converged(reason) and len(r) == 13 and path.knee is None
    assert min(x["pending_nonrigid_px"] for x in r) > 0.01


def test_frames_that_flip_between_two_registrations_stop_a_loop_outside_the_curve_rule():
    path, reason, r, _ = _rounds(_rule(**PLAIN), flip=FLIP)
    last, before = r[-1], r[-2]
    assert reason == "cycle" and not path.converged(reason) and curve._tail(last["q"], last["cos_prev"]) == "cycle"
    assert last["cos_prev"] < -0.8 and before["cos_prev"] < -0.8 and len(r) < 13
    assert path.record(reason)["stop_reason"] == "cycle" and not path.record(reason)["converged"]
    # A flip under the stall is no stall: 0.039 px RMS a round, with 0.03 for the stall.
    small = FLIP * (0.4 / 0.6)
    path, reason, r, _ = _rounds(_rule(**PLAIN), flip=small)
    assert curve._rms(small) < 0.04 and reason == "cycle" and not path.converged(reason)
    last, before = r[-1], r[-2]
    assert max(last["pending_nonrigid_px"], before["pending_nonrigid_px"]) < 0.03 and min(last["q"], before["q"]) >= 0.8
    # The round before turned back once, small and no longer shrinking, and the loop went on.
    assert before["cos_prev"] < -0.8 < r[-3]["cos_prev"] and r[-3]["pending_nonrigid_px"] < 0.03 and r[-3]["q"] >= 0.8
    assert len(r) < 13


def _driven(p, pending, focus, steps=None, turn=None):
    """`curve._Path` given rounds whose pending updates, less the object's move, are `pending` px RMS along one
    curve (`turn`: the rounds whose curve points the other way), in bands of focus `focus`, each with a center
    step of 0.001 px or its `steps`. Why it stopped and the path, cut where it stops."""
    shape = np.column_stack([_turns(3), _turns(3, 0, 1)])
    shape /= curve._rms(shape)
    path, applied = curve._Path(TURN, 20.0, p), np.zeros_like(shape)
    for k, (size, sharp) in enumerate(zip(pending, focus)):
        c = applied + size * shape * (-1 if turn and k in turn else 1)
        a = {"dy_px": c[:, 0], "dx_px": c[:, 1], "dy_smooth": c[:, 0], "dx_smooth": c[:, 1]}
        path.add(a, sharp, 100.0, 100.0 + (steps[k] if steps else 0.001))
        reason = path.reason()
        dy, dx, *_ = path.next(reason is not None)
        applied = np.column_stack([dy, dx])
        if reason:
            break
    return reason, path


def test_a_loop_is_converged_only_with_its_gain_and_center_step_in_bounds():
    p = _rule(**PLAIN)
    # Both updates under 0.01 px at round 2, but its center steps 0.5 px: on to round 3.
    reason, path = _driven(p, [1.0, 0.008, 0.004, 0.002], [1.0] * 4, steps=[0.001, 0.001, 0.5, 0.001])
    assert reason == "converged" and len(path.rounds) == 4 and path.converged(reason)
    assert path.rounds[2]["center_step_px"] == pytest.approx(0.5) and path.rounds[2]["applied_nonrigid_px"] < 0.01
    # A stall waits for it too.
    reason, path = _driven(p, [1.0, 0.02, 0.02, 0.02, 0.02], [1.0] * 5, steps=[0.001, 0.001, 0.5, 0.5, 0.001])
    assert reason == "stalled" and len(path.rounds) == 5 and path.converged(reason)
    # A focus that fell ends the loop at once, and with that center step it did not converge.
    for step, inside in ((0.001, True), (0.5, False)):
        reason, path = _driven(p, [1.0, 0.02, 0.025], [1.0, 1.01, 1.0], steps=[0.001, 0.001, step])
        assert reason == "focus fell" and path.knee == 1 and path.converged(reason) is inside
        assert path.record(reason)["converged"] is inside


def test_a_focus_that_falls_with_more_than_the_stall_pending_is_not_converged():
    # Under the stall at round 1, the knee, and over it again at round 2, where the focus falls.
    reason, path = _driven(_rule(**PLAIN), [1.0, 0.02, 0.035], [1.0, 1.01, 1.0])
    assert reason == "focus fell" and path.knee == 1 and not path.converged(reason)
    assert path.rounds[-1]["pending_nonrigid_px"] == pytest.approx(0.035) and not path.record(reason)["converged"]
    # Still under it: converged.
    reason, path = _driven(_rule(**PLAIN), [1.0, 0.02, 0.025], [1.0, 1.01, 1.0])
    assert reason == "focus fell" and path.converged(reason)


def test_a_focus_that_falls_past_the_knee_ends_the_loop_where_it_is():
    # Still contracting, but every round's band loses 0.5% of focus.
    path, reason, r, moved = _rounds(_rule(**PLAIN), fade=0.005)
    knee, last = r[path.knee], r[-1]
    assert reason == "focus fell" and path.knee < len(r) - 1
    assert knee["pending_nonrigid_px"] < 0.03 < r[path.knee - 1]["pending_nonrigid_px"]
    assert last["q"] < 0.8 and last["pending_nonrigid_px"] < 0.03 and path.converged(reason)
    # The first round past the knee whose focus is 0.1% under the knee's.
    assert last["band_focus"] < knee["band_focus"] * 0.999
    assert all(x["band_focus"] >= knee["band_focus"] * 0.999 for x in r[path.knee + 1 : -1])
    # The focus picks no round: the frames are moved by the last round's curve, not the knee's.
    assert np.array_equal(moved[-1], last["curve"]) and not np.array_equal(moved[-1], knee["curve"])
    rec = path.record(reason)
    assert rec["knee_round"] == path.knee and rec["focus_vs_knee"] == last["band_focus"] / knee["band_focus"] - 1


def test_a_loop_record_is_read_back_from_its_volume(tmp_path):
    path, reason, r, _ = _rounds(_rule(**PLAIN))
    volume = tmp_path / "v.h5"
    with h5py.File(volume, "w") as f:
        f["exchange/data"] = np.zeros((2, 4, 4), np.float32)
    assert curve._recorded(volume) is None
    with h5py.File(volume, "r+") as f:
        f.require_group("tomo_pal/provenance").attrs.update(tag="m2", bin=2, center_px=100.0, tilt_deg=20.0)
    assert curve._recorded(volume) is None
    made = {"op": "align.curve_loop", "tag": "m", "new_tag": "m2", "bin": 2, "curve": "artifacts/m2_curve10.h5"}
    curve._record(volume, made | path.record(reason))
    rec = curve._recorded(volume)
    assert rec == json.loads(json.dumps(made | path.record(reason)))
    last, before = r[-1], r[-2]
    assert (rec["stop_rule"], rec["stop_reason"], rec["converged"], rec["rounds"]) == ("curve", "converged", True, len(r) - 1)
    for k in ("gain", "applied_nonrigid_px", "pending_nonrigid_px", "q", "cos_prev", "focus_vs_start"):
        assert rec[k] == last[k]
    assert (rec["pending_before_px"], rec["q_before"], rec["cos_before"]) == (before["pending_nonrigid_px"], before["q"], before["cos_prev"])
    assert rec["center_step_px"] == pytest.approx(0.001) and (rec["tail"], rec["knee_round"]) == ("contracting", path.knee)
    assert (rec["pin_translation"], rec["mpe"], rec["mpe_skipped_q"]) == (False, None, None)
    assert (rec["max_update_px"], rec["stall_px"], rec["min_gain"], rec["max_center_px"], rec["max_change_px"]) == (0.01, 0.03, 0.001, 0.3, 0.1)
    assert rec["per_round"]["pending_nonrigid_px"] == [x["pending_nonrigid_px"] for x in r]
    assert set(rec["per_round"]) == {"pending_nonrigid_px", "q", "cos_prev", "band_focus", "focus_vs_start", "on_path"}
    assert rec["per_round"]["on_path"] == [True] * len(r)
    # The provenance beside it is as it was.
    rest = {k: v for k, v in curve.provenance(volume).items() if k != "loop"}
    assert rest == {"tag": "m2", "bin": 2, "center_px": 100.0, "tilt_deg": 20.0}


@pytest.mark.skipif(os.name != "posix", reason="Windows replaces no file a reader holds: locks.replace waits for it")
def test_one_reading_a_volume_has_it_whole_and_does_not_stop_its_loop_record(tmp_path):
    path, reason, _, _ = _rounds(_rule(**PLAIN))
    volume = tmp_path / "v.h5"
    with h5py.File(volume, "w") as f:
        f["exchange/data"] = np.zeros((2, 4, 4), np.float32)
        f.require_group("tomo_pal/provenance").attrs.update(tag="m2", bin=2, center_px=100.0, tilt_deg=20.0)
    with h5py.File(volume, "r") as reader:
        curve._record(volume, {"op": "align.curve_loop", "tag": "m", "new_tag": "m2"} | path.record(reason))
        assert "loop" not in reader["tomo_pal/provenance"].attrs
    assert curve._recorded(volume)["stop_reason"] == reason


@pytest.mark.gpu
def test_a_curve_loop_under_the_curve_rule_rounds_on_where_the_change_rule_stops(project, run_job):
    _, c, _, tilt, dy, dx = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    loose = run_job(project, "align.curve_loop", {"tag": "m", "volume": v, "new_tag": "m2"})
    r = run_job(project, "align.curve_loop", {"tag": "m", "volume": v, "new_tag": "m3"} | PLAIN)
    assert (loose.stop_rule, loose.stop_reason, loose.converged, loose.knee_round) == ("change", "converged", True, None)
    assert r.stop_rule == "curve" and len(r.rounds) > len(loose.rounds)
    last = r.rounds[-1]
    fell = r.stop_reason == "focus fell" and last.pending_nonrigid_px < 0.03 and last.gain < 0.001
    assert r.converged == (r.stop_reason in ("converged", "stalled") or fell)
    # The same rounds as far as the change rule's go: its stop left the curve rule's limit, 0.005 px of the scan, many times over.
    for a, b in zip(loose.rounds, r.rounds):
        assert b.pending_nonrigid_px == pytest.approx(a.pending_nonrigid_px, rel=1e-3)
    assert loose.rounds[-1].pending_nonrigid_px > 0.01
    curves = [load_h5(q.curve)[1] for q in r.rounds]
    theta, sm = curves[0]["theta_deg"], [np.column_stack([a["dy_smooth"], a["dx_smooth"]]) for a in curves]
    for k in range(1, len(r.rounds)):
        a, b = r.rounds[k - 1], r.rounds[k]
        assert b.pending_nonrigid_px == pytest.approx(curve._rms(curve._move(theta, sm[k] - sm[k - 1], tilt)[1]))
        assert b.pending_nonrigid_px <= b.change_px + 1e-12 and b.q == pytest.approx(b.pending_nonrigid_px / a.pending_nonrigid_px)
        assert b.gain == b.band_focus / a.band_focus - 1 and b.focus_vs_start == b.band_focus / r.rounds[0].band_focus - 1
    assert r.rounds[-1].pending_nonrigid_px < loose.rounds[-1].pending_nonrigid_px
    # The later rounds do not leave the curve the frames were moved by.
    err = [np.sqrt(np.mean((a["dx_px"] - (dx - dx.mean())) ** 2)) for a in curves]
    assert err[-1] <= err[len(loose.rounds) - 1] + 0.01
    # Each loop's volume says where it stopped.
    for q, tag in ((loose, "m2"), (r, "m3")):
        rec, last = curve._recorded(q.artifacts[1]), q.rounds[-1]
        assert (rec["op"], rec["tag"], rec["new_tag"], rec["bin"]) == ("align.curve_loop", "m", tag, 2)
        assert (rec["stop_rule"], rec["stop_reason"], rec["converged"]) == (q.stop_rule, q.stop_reason, q.converged)
        assert (rec["rounds"], rec["tail"], rec["knee_round"]) == (len(q.rounds) - 1, q.tail, q.knee_round)
        assert (rec["pending_nonrigid_px"], rec["applied_nonrigid_px"], rec["gain"]) == (
            last.pending_nonrigid_px,
            last.applied_nonrigid_px,
            last.gain,
        )
        assert rec["center_step_px"] == abs(last.next_center_px - last.center_px)
        assert rec["curve"] == f"artifacts/{tag}_curve{len(q.rounds) - 1}.h5" and q.curve == last.curve == q.artifacts[-1]
        assert rec["per_round"]["band_focus"] == [x.band_focus for x in q.rounds]
    assert (curve._recorded(loose.artifacts[1])["max_update_px"], curve._recorded(r.artifacts[1])["max_update_px"]) == (None, 0.01)


def test_mpe_finds_a_linear_iterations_fixed_point_from_four_iterates():
    rng = np.random.default_rng(3)
    star = rng.normal(size=40)
    q, _ = np.linalg.qr(rng.normal(size=(40, 40)))

    def iterates(rates, n=4):
        a = q @ np.diag(rates) @ q.T
        xs = [rng.normal(size=40)]
        for _ in range(n - 1):
            xs.append(star + a @ (xs[-1] - star))
        return xs

    # The error shrinks 0.8x in one subspace and 0.5x in the other: two modes, exact from four iterates.
    xs = iterates([0.8] * 20 + [0.5] * 20)
    s, gamma = curve._mpe(xs)
    assert np.allclose(s, star, atol=1e-9) and gamma.sum() == pytest.approx(1.0) and len(gamma) == 3
    # Three modes: not exact, but nearer than the last iterate.
    xs = iterates([0.85] * 10 + [0.6] * 15 + [0.3] * 15)
    s, _ = curve._mpe(xs)
    assert np.linalg.norm(s - star) < np.linalg.norm(xs[-1] - star)
    # Too few iterates, and an iteration that moves the same step each time (no fixed point): none.
    assert curve._mpe(xs[:2]) is None
    assert curve._mpe([xs[0] + k * np.ones(40) for k in range(4)]) is None


def _moves(u):
    """Curve `u` over TURN as its object's move at tilt 20 and the rest."""
    return curve._move(TURN, u, 20.0)


def test_the_rounds_after_the_first_keep_the_first_curves_move_of_the_object():
    path, reason, r, moved = _rounds(_rule(stop_rule="curve", mpe_after=0))
    assert reason == "converged" and path.converged(reason)
    sm = [x["curve"] for x in r]
    pin = _moves(sm[0])[0]
    # Round 1's frames are moved by round 0's curve as it was measured; later ones, and the loop's, by the
    # round before's with the first curve's move of the object.
    assert np.array_equal(moved[1], sm[0]) and r[0]["pin_step_px"] == 0.0
    for k in range(2, len(moved)):
        assert np.allclose(_moves(moved[k])[0], pin, atol=1e-12)
        assert np.allclose(_moves(moved[k])[1], _moves(sm[k - 1])[1], atol=1e-12)
        assert r[k - 1]["pin_step_px"] == pytest.approx(curve._rms(pin - _moves(sm[k - 1])[0]))
        assert r[k - 1]["pin_step_px"] == pytest.approx(curve._rms(DRIFT))  # what one round adds, not what k rounds do
    of, step = path.handed
    assert of == len(r) - 1 and np.allclose(moved[-1], sm[-1] + step, atol=1e-15) and np.array_equal(path.applied, moved[-1])
    # The rest of one turn is not pinned: it is measured, from half of it in the first curve.
    untied = np.column_stack([np.concatenate([UNTIED[:, 0], UNTIED[:, 1]])])
    part = lambda u: (np.linalg.lstsq(untied, np.concatenate([u[:, 0], u[:, 1]]), rcond=None)[0][0])  # noqa: E731
    assert part(sm[0]) == pytest.approx(0.5) and part(moved[-1]) == pytest.approx(1.0, abs=0.01)
    # Unpinned, the same loop walks the object on by DRIFT every round.
    _, _, loose, walked = _rounds(_rule(**PLAIN))
    assert curve._rms(_moves(walked[-1])[0] - _moves(walked[1])[0]) == pytest.approx((len(loose) - 1) * curve._rms(DRIFT))
    assert all(x["pin_step_px"] is None for x in loose)


def test_a_seeded_loop_keeps_the_seeds_move_of_the_object_from_round_1():
    seed = 0.9 * STAR + _object_move(0.2, -0.1)
    path, reason, r, moved = _rounds(_rule(stop_rule="curve", mpe_after=0), seed=seed)
    assert reason == "converged" and r[0]["pin_step_px"] == pytest.approx(curve._rms(DRIFT))
    assert r[0]["pending_nonrigid_px"] == pytest.approx(curve._rms(_moves(r[0]["curve"] - seed)[1])) and r[1]["q"] is not None
    for k in range(1, len(moved)):
        assert np.allclose(_moves(moved[k])[0], _object_move(0.2, -0.1), atol=1e-12)


def test_one_extrapolated_round_lands_on_the_fixed_point_and_the_curve_rule_stops_after_it():
    path, reason, r, moved = _rounds(_rule(stop_rule="curve"))
    # Rounds 0-3 plain, round 4 at the extrapolated curve, round 5 confirms it: two modes, so exact.
    assert reason == "converged" and len(r) == 6 and [x["mpe"] for x in r] == [False] * 4 + [True, False]
    assert all(x["on_path"] for x in r) and r[3]["q"] < 0.8 and path.mpe_skipped_q is None
    m = path.mpe
    assert (m.round, m.kept, len(m.gamma)) == (4, True, 3) and sum(m.gamma) == pytest.approx(1.0)
    assert m.pending_after_px == r[4]["pending_nonrigid_px"] < 1e-9 < m.pending_before_px == r[3]["pending_nonrigid_px"]
    assert m.step_nonrigid_px == pytest.approx(curve._rms(_moves(moved[4] - r[3]["curve"])[1]))
    assert np.allclose(_moves(moved[4])[1], STAR, atol=1e-9)
    assert np.allclose(_moves(moved[4])[0], _moves(r[0]["curve"])[0], atol=1e-12)  # pinned as the rounds are
    # The extrapolated curve has no measured center: it is looked for from round 3's.
    assert [x["center"] for x in r] == pytest.approx([100.0, 100.0, 100.001, 100.002, 100.503, 100.004])
    assert r[5]["applied_nonrigid_px"] < 1e-9 and r[5]["gain"] < 0.001
    rec = path.record(reason)
    assert rec["mpe"] == m.model_dump() and rec["per_round"]["on_path"] == [True] * 6 and rec["pin_translation"]
    # No round follows an extrapolated last one, so none is extrapolated.
    path, _, r, _ = _rounds(_rule(stop_rule="curve", max_rounds=4))
    assert path.mpe is None and not any(x["mpe"] for x in r)


def test_an_extrapolated_round_that_leaves_more_to_move_is_not_built_on(monkeypatch):
    # A bad extrapolation: three steps back the way the curves came.
    back = lambda xs: (np.ravel(xs[-1]) - 3 * (np.ravel(xs[-1]) - np.ravel(xs[-2])), np.zeros(len(xs) - 1))  # noqa: E731
    monkeypatch.setattr(curve, "_mpe", back)
    path, reason, r, moved = _rounds(_rule(stop_rule="curve"))
    m = path.mpe
    assert not m.kept and m.pending_after_px > m.pending_before_px
    assert [x["mpe"] for x in r[:6]] == [False] * 4 + [True, False] and [x["on_path"] for x in r[:6]] == [True] * 4 + [False, True]
    # Round 5's frames are moved by round 3's curve, pinned, at round 3's next center: on from where the plain loop was.
    assert np.allclose(_moves(moved[5])[1], _moves(r[3]["curve"])[1], atol=1e-12)
    assert np.allclose(_moves(moved[5])[0], _moves(r[0]["curve"])[0], atol=1e-12)
    assert r[5]["center"] == pytest.approx(100.003)
    # The round is off the loop's path: round 5's numbers are against round 3's, and the loop did not end at round 4.
    assert r[5]["q"] == pytest.approx(r[5]["pending_nonrigid_px"] / r[3]["pending_nonrigid_px"])
    assert r[5]["gain"] == r[5]["band_focus"] / r[3]["band_focus"] - 1
    assert reason == "converged" and len(r) > 6 and path.record(reason)["per_round"]["on_path"][4] is False
    # By the change rule too: what round 5 moved the curve by is from round 3's, which it went on from.
    path, _, r, _ = _rounds(_rule(mpe_after=3, max_change_px=1e-6))
    assert [x["on_path"] for x in r[:6]] == [True] * 4 + [False, True]
    assert r[4]["change_px"] == curve._rms(r[4]["curve"] - r[3]["curve"])
    assert r[5]["change_px"] == curve._rms(r[5]["curve"] - r[3]["curve"]) != curve._rms(r[5]["curve"] - r[4]["curve"])
    # A step ten times the last round's update is not taken at all.
    far = lambda xs: (np.ravel(xs[-1]) - 11 * (np.ravel(xs[-1]) - np.ravel(xs[-2])), np.zeros(len(xs) - 1))  # noqa: E731
    monkeypatch.setattr(curve, "_mpe", far)
    path, _, r, _ = _rounds(_rule(stop_rule="curve"))
    assert path.mpe is None and not any(x["mpe"] for x in r)


def test_a_loop_that_no_longer_contracts_extrapolates_nothing():
    path, reason, r, _ = _rounds(_rule(stop_rule="curve", max_rounds=5), slow=0.95, fast=0.9)
    assert path.mpe is None and path.mpe_skipped_q == r[3]["q"] >= 0.8 and not any(x["mpe"] for x in r)
    assert reason == "budget" and path.record(reason)["mpe_skipped_q"] == r[3]["q"]


def test_a_default_loop_hands_each_round_its_curve_as_it_was_measured():
    p = _rule()
    assert (p.stop_rule, p.pin_translation, p.mpe_after) == ("change", False, 0)
    path = curve._Path(TURN, 20.0, p)
    for k, stop in enumerate((False, False, True)):
        c = (0.5 + 0.1 * k) * STAR
        a = {"dy_px": c[:, 0].copy(), "dx_px": c[:, 1].copy(), "dy_smooth": c[:, 0], "dx_smooth": c[:, 1]}
        path.add(a, 1.0, 100.0, 100.25 + k)
        dy, dx, center, look = path.next(stop)
        # The arrays themselves, and no curve of the loop's own to write.
        assert dy is a["dy_px"] and dx is a["dx_px"] and (center, look) == (100.25 + k, False) and path.handed == (k, None)


@pytest.mark.gpu
def test_a_pinned_curve_loop_moves_the_frames_by_its_applied_curve(project, run_job):
    _, c, _, tilt, dy, dx = _curve_scan(project)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    params = {"tag": "m", "volume": v, "new_tag": "m2", "stop_rule": "curve", "max_rounds": 6}
    r = run_job(project, "align.curve_loop", params)
    applied = project.work_dir / "artifacts/m2_applied.h5"
    n = len(r.rounds) - 1
    assert r.curve == str(applied.resolve()) == r.artifacts[-1] and r.artifacts[3:-1] == [q.curve for q in r.rounds]
    meta, a = load_h5(applied)
    assert (meta["kind"], meta["tag"], meta["from"], meta["tilt_deg"]) == ("applied", "m", f"artifacts/m2_curve{n}.h5", tilt)
    assert (meta["next_center_px"], meta["center_px"]) == (r.center_px, r.rounds[-1].center_px)
    curves = [load_h5(q.curve)[1] for q in r.rounds]
    theta, sm = curves[0]["theta_deg"], [np.column_stack([q["dy_smooth"], q["dx_smooth"]]) for q in curves]
    moves = lambda u: curve._move(theta, u, tilt)  # noqa: E731
    got = np.column_stack([a["dy_smooth"], a["dx_smooth"]])
    # The last round's curve with round 0's move of the object, which the scan's mark and the volume's record name.
    assert np.allclose(moves(got)[0], moves(sm[0])[0], atol=1e-9) and np.allclose(moves(got)[1], moves(sm[n])[1], atol=1e-9)
    step = got - sm[n]
    assert np.allclose(np.column_stack([a["dy_px"], a["dx_px"]]), np.column_stack([curves[n]["dy_px"], curves[n]["dx_px"]]) + step)
    assert meta["pin_step_px"] == r.rounds[n].pin_step_px == pytest.approx(curve._rms(step)) and r.rounds[0].pin_step_px == 0.0
    with h5py.File(r.artifacts[0]) as f:
        assert json.loads(f["tomo_pal"].attrs["curve"])["curve"] == "artifacts/m2_applied.h5"
    rec = curve._recorded(r.artifacts[1])
    assert (rec["curve"], rec["pin_translation"], rec["stop_reason"]) == ("artifacts/m2_applied.h5", True, r.stop_reason)
    assert rec["mpe"] == (r.mpe and r.mpe.model_dump()) and rec["per_round"]["on_path"] == [q.on_path for q in r.rounds]
    # The report reads that record, and judges the loop as it judged itself.
    (state,) = run(project, "align.loop_report", volumes=[r.artifacts[1]]).loops
    assert (state.read_from, state.tag, state.stop_reason, state.rounds) == ("record", "m2", r.stop_reason, n)
    assert state.meets == r.converged and (state.max_update_px, state.stall_px) == (0.01, 0.03)
    assert state.pending_nonrigid_px == r.rounds[n].pending_nonrigid_px
    (state,) = run(project, "align.loop_report", volumes=[v]).loops
    assert (state.read_from, state.meets, state.max_update_px) == ("none", False, 0.01) and state.why.startswith("no loop record")
    # Round 1 measured frames moved by round 0's curve as it was; a pinned step is all move, so it is in no round's pending update.
    for k in range(1, n + 1):
        if not r.rounds[k].mpe and r.rounds[k - 1].on_path:
            assert r.rounds[k].pending_nonrigid_px == pytest.approx(curve._rms(moves(sm[k] - sm[k - 1])[1]))
    # At most one round is extrapolated, the one after round 3, and it is on the path only if it left less to move.
    flags = [q.mpe for q in r.rounds]
    if r.mpe is None:
        assert not any(flags)
    else:
        m = r.mpe
        assert flags == [k == 4 for k in range(n + 1)] and m.round == 4 and r.rounds[4].on_path == m.kept
        assert m.kept == (m.pending_after_px < m.pending_before_px) and m.pending_after_px == r.rounds[4].pending_nonrigid_px
    assert all(q.on_path for k, q in enumerate(r.rounds) if k != 4) and r.rounds[-1].on_path
    # The curve is one any op takes: it moves frames, seeds a loop, and goes into a stage curve.
    run_job(project, "align.curve_apply", {"tag": "m", "curve": r.curve, "new_tag": "m4"})
    assert run(project, "align.stage_curve", curves=[r.curve]).artifacts
    again = run_job(project, "align.curve_loop", params | {"new_tag": "m5", "seed": r.curve, "max_rounds": 2})
    assert again.rounds[0].pending_nonrigid_px < r.rounds[1].pending_nonrigid_px and again.rounds[0].pin_step_px > 0
    # It is not replaced without overwrite, before any round; a loop that writes none removes the one it replaces.
    (project.work_dir / "artifacts/m6_applied.h5").touch()
    with pytest.raises(Refused, match="m6_applied.h5 exists; pass overwrite"):
        run_job(project, "align.curve_loop", params | {"new_tag": "m6"})
    assert not (project.work_dir / "artifacts/m6_rounds.h5").exists()
    # Not the curve it was seeded with, though: a loop that goes on under its own tag keeps its seed.
    plain = {"tag": "m", "volume": v, "new_tag": "m2", "overwrite": True}
    on = run_job(project, "align.curve_loop", plain | {"seed": r.curve, "max_rounds": 1})
    assert applied.exists() and on.curve == on.rounds[-1].curve
    loose = run_job(project, "align.curve_loop", plain)
    assert not applied.exists() and loose.curve == loose.rounds[-1].curve == loose.artifacts[-1]


def test_frame_shifts_bridge_a_run_of_frames_under_fail_cc_which_far_px_takes_for_the_curve():
    th = np.arange(600) * 0.6
    rng = np.random.default_rng(4)
    slow = np.column_stack([6 * np.sin(np.radians(2 * th)), 8 * np.cos(np.radians(3 * th))])
    m = slow + rng.normal(0, 0.4, slow.shape)
    m[300:305] += (50.0, -50.0)
    cc = np.full(600, 0.8)
    cc[300:305] = 0.2
    cc[100:102] = 0.3
    sigma = 1 / 0.6
    # By their shifts alone the run's middle frames are their own neighbours' median: the curve goes through them.
    own, smooth, far = curve.frame_shifts(th, m, sigma, 5.0)
    assert not far[302] and np.abs(smooth[302] - slow[302]).max() > 20
    # Without both the correlations and a limit, nothing changes.
    for more in ((cc, None), (None, 0.5)):
        for a, b in zip(curve.frame_shifts(th, m, sigma, 5.0, *more), (own, smooth, far)):
            np.testing.assert_array_equal(a, b)
    own, smooth, far = curve.frame_shifts(th, m, sigma, 5.0, cc, 0.5)
    # Five in a row are a run; two are not, and their shifts are their own.
    assert np.flatnonzero(far).tolist() == [300, 301, 302, 303, 304]
    keep = ~far
    want = slow - m[keep].mean(axis=0)
    assert np.abs(smooth[295:310] - want[295:310]).max() < 0.6
    np.testing.assert_array_equal(own[300:305], smooth[300:305])
    np.testing.assert_allclose(own[keep], m[keep] - m[keep].mean(axis=0))
    assert curve._runs(np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1], bool), 3).tolist() == [False] * 3 + [True] * 3 + [False] + [True] * 4
    assert not curve._runs(np.zeros(5, bool), 3).any() and curve._runs(np.ones(3, bool), 3).all()
    # Closed, the last is next to the first.
    ends = np.array([1, 0, 0, 1, 1, 0, 1, 1], bool)
    assert not curve._runs(ends, 3).any() and curve._runs(ends, 3, True).tolist() == [True] + [False] * 5 + [True] * 2
    assert curve._runs(np.ones(4, bool), 3, True).all() and not curve._runs(np.zeros(4, bool), 3, True).any()


def _slow(th, seed=4, noise=0.3):
    """A slow curve over angles `th` and measurements about it."""
    slow = np.column_stack([6 * np.sin(np.radians(2 * th)), 8 * np.cos(np.radians(3 * th))])
    return slow, slow + np.random.default_rng(seed).normal(0, noise, slow.shape)


def test_a_failed_run_takes_in_the_frames_at_its_ends_that_sit_far_off_the_bridge():
    # As the 261109 SOC100 scan at 8340 eV: the frames at a run's ends correlate just over the limit, on the
    # failed registration all the same; one frame inside the run registered.
    th = np.arange(720) * 0.5
    slow, m = _slow(th)
    m[100:130] += (120.0, -90.0)
    cc = np.full(720, 0.8)
    cc[102:127] = 0.2
    cc[[100, 101, 127, 128, 129]] = 0.55
    m[114], cc[114] = slow[114], 0.7
    cc[[130, 131]] = 0.55  # just over it too, and where they should be
    run = [k for k in range(100, 130) if k != 114]
    failed = curve.failed_runs(th, m, 2.0, 5.0, cc, 0.5)
    assert np.flatnonzero(failed).tolist() == run
    own, smooth, far = curve.frame_shifts(th, m, 2.0, 5.0, cc, 0.5)
    assert np.flatnonzero(far).tolist() == run
    want = slow - m[~far].mean(axis=0)
    assert np.abs(smooth - want).max() < 1.0
    np.testing.assert_array_equal(own[114], m[114] - m[~far].mean(axis=0))
    # By the runs alone the curve goes through the frames at their ends.
    low = curve._runs(cc < 0.5, 3)
    assert low.sum() == 24 and not low[[100, 101, 114, 127, 128, 129]].any()
    # No run, no frame: a limit that finds none leaves the shifts as they are without one.
    for a, b in zip(curve.frame_shifts(th, m, 2.0, 5.0, cc, 0.1), curve.frame_shifts(th, m, 2.0, 5.0)):
        np.testing.assert_array_equal(a, b)
    assert not curve.failed_runs(th, m, 2.0, 5.0, cc, 0.1).any()


def test_a_failed_run_goes_on_across_the_end_of_a_whole_turn():
    th = np.arange(720) * 0.5
    slow, clean = _slow(th)
    seam = [0, 1, 718, 719]
    cc = np.full(720, 0.8)
    cc[seam] = 0.2
    # Under far_px or far over it: the correlations say it.
    for off in (3.0, 80.0):
        m = clean.copy()
        m[seam] += off
        own, smooth, far = curve.frame_shifts(th, m, 2.0, 5.0, cc, 0.5)
        assert np.flatnonzero(far).tolist() == seam and curve._closed(th)
        assert np.abs(smooth - (slow - m[~far].mean(axis=0))).max() < 0.5
    # Half a turn has two ends: two frames at each are no run.
    half = th[:360]
    assert not curve._closed(half) and not curve._closed(th[::40][:5])
    cc = np.full(360, 0.8)
    cc[[0, 1, 358, 359]] = 0.2
    assert not curve.failed_runs(half, clean[:360], 2.0, 5.0, cc, 0.5).any()
    # A turn closed at 360 degrees is a whole one.
    assert curve._closed(np.arange(721) * 0.5)


def test_a_frame_known_to_have_failed_stays_failed_whatever_it_measures_now():
    th = np.arange(720) * 0.5
    slow, m = _slow(th)
    m[100:110] += (60.0, -40.0)
    cc = np.full(720, 0.8)
    cc[101:110] = 0.2
    cc[100] = 0.51
    run = list(range(100, 110))
    first = curve.failed_runs(th, m, 2.0, 5.0, cc, 0.5)
    assert np.flatnonzero(first).tolist() == run
    # A round on, the frame at the run's end is where it should be: by this round alone it registered.
    m[100], cc[100] = slow[100], 0.7
    assert np.flatnonzero(curve.failed_runs(th, m, 2.0, 5.0, cc, 0.5)).tolist() == run[1:]
    assert np.flatnonzero(curve.failed_runs(th, m, 2.0, 5.0, cc, 0.5, first)).tolist() == run
    own, smooth, far = curve.frame_shifts(th, m, 2.0, 5.0, cc, 0.5, first)
    assert np.flatnonzero(far).tolist() == run and np.array_equal(own[100], smooth[100])
    # A run grows from a known frame as from one of this round's.
    m[98:100] += (60.0, -40.0)
    assert np.flatnonzero(curve.failed_runs(th, m, 2.0, 5.0, cc, 0.5, first)).tolist() == [98, 99] + run
    # Known frames alone are failed too, and without a limit they are not read.
    cc[:] = 0.8
    assert np.flatnonzero(curve.failed_runs(th, m, 2.0, 5.0, cc, 0.5, first)).tolist() == [98, 99] + run
    for a, b in zip(curve.frame_shifts(th, m, 2.0, 5.0, known=first), curve.frame_shifts(th, m, 2.0, 5.0)):
        np.testing.assert_array_equal(a, b)


def test_a_curve_measured_without_fail_cc_is_named_as_before():
    # The names upstream's align.curve_measure gives these params.
    p = curve.MeasureParams(tag="m", volume="v.h5")
    assert curve._measure_out(p, None) == {"out": "artifacts/m_curve_cvolume_fdac6d.h5"}
    own = curve.MeasureParams(tag="m", volume="v.h5", center_px=132.5, per_frame=True, z=(0, 80))
    assert curve._measure_out(own, None) == {"out": "artifacts/m_curve_c132p5_06ec5c.h5"}
    # With one, another file.
    assert curve._measure_out(p.model_copy(update={"fail_cc": 0.5}), None) != curve._measure_out(p, None)
    assert curve._measure_out(p.model_copy(update={"fail_cc": 0.5}), None) != curve._measure_out(p.model_copy(update={"fail_cc": 0.4}), None)


def test_a_pinned_loop_fits_the_objects_move_to_the_frames_that_registered():
    # A seed that follows a run of failed registrations, 130 px off over 14 degrees.
    bad = np.abs(TURN - 60.0) < 7.0
    seed = 0.9 * STAR + _object_move(0.2, -0.1)
    off = seed + np.where(bad[:, None], 130.0, 0.0)
    c = STAR + _object_move(0.2, -0.1) + DRIFT
    a = {"dy_px": c[:, 0], "dx_px": c[:, 1], "dy_smooth": c[:, 0], "dx_smooth": c[:, 1]}

    def first(keep):
        path = curve._Path(TURN, 20.0, _rule(stop_rule="curve", mpe_after=0, fail_cc=0.5))
        path.start(off[:, 0], off[:, 1])
        r = path.add(a, 1.0, 100.0, 100.0, keep)
        dy, dx, *_ = path.next(False)
        return r, curve._move(TURN, np.column_stack([dy, dx]), 20.0, keep)[0], path

    # Fitted to the other frames, the pinned move is the object's, and the round's numbers are theirs.
    r, pinned, path = first(~bad)
    assert curve._rms(pinned - _object_move(0.2, -0.1)) < 0.1 and r["n_failed"] == bad.sum() == 27
    assert r["pending_nonrigid_px"] == pytest.approx(curve._rms(curve._move(TURN, c - off, 20.0, ~bad)[1][~bad])) and r["pending_nonrigid_px"] < 0.1
    assert path.record(None)["fail_cc"] == 0.5
    # Fitted through them, it is voxels off, and the failed frames are most of what is left to move.
    r, pinned, _ = first(None)
    assert curve._rms(pinned - _object_move(0.2, -0.1)) > 5 and r["pending_nonrigid_px"] > 20 and r["n_failed"] is None


def test_every_rounds_numbers_its_pin_and_its_extrapolation_leave_out_the_failed_frames():
    bad = np.abs(TURN - 60.0) < 7.0
    keep = ~bad

    def loop(junk):
        """Five rounds whose curves are `junk` px off, another way each round, at the failed frames."""
        path = curve._Path(TURN, 20.0, _rule(stop_rule="curve", mpe_after=2, fail_cc=0.5))
        rounds, moved, curves = [], [np.zeros_like(STAR)], []
        for k in range(5):
            rest = curve._move(TURN, moved[-1] - STAR, 20.0, keep)[1]
            c = STAR + 0.6 * rest + _object_move(0.2, -0.1) + k * DRIFT
            c = np.where(bad[:, None], c + junk * (k + 1) * (-1) ** k, c)
            a = {"dy_px": c[:, 0], "dx_px": c[:, 1], "dy_smooth": c[:, 0], "dx_smooth": c[:, 1]}
            rounds.append(path.add(a, 1.0, 100.0, 100.0, keep))
            dy, dx, *_ = path.next(False)
            moved.append(np.column_stack([dy, dx]))
            curves.append(c)
        return path, rounds, moved, curves

    path, r, moved, c = loop(40.0)
    clean, r0, moved0, _ = loop(0.0)
    names = ("applied_px", "applied_nonrigid_px", "pending_nonrigid_px", "q", "cos_prev", "pin_step_px", "mpe", "on_path", "n_failed")
    rest = lambda u: curve._move(TURN, u, 20.0, keep)[1][keep]  # noqa: E731
    for k in range(5):
        # What the bridge is at the failed frames changes no number of any round, nor where the kept frames go.
        for n in names:
            assert r[k][n] == (r0[k][n] if r0[k][n] is None else pytest.approx(r0[k][n], rel=1e-9, abs=1e-12)), (k, n)
        assert np.allclose(moved[k + 1][keep], moved0[k + 1][keep], atol=1e-9) and r[k]["n_failed"] == 27
        assert r[k]["pending_nonrigid_px"] == pytest.approx(curve._rms(rest(c[k] - moved[k])))
        if k and r[k - 1]["on_path"] and r[k]["on_path"]:
            assert r[k]["applied_px"] == pytest.approx(curve._rms((moved[k] - moved[k - 1])[keep]))
            assert r[k]["applied_nonrigid_px"] == pytest.approx(curve._rms(rest(moved[k] - moved[k - 1])))
            assert r[k]["cos_prev"] == pytest.approx(curve._cosine(rest(c[k] - moved[k]), rest(c[k - 1] - moved[k - 1])))
        # Every curve handed on has the first one's move of the object, as the kept frames give it.
        if k:
            pin = curve._move(TURN, c[0], 20.0, keep)[0]
            assert np.allclose(curve._move(TURN, moved[k + 1], 20.0, keep)[0], pin, atol=1e-9)
            assert curve._rms(curve._move(TURN, moved[k + 1], 20.0)[0] - pin) > 1  # through the failed frames it is another
    # Round 3 was extrapolated, with the weights the kept frames give.
    assert path.mpe.round == 3 and r[3]["mpe"] and path.mpe.gamma == pytest.approx(clean.mpe.gamma, rel=1e-9)
    assert path.mpe.step_nonrigid_px == pytest.approx(clean.mpe.step_nonrigid_px, rel=1e-9) and path.mpe.kept == clean.mpe.kept
    # Over every frame the numbers would be the failed frames'.
    assert curve._rms(curve._move(TURN, c[1] - moved[1], 20.0)[1]) > 100 * r[1]["pending_nonrigid_px"]


@pytest.mark.gpu
def test_a_run_of_frames_under_fail_cc_is_bridged_and_reported(project, run_job, monkeypatch):
    _, c, _, tilt, dy, dx = _curve_scan(project, scrambled=range(40, 46))
    params = {"tag": "m", "volume": "vol.h5", "center_px": c, "tilt_deg": tilt, "z": [0, 80], "step_deg": 4.0, "smooth_deg": 0.0}
    plain = run_job(project, "align.curve_measure", params)
    meta, before = load_h5(plain.artifacts[0])
    cc = before["measured"][:, 3]
    assert cc[40:46].max() < 0.5 < np.delete(cc, range(40, 46)).min()
    assert plain.n_failed is None and "failed" not in before and "n_failed" not in meta
    r = run_job(project, "align.curve_measure", params | {"fail_cc": 0.5})
    meta, a = load_h5(r.artifacts[0])
    assert r.artifacts[0] != plain.artifacts[0] and r.n_failed == meta["n_failed"] == 6 and r.n_far >= 6
    assert np.flatnonzero(a["failed"]).tolist() == list(range(40, 46))
    # The curve crosses the run in a line between the frames on either side of it, whatever the run's own shifts.
    theta, ends = a["theta_deg"], [39, 46]
    for k in ("dy_smooth", "dx_smooth"):
        np.testing.assert_allclose(a[k][40:46], np.interp(theta[40:46], theta[ends], a[k][ends]))
        np.testing.assert_array_equal(a[k.replace("smooth", "px")], a[k])
    # Every second frame measured: the scan's frames between a run's first and last measured ones are in it.
    half = run_job(project, "align.curve_measure", params | {"fail_cc": 0.5, "step_deg": 8.0})
    assert np.flatnonzero(load_h5(half.artifacts[0])[1]["failed"]).tolist() == [40, 41, 42, 43, 44] and half.n_failed == 5
    with pytest.raises(Refused, match="fail_cc 0.99: every measured frame is under it"):
        run_job(project, "align.curve_measure", params | {"fail_cc": 0.99})
    # A loop bridges the run every round, counts it, and says which frames in its result, its curve and its record.
    save_h5(project.work_dir / "seed.h5", {"tag": "m"}, theta_deg=theta, dy_px=dy, dx_px=dx)
    v = run_job(project, "recon.run", {"tag": "m", "center_px": c, "tilt_deg": tilt}).artifacts[0]
    loop = {"tag": "m", "volume": v, "new_tag": "m2", "seed": "seed.h5", "max_rounds": 2, "pin_translation": True}
    r = run_job(project, "align.curve_loop", loop | {"fail_cc": 0.5})
    assert r.failed_frames == list(range(40, 46)) and [q.n_failed for q in r.rounds] == [6] * len(r.rounds)
    assert np.flatnonzero(load_h5(r.curve)[1]["failed"]).tolist() == r.failed_frames and Path(r.curve).name == "m2_applied.h5"
    rec = curve._recorded(r.artifacts[1])
    assert (rec["fail_cc"], rec["failed_frames"], rec["z"]) == (0.5, r.failed_frames, list(r.z))
    for q in r.rounds:
        _, a = load_h5(q.curve)
        assert np.flatnonzero(a["failed"]).tolist() == r.failed_frames
        np.testing.assert_allclose(a["dx_smooth"][40:46], np.interp(theta[40:46], theta[ends], a["dx_smooth"][ends]), atol=0.3)
    without = run_job(project, "align.curve_loop", loop | {"new_tag": "m3"})
    assert without.failed_frames is None and [q.n_failed for q in without.rounds] == [None] * len(without.rounds)
    assert "failed" not in load_h5(without.curve)[1] and curve._recorded(without.artifacts[1])["failed_frames"] is None
    # A frame that failed in round 0 and registers in the rounds after it stays failed: in and out of its run by
    # turns, it turns the curve back and forth (261109 SOC100, 8348 eV: one frame of 33, and the loop ended in a cycle).
    registered, calls = curve._registered, []

    def flickering(*args):
        m = registered(*args)
        calls.append(len(calls))
        if calls[-1]:
            m[40] = (*m[39, :2], 0.9)
        return m

    monkeypatch.setattr(curve, "_registered", flickering)
    r = run_job(project, "align.curve_loop", loop | {"fail_cc": 0.5, "new_tag": "m4"})
    assert len(calls) == len(r.rounds) == 3 and [q.n_failed for q in r.rounds] == [6] * 3 and r.failed_frames == list(range(40, 46))


def test_a_loop_report_judges_each_volumes_record_by_the_curve_rule_and_gates_a_map(project):
    def volume(name, record=None, bin=2):
        with h5py.File(project.work_dir / name, "w") as f:
            f["exchange/data"] = np.zeros((2, 4, 4), np.float32)
            f.require_group("tomo_pal/provenance").attrs.update(tag="m2", bin=bin, center_px=100.0, tilt_deg=20.0)
        if record is not None:
            made = {"op": "align.curve_loop", "tag": "m", "new_tag": name[:-3], "bin": bin, "curve": "artifacts/c.h5"}
            curve._record(project.work_dir / name, made | record)
        return name

    def looped(p, **how):
        path, reason, _, _ = _rounds(p, **how)
        return path.record(reason)

    def report(*volumes, **more):
        return run(project, "align.loop_report", volumes=list(volumes), **more)

    inside = looped(_rule(stop_rule="curve"))
    volume("inside.h5", inside)
    volume("change.h5", looped(_rule()))
    volume("stalled.h5", looped(_rule(**PLAIN), creep=CREEP))
    volume("cycle.h5", looped(_rule(**PLAIN), flip=FLIP))
    # As the 261109 SOC100 loop that passed on its applied update alone: 0.0044 px applied, 0.044 pending at q 0.98.
    volume("pending.h5", inside | {"applied_nonrigid_px": 0.0044, "pending_nonrigid_px": 0.044, "q": 0.98})
    volume("none.h5")
    r = report("inside.h5", "change.h5", "stalled.h5", "cycle.h5", "pending.h5", "none.h5")
    a, b, c, d, e, f = r.loops
    assert (a.read_from, a.meets, a.why, a.stop_rule, a.stop_reason, a.converged, a.tag) == ("record", True, "", "curve", "converged", True, "inside")
    assert (a.max_update_px, a.stall_px, a.rounds, a.tail) == (0.01, 0.03, inside["rounds"], "contracting")
    assert (a.pending_nonrigid_px, a.applied_nonrigid_px, a.gain) == (inside["pending_nonrigid_px"], inside["applied_nonrigid_px"], inside["gain"])
    # A loop that converged by the change rule is judged by this one.
    assert (b.read_from, b.meets, b.stop_rule, b.converged) == ("record", False, "change", True)
    assert re.match(r"non-rigid update 0\.\d+ px applied and 0\.\d+ px pending, not both under 0\.01, and no stall under 0\.03 \(q 0\.\d+\)", b.why)
    assert (c.meets, c.stop_reason, c.tail) == (True, "stalled", "drift") and c.pending_nonrigid_px > 0.01
    assert (d.meets, d.stop_reason, d.converged) == (False, "cycle", False) and re.match(r"its pending curve flips back and forth \(cosine -[01]\.\d+\)", d.why)
    assert not e.meets and e.why == "non-rigid update 0.0044 px applied and 0.0440 px pending, not both under 0.01, and no stall under 0.03 (q 0.98)"
    assert (f.read_from, f.meets, f.stop_rule, f.rounds, f.max_update_px) == ("none", False, None, None, 0.01)
    assert f.why == "no loop record: reconstructed again since its loop, or never by align.curve_loop"
    wd = project.work_dir.resolve()
    assert r.outside == [str(wd / q) for q in ("change.h5", "cycle.h5", "pending.h5", "none.h5")] and (r.min_gain, r.max_center_px) == (0.001, 0.3)
    # The report's own limits are what it judges by, in full px or, by default, 0.005 and 0.015 px of each volume's scan.
    assert report("change.h5", max_update_px=0.5, min_gain=0.5).loops[0].meets
    assert not report("stalled.h5", stall_px=0.001).loops[0].meets
    assert report("inside.h5", max_center_px=0.0005).loops[0].why == "center step 0.001 px, not under 0.0005"
    volume("b4.h5", inside, bin=4)
    assert (report("b4.h5").loops[0].max_update_px, report("b4.h5").loops[0].stall_px) == (0.02, 0.06)
    # The gate names every volume outside, and why; with all inside it lets the map through.
    with pytest.raises(Refused) as refused:
        report("inside.h5", "change.h5", "none.h5", gate=True)
    said = str(refused.value)
    assert said.startswith("loops outside the curve rule: ") and "inside.h5" not in said
    assert f"{wd / 'change.h5'}: non-rigid update" in said and f"{wd / 'none.h5'}: no loop record" in said
    assert report("inside.h5", "stalled.h5", gate=True).outside == []
    with pytest.raises(Refused, match="volumes: .*gone.h5 does not exist"):
        report("inside.h5", "gone.h5")
    # A file that is no volume's, a 16-bit export or a folder, is named and refused.
    (project.work_dir / "notes.txt").write_text("not h5")
    (project.work_dir / "slices").mkdir()
    for name in ("notes.txt", "slices"):
        with pytest.raises(Refused, match=f"volumes: .*{name} is not a volume's h5 file"):
            report("inside.h5", name)
    # A record without one of the numbers, as an earlier form of the rule wrote them, is outside for it.
    old = {k: v for k, v in inside.items() if k != "center_step_px"} | {"stop_rule": "focus", "mean_dx_px": 0.01}
    volume("old.h5", old)
    (o,) = report("old.h5").loops
    assert (o.read_from, o.stop_rule, o.meets, o.why) == ("record", "focus", False, "no center step known")
    # Each loop's band is its record's, and the report lists the bands among them: a map's energies are to share one.
    assert a.z is None and r.bands == []
    volume("low.h5", inside | {"z": [100, 300]})
    volume("low2.h5", inside | {"z": [100, 300]})
    volume("high.h5", inside | {"z": [200, 400]})
    both = report("low.h5", "high.h5", "low2.h5", "inside.h5", gate=True)
    assert [q.z for q in both.loops] == [(100, 300), (200, 400), (100, 300), None] and both.bands == [(100, 300), (200, 400)]
    assert report("low.h5", "low2.h5").bands == [(100, 300)]


def test_a_loop_report_judges_every_part_of_the_rule_from_the_records_numbers(project):
    def why(record, **limits):
        return curve._outside(record, *(limits.get(k, v) for k, v in (("limit", 0.01), ("stall", 0.03), ("min_gain", 0.001), ("max_center_px", 0.3))))

    def looped(p, **how):
        path, reason, _, _ = _rounds(p, **how)
        return path.record(reason)

    inside = looped(_rule(stop_rule="curve"))
    assert why(inside) == ""
    # The applied update counts as the pending one does.
    assert why(inside | {"applied_nonrigid_px": 0.05, "pending_nonrigid_px": 0.004}).startswith(
        "non-rigid update 0.0500 px applied and 0.0040 px pending, not both under 0.01, and no stall under 0.03"
    )
    # A gain over min_gain alone puts a loop outside, and so does its center step.
    assert why(inside | {"gain": 0.005}) == "focus gain +0.500%, not under 0.10%"
    assert why(inside | {"center_step_px": 0.5}) == "center step 0.500 px, not under 0.3"
    assert why(inside | {"gain": 0.005}, min_gain=0.01) == ""
    # A stall is two rounds': the round before counts.
    stalled = looped(_rule(**PLAIN), creep=CREEP)
    assert stalled["stop_reason"] == "stalled" and why(stalled) == "" and stalled["pending_nonrigid_px"] > 0.01
    # BL7C's strict rule: a stall does not meet it, the loop is run again; a loop with both updates under the limit does.
    assert curve._outside(stalled, 0.01, 0.03, 0.001, 0.3, True).startswith("stalled with 0.") and curve._outside(inside, 0.01, 0.03, 0.001, 0.3, True) == ""
    # With no update limit known (no bin, no max_update_px), a stall stays outside under strict.
    assert curve._outside(stalled, None, 0.03, 0.001, 0.3, True).startswith("stalled with 0.")
    assert "no stall under 0.03" in why(stalled | {"pending_before_px": 0.05})
    assert "no stall under 0.03" in why(stalled | {"q_before": 0.5}) and "no stall" in why(stalled | {"q_before": None})
    assert "no stall under 0.03" in why(stalled | {"q": 0.5})
    # Nor is it one with its pending curve turned back, whatever the loop called it.
    assert "no stall under 0.03" in why(stalled | {"cos_prev": -0.85})
    assert why(stalled | {"cos_prev": -0.85, "cos_before": -0.9}).startswith("its pending curve flips back and forth (cosine -0.85)")
    # A loop under the change rule never stops for a cycle: frames flipping by 0.039 px RMS, under the stall,
    # run it to its budget, and its last two cosines say what it was.
    flips = looped(_rule(max_change_px=1e-4), flip=FLIP * (0.4 / 0.6))
    assert (flips["stop_rule"], flips["stop_reason"]) == ("change", "budget") and max(flips["cos_prev"], flips["cos_before"]) < -0.8
    assert flips["pending_nonrigid_px"] < 0.03 and min(flips["q"], flips["q_before"]) >= 0.8 and flips["gain"] < 0.001
    assert why(flips).startswith("its pending curve flips back and forth (cosine -0.")
    volume = project.work_dir / "flips.h5"
    with h5py.File(volume, "w") as f:
        f["exchange/data"] = np.zeros((2, 4, 4), np.float32)
        f.require_group("tomo_pal/provenance").attrs.update(tag="m2", bin=2, center_px=100.0, tilt_deg=20.0)
    curve._record(volume, {"op": "align.curve_loop", "tag": "m", "new_tag": "m2", "bin": 2} | flips)
    (state,) = run(project, "align.loop_report", volumes=["flips.h5"]).loops
    assert not state.meets and state.why == why(flips) and state.stop_reason == "budget"
    with pytest.raises(Refused, match="flips.h5: its pending curve flips back and forth"):
        run(project, "align.loop_report", volumes=["flips.h5"], gate=True)
    # A loop's own `converged` is the report's judgement of its record at the loop's limits, however it stopped.
    p = _rule(**PLAIN)
    ends = [
        _driven(p, [1.0, 0.02, 0.025], [1.0, 1.01, 1.0]),  # the focus fell under the stall
        _driven(p, [1.0, 0.02, 0.035], [1.0, 1.01, 1.0]),  # and over it
        _driven(p, [1.0, 0.02, 0.025], [1.0, 1.01, 1.0], steps=[0.001, 0.001, 0.5]),  # and with the center stepping
        _driven(p, [1.0, 0.008, 0.004], [1.0] * 3),
        _driven(p, [1.0, 0.02, 0.02, 0.02], [1.0] * 4),
        _driven(p, [1.0, 0.02, 0.02, 0.02], [1.0] * 4, turn=(2,)),
        _driven(p.model_copy(update={"max_rounds": 3}), [1.0, 0.5, 0.25, 0.125], [1.0] * 4),
    ]
    ends += [(reason, path) for path, reason, _, _ in (_rounds(p, flip=FLIP), _rounds(p, flip=FLIP * (0.4 / 0.6)), _rounds(p, fade=0.005))]
    assert [reason for reason, _ in ends] == ["focus fell"] * 3 + ["converged", "stalled", "cycle", "budget", "cycle", "cycle", "focus fell"]
    for reason, path in ends:
        rec = path.record(reason)
        assert rec["converged"] == (why(rec, limit=p.max_update_px, stall=p.stall_px, min_gain=p.min_gain, max_center_px=p.max_center_px) == "")
    assert [path.converged(reason) for reason, path in ends] == [True, False, False, True, True, False, False, False, False, True]


def test_angle_apply_stretches_the_angles_as_imported_and_zero_restores_them(project):
    theta = np.array([0.0, 90.0, 180.0, 270.0])
    _scan(project, "s", theta)
    path = scans.find(project, "s")[1]
    for slip in (3.0, 1.0):
        r = run(project, "align.angle_apply", tag="s", slip_deg=slip)
        assert scans.theta_deg(path) == pytest.approx(theta * (1 + slip / 270))
    # Against the angles as imported, not those of the slip before.
    assert (r.previous_deg, r.slip_deg) == (3.0, 1.0)
    run(project, "align.angle_apply", tag="s", slip_deg=0.0)
    assert scans.theta_deg(path) == pytest.approx(theta)
    with h5py.File(path) as f:
        assert f["exchange/theta_imported"][()].tolist() == theta.tolist()


def test_angle_apply_leaves_the_scan_without_a_final_and_its_file_conforming(project):
    theta = np.array([0.0, 90.0, 180.0, 270.0])
    _scan(project, "s", theta)
    path = scans.find(project, "s")[1]
    known = {"binning": 2}
    dxchange.conform(path, known)
    project.commit(lambda f: [setattr(f.find_scan("s"), k, v) for k, v in (("center_px", 15.5), ("final", "final_s.h5"))])
    run(project, "align.angle_apply", tag="s", slip_deg=3.0)
    assert dxchange.conforms(path, known)
    with h5py.File(path) as f:
        setup = f["process/acquisition/setup"]
        assert (setup["rotation_end_angle"][()], setup["angular_step"][()]) == pytest.approx((273.0, 91.0))
    # Its final was made at the angles before; its center was decided on the frames, which stay.
    s = project.reload().find_scan("s")
    assert (s.final, s.center_px) == (None, 15.5)


def test_angle_apply_keeps_the_record_a_scan_file_has_under_the_programs_first_name(project):
    theta = np.array([0.0, 90.0, 180.0, 270.0])
    _scan(project, "s", theta)
    path = scans.find(project, "s")[1]
    with h5py.File(path, "r+") as f:
        f.create_group("lamino_pal").attrs.update(binning=2, kind="step", source="raw/s", angle_slip_deg=3.0)
        f["exchange/theta_imported"] = theta.astype("f4")
    assert align._as_imported(path)[1] == 3.0
    r = run(project, "align.angle_apply", tag="s", slip_deg=1.0)
    assert (r.previous_deg, align._as_imported(path)[1]) == (3.0, 1.0)
    with pytest.raises(Refused, match="/tomo_pal binning is 2, not 4"):
        run(project, "scan.adopt", tag="s", h5=str(path), bin=4, kind="step", overwrite=True)


@pytest.mark.gpu
def test_the_angle_sweep_reads_how_far_the_stage_outran_the_scans_angles(project, run_job, on_gpu):
    # The stage turned 2° further by the last frame (half a frame's step)
    # than the angles, cut evenly, say.
    n, size, center_b, tilt = 90, 128, 66.0, 20.0
    theta = np.arange(n) * 360.0 / n
    band = _blobs((80, size, size))
    band -= band.mean(axis=(1, 2), keepdims=True)
    frames = np.array(_core.LaminoReprojector(band, 0, 80, tilt, center_b, size).project(align.slipped(theta, 2.0).tolist()))
    path = project.work_dir / "m.h5"
    with h5py.File(path, "w") as f:
        f["exchange/data"] = np.rint(np.exp(-0.5 * (frames - frames.min()) / np.ptp(frames)) * 60000).astype("u2")
        f["exchange/data_white"] = np.full((1, size, size), 60000, "u2")
        f["exchange/data_dark"] = np.zeros((1, size, size), "u2")
        f["exchange/theta"] = theta.astype("f4")
    run(project, "scan.adopt", tag="m", h5=str(path), bin=2, kind="step")
    params = {"tag": "m", "center_px": 2 * center_b + 0.5, "tilt_deg": tilt, "half_width_deg": 8.0, "step_deg": 1.0}
    r = run_job(project, "align.angle_sweep", params)
    assert r.verdict == "resolved" and r.slip_deg == pytest.approx(2.0, abs=0.1)
    # Applied, the angles are those the frames were taken at, and a sweep
    # again reads the same slip against the angles as imported.
    run(project, "align.angle_apply", tag="m", slip_deg=r.slip_deg)
    again = run_job(project, "align.angle_sweep", params | {"overwrite": True})
    assert scans.theta_deg(path) == pytest.approx(align.slipped(theta, r.slip_deg), abs=1e-4)
    assert (again.applied_deg, again.slip_deg) == (r.slip_deg, pytest.approx(r.slip_deg, abs=1e-3))
