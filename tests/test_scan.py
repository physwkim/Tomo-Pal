import json
import re
import threading
import time
import unicodedata
from contextlib import ExitStack

import h5py
import numpy as np
import pytest
import tifffile

from tomo_pal import Refused, TomoPalError, _core, dispatch, dxchange, jobs, locks
from tomo_pal import project as project_file
from tomo_pal.dispatch import import_lock_path
from tomo_pal.ops import REGISTRY
from tomo_pal.ops import scan as scan_ops
from tomo_pal.project import Energy, Marks, Project, Scan

STEP = unicodedata.normalize("NFD", "360도 step")
STEP_RAW = f"{STEP}/S_N4_proj"
FLY_RAW = "fly/F_00001"


def _frames(d, names, h=4, w=6, base=0):
    d.mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(names):
        tifffile.imwrite(d / n, (base + 10 * i + np.arange(h * w)).reshape(h, w).astype("u2"))


@pytest.fixture
def raw(project):
    """A 4-projection step scan and a 4-frame 360 deg fly scan of 4x6 frames."""
    root = project.raw_root
    (root / STEP).mkdir()
    (root / STEP / "S_N4.dat").write_text(
        "# Energy Origin(E0) : 8333.0(eV)\n"
        "# StartAngle : 0.0\tStopAngle : 360.0\tStepAngle : 90.0\n"
        + "".join(f"{a}\t1\n" for a in [0.0, 90.1, 180.0, 270.0, 360.0])
    )
    _frames(root / STEP_RAW, [f"S_N4_{i:04}.tif" for i in range(1, 5)] + ["S_N4_ff_0001.tif"])
    fly = root / FLY_RAW
    _frames(fly, [f"TOMO_{i:05}.tif" for i in range(4)] + ["FF_00000.tif"], base=1)
    (fly / "metadata.txt").write_text(
        '{"exptime": 0.5, "numprj": 4, "scan_speed": 180.0, "current_energy": 8332.9}'
    )
    return root


def _discover(project):
    return dispatch.run("scan.discover", {}, project=project, caller="cli")


def test_discover_lists_both_kinds_and_what_the_project_made_of_them(project, raw, run_job):
    d = _discover(project)
    assert [(s.kind, s.raw, s.tag, s.n, s.angles_measured, s.imported) for s in d.scans] == [
        ("step", STEP_RAW, "step4", 4, True, []),
        ("fly", FLY_RAW, "f360_N4_180dps", 4, False, []),
    ]
    run_job(project, "scan.import", {"raw": STEP_RAW, "tag": "s"})
    assert [s.imported for s in _discover(project).scans] == [["s"], []]


def test_import_writes_the_h5_and_commits_the_scan(project, raw, run_job):
    seen = []
    r = run_job(
        project,
        "scan.import",
        {"raw": STEP_RAW, "tag": "s"},
        lambda frac, msg: seen.append((frac, msg)),
    )
    assert (r.h5, r.shape, r.saturated) == ("h5/s_bin2.h5", (4, 2, 3), 0)
    assert seen[-1] == (1.0, "5/5 frames")
    with h5py.File(project.work_dir / r.h5) as f:
        assert f["exchange/theta"][()].tolist() == pytest.approx([0.0, 90.1, 180.0, 270.0])
        # Frame 1 block (0, 0): 10 + (0 + 1 + 6 + 7)/4 = 13.5 -> 14.
        assert f["exchange/data"][1, 0, 0] == 14
        assert f["tomo_pal"].attrs["source"] == STEP_RAW
        assert f["tomo_pal"].attrs["frames_per_angle"] == 1
    assert Project(project.path).data.scan == [
        Scan(tag="s", kind="step", raw=STEP_RAW, h5="h5/s_bin2.h5", bin=2, marks=Marks())
    ]


def test_an_import_states_what_it_knows_in_the_dxchange_places(project, raw, run_job):
    r = run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "f"})
    with h5py.File(project.work_dir / r.h5) as f:
        text = lambda name: f[name][()].decode()  # noqa: E731
        assert text("implements") == "exchange:measurement:process"
        assert [f[f"exchange/{n}"].attrs["units"] for n in ("theta", "theta_white")] == ["deg", "deg"]
        assert f["exchange/theta_white"][()].tolist() == [0.0]
        energy = f["measurement/instrument/monochromator/energy"]
        assert (energy[()], energy.attrs["units"]) == (8332.9, "eV")
        detector = f["measurement/instrument/detector"]
        assert (detector["binning_x"][()], detector["binning_y"][()]) == (2, 2)
        assert (detector["exposure_time"][()], detector["exposure_time"].attrs["units"]) == (0.5, "s")
        assert text("measurement/sample/file_path") == FLY_RAW
        setup = f["process/acquisition/setup"]
        assert {k: v[()] for k, v in setup.items()} == {
            "rotation_start_angle": 0.0,
            "rotation_end_angle": 270.0,
            "angular_step": 90.0,
            "rotation_speed": 180.0,
            "number_of_projections": 4,
            "number_of_whites": 1,
            "number_of_darks": 1,
        }
        assert setup["rotation_speed"].attrs["units"] == "deg/s"
    # A step scan has no exposure or speed to state.
    r = run_job(project, "scan.import", {"raw": STEP_RAW, "tag": "s"})
    with h5py.File(project.work_dir / r.h5) as f:
        assert "exposure_time" not in f["measurement/instrument/detector"]
        assert "rotation_speed" not in f["process/acquisition/setup"]
        assert f["measurement/instrument/monochromator/energy"][()] == 8333.0


def test_flats_before_and_after_a_scan_follow_the_beam_through_it(project, run_job):
    """The beam doubles over the scan and the sample passes half of it: with
    the flat of each frame's own place the transmission is a half throughout."""
    root = project.raw_root
    (root / "D_N4.dat").write_text(
        "# StartAngle : 0.0\tStopAngle : 360.0\tStepAngle : 90.0\n"
        + "".join(f"{a}\t1\n" for a in [0.0, 90.0, 180.0, 270.0, 360.0])
    )
    d = root / "D_N4_proj"
    d.mkdir()
    frames = {f"D_N4_{i + 1:04}.tif": 500 + 125 * i for i in range(4)}
    frames |= {"D_N4_bff_0001.tif": 1000, "D_N4_aff_0001.tif": 2000, "D_N4_aff_0002.tif": 2000}
    for name, counts in frames.items():
        tifffile.imwrite(d / name, np.full((4, 6), counts, "u2"))
    (s,) = _discover(project).scans
    assert (s.n, s.n_flat) == (4, 3)
    r = run_job(project, "scan.import", {"raw": "D_N4_proj", "tag": "d"})
    path = project.work_dir / r.h5
    with h5py.File(path) as f:
        assert f["exchange/data_white"][:, 0, 0].tolist() == [1000, 2000, 2000]
        assert f["exchange/theta_white"][()].tolist() == [0.0, 360.0, 360.0]
    np.testing.assert_allclose(_core.prep_frames(path, [0, 1, 2, 3]), np.log(2), rtol=1e-6)
    np.testing.assert_allclose(_core.Stack(path).frames([3]), np.log(2), rtol=1e-6)


def test_conform_brings_an_older_file_to_what_an_import_writes(project, raw, run_job):
    r = run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "f"})
    path = project.work_dir / r.h5

    def tree(f):
        seen = {}
        f.visititems(lambda n, o: seen.update({n: (np.asarray(o[()]).tolist(), dict(o.attrs))}) if isinstance(o, h5py.Dataset) else None)
        return seen

    with h5py.File(path, "r+") as f:
        want = tree(f)
        # As a file imported before this was: no metadata, flats without an angle.
        for name in ("implements", "measurement", "process", "exchange/theta_white"):
            del f[name]
        del f["exchange/theta"].attrs["units"]
        for name in ("exptime_s", "speed_dps"):
            del f["tomo_pal"].attrs[name]
    old = project.work_dir / "old.h5"
    with h5py.File(old, "w") as f:
        f["exchange/data"] = np.zeros((2, 2, 3), "u2")
        f["exchange/theta"] = np.array([0, 180], "f4")
    dispatch.run("scan.adopt", {"tag": "o", "h5": str(old), "bin": 4, "kind": "step"}, project=project, caller="cli")
    r = dispatch.run("scan.conform", {}, project=project, caller="cli")
    assert r.files == [str(path), str(old)]
    with h5py.File(path) as f:
        assert tree(f) == want
    with h5py.File(old) as f:
        assert f["measurement/instrument/detector/binning_x"][()] == 4
        assert f["process/acquisition/setup/number_of_whites"][()] == 0
        assert "theta_white" not in f["exchange"]
    # Twice is once, and the second writes nothing.
    was = path.stat().st_mtime_ns
    dispatch.run("scan.conform", {"tags": ["f"]}, project=project, caller="cli")
    with h5py.File(path) as f:
        assert tree(f) == want
    assert path.stat().st_mtime_ns == was
    with pytest.raises(Refused, match="no scan"):
        dispatch.run("scan.conform", {"tags": ["none"]}, project=project, caller="cli")
    # A scan whose file is gone is refused as every op refuses it, all scans or named.
    path.unlink()
    for params in ({}, {"tags": ["f"]}):
        with pytest.raises(Refused, match=r"scan f: .*f_bin2\.h5 does not exist"):
            dispatch.run("scan.conform", params, project=project, caller="cli")


def test_conform_is_refused_under_a_job_that_reads_the_file_or_may(project, raw, run_job):
    r = run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "f"})
    path = project.work_dir / r.h5
    d = jobs.jobs_dir(project) / "20260101-000000-recon.run-abcd"
    d.mkdir(parents=True)
    at = {"project": str(project.path), "gpu": None, "created": "2026-01-01T00:00:00", "host": "elsewhere"}

    def job(op, params, status="running"):
        st = jobs.JobState(id=d.name, op=op, params=params, caller="cli", status=status, **at)
        (d / "state.json").write_text(st.model_dump_json())

    job("recon.run", {"tag": "f"})
    assert dispatch.run("scan.conform", {}, project=project, caller="cli").files == [str(path)]
    with h5py.File(path, "r+") as f:
        del f["implements"]
    was = path.stat().st_mtime_ns
    # The job reads this scan, or what it reads cannot be told (params it cannot read, an op unknown here).
    for op, params in [("recon.run", {"tag": "f"}), ("recon.run", {"scan": "g"}), ("gone.op", {"tag": "g"})]:
        job(op, params)
        with pytest.raises(Refused, match=f"job {d.name} is reading .*f_bin2.h5"):
            dispatch.run("scan.conform", {}, project=project, caller="cli")
        assert path.stat().st_mtime_ns == was
    # A job on another scan, and one that reads none, leave this one's file free.
    job("recon.run", {"tag": "g"})
    dispatch.run("scan.conform", {}, project=project, caller="cli")
    with h5py.File(path) as f:
        assert "implements" in f
    with h5py.File(path, "r+") as f:
        del f["implements"]
    job("export.bin", {"volume": "v.h5"})
    dispatch.run("scan.conform", {}, project=project, caller="cli")
    with h5py.File(path) as f:
        assert "implements" in f


def test_a_submit_reading_a_scan_is_refused_while_a_job_writes_its_file(project, raw, run_job):
    r = run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "f"})
    path = str((project.work_dir / r.h5).resolve())
    op = REGISTRY["recon.run"]
    assert dispatch.reads(op, op.params(tag="f"), project) == {path}
    assert dispatch.reads(op, op.params(tag="none"), project) == set()
    at = {"project": str(project.path), "gpu": None, "created": "", "caller": "cli", "status": "running"}
    writer = jobs.JobState(id="w", op="scan.import", params={"raw": FLY_RAW, "tag": "f", "out": path}, **at)
    reader = jobs.JobState(id="r", op="recon.run", params={"tag": "f"}, **at)
    assert jobs.busy(project, [writer], dispatch.reads(op, op.params(tag="f"), project), set()) == (writer, "writing", path)
    assert jobs.busy(project, [reader], set(), {path}) == (reader, "reading", path)


def test_import_averages_a_step_scans_frames_at_each_angle(project, run_job):
    root = project.raw_root
    (root / "S_N2.dat").write_text(
        "# StartAngle : 0.0\tStopAngle : 360.0\tStepAngle : 180.0\n"
        + "".join(f"{a}\t1\n" for a in [0.0, 0.002, 180.0, 180.0, 0.0])
    )
    _frames(root / "S_N2_proj", [f"S_N2_{i:04}.tif" for i in range(1, 5)] + ["S_N2_ff_0001.tif"])
    (s,) = _discover(project).scans
    assert (s.n, s.frames_per_angle) == (2, 2)
    seen = []
    r = run_job(project, "scan.import", {"raw": "S_N2_proj", "tag": "s"}, lambda frac, msg: seen.append(msg))
    assert r.shape == (2, 2, 3)
    assert seen[-1] == "5/5 frames"
    with h5py.File(project.work_dir / r.h5) as f:
        assert f["exchange/theta"][()].tolist() == pytest.approx([0.001, 180.0])
        # Frames 2 and 3 block (0, 0): (20 + 30)/2 + (0 + 1 + 6 + 7)/4 = 28.5 -> 28.
        assert f["exchange/data"][1, 0, 0] == 28
        assert f["tomo_pal"].attrs["frames_per_angle"] == 2


def _camera(path, frames):
    """A camera h5 as the beamline's areaDetector leaves it: `entry/data/data`
    one frame a chunk, growable, in the latest file format, with per-frame
    attributes beside it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w", libver="latest") as f:
        one = frames.shape[1:]
        f.create_dataset("entry/data/data", data=frames, chunks=(1, *one), maxshape=(None, *one))
        f["entry/instrument/NDAttributes/SampleRotation"] = np.zeros(len(frames))


def test_a_camera_h5_folder_imports_as_its_tiff_copy(project, run_job):
    """A beamline folder that kept the camera's h5 and metadata_from_db.txt
    (db2tif.link_raw) imports as the TIFF copy h5_to_tif.py makes of it."""
    rng = np.random.default_rng(0)
    proj, bff, aff = (rng.integers(0, 65535, (n, 4, 6), "u2", endpoint=True) for n in (4, 3, 2))
    proj[3, 0, 0] = 65535
    meta = {"exptime": 0.5, "numprj": 4, "scan_speed": 180.0, "current_energy": 8332.9, "start_angle": -2.0}
    name = "x_8332.92_00001"
    cam = project.raw_root / "x15" / name
    for role, frames in (("FF_bff__b", bff), ("TOMO__t", proj), ("FF_aff__a", aff)):
        _camera(cam / f"{role}_000000.h5", frames)
    (cam / "metadata_from_db.txt").write_text(json.dumps(meta))
    (cam / "unused__10fr__u_000000.h5").write_bytes(b"a take the camera cut")
    copy = project.raw_root / "_from_db" / name
    copy.mkdir(parents=True)
    for role, frames in (("FF_bff", bff), ("FF_aff", aff), ("TOMO", proj)):
        for k, frame in enumerate(frames):
            tifffile.imwrite(copy / f"{role}_{k:05d}.tif", frame)
    (copy / "metadata.txt").write_text(json.dumps(meta))

    d = _discover(project)
    assert [(s.raw, s.tag, s.n, s.n_flat, s.energy_ev) for s in d.scans] == [
        (f"_from_db/{name}", "f360_N4_180dps", 4, 5, 8332.9),
        (f"x15/{name}", "f360_N4_180dps", 4, 5, 8332.9),
    ]
    assert d.skipped == []
    for b in (1, 2):
        h = run_job(project, "scan.import", {"raw": f"x15/{name}", "tag": f"h{b}", "bin": b})
        t = run_job(project, "scan.import", {"raw": f"_from_db/{name}", "tag": f"t{b}", "bin": b})
        assert (h.shape, h.saturated) == (t.shape, t.saturated) == ((4, 4 // b, 6 // b), 1)
        with h5py.File(project.work_dir / h.h5) as fh, h5py.File(project.work_dir / t.h5) as ft:
            for k in ("data", "data_white", "data_dark", "theta", "theta_white"):
                assert np.array_equal(fh["exchange"][k][()], ft["exchange"][k][()]), (b, k)
    with h5py.File(project.work_dir / "h5/h1_bin1.h5") as f:
        assert np.array_equal(f["exchange/data"][()], proj)
        # The flats before the scan, then those after it.
        assert np.array_equal(f["exchange/data_white"][()], np.concatenate([bff, aff]))
        # FF_bff at the first angle, FF_aff a step past the last.
        assert f["exchange/theta_white"][()].tolist() == [0.0] * 3 + [360.0] * 2
        # From the scan setup: the frames have no angle, and start_angle is not read.
        assert f["exchange/theta"][()].tolist() == [0.0, 90.0, 180.0, 270.0]
        assert f["tomo_pal"].attrs["source"] == f"x15/{name}"


def test_reimport_needs_overwrite_and_keeps_the_group(project, raw, run_job):
    again = {"raw": STEP_RAW, "tag": "s", "out": "b.h5"}
    # Checked before the tag was taken, as two imports queued together are.
    late = dispatch.validate(REGISTRY["scan.import"], again, project)
    run_job(project, "scan.import", {"raw": STEP_RAW, "tag": "s"})
    dispatch.run("scan.assign_group", {"tags": ["s"], "group": "m1"}, project=project, caller="cli")
    seen = []
    with pytest.raises(Refused, match="tag: scan s exists"):
        run_job(project, "scan.import", again, lambda frac, msg: seen.append(msg))
    assert seen == []
    with pytest.raises(Refused, match="scan s exists"):
        REGISTRY["scan.import"].fn(dispatch.Context(project, "cli", lambda f, m: seen.append(m), _core.CancelToken()), late)
    # Refused before reading a frame.
    assert seen == [f"importing {STEP_RAW}"]
    assert not (project.work_dir / "b.h5").exists()
    run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "s", "bin": 1, "overwrite": True})
    (s,) = Project(project.path).data.scan
    assert (s.raw, s.bin, s.h5, s.group) == (FLY_RAW, 1, "h5/s_bin1.h5", "m1")
    # The file it replaced went with the entry that named it.
    assert sorted(f.name for f in (project.work_dir / "h5").iterdir()) == ["s_bin1.h5"]


def test_only_the_op_writing_a_scan_replaces_its_file(project, raw, run_job):
    run_job(project, "scan.import", {"raw": STEP_RAW, "tag": "a"})
    before = (project.work_dir / "h5/a_bin2.h5").read_bytes()
    with pytest.raises(Refused, match="out: .*a_bin2.h5 is scan a's file"):
        run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "b", "out": "h5/a_bin2.h5", "overwrite": True})
    with pytest.raises(Refused, match="out: .*a_bin2.h5 is scan a's file"):
        dispatch.validate(
            REGISTRY["export.bin"], {"volume": "h5/a_bin2.h5", "out": "h5/a_bin2.h5", "overwrite": True}, project
        )
    assert (project.work_dir / "h5/a_bin2.h5").read_bytes() == before
    run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "a", "overwrite": True})
    (s,) = Project(project.path).data.scan
    assert (s.raw, s.h5) == (FLY_RAW, "h5/a_bin2.h5")


def test_an_import_that_loses_its_tag_removes_its_file(project, raw, run_job, tmp_path):
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as f:
        f["exchange/data"] = np.zeros((2, 3, 3), "u2")
        f["exchange/theta"] = np.zeros(2, "f4")

    def adopt_meanwhile(frac, msg):
        if msg.endswith("frames") and not project.reload().scan:
            dispatch.run(
                "scan.adopt",
                {"tag": "s", "h5": str(other), "bin": 1, "kind": "fly"},
                project=project,
                caller="mcp",
            )

    with pytest.raises(Refused, match="scan s exists"):
        run_job(project, "scan.import", {"raw": STEP_RAW, "tag": "s"}, adopt_meanwhile)
    assert list((project.work_dir / "h5").iterdir()) == []
    (s,) = Project(project.path).data.scan
    assert s.h5 == str(other)


@pytest.mark.parametrize("op", ["scan.import", "scan.import_from"])
def test_an_import_whose_commit_fails_leaves_the_scan_it_was_to_replace(project, raw, run_job, monkeypatch, op):
    run_job(project, "scan.import", {"raw": STEP_RAW, "tag": "s"})
    out = project.work_dir / "h5/s_bin2.h5"
    frames, record = out.read_bytes(), project.path.read_bytes()
    with h5py.File(raw / "t.h5", "w") as f:
        f["exchange/data"] = np.ones((4, 4, 6), "u2")
        f["exchange/data_white"] = np.ones((1, 4, 6), "u2")
        f["exchange/data_dark"] = np.zeros((1, 4, 6), "u2")
        f["exchange/theta"] = np.array([0.0, 45.0, 90.0, 135.0])
    params = {
        "scan.import": {"raw": FLY_RAW},
        "scan.import_from": {"format": "aps_2bm", "path": "t.h5", "bin": 2},
    }[op]

    def full(path, data):
        raise OSError("disk full")

    # The project file's write is a commit's last step.
    monkeypatch.setattr(project_file, "_write", full)
    for more in ({"tag": "s", "overwrite": True}, {"tag": "s", "overwrite": True, "bin": 1}, {"tag": "n"}):
        with pytest.raises(OSError, match="disk full"):
            run_job(project, op, params | more)
        assert out.read_bytes() == frames
        assert project.path.read_bytes() == record
        assert [f.name for f in out.parent.iterdir()] == ["s_bin2.h5"]


def test_an_import_reports_a_wait_only_for_another_import_and_ends_it(project, raw, run_job):
    seen, params = [], {"raw": "missing/S_proj", "tag": "s"}
    with pytest.raises(TomoPalError):
        run_job(project, "scan.import", params, lambda f, m: seen.append((f, m)))
    assert seen == [(0.0, "importing missing/S_proj")]
    seen.clear()
    other = ExitStack()
    other.enter_context(locks.locked(import_lock_path(project)))

    def progress(f, m):
        seen.append((f, m))
        other.close()

    with pytest.raises(TomoPalError):
        run_job(project, "scan.import", params, progress)
    assert seen == [(0.0, "waiting for another import"), (0.0, "importing missing/S_proj")]


def test_a_progress_exception_stops_the_import(project, raw, run_job):
    def stop(frac, msg):
        if frac > 0:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_job(project, "scan.import", {"raw": STEP_RAW, "tag": "s"}, stop)
    assert list((project.work_dir / "h5").iterdir()) == []
    assert Project(project.path).data.scan == []


def test_adopt_checks_the_file_against_what_it_is_told(project, raw, run_job, tmp_path):
    run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "f"})
    h5 = "h5/f_bin2.h5"
    adopt = lambda **kw: dispatch.run(  # noqa: E731
        "scan.adopt", {"h5": h5, "bin": 2, "kind": "fly", **kw}, project=project, caller="cli"
    )
    with pytest.raises(Refused, match="binning is 2, not 1"):
        adopt(tag="a", bin=1)
    with pytest.raises(Refused, match="kind is 'fly', not 'step'"):
        adopt(tag="a", kind="step")
    with pytest.raises(Refused, match="source"):
        adopt(tag="a", raw=STEP_RAW)
    with pytest.raises(Refused, match="scan f exists"):
        adopt(tag="f")
    # A scan's file is one scan's, however a scan comes by it.
    with pytest.raises(Refused, match="scan a: .*f_bin2.h5 is scan f's file"):
        adopt(tag="a")
    assert adopt(tag="f", overwrite=True).shape == (4, 2, 3)
    assert Project(project.path).data.find_scan("f").raw == FLY_RAW

    bad = tmp_path / "bad.h5"
    with h5py.File(bad, "w") as f:
        f["exchange/data"] = np.zeros((3, 2, 2), "u2")
        f["exchange/theta"] = np.zeros(2, "f4")
    with pytest.raises(Refused, match=r"data \(3, 2, 2\) with theta \(2,\)"):
        adopt(tag="b", h5=str(bad), bin=1)


def test_no_call_writes_a_file_under_the_raw_root(project, raw):
    path = raw / "scan1" / "frames.h5"
    path.parent.mkdir()
    with h5py.File(path, "w") as f:
        f["exchange/data"] = np.zeros((2, 2, 3), "u2")
        f["exchange/theta"] = np.array([0, 180], "f4")
    was = path.read_bytes()
    with pytest.raises(Refused, match=r"h5: .*frames\.h5 is under the raw root"):
        dispatch.run("scan.adopt", {"tag": "r", "h5": str(path), "bin": 1, "kind": "step"}, project=project, caller="mcp")
    # As an adopt of before this refusal left it: each call that writes a scan's file is refused it.
    project.commit(lambda f: f.scan.append(Scan(tag="r", kind="step", h5=str(path), bin=1)))
    under = rf"{re.escape(str(path.resolve()))} is under the raw root"
    for name, params in [("scan.conform", {}), ("align.angle_apply", {"tag": "r", "slip_deg": 1.0})]:
        with pytest.raises(Refused, match=under):
            dispatch.run(name, params, project=project, caller="mcp")
    with pytest.raises(Refused, match=under):
        jobs.submit(project, "scan.import", {"raw": FLY_RAW, "tag": "r", "overwrite": True}, "mcp")
    assert path.read_bytes() == was


def test_assign_group_creates_moves_and_unassigns(project, raw, run_job):
    run_job(project, "scan.import", {"raw": STEP_RAW, "tag": "s"})
    run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "f"})
    assign = lambda tags, group: dispatch.run(  # noqa: E731
        "scan.assign_group", {"tags": tags, "group": group}, project=project, caller="gui"
    )
    assert assign(["s", "f"], "m1").created
    assert not assign(["f"], "m1").created
    assign(["f"], "m2")
    assign(["s"], None)
    data = Project(project.path).data
    assert [(s.tag, s.group) for s in data.scan] == [("s", None), ("f", "m2")]
    assert [g.name for g in data.group] == ["m1", "m2"]
    with pytest.raises(Refused, match=r"no scan \['x'\]"):
        assign(["s", "x"], "m1")
    assert Project(project.path).data.find_scan("s").group is None


def test_conform_is_refused_under_a_job_only_on_the_scans_it_reads(project, raw, run_job):
    r = run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "f"})
    path = project.work_dir / r.h5
    d = jobs.jobs_dir(project) / "20260101-000000-align-abcd"
    d.mkdir(parents=True)
    at = {"project": str(project.path), "gpu": None, "created": "2026-01-01T00:00:00", "host": "elsewhere"}
    more = {"volume": "v.h5", "curve": "c.h5", "new_tag": "n", "centers_px": [1.0, 2.0]}
    other = project.work_dir / "h5/c_bin2.h5"
    jobs_ = [name for name, o in REGISTRY.items() if name.startswith("align.") and o.cost == "job"]
    assert len(jobs_) == 12

    def under(name, params, why=None, stale=path):
        need = {k: more[k] for k, f in REGISTRY[name].params.model_fields.items() if f.is_required() and k not in params}
        st = jobs.JobState(id=d.name, op=name, params=need | params, caller="cli", status="running", **at)
        (d / "state.json").write_text(st.model_dump_json())
        with h5py.File(stale, "r+") as f:
            f.pop("implements", None)
        if why:
            with pytest.raises(Refused, match=why):
                dispatch.run("scan.conform", {}, project=project, caller="cli")
        else:
            dispatch.run("scan.conform", {}, project=project, caller="cli")
            with h5py.File(stale) as f:
                assert "implements" in f

    reading = f"job {d.name} is reading .*f_bin2.h5"
    for name in jobs_:
        under(name, {"tag": "g"})
        under(name, {"tag": "f"}, reading)
    # Scans no field names: the holdout's halves, the scan energy.apply's
    # frames were moved from, a series' scans.
    other.write_bytes(path.read_bytes())
    with h5py.File(other, "r+") as f:
        dxchange.record(f).attrs["curve"] = json.dumps({"source": "f"})

    def more_scans(f):
        f.energy = Energy()
        f.find_scan("f").series = "ser"
        f.find_scan("f").energy_ev = 8000.0
        f.scan.append(Scan(tag="c", kind="fly", raw=FLY_RAW, h5="h5/c_bin2.h5", bin=2))

    project.commit(more_scans)
    under("align.curve_holdout", {"tag": "g", "new_tag": "n"}, stale=other)
    under("energy.apply", {"tag": "g", "new_tag": "n"})
    under("energy.apply", {"tag": "c", "new_tag": "n"}, reading)
    for name in ("chem.texture", "chem.texture_spectrum"):
        under(name, {"series": "none"})
        under(name, {"series": "ser"}, reading)
    project.commit(lambda f: setattr(f.find_scan("c"), "tag", "n_odd_moved"))
    under("align.curve_holdout", {"tag": "g", "new_tag": "n"}, f"job {d.name} is reading .*c_bin2.h5", other)
    project.commit(lambda f: f.scan.remove(f.find_scan("n_odd_moved")))
    under("align.curve_holdout", {"tag": "g", "new_tag": "n"})


def test_a_file_written_in_place_in_a_step_that_does_not_end_is_back_as_the_step_found_it(project, raw, run_job):
    r = run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "f"})
    path = project.work_dir / r.h5
    with h5py.File(path, "r+") as f:
        del f["implements"]
    was = path.read_bytes()
    with pytest.raises(KeyError), project.whole([], [path]):
        dispatch.run("scan.conform", {}, project=project, caller="cli")
        with h5py.File(path) as f:
            assert "implements" in f
        raise KeyError
    assert path.read_bytes() == was
    # Not held, it is written where it is.
    at = path.stat().st_ino
    dispatch.run("scan.conform", {}, project=project, caller="cli")
    assert path.stat().st_ino == at and path.read_bytes() != was


def test_a_wait_for_another_import_ends_once_it_is_cancelled(project):
    cancel = _core.CancelToken()
    ctx = dispatch.Context(project, "cli", lambda frac, msg: None, cancel)
    with locks.locked(import_lock_path(project)):
        threading.Timer(0.2, cancel.cancel).start()
        began = time.monotonic()
        with pytest.raises(dispatch.Cancelled):
            with scan_ops._import_lock(ctx, "raw"):
                pass
    assert time.monotonic() - began < 5

