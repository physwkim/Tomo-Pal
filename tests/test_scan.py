import unicodedata

import h5py
import numpy as np
import pytest
import tifffile

from lamino_pal import LaminoPalError, Refused, _core, dispatch
from lamino_pal.ops import REGISTRY
from lamino_pal.project import Project, Scan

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
    assert [(s.kind, s.raw, s.tag, s.n, s.imported) for s in d.scans] == [
        ("step", STEP_RAW, "step4", 4, []),
        ("fly", FLY_RAW, "f360_N4_180dps", 4, []),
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
        assert f["lamino_pal"].attrs["source"] == STEP_RAW
        assert f["lamino_pal"].attrs["frames_per_angle"] == 1
    assert Project(project.path).data.scan == [
        Scan(tag="s", kind="step", raw=STEP_RAW, h5="h5/s_bin2.h5", bin=2)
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
            del f["lamino_pal"].attrs[name]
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
    # Twice is once.
    dispatch.run("scan.conform", {"tags": ["f"]}, project=project, caller="cli")
    with h5py.File(path) as f:
        assert tree(f) == want
    with pytest.raises(Refused, match="no scan"):
        dispatch.run("scan.conform", {"tags": ["none"]}, project=project, caller="cli")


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
        assert f["lamino_pal"].attrs["frames_per_angle"] == 2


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
    assert seen == ["waiting for another import", f"importing {STEP_RAW}"]
    assert not (project.work_dir / "b.h5").exists()
    run_job(project, "scan.import", {"raw": FLY_RAW, "tag": "s", "bin": 1, "overwrite": True})
    (s,) = Project(project.path).data.scan
    assert (s.raw, s.bin, s.h5, s.group) == (FLY_RAW, 1, "h5/s_bin1.h5", "m1")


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


def test_a_failed_import_ends_its_wait_message(project, raw, run_job):
    seen = []
    with pytest.raises(LaminoPalError):
        run_job(project, "scan.import", {"raw": "missing/S_proj", "tag": "s"}, lambda f, m: seen.append((f, m)))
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
    assert adopt(tag="a").shape == (4, 2, 3)
    assert Project(project.path).data.find_scan("a").raw == FLY_RAW

    bad = tmp_path / "bad.h5"
    with h5py.File(bad, "w") as f:
        f["exchange/data"] = np.zeros((3, 2, 2), "u2")
        f["exchange/theta"] = np.zeros(2, "f4")
    with pytest.raises(Refused, match=r"data \(3, 2, 2\) with theta \(2,\)"):
        adopt(tag="b", h5=str(bad), bin=1)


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
