"""energy.light: the light the optics add to every pixel, taken off the
projections and the flats (BL7C 2026-12-19), on planted answers."""

import json
import os
import re
import tomllib
import tracemalloc

import h5py
import numpy as np
import pytest
import tomli_w
from pydantic import ValidationError

from tomo_pal import Exists, Refused, dispatch, dxchange, launch, scans
from tomo_pal import project as project_file
from tomo_pal.ops import curve
from tomo_pal.ops import light as lt
from tomo_pal.ops import shiftfit
from tomo_pal.ops.registry import REGISTRY
from tomo_pal.project import Marks

SHAPE = (48, 64)
DARK = 100.0
EVS = [8333.0, 8347.0, 8350.0, 8368.0]
TAGS = ["e0", "e1", "e2", "e3"]


def run(project, name, **params):
    return dispatch.run(name, params, project=project, caller="cli")


def _beam():
    """A smooth flat, 8000 counts at the middle, broad against 9 pixels."""
    r, c = np.indices(SHAPE)
    return 8000.0 * (1 - 0.15 * ((r - 24) / 24) ** 2 - 0.1 * ((c - 32) / 32) ** 2)


def _patterns(n, rng):
    """A pixel gain every energy shares, and each energy's own fine pattern on top."""
    shared = 0.004 * rng.standard_normal(SHAPE)
    return shared, [0.003 * rng.standard_normal(SHAPE) for _ in range(n)]


@pytest.fixture
def series(project):
    """Series s of four energies whose flats share a pixel gain and carry each its own fine pattern."""
    rng = np.random.default_rng(3)
    shared, own = _patterns(4, rng)
    run(project, "project.workflow", kind="lamino", xanes=True)
    for tag, o in zip(TAGS, own):
        path = project.work_dir / f"{tag}.h5"
        flat = _beam() * (1 + shared + o)
        with h5py.File(path, "w") as f:
            f["exchange/data"] = np.rint(0.5 * flat[None] * np.ones((4, 1, 1)) + DARK).astype("u2")
            f["exchange/data_white"] = np.rint(flat[None] * np.ones((2, 1, 1)) + DARK).astype("u2")
            f["exchange/data_dark"] = np.full((1, *SHAPE), DARK, "u2")
            f["exchange/theta"] = np.array([0.0, 45.0, 90.0, 135.0], "f4")
        run(project, "scan.adopt", tag=tag, h5=str(path), bin=2, kind="step")
    run(project, "scan.assign_group", tags=TAGS, group="g")
    run(project, "energy.series", tags=TAGS, series="s", energies_ev=EVS)
    return project


def test_a_planted_uniform_light_is_removed_and_the_white_line_restored():
    rng = np.random.default_rng(6)
    W = 40000.0 * (1 - 0.2 * rng.random(SHAPE))  # the open beam
    f = 0.002
    T = {"pre": 0.20, "white line": 0.02, "top": 0.05}  # a dark ray through a thick sample
    glow = f * W
    dark = np.full(SHAPE, DARK, np.float32)
    flats = np.rint(DARK + W + glow)[None].astype("u2")
    g = lt.added_light(flats.astype("f4").mean(0) - dark, f / (1 + f))
    assert np.abs(g - glow).max() < 0.01
    w1, held = lt.subtracted(flats, dark, g)
    assert w1.dtype == flats.dtype and held == 0
    mu, seen = {}, {}
    for k, t in T.items():
        frames = np.rint(DARK + t * W + glow)[None].astype("u2")
        d1, held = lt.subtracted(frames, dark, g)
        assert held == 0
        seen[k] = float(-np.log((frames[0] - DARK) / (flats[0] - DARK)).mean())
        mu[k] = float(-np.log((d1[0] - DARK) / (w1[0] - DARK)).mean())
        assert mu[k] == pytest.approx(-np.log(t), abs=0.003)
    wl = lambda m: (m["white line"] - m["pre"]) / (m["top"] - m["pre"])  # noqa: E731
    true = wl({k: -np.log(t) for k, t in T.items()})
    assert wl(mu) == pytest.approx(true, abs=0.003)
    assert wl(seen) < true - 0.02  # the light squashes the white line of the dark ray


def test_no_pixel_loses_more_than_its_share_and_those_held_are_counted():
    dark = np.full((2, 2), 100.0, np.float32)
    frames = np.array([[[100 + 1000, 100 + 100], [100 + 20, 100]]], "u2")
    g = np.full((2, 2), 80.0, np.float32)
    out, held = lt.subtracted(frames, dark, g)
    # 1000 -> 920; 100 keeps 30 (not 20); 20 keeps 6 (not -60); a pixel at the dark stays there, not held: it has no signal to keep.
    assert out.tolist() == [[[1020, 130], [106, 100]]] and held == 2
    assert lt.subtracted(frames.astype("f4"), dark, g)[0].dtype == np.float32


def test_a_chunk_is_taken_in_under_three_of_its_float_copies():
    # 2048 x 2048 frames: the work of one chunk is what bounds the op's memory.
    rng = np.random.default_rng(7)
    frames = rng.integers(90, 9000, (lt.CHUNK, 256, 256)).astype("u2")
    dark, g = np.full((256, 256), 100.0, np.float32), np.full((256, 256), 30.0, np.float32)
    tracemalloc.start()
    out, _ = lt.subtracted(frames, dark, g)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 3 * frames.size * 4
    x = frames.astype("f4")
    want = np.clip(np.rint(np.where(x - g < 100 + 0.3 * (x - 100), np.minimum(x, 100 + 0.3 * (x - 100)), x - g)), 0, 65535)
    assert np.array_equal(out, want.astype("u2"))


def test_a_pixel_under_the_dark_is_never_raised():
    # Dark corners outside the beam read under the mean dark: no light is taken there, none is held.
    dark = np.full((1, 4), 100.0, np.float32)
    frames = np.array([[[90, 97, 100, 102]]], "u2")
    out, held = lt.subtracted(frames, dark, np.zeros((1, 4), np.float32))
    assert out.tolist() == [[[90, 97, 100, 102]]] and held == 0
    # Where light is taken, a pixel with no signal over the dark (under it or at it) keeps what it read and is not
    # held at keep; one over it is.
    out, held = lt.subtracted(frames, dark, np.full((1, 4), 5.0, np.float32))
    assert out.tolist() == [[[90, 97, 100, 101]]] and held == 1
    assert (lt.added_light(np.array([[-5.0, 1000.0]]), 0.002) == [[0, 2.0]]).all()


def test_light_writes_the_frames_less_the_light_and_takes_the_energys_place(series, run_job):  # noqa: F811
    p = series
    assert REGISTRY["energy.light"].xanes
    with h5py.File(scans.find(p, "e1")[1], "r") as f:
        d0, w0 = f["exchange/data"][()], f["exchange/data_white"][()]
    r = run_job(p, "energy.light", {"tag": "e1", "new_tag": "e1l", "fraction": 0.01})
    assert (r.tag, r.source, r.series, r.energy_ev, r.frames, r.flats) == ("e1l", "e1", "s", 8347.0, 4, 2)
    assert r.floored_frames == 0 and r.floored_flats == 0 and 60 < r.light_counts < 85 and r.center_px is None
    with h5py.File(scans.find(p, "e1l")[1], "r") as f:
        d1, w1 = f["exchange/data"][()], f["exchange/data_white"][()]
        mark = json.loads(dxchange.attrs(f, lt.LIGHT)[lt.LIGHT])
        g = dxchange.record(f, lt.LIGHT)["light"][()]
        assert np.array_equal(f["exchange/theta"][()], np.array([0.0, 45.0, 90.0, 135.0], "f4"))
    assert mark == {
        "source": "e1", "moved_from": None, "fraction": 0.01, "keep": 0.3, "projections_changed": True, "floored_frames": 0, "floored_flats": 0
    }
    assert g == pytest.approx(0.01 * (w0.astype("f4").mean(0) - DARK), abs=1e-3)
    assert np.abs(d1 - (d0 - g[None])).max() <= 0.5 and np.abs(w1 - (w0 - g[None])).max() <= 0.5 and d1.dtype == d0.dtype
    f = p.reload()
    assert (f.find_scan("e1l").series, f.find_scan("e1l").energy_ev, f.find_scan("e1").series) == ("s", 8347.0, None)
    op = REGISTRY["energy.light"]
    with pytest.raises(Refused, match="^scan e1l is already less the added light$"):
        dispatch.validate(op, {"tag": "e1l", "new_tag": "x", "fraction": 0.002}, p)
    with pytest.raises(Refused, match="new_tag: scan e0 keeps the measured frames"):
        dispatch.validate(op, {"tag": "e0", "new_tag": "e0", "overwrite": True, "fraction": 0.002}, p)
    with pytest.raises(Refused, match="scan e1 is in no energy series"):
        dispatch.validate(op, {"tag": "e1", "new_tag": "y", "fraction": 0.002}, p)
    with pytest.raises(Exists, match="e1l"):
        dispatch.validate(op, {"tag": "e0", "new_tag": "e1l", "fraction": 0.002}, p)


def test_the_frames_a_lit_moved_scan_was_moved_from_are_not_read_again(series, run_job):  # noqa: F811
    # e1's frames as if a curve moved them from e1raw's: energy.light keeps that mark, and energy.apply or a
    # curve op that read e1raw's frames again would drop the light.
    p = series
    raw = p.work_dir / "e1raw.h5"
    raw.write_bytes(scans.find(p, "e1")[1].read_bytes())
    run(p, "scan.adopt", tag="e1raw", h5=str(raw), bin=2, kind="step")
    with h5py.File(scans.find(p, "e1")[1], "r+") as f:
        dxchange.record(f, write=True).attrs[curve.CORRECTED] = json.dumps({"source": "e1raw"})
    run_job(p, "energy.light", {"tag": "e1", "new_tag": "e1l", "fraction": 0.002})
    told = "scan e1l is e1's frames, moved from e1raw, less the added light: move e1raw again into a new scan, then take the light off that"
    with pytest.raises(Refused, match=told):
        dispatch.validate(REGISTRY["energy.apply"], {"tag": "e1l", "new_tag": "e1m"}, p)
    with pytest.raises(Refused, match=told):
        curve._refuse_corrected(scans.find(p, "e1l")[1], "e1l")


def test_the_scan_a_moved_scan_was_moved_from_is_not_written_over_less_the_light(series, run_job):  # noqa: F811
    # e2m took e2's place in the series; e2 keeps the original frames, as energy.apply keeps them.
    p = series
    run(p, "energy.optics", magnification=25.0, optical_axis_px=None)
    run(p, "energy.reference", ref_ev=8333.0)
    run_job(p, "energy.apply", {"tag": "e2", "new_tag": "e2m"})
    with pytest.raises(Refused, match="new_tag: scan e2 keeps the original frames e2m's were moved from"):
        dispatch.validate(REGISTRY["energy.light"], {"tag": "e2m", "new_tag": "e2", "overwrite": True, "fraction": 0.002}, p)


def test_frames_moved_after_the_light_are_moved_again_with_it(series, run_job):  # noqa: F811
    # e2's light taken off, then its frames moved: moving them again reads e2l's, which keep the light.
    p = series
    run(p, "energy.optics", magnification=25.0, optical_axis_px=None)
    run(p, "energy.reference", ref_ev=8333.0)
    run_job(p, "energy.light", {"tag": "e2", "new_tag": "e2l", "fraction": 0.002})
    r = run_job(p, "energy.apply", {"tag": "e2l", "new_tag": "e2m"})
    assert r.source == "e2l"
    again = run_job(p, "energy.apply", {"tag": "e2m", "new_tag": "e2m", "overwrite": True, "roll_deg": 1.0})
    assert again.source == "e2l" and curve.lit_from(scans.find(p, "e2m")[1]) == "e2"


def test_no_op_writes_over_the_scan_the_light_was_taken_off(series, run_job):  # noqa: F811
    # e1l's record names e1's frames as those it was made from: written over with another scan's, it would name frames it was not.
    p = series
    run_job(p, "energy.light", {"tag": "e1", "new_tag": "e1l", "fraction": 0.002})
    assert (p.reload().find_scan("e1l").marks, p.data.find_scan("e1").marks) == (Marks(made_from=["e1"], light=(0.002, 0.3)), Marks())
    e1 = p.data.find_scan("e1")
    for overwrite in (False, True):
        with pytest.raises(Refused, match="scan e1 keeps the frames e1l was made from: name another scan"):
            run(p, "scan.adopt", tag="e1", h5=str(scans.find(p, "e0")[1]), bin=e1.bin, kind=e1.kind, overwrite=overwrite)


def test_a_series_lit_at_some_energies_alone_is_not_registered(series, run_job):  # noqa: F811
    p = series
    reg = REGISTRY["energy.register"]
    with pytest.raises(Refused, match="the reference energy is undecided"):
        dispatch.validate(reg, {"series": "s"}, p)  # no light taken off any: on to the next check
    run_job(p, "energy.light", {"tag": "e1", "new_tag": "e1l", "fraction": 0.002})
    with pytest.raises(Refused, match=r"series s's scans differ in the light taken off them: e0 \(none\), e1l \(fraction 0.002, keep 0.3\)"):
        dispatch.validate(reg, {"series": "s"}, p)
    for t in ("e0", "e2", "e3"):
        run_job(p, "energy.light", {"tag": t, "new_tag": f"{t}l", "fraction": 0.002})
    with pytest.raises(Refused, match="the reference energy is undecided"):
        dispatch.validate(reg, {"series": "s"}, p)


@pytest.mark.parametrize(
    "mark",
    [
        json.dumps("x"),
        "{",
        json.dumps({"fraction": 0.002, "keep": 0.3}),
        json.dumps({"source": "e0", "keep": 0.3}),
        json.dumps({"source": "e0", "fraction": "0.002", "keep": 0.3}),
        json.dumps({"source": "e0", "moved_from": 1, "fraction": 0.002, "keep": 0.3}),
        json.dumps({"source": "e0", "fraction": 10**400, "keep": 0.3}),
        json.dumps({"source": "e0", "fraction": float("nan"), "keep": 0.3}),
        json.dumps({"source": "e0", "fraction": 0.002, "keep": True}),
    ],
)
def test_a_light_mark_no_scan_wrote_is_refused_where_the_light_is_read(series, mark):
    p = series
    path = scans.find(p, "e1")[1]
    with h5py.File(path, "r+") as f:
        dxchange.record(f, lt.LIGHT, write=True).attrs[lt.LIGHT] = mark
    told = rf"{re.escape(str(path))} is not a scan's h5 file \(its mark added_light=.* names no scan\)"
    with pytest.raises(Refused, match=told):
        dispatch.validate(REGISTRY["energy.light"], {"tag": "e1", "new_tag": "e1l", "fraction": 0.002}, p)
    # As a commit that puts the file reads it: what was taken off is unknown, and no scan is said to be its source.
    p.commit(lambda f: setattr(f.find_scan("e1"), "marks", None))
    e1 = p.reload().find_scan("e1")
    assert e1.marks == Marks(light="unreadable")
    scans.refuse_made_from(p, "e0")
    said = f"scan e1's file {e1.h5} has a light mark no scan wrote: what was taken off its frames is unknown"
    with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
        dispatch.validate(REGISTRY["energy.register"], {"series": "s"}, p)


def test_a_series_whose_scan_files_are_gone_is_told_its_light_by_the_project_file(series):
    p = series
    for t in TAGS:
        scans.find(p, t)[1].unlink()
    with pytest.raises(Refused, match="the reference energy is undecided"):
        dispatch.validate(REGISTRY["energy.register"], {"series": "s"}, p)


def _unrecorded(p):
    """The project file as an earlier version left it: no scan's marks recorded."""
    _unrecorded_but(p)


def _unrecorded_but(p, *kept):
    """`_unrecorded`, but for scans `kept`."""
    data = tomllib.loads(p.path.read_text(encoding="utf-8"))
    for s in data["scan"]:
        if s["tag"] not in kept:
            s.pop("marks", None)
    p.path.write_text(tomli_w.dumps(data), encoding="utf-8")


def test_a_member_whose_light_no_commit_recorded_and_whose_file_is_gone_is_named_so(series, run_job):
    p = series
    run_job(p, "energy.light", {"tag": "e1", "new_tag": "e1l", "fraction": 0.002})
    _unrecorded(p)
    for t in ("e0", "e2", "e3"):
        scans.find(p, t)[1].unlink()
    gone = "not recorded, its file gone"
    said = f"series s's scans differ in the light taken off them: e0 ({gone}), e1l (fraction 0.002, keep 0.3), e2 ({gone}), e3 ({gone}):"
    with pytest.raises(Refused, match=f"^{re.escape(said)}"):
        dispatch.validate(REGISTRY["energy.register"], {"series": "s"}, p)


def test_the_light_of_a_scan_whose_file_went_before_it_was_recorded_is_stated(series, run_job):
    p = series
    run_job(p, "energy.light", {"tag": "e1", "new_tag": "e1l", "fraction": 0.002})
    _unrecorded(p)
    kept = p.work_dir / "e0.kept"
    scans.find(p, "e0")[1].rename(kept)
    for t in ("e2", "e3"):
        scans.find(p, t)[1].unlink()
    gone = "not recorded, its file gone"
    told = f"e0 ({gone}), e1l (fraction 0.002, keep 0.3), e2 ({gone}), e3 ({gone}): take the same off every energy"
    said = "with energy.light, stating that of a scan whose file is gone with energy.state_light"
    with pytest.raises(Refused, match=f"{re.escape(told)} {re.escape(said)}$"):
        dispatch.validate(REGISTRY["energy.register"], {"series": "s"}, p)
    with pytest.raises(Refused, match=r"^scan e1l's file .*e1l_bin2\.h5 is there: its marks are read from it$"):
        run(p, "energy.state_light", tag="e1l", fraction=0.002)
    for t in ("e0", "e2"):
        assert run(p, "energy.state_light", tag=t, fraction=0.002).light == (0.002, 0.3)
    assert run(p, "energy.state_light", tag="e3", fraction=None).light is None
    told = "e0 (stated: fraction 0.002, keep 0.3), e1l (fraction 0.002, keep 0.3), e2 (stated: fraction 0.002, keep 0.3), e3 (stated: none)"
    with pytest.raises(Refused, match=f"{re.escape(told)}: take the same off every energy {re.escape(said)}$"):
        dispatch.validate(REGISTRY["energy.register"], {"series": "s"}, p)
    # Stated wrong, it is stated again; what a file said is not.
    run(p, "energy.state_light", tag="e3", fraction=0.002)
    with pytest.raises(Refused, match="the reference energy is undecided"):
        dispatch.validate(REGISTRY["energy.register"], {"series": "s"}, p)
    assert p.reload().find_scan("e3").marks == Marks(light=(0.002, 0.3), stated=True)
    p.commit(lambda f: setattr(f.find_scan("e2"), "marks", Marks(light=(0.002, 0.3))))
    with pytest.raises(Refused, match="^scan e2's marks are recorded from its file: what they say stands$"):
        run(p, "energy.state_light", tag="e2", fraction=0.001)
    # Its file back, what that says stands over what was stated: none taken off e0's frames.
    kept.rename(p.work_dir / p.reload().find_scan("e0").h5)
    assert scans.known_marks(p, [p.reload().find_scan("e0")]) == {"e0": Marks()}
    with pytest.raises(Refused, match="^series s's scans differ in the light taken off them: e0 \\(none\\), "):
        dispatch.validate(REGISTRY["energy.register"], {"series": "s"}, p)
    with pytest.raises(Refused, match="^scan e0's file .* is there: its marks are read from it$"):
        run(p, "energy.state_light", tag="e0", fraction=0.002)
    p.commit(lambda f: None)
    assert p.reload().find_scan("e0").marks == Marks()


def test_a_stated_scans_file_back_while_a_commit_reads_the_others_is_read_at_the_next(series, monkeypatch):
    p = series
    _unrecorded(p)
    path = scans.find(p, "e0")[1]
    path.rename(kept := p.work_dir / "e0.kept")
    run(p, "energy.state_light", tag="e0", fraction=0.002)
    _unrecorded_but(p, "e0")
    real = project_file.read_marks

    def copied_back(paths):
        kept.rename(path)
        return real(paths)

    monkeypatch.setattr(project_file, "read_marks", copied_back)
    p.commit(lambda f: None)
    monkeypatch.undo()
    assert p.reload().find_scan("e0").marks == Marks(light=(0.002, 0.3), stated=True)
    p.commit(lambda f: None)
    assert p.reload().find_scan("e0").marks == Marks()


def test_a_stated_scans_file_gone_again_as_it_is_read_leaves_the_statement(series, monkeypatch):
    p = series
    _unrecorded(p)
    path = scans.find(p, "e0")[1]
    path.rename(kept := p.work_dir / "e0.kept")
    run(p, "energy.state_light", tag="e0", fraction=0.002)
    kept.rename(path)
    real = project_file.read_marks

    def gone_again(paths):
        path.unlink()
        return real(paths)

    monkeypatch.setattr(scans, "read_marks", gone_again)
    assert scans.known_marks(p, [p.reload().find_scan("e0")]) == {"e0": Marks(light=(0.002, 0.3), stated=True)}


def test_a_stated_scan_whose_file_is_back_but_does_not_read_keeps_its_statement(series):
    p = series
    _unrecorded(p)
    path = scans.find(p, "e0")[1]
    path.unlink()
    run(p, "energy.state_light", tag="e0", fraction=0.002)
    path.write_bytes(b"not hdf5")
    p.commit(lambda f: None)
    assert p.reload().find_scan("e0").marks == Marks(light=(0.002, 0.3), stated=True)
    with pytest.raises(Refused, match=r"e0\.h5 is not a scan's h5 file"):
        scans.known_marks(p, [p.reload().find_scan("e0")])
    # Moved away as told, the statement is what there is.
    path.unlink()
    assert scans.known_marks(p, [p.reload().find_scan("e0")]) == {"e0": Marks(light=(0.002, 0.3), stated=True)}


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX modes, as a user they bind")
def test_a_stated_scan_whose_files_directory_cannot_be_searched_keeps_its_statement_but_is_refused(series):
    p = series
    _unrecorded(p)
    p.commit(lambda f: setattr(f.find_scan("e0"), "h5", "locked/e0.h5"))
    run(p, "energy.state_light", tag="e0", fraction=0.002)
    (locked := p.work_dir / "locked").mkdir()
    (p.work_dir / "e0.h5").rename(locked / "e0.h5")
    locked.chmod(0)
    try:
        p.commit(lambda f: None)
        assert launch.existing(p.path).data.find_scan("e0").marks == Marks(light=(0.002, 0.3), stated=True)
        # Its file may be there, saying another light.
        with pytest.raises(Refused, match=r"e0\.h5 is not a scan's h5 file \(\[Errno 13\] Permission denied"):
            scans.known_marks(p, [p.reload().find_scan("e0")])
        with pytest.raises(Refused, match=r"^scan e0's file .*e0\.h5 may be there, which a stat of it cannot tell"):
            run(p, "energy.state_light", tag="e0", fraction=None)
    finally:
        locked.chmod(0o755)


def test_a_center_decided_while_the_frames_are_written_goes_with_them(series, run_job, monkeypatch):  # noqa: F811
    p = series
    (p.work_dir / "e.png").write_bytes(b"")
    real = lt.subtracted

    def deciding(*a, **k):
        if p.reload().find_scan("e1").center_px is None:
            run(p, "scan.decide", tag="e1", field="center_px", value=60.5, evidence=["e.png"], method="halves")
        return real(*a, **k)

    monkeypatch.setattr(lt, "subtracted", deciding)
    r = run_job(p, "energy.light", {"tag": "e1", "new_tag": "e1l", "fraction": 0.002})
    s = p.reload().find_scan("e1l")
    assert r.center_px == s.center_px == 60.5 and [(d.value, d.method) for d in s.decisions] == [(60.5, "halves")]


def test_the_scan_the_light_was_taken_off_is_put_back(series, run_job):  # noqa: F811
    # The reference energy's too: energy.series swaps it back in one step.
    p = series
    run(p, "energy.reference", ref_ev=8347.0)
    run_job(p, "energy.light", {"tag": "e1", "new_tag": "e1l", "fraction": 0.002})
    assert run(p, "energy.series", tags=["e1"], series="s", energies_ev=[8347.0], replace=True).replaced == ["e1l"]
    f = p.reload()
    assert (f.find_scan("e1").series, f.find_scan("e1").energy_ev, f.find_scan("e1l").series) == ("s", 8347.0, None)
    assert f.energy.ref_ev == 8347.0


def test_a_scan_put_back_takes_the_exact_energy_of_its_place(series, run_job):  # noqa: F811
    # e0's file says 8333.0042, its place in the series is 8333.0, the reference's.
    p = series
    with h5py.File(scans.find(p, "e0")[1], "r+") as f:
        dxchange.record(f, write=True).attrs["energy_ev"] = 8333.0042
    run(p, "energy.reference", ref_ev=8333.0)
    run_job(p, "energy.light", {"tag": "e0", "new_tag": "e0l", "fraction": 0.002})
    r = run(p, "energy.series", tags=["e0"], series="s", replace=True)
    assert (r.replaced, r.energies_ev) == (["e0l"], [8333.0])
    f = p.reload()
    assert (f.find_scan("e0").series, f.find_scan("e0").energy_ev, f.energy.ref_ev) == ("s", 8333.0, 8333.0)


def test_a_scan_with_no_dark_frame_is_refused(series, run_job):  # noqa: F811
    # The mean of no dark is NaN: the frames would come out all 0.
    with h5py.File(scans.find(series, "e2")[1], "r+") as f:
        del f["exchange/data_dark"]
        f["exchange/data_dark"] = np.zeros((0, *SHAPE), "u2")
    with pytest.raises(Refused, match="scan e2 has no flat or no dark frames"):
        run_job(series, "energy.light", {"tag": "e2", "new_tag": "e2l", "fraction": 0.002})
    assert series.reload().find_scan("e2l") is None


def test_the_fraction_is_stated_never_assumed():
    # BL7C's 0.002 bounds its own setup's glow; another setup's is its own.
    with pytest.raises(ValidationError, match="fraction"):
        lt.LightParams(tag="e0", new_tag="e0l")
    assert lt.LightParams(tag="e0", new_tag="e0l", fraction=0.002).fraction == 0.002


def test_a_template_made_before_the_light_step_reads_the_map_low():
    # BL7C's deep spectra of one sample: with the light off (white line 1.63) and before (1.414).
    E = np.array([8333, 8347, 8348, 8349, 8350, 8351, 8354, 8355, 8356, 8357, 8358, 8368.0])
    T = np.array([0, 1.290, 1.425, 1.548, 1.617, 1.630, 1.355, 1.269, 1.201, 1.137, 1.073, 1])
    old = np.where(T > 1, 1 + (T - 1) * 0.414 / 0.630, T)
    Y = (0.8 * T + 0.1)[:, None] * np.ones((1, 4))
    own = shiftfit.shift_fit(E, Y, shiftfit.template(E, T[:, None])[0])[0]
    inherited = shiftfit.shift_fit(E, Y, shiftfit.template(E, old[:, None])[0])[0]
    assert np.abs(own).max() < 1e-3 and (inherited < -0.15).all()
