import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
import tracemalloc
from pathlib import Path

import h5py
import numpy as np
import pytest
import tomli_w
from conftest import JOB_S
from pydantic import ValidationError
from scipy import ndimage

from tomo_pal import Exists, Refused, _core, dispatch, jobs, scans
from tomo_pal.artifacts import save_h5
from tomo_pal.ops import energy as energy_ops
from tomo_pal.ops.energy import off_reference, registration, scales, stack_keys
from tomo_pal.ops.registry import REGISTRY, OutputParams, Result, build
from tomo_pal.project import Project, Scan, ZBand


def run(project, name, **params):
    return dispatch.run(name, params, project=project, caller="cli")


def _scan(project, tag, ev=None):
    """Scan `tag` whose file's /tomo_pal records energy `ev`."""
    with h5py.File(project.work_dir / f"{tag}.h5", "w") as f:
        g = f.create_group("tomo_pal")
        if ev is not None:
            g.attrs["energy_ev"] = ev
    project.commit(lambda f: f.scan.append(Scan(tag=tag, kind="fly", h5=f"{tag}.h5", bin=2)))


@pytest.fixture
def xanes(project):
    run(project, "project.workflow", kind="lamino", xanes=True)
    for tag, ev in [("a", 8333.0), ("b", 8350.05), ("c", None)]:
        _scan(project, tag, ev)
    return project


def test_the_energy_ops_are_refused_in_a_project_without_energy_series(project):
    assert {n for n, o in REGISTRY.items() if o.xanes} == {
        "energy.series",
        "energy.reference",
        "energy.optics",
        "energy.apply",
        "energy.light",
        "energy.state_light",
        "energy.register",
        "energy.stack",
        "chem.fit",
        "chem.place",
        "chem.repeats",
        "chem.correct",
        "chem.shift",
        "chem.particles",
        "chem.texture_spectrum",
        "chem.texture",
        "particles.table",
        "particles.pair",
    }
    with pytest.raises(Refused, match="energy.reference is for a XANES project; this one has no \\[energy\\]"):
        run(project, "energy.reference", ref_ev=None)


def test_a_series_takes_each_scan_files_energy_and_holds_each_once(xanes):
    r = run(xanes, "energy.series", tags=["a", "b"], series="s")
    assert r.energies_ev == [8333.0, 8350.05]
    assert [(s.series, s.energy_ev) for s in xanes.reload().scan] == [("s", 8333.0), ("s", 8350.05), (None, None)]
    with pytest.raises(Refused, match=r"scans \['c'\] have no energy_ev .* pass energies_ev"):
        run(xanes, "energy.series", tags=["c"], series="s")
    with pytest.raises(ValidationError, match="series s holds 8333.0 eV twice"):
        run(xanes, "energy.series", tags=["c"], series="s", energies_ev=[8333.0])
    with pytest.raises(Refused, match="energies_ev: 2 for 1 tags"):
        run(xanes, "energy.series", tags=["c"], series="s", energies_ev=[8340.0, 8341.0])
    with pytest.raises(Refused, match=r"tags: \['a'\] repeated"):
        run(xanes, "energy.series", tags=["a", "a"], series="t")
    with pytest.raises(Refused, match=r"no scan \['z'\]"):
        run(xanes, "energy.series", tags=["z"], series="s", energies_ev=[8340.0])
    with pytest.raises(Refused, match="taken out of their series have none"):
        run(xanes, "energy.series", tags=["a"], series=None, energies_ev=[8333.0])
    run(xanes, "energy.series", tags=["c"], series="s", energies_ev=[8340.0])
    assert run(xanes, "energy.series", tags=["a"], series=None).energies_ev is None
    assert [(s.series, s.energy_ev) for s in xanes.reload().scan] == [(None, None), ("s", 8350.05), ("s", 8340.0)]


def test_the_reference_is_an_energy_a_series_holds(xanes):
    run(xanes, "energy.series", tags=["a", "b"], series="s")
    assert run(xanes, "energy.reference", ref_ev=8350.05).previous_ev is None
    with pytest.raises(ValidationError, match="ref_ev 8351.0 eV: no series holds it"):
        run(xanes, "energy.reference", ref_ev=8351.0)
    # Nor can its last scan leave the series while it is the reference.
    with pytest.raises(ValidationError, match="ref_ev 8350.05 eV: no series holds it"):
        run(xanes, "energy.series", tags=["b"], series=None)
    assert xanes.reload().energy.ref_ev == 8350.05
    # Swapped in one step, it stays held: c takes b's place, the reference's.
    with pytest.raises(ValidationError, match="series s holds 8350.05 eV twice"):
        run(xanes, "energy.series", tags=["c"], series="s", energies_ev=[8350.05])
    assert run(xanes, "energy.series", tags=["c"], series="s", energies_ev=[8350.05], replace=True).replaced == ["b"]
    assert [(s.tag, s.series, s.energy_ev) for s in xanes.reload().scan] == [("a", "s", 8333.0), ("b", None, None), ("c", "s", 8350.05)]
    assert run(xanes, "energy.series", tags=["b"], series="s", energies_ev=[8350.05], replace=True).replaced == ["c"]
    assert run(xanes, "energy.reference", ref_ev=None).previous_ev == 8350.05
    run(xanes, "energy.series", tags=["b"], series=None)


def test_each_energy_is_scaled_to_the_references_magnification_by_the_series_lowest(xanes):
    run(xanes, "energy.series", tags=["a", "b", "c"], series="s", energies_ev=[8350.05, 8333.0, 8340.0])
    assert scales(xanes.data, "s") == {}
    r = run(xanes, "energy.optics", magnification=25.0, optical_axis_px=(499.5, 349.5))
    assert (r.previous_magnification, r.previous_optical_axis_px) == (None, None)
    assert scales(xanes.reload(), "s") == {}  # no reference yet
    run(xanes, "energy.reference", ref_ev=8340.0)
    f = xanes.reload()
    assert (f.energy.magnification, f.energy.optical_axis_px) == (25.0, (499.5, 349.5))

    # The object distance a grows with E as the focal length does; a + b stays
    # the lowest energy's a0 (m + 1). The image is b / a times the sample.
    def a_over_b(ev):
        return ev / (8333.0 * 26 - ev)

    got = scales(f, "s")
    assert got.keys() == {"a", "b", "c"} and got["c"] == 1.0
    for t, ev in [("a", 8350.05), ("b", 8333.0)]:
        assert got[t] == pytest.approx(a_over_b(8340.0) / a_over_b(ev), rel=1e-12)
    assert got["a"] < 1 < got["b"]  # a higher energy images smaller: read nearer the axis, enlarged
    assert scales(f, "t") == {}
    with pytest.raises(Refused, match="energies_ev: not positive and ascending"):
        _core.magnification_factors([8340.0, 8333.0], 25.0)
    with pytest.raises(Refused, match="magnification 1: not above 1"):
        _core.magnification_factors([8333.0], 1.0)
    with pytest.raises(ValidationError, match="greater than 1"):
        run(xanes, "energy.optics", magnification=0.5, optical_axis_px=None)
    r = run(xanes, "energy.optics", magnification=None, optical_axis_px=None)
    assert (r.previous_magnification, r.previous_optical_axis_px) == (25.0, (499.5, 349.5))


THETA = np.array([0.0, 45.0, 90.0, 135.0], "f4")
DARK, SPAN = 100.0, 1000.0


def _blob(at, shape=(40, 56), sigma=1.5):
    r, c = np.indices(shape)
    return 0.1 + 0.8 * np.exp(-((r - at[0]) ** 2 + (c - at[1]) ** 2) / (2 * sigma**2))


def _frames(project, tag, transmission):
    """Bin-2 step scan `tag` of `transmission` [n, rows, cols] at THETA."""
    path = project.work_dir / f"{tag}.h5"
    with h5py.File(path, "w") as f:
        f["exchange/data"] = np.rint(transmission * SPAN + DARK).astype("u2")
        f["exchange/data_white"] = np.full((1, *transmission.shape[1:]), DARK + SPAN, "u2")
        f["exchange/data_dark"] = np.full((1, *transmission.shape[1:]), DARK, "u2")
        f["exchange/theta"] = THETA
    run(project, "scan.adopt", tag=tag, h5=str(path), bin=2, kind="step")


def _transmission(project, tag):
    with h5py.File(scans.find(project, tag)[1], "r") as f:
        return (f["exchange/data"][()].astype("f8") - DARK) / SPAN


def _centroid(t):
    w = np.clip(t - 0.1, 0, None)
    r, c = np.indices(t.shape)
    return (w * r).sum() / w.sum(), (w * c).sum() / w.sum()


def _curve(project, tag, next_center_px, dy, dx):
    meta = {"tag": tag, "next_center_px": next_center_px, "tilt_deg": 20.0}
    save_h5(project.work_dir / f"{tag}_c.h5", meta, theta_deg=THETA.astype("f8"), dy_px=dy, dx_px=dx)
    return str(project.work_dir / f"{tag}_c.h5")


@pytest.fixture
def energies(project):
    """Series s: `lo` at 6000 eV, the reference, and `hi` at 7000 eV, both in
    group g centered at full-resolution column 54.5 (scan column 27); the
    optical axis at full-resolution (70.5, 30.5), scan (row 15, column 35)."""
    run(project, "project.workflow", kind="lamino", xanes=True)
    _frames(project, "lo", np.stack([_blob((24, 20))] * 4))
    _frames(project, "hi", np.stack([_blob((24, 30))] * 4))
    run(project, "scan.assign_group", tags=["lo", "hi"], group="g")
    run(project, "energy.series", tags=["lo", "hi"], series="s", energies_ev=[6000.0, 7000.0])
    return project


def test_a_center_decided_while_an_energy_is_moved_goes_with_its_frames(energies, run_job, monkeypatch):
    p = energies
    run(p, "energy.optics", magnification=25.0, optical_axis_px=(70.5, 30.5))
    run(p, "energy.reference", ref_ev=6000.0)
    s = scales(p.reload(), "s")["hi"]
    (p.work_dir / "e.png").write_bytes(b"")
    real = energy_ops._write_moved

    def deciding(*a, **k):
        run(p, "scan.decide", tag="hi", field="center_px", value=60.5, evidence=["e.png"], method="halves")
        return real(*a, **k)

    monkeypatch.setattr(energy_ops, "_write_moved", deciding)
    r = run_job(p, "energy.apply", {"tag": "hi", "new_tag": "hi_m"})
    hi_m = p.reload().find_scan("hi_m")
    assert r.center_px == hi_m.center_px == pytest.approx(2 * (35 + (30 - 35) / s) + 0.5, rel=1e-12)
    assert [d.method for d in hi_m.decisions] == ["halves"]


@pytest.mark.parametrize("mark", ['{"source": "hi", "scale": "big"}', "{"])
def test_a_move_mark_no_scan_wrote_is_refused_by_the_magnification_check(energies, run_job, mark):
    p = energies
    run(p, "energy.optics", magnification=25.0, optical_axis_px=(70.5, 30.5))
    run(p, "energy.reference", ref_ev=6000.0)
    run_job(p, "energy.apply", {"tag": "hi", "new_tag": "hi_m"})
    path = scans.find(p, "hi_m")[1]
    with h5py.File(path, "a") as h:
        h["tomo_pal"].attrs["curve"] = mark
    said = "names no scale" if "source" in mark else "names no scan"
    with pytest.raises(Refused, match=rf"^{re.escape(str(path))} is not a scan's h5 file \(its mark curve=.* {said}\)$"):
        off_reference(p, "s")


def test_an_energy_is_written_at_the_references_magnification_about_the_optical_axis(energies, run_job):
    p = energies
    with pytest.raises(Refused, match="magnification is unstated: state it with energy.optics"):
        dispatch.validate(REGISTRY["energy.apply"], {"tag": "hi", "new_tag": "hi_m"}, p)
    run(p, "energy.optics", magnification=25.0, optical_axis_px=(70.5, 30.5))
    with pytest.raises(Refused, match="reference energy is undecided"):
        run_job(p, "energy.apply", {"tag": "hi", "new_tag": "hi_m"})
    run(p, "energy.reference", ref_ev=6000.0)
    s = scales(p.reload(), "s")["hi"]
    assert s == pytest.approx((26 * 6000 / 7000 - 1) / 25, rel=1e-12)
    assert off_reference(p, "s") == ["hi"]
    r = run_job(p, "energy.apply", {"tag": "hi", "new_tag": "hi_m"})
    assert off_reference(p, "s") == []
    # hi's center is undecided: so is hi_m's.
    assert (r.source, r.scale, r.roll_deg, r.center_px) == ("hi", s, 0.0, None)
    # What sat at p lands at c + (p - c) / s: below 1, s enlarges about c.
    c = np.array([15.0, 35.0])
    got = _transmission(p, "hi_m")
    for t in got:
        assert _centroid(t) == pytest.approx(c + (np.array([24.0, 30.0]) - c) / s, abs=0.02)
    # The moved scan takes the energy's place in the series; the original leaves it.
    f = p.reload()
    assert [(q.tag, q.group, q.series, q.energy_ev) for q in f.scan] == [
        ("lo", "g", "s", 6000.0),
        ("hi", "g", None, None),
        ("hi_m", "g", "s", 7000.0),
    ]
    with h5py.File(scans.find(p, "hi_m")[1], "r") as h:
        mark = json.loads(h["tomo_pal"].attrs["curve"])
    assert mark == {
        "source": "hi",
        "curve": None,
        "roll_deg": 0.0,
        "energy_ev": 7000.0,
        "scale": s,
        "optical_axis_px": [70.5, 30.5],
    }
    # Applied again it reads the original frames, not the moved ones. hi's
    # own center, scan column 30, is hi_m's where the scaling puts it.
    (p.work_dir / "e.png").write_bytes(b"")
    run(p, "scan.decide", tag="hi", field="center_px", value=60.5, evidence=["e.png"], method="halves")
    r = run_job(p, "energy.apply", {"tag": "hi_m", "new_tag": "hi_m", "overwrite": True})
    assert r.source == "hi" and r.center_px == pytest.approx(2 * (35 + (30 - 35) / s) + 0.5, rel=1e-12)
    lo, hi, hi_m = p.reload().scan
    assert (lo.center_px, hi.center_px, hi_m.center_px) == (None, 60.5, r.center_px)
    assert [(d.value, d.method, d.evidence) for d in hi_m.decisions] == [(r.center_px, "halves", ["e.png"])]
    assert np.abs(_transmission(p, "hi_m") - got).max() < 1e-12
    with pytest.raises(Refused, match="scan hi is in no energy series"):
        run_job(p, "energy.apply", {"tag": "hi", "new_tag": "hi_2"})
    # Another magnification asks another scale of the frames hi_m holds; unstated, none of any.
    run(p, "energy.optics", magnification=30.0, optical_axis_px=(70.5, 30.5))
    assert off_reference(p, "s") == ["hi_m"]
    run(p, "energy.optics", magnification=None, optical_axis_px=None)
    assert off_reference(p, "s") == []
    run(p, "energy.optics", magnification=25.0, optical_axis_px=(70.5, 30.5))
    with pytest.raises(Refused, match="new_tag: scan hi keeps the original frames"):
        dispatch.validate(REGISTRY["energy.apply"], {"tag": "hi_m", "new_tag": "hi", "overwrite": True}, p)
    # Refused before a frame of lo's is replaced, wherever the new ones were to go.
    theirs = scans.find(p, "lo")[1]
    frames, record = theirs.read_bytes(), p.path.read_bytes()
    for out in ({}, {"out": str(theirs)}):
        with pytest.raises(Refused, match="new_tag: scan lo is series s's at 6000 eV"):
            run_job(p, "energy.apply", {"tag": "hi_m", "new_tag": "lo", "overwrite": True} | out)
        assert theirs.read_bytes() == frames and p.path.read_bytes() == record
        assert not (p.work_dir / "h5/lo_bin2.h5").exists()
    with pytest.raises(Refused, match="scan hi_m is already moved: use the scan it was made from, hi"):
        curve = _curve(p, "hi_m", 60.5, *[np.zeros(4)] * 2)
        run_job(p, "align.curve_apply", {"tag": "hi_m", "curve": curve, "new_tag": "x"})


def test_no_op_writes_over_a_scan_another_scan_was_moved_from(energies, run_job):
    # hi_m reads hi's frames again to be moved again: written over with another scan's, overwrite or not, it would move those.
    p = energies
    run(p, "energy.optics", magnification=25.0, optical_axis_px=(70.5, 30.5))
    run(p, "energy.reference", ref_ev=6000.0)
    run_job(p, "energy.apply", {"tag": "hi", "new_tag": "hi_m"})
    assert (p.reload().find_scan("hi_m").marks.made_from, p.data.find_scan("hi").marks.made_from) == (["hi"], [])
    frames = scans.find(p, "hi")[1].read_bytes()
    curve = _curve(p, "lo", 60.5, *[np.zeros(4)] * 2)
    (hi, path), other = scans.find(p, "hi"), p.work_dir / "other.h5"
    for overwrite in (False, True):
        with pytest.raises(Refused, match="scan hi keeps the frames hi_m was made from: name another scan"):
            run_job(p, "align.curve_apply", {"tag": "lo", "curve": curve, "new_tag": "hi", "overwrite": overwrite})
        # Its file where the call writes, as scan.import leaves it at h5/hi_bin<bin>.h5: no "exists" first.
        with pytest.raises(Refused, match="scan hi keeps the frames hi_m was made from: name another scan"):
            run_job(p, "align.curve_apply", {"tag": "lo", "curve": curve, "new_tag": "hi", "out": str(path), "overwrite": overwrite})
    shutil.copy(scans.find(p, "lo")[1], other)
    for overwrite in (False, True):
        with pytest.raises(Refused, match="scan hi keeps the frames hi_m was made from: name another scan"):
            run(p, "scan.adopt", tag="hi", h5=str(other), bin=hi.bin, kind=hi.kind, overwrite=overwrite)
    assert scans.find(p, "hi")[1] == path
    # Adopted again from its own file, hi keeps its frames.
    run(p, "scan.adopt", tag="hi", h5=str(path), bin=hi.bin, kind=hi.kind, overwrite=True)
    assert scans.find(p, "hi")[1].read_bytes() == frames
    # Moving hi_m again from hi writes hi_m, which no scan was moved from.
    assert run_job(p, "energy.apply", {"tag": "hi_m", "new_tag": "hi_m", "overwrite": True}).source == "hi"
    # A call that makes hi_m again too, as align.curve_holdout makes each half and its moved scan, writes hi.
    o = build("test.remake", cost="instant", params=_Remake, result=Result, fn=_remake, writes_scan="tag",
              also_writes=lambda p, project: (["hi_m"], []))
    dispatch.validate(o, {"tag": "hi", "overwrite": True}, p)


def test_a_scan_another_process_writes_holds_up_no_other_scans_write(energies, run_job):
    # Each write of a scan reads every scan's mark (refuse_made_from); lo's file open to be written in place is no answer.
    p = energies
    run(p, "energy.optics", magnification=25.0, optical_axis_px=(70.5, 30.5))
    run(p, "energy.reference", ref_ev=6000.0)
    run_job(p, "energy.apply", {"tag": "hi", "new_tag": "hi_m"})
    hold = "import sys, h5py; f = h5py.File(sys.argv[1], 'r+'); print('open', flush=True); sys.stdin.read()"
    writer = subprocess.Popen([sys.executable, "-c", hold, str(scans.find(p, "lo")[1])], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        assert writer.stdout.readline() == "open\n"
        assert run_job(p, "energy.apply", {"tag": "hi_m", "new_tag": "hi_m", "overwrite": True}).source == "hi"
    finally:
        writer.communicate("", timeout=JOB_S)
    # Nor open in this process, as another thread reads it.
    with h5py.File(scans.find(p, "lo")[1], "r"):
        assert run_job(p, "energy.apply", {"tag": "hi_m", "new_tag": "hi_m", "overwrite": True}).source == "hi"


def test_a_scan_a_project_file_of_an_earlier_version_records_is_told_by_its_file_until_a_commit_records_it(energies, run_job):
    p = energies
    run(p, "energy.optics", magnification=25.0, optical_axis_px=(70.5, 30.5))
    run(p, "energy.reference", ref_ev=6000.0)
    run_job(p, "energy.apply", {"tag": "hi", "new_tag": "hi_m"})
    data = tomllib.loads(p.path.read_text(encoding="utf-8"))
    for s in data["scan"]:
        del s["marks"]
    p.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    curve = _curve(p, "lo", 60.5, *[np.zeros(4)] * 2)
    with pytest.raises(Refused, match="scan hi keeps the frames hi_m was made from: name another scan"):
        run_job(p, "align.curve_apply", {"tag": "lo", "curve": curve, "new_tag": "hi", "overwrite": True})
    run(p, "energy.reference", ref_ev=6000.0)
    assert {s.tag: s.marks.made_from for s in p.reload().scan} == {"lo": [], "hi": [], "hi_m": ["hi"]}


class _Remake(OutputParams):
    tag: str


def _remake(ctx, p: _Remake) -> Result:
    """Write scan `tag` and hi_m."""
    return Result()


def test_a_curves_axis_is_the_new_scans_center_and_at_the_reference_it_is_curve_apply(energies, run_job):
    p = energies
    run(p, "energy.optics", magnification=25.0, optical_axis_px=(70.5, 30.5))
    run(p, "energy.reference", ref_ev=6000.0)
    s = scales(p.reload(), "s")["hi"]
    # hi's rotation axis is at full-resolution column 60.5, scan column 30,
    # where its blob sits.
    curve = _curve(p, "hi", 60.5, np.zeros(4), np.zeros(4))
    r = run_job(p, "energy.apply", {"tag": "hi", "new_tag": "hi_m", "curve": curve})
    # The axis goes to c + (30 - c) / s with the frames: that column is
    # hi_m's own center, not another scan's.
    at = 35 + (30 - 35) / s
    assert r.center_px == pytest.approx(2 * at + 0.5, rel=1e-12)
    hi_m = p.reload().find_scan("hi_m")
    assert [(d.value, d.method, d.evidence) for d in hi_m.decisions] == [(r.center_px, "curve", ["hi_c.h5"])]
    assert hi_m.center_px == r.center_px and p.data.find_scan("lo").center_px is None
    for t in _transmission(p, "hi_m"):
        assert _centroid(t) == pytest.approx((15 + (24 - 15) / s, at), abs=0.02)

    # A curve's shift, in full-resolution pixels, two of the scan's, moves
    # each frame's blob by -d / s with it.
    dy, dx = np.array([0.6, -0.4, 1.2, 0.0]), np.array([-1.0, 0.8, 0.3, -0.2])
    run_job(p, "energy.apply", {"tag": "hi_m", "new_tag": "hi_d", "curve": _curve(p, "hi", 60.5, dy, dx)})
    for t, y, x in zip(_transmission(p, "hi_d"), dy, dx):
        assert _centroid(t) == pytest.approx((15 + (24 - 15 - y / 2) / s, 35 + (30 - 35 - x / 2) / s), abs=0.02)

    # At the reference, s is 1: with a roll, the frames and the center are
    # those align.curve_apply writes.
    curve = _curve(p, "lo", 54.5, dy, dx)
    r = run_job(p, "energy.apply", {"tag": "lo", "new_tag": "lo_m", "curve": curve, "roll_deg": 2.0})
    assert (r.scale, r.center_px, r.roll_deg) == (1.0, pytest.approx(54.5, abs=1e-9), 2.0)
    run_job(p, "align.curve_apply", {"tag": "lo", "curve": curve, "new_tag": "lo_c", "roll_deg": 2.0})
    assert p.reload().find_scan("lo_c").center_px == 54.5
    assert np.abs(_transmission(p, "lo_m") - _transmission(p, "lo_c")).max() <= 1 / SPAN


def test_a_series_member_written_again_stays_in_its_series(project, run_job):
    run(project, "project.workflow", kind="lamino", xanes=True)
    for tag in ("lo", "hi"):
        _frames(project, tag, np.stack([_blob((24, 20))] * 4))
        curve = _curve(project, tag, 54.5, np.zeros(4), np.zeros(4))
        run_job(project, "align.curve_apply", {"tag": tag, "curve": curve, "new_tag": f"{tag}_c"})
    run(project, "energy.series", tags=["lo_c", "hi_c"], series="s", energies_ev=[6000.0, 7000.0])
    run(project, "energy.reference", ref_ev=6000.0)
    # The reference too, which the project would not load without.
    for tag in ("lo", "hi"):
        again = {"tag": tag, "curve": f"{tag}_c.h5", "new_tag": f"{tag}_c", "overwrite": True}
        run_job(project, "align.curve_apply", again)
    at = {s.tag: (s.series, s.energy_ev) for s in project.reload().scan}
    assert (at["lo_c"], at["hi_c"]) == (("s", 6000.0), ("s", 7000.0))


SHAPE = (40, 128, 128)


def _seen(obj, pad, shift, scale, seed, shape, turn_deg):
    """`obj`, padded by `pad` a side, with its voxel o seen at the middle +
    scale R (o - middle) + `shift` (z, y, x), R a turn of `turn_deg` about z
    that carries x towards y, with noise by `seed`."""
    c = (np.array(shape) - 1) / 2
    t = np.radians(turn_deg)
    # Its voxel q holds the object's at inv (q - middle - shift) + middle.
    inv = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]) / scale
    v = ndimage.affine_transform(obj, inv, c + pad - inv @ (np.array(shift) + c), shape, order=3, mode="nearest")
    return (v + 0.05 * np.random.default_rng(seed).standard_normal(shape)).astype("f4")


def _sample(shift=(0.0, 0.0, 0.0), scale=1.0, seed=0, shape=SHAPE, turn_deg=0.0):
    """A textured plate in slices 12..27 that runs past the volume's sides:
    one object, no particles."""
    pad = np.array([0, 16, 16])
    tex = ndimage.gaussian_filter(np.random.default_rng(5).normal(size=np.array(shape) + 2 * pad), 1.5)
    z = np.arange(shape[0])[:, None, None]
    plate = (1 + 0.3 * tex / tex.std()) / (1 + np.exp(12 - z)) / (1 + np.exp(z - 27))
    return _seen(plate, pad, shift, scale, seed, shape, turn_deg)


def _grains(shift=(0.0, 0.0, 0.0), scale=1.0, seed=0, turn_deg=0.0):
    """16 balls of radius 5 clear of the volume's faces: particles."""
    z, y, x = np.indices(SHAPE)
    at = [(14 + 4 * ((i + j) % 4), 22 + 28 * i + 5 * (j % 2), 22 + 28 * j + 5 * (i % 2)) for i in range(4) for j in range(4)]
    balls = sum(1 / (1 + np.exp(2 * (np.sqrt((z - a) ** 2 + (y - b) ** 2 + (x - c) ** 2) - 5))) for a, b, c in at)
    return _seen(balls, 0, shift, scale, seed, SHAPE, turn_deg)


def _final(project, tag, vol, name=None):
    """`vol` as scan `tag`'s final volume, made about column 54.5 at 20° and
    recorded as recon.run records it: at `name`, by default recon.run's."""
    out = str(project.work_dir / name) if name else dispatch.resolve(REGISTRY["recon.run"], {"tag": tag}, project).out
    with h5py.File(out, "w") as f:
        f["exchange/data"] = vol
        made = {"bin": 2, "tilt_deg": 20.0, "tag": tag, "center_px": 54.5}
        f.create_group("tomo_pal/provenance").attrs.update(made)
    project.commit(lambda f: setattr(f.find_scan(tag), "final", os.path.basename(out)))
    return out


def _decided(project):
    def set_(f):
        f.geometry.tilt_deg = 20.0
        for s in f.scan:
            s.center_px = 54.5

    project.commit(set_)


@pytest.mark.slow
def test_a_series_whose_scan_files_went_before_their_light_was_recorded_registers_naming_them(energies, run_job):
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    _final(p, "lo", _sample(seed=1))
    _final(p, "hi", _sample((1.33, -2.71, 4.18), seed=2))
    # As an earlier version left the project file, and the projections deleted after the reconstruction.
    data = tomllib.loads(p.path.read_text(encoding="utf-8"))
    for s in data["scan"]:
        del s["marks"]
        (p.work_dir / s["h5"]).unlink()
    p.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    assert run_job(p, "energy.register", {"series": "s"}).light_taken_as_none == ["lo", "hi"]


@pytest.mark.slow
def test_a_scan_file_deleted_while_its_series_registers_is_named_by_what_was_read_of_it(energies, run_job):
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    _final(p, "lo", _sample(seed=1))
    _final(p, "hi", _sample((1.33, -2.71, 4.18), seed=2))
    data = tomllib.loads(p.path.read_text(encoding="utf-8"))
    for s in data["scan"]:
        del s["marks"]
    p.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    # Their light read from their files as the run starts, the files deleted as it registers.
    files = [p.work_dir / s["h5"] for s in data["scan"]]
    gone = lambda *_: [f.unlink(missing_ok=True) for f in files]  # noqa: E731
    assert run_job(p, "energy.register", {"series": "s"}, progress=gone).light_taken_as_none == []


@pytest.mark.slow
def test_each_energys_final_volume_registers_to_the_references_moved_turned_and_magnified(energies, run_job):
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    with pytest.raises(Refused, match="scan lo has no final volume: make it with recon.run, or name one with recon.adopt"):
        run_job(p, "energy.register", {"series": "s"})
    _decided(p)
    os.remove(_final(p, "lo", _sample(seed=1)))
    with pytest.raises(Refused, match=r"scan lo's final volume \S+[/\\]final_lo_\S+\.h5 does not exist"):
        run_job(p, "energy.register", {"series": "s"})
    _final(p, "lo", _sample(seed=1))
    _final(p, "hi", _sample((1.33, -2.71, 4.18), seed=2))
    assert registration(p, "s") is None
    r = run_job(p, "energy.register", {"series": "s"})
    assert (r.reference, r.z, r.artifacts) == ("lo", (0, 39), [str(p.work_dir / "artifacts/s_register.h5")])
    lo, hi = r.scans
    assert (lo.tag, lo.shift_vox, lo.scale, lo.turn_deg, lo.bend_vox, lo.residual_vox, lo.state) == (
        "lo", (0.0, 0.0, 0.0), 1.0, 0.0, 0.0, None, "reference",
    )
    assert (hi.tag, hi.energy_ev, hi.state) == ("hi", 7000.0, "registered")
    assert hi.shift_vox == pytest.approx((4.18, -2.71, 1.33), abs=0.1)
    assert (hi.residual_vox < 0.2, hi.residual_by) == (True, "blocks")
    # One object is no particle: only its shift is fitted.
    assert (hi.scale, hi.turn_deg, hi.bend_vox, hi.particles) == (1.0, 0.0, 0.0, 0)
    got, stale = registration(p, "s")
    assert (got.scans, stale) == (r.scans, set())
    assert hi.stretch == pytest.approx(np.eye(3), abs=2e-3)
    # Magnified, one object still has no particle: the shifts of its blocks
    # across it fit the magnification, one along every axis.
    _final(p, "hi", _sample((1.33, -2.71, 4.18), scale=1.03, seed=2))
    r = run_job(p, "energy.register", {"series": "s", "overwrite": True})
    hi = r.scans[1]
    assert (hi.scale, hi.particles) == (1.0, 0)
    assert np.array(hi.stretch) == pytest.approx(1.03 * np.eye(3), abs=5e-3)
    assert np.array(hi.matrix).reshape(3, 3) == pytest.approx(np.array(hi.stretch))
    assert hi.residual_vox < 0.2
    # Particles give a magnification and a turn about z with the shift.
    _final(p, "lo", _grains(seed=1))
    _final(p, "hi", _grains((1.33, -2.71, 4.18), scale=1.03, turn_deg=1.0, seed=2))
    assert registration(p, "s")[1] == {"lo", "hi"}
    r = run_job(p, "energy.register", {"series": "s", "overwrite": True})
    hi = r.scans[1]
    assert hi.particles == 16
    assert hi.shift_vox == pytest.approx((4.18, -2.71, 1.33), abs=0.1)
    assert (hi.scale, hi.turn_deg) == (pytest.approx(1.03, abs=2e-3), pytest.approx(1.0, abs=0.05))
    c, m = (np.array(SHAPE[::-1]) - 1) / 2, np.array(hi.matrix).reshape(3, 3)
    t = np.radians(1.0)
    want = 1.03 * np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    np.testing.assert_allclose(m, want, atol=2e-3)
    np.testing.assert_allclose(m @ c + hi.offset, c + (4.18, -2.71, 1.33), atol=0.1)
    # Balls apart cut into no blocks: their outline checks it.
    assert (hi.residual_vox < 0.2, hi.residual_by, hi.state) == (True, "outline", "registered")
    assert registration(p, "s")[1] == set()
    r = run_job(p, "energy.register", {"series": "s", "residual_limit_vox": 1e-6, "overwrite": True})
    assert r.scans[1].state == "check"
    # Another center leaves the final volumes the project records as they are.
    p.commit(lambda f: [setattr(s, "center_px", 55.0) for s in f.scan])
    assert registration(p, "s")[1] == set()
    # Another volume recorded as hi's, though it holds the same: hi's does not hold.
    made = p.data.find_scan("hi").final
    _final(p, "hi", _grains((1.33, -2.71, 4.18), scale=1.03, turn_deg=1.0, seed=2), "hi_climb.h5")
    assert registration(p, "s")[1] == {"hi"}
    run(p, "recon.adopt", tag="hi", volume=made)
    assert registration(p, "s")[1] == set()
    # Another reference energy: none of it holds.
    run(p, "energy.reference", ref_ev=7000.0)
    assert registration(p, "s")[1] == {"lo", "hi"}


@pytest.mark.slow
def test_an_object_that_cuts_into_blocks_is_checked_by_those_held_out_not_by_its_outline(energies, run_job):
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    # Below an edge the plate absorbs half and what it is mounted on shows:
    # the outline is not the reference's, the plate's texture is.
    pad = np.array([0, 16, 16])
    z, _, x = np.indices(np.array(SHAPE) + 2 * pad)
    glue = 0.4 / (1 + np.exp(27 - z)) / (1 + np.exp(z - 36)) / (1 + np.exp(x - 80.0))
    plate = _sample(seed=1) - 0.05 * np.random.default_rng(1).standard_normal(SHAPE).astype("f4")
    _final(p, "lo", _sample(seed=1))
    _final(p, "hi", _seen(np.pad(0.5 * plate, [(k, k) for k in pad], mode="edge") + glue, pad, (1.33, -2.71, 4.18), 1.01, 2, SHAPE, 0.0))
    hi = run_job(p, "energy.register", {"series": "s"}).scans[1]
    assert np.array(hi.stretch) == pytest.approx(1.01 * np.eye(3), abs=2e-3)
    assert (hi.residual_by, hi.state) == ("blocks", "registered")
    assert hi.residual_vox < 0.2


def test_a_registration_reads_the_groups_sample_band_once_decided_and_volumes_alike(energies, run_job):
    p = energies
    # Refused at its submit, as a job.
    op = REGISTRY["energy.register"]
    with pytest.raises(Refused, match="no series t"):
        dispatch.validate(op, {"series": "t"}, p)
    with pytest.raises(Refused, match="the reference energy is undecided: decide it with energy.reference"):
        dispatch.validate(op, {"series": "s"}, p)
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    p.commit(lambda f: setattr(f.group[0], "z_band", ZBand(z=(10, 29), bin=2, tilt_deg=20.0, depth=40)))
    with pytest.raises(Refused, match="scan lo has no final volume: make it with recon.run"):
        dispatch.validate(op, {"series": "s"}, p)
    _final(p, "lo", _sample(seed=1))
    _final(p, "hi", _sample((0.0, 3.0, 0.0), seed=2)[:, :, 8:])
    with pytest.raises(Refused, match=r"hi's final volume is \(40, 128, 120\); the reference's is \(40, 128, 128\)"):
        dispatch.validate(op, {"series": "s"}, p)
    _final(p, "hi", _sample((0.0, 3.0, 0.0), seed=2))
    r = run_job(p, "energy.register", {"series": "s"})
    assert r.z == (10, 29)
    # It holds for the slices it read: another band of the group, or none, and none of it holds.
    band = p.data.group[0].z_band
    assert registration(p, "s")[1] == set()
    p.commit(lambda f: setattr(f.group[0], "z_band", ZBand(z=(12, 29), bin=2, tilt_deg=20.0, depth=40)))
    assert registration(p, "s")[1] == {"lo", "hi"}
    with pytest.raises(Refused, match="series s's registration does not hold for hi, lo: register it again"):
        dispatch.validate(REGISTRY["energy.stack"], {"series": "s"}, p)
    p.commit(lambda f: setattr(f.group[0], "z_band", None))
    assert registration(p, "s")[1] == {"lo", "hi"}
    p.commit(lambda f: setattr(f.group[0], "z_band", band))
    assert registration(p, "s")[1] == set()
    assert r.scans[1].shift_vox == pytest.approx((0.0, 3.0, 0.0), abs=0.1)


@pytest.mark.slow
def test_a_cancelled_registration_runs_no_energy_still_queued(project, run_job, monkeypatch):
    run(project, "project.workflow", kind="lamino", xanes=True)
    tags = ["lo", "mid", "hi"]
    for t, column in zip(tags, (20, 25, 30)):
        _frames(project, t, np.stack([_blob((24, column))] * 4))
    run(project, "scan.assign_group", tags=tags, group="g")
    run(project, "energy.series", tags=tags, series="s", energies_ev=[6000.0, 6500.0, 7000.0])
    run(project, "energy.reference", ref_ev=6000.0)
    _decided(project)
    for seed, t in enumerate(tags):
        _final(project, t, _sample(seed=seed))
    done = []

    def register(self, d, e, whose):
        time.sleep(0.5)
        done.append(whose)
        return e, np.zeros((3, *self.points), np.float32)

    monkeypatch.setattr(energy_ops._Reference, "register", register)
    monkeypatch.setattr(energy_ops, "REGISTERING", 1)
    # Cancelled from the start, it stops at its first progress, the reference's
    # end, with mid taken up by the one worker and hi still queued.
    cancel = _core.CancelToken()
    cancel.cancel()
    with pytest.raises(dispatch.Cancelled):
        run_job(project, "energy.register", {"series": "s"}, cancel=cancel)
    assert done == ["scan mid's"]


def test_a_done_registration_answers_its_params_again_until_a_final_volume_changes(energies):
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    finals = [_final(p, "lo", _sample(seed=1)), _final(p, "hi", _sample((0.5, 0.0, 0.0), seed=2))]
    old = time.time() - 60
    for f in [*finals, *(p.work_dir / s.h5 for s in p.data.scan)]:
        os.utime(f, (old, old))
    done = jobs.wait(p, jobs.submit(p, "energy.register", {"series": "s"}, "cli").id, JOB_S)
    assert done.status == "done"
    assert jobs.answering(p, "energy.register", {"series": "s"}).id == done.id
    _final(p, "hi", _sample((0.5, 0.0, 0.0), seed=3))
    assert jobs.answering(p, "energy.register", {"series": "s"}) is None


def test_a_job_holds_the_final_volumes_recorded_at_its_submit(energies, run_job):
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    old = {t: _final(p, t, _sample((0.5 * i, 0.0, 0.0), seed=i + 1)) for i, t in enumerate(("lo", "hi"))}
    run_job(p, "energy.register", {"series": "s"})
    held = []
    for name in ("energy.register", "energy.stack", "chem.particles"):
        params = dispatch.validate(REGISTRY[name], {"series": "s", "overwrite": True}, p).model_dump(mode="json")
        d = jobs.jobs_dir(p) / f"20260101-000000-{name}-abcd"
        d.mkdir(parents=True)
        st = jobs.JobState(
            id=d.name, project=str(p.path), op=name, params=params, caller="cli", gpu=None,
            status="running", created="2026-01-01T00:00:00", host="elsewhere",
        )
        (d / "state.json").write_text(st.model_dump_json())
        held.append((st, ["lo", "hi"] if name != "chem.particles" else ["lo"]))
    # Each final recorded under another name while they run: theirs stay held.
    for t in ("lo", "hi"):
        _final(p, t, _sample(seed=9), name=f"final_{t}_again.h5")
    for st, tags in held:
        for t in tags:
            path = str(Path(old[t]).resolve())
            assert jobs.busy(p, [st], set(), {path}) == (st, "reading", path), (st.op, t)
    # One that starts with a recorded final gone is refused by its name.
    Path(old["hi"]).unlink()
    with pytest.raises(Refused, match=f"scan hi's final volume .*{Path(old['hi']).name}, recorded at the submit, does not exist"):
        dispatch.validate(REGISTRY["energy.register"], held[0][0].params, p)


def test_a_file_the_next_ops_read_by_its_series_has_one_place(energies, run_job):
    # With an out of their own, a stack written elsewhere left the ops after it reading an older one at its
    # default name. These take no out: they write where their readers look, and replace a file there with overwrite.
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    for i, t in enumerate(("lo", "hi")):
        _final(p, t, _sample((0.5 * i, 0.0, 0.0), seed=i + 1))
    r = run_job(p, "energy.register", {"series": "s"})
    assert Path(r.artifacts[0]) == energy_ops.register_path(p, "s")
    for name in ("energy.register", "energy.stack", "chem.particles", "chem.texture_spectrum", "chem.fit", "chem.correct", "chem.shift"):
        with pytest.raises(ValidationError) as e:
            REGISTRY[name].params.model_validate({"series": "s", "out": "artifacts/elsewhere.h5"})
        assert {"loc": ("out",), "type": "extra_forbidden"} in [{k: x[k] for k in ("loc", "type")} for x in e.value.errors()], name
    with pytest.raises(Exists):
        dispatch.validate(REGISTRY["energy.register"], {"series": "s"}, p)
    dispatch.validate(REGISTRY["energy.register"], {"series": "s", "overwrite": True}, p)


def _foreign(path, mine, other, **arrays):
    """At `path` in turn, each file that is not series s' `mine`: series t's
    copied there, another op's `other`, both with `arrays`, an HDF5 file with
    no meta and no HDF5 file."""
    for meta in (mine.model_copy(update={"series": "t"}), other):
        save_h5(path, meta.model_dump(mode="json", exclude={"artifacts"}), **arrays)
        yield
    with h5py.File(path, "w") as f:
        f["data"] = np.zeros(3)
    yield
    path.write_bytes(b"not an HDF5 file")
    yield


def _refused(path, whose):
    said = f"{path} is not {whose} file of series s: move it away, then make it again"
    return pytest.raises(Refused, match=f"^{re.escape(said)}$")


def test_a_file_at_a_series_name_is_read_as_its_registration_or_stack_only_when_it_is_one(energies, monkeypatch):
    p = energies
    reg, stack = energy_ops.register_path(p, "s"), energy_ops.stack_path(p, "s")
    box = ((0, 9), (0, 9), (0, 9))
    registered = energy_ops.RegisterResult(series="s", reference="lo", z=(0, 8), lattice=box, scans=[])
    stack_r = energy_ops.StackResult(series="s", reference="lo", box=box, registration=(0, 0), scans=[])
    for _ in _foreign(reg, registered, stack_r):
        with _refused(reg, "energy.register's"):
            registration(p, "s")
        with _refused(reg, "energy.register's"):
            energy_ops.registered_volumes(p, "s")
    save_h5(reg, registered.model_dump(mode="json", exclude={"artifacts"}))
    assert registration(p, "s") == (registered, set()) and energy_ops.registered_volumes(p, "s") == {}
    with monkeypatch.context() as m:
        m.setattr(energy_ops, "_held", lambda project, series: (registered, (0, 0)))  # a stack is read once it holds
        for _ in _foreign(stack, stack_r, registered):
            with _refused(stack, "energy.stack's"):
                energy_ops.stacked(p, "s")

    # One the OS does not let it open is not called another's.
    def denied(path, mode):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(h5py, "File", denied)
    with pytest.raises(PermissionError):
        registration(p, "s")


def test_a_stack_is_read_only_once_its_registration_holds(energies):
    # The Chemistry tab says a refusal of stacked; an OSError of a stack it may not read left its slot.
    p = energies
    box = ((0, 9), (0, 9), (0, 9))
    held = energy_ops.RegisterResult(series="s", reference="lo", z=(0, 8), lattice=box, scans=[])
    save_h5(energy_ops.register_path(p, "s"), held.model_dump(mode="json", exclude={"artifacts"}))
    stack = energy_ops.stack_path(p, "s")
    stack.write_bytes(b"")
    stack.chmod(0)
    try:
        if not os.access(stack, os.R_OK):  # a mode refuses no read as root
            with pytest.raises(Refused, match=r"^series s's registration does not hold for "):
                energy_ops.stacked(p, "s")
    finally:
        stack.chmod(0o644)


def test_a_series_op_replaces_its_file_only_where_the_file_there_is_its_own(energies):
    # The Chemistry tab asks energy.stack with overwrite whenever the stack is refused, and Replace? on Exists.
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    for i, t in enumerate(("lo", "hi")):
        _final(p, t, _sample((0.5 * i, 0.0, 0.0), seed=i + 1))
    reg = energy_ops.register_path(p, "s")
    box = ((0, 9), (0, 9), (0, 9))
    registered = energy_ops.RegisterResult(series="s", reference="lo", z=(0, 8), lattice=box, scans=[])
    stack_r = energy_ops.StackResult(series="s", reference="lo", box=box, registration=(0, 0), scans=[])
    for _ in _foreign(reg, registered, stack_r):
        for overwrite in (False, True):
            with _refused(reg, "energy.register's"):
                dispatch.validate(REGISTRY["energy.register"], {"series": "s", "overwrite": overwrite}, p)
    save_h5(reg, registered.model_dump(mode="json", exclude={"artifacts"}))
    with pytest.raises(Exists):
        dispatch.validate(REGISTRY["energy.register"], {"series": "s"}, p)
    dispatch.validate(REGISTRY["energy.register"], {"series": "s", "overwrite": True}, p)
    reg.chmod(0)
    try:
        if not os.access(reg, os.R_OK):  # a mode refuses no read as root
            said = f"{reg} cannot be told to be energy.register's file of series s: it could not be read (Permission denied): make it readable, or move it away"
            for overwrite in (False, True):
                with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
                    dispatch.validate(REGISTRY["energy.register"], {"series": "s", "overwrite": overwrite}, p)
    finally:
        reg.chmod(0o644)


def _stack(path):
    with h5py.File(path, "r") as f:
        return f["energies"][()], {k: v[()] for k, v in f["reconstructions"].items()}


@pytest.mark.slow
def test_the_stack_moves_each_energy_onto_the_references_voxels_about_its_object(energies, run_job):
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    with pytest.raises(Refused, match="series s is not registered: register it with energy.register"):
        dispatch.validate(REGISTRY["energy.stack"], {"series": "s"}, p)
    tall = (64, 128, 128)
    _final(p, "lo", _sample(seed=1, shape=tall))
    _final(p, "hi", _sample((1.33, -2.71, 4.18), seed=2, shape=tall))
    run_job(p, "energy.register", {"series": "s"})
    r = run_job(p, "energy.stack", {"series": "s"})
    assert (r.reference, r.artifacts) == ("lo", [str(p.work_dir / "artifacts/s_stack.h5")])
    # The plate's slices 12..27 and 12 voxels (24 at bin 1) about them; laterally what both volumes hold.
    assert r.box == ((0, 40), (3, 128), (0, 123))
    ev, rec = _stack(r.artifacts[0])
    assert (list(ev), sorted(rec)) == ([6000.0, 7000.0], ["6000.00", "7000.00"])
    box = tuple(slice(a, b) for a, b in r.box)
    np.testing.assert_array_equal(rec["6000.00"], _sample(seed=1, shape=tall)[box])
    clean = _sample(seed=1, shape=tall) - 0.05 * np.random.default_rng(1).standard_normal(tall).astype("f4")
    inner = (slice(13, 27), slice(8, -8), slice(8, -8))
    moved = np.sqrt(np.mean((rec["7000.00"] - clean[box])[inner] ** 2))
    unmoved = np.sqrt(np.mean((_sample((1.33, -2.71, 4.18), seed=2, shape=tall)[box] - clean[box])[inner] ** 2))
    assert moved < 0.05 < 0.2 < unmoved
    # The band registered bounds it.
    p.commit(lambda f: setattr(f.group[0], "z_band", ZBand(z=(4, 50), bin=2, tilt_deg=20.0, depth=64)))
    run_job(p, "energy.register", {"series": "s", "overwrite": True})
    assert run_job(p, "energy.stack", {"series": "s", "overwrite": True}).box[0] == (4, 40)


def test_an_energy_is_stacked_as_read_all_at_once_holding_a_few_slices_coordinates(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    t = np.radians(0.7)
    m = 1.01 * np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    e = energy_ops.Registered(
        tag="hi", energy_ev=7000.0, volume="hi.h5", stamp=(0, 0), matrix=tuple(m.ravel()), offset=(1.3, -2.7, 0.9),
        scale=1.01, turn_deg=0.7, particles=0, bend_vox=1.0, shift_vox=(0, 0, 0), residual_vox=0.1, state="registered",
    )
    lattice = ((0.0, 59.0), (0.0, 159.0), (0.0, 159.0))
    field = (0.8 * ndimage.gaussian_filter(rng.standard_normal((3, 9, 33, 33)), (0, 2, 4, 4))).astype("f4")
    rows = [(10, 42), (8, 152), (8, 152)]
    with h5py.File(tmp_path / "hi.h5", "w") as f:
        d = f.create_dataset("v", data=ndimage.gaussian_filter(rng.standard_normal((60, 160, 160)), 2).astype("f4"))
        tracemalloc.start()
        # Every voxel of the block at once, as the stack read one before.
        q = energy_ops._carried(e, lattice, field, np.meshgrid(*(np.arange(*k) for k in rows), indexing="ij"))
        read = [(int(np.floor(c.min())) - energy_ops.HALO, int(np.ceil(c.max())) + energy_ops.HALO + 1) for c in q]
        q -= np.array([k for k, _ in read]).reshape(3, 1, 1, 1)
        once = ndimage.map_coordinates(energy_ops._block(d, 1, read), q, order=3, mode="nearest")
        del q
        once_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()
        monkeypatch.setattr(energy_ops, "STACK_VOXELS", 144 * 144)
        got = energy_ops._resampled(e, lattice, field, d, rows)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert np.array_equal(got.view(np.uint32), once.view(np.uint32))
    assert peak < once_peak / 2


def test_a_series_is_refused_energies_a_stacks_names_do_not_tell_apart(energies):
    p = energies
    # 0.004 eV apart: one to the stack's two decimals, so not two of one series.
    one = r"series s holds 6000\.0(, | and )6000\.004 eV: a stack names .* these are one, 6000\.00"
    with pytest.raises(Refused, match=one):
        run(p, "energy.series", tags=["hi"], series="s", energies_ev=[6000.004])
    assert [(q.tag, q.energy_ev) for q in p.reload().scan] == [("lo", 6000.0), ("hi", 7000.0)]
    with pytest.raises(Refused, match=one):
        stack_keys([6000.0, 6000.004], "series s")
    assert stack_keys([6000.0, 6000.01], "series s") == ["6000.00", "6000.01"]


@pytest.mark.slow
def test_a_project_that_holds_a_series_of_one_name_twice_opens_and_takes_no_third(energies, run_job):
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    # As a version without the rule wrote it.
    data = tomllib.loads(p.path.read_text(encoding="utf-8"))
    next(s for s in data["scan"] if s["tag"] == "hi")["energy_ev"] = 6000.004
    p.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    assert [(q.tag, q.energy_ev) for q in Project(p.path).data.scan] == [("lo", 6000.0), ("hi", 6000.004)]
    # It is changed elsewhere as it is, and a member is replaced at its energy.
    _decided(p)
    _scan(p, "mid")
    with pytest.raises(Refused, match=r"series s holds 6000\.0 and 6000\.002 and 6000\.004 eV: .* these are one, 6000\.00"):
        run(p, "energy.series", tags=["mid"], series="s", energies_ev=[6000.002])
    run(p, "energy.series", tags=["mid"], series="s", energies_ev=[6000.01])
    with pytest.raises(Refused, match=r"series s holds 6000\.0 and 6000\.003 and 6000\.004 eV"):
        p.commit(lambda f: setattr(f.find_scan("mid"), "energy_ev", 6000.003))
    run(p, "energy.series", tags=["mid"], series=None)
    # A stack of it is refused.
    _final(p, "lo", _sample(seed=1))
    _final(p, "hi", _sample((1.33, -2.71, 4.18), seed=2))
    run_job(p, "energy.register", {"series": "s"})
    with pytest.raises(Refused, match=r"series s holds 6000\.0, 6000\.004 eV: a stack names .* these are one, 6000\.00"):
        run_job(p, "energy.stack", {"series": "s"})


@pytest.mark.slow
def test_the_stack_is_refused_while_the_registration_does_not_hold_or_reads_check(energies, run_job):
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    _final(p, "lo", _sample(seed=1))
    _final(p, "hi", _sample((1.33, -2.71, 4.18), scale=1.03, seed=2))
    run_job(p, "energy.register", {"series": "s", "residual_limit_vox": 1e-6})
    with pytest.raises(Refused, match="hi of series s read check: register again with a larger residual_limit_vox"):
        run_job(p, "energy.stack", {"series": "s"})
    _final(p, "hi", _sample((1.33, -2.71, 4.18), seed=2))
    with pytest.raises(Refused, match="series s's registration does not hold for hi: register it again"):
        run_job(p, "energy.stack", {"series": "s"})
    run_job(p, "energy.register", {"series": "s", "overwrite": True})
    _scan(p, "mid")
    run(p, "energy.series", tags=["mid"], series="s", energies_ev=[6500.0])
    with pytest.raises(Refused, match="series s's registration does not hold for mid: register it again"):
        run_job(p, "energy.stack", {"series": "s"})


def _apart(shift=(0.0, 0.0, 0.0), seed=0):
    """Four balls of radius 4 in slice 20, one in each corner of a 104-voxel square."""
    z, y, x = np.indices(SHAPE)
    at = [(20, b, c) for b in (12, 116) for c in (12, 116)]
    balls = sum(1 / (1 + np.exp(2 * (np.sqrt((z - a) ** 2 + (y - b) ** 2 + (x - c) ** 2) - 4))) for a, b, c in at)
    return _seen(balls, 0, shift, 1.0, seed, SHAPE, 0.0)


def test_an_energy_whose_residual_cannot_be_measured_reads_unmeasured_and_is_not_stacked(energies, run_job):
    p = energies
    run(p, "energy.reference", ref_ev=6000.0)
    _decided(p)
    # A band too thin for a block, whose balls fill under 2 % of each quarter of their outline.
    p.commit(lambda f: setattr(f.group[0], "z_band", ZBand(z=(15, 24), bin=2, tilt_deg=20.0, depth=40)))
    _final(p, "lo", _apart(seed=1))
    _final(p, "hi", _apart((1.0, -2.0, 3.0), seed=2))
    for limit in (0.5, 100.0):
        hi = run_job(p, "energy.register", {"series": "s", "residual_limit_vox": limit, "overwrite": True}).scans[1]
        assert (hi.residual_vox, hi.residual_by, hi.state) == (None, None, "unmeasured")
    with pytest.raises(Refused, match="hi of series s read unmeasured: the reference's object in slices 15-24 cuts into under 12"):
        run_job(p, "energy.stack", {"series": "s"})
