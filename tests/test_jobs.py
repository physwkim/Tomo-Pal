import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tomllib
from contextlib import suppress
from datetime import datetime
from pathlib import Path

import h5py
import jobops
import numpy as np
from conftest import GPU, JOB_S, shown_cards
import psutil
import pytest
import tomli_w

from tomo_pal import Refused, TomoPalError, artifacts, calls, dispatch, gpus, jobs, launch, scans
from tomo_pal.cli import main as cli_main
from tomo_pal.ops import REGISTRY
from tomo_pal.ops.registry import OutPath, OutputParams, Result, build
from tomo_pal.project import Marks, Scan


@pytest.fixture(autouse=True)
def test_ops(monkeypatch):
    for o in jobops.OPS:
        monkeypatch.setitem(REGISTRY, o.name, o)
    monkeypatch.setattr(jobs, "COMMAND", [sys.executable, str(Path(__file__).with_name("job_main.py")), "job"])


@pytest.fixture
def sleeper():
    """A process this test owns outside any job, killed at teardown."""
    p = subprocess.Popen(jobops.SLEEP)
    yield p
    p.kill()
    p.wait()


def until(f, timeout_s=20.0):
    deadline = time.monotonic() + timeout_s
    while not (v := f()):
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)
    return v


def last_log(project):
    return json.loads(dispatch.log_path(project).read_text().splitlines()[-1])


def gone(pid):
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_a_job_runs_detached_and_records_its_result(project):
    st = jobs.submit(project, "test.steps", {"n": 4}, "mcp")
    assert (st.status in jobs.ACTIVE, st.pool, st.gpus) == (True, [], [])
    if os.name == "posix":
        assert os.getpgid(st.pid) == st.pid
    st = jobs.wait(project, st.id, JOB_S)
    assert (st.status, st.progress, st.message, st.error) == ("done", 1.0, "", None)
    out = project.work_dir / "artifacts/steps4.txt"
    assert st.result["artifacts"] == [str(out)] and out.read_text() == "4"
    assert st.params["out"] == str(out)
    assert [s.id for s in jobs.list_(project)] == [st.id]
    queued, ran = [json.loads(x) for x in dispatch.log_path(project).read_text().splitlines()]
    assert (queued["op"], queued["caller"], queued["status"], queued["job"]) == ("test.steps", "mcp", "queued", st.id)
    assert (ran["op"], ran["caller"], ran["status"]) == ("test.steps", "mcp", "ok")


def test_an_open_while_a_job_runs_leaves_the_marks_to_an_open_after_it(project, monkeypatch):
    with h5py.File(project.work_dir / "m.h5", "w") as f:
        f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "a"})
    project.commit(lambda f: f.scan.append(Scan(tag="m", kind="fly", h5="m.h5", bin=2)))
    data = tomllib.loads(project.path.read_text(encoding="utf-8"))
    del data["scan"][0]["marks"]
    project.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    written = project.path.read_bytes()

    def unread(project):
        raise PermissionError(13, "Permission denied")

    with monkeypatch.context() as m:
        m.setattr(jobs, "list_", unread)
        assert launch.existing(project.path).data.find_scan("m").marks is None and project.path.read_bytes() == written
    st = jobs.submit(project, "test.steps", {"n": 400, "dt": 0.05}, "cli")
    # An earlier version's job would refuse the file at its commit, were the marks in it.
    assert launch.existing(project.path).data.find_scan("m").marks is None and project.path.read_bytes() == written
    jobs.cancel(project, st.id)
    assert jobs.wait(project, st.id, JOB_S).status == "cancelled"
    assert launch.existing(project.path).data.find_scan("m").marks == Marks(made_from=["a"])


def test_a_failing_op_fails_its_job(project):
    st = jobs.wait(project, jobs.submit(project, "test.steps", {"fail_at": 1}, "gui").id, JOB_S)
    assert (st.status, st.error, st.message) == ("failed", "RuntimeError: failed at step 1", "step 1")
    assert "RuntimeError: failed at step 1" in (jobs.jobs_dir(project) / st.id / "out.log").read_text()


def test_a_jobs_out_log_is_utf8_whatever_the_locale(project, monkeypatch):
    # Windows' locale encoding, which has no Korean.
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    st = jobs.wait(project, jobs.submit(project, "test.steps", {"n": 1, "say": "단면 slice"}, "gui").id, JOB_S)
    assert st.status == "done"
    assert "단면 slice" in (jobs.jobs_dir(project) / st.id / "out.log").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "name, params, err, why, status",
    [
        ("test.nope", {}, TomoPalError, "unknown op test.nope", "error"),
        ("log.tail", {}, TomoPalError, "log.tail is not a job op", "error"),
        ("test.steps", {"n": "x"}, Exception, "valid integer", "invalid"),
    ],
)
def test_submit_refuses_before_starting_anything_and_logs_why(project, name, params, err, why, status):
    with pytest.raises(err, match=why):
        jobs.submit(project, name, params, "mcp")
    assert jobs.list_(project) == []
    entry = last_log(project)
    assert (entry["op"], entry["caller"], entry["status"], entry["params"]) == (name, "mcp", status, params)
    assert why in entry["error"]


def test_a_gpu_job_on_a_core_without_cuda_is_refused_at_submit(project, monkeypatch):
    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: False)
    with pytest.raises(Refused, match="test.gpu_steps runs on an NVIDIA GPU; this core is built without CUDA"):
        jobs.submit(project, "test.gpu_steps", {}, "mcp")
    assert jobs.list_(project) == []
    assert last_log(project)["status"] == "refused"


def test_an_existing_or_queued_output_is_refused_at_submit(project):
    first = jobs.submit(project, "test.steps", {"n": 2, "dt": 1.0}, "cli")
    out = re.escape(os.path.join("artifacts", "steps2.txt"))
    with pytest.raises(Refused, match=f"job {first.id} is writing .*{out}"):
        jobs.submit(project, "test.steps", {"n": 2}, "cli")
    assert last_log(project)["status"] == "refused"
    assert jobs.wait(project, first.id, JOB_S).status == "done"
    with pytest.raises(Refused, match="steps2.txt exists; pass overwrite"):
        jobs.submit(project, "test.steps", {"n": 2}, "cli")
    st = jobs.wait(project, jobs.submit(project, "test.steps", {"n": 2, "overwrite": True}, "cli").id, JOB_S)
    assert st.status == "done"


def _touch(ctx, p):
    """Write `out`."""
    Path(p.out).write_text("touched")
    return Result(artifacts=[p.out])


def test_what_an_active_job_writes_or_reads_is_refused_to_the_other_calls(project, monkeypatch):
    class TouchParams(OutputParams):
        out: OutPath

    o = build("test.touch", cost="instant", params=TouchParams, result=Result, fn=_touch)
    monkeypatch.setitem(REGISTRY, o.name, o)
    a, b = project.work_dir / "artifacts/steps2.txt", project.work_dir / "b.txt"
    a.parent.mkdir()
    a.write_text("old")
    b.write_text("old")
    job = jobs.submit(project, "test.steps", {"n": 2, "dt": 1.0, "overwrite": True, "src": "b.txt"}, "cli")
    # A job reading what it writes would run on the old file or the new.
    with pytest.raises(Refused, match=f"job {job.id} is writing .*steps2.txt"):
        jobs.submit(project, "test.steps", {"n": 3, "src": str(a)}, "cli")
    with pytest.raises(Refused, match=f"job {job.id} is reading .*b.txt"):
        jobs.submit(project, "test.steps", {"n": 3, "out": "b.txt", "overwrite": True}, "cli")
    # A call that is no job writes under the same rule.
    for out, doing in [(a, "writing"), (b, "reading")]:
        with pytest.raises(Refused, match=f"job {job.id} is {doing} "):
            dispatch.run("test.touch", {"out": str(out), "overwrite": True}, project=project, caller="cli")
        assert out.read_text() == "old"
    assert jobs.list_(project) == [jobs.get(project, job.id)]
    assert jobs.wait(project, job.id, JOB_S).status == "done"
    assert jobs.wait(project, jobs.submit(project, "test.steps", {"n": 3, "src": str(a)}, "cli").id, JOB_S).status == "done"
    dispatch.run("test.touch", {"out": "b.txt", "overwrite": True}, project=project, caller="cli")
    assert b.read_text() == "touched"


def test_a_file_a_job_writes_is_not_adopted_nor_written_while_adopted(project, monkeypatch):
    h5, v = project.work_dir / "s.h5", project.work_dir / "v.h5"
    with h5py.File(h5, "w") as f:
        f["exchange/data"] = np.zeros((2, 4, 4), "u2")
        f["exchange/theta"] = np.zeros(2, "f4")
    v.write_text("old")
    dispatch.run("scan.adopt", {"tag": "s", "h5": str(h5), "bin": 1, "kind": "step"}, project=project, caller="cli")
    job = jobs.submit(project, "test.steps", {"n": 2, "dt": 1.0, "out": str(v), "overwrite": True}, "cli")
    for name, params in [("scan.adopt", {"tag": "v", "h5": str(v), "bin": 1, "kind": "step"}), ("recon.adopt", {"tag": "s", "volume": str(v)})]:
        with pytest.raises(Refused, match=f"job {job.id} is writing .*v.h5"):
            dispatch.run(name, params, project=project, caller="cli")
    assert jobs.wait(project, job.id, JOB_S).status == "done"

    def meanwhile(path, scan):
        with pytest.raises(Refused, match=r"a call of recon.adopt \(cli\) is reading .*v.h5"):
            jobs.submit(project, "test.steps", {"n": 1, "out": str(v), "overwrite": True}, "cli")
        return "is no volume"

    monkeypatch.setattr(scans, "why_not_final", meanwhile)
    with pytest.raises(Refused, match="v.h5 is no volume"):
        dispatch.run("recon.adopt", {"tag": "s", "volume": str(v)}, project=project, caller="cli")
    assert project.reload().find_scan("s").final is None and [s.tag for s in project.data.scan] == ["s"]


def test_busy_names_the_active_job_on_a_file_from_states_already_read(project):
    a, b = (str(project.work_dir / n) for n in ("a.txt", "b.txt"))
    Path(b).write_text("")

    def job(i, status):
        at = {"project": str(project.path), "caller": "cli", "gpu": None, "created": ""}
        return jobs.JobState(id=i, op="test.steps", params={"out": a, "src": b}, status=status, **at)

    # No state file of theirs exists: it reads none.
    states = [job("done", "done"), job("queued", "queued"), job("running", "running")]
    assert jobs.busy(project, states, {a}, set()) == (states[1], "writing", a)
    assert jobs.busy(project, states[2:], set(), {a}) == (states[2], "writing", a)
    assert jobs.busy(project, states, set(), {b}) == (states[1], "reading", b)
    assert jobs.busy(project, states, {b}, {"c.txt"}) is None
    assert jobs.busy(project, states[:1], {a, b}, {a, b}) is None


def test_a_job_is_busy_on_the_files_it_writes_besides_its_outputs_and_the_scan_file_it_replaces(project):
    h5 = project.work_dir / "s.h5"
    with h5py.File(h5, "w") as f:
        f["exchange/data"] = np.zeros((2, 4, 4), "u2")
        f["exchange/theta"] = np.zeros(2, "f4")
    dispatch.run("scan.adopt", {"tag": "s", "h5": str(h5), "bin": 1, "kind": "step"}, project=project, caller="cli")
    at = {"project": str(project.path), "caller": "cli", "gpu": None, "created": ""}
    # A hold-out names no output path: it writes its halves' files and what their alignments write.
    hold = {"tag": "s", "volume": str(project.work_dir / "v.h5"), "new_tag": "k"}
    queued = jobs.JobState(id="h", op="align.curve_holdout", params=hold, status="queued", **at)
    op = REGISTRY["align.curve_holdout"]
    even = str((project.work_dir / "h5" / "k_even_bin1.h5").resolve())
    assert even in dispatch.writes(op, op.params.model_validate(hold), project)
    assert jobs.busy(project, [queued], set(), {even}) == (queued, "writing", even)
    # Imported again under another name, s's file goes while a job reads it.
    reading = jobs.JobState(id="r", op="recon.run", params={"tag": "s"}, status="running", **at)
    imp = REGISTRY["scan.import"]
    again = dispatch.validate(imp, {"raw": "x", "tag": "s", "bin": 2, "overwrite": True}, project)
    assert jobs.busy(project, [reading], set(), dispatch.writes(imp, again, project)) == (reading, "reading", str(h5.resolve()))


def test_no_call_writes_outside_the_work_directory_but_a_file_the_project_records_as_a_scans(project):
    outside = project.work_dir.parent / "s.h5"
    with h5py.File(outside, "w") as f:
        f["exchange/data"] = np.zeros((2, 4, 4), "u2")
        f["exchange/data_white"] = np.ones((1, 4, 4), "u2")
        f["exchange/data_dark"] = np.zeros((1, 4, 4), "u2")
        f["exchange/theta"] = np.array([0, 180], "f4")
    with pytest.raises(Refused, match=f"^{re.escape(str(outside))} is outside the work directory {re.escape(str(project.work_dir))}$"):
        jobs.refuse_busy(project, set(), {str(outside)})
    # A scan adopted from outside it: its file is the project's, which a call writes in place.
    dispatch.run("scan.adopt", {"tag": "s", "h5": str(outside), "bin": 1, "kind": "step"}, project=project, caller="cli")
    jobs.refuse_busy(project, set(), {str(outside)})
    dispatch.run("align.angle_apply", {"tag": "s", "slip_deg": 1.0}, project=project, caller="cli")
    assert scans.theta_deg(outside)[-1] == pytest.approx(181.0)


def test_a_done_job_answers_a_submit_of_its_params_until_what_it_read_changes(project):
    first = jobs.wait(project, jobs.submit(project, "test.steps", {"n": 2}, "cli").id, JOB_S)
    assert jobs.answering(project, "test.steps", {"n": 2, "overwrite": False}).id == first.id
    assert jobs.answering(project, "test.steps", {"n": 2, "overwrite": True}) is None
    assert jobs.answering(project, "test.steps", {"n": 2, "dt": 0.01}) is None
    assert jobs.answering(project, "test.steps", {"n": 3}) is None
    # The newest job writing the output answers, or none.
    second = jobs.submit(project, "test.steps", {"n": 2, "dt": 0.01, "overwrite": True}, "cli")
    assert jobs.wait(project, second.id, JOB_S).status == "done"
    assert jobs.answering(project, "test.steps", {"n": 2}) is None
    assert jobs.answering(project, "test.steps", {"n": 2, "dt": 0.01}).id == second.id
    out = project.work_dir / "artifacts/steps2.txt"
    kept = out.read_bytes()
    out.unlink()
    assert jobs.answering(project, "test.steps", {"n": 2, "dt": 0.01}) is None
    out.write_bytes(kept)
    # The project file counts by what it holds, not by its time.
    os.utime(project.path)
    assert jobs.answering(project, "test.steps", {"n": 2, "dt": 0.01}).id == second.id
    project.commit(lambda f: setattr(f.gpu, "cards", [1]))
    assert jobs.answering(project, "test.steps", {"n": 2, "dt": 0.01}) is None


def test_a_done_job_answers_after_its_own_commit_and_not_after_anothers_while_it_ran(project):
    mine = {"n": 2, "note": True}
    st = jobs.wait(project, jobs.submit(project, "test.steps", mine, "cli").id, JOB_S)
    assert st.status == "done" and st.project_left == project.digest()
    assert jobs.answering(project, "test.steps", mine).id == st.id
    slow = {"n": 4, "dt": 0.5, "note": True}
    jid = jobs.submit(project, "test.steps", slow | {"overwrite": True}, "cli").id
    deadline = time.monotonic() + 20
    while not jobs.get(project, jid).message.startswith("step") and time.monotonic() < deadline:
        time.sleep(0.05)
    project.commit(lambda f: None)
    st = jobs.wait(project, jid, JOB_S)
    assert st.status == "done" and st.project_left is None
    assert jobs.answering(project, "test.steps", slow) is None


def test_the_eta_leaves_out_a_share_reported_at_once(project):
    # Half the job reported before any step ran, then 4 steps of dt: after
    # step 1, 3 steps remain.
    dt = 0.5
    st = jobs.submit(project, "test.steps", {"n": 4, "dt": dt, "reserved": 0.5}, "cli")
    st = until(lambda: (s := jobs.get(project, st.id)).message == "step 1" and s)
    assert st.eta_s >= 3 * dt


def test_an_open_ended_ops_job_gives_no_eta(project):
    for op, eta in (("test.steps", float), ("test.open_steps", type(None))):
        st = jobs.submit(project, op, {"n": 4, "dt": 0.3, "overwrite": True}, "cli")
        st = until(lambda: (s := jobs.get(project, st.id)).message == "step 3" and s)
        assert isinstance(st.eta_s, eta), op
        jobs.wait(project, st.id, JOB_S)


# align.curve_climb's job on the Quartz step3600 scan (bin 2, 3601 frames) as
# it reported (s, progress): on its GPU, the volume's first slices scored,
# then as polled, the levels' evaluations counted against caps they stopped
# short of, the frames moved, the volume made. It ended at 505 s.
CLIMB = [(0, 0.0), (1, 0.0012), (45, 0.0879), (90, 0.0968), (135, 0.1057), (181, 0.1135), (226, 0.1224),
         (271, 0.1302), (316, 0.1380), (361, 0.1469), (406, 0.1547), (452, 0.6196), (497, 0.7135)]
# Its recon.run's rows (s, rows done of 1090), as tomoxide timed them.
ROWS = [(18.581, 64), (18.649, 128), (18.718, 192), (18.789, 256), (18.865, 320), (18.932, 384), (19.004, 448),
        (19.077, 512), (19.146, 576), (19.247, 640), (19.416, 704), (19.578, 768), (19.671, 832), (19.868, 896),
        (20.075, 960), (20.287, 1024), (20.495, 1088), (20.522, 1090)]


def _replayed(monkeypatch, op, reports):
    now = [0.0]
    monkeypatch.setattr(calls.time, "monotonic", lambda: now[0])
    eta = calls.Eta(REGISTRY[op].open_ended)
    out = []
    for now[0], frac in reports:
        out.append(eta(frac))
    return out


def test_the_eta_of_a_climb_is_withheld_and_a_recons_given(monkeypatch):
    # The job reported 2219 s left at 406 s, 99 s from its end.
    assert _replayed(monkeypatch, "align.curve_climb", CLIMB) == [None] * len(CLIMB)
    for op in ("align.curve_loop", "align.geometry_loop", "align.curve_holdout", "align.center_halves"):
        assert _replayed(monkeypatch, op, CLIMB[:3]) == [None] * 3, op
    rows = _replayed(monkeypatch, "recon.run", [(t, 0.05 + 0.95 * r / 1090) for t, r in ROWS])
    assert rows[0] is None and None not in rows[1:]


def test_cancel_stops_the_job_and_its_children_only(project, sleeper):
    st = jobs.submit(project, "test.steps", {"n": 400, "child": True}, "cli")
    pid_file = project.work_dir / "artifacts/steps400.txt.child"
    child = int(until(lambda: pid_file.exists() and pid_file.read_text()))
    assert until(lambda: jobs.get(project, st.id).eta_s) > 0
    jobs.cancel(project, st.id)
    st = jobs.wait(project, st.id, JOB_S)
    assert (st.status, st.result) == ("cancelled", None)
    assert (last_log(project)["status"], last_log(project)["error"]) == ("cancelled", "Cancelled: cancelled")
    until(lambda: gone(child))
    assert sleeper.poll() is None
    with pytest.raises(Refused, match=f"job {st.id} is cancelled"):
        jobs.cancel(project, st.id)


def test_a_job_whose_op_fails_because_the_cancel_killed_its_child_is_cancelled(project):
    # As recon.run's build of the tomoxide CLI fails when cargo dies.
    st = jobs.submit(project, "test.steps", {"n": 1, "child_step": True}, "cli")
    until((project.work_dir / "artifacts/steps1.txt.child").exists)
    t0 = time.monotonic()
    jobs.cancel(project, st.id)
    st = jobs.wait(project, st.id, JOB_S)
    assert (st.status, st.error) == ("cancelled", None)
    assert time.monotonic() - t0 < 5
    assert last_log(project)["status"] == "cancelled"


def test_a_job_deaf_inside_a_call_is_stopped_after_the_grace_and_leaves_no_part(project):
    st = jobs.submit(project, "test.steps", {"n": 1, "dt": 60}, "cli")
    until(lambda: list((project.work_dir / "artifacts").glob(".steps1.*.part.txt")))
    t0 = time.monotonic()
    jobs.cancel(project, st.id)
    st = jobs.wait(project, st.id, JOB_S)
    assert (st.status, st.message) == ("cancelled", "stopped inside a call")
    assert time.monotonic() - t0 < 5
    entry = last_log(project)
    assert (entry["op"], entry["status"], entry["error"]) == ("test.steps", "cancelled", "stopped inside a call")
    assert list((project.work_dir / "artifacts").iterdir()) == []
    until(lambda: gone(st.pid))


def test_a_part_a_deaf_job_cannot_remove_is_left_to_its_journal_and_the_job_ends_at_the_grace(project):
    st = jobs.submit(project, "test.steps", {"n": 1, "dt": 20, "pinned": True}, "cli")
    parts = lambda: list((project.work_dir / "artifacts").glob(".steps1.*.part.txt"))  # noqa: E731
    until(parts)
    t0 = time.monotonic()
    jobs.cancel(project, st.id)
    st = jobs.wait(project, st.id, JOB_S)
    assert (st.status, st.message) == ("cancelled", "stopped inside a call")
    assert time.monotonic() - t0 < 5
    until(lambda: gone(st.pid))
    assert [e["status"] for e in dispatch.log_entries(project)] == ["queued", "cancelled"]
    # Left to its journal: the reaper's open of the project removes it.
    until(lambda: parts() == [] and list(project.work_dir.glob(".project.toml.*.scratch")) == [], 5)


def test_a_job_stopped_inside_a_commit_leaves_the_files_as_the_commit_found_them(project):
    out = project.work_dir / "artifacts/steps1.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text("old")
    st = jobs.submit(project, "test.held", {"n": 1, "overwrite": True}, "cli")
    until(lambda: out.read_text() == "new")
    jobs.cancel(project, st.id)
    st = jobs.wait(project, st.id, JOB_S)
    assert (st.status, st.message) == ("cancelled", "stopped inside a call")
    # With no open of the project by anyone.
    until(lambda: out.read_text() == "old", 5)
    until(lambda: not [f for f in project.path.parent.glob(".*") if f.suffix in (".held", ".kept")], 5)


def test_a_tidy_that_fails_after_a_stopped_job_leaves_the_jobs_end_and_raises_nothing(project, monkeypatch):
    opened = []

    def broken(path):
        opened.append(path)
        raise TomoPalError("the record is unreadable")

    monkeypatch.setattr(jobs, "Project", broken)
    st = jobs.submit(project, "test.steps", {"n": 1, "dt": 60}, "cli")
    until(lambda: list((project.work_dir / "artifacts").glob(".steps1.*.part.txt")))
    jobs.cancel(project, st.id)
    jobs.wait(project, st.id, JOB_S)
    until(lambda: opened)
    st = jobs.get(project, st.id)
    assert (st.status, st.message, st.error) == ("cancelled", "stopped inside a call", None)
    # In the reaper's thread nothing is raised: as it runs here.

    class Ended:
        def wait(self):
            return 143

    jobs._reap(Ended(), project.path)
    assert opened == [project.path] * 2


def test_a_jobs_reaper_ends_with_the_test_that_started_it(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={tmp_path / 'run'}",
         str(Path(__file__).with_name("late_reaper.py"))],
        capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"},
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_cancel_refuses_a_pid_that_is_not_the_jobs(project, sleeper):
    st = jobs.submit(project, "test.steps", {"n": 1, "dt": 60}, "cli")
    until(lambda: jobs.get(project, st.id).status == "running")
    real = jobs.get(project, st.id)
    d = jobs.jobs_dir(project) / st.id
    # The sleeper's pid, as a reused pid would be: the job's process is gone.
    # Queued, a cancel that took it for the job's would terminate it.
    jobs._write(d, real.model_copy(update={"pid": sleeper.pid, "status": "queued"}))
    with pytest.raises(Refused, match=f"job {st.id} is failed"):
        jobs.cancel(project, st.id)
    assert sleeper.poll() is None
    jobs._write(d, real)
    jobs.cancel(project, st.id)
    assert jobs.wait(project, st.id, JOB_S).status == "cancelled"


def test_a_job_cancelled_before_its_process_runs_it_is_cancelled(project, monkeypatch):
    # A job process that has not reached `jobs.run`, where it hears SIGTERM.
    monkeypatch.setattr(jobs, "COMMAND", [sys.executable, "-c", "import time; time.sleep(60)"])
    st = jobs.submit(project, "test.steps", {"n": 1}, "cli")
    assert jobs.cancel(project, st.id).cancel_sent is not None
    st = jobs.wait(project, st.id, JOB_S)
    assert (st.status, st.message, st.error) == ("cancelled", "stopped before it ran", None)


def test_a_cancel_while_the_job_process_starts_waits_for_its_pid(project, monkeypatch):
    popen, starting, cancelled = subprocess.Popen, threading.Event(), []

    def slow_popen(*a, **kw):
        starting.set()
        time.sleep(0.5)
        return popen(*a, **kw)

    def cancel():
        starting.wait(10)
        jid = next(j.name for j in jobs.jobs_dir(project).iterdir() if j.is_dir())
        cancelled.append(jobs.cancel(project, jid))

    monkeypatch.setattr(jobs.subprocess, "Popen", slow_popen)
    t = threading.Thread(target=cancel)
    t.start()
    st = jobs.submit(project, "test.steps", {"n": 1, "dt": 60}, "cli")
    t.join(10)
    assert cancelled[0].pid == st.pid and cancelled[0].cancel_sent is not None
    assert jobs.wait(project, st.id, JOB_S).status == "cancelled"


def idle(project, monkeypatch, params, op="test.steps"):
    """The directory of a queued job of `op` whose process ran nothing, for
    `jobs.run` to run here."""
    with monkeypatch.context() as m:
        m.setattr(jobs, "COMMAND", [sys.executable, "-c", "pass"])
        st = jobs.submit(project, op, params, "cli")
    until(lambda: gone(st.pid))
    monkeypatch.setattr(jobs.signal, "signal", lambda *a: None)
    return jobs.jobs_dir(project) / st.id


def test_a_failed_read_of_its_state_does_not_lose_a_jobs_result(project, monkeypatch):
    d = idle(project, monkeypatch, {"n": 3, "dt": 0.2})
    state, polls = jobs._state, []

    def stale(d):
        # The job's first read is its params; the rest ask for a cancel.
        polls.append(d)
        if len(polls) > 1:
            raise OSError(116, "Stale file handle")
        return state(d)

    monkeypatch.setattr(jobs, "_state", stale)
    assert jobs.run(d) == 0
    assert len(polls) > 2
    st = jobs._read(d)
    assert (st.status, st.result["n"], st.finished is not None) == ("done", 3, True)


def test_a_failed_write_of_its_progress_fails_no_job_but_one_of_its_end_does(project, monkeypatch, capsys):
    d = idle(project, monkeypatch, {"n": 3, "dt": 0.0})
    update, ends = jobs._update, True

    def full(d, **fields):
        if "status" not in fields and "progress" in fields or not ends:
            raise OSError(28, "No space left on device")
        return update(d, **fields)

    monkeypatch.setattr(jobs, "_update", full)
    assert jobs.run(d) == 0
    st = jobs._read(d)
    assert (st.status, st.result["n"], st.progress) == ("done", 3, 1.0)
    assert capsys.readouterr().out.count("progress not recorded (OSError: [Errno 28] No space left on device)") == 1
    # The end that cannot be written is the job process's failure, not its silence.
    d = idle(project, monkeypatch, {"n": 2, "dt": 0.0})
    monkeypatch.setattr(jobs, "_update", full)
    ends = False
    with pytest.raises(OSError, match="No space left"):
        jobs.run(d)
    assert jobs._read(d).status == "running"


def test_a_submit_that_fails_after_starting_the_process_leaves_none_running(project, monkeypatch):
    popen, write, started, writes = subprocess.Popen, jobs._write, [], []

    def spy(*a, **kw):
        started.append(popen(*a, **kw))
        return started[-1]

    def full(d, st):
        # The queued state goes down; the pid's write finds the disk full.
        writes.append(st)
        if len(writes) == 2:
            raise OSError(28, "No space left on device")
        write(d, st)

    monkeypatch.setattr(jobs.subprocess, "Popen", spy)
    monkeypatch.setattr(jobs, "_write", full)
    with pytest.raises(OSError, match="No space left"):
        jobs.submit(project, "test.steps", {"n": 1, "dt": 60}, "cli")
    assert started[0].wait(10) != 0
    (st,) = jobs.list_(project)
    assert (st.status, st.pid) == ("failed", None)
    assert not list((project.work_dir / "artifacts").glob(".steps1.*"))
    # Its output is free again.
    again = jobs.submit(project, "test.steps", {"n": 1}, "cli")
    assert jobs.wait(project, again.id, JOB_S).status == "done"


def test_a_job_starts_under_its_own_pid_unless_it_was_ended_meanwhile(project, monkeypatch):
    # As its submitter left it, killed before it wrote the pid.
    d = idle(project, monkeypatch, {"n": 1})
    queued = jobs._read(d).model_copy(update={"pid": None})
    jobs._write(d, queued)
    assert jobs.run(d) == 0
    st = jobs._read(d)
    assert (st.status, st.pid) == ("done", os.getpid())
    # Taken for dead before it started, it runs nothing: the end stands.
    out = Path(st.params["out"])
    out.unlink()
    jobs._write(d, queued)
    ended = jobs.get(project, d.name)
    assert ended.status == "failed"
    assert jobs.run(d) == 1
    assert jobs._read(d) == ended and not out.exists()


def test_a_job_whose_submitter_died_before_starting_it_is_failed(project):
    st = jobs.wait(project, jobs.submit(project, "test.steps", {"n": 1}, "cli").id, JOB_S)
    jobs._write(jobs.jobs_dir(project) / st.id, st.model_copy(update={"status": "queued", "pid": None}))
    with pytest.raises(Refused, match=f"job {st.id} is failed"):
        jobs.cancel(project, st.id)
    st = jobs.get(project, st.id)
    assert (st.status, st.error) == ("failed", "the submitting process ended before starting the job")


def test_a_job_process_that_dies_is_marked_failed(project):
    st = jobs.submit(project, "test.steps", {"n": 1, "dt": 60}, "cli")
    until(lambda: jobs.get(project, st.id).status == "running")
    psutil.Process(st.pid).kill()
    st = jobs.wait(project, st.id, JOB_S)
    assert st.status == "failed" and st.error.startswith("the job process ended without a result")


@pytest.mark.parametrize("unread", [
    "exec'ing",  # its /proc cmdline reads empty until exec sets up its argv
    "another user's",  # hidepid=1, or Windows
    pytest.param("hidden", marks=pytest.mark.skipif(os.name != "posix", reason="Linux's hidepid=2")),
])
def test_a_job_whose_process_cannot_be_read_is_ended_only_once_it_falls_silent(project, sleeper, monkeypatch, unread):
    st = jobs.wait(project, jobs.submit(project, "test.steps", {"n": 1}, "cli").id, JOB_S)
    d = jobs.jobs_dir(project) / st.id
    at = lambda ago: datetime.fromtimestamp(time.time() - ago).astimezone().isoformat(timespec="seconds")  # noqa: E731
    # The sleeper stands for the job's process, which is there.
    queued = st.model_copy(update={"status": "queued", "pid": sleeper.pid, "beat": at(0), "finished": None})
    real = psutil.Process

    class Unread(real):
        def cmdline(self):
            if self.pid != sleeper.pid:
                return super().cmdline()
            if unread == "exec'ing":
                return []
            raise psutil.AccessDenied(self.pid)

    def hidden(pid=None):
        if pid == sleeper.pid:
            raise psutil.NoSuchProcess(pid)
        return real(pid)

    monkeypatch.setattr(psutil, "Process", hidden if unread == "hidden" else Unread)
    jobs._write(d, queued)
    assert jobs.get(project, st.id).status == "queued"
    # Not shown to be the job's: a cancel leaves the process to hear it once it runs.
    assert jobs.cancel(project, st.id).cancel_sent is not None
    assert sleeper.poll() is None
    jobs._write(d, queued.model_copy(update={"status": "running", "beat": at(jobs.SILENT_S - 60)}))
    assert jobs.get(project, st.id).status == "running"
    jobs._write(d, queued.model_copy(update={"status": "running", "beat": at(jobs.SILENT_S + 60)}))
    st = jobs.get(project, st.id)
    assert st.status == "failed" and re.match(rf"no sign of the job from host {re.escape(jobs.HOST)} for \d+ s", st.error)
    assert sleeper.poll() is None


def test_a_cancel_the_job_process_may_not_receive_waits_for_it_to_run(project, monkeypatch):
    monkeypatch.setattr(jobs, "COMMAND", [sys.executable, "-c", "import time; time.sleep(60)"])
    st = jobs.submit(project, "test.steps", {"n": 1}, "cli")

    def denied(self):
        raise psutil.AccessDenied(self.pid)

    with monkeypatch.context() as m:
        m.setattr(psutil.Process, "terminate", denied)
        assert jobs.cancel(project, st.id).cancel_sent is not None
    assert jobs.get(project, st.id).status == "queued"
    psutil.Process(st.pid).kill()
    st = jobs.wait(project, st.id, JOB_S)
    assert (st.status, st.message) == ("cancelled", "stopped before it ran")


def test_a_job_of_another_host_is_left_to_that_host(project, sleeper):
    st = jobs.wait(project, jobs.submit(project, "test.steps", {"n": 1}, "cli").id, JOB_S)
    # Queued there for its GPUs 2 and 3, under a pid that here is the sleeper's.
    there = st.model_copy(update={"status": "queued", "host": "elsewhere", "pid": sleeper.pid, "pool": [2, 3]})
    jobs._write(jobs.jobs_dir(project) / st.id, there)
    assert jobs.get(project, st.id).status == "queued"
    assert jobs.cancel(project, st.id).cancel_sent is not None
    assert sleeper.poll() is None
    # Nor does it wait for this host's GPUs of those numbers.
    assert jobs._waiting(project, st.model_copy(update={"id": "another"}), {2, 3}) == []


def test_a_job_ended_by_another_host_while_it_ran_stops_and_stays_ended(project, monkeypatch):
    st = jobs.submit(project, "test.steps", {"n": 100, "dt": 0.05}, "cli")
    d = jobs.jobs_dir(project) / st.id
    until(lambda: jobs.get(project, st.id).progress > 0)
    # It stalled, as another host sees it.
    monkeypatch.setattr(jobs, "HOST", "another")
    with jobs._lock(d):
        long_ago = datetime.fromtimestamp(time.time() - jobs.SILENT_S - 60).astimezone().isoformat(timespec="seconds")
        jobs._write(d, jobs._read(d).model_copy(update={"beat": long_ago}))
        ended = jobs._settle(d, jobs._read(d))
    assert ended.status == "failed" and "no sign of the job" in ended.error
    until(lambda: gone(st.pid))
    assert jobs.get(project, st.id) == ended
    assert not (project.work_dir / "artifacts/steps100.txt").exists()
    assert "was ended as failed" in (d / "out.log").read_text()


def test_a_job_ended_by_another_after_its_last_progress_puts_no_file(project, monkeypatch):
    d = idle(project, monkeypatch, {"n": 1})
    out = Path(jobs._read(d).params["out"])
    update = jobs._update

    def ended_after_the_last(d, **fields):
        st = update(d, **fields)
        if fields.get("message") == "step 1":
            with jobs._lock(d):
                jobs._write(d, st.model_copy(update={"status": "failed", "error": "no sign of the job", "finished": jobs._now()}))
        return st

    monkeypatch.setattr(jobs, "_update", ended_after_the_last)
    assert jobs.run(d) == 1
    st = jobs._read(d)
    assert (st.status, st.error) == ("failed", "no sign of the job")
    assert not out.exists() and not list(out.parent.glob(".*part*"))
    # The gate was this job's: the process puts files again.
    with artifacts.written(out) as part:
        part.write_text("another's")
    assert out.read_text() == "another's"


def test_a_short_call_claims_its_files_while_it_runs_and_holds_no_submit_back(project, monkeypatch):
    go, started = threading.Event(), threading.Event()

    def fn(ctx, p):
        """Write `out` once let go."""
        started.set()
        assert go.wait(20)
        return Result(artifacts=[p.out])

    o = build("test.write", cost="interactive", params=jobops.StepsParams, result=Result, fn=fn,
              default_out=lambda p, _: {"out": "artifacts/w.txt"})
    monkeypatch.setitem(REGISTRY, o.name, o)
    out = str(project.work_dir / "artifacts/w.txt")
    call = lambda **params: dispatch.run("test.write", params, project=project, caller="cli")  # noqa: E731
    ended = []
    src = str(project.work_dir / "b.txt")
    Path(src).write_text("")
    first = threading.Thread(target=lambda: ended.append(call(src=src)))
    first.start()
    try:
        assert started.wait(20)
        # A submit on other files does not wait for the call to end,
        other = []
        t = threading.Thread(target=lambda: other.append(jobs.submit(project, "test.steps", {"n": 1}, "cli")))
        t.start()
        t.join(10)
        assert other and jobs.wait(project, other[0].id, JOB_S).status == "done"
        # nor another short call; one on its file is refused, a job or not.
        started.clear()
        second = threading.Thread(target=lambda: ended.append(call(out="artifacts/w2.txt")))
        second.start()
        assert started.wait(10)
        why = rf"a call of test.write \(cli\) is writing {re.escape(out)}"
        with pytest.raises(Refused, match=why):
            jobs.submit(project, "test.steps", {"n": 1, "out": out}, "cli")
        with pytest.raises(Refused, match=why):
            call()
        with pytest.raises(Refused, match=rf"a call of test.write \(cli\) is reading {re.escape(src)}"):
            jobs.submit(project, "test.steps", {"n": 2, "out": src, "overwrite": True}, "cli")
    finally:
        go.set()
        first.join(20)
    second.join(20)
    assert len(ended) == 2 and not list((jobs.jobs_dir(project) / "claims").iterdir())
    # A call that died left its claim: it is unlocked, and holds nothing.
    (jobs.jobs_dir(project) / "claims/1-dead.json").write_text(json.dumps({"what": "x", "reads": [], "writes": [out]}))
    assert jobs.wait(project, jobs.submit(project, "test.steps", {"n": 1, "out": out}, "cli").id, JOB_S).status == "done"
    assert not list((jobs.jobs_dir(project) / "claims").iterdir())


def test_a_short_call_whose_claim_another_holds_open_as_it_ends_succeeds(project, monkeypatch):
    def fn(ctx, p):
        """Write nothing."""
        return Result(artifacts=[p.out])

    o = build("test.write", cost="interactive", params=jobops.StepsParams, result=Result, fn=fn,
              default_out=lambda p, _: {"out": "artifacts/w.txt"})
    monkeypatch.setitem(REGISTRY, o.name, o)
    claims, unlink = jobs.jobs_dir(project) / "claims", Path.unlink

    def in_use(path, missing_ok=False):
        # Windows, while another process checking the claims has it open.
        if path.parent == claims:
            raise PermissionError(13, "The process cannot access the file", str(path))
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", in_use)
        dispatch.run("test.write", {}, project=project, caller="cli")
        assert last_log(project)["status"] == "ok"
        # A claim left is a dead call's, unlocked, and the next check passes it.
        jobs.refuse_busy(project, set(), {str(project.work_dir / "artifacts/w.txt")})
    assert len(list(claims.iterdir())) == 1
    jobs.refuse_busy(project, set(), set())
    assert list(claims.iterdir()) == []


def test_a_job_of_a_host_gone_silent_is_ended_and_frees_its_output(project, sleeper):
    st = jobs.wait(project, jobs.submit(project, "test.steps", {"n": 1}, "cli").id, JOB_S)
    d = jobs.jobs_dir(project) / st.id
    at = lambda ago: datetime.fromtimestamp(time.time() - ago).astimezone().isoformat(timespec="seconds")  # noqa: E731
    there = st.model_copy(update={"status": "running", "host": "elsewhere", "pid": sleeper.pid})
    jobs._write(d, there.model_copy(update={"beat": at(jobs.SILENT_S - 60)}))
    assert jobs.get(project, st.id).status == "running"
    with pytest.raises(Refused, match=f"job {st.id} is writing"):
        jobs.submit(project, "test.steps", {"n": 1, "overwrite": True}, "cli")
    # A job of a version that gave no sign of life is not judged by one.
    jobs._write(d, there.model_copy(update={"beat": None}))
    assert jobs.get(project, st.id).status == "running"
    jobs._write(d, there.model_copy(update={"beat": at(jobs.SILENT_S + 60)}))
    st = jobs.get(project, st.id)
    assert st.status == "failed" and re.match(r"no sign of the job from host elsewhere for \d+ s", st.error)
    assert sleeper.poll() is None
    again = jobs.submit(project, "test.steps", {"n": 1, "overwrite": True}, "cli")
    assert jobs.wait(project, again.id, JOB_S).status == "done"


def test_a_running_job_renews_its_sign_of_life(project, monkeypatch):
    d = idle(project, monkeypatch, {"n": 3, "dt": 0.3})
    assert jobs._read(d).beat is not None
    monkeypatch.setattr(jobs, "BEAT_S", 0.0)
    beats, now = [], iter(f"2030-01-01T00:00:{i:02d}+00:00" for i in range(60))
    monkeypatch.setattr(jobs, "_now", lambda: next(now))
    monkeypatch.setattr(jobs, "_beat", lambda d, beat=jobs._beat: (beat(d), beats.append(jobs._read(d).beat)))
    assert jobs.run(d) == 0
    assert len(beats) > 1 and beats == sorted(set(beats))


@pytest.mark.gpu
@pytest.mark.gpus(2)
def test_a_gpu_job_takes_a_free_gpu_of_its_pool(project):
    a, b = sorted(shown_cards()[:2])
    project.commit(lambda f: setattr(f.gpu, "cards", [a, b]))
    with dispatch.gpu_lock([a], 0):
        st = jobs.submit(project, "test.gpu_steps", {"n": 1}, "cli", gpus=[a, b])
        assert (st.pool, st.gpus) == ([a, b], [])
        st = jobs.wait(project, st.id, JOB_S)
        assert (st.gpus, st.result["gpus"]) == ([b], [b])


def test_a_gpu_jobs_pool_is_the_projects_gpus_this_process_may_take(project, masked, monkeypatch):
    monkeypatch.setattr(jobs, "COMMAND", [sys.executable, "-c", "pass"])
    monkeypatch.setattr(dispatch._core, "cuda_devices", lambda: [0, 1])
    dispatch.process_gpus.cache_clear()
    # Of a project naming none, every card CUDA shows.
    assert jobs.submit(project, "test.gpu_steps", {"n": 1}, "cli").pool == [0, 2]
    # Of those it names, the ones CUDA shows; one it hides is refused before the job is made.
    project.commit(lambda f: setattr(f.gpu, "cards", [1, 2]))
    assert jobs.submit(project, "test.gpu_steps", {"n": 2}, "cli").pool == [2]
    assert jobs.submit(project, "test.gpu_steps", {"n": 3}, "cli", gpus=[2]).pool == [2]
    with pytest.raises(Refused, match="GPU 1 is hidden from this process"):
        jobs.submit(project, "test.gpu_steps", {"n": 4}, "cli", gpus=[2, 1])
    with pytest.raises(Refused, match=r"runs on the project's GPUs \[1, 2\]; GPU 0 is not one"):
        jobs.submit(project, "test.gpu_steps", {"n": 4}, "cli", gpus=[0])
    project.commit(lambda f: setattr(f.gpu, "cards", [1]))
    said = r"runs on a GPU; this process's CUDA runs on GPUs 2, 0, none of the project's GPUs \[1\]"
    with pytest.raises(Refused, match=said):
        jobs.submit(project, "test.gpu_steps", {"n": 4}, "cli")
    assert len(jobs.list_(project)) == 3


def test_run_submits_a_gpu_job_for_the_cards_gpu_or_the_shell_names(project, masked, monkeypatch, capsys):
    seen = []

    def submit(project, name, params, caller, gpus=None):
        seen.append(gpus)
        raise Refused("not started")

    monkeypatch.setattr(jobs, "submit", submit)
    monkeypatch.setenv(launch.ENV, "0")
    run = ["run", "--project", str(project.path)]
    assert cli_main([*run, "--gpu", "2", "test.gpu_steps"]) == 2
    assert cli_main([*run, "--gpu", "1,2", "test.gpu_steps"]) == 2
    # Else the cards that are the shell's devices; with none named, the project's.
    monkeypatch.setenv(launch.ENV, "1,0")
    assert cli_main([*run, "test.gpu_steps"]) == 2
    monkeypatch.setenv(launch.ENV, "")
    assert cli_main([*run, "test.gpu_steps"]) == 2
    assert seen == [[2], [1, 2], [0, 2], None]
    monkeypatch.setenv(launch.ENV, "1,5")
    assert cli_main([*run, "test.gpu_steps"]) == 2 and len(seen) == 4
    assert "TOMOXIDE_CUDA_DEVICES=1,5: CUDA shows this process no device 5" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli_main([*run, "--gpu", "1;2", "test.gpu_steps"])
    assert "'1;2' is not GPU numbers separated by commas" in capsys.readouterr().err
    assert cli_main([*run, "--gpu", "2", "test.steps"]) == 2 and len(seen) == 4
    assert "--gpu: test.steps is no job op on a GPU" in capsys.readouterr().err


@pytest.mark.parametrize(
    "free, most, waiting, takes",
    [
        (1, 8, [], 1),
        (3, 8, [], 3),
        (3, 1, [], 1),
        (3, 2, [], 2),  # no more than it can use
        (1, 8, [8, 8], 1),
        (2, 8, [8], 1),
        (4, 8, [8], 2),
        (3, 8, [8], 2),  # the starter's the one left over
        (5, 8, [8, 8], 2),
        (3, 8, [1], 2),  # one left for the job that uses one
        (2, 8, [1, 1, 1], 1),
        (4, 8, [8, 1], 2),
        (4, 8, [2, 1], 2),
        (5, 8, [2], 3),  # what a waiting job cannot use is the starter's
        (3, 2, [8], 2),
    ],
)
def test_a_starting_job_shares_the_free_gpus_with_the_jobs_waiting(free, most, waiting, takes):
    assert jobs.share(free, most, waiting) == takes


@pytest.fixture
def four(monkeypatch, project):
    """A machine of four cards whose CUDA shows this process cards 3, 1, 2
    as its devices 0, 1, 2, and hides card 0: the project's GPUs, naming
    none, are 1-3. A job's hand-over to its GPUs, stood in for, records the
    TOMOXIDE_CUDA_DEVICES it is given and which of them were held then, and
    ends the job process as the exec would."""
    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: True)
    monkeypatch.setattr(gpus, "cards", lambda: ["0000:01:00", "0000:21:00", "0000:41:00", "0000:61:00"])
    monkeypatch.setattr(gpus, "devices", lambda: ["0000:61:00", "0000:21:00", "0000:41:00"])
    monkeypatch.setattr(dispatch._core, "cuda_devices", lambda: [0, 1, 2])
    dispatch.process_gpus.cache_clear()
    seen = []

    def replace(argv, env):
        seen.append((env[launch.ENV], [dispatch.gpu_busy(n) for n in (1, 2, 3)]))
        raise SystemExit(0)

    monkeypatch.setattr(jobs.launch, "replace", replace)
    yield seen
    dispatch.process_gpus.cache_clear()


def waiter(project, monkeypatch, op):
    """A job of `op` waiting for its GPUs: its process lives, and never starts."""
    with monkeypatch.context() as m:
        m.setattr(jobs, "COMMAND", jobops.SLEEP)
        st = jobs.submit(project, op, {"n": 1, "out": f"artifacts/{op}.{len(jobs.list_(project))}.txt"}, "cli")
    return st


@pytest.fixture
def waiters():
    """`waiter`'s jobs, their processes killed at teardown."""
    started = []
    yield started
    for st in started:
        with suppress(psutil.NoSuchProcess):
            psutil.Process(st.pid).kill()


@pytest.mark.parametrize(
    "op, used, waiting, takes, devices",
    [
        ("test.wide_steps", 8, [], [1, 2, 3], "1,2,0"),
        ("test.wide_steps", 2, [], [1, 2], "1,2"),
        ("test.gpu_steps", 8, [], [1], "1"),
        ("test.wide_steps", 8, ["test.wide_steps"], [1, 2], "1,2"),
        ("test.wide_steps", 8, ["test.gpu_steps"], [1, 2], "1,2"),
        ("test.wide_steps", 8, ["test.wide_steps", "test.wide_steps"], [1], "1"),
    ],
)
def test_a_gpu_job_takes_its_share_and_hands_them_over_held(project, four, monkeypatch, waiters, op, used, waiting, takes, devices):
    for w in waiting:
        waiters.append(waiter(project, monkeypatch, w))
    d = idle(project, monkeypatch, {"n": 1, "gpus_used": used}, op)
    with pytest.raises(SystemExit):
        jobs.run(d)
    assert four == [(devices, [n in takes for n in (1, 2, 3)])]
    assert jobs._read(d).gpus == takes
    assert not any(dispatch.gpu_busy(n) for n in (1, 2, 3))


def test_a_gpu_job_takes_only_the_gpus_free_now(project, four, monkeypatch):
    d = idle(project, monkeypatch, {"n": 1}, "test.wide_steps")
    with dispatch.gpu_lock([1], 0), pytest.raises(SystemExit):
        jobs.run(d)
    assert four == [("2,0", [True, True, True])]
    assert jobs._read(d).gpus == [2, 3]


def test_a_gpu_job_waits_for_a_free_gpu_and_holds_none_when_cancelled_there(project, four, monkeypatch):
    d = idle(project, monkeypatch, {"n": 1}, "test.wide_steps")
    ended = []
    with dispatch.gpu_lock([1], 0), dispatch.gpu_lock([2], 0), dispatch.gpu_lock([3], 0):
        t = threading.Thread(target=lambda: ended.append(jobs.run(d)))
        t.start()
        until(lambda: jobs._read(d).message == "waiting for one of GPUs 1, 2, 3")
        # As `cancel` asks a running job; its pid here is no job process's.
        jobs._update(d, cancel_sent=jobs._now())
        t.join(20)
    st = jobs._read(d)
    assert (ended, st.status, st.gpus, four) == ([128 + signal.SIGTERM], "cancelled", [], [])
    assert last_log(project)["status"] == "cancelled"


def test_a_gpu_job_that_fails_taking_its_gpus_lets_every_one_go(project, four, monkeypatch):
    d = idle(project, monkeypatch, {"n": 1}, "test.wide_steps")
    device = gpus.device

    def hidden(n):
        if n == 2:
            raise Refused("GPU 2 is hidden from this process")
        return device(n)

    monkeypatch.setattr(gpus, "device", hidden)
    assert jobs.run(d) == 1
    st = jobs._read(d)
    assert (st.status, st.error, st.gpus, four) == ("failed", "GPU 2 is hidden from this process", [], [])
    assert not any(dispatch.gpu_busy(n) for n in (1, 2, 3))
    assert last_log(project)["status"] == "refused"


def test_a_state_0_2_wrote_holds_its_one_gpu(project):
    at = {"id": "j", "project": str(project.path), "op": "recon.run", "params": {}, "caller": "cli", "created": ""}
    for gpu, held in ((2, [2]), (None, [])):
        st = jobs.JobState.model_validate_json(json.dumps({**at, "gpu": gpu}))
        assert (st.gpus, st.pool) == (held, [])
        assert "gpu" not in st.model_dump()


def test_a_process_is_replaced_by_its_argv_whole(monkeypatch, tmp_path):
    # Windows's own exec joins the arguments unquoted, splitting a path at a
    # space; the exec stood in for here is POSIX's.
    monkeypatch.setattr(launch.os, "execve", lambda exe, argv, env: sys.exit(subprocess.call(argv, env=env)))
    monkeypatch.setattr(launch.subprocess, "call", subprocess.call)  # Windows's, which waits
    out = tmp_path / "a b" / "said.txt"
    out.parent.mkdir()
    write = "import sys; open(sys.argv[1], 'w', encoding='utf-8').write(sys.argv[2])"
    with pytest.raises(SystemExit) as end:
        launch.replace([sys.executable, "-c", write, str(out), "two words"], dict(os.environ))
    assert end.value.code == 0 and out.read_text(encoding="utf-8") == "two words"


def test_a_machine_without_nvidias_driver_starts_on_the_cpu(project, monkeypatch):
    def unloaded():
        raise TomoPalError("libnvidia-ml.so.1 does not load")

    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: True)
    monkeypatch.setattr(dispatch._core, "cuda_devices", lambda: [])
    monkeypatch.setattr(gpus, "cards", unloaded)
    monkeypatch.setattr(gpus, "devices", lambda: [])
    monkeypatch.setattr(launch.os, "execve", lambda *a: pytest.fail("re-executed"))
    dispatch.process_gpus.cache_clear()
    try:
        assert launch.existing(project.path).path == project.path
        with pytest.raises(Refused, match="test.gpu_steps runs on a GPU; CUDA shows this process no GPU"):
            jobs.submit(project, "test.gpu_steps", {"n": 1, "overwrite": True}, "cli")
        with pytest.raises(Refused, match="CUDA shows this process no GPU"):
            jobs.submit(project, "test.gpu_steps", {"n": 1, "overwrite": True}, "cli", gpus=[0])
    finally:
        dispatch.process_gpus.cache_clear()


@pytest.mark.gpu
def test_a_gpu_job_waits_for_its_busy_gpu_and_holds_it_to_its_end(project):
    project.commit(lambda f: setattr(f.gpu, "cards", [GPU]))
    with dispatch.gpu_lock([GPU], 0):
        st = jobs.submit(project, "test.gpu_steps", {"n": 40, "dt": 0.1}, "cli")
        until(lambda: jobs.get(project, st.id).message == f"waiting for GPU {GPU}")
        time.sleep(0.5)
        assert (jobs.get(project, st.id).status, jobs.get(project, st.id).gpus) == ("running", [])
    # Taken, then held by the process it handed over to.
    until(lambda: jobs.get(project, st.id).message == "step 1", JOB_S)
    assert jobs.get(project, st.id).gpus == [GPU] and dispatch.gpu_busy(GPU)
    st = jobs.wait(project, st.id, JOB_S)
    assert (st.status, st.result["gpus"]) == ("done", [GPU])
    # Let go as its process ends, after its end is recorded: the kernel
    # drops a dead process's locks a moment after it is gone.
    until(lambda: not dispatch.gpu_busy(GPU), 5)
    ran = [e for e in dispatch.log_entries(project) if e["op"] == "test.gpu_steps"]
    assert [e["status"] for e in ran] == ["queued", "ok"]


@pytest.mark.gpu
def test_a_failing_gpu_job_lets_its_gpu_go(project):
    project.commit(lambda f: setattr(f.gpu, "cards", [GPU]))
    st = jobs.wait(project, jobs.submit(project, "test.gpu_steps", {"n": 3, "fail_at": 1}, "cli").id, JOB_S)
    assert (st.status, st.gpus, st.error) == ("failed", [GPU], "RuntimeError: failed at step 1")
    until(lambda: not dispatch.gpu_busy(GPU), 5)


@pytest.mark.gpu
def test_a_gpu_job_refuses_a_gpu_the_project_no_longer_names(project):
    project.commit(lambda f: setattr(f.gpu, "cards", [GPU]))
    st = jobs.submit(project, "test.gpu_steps", {"n": 1}, "cli")
    project.commit(lambda f: setattr(f.gpu, "cards", [GPU + 1]))
    st = jobs.wait(project, st.id, JOB_S)
    assert st.status == "failed" and f"runs on the project's GPUs [{GPU + 1}]; its job holds [{GPU}]" in st.error


def test_a_job_whose_state_is_unreadable_is_listed_failed_and_hides_no_other(project, monkeypatch):
    synced = []
    monkeypatch.setattr(jobs.os, "fsync", lambda fd: synced.append(fd))
    first = jobs.wait(project, jobs.submit(project, "test.steps", {"n": 1}, "cli").id, JOB_S)
    # Every state is on the disk before it takes the name.
    assert synced
    # As a power loss left it; and as another version wrote it.
    state = jobs.jobs_dir(project) / first.id / "state.json"
    state.write_text("")
    other = jobs.jobs_dir(project) / "20200101-000000-test.steps-0000"
    other.mkdir()
    (other / "state.json").write_text('{"id": 1}')
    second = jobs.wait(project, jobs.submit(project, "test.steps", {"n": 2}, "cli").id, JOB_S)
    listed = jobs.list_(project)
    assert sorted((s.id, s.op, s.status) for s in listed) == sorted(
        [(other.name, "test.steps", "failed"), (first.id, "test.steps", "failed"), (second.id, "test.steps", "done")]
    )
    assert str(state) in jobs.get(project, first.id).error and "unreadable" in jobs.get(project, first.id).error
    with pytest.raises(Refused, match=f"job {first.id} is failed"):
        jobs.cancel(project, first.id)
    assert state.read_text() == ""


def test_a_state_that_fails_to_be_read_is_raised_and_frees_no_file_of_a_running_job(project, monkeypatch):
    st = jobs.submit(project, "test.steps", {"n": 1, "dt": 60}, "cli")
    read, failing = jobs._read, [True]

    def stale(d):
        if failing and d.name == st.id:
            raise OSError(116, "Stale file handle", str(d / "state.json"))
        return read(d)

    monkeypatch.setattr(jobs, "_read", stale)
    for call in (
        lambda: jobs.get(project, st.id),
        lambda: jobs.list_(project),
        lambda: jobs.submit(project, "test.steps", {"n": 1, "overwrite": True}, "cli"),
    ):
        with pytest.raises(OSError, match="Stale file handle"):
            call()
    failing.clear()
    jobs.cancel(project, st.id)
    assert jobs.wait(project, st.id, JOB_S).status == "cancelled"
    assert len(jobs.list_(project)) == 1


def test_job_ids_do_not_leave_the_jobs_directory(project):
    with pytest.raises(Refused, match="no job ../work"):
        jobs.get(project, "../work")


def test_cli_runs_an_op_and_prints_its_result(project, tmp_path, capsys):
    from tomo_pal.cli import main

    params = tmp_path / "p.json"
    params.write_text('{"n": 2}')
    assert main(["run", "--project", str(project.path), "test.steps", str(params)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["n"], out["artifacts"]) == (2, [str(project.work_dir / "artifacts/steps2.txt")])
    assert main(["run", "--project", str(project.path), "test.steps", str(params)]) == 2
    assert "steps2.txt exists; pass overwrite" in capsys.readouterr().err
    # Params and a project file that do not validate are told as a refusal is, in one line.
    params.write_text('{"n": "x"}')
    assert main(["run", "--project", str(project.path), "test.steps", str(params)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("tomo-pal: n: Input should be a valid integer") and "validation error" not in err and "https://" not in err
    bad = tmp_path / "bad.toml"
    bad.write_text(project.path.read_text().replace('kind = "lamino"', 'kind = "nope"'))
    assert 'kind = "nope"' in bad.read_text()
    assert main(["run", "--project", str(bad), "test.steps", str(params)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("tomo-pal: geometry.kind: Input should be") and "ProjectFile" not in err and "https://" not in err
    # No project there is a refusal too.
    assert main(["run", "--project", str(tmp_path / "none/project.toml"), "test.steps", str(params)]) == 2
    assert capsys.readouterr().err == f"tomo-pal: no project file {tmp_path / 'none/project.toml'}\n"
    params.write_text('{"n": 2}')
    # What the op prints for a job's out.log stays off the result.
    params.write_text('{"n": 2, "say": "tomoxide 0.12.0", "overwrite": true}')
    assert main(["run", "--project", str(project.path), "test.steps", str(params)]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["n"] == 2 and "tomoxide 0.12.0" in err
    # Each a job the GUI lists; the refused one never started.
    assert [(s.caller, s.status) for s in jobs.list_(project)] == [("cli", "done")] * 2


def cli(project):
    return [sys.executable, str(Path(__file__).with_name("job_main.py")), "run", "--project", str(project.path)]


@pytest.mark.skipif(os.name != "posix", reason="SIGINT as a terminal's Ctrl-C")
def test_ctrl_c_cancels_the_job_the_cli_follows(project):
    p = subprocess.Popen([*cli(project), "test.steps", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    p.stdin.write('{"n": 2, "dt": 60}')
    p.stdin.close()
    line = p.stderr.readline()
    assert line.startswith("job "), line
    jid = line.split()[1]
    until(lambda: jobs.get(project, jid).status == "running")
    p.send_signal(signal.SIGINT)
    assert p.wait(30) == 1
    out, err = p.stdout.read(), p.stderr.read()
    assert out == "", err
    assert f"tomo-pal: job {jid} cancelled: stopped inside a call" in err
    assert jobs.get(project, jid).status == "cancelled"


@pytest.mark.skipif(os.name != "posix", reason="SIGINT as a terminal's Ctrl-C")
def test_ctrl_c_stops_a_call_of_the_cli_that_is_inside_native_code(project):
    # Half a minute in one call that handles no signal.
    p = subprocess.Popen([*cli(project), "test.busy", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    try:
        p.stdin.write('{"n": 300000000}')
        p.stdin.close()
        assert "busy" in p.stderr.readline()
        p.send_signal(signal.SIGINT)
        assert p.wait(10) == 128 + signal.SIGINT
    finally:
        p.kill()
    assert p.stdout.read() == "" and "tomo-pal: cancelled: stopped inside a call" in p.stderr.read()
    last = json.loads(dispatch.log_path(project).read_text().splitlines()[-1])
    assert (last["op"], last["status"], last["error"]) == ("test.busy", "cancelled", "stopped inside a call")


@pytest.mark.gpu
@pytest.mark.gpus(2)
def test_cli_runs_a_gpu_job_on_the_shells_gpu_else_the_picked_one(project):
    shown = shown_cards()
    pool = sorted(shown[:2])
    project.commit(lambda f: setattr(f.gpu, "cards", pool))
    env = {k: v for k, v in os.environ.items() if k != "TOMOXIDE_CUDA_DEVICES"}
    # The shell's names the pool's other card, whichever device CUDA makes it.
    for shell, gpu in [({}, pool[0]), ({"TOMOXIDE_CUDA_DEVICES": str(shown.index(pool[1]))}, pool[1])]:
        p = subprocess.run([*cli(project), "test.gpu_steps", "-"], input='{"n": 1, "overwrite": true}',
                           env={**env, **shell}, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        assert json.loads(p.stdout)["gpus"] == [gpu]
    p = subprocess.run([*cli(project), "test.gpu_steps", "-"], input='{"n": 1, "overwrite": true}',
                       env={**env, "TOMOXIDE_CUDA_DEVICES": "2"}, capture_output=True, text=True)
    # tomoxide would run a device there is none of on device 0.
    none = "TOMOXIDE_CUDA_DEVICES=2: CUDA shows this process no device 2"
    other = f"runs on the project's GPUs {pool}; GPU {shown[2]} is not one" if len(shown) > 2 else none
    assert p.returncode == 2 and other in p.stderr
