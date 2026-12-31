import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

# Before anything can start a thread: GPU ops take this process's one GPU.
os.environ.setdefault("TOMOXIDE_CUDA_DEVICES", "0")

from contextlib import contextmanager
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from tomo_pal import _core, dispatch, gpus, jobs, launch
from tomo_pal.ops import load_all
from tomo_pal.ops.registry import REGISTRY, Params, Result, build
from tomo_pal.project import Project

load_all()

# The card this process's CUDA runs on, which a mask can make any of the
# machine's: the one GPU a test's project, naming none, lets an op take.
GPU = next(iter(dispatch.process_gpus()), None)
# How long a test waits for a job to end: a CI runner takes several times a
# workstation's time, and a job that ends returns the wait at once.
JOB_S = 300


@cache
def visible_gpus() -> int:
    """CUDA devices a job process can be pinned to, counted in a child: this
    process's TOMOXIDE_CUDA_DEVICES narrows its own count to one."""
    env = {k: v for k, v in os.environ.items() if k != "TOMOXIDE_CUDA_DEVICES"}
    code = "from tomo_pal import _core; print(len(_core.cuda_devices()))"
    return int(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)


def shown_cards() -> list[int]:
    """The cards CUDA shows a job process, as `gpus` numbers them, in its
    device order: a mask can hide any of the machine's."""
    return [gpus.card(d) for d in range(len(gpus.devices()))]


def pytest_runtest_setup(item):
    if (m := item.get_closest_marker("gpus")) and visible_gpus() < m.args[0]:
        pytest.skip(f"runs on {m.args[0]} GPUs at once; {visible_gpus()} visible")


@pytest.fixture
def project(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    return Project.create(tmp_path / "work" / "project.toml", str(raw))


@pytest.fixture
def on_gpu():
    """The test's own GPU work, no op's, on this process's GPU."""
    with _core.Devices([0]):
        yield


@pytest.fixture
def masked(monkeypatch):
    """A core built with CUDA on a machine of three cards whose CUDA shows
    this process the last, then the first: its device 0 is card 2. Yields
    the devices of each `_core.Devices` block entered, as entered."""
    monkeypatch.setattr(dispatch._core, "cuda_enabled", lambda: True)
    monkeypatch.setattr(dispatch.gpus, "cards", lambda: ["0000:01:00", "0000:21:00", "0000:41:00"])
    monkeypatch.setattr(dispatch.gpus, "devices", lambda: ["0000:41:00", "0000:01:00"])
    monkeypatch.setattr(dispatch._core, "cuda_devices", lambda: [0])
    entered = []

    @contextmanager
    def devices(d):
        entered.append(list(d))
        yield

    monkeypatch.setattr(dispatch._core, "Devices", devices)
    dispatch.process_gpus.cache_clear()
    yield entered
    dispatch.process_gpus.cache_clear()


@pytest.fixture
def run_job():
    """Run a job op in-process as its job process will, a GPU op's holding
    this process's GPU, if CUDA shows it one."""

    def run(project, name, params, progress=None, cancel=None):
        at = {"project": project, "caller": "cli", "progress": progress, "cancel": cancel}
        if GPU is None or not REGISTRY[name].gpu:
            return dispatch.run_job(name, params, **at)
        # Checked once, as at a submit: the job runs on the params it records.
        params = dispatch.validate(REGISTRY[name], params, project).model_dump(mode="json")
        dispatch.prepare_job(name, params, **at)
        with dispatch.gpu_lock([GPU], None):
            return dispatch.run_job(name, params, gpus=[GPU], **at)

    return run


class Held(threading.Thread):
    """A call of interactive op test.hold in a thread: it reports "holding"
    at half done until `release` is set; what it raised in `raised`."""

    def __init__(self, project, caller):
        super().__init__()
        self.project, self.caller = project, caller
        self.release, self.raised = threading.Event(), None
        self.start()

    def run(self):
        try:
            dispatch.run("test.hold", {}, project=self.project, caller=self.caller)
        except BaseException as e:
            self.raised = e


def _hold(ctx, p):
    """Report half done until released."""
    while not threading.current_thread().release.wait(0.02):
        ctx.progress(0.5, "holding")
    return Result()


@pytest.fixture
def held(monkeypatch):
    """`Held`, with test.hold registered; each one released at teardown."""
    o = build("test.hold", cost="interactive", params=Params, result=Result, fn=_hold)
    monkeypatch.setitem(REGISTRY, o.name, o)
    started = []

    def start(project, caller):
        started.append(Held(project, caller))
        return started[-1]

    yield start
    for h in started:
        h.release.set()
        h.join(10)


@pytest.fixture(autouse=True)
def no_exec(monkeypatch):
    """A test that reaches launch.replace or handover unpatched fails: on
    POSIX they exec, which would start the test run over in its place; on
    Windows they start a process and end this one, which pytest's caller
    takes for its end, as a pass. launch's os and subprocess are its own
    here, so what a test sets on them, os.name too, is launch's alone."""
    replaced = lambda *a: pytest.fail("a test replaced the test process")
    ended = lambda *a: pytest.fail("a test ended the test process")
    monkeypatch.setattr(launch, "os", SimpleNamespace(**{**vars(os), "execve": replaced, "_exit": ended}))
    started = lambda *a, **kw: pytest.fail("a test started the process the test process ends for")
    monkeypatch.setattr(launch, "subprocess", SimpleNamespace(Popen=started, call=started))


@pytest.fixture(autouse=True)
def jobs_threads(monkeypatch):
    """Each thread jobs.py starts in a test ended with the test: a job's
    reaper runs on past its submit, and one that ran into the next test
    would call what that test patched."""
    started = []

    class Thread(threading.Thread):
        def start(self):
            super().start()
            started.append(self)

    monkeypatch.setattr(jobs, "threading", SimpleNamespace(**{**vars(threading), "Thread": Thread}))
    yield
    end = time.monotonic() + JOB_S
    for t in started:
        t.join(max(0.0, end - time.monotonic()))
    alive = [t.name for t in started if t.is_alive()]
    assert not alive, f"{', '.join(alive)} still run {JOB_S} s after the test"


@pytest.fixture(autouse=True)
def gpu_lock_dir(monkeypatch):
    # Not under tmp_path: macOS's is too long for a Unix socket's path.
    d = tempfile.mkdtemp(prefix="run-")
    monkeypatch.setenv("XDG_RUNTIME_DIR", d)
    monkeypatch.setenv("TOMO_PAL_GPU_LOCK_DIR", str(Path(d) / "gpu"))
    yield
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(autouse=True)
def shelf_dir(monkeypatch, tmp_path):
    """The curve shelf (`curve.shelf`) of each test its own, not the user's."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    return tmp_path / "share" / "tomo-pal" / "stage"


def band_at(z, depth_from, tilt_from, tilt_to, depth_to):
    """tomoxide's SampleBand::at restated, so a test does not check the
    binding against itself."""

    def row(v):
        r = (v - depth_from / 2) * math.cos(math.radians(tilt_from))
        return min(max(round(r / math.cos(math.radians(tilt_to)) + depth_to / 2), 0), depth_to - 1)

    return row(z[0]), row(z[1])


def phantom(path, theta, center, shape=(8, 128)):
    """A parallel-beam scan of gaussian blobs about axis column `center`,
    every row alike, its line integrals analytic so the axis is exact."""
    s = np.arange(shape[1])[None, :]
    th = np.deg2rad(np.asarray(theta, "f8"))[:, None]
    p = np.zeros((th.shape[0], shape[1]))
    for x, y, sigma, peak in ((-14.0, 6.0, 4.0, 0.05), (9.0, -11.0, 3.0, 0.07), (3.0, 17.0, 2.5, 0.04)):
        s0 = center + x * np.cos(th) - y * np.sin(th)
        p += peak * sigma * np.sqrt(2 * np.pi) * np.exp(-((s - s0) ** 2) / (2 * sigma**2))
    with h5py.File(path, "w") as f:
        f["exchange/data"] = np.repeat(np.rint(10000 * np.exp(-p)).astype("u2")[:, None, :], shape[0], axis=1)
        f["exchange/data_white"] = np.full((1, *shape), 10000, "u2")
        f["exchange/data_dark"] = np.zeros((1, *shape), "u2")
        f["exchange/theta"] = np.asarray(theta, "f4")
    return path


def pump(app, seconds, until=None):
    """Process events for `seconds`, or until `until()` holds; whether it did."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.02)
    return until is None
