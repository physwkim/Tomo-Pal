import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

# Before anything can start a thread: GPU ops run on this process's one GPU.
os.environ.setdefault("TOMOXIDE_CUDA_DEVICES", "0")

from functools import cache
from pathlib import Path

import h5py
import numpy as np
import pytest

from tomo_pal import dispatch
from tomo_pal.ops import load_all
from tomo_pal.ops.registry import REGISTRY, Params, Result, build
from tomo_pal.project import Project
from tomo_pal.project import _write as project_write

load_all()

# The card this process's CUDA runs on, which a mask can make any of the machine's.
GPU = dispatch.process_gpu()
_create = Project.create.__func__


def _on_this_gpu(cls, *a, **kw):
    """A test's project, with this process's card as its interactive GPU."""
    p = _create(cls, *a, **kw)
    if GPU:
        # Not a commit: the project is at revision 0, as one just created is.
        data = p.data.model_copy(deep=True)
        data.gpu.interactive = GPU
        project_write(p.path, data)
        p.reload()
    return p


Project.create = classmethod(_on_this_gpu)


@cache
def visible_gpus() -> int:
    """CUDA devices a job process can be pinned to, counted in a child: this
    process's TOMOXIDE_CUDA_DEVICES narrows its own count to one."""
    env = {k: v for k, v in os.environ.items() if k != "TOMOXIDE_CUDA_DEVICES"}
    code = "from tomo_pal import _core; print(len(_core.cuda_devices()))"
    return int(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)


def pytest_runtest_setup(item):
    if (m := item.get_closest_marker("gpus")) and visible_gpus() < m.args[0]:
        pytest.skip(f"runs on {m.args[0]} GPUs at once; {visible_gpus()} visible")


@pytest.fixture
def project(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    return Project.create(tmp_path / "work" / "project.toml", str(raw))


@pytest.fixture
def masked(monkeypatch):
    """A machine of three cards whose CUDA shows this process the last, then
    the first: its device 0 is card 2."""
    monkeypatch.setattr(dispatch.gpus, "cards", lambda: ["0000:01:00", "0000:21:00", "0000:41:00"])
    monkeypatch.setattr(dispatch.gpus, "devices", lambda: ["0000:41:00", "0000:01:00"])
    monkeypatch.setattr(dispatch._core, "cuda_devices", lambda: [0])
    dispatch.process_gpu.cache_clear()
    yield
    dispatch.process_gpu.cache_clear()


@pytest.fixture
def run_job():
    """Run a job op in-process as its job process will, with this process's
    GPU as the project's batch GPU."""

    def run(project, name, params, progress=None, cancel=None):
        if project.data.gpu.batch != [GPU]:
            project.commit(lambda f: setattr(f.gpu, "batch", [GPU]))
        return dispatch.run_job(name, params, project=project, caller="cli", progress=progress, cancel=cancel)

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


DATA = Path(os.environ.get("TOMO_PAL_DATA", "~/work/261003_Lamino_test")).expanduser()


def pytest_collection_modifyitems(items):
    if DATA.is_dir():
        return
    skip = pytest.mark.skip(reason=f"TOMO_PAL_DATA {DATA} is missing")
    for item in items:
        if "golden" in item.keywords:
            item.add_marker(skip)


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


@pytest.fixture(scope="session")
def golden_project(tmp_path_factory):
    """A project of two 261003 bin-2 scans: step1000 (a full turn closed at
    360 deg) and the fly half turn f180_N500."""
    p = Project.create(tmp_path_factory.mktemp("golden") / "project.toml", str(DATA))
    for tag, h5, kind in [
        ("step1000", "tomoxide/step1000_bin2.h5", "step"),
        ("f180_N500", "tomoxide/fly/f180_N500_2dps_0p18s_1p5ET_bin2.h5", "fly"),
    ]:
        params = {"tag": tag, "h5": str(DATA / h5), "bin": 2, "kind": kind}
        dispatch.run("scan.adopt", params, project=p, caller="cli")
    return p
