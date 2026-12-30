"""The GUI offscreen, without GL: the layers, the steps and the widgets
around them. What the canvases draw is test_render.py's."""

import base64
import gc
import io
import json
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"
# Else offscreen draws through DISPLAY's GLX when it has one.
os.environ["QT_QPA_OFFSCREEN_NO_GLX"] = "1"
# Windows's offscreen reads fonts from Qt's own folder only, which pip's
# PySide6 leaves empty; with no font, a glyph run's font has no family.
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ["SystemRoot"], "Fonts"))
os.environ["QT_API"] = "pyside6"

import re
import subprocess
import sys
import threading
import time
import warnings
from contextlib import nullcontext
from types import SimpleNamespace

import h5py
import matplotlib
import numpy as np
import PySide6.QtCore  # noqa: F401  # silx takes the binding napari's qtpy is pinned to
import pytest
import shiboken6
from conftest import GPU, JOB_S, band_at, pump
from napari._vispy.canvas import VispyCanvas
from napari._vispy.utils.visual import create_vispy_overlay
from napari.layers import Image
from PIL import Image as PILImage
from silx.gui import qt
from silx.gui.plot import Plot1D
from silx.gui.plot.items import MarkerBase, Shape
from silx.gui.plot.PlotEvents import prepareMarkerSignal
from test_chem import EV, FIT, _dichroism, _spectrum, stacked  # noqa: F401  # stacked: a fixture
from test_energy import _final, _sample
from test_recon import _scan
from test_scan import _frames
from vispy.app.canvas import MouseEvent
from vispy.gloo.gl import _gl2

from tomo_pal import Exists, TomoPalError, _core, dispatch, gpus, jobs, launch, remote, scans
from tomo_pal.artifacts import save_h5
from tomo_pal.gui import colormaps, prompts, status
from tomo_pal.gui.actions import ACTIONS, RunOpDialog
from tomo_pal.gui.form import ParamsForm
from tomo_pal.gui.prompts import by_hand
from tomo_pal.gui.runner import Runner
from tomo_pal.gui.table import fill
from tomo_pal.gui.tabs.base import BAD, WARN
from tomo_pal.gui.tabs.batch import COLUMNS
from tomo_pal.gui.tabs.data import COLUMNS as DATA_COLUMNS
from tomo_pal.gui.tabs.energy import COLUMNS as ENERGY_COLUMNS
from tomo_pal.gui.tabs.export import MIPS
from tomo_pal.gui.tree import _key
from tomo_pal.gui.viewer import Viewer
from tomo_pal.gui.workflow import WORKFLOWS, NewProjectDialog, detect
from tomo_pal.jobs import JobState
from tomo_pal.ops import REGISTRY, curve, volume
from tomo_pal.ops.registry import OutPath, OutputParams, Params, Result, build
from tomo_pal.ops.align import Rival, SweepResult, Verdict
from tomo_pal.ops.energy import RegisterResult
from tomo_pal.ops.raw import RangeResult, TiltFlowResult
from tomo_pal.ops.volume import FocusResult
from tomo_pal.project import Energy, Project, ZBand
from tomo_pal.render import to_u8, window


def _no_gl(name, restype, argtypes):
    # What Linux's libGL does called with no context: nothing, 0 or NULL
    # back. A Mac's crashes and vispy's Windows loader raises.
    value = restype().value if restype else None
    return lambda *args: value


_gl2._get_gl_func = _no_gl


@pytest.fixture
def app():
    """The QApplication; the windows a test leaves are deleted after it.
    PySide's exit deletes what is left in no order: a minute of it, and a
    Mac's run crashed in it."""
    app = qt.QApplication.instance() or qt.QApplication([])
    before = set(app.topLevelWidgets())
    yield app
    for w in set(app.topLevelWidgets()) - before:
        w.deleteLater()
    app.sendPostedEvents(None, qt.QEvent.Type.DeferredDelete)


@pytest.fixture
def scene(project):
    """Scan `s` in group `m` at center 64.5 px and tilt 20, and its volume
    v.h5 with provenance."""
    _scan(project, "s", shape=(32, 64))
    dispatch.run("scan.assign_group", {"tags": ["s"], "group": "m"}, project=project, caller="cli")

    def decide(f):
        f.find_scan("s").center_px, f.geometry.tilt_deg = 64.5, 20.0

    project.commit(decide)
    depth = _core.lamino_depth(32, 20.0)
    with h5py.File(project.work_dir / "v.h5", "w") as f:
        f["exchange/data"] = np.random.default_rng(0).random((depth, 64, 64), dtype="f4")
        f.require_group("tomo_pal/provenance").attrs.update(tag="s", center_px=64.5, tilt_deg=20.0, bin=2)
    return project


@pytest.fixture
def win(app, scene):
    from tomo_pal.gui.window import MainWindow

    w = MainWindow(scene)
    w.show()
    pump(app, 0.2)
    yield w
    w.close()
    pump(app, 0.2)


def names(viewer):
    return [layer.name for layer in viewer.model.layers]


def test_every_op_is_an_action():
    assert set(ACTIONS) == set(REGISTRY)


def test_a_required_param_that_takes_none_is_none_when_empty(app):
    form = ParamsForm(REGISTRY["scan.assign_group"])
    form.set(tags=["s"])
    assert form.values() == {"tags": ["s"], "group": None}
    form.set(group="m")
    assert form.values() == {"tags": ["s"], "group": "m"}


def test_a_bool_the_op_picks_is_not_sent_unless_set(app):
    # align.curve_loop pins the object's move under the curve rule: a check box would send false for it.
    from tomo_pal.ops.curve import LoopParams, _bound

    form = ParamsForm(REGISTRY["align.curve_loop"])
    form.set(tag="m", volume="v.h5", new_tag="m2", stop_rule="curve")
    sent = form.values()
    assert sent["stop_rule"] == "curve" and "pin_translation" not in sent and sent["per_frame"] is False
    assert _bound(LoopParams(**sent), 4).pin_translation is True
    for given in (False, True):
        form.set(pin_translation=given)
        assert form.values()["pin_translation"] is given
    form.set(pin_translation=None)
    assert "pin_translation" not in form.values()


def test_a_superseded_call_is_skipped_or_its_result_dropped(app, project, monkeypatch):
    started, gate, ran, done = threading.Event(), threading.Event(), [], []

    def run(name, params, **kw):
        ran.append(params["i"])
        if params["i"] == 1:
            started.set()
            gate.wait(10)
        return params["i"]

    monkeypatch.setattr(dispatch, "run", run)
    asked = []
    runner = Runner(project, lambda op: asked.append(op) or True)
    # A GPU op: its calls queue on one thread.
    name = next(n for n, o in REGISTRY.items() if o.gpu and o.cost != "job")
    runner.run(name, {"i": 1}, done.append, channel="c")
    assert started.wait(10)
    runner.run(name, {"i": 2}, done.append, channel="c")
    runner.run(name, {"i": 3}, done.append, channel="c")
    gate.set()
    assert pump(app, 10, lambda: done)
    pump(app, 0.2)
    runner.shutdown()
    # 1 ran on and was dropped; 2 was superseded before it started. No click
    # started them, so none asked.
    assert ran == [1, 3] and done == [3] and asked == []


def test_what_a_calls_result_handler_raises_is_told_as_the_calls_failure(app, project, monkeypatch):
    monkeypatch.setattr(dispatch, "run", lambda name, params, **kw: params["i"])
    runner, failed = Runner(project, lambda q: True), []
    runner.failed.connect(lambda op, text: failed.append((op, text)))
    name = next(n for n, o in REGISTRY.items() if o.cost != "job")

    def done(r):
        raise TomoPalError(f"{r}.h5 is not a scan's h5 file")

    runner.run(name, {"i": 1}, done, channel="c")
    assert pump(app, 10, lambda: failed)
    runner.shutdown()
    assert failed == [(name, "1.h5 is not a scan's h5 file")]


def test_a_call_superseded_after_its_worker_ended_is_dropped_on_the_qt_thread(app, project, monkeypatch):
    monkeypatch.setattr(dispatch, "run", lambda name, params, **kw: params["i"])
    runner, done = Runner(project, lambda op: True), []
    name = next(n for n, o in REGISTRY.items() if not o.gpu and o.cost != "job")
    runner.run(name, {"i": 1}, done.append, channel="c")
    # The worker posts the result; with no events processed, the Qt thread
    # has not run it when the call is superseded.
    time.sleep(0.5)
    runner.supersede("c")
    pump(app, 0.3)
    runner.shutdown()
    assert done == []


def _blocking_run(started, gate, ran, tokens):
    """A dispatch.run whose call 1 blocks until `gate` or its cancel."""

    def run(name, params, *, cancel, **kw):
        ran.append(params["i"])
        tokens.append(cancel)
        if params["i"] == 1:
            started.set()
            while not (gate.is_set() or cancel.is_cancelled()):
                time.sleep(0.01)
            if cancel.is_cancelled():
                raise TomoPalError("cancelled")
        return params["i"]

    return run


@pytest.mark.parametrize("answer", [True, False])
def test_a_click_asks_whether_to_cancel_the_call_running_on_its_channel(app, project, monkeypatch, answer):
    started, gate, ran, tokens, done, failed, asked = threading.Event(), threading.Event(), [], [], [], [], []
    monkeypatch.setattr(dispatch, "run", _blocking_run(started, gate, ran, tokens))
    runner = Runner(project, lambda op: asked.append(op) or answer)
    name = next(n for n, o in REGISTRY.items() if o.gpu and o.cost != "job")
    runner.run(name, {"i": 1}, done.append, channel="c", failed=failed.append)
    assert started.wait(10)
    by_hand(lambda: runner.run(name, {"i": 2}, done.append, channel="c", failed=failed.append))
    assert asked == [f"{name} is still running. Cancel it?"] and tokens[0].is_cancelled() == answer
    gate.set()
    assert pump(app, 10, lambda: done)
    pump(app, 0.2)
    runner.shutdown()
    assert failed == [] and not tokens[-1].is_cancelled()
    # Cancelled, 1 was superseded and its failure dropped; left to run, it
    # keeps its result and the click's call is dropped.
    assert (ran, done) == (([1, 2], [2]) if answer else ([1], [1]))


def test_a_call_running_on_beside_a_later_one_on_its_channel_is_listed_asked_about_and_cancelled(
    app, project, monkeypatch
):
    started, gate, ran, tokens, done, asked = threading.Event(), threading.Event(), [], [], [], []
    monkeypatch.setattr(dispatch, "run", _blocking_run(started, gate, ran, tokens))
    runner = Runner(project, lambda op: asked.append(op) or False)
    # A CPU op: its two threads run the calls side by side, the later ending first.
    name = next(n for n, o in REGISTRY.items() if not o.gpu and o.cost != "job")
    try:
        runner.run(name, {"i": 1}, done.append, channel="c")
        assert started.wait(10)
        runner.run(name, {"i": 2}, done.append, channel="c")
        assert pump(app, 10, lambda: done)
        assert done == [2] and runner.running() == [name]
        by_hand(lambda: runner.run(name, {"i": 3}, done.append, channel="c"))
        assert asked == [f"{name} is still running. Cancel it?"]
        runner.shutdown()
        assert tokens[0].is_cancelled() and ran == [1, 2]
    finally:
        # Else call 1 runs on and the test process waits for it at exit.
        gate.set()


def test_a_click_asks_about_every_op_running_on_its_channel_and_cancels_them(app, project, monkeypatch):
    started, gate, ran, tokens, asked = threading.Event(), threading.Event(), [], [], []
    monkeypatch.setattr(dispatch, "run", _blocking_run(started, gate, ran, tokens))
    runner = Runner(project, lambda op: asked.append(op) or True)
    a, b = sorted(n for n, o in REGISTRY.items() if not o.gpu and o.cost != "job")[:2]
    try:
        for name in (a, b):
            started.clear()
            runner.run(name, {"i": 1}, lambda r: None, channel="dialog")
            assert started.wait(10)
        assert runner.running() == [a, b]
        by_hand(lambda: runner.run(a, {"i": 2}, lambda r: None, channel="dialog"))
        assert asked == [f"{a} and {b} are still running. Cancel them?"]
        assert [t.is_cancelled() for t in tokens[:2]] == [True, True]
    finally:
        runner.shutdown()
        gate.set()


def test_a_call_the_question_starts_does_not_ask(app, project, monkeypatch):
    started, gate, ran, tokens, done, asked = threading.Event(), threading.Event(), [], [], [], []
    monkeypatch.setattr(dispatch, "run", _blocking_run(started, gate, ran, tokens))
    name = next(n for n, o in REGISTRY.items() if o.gpu and o.cost != "job")

    def question(parent, title, q):
        # A slider moved while the question is up: its slot runs in the
        # question's event loop.
        asked.append(q)
        runner.run(name, {"i": 3}, done.append, channel="c")
        return qt.QMessageBox.No

    monkeypatch.setattr(qt.QMessageBox, "question", question)
    runner = Runner(project, lambda q: prompts.confirm(None, q))
    runner.run(name, {"i": 1}, done.append, channel="c")
    assert started.wait(10)
    by_hand(lambda: runner.run(name, {"i": 2}, done.append, channel="c"))
    gate.set()
    assert pump(app, 10, lambda: done)
    pump(app, 0.2)
    runner.shutdown()
    assert asked == [f"{name} is still running. Cancel it?"] and ran == [1, 3] and done == [3]


def test_a_call_started_in_the_event_loop_of_a_dialog_a_click_opened_is_no_clicks(app, project, monkeypatch):
    started, gate, ran, tokens, done, asked = threading.Event(), threading.Event(), [], [], [], []
    monkeypatch.setattr(dispatch, "run", _blocking_run(started, gate, ran, tokens))
    runner = Runner(project, lambda q: asked.append(q) or False)
    name = next(n for n, o in REGISTRY.items() if not o.gpu and o.cost != "job")

    def dialog(*a):
        # A timer, a job's end or an agent's command, run in the dialog's event loop.
        loop = qt.QEventLoop()
        qt.QTimer.singleShot(0, lambda: runner.run(name, {"i": 2}, done.append, channel="c"))
        qt.QTimer.singleShot(200, loop.quit)
        loop.exec()
        return "", ""

    monkeypatch.setattr(qt.QFileDialog, "getOpenFileName", dialog)
    try:
        runner.run(name, {"i": 1}, done.append, channel="c")
        assert started.wait(10)
        by_hand(lambda: prompts.open_file(None, "Open", "", "*"))
        assert pump(app, 5, lambda: done) and asked == [] and done == [2]
    finally:
        runner.shutdown()
        gate.set()


def _existing_unless_overwrite(ran):
    """A dispatch.run whose call 1 is refused for the file it would write
    unless it passes overwrite."""

    def run(name, params, **kw):
        ran.append(params)
        if params["i"] == 1 and not params.get("overwrite"):
            raise Exists("v.png", "out")
        return params["i"]

    return run


@pytest.mark.parametrize("answer", [True, False])
def test_a_call_refused_for_what_exists_runs_again_with_overwrite_on_a_yes(app, project, monkeypatch, answer):
    ran, done, failed, asked = [], [], [], []
    monkeypatch.setattr(dispatch, "run", _existing_unless_overwrite(ran))
    runner = Runner(project, lambda q: asked.append(q) or answer)
    name = next(n for n, o in REGISTRY.items() if o.cost != "job")
    runner.run(name, {"i": 1}, done.append, channel="c", failed=failed.append)
    assert pump(app, 10, lambda: done or failed)
    pump(app, 0.2)
    runner.shutdown()
    assert asked == ["v.png exists. Replace it?"]
    if answer:
        assert (ran, done, failed) == ([{"i": 1}, {"i": 1, "overwrite": True}], [1], [])
    else:
        assert (ran, done, failed) == ([{"i": 1}], [], ["out: v.png exists; pass overwrite to replace it"])


def test_a_call_started_as_the_replace_question_is_up_supersedes_the_refused_one(app, project, monkeypatch):
    ran, done = [], []
    monkeypatch.setattr(dispatch, "run", _existing_unless_overwrite(ran))
    name = next(n for n, o in REGISTRY.items() if o.cost != "job")

    def ask(q):
        # A slider moved while the question is up.
        runner.run(name, {"i": 2}, done.append, channel="c")
        return True

    runner = Runner(project, ask)
    runner.run(name, {"i": 1}, done.append, channel="c")
    assert pump(app, 10, lambda: done)
    pump(app, 0.2)
    runner.shutdown()
    assert ran == [{"i": 1}, {"i": 2}] and done == [2]


@pytest.mark.parametrize("answer", [True, False])
def test_a_job_refused_for_what_exists_is_submitted_again_with_overwrite_on_a_yes(app, project, monkeypatch, answer):
    sent, failed, asked = [], [], []

    def submit(project, name, params, caller):
        sent.append(params)
        if not params.get("overwrite"):
            raise Exists("v_bin2.h5", "out")
        return "the job"

    monkeypatch.setattr(jobs, "answering", lambda *a: None)
    monkeypatch.setattr(jobs, "submit", submit)
    runner = Runner(project, lambda q: asked.append(q) or answer)
    runner.failed.connect(lambda op, m: failed.append(m))
    got = runner.submit("export.bin", {"volume": "v.h5"})
    assert asked == ["v_bin2.h5 exists. Replace it?"]
    if answer:
        assert (got, sent, failed) == ("the job", [{"volume": "v.h5"}, {"volume": "v.h5", "overwrite": True}], [])
    else:
        assert (got, sent, failed) == (None, [{"volume": "v.h5"}], ["out: v_bin2.h5 exists; pass overwrite to replace it"])


def test_a_call_on_a_project_file_half_edited_is_told_as_its_failure(app, scene):
    runner, failed, told = Runner(scene, lambda q: False), [], []
    runner.failed.connect(lambda op, m: failed.append((op, m)))
    scene.path.write_text("[project\n")
    try:
        assert runner.submit("export.bin", {"volume": "v.h5"}) is None
        runner.run("log.tail", {}, lambda r: pytest.fail("ran"), failed=told.append)
        assert pump(app, 10, lambda: told)
    finally:
        runner.shutdown()
    why = "TOMLDecodeError: Expected ']' at the end of a table declaration (at line 1, column 9)"
    assert failed == [("export.bin", why), ("log.tail", why)] and told == [why]


def test_shutdown_cancels_the_call_running_and_nothing_is_told_after(app, project, monkeypatch):
    started, gate, ran, tokens, done, failed, ended = threading.Event(), threading.Event(), [], [], [], [], []
    monkeypatch.setattr(dispatch, "run", _blocking_run(started, gate, ran, tokens))
    runner = Runner(project, lambda op: True)
    runner.failed.connect(lambda op, text: failed.append(text))
    runner.ended.connect(ended.append)
    name = next(n for n, o in REGISTRY.items() if o.gpu and o.cost != "job")
    runner.run(name, {"i": 1}, done.append, channel="c", failed=failed.append)
    runner.run(name, {"i": 2}, done.append, channel="d")
    assert started.wait(10)
    runner.shutdown()
    cancelled = tokens[0].is_cancelled()
    gate.set()
    pump(app, 0.5)
    assert cancelled and runner.running() == []
    assert (ran, done, failed, ended) == ([1], [], [], [])


def test_a_decision_is_not_dropped_by_one_of_another_field_made_before_it_started(app, win, monkeypatch):
    gate, ran = threading.Event(), []

    def run(name, params, **kw):
        gate.wait(10)
        ran.append((name, params.get("field")))

    pump(app, 0.5)
    monkeypatch.setattr(dispatch, "run", run)
    cpu = next(n for n, o in REGISTRY.items() if not o.gpu and o.cost != "job")
    for ch in ("a", "b"):  # every worker busy: the decisions queue
        win.runner.run(cpu, {}, lambda r: None, channel=ch)
    at = win.tabs["Align"]
    at.decide("tilt_deg", 20.0, ["fig.png"], "eye")
    at.decide("roll_deg", 0.1, ["fig.png"], "eye")
    gate.set()
    # The two run on two workers, in either order, among what else the window runs.
    fields = lambda: sorted(f for n, f in ran if n == "geometry.decide")
    assert pump(app, 10, lambda: len(fields()) == 2)
    assert fields() == ["roll_deg", "tilt_deg"]


def test_a_calls_progress_line_stays_until_the_call_ends(app, win, monkeypatch):
    started, gate = threading.Event(), threading.Event()

    def run(name, params, *, progress, **kw):
        progress(0.3, "49 candidates")
        started.set()
        gate.wait(10)

    monkeypatch.setattr(dispatch, "run", run)
    name = next(n for n, o in REGISTRY.items() if o.gpu and o.cost != "job")
    win.runner.run(name, {}, lambda r: None, channel="c")
    assert started.wait(10)
    line = "c: 30% 49 candidates"
    assert pump(app, 10, lambda: win.statusBar().currentMessage() == line)
    # Past the five seconds it once showed for.
    pump(app, 6)
    assert win.statusBar().currentMessage() == line
    gate.set()
    assert pump(app, 10, lambda: win.statusBar().currentMessage() == "")


def test_what_a_tab_said_leaves_the_status_bar_with_the_tab(app, win, monkeypatch):
    bar = win.statusBar()
    win.show_tab("Data")
    # Its own by who said it, whatever it starts with.
    for said in ("Data: name the group", "recon.run: job j1 queued"):
        win.show_tab("Data")
        win.tabs["Data"].say(said)
        win.show_tab("Align")
        assert bar.currentMessage() == ""
    # What is not the tab left's stays: the tab's shown now, the window's since, a call's progress.
    win.tabs["Batch"].say("Batch: skipped s: see the state column")
    win.show_tab("Batch")
    assert bar.currentMessage() == "Batch: skipped s: see the state column"
    bar.showMessage("Data: recon.run job j1 failed: no GPU")
    win.show_tab("Align")
    assert bar.currentMessage() == "Data: recon.run job j1 failed: no GPU"
    win.tabs["Align"].say("Align: sweeping")
    win._progress("c", 0.3, "49 candidates")
    win.show_tab("Batch")
    assert bar.currentMessage() == "c: 30% 49 candidates"
    # What the window says of a tab's hook is that tab's.
    monkeypatch.setattr(win.tabs["Batch"], "on_turn", lambda r: {}["gone"])
    win._tell(win.tabs["Batch"], "on_turn", None)
    assert bar.currentMessage() == "Batch: KeyError: 'gone'"
    win.show_tab("Align")
    assert bar.currentMessage() == ""


def _elsewhere(app, fn):
    """`fn()` on a thread of its own, as another process calls, while the Qt
    thread runs: a call that reaches the GUI waits for it."""
    out = {}

    def call():
        try:
            out["r"] = fn()
        except Exception as e:
            out["e"] = e

    t = threading.Thread(target=call)
    t.start()
    assert pump(app, 30, lambda: not t.is_alive())
    if "e" in out:
        raise out["e"]
    return out["r"]


def _remote(app, win, cmd, **args):
    """remote.call as the MCP server makes it."""
    return _elsewhere(app, lambda: remote.call(win.project.path, cmd, args))


def _mcp(app, win, op, **params):
    """Op `op` run as the MCP server runs it."""
    return _elsewhere(app, lambda: dispatch.run(op, params, project=win.project, caller="mcp"))


def test_another_processs_short_call_shows_in_its_tab_as_the_guis_own_does(app, win):
    win.show_tab("Data")
    r = _mcp(app, win, "raw.mean_projection", tag="s", step=4)
    raw = win.tabs["Raw"]
    assert win.current_tab() is raw and (win.group, win.tag) == ("m", "s")
    np.testing.assert_array_equal(raw.view.model.layers["mean"].data, r.arrays["mean"])
    r = _mcp(app, win, "volume.focus_by_z", volume="v.h5")
    vt = win.tabs["Volume"]
    assert win.current_tab() is vt and win.volume == "v.h5"
    assert vt.kept("focus").model_dump() == r.model_dump()
    np.testing.assert_array_equal(vt.kept("focus").arrays["focus"], r.arrays["focus"])
    # An op no tab shows leaves the window as it is.
    _mcp(app, win, "log.tail")
    assert win.current_tab() is vt and win.show_call("log.tail", {}, r) is False


def test_another_processs_result_drops_the_tabs_own_call_on_its_channel(app, win, monkeypatch):
    raw, started, gate, real = win.tabs["Raw"], threading.Event(), threading.Event(), dispatch.run

    def run(name, params, **kw):
        if kw["caller"] == "gui" and name == "raw.mean_projection":
            started.set()
            gate.wait(10)
        return real(name, params, **kw)

    monkeypatch.setattr(dispatch, "run", run)
    win.set_context(tag="s")
    raw.step.setValue(1)
    raw.mean()
    assert pump(app, 10, started.is_set)
    r = _elsewhere(app, lambda: real("raw.mean_projection", {"tag": "s", "step": 4}, project=win.project, caller="mcp"))
    gate.set()

    def own_ended():
        log = map(json.loads, dispatch.log_path(win.project).read_text().splitlines())
        return any(e["caller"] == "gui" and e["op"] == "raw.mean_projection" for e in log)

    assert pump(app, 10, own_ended)
    pump(app, 0.3)
    np.testing.assert_array_equal(raw.view.model.layers["mean"].data, r.arrays["mean"])


def test_a_result_is_shown_and_kept_only_while_its_scan_or_volume_is_in_view(app, win, monkeypatch):
    at, ex, vt = (win.tabs[n] for n in ("Align", "Export", "Volume"))
    _scan(win.project, "t", shape=(32, 64))
    calls, submitted = [], []
    monkeypatch.setattr(
        win.runner, "run", lambda op, p, done, channel=None, failed=None: calls.append((op, done, failed))
    )
    monkeypatch.setattr(at, "submit", lambda op, p: submitted.append((op, p)))
    win.show_tab("Align")
    win.set_context(tag="s")
    at.sweep()
    op, done, failed = calls[-1]
    assert op == "align.center_sweep"
    r = _sweep_result()
    # Its call ends, and another process's and a job's arrive, with another scan in view.
    win.set_context(tag="t")
    done(r)
    failed("refused")
    at.show_result("align.center_sweep", {"tag": "s"}, r)
    at.on_job(_job("align.tilt_scan", {"tag": "s"}, {"artifacts": ["gone.h5"]}, "j1"))
    assert at.mode is None and at.verdict.text() == "" and at.kept("sweep") is None
    assert "align.tilt_scan job j1 is scan s's, not in view" in win.statusBar().currentMessage()
    win.set_context(tag="s")
    done(r)
    assert at.mode == "sweep"
    at.compare()
    assert submitted == [("align.center_compare", {"tag": "s", "centers_px": [65.0, 63.0], "tilt_deg": 20.0})]
    # Scan s's sweep is not compared, widened or decided by on t, nor on s once it left the view.
    for tag in ("t", "s"):
        win.set_context(tag=tag)
        at.compare()
        at._widen()
        at.decide_center()
        assert len(submitted) == 1
        assert [c[0] for c in calls if c[0] in ("align.center_sweep", "scan.decide")] == ["align.center_sweep"]
    win.set_context(volume="v.h5")
    focus = FocusResult(shape=(150, 8, 8), step=1, peak_z=70, peak_focus=1.0, band=(70, 149), air=[], wrap=None)
    focus = focus.with_arrays(focus=np.ones(150))
    vt.show_result("volume.focus_by_z", {"volume": "w.h5"}, focus)
    ex.on_job(_job("export.tiff16", {"volume": "w.h5"}, {"artifacts": ["w.tif"], "window": [0, 1], "shape": [1, 1, 1]}))
    assert vt.kept("focus") is None and ex.exported.text() == ""
    vt.show_result("volume.focus_by_z", {"volume": "v.h5"}, focus)
    assert vt.kept("focus") is focus


def test_each_tab_shows_ops_whose_action_is_on_it(win):
    shown = {op: tab.NAME for tab in win.tabs.values() for op in tab._shows}
    assert shown and all(ACTIONS[op] == name for op, name in shown.items())


def test_a_tomo_project_hides_what_only_a_tilted_axis_has_and_empties_its_tilts(app, win):
    align, raw, preview, batch = (win.tabs[n] for n in ("Align", "Raw", "Preview", "Batch"))
    sweep, geo = align.tilt.parentWidget().layout(), preview.tilt.parentWidget().layout()
    boxes = [align.tilts.parentWidget(), raw.flow_out.parentWidget(), align.with_roll, align.rolls]
    tilt_col = COLUMNS.index("tilt °")

    def shown() -> list[bool]:
        return [
            *(not b.isHidden() for b in boxes),
            sweep.isRowVisible(align.tilt),
            geo.isRowVisible(preview.tilt),
            not batch.table.isColumnHidden(tilt_col),
            not win.labelTilt.isHidden(),
        ]

    win.set_context(tag="s")
    assert all(shown())
    align.tilt.setText("22")
    preview.tilt.setText("22")
    workflow = {"kind": "tomo", "xanes": False}
    dispatch.run("project.workflow", workflow, project=win.project, caller="gui")
    win.on_project()
    assert not any(shown()) and align.tilt.text() == preview.tilt.text() == ""
    # The shift curve stays, with both methods and no roll.
    methods = lambda: [align.method.itemText(i) for i in range(align.method.count())]
    assert not align.method.parentWidget().isHidden() and methods() == ["focus climb", "reprojection rounds"]
    assert not align.rounds.isHidden()
    win.set_context(volume="v.h5")
    submitted = []
    align.submit = lambda op, p: submitted.append((op, p))
    align.curve_loop()
    assert submitted == [("align.curve_climb", {"tag": "s", "volume": "v.h5", "new_tag": "s_curve"})]
    ops = RunOpDialog(win, None)._names
    assert "align.center_estimate" in ops and not {"align.rings", "align.tilt_scan", "raw.tilt_flow"} & set(ops)
    dispatch.run("project.workflow", {**workflow, "kind": "lamino"}, project=win.project, caller="gui")
    win.on_project()
    assert all(shown()) and "align.center_estimate" not in RunOpDialog(win, None)._names
    assert methods() == ["focus climb", "reprojection rounds"]
    energy = {"energy.series", "energy.reference"}
    assert not energy & set(RunOpDialog(win, None)._names)
    dispatch.run("project.workflow", {"kind": "lamino", "xanes": True}, project=win.project, caller="gui")
    assert energy <= set(RunOpDialog(win, None)._names)


def test_chemistry_shows_in_a_xanes_project_only_as_the_workflow_switches(app, win):
    for kind, xanes in (("lamino", False), ("tomo", False), ("tomo", True), ("lamino", True), ("lamino", False)):
        dispatch.run("project.workflow", {"kind": kind, "xanes": xanes}, project=win.project, caller="gui")
        win.on_project()
        assert win.shown("Chemistry") is xanes, (kind, xanes)
    # particles.segment, which a single-energy volume takes, is run from the dialog, under Volume.
    d = RunOpDialog(win, "particles.segment")
    assert d.combo.currentText().startswith("Volume · particles.segment")


def test_aligns_sections_are_numbered_in_the_order_shown(app, win):
    align = win.tabs["Align"]
    boxes = align.method.parentWidget().parentWidget().findChildren(qt.QGroupBox)
    titles = lambda: [b.title() for b in boxes if not b.isHidden()]
    assert titles() == ["1. Center estimate", "2. Center sweep", "3. Tilt", "4. Shift curve"]
    dispatch.run("project.workflow", {"kind": "tomo", "xanes": False}, project=win.project, caller="gui")
    win.on_project()
    assert titles() == ["1. Center estimate", "2. Center sweep", "3. Shift curve"]


def test_a_xanes_project_puts_scans_in_a_series_in_data_and_picks_the_reference_in_energy(app, win):
    tabs, data, energy = win.tabWidget, win.tabs["Data"], win.tabs["Energy"]
    page, col, box = tabs.indexOf(win.tabEnergy), DATA_COLUMNS.index("series"), data.series.parentWidget()
    g = win.project.data.group[0]

    def shown() -> list[bool]:
        return [tabs.isTabVisible(page), not box.isHidden(), not data.table.isColumnHidden(col)]

    assert not any(shown()) and "Energy" not in _remote(app, win, "state")["tabs"]
    with pytest.raises(TomoPalError, match="^tab Energy is hidden: the project offers none of its ops$"):
        _remote(app, win, "show_tab", tab="Energy")
    dispatch.run("project.workflow", {"kind": "lamino", "xanes": True}, project=win.project, caller="gui")
    win.on_project()
    assert all(shown()) and _remote(app, win, "show_tab", tab="Energy")["tab"] == "Energy"
    st = status.status(win.project, g)
    assert (st.next_tab, st.next_why) == ("Data", "put the scans in an energy series")
    keys = ("raw", "tag", "kind", "n", "frames_per_angle", "n_flat", "range_deg", "speed_dps", "exptime_s", "energy_ev")
    data._found = [{**dict.fromkeys(keys), "raw": "s", "tag": "s", "imported": ["s"]}]
    data._fill()
    data.table.selectRow(0)
    data.series.setText("x")
    data.energies.setText("8333 eV")
    by_hand(data.put_in_series)
    assert win.statusBar().currentMessage() == "Data: E: could not convert string to float: 'eV'"
    data.energies.setText("8333")
    by_hand(data.put_in_series)
    assert pump(app, 10, lambda: win.project.reload().find_scan("s").series == "x")
    win.on_project()
    assert data.table.item(0, col).text() == "x"
    assert [energy.table.item(0, c).text() for c in range(energy.table.columnCount())] == [
        "8333.00", "s", "step", "2", "m", "", "", "", "", "",
    ]
    st = status.status(win.project, g)
    assert (st.next_tab, st.next_why) == ("Energy", "pick the reference energy")
    energy.table.selectRow(0)
    by_hand(energy.make_reference)
    assert pump(app, 10, lambda: win.project.reload().energy.ref_ev == 8333.0)
    win.on_project()
    state = ENERGY_COLUMNS.index("state")
    assert energy.table.item(0, state).text() == "reference" and "8333.00 eV" in energy.ref.text()
    assert status.status(win.project, g).next_tab != "Energy"
    energy.magnification.setText("x25")
    by_hand(energy.state_optics)
    assert win.statusBar().currentMessage() == "Energy: could not convert string to float: 'x25'"
    energy.magnification.setText("25")
    energy.axis.setText("499.5 349")
    by_hand(energy.state_optics)
    assert pump(app, 10, lambda: win.project.reload().energy.optical_axis_px == (499.5, 349.0))
    win.on_project()
    assert (energy.table.item(0, 5).text(), energy.axis.text()) == ("1.00000", "499.5, 349")
    energy.table.clearSelection()
    by_hand(energy.correct)
    assert win.statusBar().currentMessage() == "Energy: select an energy"
    ended = []
    win.jobs.ended.connect(ended.append)
    energy.table.selectRow(0)
    by_hand(energy.correct)
    assert pump(app, 60, lambda: ended) and ended[0].status == "done", ended and ended[0].error
    assert (ended[0].params["new_tag"], ended[0].params["curve"]) == ("s_m", None)
    said = f"Energy: job {ended[0].id} corrected s as s_m, scale 1.00000, center 64.50 px"
    assert pump(app, 5, lambda: win.statusBar().currentMessage() == said)
    assert pump(app, 10, lambda: win.project.reload().find_scan("s").series is None)
    win.on_project()
    assert [energy.table.item(0, c).text() for c in (1, state)] == ["s_m", "reference, corrected"]


def test_energy_lists_a_series_whose_registration_file_is_not_its_own_and_says_so(app, win):
    p, energy = win.project, win.tabs["Energy"]
    dispatch.run("project.workflow", {"kind": "lamino", "xanes": True}, project=p, caller="gui")
    _scan(p, "t", shape=(32, 64))
    dispatch.run("energy.series", {"tags": ["s", "t"], "series": "x", "energies_ev": [8333.0, 8350.0]}, project=p,
                 caller="gui")
    reg = p.work_dir / "artifacts" / "x_register.h5"
    box = ((0, 9), (0, 9), (0, 9))
    other = RegisterResult(series="y", reference="s", z=(0, 8), lattice=box, scans=[])
    save_h5(reg, other.model_dump(mode="json", exclude={"artifacts"}))
    win.on_project()
    energy._fill()
    assert [energy.table.item(r, 1).text() for r in range(energy.table.rowCount())] == ["s", "t"]
    said = f"Energy: {reg} is not energy.register's file of series x: move it away, then make it again"
    assert win.statusBar().currentMessage() == said


def test_energy_registers_a_series_to_the_reference_and_shows_what_each_energy_moved(app, win):
    p, energy = win.project, win.tabs["Energy"]
    dispatch.run("project.workflow", {"kind": "lamino", "xanes": True}, project=p, caller="gui")
    _scan(p, "t", shape=(32, 64))
    dispatch.run("scan.assign_group", {"tags": ["t"], "group": "m"}, project=p, caller="gui")
    dispatch.run("energy.series", {"tags": ["s", "t"], "series": "x", "energies_ev": [8333.0, 8350.0]}, project=p,
                 caller="gui")
    dispatch.run("energy.reference", {"ref_ev": 8333.0}, project=p, caller="gui")

    def decide(f):
        f.find_scan("t").center_px = 64.5
        f.group[0].z_band = ZBand(z=(10, 29), bin=2, tilt_deg=20.0, depth=40)

    p.commit(decide)
    _final(p, "s", _sample(seed=1))
    _final(p, "t", _sample((0.5, 2.0, -1.5), seed=2))
    win.on_project()
    g = p.data.group[0]
    assert (status.status(p, g).next_tab, status.status(p, g).next_why) == (
        "Energy", "register the energies to the reference",
    )
    assert energy.register_all.text() == "Register all to 8333.00 eV"
    assert _control(_remote(app, win, "controls", scope="Energy"), "Register all to the reference")["kind"] == "button"
    energy.limit.setText("x")
    by_hand(energy.register)
    assert win.statusBar().currentMessage() == "Energy: could not convert string to float: 'x'"
    energy.limit.setText("0.5")
    ended = []
    win.jobs.ended.connect(ended.append)
    by_hand(energy.register)
    assert pump(app, 60, lambda: ended) and ended[0].status == "done", ended and ended[0].error
    sent = {k: ended[0].params[k] for k in ("series", "residual_limit_vox", "overwrite")}
    assert sent == {"series": "x", "residual_limit_vox": 0.5, "overwrite": True}
    said = f"Energy: job {ended[0].id}: 1 of 1 energies registered to s"
    assert pump(app, 5, lambda: win.statusBar().currentMessage() == said)
    at = ENERGY_COLUMNS.index("shift x, y, z (vox)")
    row = [[energy.table.item(r, c).text() for c in range(at, len(ENERGY_COLUMNS))] for r in (0, 1)]
    assert row[0] == ["", "", "", "reference"]
    assert [float(v) for v in row[1][0].split(",")] == pytest.approx([-1.5, 2.0, 0.5], abs=0.05)
    scale, turn, bend = (float(v.strip("x°")) for v in row[1][1].split(", "))
    assert (scale, turn, bend) == pytest.approx((1.0, 0.0, 0.0), abs=0.1) and scale == pytest.approx(1.0, abs=2e-3)
    residual, by = row[1][2].split()
    assert float(residual) < 0.2 and (by, row[1][3]) == ("blocks", "registered")
    assert (status.status(p, g).next_tab, status.status(p, g).next_why) == ("Chemistry", "fit the spectra")
    # A final volume made again leaves its registration stale.
    _final(p, "t", _sample((0.5, 2.0, -1.5), seed=3))
    win.on_project()
    assert [energy.table.item(1, c).text() for c in range(at, len(ENERGY_COLUMNS))] == ["", "", "", "registration stale"]
    assert energy.table.item(1, len(ENERGY_COLUMNS) - 1).foreground().color() == qt.QColor(WARN)
    assert status.status(p, g).next_tab == "Energy"


@pytest.fixture
def chem_win(app, stacked):
    from tomo_pal.gui.window import MainWindow

    w = MainWindow(stacked[0])
    w.show()
    pump(app, 0.2)
    yield w
    w.close()
    pump(app, 0.2)


def test_chemistry_save_puts_a_new_file_and_leaves_the_one_there_as_its_other_name_keeps_it(
    app, win, monkeypatch, tmp_path
):
    from tomo_pal.gui import prompts

    ch = win.tabs["Chemistry"]
    fit, dest, kept = tmp_path / "fit" / "fit.h5", tmp_path / "saved" / "fit.h5", tmp_path / "kept.h5"
    fit.parent.mkdir()
    dest.parent.mkdir()
    with h5py.File(fit, "w") as h:
        h.attrs["input_file"] = "stack.h5"
    with h5py.File(dest, "w") as h:
        h.attrs["input_file"] = "the one before"
    os.link(dest, kept)
    ch.path, ch.attrs = fit, {"input_file": "stack.h5"}
    monkeypatch.setattr(prompts, "save_file", lambda *a: str(dest))
    ch.save()
    ch.path = None
    assert win.statusBar().currentMessage() == f"Chemistry: saved {dest}"
    with h5py.File(dest, "r") as h:
        assert h.attrs["input_file"] == os.path.join("..", "fit", "stack.h5")
    with h5py.File(kept, "r") as h:
        assert h.attrs["input_file"] == "the one before"
    assert os.listdir(dest.parent) == ["fit.h5"]


def test_chemistry_fits_a_series_and_shows_its_maps_a_clicked_spectrum_and_the_white_line_split(
    app, chem_win, monkeypatch, tmp_path
):
    win = chem_win
    p, ch, says = win.project, win.tabs["Chemistry"], win.statusBar().currentMessage
    g, art = p.data.group[0], p.work_dir / "artifacts"
    fit, stack = art / "s_chem_fit_wl_quad5.h5", art / "s_stack.h5"
    assert win.shown("Chemistry") and ACTIONS["chem.fit"] == ACTIONS["energy.stack"] == "Chemistry"
    win.on_project()
    assert (ch.series.currentText(), ch.info.text()) == ("s", "Series s has no fit yet: state its edge and Run fit.")
    assert not status.fitted(p, g)
    by_hand(ch.fit)
    assert says() == "Chemistry: state the pre-edge, the post-edge and the WL range"
    ch.pre.setText("8334")
    ch.post.setText("8370")
    ch.wl_range.setText("8344, 8356")
    ended = []
    win.jobs.ended.connect(ended.append)
    by_hand(ch.fit)
    assert pump(app, 60, lambda: ended) and ended[0].status == "done", ended and ended[0].error
    sent = {k: ended[0].params[k] for k in (*FIT, "space", "spectrum", "wl", "overwrite")}
    assert sent == {
        **FIT, "wl_range_ev": [8344.0, 8356.0], "space": "gaussian", "spectrum": "none", "wl": "quadratic",
        "overwrite": True,
    }
    r = ended[0].result
    lo, mid, hi = r["white_line_ev"]
    said = f"Chemistry: job {ended[0].id} fit {r['voxels']} voxels; white line median {mid:.1f} eV"
    assert pump(app, 5, lambda: says() == said)
    assert ch.path == fit and "of the stack as it stands" in ch.held.text() and status.fitted(p, g)
    with h5py.File(fit, "r") as h:
        z = h["mask"].shape[0] // 2
        wl, e50 = h["peak_energies"][z], h["e50"][z]
        counts, edges = h["histogram"][()], h["histogram_edges"][()]
    # One layer a map, over the stack at one energy; the white line shown over it at first.
    layers = ch.view.model.layers
    white = layers["White-line energy"]
    assert [(lay.name, lay.visible) for lay in layers] == [
        ("Absorbance", True), ("Edge jump", False), ("e50", False), ("White-line energy", True),
    ]
    np.testing.assert_array_equal(white.data, wl)
    assert (white.colormap.name, white.contrast_limits, layers.selection.active) == ("hsv_r2g", [lo, hi], white)
    # The split at the median halves the voxels; dragged, it counts off the histogram.
    cum = np.concatenate([[0], np.cumsum(counts)])

    def split(at):
        below = np.interp(at, edges, cum) / cum[-1]
        said = f"{below:.0%} below {at:.1f} eV, {1 - below:.0%} above, of the mask's {cum[-1]} voxels with a white line"
        return f"{said}\nDrag the lines: start and stop color the white-line map, split divides it."

    assert ch.split.text() == split(mid) and ch.split.text().startswith("50% below")
    def drag(label, at):
        ch.hist.sigPlotSignal.emit(prepareMarkerSignal("markerMoved", "left", label, "marker", True, False, (at, 0)))

    drag("split", 8352.0)
    assert ch.split.text() == split(8352.0)
    drag("start", 8345.0)
    assert white.contrast_limits == [8345.0, hi]
    # The range typed is the picked layer's, and the histogram's start and stop; what is no range is left as it was.
    def typed(text):
        ch.range.setText(text)
        ch.range.editingFinished.emit()
        return (*layers.selection.active.contrast_limits, ch.range.text())

    def marks():
        return [ch.hist._getMarker(n).getXPosition() for n in ("start", "split", "stop")]

    assert ch.range.text() == f"8345.00, {hi:.2f}" and not ch.range.isHidden()
    assert typed("8349.5 8351.5") == (8349.5, 8351.5, "8349.50, 8351.50") and marks() == [8349.5, 8352.0, 8351.5]
    for wrong in ("8351, 8350", "8350", "here"):
        assert typed(wrong) == (8349.5, 8351.5, "8349.50, 8351.50")
    # Set in the layer's controls, it is the range too.
    white.contrast_limits = (8350.0, 8353.0)
    assert marks() == [8350.0, 8352.0, 8353.0] and ch.range.text() == "8350.00, 8353.00"
    layers.selection.active = layers["e50"]
    assert typed("8340, 8342.25") == (8340.0, 8342.25, "8340.00, 8342.25") and ch.marks[0] == 8350.0
    layers.selection.active = layers["Edge jump"]
    assert ch.range.isHidden() and ch.span_label.isHidden()
    layers.selection.active = white
    assert ch.range.text() == "8350.00, 8353.00"
    # Another slice refills the layers, each keeping its range, its colours and whether it shows.
    layers["e50"].visible = True
    white.colormap = "coolwarm"
    ch.z.setValue(z + 1)
    with h5py.File(fit, "r") as h:
        np.testing.assert_array_equal(layers["e50"].data, h["e50"][z + 1])
    assert layers["e50"].visible and layers["e50"].contrast_limits == [8340.0, 8342.25]
    assert (white.colormap.name, layers["e50"].colormap.name) == ("coolwarm", "hsv_r2g")
    ch.z.setValue(z)
    # A click: the stack's spectrum about it, normalised by its own edge jump.
    assert ch.spectrum.caption.text() == "A click on the map draws the spectrum there"
    ys, xs = np.nonzero(np.isfinite(wl))
    y, x = ys[len(ys) // 2], xs[len(xs) // 2]

    def click():
        _click(ch.view, y + 0.2, x - 0.1)

    click()
    with h5py.File(stack, "r") as h:
        about = (slice(z - 1, z + 2), slice(y - 1, y + 2), slice(x - 1, x + 2))
        mu = np.array([h[f"reconstructions/{e:.2f}"][about].mean(dtype=np.float64) for e in EV])
    E = np.array(EV)
    pre, post = mu[E < 8334].mean(), mu[E > 8370].mean()
    np.testing.assert_allclose(ch.spectrum.getCurve("cursor").getYData(), (mu - pre) / (post - pre), 1e-6)
    assert ch.spectrum.getCurve("mask mean") is not None
    assert [m.getXPosition() for m in ch.spectrum.getItems() if isinstance(m, MarkerBase)] == [wl[y, x]]
    title = f"x {x}, y {y}, z {z} (cube r 1): white line {wl[y, x]:.1f} eV, e50 {e50[y, x]:.1f} eV"
    assert ch.spectrum.getGraphTitle().startswith(title)
    np.testing.assert_array_equal(layers["cursor"].data, [[y, x]])
    ch.energy.setCurrentText("8350.00")
    with h5py.File(stack, "r") as h:
        np.testing.assert_array_equal(layers["Absorbance"].data, h["reconstructions/8350.00"][z])
    # Saved elsewhere, the copy still finds the stack.
    dest = tmp_path / "out/copy.h5"
    dest.parent.mkdir()
    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", lambda *_: (str(dest), "HDF5 (*.h5)"))
    by_hand(ch.save)
    assert says() == f"Chemistry: saved {dest}"
    with h5py.File(dest, "r") as h:
        assert (dest.parent / h.attrs["input_file"]).resolve() == stack.resolve()
    # Picked in the tree, the fit shows with the parameters it ran with.
    ch.pre.setText("1")
    win.show_tab("Data")
    win._artifact("artifacts/s_chem_fit_wl_quad5.h5")
    assert win.current_tab() is ch and ch.pre.text() == "8334"
    # Without its stack, the fit is of an earlier one; Run fit stacks first.
    stack.unlink()
    win.on_project()
    assert "of an earlier stack or registration: Run fit again" in ch.held.text() and not status.fitted(p, g)
    click()
    assert says() == "Chemistry: s_stack.h5 is not the stack this fit read: Run fit again"
    ended.clear()
    by_hand(ch.fit)
    assert pump(app, 120, lambda: len(ended) == 2), [(e.op, e.status, e.error) for e in ended]
    assert [(e.op, e.status) for e in ended] == [("energy.stack", "done"), ("chem.fit", "done")]
    assert pump(app, 5, lambda: "of the stack as it stands" in ch.held.text()) and status.fitted(p, g)
    # Show before / after goes between the fit with the dichroism in and the one with it out.
    by_hand(ch.swap)
    assert says() == "Chemistry: series s has no texture correction: Run texture correction first"
    _spectrum(p, EV, _dichroism(EV))
    ended.clear()
    ch.submit("chem.fit", {**FIT, "dichroism": True})
    assert pump(app, 120, lambda: ended) and ended[0].status == "done", ended and ended[0].error
    out = art / "s_chem_fit_wl_quad5_tex.h5"
    assert pump(app, 5, lambda: ch.path == out) and "dichroism taken out" in ch.info.text()
    by_hand(ch.swap)
    assert ch.path == fit and "dichroism" not in ch.info.text()
    by_hand(ch.swap)
    assert ch.path == out


def test_chemistry_shows_a_fit_with_no_e50_and_says_why(app, chem_win):
    win = chem_win
    ch = win.tabs["Chemistry"]
    win.on_project()
    # Every voxel is past half at 8348 eV, the first energy above this pre-edge.
    ch.pre.setText("8347")
    ch.post.setText("8370")
    ch.wl_range.setText("8344, 8356")
    ended = []
    win.jobs.ended.connect(ended.append)
    by_hand(ch.fit)
    assert pump(app, 60, lambda: ended) and ended[0].status == "done", ended and ended[0].error
    assert ended[0].result["e50_ev"] is None
    said = "No voxel has an e50: none rises through half between two energies above the pre-edge, 8347 eV."
    assert pump(app, 5, lambda: ch.info.text().endswith(f"<br>{said}"))
    e50 = ch.view.model.layers["e50"]
    assert np.isnan(e50.data).all() and e50.contrast_limits == [-0.5, 0.5]
    # No e50 to color: picked, the layer offers no range.
    ch.view.model.layers.selection.active = e50
    assert not ch.range.isVisible()
    # A fit that has one shows it in the energy maps' colours.
    ch.pre.setText("8334")
    by_hand(ch.fit)
    assert pump(app, 60, lambda: len(ended) == 2) and ended[1].status == "done", ended[1:] and ended[1].error
    assert ended[1].result["e50_ev"] is not None
    e50 = lambda: ch.view.model.layers["e50"]  # noqa: E731
    assert pump(app, 5, lambda: not np.isnan(e50().data).all()) and e50().colormap.name == "hsv_r2g"


def test_chemistry_steps_the_slice_median_through_sizes_the_fit_takes(app, chem_win):
    from tomo_pal.ops.chem import FitParams

    win = chem_win
    ch = win.tabs["Chemistry"]
    win.on_project()
    ch.pre.setText("8334")
    ch.post.setText("8370")
    ch.wl_range.setText("8344, 8356")
    assert (ch.median.text(), ch._params()["median_px"]) == ("none", 0)
    for size in (3, 5, 7):
        ch.median.stepUp()
        assert FitParams(**ch._params()).median_px == size
    ch.median.setValue(0)
    assert ch._params()["median_px"] == 0


def test_chemistry_finds_grains_and_fits_the_box_of_the_one_picked(app, chem_win):
    from tomo_pal.ops.texture import grains

    win = chem_win
    p, ch, says = win.project, win.tabs["Chemistry"], win.statusBar().currentMessage
    win.on_project()
    ended = []
    win.jobs.ended.connect(ended.append)
    # No particles of the reference's volume yet: chem.particles finds them, then the grains list.
    assert grains(p, "s") is None and ACTIONS["chem.particles"] == "Chemistry"
    by_hand(ch.find)
    assert pump(app, 60, lambda: ended) and (ended[0].op, ended[0].status) == ("chem.particles", "done"), ended[0].error
    found = grains(p, "s")
    n = len(found)
    assert n and pump(app, 5, lambda: says() == f"Chemistry: series s's {n} largest grain{'s' * (n > 1)}: pick one, then Run fit")
    box, voxels, radius = found[0]
    said = ", ".join(f"{k} {a}-{b}" for k, (a, b) in zip("zyx", box))
    assert ch._region_form.isRowVisible(ch.grains) and ch.grains.count() == n
    assert ch.grains.itemText(0) == f"{said}: {voxels} voxels, {radius:.0f} deep"
    # Found already, they list without a job.
    ended.clear()
    by_hand(ch.find)
    pump(app, 0.5)
    assert not ended and ch.grains.count() == n
    ch.grains.setCurrentIndex(0)
    ch.grains.activated.emit(0)
    assert (ch.box.text(), ch.neck.value()) == (said, 3)
    ch.neck.setValue(1)
    ch.pre.setText("8334")
    ch.post.setText("8370")
    ch.wl_range.setText("8344, 8356")
    ch.box.setText("8-20, 17-30")
    by_hand(ch.fit)
    assert says() == "Chemistry: a box is six voxels: z from-to, y from-to, x from-to"
    ch.box.setText(said)
    by_hand(ch.fit)
    assert pump(app, 60, lambda: ended) and ended[0].status == "done", ended and ended[0].error
    assert (ended[0].params["box"], ended[0].params["neck_vox"]) == ([list(b) for b in box], 1)
    name = "s_chem_fit_wl_quad5" + "".join(f"_{k}{a}-{b}" for k, (a, b) in zip("zyx", box)) + ".h5"
    assert pump(app, 5, lambda: ch.path is not None and ch.path.name == name)
    # The fit's own slice shows first, and its box and neck fill the form again.
    assert (ch.z.value(), ch.box.text(), ch.neck.value()) == (sum(box[0]) // 2, said, 1)
    assert np.isfinite(ch.view.model.layers["White-line energy"].data).any()


def test_the_grains_found_of_one_series_go_when_another_is_picked(app, win, monkeypatch):
    from tomo_pal.gui.tabs import chemistry

    ch = win.tabs["Chemistry"]
    monkeypatch.setattr(chemistry, "grains", lambda project, series: [(((0, 4), (2, 6), (4, 8)), 64, 2.0)])
    ch.series.addItems(["a", "b"])
    by_hand(ch.find)
    assert ch.grains.count() == 1 and ch._region_form.isRowVisible(ch.grains)
    ch.grains.setCurrentIndex(0)
    ch.grains.activated.emit(0)
    assert (ch.box.text(), ch.neck.value()) == ("z 0-4, y 2-6, x 4-8", 3)
    ch.series.setCurrentText("b")
    assert ch.grains.count() == 0 and not ch._region_form.isRowVisible(ch.grains)
    # The box and neck were a's grain's, in a's stack.
    assert (ch.box.text(), ch.neck.value()) == ("", 0)


def test_a_scan_file_a_tab_refuses_is_said_and_the_tabs_after_it_are_told(app, win, monkeypatch):
    _scan(win.project, "t", shape=(32, 64))
    for op, params in (
        ("project.workflow", {"kind": "lamino", "xanes": True}),
        ("energy.series", {"tags": ["t"], "series": "x", "energies_ev": [8350.0]}),
    ):
        dispatch.run(op, params, project=win.project, caller="cli")
    path = win.project.work_dir / win.project.data.find_scan("t").h5
    path.write_bytes(b"cut short")
    after, heard = ("Preview", "Batch", "Volume", "Chemistry", "Export"), []
    for name in after:
        monkeypatch.setattr(win.tabs[name], "on_project", lambda name=name: heard.append(name))
    win.on_project()
    assert heard == list(after)
    assert win.statusBar().currentMessage().startswith(f"Energy: {path} is not a scan's h5 file (")


def test_an_artifact_that_does_not_read_is_said_by_its_tab_and_the_rest_are_told(app, chem_win, monkeypatch):
    from tomo_pal.ops.chem import FitParams, FitResult

    win = chem_win
    p, g, says = win.project, win.project.data.group[0], win.statusBar().currentMessage
    win.on_project()
    heard = []
    for name in ("Volume", "Export"):
        monkeypatch.setattr(win.tabs[name], "on_project", lambda name=name: heard.append(name))
    # A fit cut short: what it was asked and found, none of its maps.
    bad = p.work_dir / "artifacts" / "s_chem_fit_wl_quad5.h5"
    meta = FitResult(series="s", energies_ev=EV, stack=(0, 0), voxels=0, objects=0, white_line_ev=None, e50_ev=None)
    asked = FitParams(**FIT).model_dump_json(exclude={"overwrite"})
    with h5py.File(bad, "w") as h:
        h.attrs.update(meta=meta.model_dump_json(exclude={"artifacts"}), params=asked)
    # No fit that holds, to the status; the tab that shows fits says why, the tabs after it hear.
    assert not status.fitted(p, g)
    win.on_project()
    assert says().startswith("Chemistry: KeyError: ") and heard == ["Volume", "Export"]
    assert win.shown("Export") and win.tabs["Chemistry"].path is None
    # Nor a registration that is a fit, to the status.
    (p.work_dir / "artifacts" / "s_register.h5").write_bytes(bad.read_bytes())
    assert not status.registered(p, g)
    # Each of a tab's hooks alike.
    told = {"on_context": (), "on_job": (_job("recon.run", {}, {}),), "on_turn": (None,)}
    for tab in win.tabs.values():
        monkeypatch.setattr(tab, "on_turn", lambda r: None)
    for hook in told:
        monkeypatch.setattr(win.tabs["Raw"], hook, lambda *a, hook=hook: {}[hook])
        monkeypatch.setattr(win.tabs["Export"], hook, lambda *a, hook=hook: heard.append(hook))
    win.set_context(group=None if win.group else g.name)
    win._job_ended(told["on_job"][0])
    win.turned(None)
    assert heard[2:] == list(told) and says() == "Raw: KeyError: 'on_turn'"


def test_a_parameter_edited_since_it_was_filled_keeps_the_edit_as_the_tab_fills_again(app, chem_win):
    win = chem_win
    ch, energy = win.tabs["Chemistry"], win.tabs["Energy"]
    win.on_project()
    p = REGISTRY["chem.fit"].params(series="s", pre_below_ev=8334, post_above_ev=8370, wl_range_ev=(8344, 8356))
    ch._fill(p)
    assert (ch.pre.text(), ch.points.value(), ch.cap.isChecked()) == ("8334", p.points, p.cap)
    # Another fit shown, or this one again: what the user changed since stays, the rest follow.
    ch.pre.setText("8330")
    ch.points.setValue(p.points + 2)
    ch.cap.setChecked(not p.cap)
    ch.smooth.setCurrentText("Median")
    ch._fill(p.model_copy(update={"post_above_ev": 8372.0, "pre_below_ev": 8336.0}))
    assert (ch.pre.text(), ch.post.text(), ch.points.value(), ch.cap.isChecked(), ch.smooth.currentText()) == (
        "8330", "8372", p.points + 2, not p.cap, "Median",
    )
    # Run with, they are the fit's, and the next one shown fills them.
    ch._filled.settle()
    ch._fill(p)
    assert (ch.pre.text(), ch.points.value(), ch.smooth.currentText()) == ("8334", p.points, "None")
    # The optics typed and not yet stated outlast another change of the project.
    energy.magnification.setText("26")
    win.on_project()
    assert energy.magnification.text() == "26"
    by_hand(energy.state_optics)
    assert pump(app, 10, lambda: win.statusBar().currentMessage() == "Energy: optics stated")
    dispatch.run("energy.optics", {"magnification": 30.0, "optical_axis_px": None}, project=win.project, caller="cli")
    win.on_project()
    assert energy.magnification.text() == "30"


def test_chemistry_shows_a_fits_box_in_3d_coloured_as_its_map(app, chem_win):
    win = chem_win
    ch, says = win.tabs["Chemistry"], win.statusBar().currentMessage
    win.on_project()
    by_hand(ch.view3d)
    assert says() == "Chemistry: no fit to view: Run fit first" and ch.volume is None
    ch.pre.setText("8334")
    ch.post.setText("8370")
    ch.wl_range.setText("8344, 8356")
    ch.box.setText("z 8-20, y 17-30, x 43-56")
    ended = []
    win.jobs.ended.connect(ended.append)
    by_hand(ch.fit)
    assert pump(app, 60, lambda: ended) and ended[0].status == "done", ended and ended[0].error
    assert pump(app, 5, lambda: ch.path is not None)
    by_hand(ch.view3d)
    pump(app, 0.5)
    v = ch.volume
    assert v.isVisible() and v.box == ((8, 20), (17, 30), (43, 56)) and v.bin == 1
    # The box alone, clear outside the mask and 0.1..1 across the tab's marks inside.

    def drawn_as(name, key, lo, hi, cmap="hsv_r2g", gamma=1.0):
        drawn = np.asarray(v.volume._last_data)
        with h5py.File(ch.path, "r") as h:
            e = h[key][8:20, 17:30, 43:56]
        inside = np.isfinite(e)
        assert drawn.shape == e.shape and inside.any() and not drawn[~inside].any()
        want = 0.1 + 0.9 * np.clip((e[inside] - lo) / (hi - lo), 0, 1)
        assert drawn[inside] == pytest.approx(want, abs=1e-5)
        # Gamma in the colormap: its colour u sits at u ** (1 / gamma) of the range.
        assert np.asarray(v.volume.cmap._controls)[2:] == pytest.approx(0.1 + 0.9 * np.linspace(0, 1, 32) ** (1 / gamma))
        assert v.said.text().startswith(f"{name}, {cmap} from {lo:.1f} to {hi:.1f} eV")

    def drawn_as_the_marks(gamma=1.0):
        drawn_as("White-line energy", "peak_energies", ch.marks[0], ch.marks[2], gamma=gamma)

    drawn_as_the_marks()
    # The white line's range, dragged on the histogram or set on its layer, is the 3D view's.
    lo = (ch.marks[0] + ch.marks[2]) / 2
    ch.hist.sigPlotSignal.emit(prepareMarkerSignal("markerMoved", "left", "start", "marker", True, False, (lo, 0)))
    assert ch.marks[0] == lo
    drawn_as_the_marks()
    wl = ch.view.model.layers["White-line energy"]
    ch.view.model.layers.selection.active = wl
    ch.range.setText(f"{lo - 1:.2f}, {ch.marks[2]:.2f}")
    ch.range.editingFinished.emit()
    assert ch.marks[0] == pytest.approx(lo - 1)
    drawn_as_the_marks()
    wl.contrast_limits = (lo, ch.marks[2])
    assert ch.marks[0] == lo
    drawn_as_the_marks()
    # Close together the lines' names would overlap on the plot: the title names them by color.
    assert [m.getText() for m in ch.hist.getItems() if isinstance(m, MarkerBase)] == [""] * 3
    assert ch.hist.getGraphTitle() == "start and stop (blue), split (black)"
    # Start stays below stop, dragged past it or not, and stop above start: a range the other way is none.
    stop = ch.marks[2]
    start = next(m for m in ch.hist.getItems() if isinstance(m, MarkerBase) and m.getName() == "start")
    assert start.getConstraint()(stop + 5, 0) == (pytest.approx(stop - 0.01), 0)
    ch.hist.sigPlotSignal.emit(prepareMarkerSignal("markerMoved", "left", "start", "marker", True, False, (stop + 5, 0)))
    assert ch.marks[0] == pytest.approx(stop - 0.01) and ch.marks[2] == stop
    drawn_as_the_marks()
    ch.hist.sigPlotSignal.emit(prepareMarkerSignal("markerMoved", "left", "stop", "marker", True, False, (lo - 5, 0)))
    assert ch.marks[2] == pytest.approx(ch.marks[0] + 0.01)
    assert tuple(win.tabs["Chemistry"].view.model.layers["White-line energy"].contrast_limits) == (ch.marks[0], ch.marks[2])
    for name, x in (("start", lo), ("stop", stop)):
        ch.hist.sigPlotSignal.emit(prepareMarkerSignal("markerMoved", "left", name, "marker", True, False, (x, 0)))
    drawn_as_the_marks()
    v.cut.setCurrentText("above a z slice")
    assert v.at.value() == 14 and v.volume.clipping_planes.tolist() == [[[0.0, 0.0, 6.0], [0.0, 0.0, 1.0]]]
    # e50 in its own layer's range and colours, not the white line's.
    v.map.setCurrentText("e50")
    assert ch.e50 is not None and ch.e50[1] < ch.marks[0]
    drawn_as("e50", "e50", *ch.e50)
    ch.view.model.layers.selection.active = ch.view.model.layers["e50"]
    ch.range.setText(f"{ch.e50[0] - 1:.2f}, {ch.e50[1] + 1:.2f}")
    ch.range.editingFinished.emit()
    drawn_as("e50", "e50", *ch.e50)
    made = v.volume._last_data
    ch.view.model.layers["e50"].colormap = "coolwarm"
    drawn_as("e50", "e50", *ch.e50, cmap="coolwarm")
    v.opacity.setValue(30)
    assert v.volume._last_data is made  # a colormap or an opacity alone makes no data again
    ch.view.model.layers["e50"].gamma = 0.5
    drawn_as("e50", "e50", *ch.e50, cmap="coolwarm", gamma=0.5)
    assert v.volume._last_data is made  # nor a gamma
    # Deleted in the layer list, and made again by the next slice: as it is made.
    ch.view.model.layers.remove("e50")
    drawn_as("e50", "e50", *ch.e50)
    ch.z.setValue(ch.z.value() + 1)
    drawn_as("e50", "e50", *ch.e50)
    v.map.setCurrentText("White-line energy")
    drawn_as_the_marks()
    # A change to the map not shown draws nothing; one to the map shown draws it.
    draws = []
    v.draw = lambda draw=v.draw: draws.append(1) or draw()
    ch.view.model.layers["e50"].contrast_limits = (ch.e50[0] - 2, ch.e50[1] + 2)
    ch.view.model.layers["e50"].gamma = 0.7
    assert draws == []
    ch.view.model.layers["White-line energy"].gamma = 0.7
    assert draws == [1]
    drawn_as_the_marks(gamma=0.7)
    v.map.setCurrentText("e50")
    drawn_as("e50", "e50", *ch.e50, gamma=0.7)
    # The image layer the map's name is on now: renamed away, none; another image renamed so, that one; any
    # other kind of layer, none.
    layers = ch.view.model.layers
    layers["e50"].name = "e50 before"
    drawn_as("e50", "e50", *ch.e50)
    layers["Edge jump"].name = "e50"
    drawn_as("e50", "e50", *ch.e50, cmap="gray")
    layers["e50"].colormap = "coolwarm"
    drawn_as("e50", "e50", *ch.e50, cmap="coolwarm")
    layers["e50"].name = "Edge jump"
    for add in (ch.view.model.add_points, ch.view.model.add_labels):
        other = add(np.zeros((2, 2), int), name="e50")
        drawn_as("e50", "e50", *ch.e50)
        other.name = "e50 too"
        other.name = "e50"
        v.map.setCurrentText("White-line energy")
        v.map.setCurrentText("e50")
        drawn_as("e50", "e50", *ch.e50)
        layers.remove(other)
    put = ch.view.model.add_image(np.zeros((2, 2)), name="e50", colormap="coolwarm", gamma=0.5)
    drawn_as("e50", "e50", *ch.e50, cmap="coolwarm", gamma=0.5)
    layers.remove(put)
    layers["e50 before"].name = "e50"
    drawn_as("e50", "e50", *ch.e50, gamma=0.7)
    # A rename of no map's name draws nothing.
    n = len(draws)
    layers["Edge jump"].name = "jump"
    layers["jump"].name = "Edge jump"
    assert len(draws) == n
    # A second view takes the first one's place.
    by_hand(ch.view3d)
    pump(app, 0.2)
    assert ch.volume is not v and ch.volume.isVisible() and not shiboken6.isValid(v)
    # In the colours of the White-line layer, as it opens or as picked on it while open.
    from napari.utils.colormaps import ensure_colormap

    top = lambda w: np.asarray(w.volume.cmap.colors.rgba)[-1, :3]  # noqa: E731
    assert top(ch.volume) == pytest.approx(colormaps.hsv_ramp(0.33)[-1, :3], abs=1e-3)
    ch.view.model.layers["White-line energy"].colormap = "coolwarm"
    assert top(ch.volume) == pytest.approx(ensure_colormap("coolwarm").map(np.array([1.0]))[0, :3], abs=1e-3)
    # Another fit shown: the view of this one closes, and the new marks color no view.
    v, other = ch.volume, ch.path.with_name("s_chem_fit_wl_other.h5")
    other.write_bytes(ch.path.read_bytes())
    win.on_project()
    pump(app, 0.2)
    assert ch.path == other and ch.volume is None and not shiboken6.isValid(v)
    ch.hist.sigPlotSignal.emit(prepareMarkerSignal("markerMoved", "left", "start", "marker", True, False, (lo, 0)))
    ch.view.model.layers.selection.active = ch.view.model.layers["White-line energy"]
    ch.range.setText(f"{lo - 1}, {lo + 1}")
    ch.range.editingFinished.emit()
    ch.view.model.layers["e50"].colormap = "hsv_r2b"
    assert ch.volume is None and ch.marks[0] == lo - 1


def test_a_3d_view_pressed_while_one_closes_is_the_one_the_tab_keeps(app, win, tmp_path):
    from tomo_pal.gui.charge3d import Charge3D

    ch = win.tabs["Chemistry"]
    ch.path, ch.marks = _fit_of(tmp_path / "fit.h5", ((0, 4), (0, 4), (0, 4)), (4, 4, 4)), [8340.0, 8350.0, 8360.0]

    def open_views():
        return [v for v in ch.findChildren(Charge3D) if shiboken6.isValid(v) and v.isVisible()]

    by_hand(ch.view3d)
    pump(app, 0.2)
    # Closing a view runs the events queued, as a press of 3D view made while the GUI was busy: as the next
    # view opens, or as another fit is shown.
    qt.QTimer.singleShot(0, lambda: by_hand(ch.view3d))
    by_hand(ch.view3d)
    assert open_views() == [ch.volume]  # the one let go hidden at once, before its close runs
    pump(app, 0.3)
    assert open_views() == [ch.volume]
    qt.QTimer.singleShot(0, lambda: by_hand(ch.view3d))
    ch._show(None)
    pump(app, 0.3)
    assert open_views() == [] and ch.volume is None
    # Closed by its user, and let go in the same pass, before Qt deletes it: deleted, with its maps.
    import weakref

    ch.path = _fit_of(tmp_path / "fit.h5", ((0, 4), (0, 4), (0, 4)), (4, 4, 4))
    by_hand(ch.view3d)
    pump(app, 0.2)
    v = ch.volume
    held = weakref.ref(v.maps["e50"])

    def busy():
        v.close()
        by_hand(ch.view3d)

    qt.QTimer.singleShot(0, busy)
    pump(app, 0.3)
    del v
    assert held() is None and open_views() == [ch.volume]


def _fit_of(path, box, shape):
    """A chem.fit artifact of `box`, its white line 8350 eV everywhere."""
    from tomo_pal.ops.chem import FitResult

    meta = FitResult(series="x", energies_ev=[], stack=(0, 0), box=box, voxels=0, objects=0, white_line_ev=None, e50_ev=None)
    with h5py.File(path, "w") as h:
        h.attrs["meta"] = meta.model_dump_json()
        for key in ("peak_energies", "e50"):
            h[key] = np.full(shape, 8350.0, np.float32)
    return path


def test_a_fits_box_thinner_than_its_3d_views_cubes_is_drawn_whole(app, tmp_path):
    from tomo_pal.gui.charge3d import Charge3D

    v = Charge3D(_fit_of(tmp_path / "fit.h5", ((2, 3), (0, 600), (10, 610)), (4, 600, 610)), lambda _: (8340.0, 8360.0, "hsv_r2g", 1.0))
    v.show()
    pump(app, 0.2)
    # One slice, not binned away with the 600 either side of it.
    assert v.bin == 3 and np.asarray(v.volume._last_data).shape == (1, 200, 200)
    assert np.asarray(v.volume._last_data) == pytest.approx(0.55)
    # A cut is at its slice of each side as that side is drawn.
    v.cut.setCurrentText("left of an x slice")
    assert v.at.value() == 310 and v.volume.clipping_planes.tolist() == [[[100.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]
    v.cut.setCurrentText("above a z slice")
    assert v.at.value() == 2 and v.volume.clipping_planes.tolist() == [[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]
    # Drawn as thick as it is: a third of a cube.
    assert v.volume.transform.scale[:3].tolist() == [1.0, 1.0, pytest.approx(1 / 3)]
    v.close()


def test_the_3d_views_screenshot_is_a_png_whatever_its_name_and_a_failed_save_is_said(app, tmp_path, monkeypatch):
    from tomo_pal.gui.charge3d import Charge3D

    v = Charge3D(_fit_of(tmp_path / "fit.h5", ((0, 2), (0, 2), (0, 2)), (2, 2, 2)), lambda _: (8340.0, 8360.0, "hsv_r2g", 1.0))
    v.show()
    pump(app, 0.2)
    for name in ("shot", "shot.v2"):
        monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", lambda *a, name=name: (str(tmp_path / name), ""))
        v._save()
        assert (tmp_path / f"{name}.png").read_bytes()[:4] == b"\x89PNG" and v.said.text() == f"Saved {tmp_path / name}.png."
    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "none" / "shot.png"), ""))
    v._save()
    assert v.said.text() == f"Not saved: {tmp_path / 'none' / 'shot.png'} could not be written."
    # The next draw says the view again.
    v.map.setCurrentText("e50")
    assert v.said.text().startswith("e50, ")
    v.close()


def test_a_screenshot_replaces_the_png_it_names_only_on_its_users_yes_and_an_agents_none(app, win, tmp_path, monkeypatch):
    from tomo_pal.gui.charge3d import Charge3D

    wd, asked = win.project.work_dir, []
    kept = wd / "kept.png"
    kept.write_bytes(b"the user's")
    v = Charge3D(_fit_of(tmp_path / "fit.h5", ((0, 2), (0, 2), (0, 2)), (2, 2, 2)), lambda _: (8340.0, 8360.0, "hsv_r2g", 1.0))
    # The dialog asked of "kept", which does not exist; the png is what would be written.
    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", lambda *a: (str(wd / "kept"), ""))
    monkeypatch.setattr(qt.QMessageBox, "question", lambda parent, title, q: asked.append(q) or qt.QMessageBox.No)
    v._save()
    assert asked == [f"{kept} exists. Replace it?"] and kept.read_bytes() == b"the user's"
    for answer, why in (
        ("kept", f"{kept} exists, and an agent saves only to a new file"),
        (str(tmp_path / "shot"), f"{tmp_path / 'shot.png'} is outside the work directory {wd}"),
    ):
        with prompts.answering([answer], win.project) as said:
            v._save()
        assert said[0]["declined"] == why
    assert kept.read_bytes() == b"the user's" and not (tmp_path / "shot.png").exists()
    # Named from the work directory, as an op's output is.
    with prompts.answering(["shot"], win.project):
        v._save()
    assert (wd / "shot.png").read_bytes()[:4] == b"\x89PNG"
    v.close()


def test_a_dialog_of_the_3d_view_is_owned_by_the_window_the_view_closes_under(app, win, tmp_path, monkeypatch):
    ch, wd, owners = win.tabs["Chemistry"], win.project.work_dir, []
    ch.path, ch.marks = _fit_of(tmp_path / "fit.h5", ((0, 4), (0, 4), (0, 4)), (4, 4, 4)), [8340.0, 8350.0, 8360.0]
    kept = wd / "kept.png"
    kept.write_bytes(b"the user's")
    by_hand(ch.view3d)
    pump(app, 0.2)

    def dialog(answer):
        def up(parent, *a):
            # As it is up, a fit's end or the file watcher shows another fit: the view closes.
            loop = qt.QEventLoop()
            qt.QTimer.singleShot(0, lambda: ch._show(None))
            qt.QTimer.singleShot(200, loop.quit)
            loop.exec()
            owners.append(parent is win and shiboken6.isValid(parent))
            return answer

        return up

    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", dialog((str(wd / "kept"), "")))
    monkeypatch.setattr(qt.QMessageBox, "question", dialog(qt.QMessageBox.Yes))
    ch.volume._save()
    # Gone, the view has no screenshot to save.
    assert owners == [True, True] and ch.volume is None and kept.read_bytes() == b"the user's"


def test_escape_in_the_3d_view_closes_its_window(app, win, tmp_path):
    ch = win.tabs["Chemistry"]
    ch.path, ch.marks = _fit_of(tmp_path / "fit.h5", ((0, 4), (0, 4), (0, 4)), (4, 4, 4)), [8340.0, 8350.0, 8360.0]
    by_hand(ch.view3d)
    pump(app, 0.2)
    import weakref

    import PySide6.QtTest

    v = ch.volume
    held = weakref.ref(v.maps["e50"])
    v.activateWindow()
    v.canvas.native.setFocus()
    PySide6.QtTest.QTest.keyClick(v.canvas.native, qt.Qt.Key_Escape)
    app.sendPostedEvents(None, qt.QEvent.Type.DeferredDelete)
    pump(app, 0.2)
    assert ch.volume is None and not shiboken6.isValid(v)
    del v
    assert held() is None  # with no collection: nothing of the window's kept in a cycle
    # Wherever the focus is in its window.
    by_hand(ch.view3d)
    pump(app, 0.2)
    v = ch.volume
    v.activateWindow()
    v.opacity.setFocus()
    PySide6.QtTest.QTest.keyClick(v.opacity, qt.Qt.Key_Escape)
    app.sendPostedEvents(None, qt.QEvent.Type.DeferredDelete)
    pump(app, 0.2)
    assert ch.volume is None and not shiboken6.isValid(v)


def test_a_3d_view_let_go_as_its_save_dialog_returns_saves_nothing(app, win, tmp_path, monkeypatch):
    ch, wd = win.tabs["Chemistry"], win.project.work_dir
    ch.path, ch.marks = _fit_of(tmp_path / "fit.h5", ((0, 4), (0, 4), (0, 4)), (4, 4, 4)), [8340.0, 8350.0, 8360.0]
    by_hand(ch.view3d)
    pump(app, 0.2)

    def up(parent, *a):
        # The dialog's last pass: another fit shown (a job's end, an agent's press), then its user's Save.
        ch._show(None)
        return (str(wd / "shot"), "")

    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", up)
    ch.volume._save()
    assert ch.volume is None and not (wd / "shot.png").exists()


def test_a_3d_view_closed_by_the_tab_or_its_user_is_deleted_with_its_maps(app, win, tmp_path):
    from tomo_pal.gui.charge3d import Charge3D

    ch = win.tabs["Chemistry"]
    ch.path, ch.marks = _fit_of(tmp_path / "fit.h5", ((0, 4), (0, 4), (0, 4)), (4, 4, 4)), [8340.0, 8350.0, 8360.0]
    # The second takes the first one's place; its user closes it.
    by_hand(ch.view3d)
    by_hand(ch.view3d)
    pump(app, 0.2)
    ch.volume.close()
    app.sendPostedEvents(None, qt.QEvent.Type.DeferredDelete)
    assert ch.findChildren(Charge3D) == [] and ch.volume is None
    by_hand(ch.view3d)
    assert ch.volume.isVisible()


def test_the_center_estimate_offers_the_kinds_methods_and_its_center_starts_the_sweep(app, win):
    align = win.tabs["Align"]

    def methods() -> list[str]:
        return [align.estimator.itemText(i) for i in range(align.estimator.count())]

    win.set_context(tag="s")
    assert methods() == ["Rings"] and align.center.placeholderText() == "scan's, else Rings"
    assert not align.estimates.isRowVisible(align.estimator)
    assert align.estimates.isRowVisible(align.ring_step) and not align.decide_rings_button.isHidden()
    # Rings is not offered on a scan short of a full turn; another method is.
    align.on_turn(SimpleNamespace(kind="half"))
    assert not align.estimate_button.isEnabled() and "open arcs" in align.estimate_out.text()
    workflow = {"kind": "tomo", "xanes": False}
    dispatch.run("project.workflow", workflow, project=win.project, caller="gui")
    win.on_project()
    assert methods() == ["Vo", "Entropy", "Phase correlation", "Half turns"] and align.center.placeholderText() == "scan's, else Vo"
    assert align.estimates.isRowVisible(align.estimator)
    assert not align.estimates.isRowVisible(align.ring_step) and align.decide_rings_button.isHidden()
    assert align.estimate_button.isEnabled() and align.estimate_out.text() == ""
    align.estimator.setCurrentText("Entropy")
    win.on_project()
    assert align.estimator.currentText() == "Entropy"
    align.estimate()
    assert pump(app, 30, lambda: align.center.text() != "")
    r = dispatch.run("align.center_estimate", {"tag": "s", "method": "entropy"}, project=win.project, caller="cli")
    assert align.center.text() == f"{r.center_px:.2f}"
    assert f"Entropy: center {r.center_px:.2f} px on slices {r.slices[0]}–{r.slices[1]}" in align.estimate_out.text()
    # Half turns is a job; its center lands on the scan it ran on, in view.
    submitted = []
    align.submit = lambda op, p: submitted.append((op, p))
    align.estimator.setCurrentText("Half turns")
    align.estimate()
    # It starts at the center field's, pc's when the field is empty.
    assert submitted == [("align.center_halves", {"tag": "s", "center_px": float(align.center.text())})]
    kept = align.center.text()
    align.center.clear()
    align.estimate()
    assert submitted[1] == ("align.center_halves", {"tag": "s", "center_px": None})
    align.center.setText(kept)
    halves = {"center_px": 61.25, "slices": [3, 9], "agreement": [0.5, 0.9], "trustworthy": True}
    align.on_job(_job("align.center_halves", {"tag": "other"}, halves))
    assert align.center.text() == f"{r.center_px:.2f}"
    align.on_job(_job("align.center_halves", {"tag": "s"}, halves))
    assert align.center.text() == "61.25"
    assert "Half turns: center 61.25 px on slices 3–9" in align.estimate_out.text()
    align.on_job(_job("align.center_halves", {"tag": "s"}, {**halves, "center_px": 70.0, "trustworthy": False}))
    assert align.center.text() == "61.25" and "best agreement 0.90 at 70.00 px" in align.estimate_out.text()
    # The center estimated is the scan's: another scan's sweep does not start from it.
    win.set_context(tag=None)
    assert align.center.text() == "" == align.estimate_out.text()


def test_a_closed_window_is_deleted_as_app_exec_returns(app, scene):
    from tomo_pal.gui.window import MainWindow

    w = MainWindow(scene)
    w.show()
    w.close()
    # What app.exec() sends as it returns.
    app.sendPostedEvents(None, qt.QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(w)


def test_a_project_that_does_not_load_is_said_in_a_dialog_and_the_window_stays(app, win, monkeypatch, tmp_path):
    bad = tmp_path / "bad" / "project.toml"
    bad.parent.mkdir()
    bad.write_text("[project\n")
    said, again = [], []
    monkeypatch.setattr(prompts, "open_file", lambda *a: str(bad))
    monkeypatch.setattr(qt.QMessageBox, "warning", lambda parent, title, text: said.append(text))
    win.reopen.connect(again.append)
    win._open()
    assert len(said) == 1 and said[0].startswith(f"{bad}: ") and not again and win.isVisible()


def test_a_project_chosen_at_start_that_does_not_load_is_said_and_the_choice_asked_again(app, scene, monkeypatch, tmp_path):
    from tomo_pal.gui import app as gui_app

    bad = tmp_path / "bad" / "project.toml"
    bad.parent.mkdir()
    bad.write_text("[project\n")
    picked, asked, said = [str(bad), str(scene.path)], [], []

    def choose(box):
        asked.append(box.text())
        next(b for b in box.buttons() if b.text() == "Open…").click()

    monkeypatch.setattr(qt.QMessageBox, "exec", choose)
    monkeypatch.setattr(qt.QFileDialog, "getOpenFileName", lambda *a: (picked.pop(0), "project.toml"))
    monkeypatch.setattr(qt.QMessageBox, "warning", lambda parent, title, text: said.append(text))
    assert gui_app._choose() == str(scene.path)
    assert len(asked) == 2 and len(said) == 1 and said[0].startswith(f"{bad}: ")


def test_a_project_naming_gpus_cuda_does_not_show_opens_all_the_same(app, project, monkeypatch):
    # Nothing takes a GPU as the GUI starts: a GPU op says what it cannot take (test_dispatch).
    from tomo_pal.gui import app as gui_app

    cards = ["0000:01:00", "0000:21:00", "0000:41:00"]
    monkeypatch.setattr(gpus, "cards", lambda: cards)
    monkeypatch.setattr(gpus, "devices", lambda: cards[1:2])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    project.commit(lambda f: setattr(f.gpu, "cards", [0]))
    monkeypatch.setattr(launch.os, "execve", lambda *a: pytest.fail("re-executed"))
    assert launch.existing(project.path).path == project.path
    said = []
    monkeypatch.setattr(qt.QMessageBox, "exec", lambda box: next(b for b in box.buttons() if b.text() == "Open…").click())
    monkeypatch.setattr(qt.QFileDialog, "getOpenFileName", lambda *a: (str(project.path), "project.toml"))
    monkeypatch.setattr(qt.QMessageBox, "warning", lambda parent, title, text: said.append(text))
    assert gui_app._choose() == str(project.path) and said == []


@pytest.mark.parametrize("console", [False, True])
@pytest.mark.parametrize("argv", [["--project", "bad"], ["--bogus"]])
def test_a_start_error_is_said_on_the_console_else_in_a_message_box(app, monkeypatch, tmp_path, capsys, argv, console):
    from tomo_pal.gui import app as gui_app

    bad = tmp_path / "project.toml"
    bad.write_text("[project\n")
    argv = [str(bad) if a == "bad" else a for a in argv]
    said = []
    monkeypatch.setattr(qt.QMessageBox, "critical", lambda parent, title, text: said.append(text))
    if not console:
        # pythonw's.
        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit) as end:
        gui_app.main(argv)
    why = "cannot read project" if "--project" in argv else "unrecognized arguments: --bogus"
    told = capsys.readouterr().err if console else "".join(said)
    assert end.value.code == 2 and told.startswith("usage: tomo-pal-gui") and why in told
    assert said == [] if console else len(said) == 1


def test_the_gui_asking_its_user_for_a_new_project_refuses_an_agent_and_opens_one_project_open_made(
    app, monkeypatch, tmp_path
):
    from tomo_pal.gui import app as gui_app

    path = tmp_path / "w" / "project.toml"
    told = []

    def asked(dialog):
        with pytest.raises(TomoPalError) as e:
            _elsewhere(app, lambda: remote.call(path, "controls", {"scope": "Window"}))
        told.append(str(e.value))
        return qt.QDialog.Rejected

    with monkeypatch.context() as m:
        m.setattr(NewProjectDialog, "exec", asked)
        assert gui_app.main(["--project", str(path)]) == 1
    assert told == [
        f"the GUI on {path} waits in its New project dialog for its user to create the project: "
        "create it with project_open, and the GUI opens on it"
    ]
    with pytest.raises(remote.NoGui):
        remote.call(path, "state")
    # Made meanwhile, as project_open makes it, it is the dialog's project.
    d = NewProjectDialog(str(path))
    qt.QTimer.singleShot(100, lambda: Project.create(path, str(tmp_path / "raw"), "tomo", True))
    qt.QTimer.singleShot(10000, d.reject)
    assert d.exec() == qt.QDialog.Accepted
    assert d.project.path == path and (d.project.data.geometry.kind, d.project.data.energy) == ("tomo", Energy())


def test_open_project_closes_the_window_as_quit_does_and_starts_nothing_in_its_slot(app, scene, monkeypatch):
    from tomo_pal.gui.window import MainWindow

    w = MainWindow(scene)
    w.show()
    reopened = []
    w.reopen.connect(reopened.append)
    monkeypatch.setattr(prompts, "open_file", lambda *a: str(scene.path))
    monkeypatch.setattr(launch.os, "execve", lambda *a: pytest.fail("replaced in the slot"))
    monkeypatch.setattr(launch.subprocess, "call", lambda *a, **kw: pytest.fail("waited on in the slot"))
    w._open()
    app.sendPostedEvents(None, qt.QEvent.Type.DeferredDelete)
    assert reopened == [scene.path] and not shiboken6.isValid(w)


def test_the_gui_reopened_on_windows_is_started_apart_and_the_old_process_ends(monkeypatch):
    from tomo_pal.gui import app as gui_app

    started = []
    monkeypatch.setenv(launch.ENV, "0")
    monkeypatch.setattr(launch.subprocess, "Popen", lambda argv, env: started.append((argv, env)))
    monkeypatch.setattr(launch.subprocess, "call", lambda *a, **kw: pytest.fail("waited on"))
    monkeypatch.setattr(launch.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    with monkeypatch.context() as m:
        m.setattr(launch.os, "name", "nt")
        with pytest.raises(SystemExit) as end:
            gui_app._relaunch("p/project.toml")
    (argv, env), = started
    # The shell's GPUs still the GUI's.
    assert argv == [sys.executable, "-m", "tomo_pal.gui", "--project", "p/project.toml"] and env[launch.ENV] == "0"
    assert end.value.code == 0


@pytest.mark.parametrize("platform", ["posix", "nt"])
def test_the_gui_started_without_a_console_is_reopened_all_the_same(monkeypatch, platform):
    from tomo_pal.gui import app as gui_app

    started = []
    monkeypatch.setattr(launch.os, "name", platform)
    monkeypatch.setattr(launch.os, "execve", lambda exe, argv, env: started.append(argv))
    monkeypatch.setattr(launch.subprocess, "Popen", lambda argv, env: started.append(argv))
    monkeypatch.setattr(launch.os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    # pythonw's on Windows, a desktop launcher's elsewhere.
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit, match="^0$") if platform == "nt" else nullcontext():
        gui_app._relaunch("p/project.toml")
    assert started == [[sys.executable, "-m", "tomo_pal.gui", "--project", "p/project.toml"]]


@pytest.mark.parametrize("ends", [True, False])
def test_a_call_left_running_as_the_gui_reopens_is_logged_by_its_end_or_as_abandoned(app, project, monkeypatch, ends):
    from tomo_pal.gui import app as gui_app

    gate, relaunched = threading.Event(), []

    def stuck(ctx, p):
        """Wait for the test's gate, deaf to the cancel."""
        gate.wait(10)
        return Result()

    o = build("test.stuck", cost="instant", params=Params, result=Result, fn=stuck)
    monkeypatch.setitem(REGISTRY, o.name, o)
    monkeypatch.setattr(jobs, "CANCEL_GRACE_S", 0.5)
    monkeypatch.setattr(gui_app, "_relaunch", relaunched.append)
    runner = Runner(project, lambda q: False)
    try:
        runner.run(o.name, {}, lambda r: None)
        assert pump(app, 5, runner.running)
        runner.shutdown()
        if ends:
            threading.Timer(0.1, gate.set).start()
        gui_app._reopen(project.path, runner)
        logged = [(e["status"], e.get("error")) for e in dispatch.log_entries(project) if e["op"] == o.name]
        assert relaunched == [project.path]
        assert logged == ([("ok", None)] if ends else [("cancelled", "the GUI went on to another project")])
    finally:
        gate.set()


def test_an_agent_shows_a_tab_and_zooms_a_viewer_and_a_graph(app, win):
    st = _remote(app, win, "state")
    assert st["tab"] == win.current_tab().NAME
    assert st["context"] == {"group": win.group, "tag": win.tag, "volume": win.volume}
    assert st["tabs"]["Volume"] == {"viewers": ["z slice", "xz", "yz", "3D"], "graphs": ["focus by z"]}
    assert st["tabs"]["Export"]["graphs"] == ["histogram", "MIP z", "MIP y", "MIP x"]
    assert _remote(app, win, "show_tab", tab="Align")["tab"] == "Align" == win.current_tab().NAME
    v = win.tabs["Align"].view
    v.replace("img", np.zeros((40, 60), np.float32))
    cam = _remote(app, win, "view", tab="Align", viewer="align", zoom=3.0, center=[10.0, 20.0])
    assert cam["zoom"] == v.model.camera.zoom == 3.0 and cam["center"][1:] == [10.0, 20.0]
    cam = _remote(app, win, "view", tab="Align", viewer="align", fit=True)
    assert cam["center"][1:] == [19.5, 29.5]
    # The viewer's own buttons: the drag mode, 2D or 3D, the grid, the axes' order.
    assert (cam["mode"], cam["display"], cam["grid"], cam["order"]) == ("zoom", 2, False, [0, 1])
    cam = _remote(app, win, "view", tab="Align", viewer="align", mode="pan", display=3, grid=True, order=[1, 0])
    assert (cam["mode"], cam["display"], cam["grid"], cam["order"]) == ("pan", 3, True, [1, 0])
    assert v.pan_mode.isChecked() and v.model.dims.ndisplay == 3 and v.model.grid.enabled
    cam = _remote(app, win, "view", tab="Align", viewer="align", mode="zoom", display=2, grid=False, order=[0, 1])
    assert (cam["mode"], cam["display"], cam["grid"], cam["order"]) == ("zoom", 2, False, [0, 1])
    for bad, said in (
        ({"mode": "turn"}, "^no mode turn; modes: zoom, pan$"),
        ({"display": 4}, "^display takes 2 or 3, not 4$"),
        ({"order": [0, 0]}, r"^order takes the axes 0 to 1, each once, not \[0, 0\]$"),
    ):
        with pytest.raises(TomoPalError, match=said):
            _remote(app, win, "view", tab="Align", viewer="align", **bad)
    plot = win.tabs["Align"].plot
    plot.addCurve([0, 10], [0, 5], legend="c")
    lim = _remote(app, win, "graph", tab="Align", graph="focus", x=[1.0, 2.0], y=[-1.0, 1.0])
    assert (lim["x"], lim["y"]) == ([1.0, 2.0], [-1.0, 1.0]) and plot.getXAxis().getLimits() == (1.0, 2.0)
    assert (lim["x_log"], lim["y_log"], lim["grid"]) == (False, False, False)
    lim = _remote(app, win, "graph", tab="Align", graph="focus", reset=True)
    assert lim["x"][0] <= 0 and lim["x"][1] >= 10
    # Its toolbar's: the log axes and the grid.
    lim = _remote(app, win, "graph", tab="Align", graph="focus", y_log=True, grid=True)
    assert (lim["x_log"], lim["y_log"], lim["grid"]) == (False, True, True)
    assert plot.getYAxis().getScale() == "log" and plot.getGraphGrid() is not None
    lim = _remote(app, win, "graph", tab="Align", graph="focus", y_log=False, grid=False)
    assert (lim["y_log"], lim["grid"]) == (False, False) and plot.getYAxis().getScale() == "linear"
    with pytest.raises(TomoPalError, match="^no tab Foo; tabs: Data, Raw"):
        _remote(app, win, "show_tab", tab="Foo")
    with pytest.raises(TomoPalError, match="^Align has no graph FRC; graphs: focus$"):
        _remote(app, win, "graph", tab="Align", graph="FRC")
    with pytest.raises(TomoPalError, match="^unknown command zoom"):
        _remote(app, win, "zoom")


def test_a_command_the_gui_does_not_end_in_time_is_not_run_later_or_said_to_run_on(app, win, monkeypatch):
    from tomo_pal.gui import remote as gui_remote

    monkeypatch.setattr(remote, "TIMEOUT_S", 0.2)
    win.show_tab("Data")
    out = {}

    def call(cmd, **args):
        try:
            out[cmd] = remote.call(win.project.path, cmd, args)
        except TomoPalError as e:
            out[cmd] = str(e)

    # The Qt thread busy past the wait: the command does not run once it is free.
    t = threading.Thread(target=call, args=("show_tab",), kwargs={"tab": "Raw"})
    t.start()
    t.join(10)
    pump(app, 0.3)
    assert out["show_tab"] == "the GUI was busy for 0.2 s: show_tab was not run"
    assert win.current_tab().NAME == "Data"
    # Started in time and running past it.
    monkeypatch.setitem(gui_remote.COMMANDS, "state", lambda win: time.sleep(0.5))
    _elsewhere(app, lambda: call("state"))
    assert out["state"] == "state still runs in the GUI after 0.2 s: see what it left before asking again"


def test_an_agent_selects_a_tree_item_as_a_click_does(app, win):
    st = _remote(app, win, "select", kind="volume", value="v.h5")
    assert st["tab"] == "Volume" and st["context"] == {"group": "m", "tag": "s", "volume": "v.h5"}
    assert [win.tree.current()] == [_key(i) for i in win.treeProject.selectedItems()] == [("volume", "v.h5")]
    win.set_context(volume=None)
    # Selected already, it is selected again.
    assert _remote(app, win, "select", kind="volume", value="v.h5")["context"]["volume"] == "v.h5"
    st = _remote(app, win, "select", kind="group", value="m")
    assert st["context"] == {"group": "m", "tag": "s", "volume": "v.h5"}
    assert [_key(i) for i in win.treeProject.selectedItems()] == [("group", "m")]
    with pytest.raises(TomoPalError, match="^the project tree has no volume w.h5; volumes: v.h5, s.h5$"):
        _remote(app, win, "select", kind="volume", value="w.h5")


def test_a_tree_name_too_long_for_the_dock_is_cut_in_its_middle_and_whole_in_its_tooltip(win):
    """Volumes of one scan differ at their names' ends."""
    assert win.treeProject.textElideMode() == qt.Qt.ElideMiddle
    items = [i for i in win.tree._items() if _key(i) is not None]
    assert items and all(i.toolTip(0) == i.text(0) for i in items)


def test_coolwarm_is_among_the_colormaps_a_layer_can_take():
    from napari.utils.colormaps import AVAILABLE_COLORMAPS

    AVAILABLE_COLORMAPS.pop("coolwarm", None)  # napari makes it only when first asked for by name
    colormaps.register()
    assert {"coolwarm", "hsv_r2g", "hsv_r2b"} <= set(AVAILABLE_COLORMAPS)


def test_the_tree_lists_the_artifacts_in_a_series_folder_too(win):
    art = win.project.work_dir / "artifacts"
    (art / "s_repeats").mkdir(parents=True, exist_ok=True)
    for path in (art / "a.h5", art / "s_repeats" / "s_repeat_b.h5"):
        h5py.File(path, "w").close()
    win.tree.refresh()
    assert {"artifacts/a.h5", "artifacts/s_repeats/s_repeat_b.h5"} <= set(win.tree.keys("artifact"))


def test_an_agent_is_refused_a_viewer_or_graph_that_shows_nothing(app, win):
    with pytest.raises(TomoPalError, match="^Align's viewer align shows nothing yet$"):
        _remote(app, win, "view", tab="Align", viewer="align", zoom=2.0)
    with pytest.raises(TomoPalError, match="^Align's graph focus shows nothing yet$"):
        _remote(app, win, "graph", tab="Align", graph="focus", reset=True)


def test_status_names_how_each_field_was_decided_and_the_next_tab_and_why(scene):
    g = scene.data.group[0]
    st = status.status(scene, None)
    assert (st.next_tab, st.next_why) == ("Data", "pick or make a group")
    st = status.status(scene, g)
    assert status.source(scene.data.find_scan("s"), "center_px") == "file" and st.centers == (1, 1)
    assert (st.next_tab, st.next_why) == ("Batch", "reconstruct a volume")
    (scene.work_dir / "fig.png").write_bytes(b"")
    assert status.status(scene, g).roll is None
    decide = {"field": "roll_deg", "value": -0.2, "evidence": ["fig.png"], "method": "focus"}
    dispatch.run("geometry.decide", decide, project=scene, caller="mcp")
    geo = scene.data.geometry
    assert status.source(geo, "roll_deg") == "agent" and [d.field for d in status.unconfirmed(geo)] == ["roll_deg"]
    assert status.source(geo, "tilt_deg") == "file" and status.status(scene, g).roll == "agent"
    dispatch.run("geometry.decide", decide, project=scene, caller="gui")
    geo = scene.data.geometry
    assert status.source(geo, "roll_deg") == "focus" and not status.unconfirmed(geo)
    scene.commit(lambda f: setattr(f.geometry, "tilt_deg", None))
    assert status.status(scene, scene.data.group[0]).next_why == "decide tilt"
    # A tomo project has no tilt to wait for.
    scene.commit(lambda f: setattr(f.geometry, "kind", "tomo"))
    assert status.status(scene, scene.data.group[0]).next_tab == "Batch"
    scene.commit(lambda f: setattr(f.geometry, "kind", "lamino"))
    scene.commit(lambda f: setattr(f.geometry, "tilt_deg", 20.0))
    scene.commit(lambda f: setattr(f.find_scan("s"), "center_px", None))
    st = status.status(scene, scene.data.group[0])
    assert (st.next_why, st.centers) == ("decide scan s's center", (0, 1))
    scene.commit(lambda f: setattr(f.geometry, "tilt_deg", None))
    st = status.status(scene, scene.data.group[0])
    assert (st.next_tab, st.next_why) == ("Align", "decide scan s's center and tilt")


def test_a_groups_finals_are_the_volumes_the_project_records_for_its_scans(scene):
    g = scene.data.group[0]
    assert status.finals(scene, g) == (0, 1)
    dispatch.run("recon.adopt", {"tag": "s", "volume": "v.h5"}, project=scene, caller="cli")
    assert status.finals(scene, g) == (1, 1)
    assert (status.status(scene, g).next_tab, status.status(scene, g).next_why) == ("Volume", "read the z band")
    # Another center leaves it the scan's final until one is made at it.
    scene.commit(lambda f: setattr(f.find_scan("s"), "center_px", 65.0))
    assert status.finals(scene, g) == (1, 1)
    (scene.work_dir / "v.h5").unlink()
    assert status.finals(scene, g) == (0, 1)


def test_the_status_bar_shows_the_projects_roll_and_confirm_decides_it_again(app, win, monkeypatch):
    win.set_context(tag="s")
    win._status()
    assert win.labelRoll.text() == "roll: <span style='color:#777'>undecided</span>"
    (win.project.work_dir / "fig.png").write_bytes(b"")
    decide = {"field": "roll_deg", "value": -0.2325, "evidence": ["fig.png"], "method": "focus"}
    dispatch.run("geometry.decide", decide, project=win.project, caller="mcp")
    win._status()
    assert win.labelRoll.text() == "roll: -0.23° <span style='color:#b60'>(agent)</span>"
    assert not win.pushButtonConfirm.isHidden()
    ran = []
    monkeypatch.setattr(win.runner, "run", lambda op, p, done, channel=None, failed=None: ran.append((op, p)))
    win._confirm()
    assert ran == [("geometry.decide", {**decide, "note": ""})]


def test_the_scan_in_view_has_its_range_checked_once_for_every_tab(app, win, monkeypatch):
    ran, run = [], win.runner.run
    monkeypatch.setattr(win.runner, "run", lambda op, *a, **kw: (ran.append(op), run(op, *a, **kw))[1])
    win.set_context(tag=None)
    win.set_context(tag="s")
    raw, align = win.tabs["Raw"], win.tabs["Align"]
    assert pump(app, 10, lambda: raw.range.text() and align._turn is not None)
    assert ran.count("raw.range_check") == 1 and f"{align._turn} turn: " in raw.range.text()


def test_a_scan_gone_from_the_project_leaves_the_view_as_every_tab_is_told(app, win, monkeypatch):
    win.set_context(tag="s")
    heard, dropped = [], []
    for tab in win.tabs.values():
        monkeypatch.setattr(tab, "on_context", lambda tab=tab: heard.append((tab.NAME, win.tag)))
    monkeypatch.setattr(win.runner, "supersede", dropped.append)
    # A result or an artifact of a scan the project has no more leaves the scan in view.
    win.set_context(tag="gone")
    assert (win.group, win.tag) == ("m", "s") and not heard
    win.project.commit(lambda f: f.scan.clear())
    win.on_project()
    assert (win.group, win.tag) == ("m", None)
    # Each once as the view changes; Batch's again as the project does.
    assert heard[: len(win.tabs)] == [(name, None) for name in win.tabs] and "raw-range" in dropped


def test_a_measured_angle_that_rounds_to_zero_reads_unsigned(win):
    tab = win.tabs["Raw"]
    turn = dict(nproj=801, last_deg=360.0, step_deg=0.45, step_spread_deg=0.0, kind="full", turn_index=800)
    tab.on_turn(RangeResult(first_deg=-0.001, warnings=[], **turn))
    tab._flow(TiltFlowResult(
        tilt_deg=19.999, tilt_sigma_deg=0.1, roll_deg=-0.001, roll_sigma_deg=0.1,
        axis_px=1009.0, axis_sigma_px=1.0, pairs=[], decided_tilt_deg=None,
    ))
    assert "0.00° to 360.00°" in tab.range.text() and "roll 0.00°" in tab.flow_out.text()
    assert "-0.00" not in tab.range.text() + tab.flow_out.text()


def test_an_instant_op_shows_its_figure_and_a_job_its_end(app, win):
    win.set_context(tag="s", volume="v.h5")
    dialog = RunOpDialog(win, "volume.slice")
    assert dialog.form().values() == {"volume": "v.h5"}
    dialog._run()
    assert pump(app, 20, lambda: dialog.caption.text())
    assert "Saved as artifacts/figures/" in dialog.caption.text()
    ended = []
    win.jobs.ended.connect(ended.append)
    st = win.runner.submit("export.bin", {"volume": "v.h5"})
    assert st is not None
    assert pump(app, 60, lambda: ended)
    assert ended[0].id == st.id and ended[0].status == "done"
    rows = [win.jobs.table.item(r, 0).text() for r in range(win.jobs.table.rowCount())]
    assert st.id in rows
    t = win.jobs.table
    assert t.columnWidth(0) >= t.sizeHintForColumn(0) > t.horizontalHeader().defaultSectionSize()
    dialog.close()


def test_an_op_dialogs_run_leaves_another_dialogs_call_running(app, win, monkeypatch):
    started, gate, asked = threading.Event(), threading.Event(), []

    def run(name, params, *, cancel, **kw):
        """The first call waits for the gate or its cancel."""
        if not started.is_set():
            started.set()
            while not (gate.is_set() or cancel.is_cancelled()):
                time.sleep(0.01)
            if cancel.is_cancelled():
                raise TomoPalError("cancelled")
        return Result()

    monkeypatch.setattr(dispatch, "run", run)
    monkeypatch.setattr(qt.QMessageBox, "question", lambda *a: asked.append(a[-1]) or qt.QMessageBox.Yes)
    first, second = RunOpDialog(win, "log.tail"), RunOpDialog(win, "log.tail")
    first.run.click()
    assert started.wait(10)
    second.run.click()
    gate.set()
    shown = json.dumps(Result().model_dump(mode="json"), indent=1)
    assert pump(app, 10, lambda: first.text.toPlainText() == shown == second.text.toPlainText())
    assert asked == []
    # Its own next run asks, as a click's call does.
    gate.clear()
    started.clear()
    first.run.click()
    assert started.wait(10)
    first.run.click()
    gate.set()
    assert asked == ["log.tail is still running. Cancel it?"]
    first.close()
    second.close()


def test_the_op_dialog_opens_on_its_first_op_when_the_project_refuses_the_one_asked(app, win):
    assert REGISTRY["chem.fit"].refusal(win.project.data) is not None
    dialog = RunOpDialog(win, win.tabs["Chemistry"].default_op)
    assert dialog.combo.currentIndex() == 0 and dialog.doc.text() == REGISTRY[dialog._names[0]].doc.strip()
    dialog.close()


def test_an_op_dialog_closed_is_deleted_and_hears_no_more_jobs(app, win):
    heard = lambda: win.jobs.receivers(qt.SIGNAL("ended(PyObject)"))  # noqa: E731
    before = heard()
    dialog = RunOpDialog(win, None)
    dialog.show()
    assert heard() == before + 1
    dialog.close()
    app.sendPostedEvents(None, qt.QEvent.Type.DeferredDelete)
    assert not shiboken6.isValid(dialog) and heard() == before
    # A call it left running answers no one.
    dialog._show("volume.focus_by_z", FocusResult(shape=(1, 1, 1), step=1, peak_z=0, peak_focus=1.0, band=(0, 0), air=[], wrap=None))


def test_the_log_dock_reads_only_the_lines_it_keeps_of_a_long_log(app, scene, monkeypatch):
    from tomo_pal.gui import docks

    path = dispatch.log_path(scene)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = lambda i: json.dumps({"ts": "2026-01-01T00:00:00.000", "caller": "cli", "op": f"op{i}", "status": "ok"})  # noqa: E731
    path.write_text("".join(entry(i) + "\n" for i in range(20000)) + '{"op": "half')
    read = []

    class Counted(io.FileIO):
        def read(self, n=-1):
            read.append(len(b := super().read(n)))
            return b

    monkeypatch.setattr(docks, "open", lambda p, mode: Counted(p), raising=False)
    log = docks.LogWidget(scene)
    lines = log.toPlainText().splitlines()
    assert len(lines) == 2000 and " op18000 " in lines[0] and " op19999 " in lines[-1]
    assert sum(read) < path.stat().st_size / 3  # the tenth it keeps, found then read
    # It follows from there: the line being written shows once whole.
    with open(path, "a") as f:
        f.write('"}\n')
    log.poll()
    assert log.toPlainText().splitlines()[-1].split()[0] == "half"


def test_the_jobs_dock_says_once_that_the_jobs_do_not_list_and_tells_none_old_once_they_do(app, win, monkeypatch):
    from tomo_pal.gui.docks import JobsWidget

    old, new = _job("recon.run", {}, {}, id="old"), _job("recon.run", {}, {}, id="new")
    listed = [old]

    def list_(project):
        if listed is None:
            raise OSError("state.json: unreadable")
        return list(listed)

    monkeypatch.setattr(jobs, "list_", list_)
    bar, heard = win.statusBar(), []
    win.jobs.poll()
    listed = None
    win.jobs.poll()
    assert bar.currentMessage() == "Jobs: OSError: state.json: unreadable"
    bar.clearMessage()
    win.jobs.poll()
    assert bar.currentMessage() == ""
    # A dock made while they do not list tells no job that ended before it could.
    late = JobsWidget(win.project, win)
    late.timer.stop()
    late.ended.connect(heard.append)
    listed = [old]
    late.poll()
    listed = [old, new]
    late.poll()
    assert [st.id for st in heard] == ["new"]
    # Said again when they stop listing again.
    win.jobs.poll()
    listed = None
    win.jobs.poll()
    assert bar.currentMessage() == "Jobs: OSError: state.json: unreadable"


def test_the_jobs_dock_floated_says_on_the_windows_status_bar(app, win, monkeypatch):
    win.dockJobs.setFloating(True)
    pump(app, 0.1)
    assert win.jobs.window() is win.dockJobs
    bar = win.statusBar()
    win.jobs.table.clearSelection()
    win.jobs.cancel.click()
    assert bar.currentMessage() == "Jobs: select a job to cancel"
    monkeypatch.setattr(jobs, "list_", lambda project: (_ for _ in ()).throw(OSError("state.json: unreadable")))
    win.jobs.poll()
    assert bar.currentMessage() == "Jobs: OSError: state.json: unreadable"


def test_the_jobs_dock_shows_an_mcp_call_while_it_runs_and_cancels_it(app, win, project, held):
    h = held(project, "mcp")
    t = win.jobs.table

    def row():
        cells = [[t.item(r, c).text() for c in range(t.columnCount())] for r in range(t.rowCount())]
        return next((r for r in cells if "test.hold" in r[0]), None)

    # Listed at 0% from its start, then at its first report.
    assert pump(app, 10, lambda: row() is not None and row()[-1] == "holding")
    assert row()[1:] == ["running", "50%", "", "", "holding"]
    t.selectRow(next(r for r in range(t.rowCount()) if "test.hold" in t.item(r, 0).text()))
    win.jobs.cancel.click()
    h.join(10)
    assert isinstance(h.raised, dispatch.Cancelled)
    assert pump(app, 10, lambda: row() is None)


def test_a_job_resubmitted_on_a_done_jobs_params_shows_that_job_until_its_input_changes(app, win):
    old = time.time() - 60
    for f in win.project.work_dir.rglob("*"):
        os.utime(f, (old, old))
    win.set_context(tag="s", volume="v.h5")
    ended = []
    win.jobs.ended.connect(ended.append)
    win.tabs["Volume"].bin()
    assert pump(app, 60, lambda: ended) and ended[0].status == "done"
    first = ended[0].id
    win.tabs["Volume"].bin()
    assert pump(app, 5, lambda: len(ended) == 2) and ended[1].id == first
    assert win.statusBar().currentMessage() == f"export.bin: job {first} ran these params; its result is shown"
    # The dialog holds the id before the job's end is polled.
    dialog = RunOpDialog(win, "export.bin")
    dialog._run()
    assert pump(app, 5, lambda: len(ended) == 3) and ended[2].id == dialog._job == first
    assert f'"id": "{first}"' in dialog.text.toPlainText()
    assert [st.id for st in jobs.list_(win.project)] == [first]
    os.utime(win.project.work_dir / "v.h5")
    failed = []
    win.runner.failed.connect(lambda op, m: failed.append(m))
    out = jobs.list_(win.project)[0].params["out"]
    with prompts.answering([False], win.project) as asked:
        assert win.runner.submit("export.bin", {"volume": "v.h5"}) is None
    assert [q["question"] for q in asked] == [f"{out} exists. Replace it?"]
    assert failed == [f"out: {out} exists; pass overwrite to replace it"]
    dialog.close()


@pytest.mark.gpu
def test_a_batch_row_whose_final_exists_reads_so_and_a_rerun_shows_the_job_that_made_it(app, win):
    old = time.time() - 60
    for f in win.project.work_dir.rglob("*"):
        os.utime(f, (old, old))
    win.set_context(tag="s")
    tab = win.tabs["Batch"]
    tab.refresh()
    assert tab.table.item(0, 6).text() == "to make"
    ended = []
    win.jobs.ended.connect(ended.append)
    tab.table.selectRow(0)
    tab.run_selected()
    assert pump(app, 120, lambda: ended) and ended[0].status == "done"
    first = ended[0].id
    tab.refresh()
    assert [tab.table.item(0, c).text() for c in (1, 6)] == ["64.50", "exists"]
    assert status.finals(win.project, win.find_group()) == (1, 1)
    tab.table.selectRow(0)
    tab.run_selected()
    assert pump(app, 5, lambda: len(ended) == 2) and ended[1].id == first
    assert win.statusBar().currentMessage() == f"recon.run: job {first} ran these params; its result is shown"


def test_a_batch_row_whose_final_a_job_is_writing_reads_that_jobs_status(app, win):
    win.set_context(tag="s")
    win.show_tab("Batch")
    tab = win.tabs["Batch"]
    pump(app, 0.1)
    assert tab.table.item(0, 6).text() == "to make"
    out = dispatch.resolve(REGISTRY["recon.run"], {"tag": "s"}, win.project).out
    # The agent's job, which this window did not submit.
    d = jobs.jobs_dir(win.project) / "j"
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(d)])
    try:
        d.mkdir(parents=True)
        st = JobState(
            id="j", project=str(win.project.path), op="recon.run", params={"tag": "s", "out": out}, caller="mcp",
            gpu=0, status="running", created="", pid=sleeper.pid,
        )
        jobs._write(d, st)
        assert pump(app, 3, lambda: tab.table.item(0, 6).text() == "running")
    finally:
        sleeper.kill()
        sleeper.wait()
    # Its process gone, it failed.
    assert pump(app, 3, lambda: tab.table.item(0, 6).text() == "to make")


def test_a_batch_row_a_submit_would_be_refused_for_names_the_job_reading_its_final(app, win):
    win.set_context(tag="s")
    win.show_tab("Batch")
    tab = win.tabs["Batch"]
    pump(app, 0.1)
    out = dispatch.resolve(REGISTRY["recon.run"], {"tag": "s"}, win.project).out
    at = {"project": str(win.project.path), "caller": "mcp", "gpu": None, "created": ""}
    reader = JobState(id="j", op="export.bin", params={"volume": out, "out": out + ".bin.h5"}, status="queued", **at)
    tab._jobs([reader])
    assert tab.table.item(0, 6).text() == f"job j is reading {os.path.basename(out)}"
    tab._jobs([reader.model_copy(update={"status": "done"})])
    assert tab.table.item(0, 6).text() == "to make"


def test_a_batch_refresh_reads_the_project_once_and_says_what_it_could_not_read(app, win, monkeypatch):
    win.set_context(tag="s")
    win.show_tab("Batch")
    tab = win.tabs["Batch"]
    pump(app, 0.1)
    out = dispatch.resolve(REGISTRY["recon.run"], {"tag": "s"}, win.project).out
    at = {"project": str(win.project.path), "caller": "mcp", "gpu": None, "created": ""}
    # Jobs whose reads are told from the project's file: its scan's.
    readers = [
        JobState(id=f"j{i}", op="recon.run", params={"tag": "s", "out": f"{out}.{i}.h5"}, status="queued", **at)
        for i in range(3)
    ]
    reload, n = type(win.project).reload, []
    monkeypatch.setattr(type(win.project), "reload", lambda self: n.append(1) or reload(self))
    tab.refresh()
    # One read of it for the row, its defaults and its output's name.
    assert len(n) == 1
    del n[:]
    tab._jobs(readers)
    # No more for the jobs or the row's clash with them.
    assert len(n) == 1 and tab.table.item(0, 6).text() == "to make"
    # A refresh the jobs' poll asked for says what it could not read, as any.
    monkeypatch.setattr(jobs, "held", lambda *_: (_ for _ in ()).throw(OSError("Stale file handle")))
    tab._jobs([])
    assert win.statusBar().currentMessage() == "Batch: OSError: Stale file handle"


def test_a_batch_row_names_a_whole_volume_the_project_does_not_record_and_adopt_records_it(app, win):
    win.set_context(tag="s")
    win.show_tab("Batch")
    tab, says = win.tabs["Batch"], win.statusBar().currentMessage
    pump(app, 0.1)
    out = dispatch.resolve(REGISTRY["recon.run"], {"tag": "s"}, win.project).out
    name, g = os.path.basename(out), win.find_group()
    # Scan s's volume made before finals were recorded, but of another bin: no final, nothing to adopt.
    with open(out, "wb") as f:
        f.write((win.project.work_dir / "v.h5").read_bytes())
    with h5py.File(out, "r+") as f:
        f["tomo_pal/provenance"].attrs["bin"] = 4
    tab.refresh()
    assert tab.table.item(0, 6).text() == "not a final volume: is of scan s at bin 4, not scan s at bin 2"
    tab.table.selectRow(0)
    by_hand(tab.adopt_selected)
    assert says() == "Batch: skipped s: see the state column"
    with h5py.File(out, "r+") as f:
        f["tomo_pal/provenance"].attrs["bin"] = 2
    tab.refresh()
    assert tab.table.item(0, 6).text() == "not recorded" and status.finals(win.project, g) == (0, 1)
    tab.table.selectRow(0)
    by_hand(tab.adopt_selected)
    assert pump(app, 5, lambda: tab.table.item(0, 6).text() == "exists")
    assert says() == f"Batch: {name} recorded as scan s's final volume" and status.finals(win.project, g) == (1, 1)
    # The record changed outside the app: no final, and why.
    with h5py.File(out, "r+") as f:
        depth = f["exchange/data"].shape[0]
        f["tomo_pal/provenance"].attrs.update(z0=1, whole_depth=depth + 2)
    tab.refresh()
    assert tab.table.item(0, 6).text() == f"not a final volume: holds {depth} of the volume's {depth + 2} slices"
    assert status.finals(win.project, g) == (0, 1)


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX modes, as a user they bind")
def test_batch_says_on_its_gpu_badge_that_the_gpu_locks_have_no_place(app, win, tmp_path, monkeypatch):
    win.set_context(tag="s")
    win.show_tab("Batch")
    tab = win.tabs["Batch"]
    pump(app, 0.1)
    theirs = tmp_path / "lock"
    theirs.mkdir(mode=0o555)
    monkeypatch.setenv("TOMO_PAL_GPU_LOCK_DIR", str(theirs / "tomo-pal"))
    monkeypatch.setattr(dispatch, "allowed_gpus", lambda p: [1])
    # As its timer calls it: nothing leaves the slot.
    tab._locks()
    assert f"GPUs: {theirs / 'tomo-pal'} cannot be made (Permission denied)" in tab.gpus.text()
    assert "install -d -m 1777" in tab.gpus.text()


def test_the_batch_state_column_still_fills_the_table_after_a_refresh(app, win):
    win.set_context(tag="s")
    win.show_tab("Batch")
    tab = win.tabs["Batch"]
    pump(app, 0.1)
    tab.refresh()
    pump(app, 0.1)
    h = tab.table.horizontalHeader()
    state = h.count() - 1
    assert h.sectionViewportPosition(state) + h.sectionSize(state) == tab.table.viewport().width()


def test_batch_says_when_no_scan_is_selected_and_copies_no_command_without_a_gpu(app, win):
    win.set_context(tag="s")
    win.show_tab("Batch")
    tab, says, clip = win.tabs["Batch"], win.statusBar().currentMessage, qt.QApplication.clipboard()
    pump(app, 0.1)
    clip.setText("before")
    for press in (tab.run_selected, tab.copy):
        win.statusBar().clearMessage()
        by_hand(press)
        assert says() == "Batch: select scans"
    win.jobs.table.clearSelection()
    win.jobs.cancel.click()
    assert says() == "Jobs: select a job to cancel"
    win.project.commit(lambda f: setattr(f.gpu, "cards", [1, 3]))
    win.on_project()
    tab.table.selectRow(0)
    by_hand(tab.copy)
    assert says() == "Batch: 1 commands for GPU 1 copied" and " --gpu 1 recon.run " in clip.text()
    # The command reads the params it runs from a file a shell takes as it is.
    params = win.project.work_dir / "batch" / "s.json"
    assert str(params) in clip.text() and json.loads(params.read_text(encoding="utf-8"))["tag"] == "s"
    # gpu.cards emptied: no GPU to name, and a command naming none would run on none.
    win.project.commit(lambda f: setattr(f.gpu, "cards", []))
    win.on_project()
    clip.setText("before")
    tab.table.selectRow(0)
    by_hand(tab.copy)
    assert says() == "Batch: no GPU to copy commands for: the project names none (gpu.cards)" and clip.text() == "before"


def test_batch_sets_the_projects_gpus_by_its_checkboxes_every_one_when_all_are(app, scene, monkeypatch):
    from tomo_pal.gui.window import MainWindow

    monkeypatch.setattr(dispatch, "process_gpus", lambda: [1, 0])
    monkeypatch.setattr(gpus, "cards", lambda: ["0000:01:00", "0000:21:00"])
    w = MainWindow(scene)
    w.show()
    try:
        w.show_tab("Batch")
        tab, says = w.tabs["Batch"], w.statusBar().currentMessage
        pump(app, 0.2)
        assert list(tab.cards) == [0, 1] and all(b.isChecked() for b in tab.cards.values())
        tab.cards[1].click()
        assert pump(app, 10, lambda: w.project.data.gpu.cards == [0]) and not tab.cards[1].isChecked()
        # None checked would leave its GPU ops none to take.
        tab.cards[0].click()
        assert pump(app, 2, lambda: says() == "Batch: the project keeps one GPU at least")
        assert tab.cards[0].isChecked() and w.project.reload().gpu.cards == [0]
        tab.cards[1].click()
        assert pump(app, 10, lambda: w.project.data.gpu.cards is None)
        # All this process may take, of a machine with a card more: those, not every one.
        monkeypatch.setattr(gpus, "cards", lambda: ["0000:01:00", "0000:21:00", "0000:41:00"])
        tab.cards[1].click()
        assert pump(app, 10, lambda: w.project.data.gpu.cards == [0])
        tab.cards[1].click()
        assert pump(app, 10, lambda: w.project.data.gpu.cards == [0, 1])
    finally:
        w.close()
        pump(app, 0.2)


def selected(table: qt.QTableWidget) -> list[str]:
    return [table.item(i.row(), 0).text() for i in table.selectionModel().selectedRows()]


def test_a_table_filled_again_keeps_its_selected_and_current_rows_by_their_first_cell(app):
    t = qt.QTableWidget(0, 2)
    t.setSelectionBehavior(qt.QAbstractItemView.SelectRows)

    def rows(*keys):
        return [[qt.QTableWidgetItem(k), qt.QTableWidgetItem("")] for k in keys]

    fill(t, rows("j2", "j1"))
    t.selectRow(1)
    # A job submitted, newest first.
    fill(t, rows("j3", "j2", "j1"))
    assert selected(t) == ["j1"] and t.currentRow() == 2
    fill(t, rows("j3", "j2"))
    assert selected(t) == [] and t.currentRow() == -1


def test_the_data_table_keeps_its_selected_folder_as_it_is_filled_again_sorted(app, win):
    tab = win.tabs["Data"]
    keys = ("raw", "tag", "kind", "n", "frames_per_angle", "n_flat", "range_deg", "speed_dps", "exptime_s", "energy_ev")
    tab._found = [{**dict.fromkeys(keys), "raw": raw, "tag": raw, "imported": []} for raw in ("c", "a", "b")]
    tab._fill()
    tab.table.sortByColumn(0, qt.Qt.AscendingOrder)
    tab.table.selectRow(1)
    assert [r[0] for r in tab._rows()] == ["b"]
    tab._fill()
    assert [r[0] for r in tab._rows()] == ["b"]


def _found(raw, tag, imported=()):
    """A folder as scan.discover lists it."""
    keys = ("kind", "n", "frames_per_angle", "n_flat", "range_deg", "speed_dps", "exptime_s", "energy_ev")
    return {**dict.fromkeys(keys), "raw": raw, "tag": tag, "imported": list(imported)}


def _pressed(tab, text):
    next(b for b in tab.controls.findChildren(qt.QPushButton) if b.text() == text).click()


def test_assign_selected_without_a_group_named_asks_its_name_and_ungroups_nothing(app, win, monkeypatch):
    tab, ran = win.tabs["Data"], []
    monkeypatch.setattr(tab, "run", lambda op, params, done=None, **kw: ran.append((op, params)))
    tab._found = [_found("a", "s", ["s"])]
    tab._fill()
    tab.table.selectRow(0)
    tab.group.setText(" ")
    _pressed(tab, "Assign selected")
    assert not ran and win.statusBar().currentMessage() == "Data: name the group"
    tab.group.setText(" m2 ")
    _pressed(tab, "Assign selected")
    _pressed(tab, "Ungroup selected")
    assert ran == [("scan.assign_group", {"tags": ["s"], "group": g}) for g in ("m2", None)]


def test_a_tag_typed_for_a_folder_stays_as_the_data_table_is_filled_again(app, win):
    import PySide6.QtTest

    tab = win.tabs["Data"]
    win.show_tab("Data")
    pump(app, 0.5)

    def tags():
        return {tab.table.item(r, 0).text(): tab.table.item(r, 1).text() for r in range(tab.table.rowCount())}

    def cell(raw):
        return next(tab.table.item(r, 1) for r in range(tab.table.rowCount()) if tab.table.item(r, 0).text() == raw)

    tab._found = [_found("a", "a"), _found("b", "b", ["s"])]
    tab._fill()
    cell("a").setText("mine")
    # The project changes, or another folder's import ends and the folders are listed again.
    tab.on_project()
    tab._found = [_found("a", "a"), _found("b", "b", ["s"]), _found("c", "c")]
    tab._fill()
    assert tags() == {"a": "mine", "b": "s", "c": "c"}
    # A cell being edited keeps its editor: the table is filled once it closes.
    tab.table.editItem(cell("c"))
    editor = tab.table.viewport().findChild(qt.QLineEdit)
    editor.setText("typing")
    tab._found = [_found("a", "a", ["other"]), _found("b", "b", ["s"]), _found("c", "c")]
    tab.on_project()
    assert shiboken6.isValid(editor) and editor.isVisible() and tags()["a"] == "mine"
    PySide6.QtTest.QTest.keyClick(editor, qt.Qt.Key_Return)
    pump(app, 0.1)
    # Imported, a folder shows the tag it was imported under.
    assert tags() == {"a": "other", "b": "s", "c": "typing"}


def test_a_folder_imported_under_several_tags_is_grouped_and_put_in_series_with_all_of_them(app, win, monkeypatch):
    tab, ran = win.tabs["Data"], []
    monkeypatch.setattr(tab, "run", lambda op, params, done=None, **kw: ran.append((op, params)))
    tab._found = [_found("a", "a", ["s", "s_bin4"]), _found("b", "b", ["t"]), _found("c", "c")]
    tab._fill()
    tab.table.sortByColumn(0, qt.Qt.AscendingOrder)
    tab.table.selectAll()
    tab.assign("m2")
    tab.in_series("e")
    tags = ["s", "s_bin4", "t"]
    assert ran == [("scan.assign_group", {"tags": tags, "group": "m2"}), ("energy.series", {"tags": tags, "series": "e"})]


def _sweep_result():
    """A sweep of four 8×8 candidates, 65 best and 63 its rival."""
    rival = Rival(index=0, center_px=63.0, prominence=1.0, deficit=0.01)
    return SweepResult(
        center_from="params",
        tilt_deg=20.0,
        bin=2,
        slice=3,
        scored=(3, 3),
        depth=8,
        candidates_px=[63.0, 64.0, 65.0, 66.0],
        focus=[1.0, 0.5, 1.01, 0.9],
        verdict=Verdict(kind="ambiguous", index=2, center_px=65.0, rivals=[rival]),
    ).with_arrays(frames=np.random.default_rng(0).random((4, 8, 8), dtype="f4"))


def _ambiguous_sweep(app, win):
    """Align showing `_sweep_result`, of the scan in view."""
    r = _sweep_result()
    win.show_tab("Align")
    at = win.tabs["Align"]
    at._show_sweep({"tag": win.tag}, r)
    pump(app, 0.1)
    return at, r.arrays["frames"]


def _click(view, y, x, drag=0):
    """A left click at world (y, x) on `view`'s canvas, released `drag` px right."""
    canvas = view.qt_viewer.canvas
    at = (canvas.view.transform * canvas.view.scene.transform).map([x, y])[:2]
    press = MouseEvent("mouse_press", pos=at, button=1)
    canvas._on_mouse_press(press)
    for dx in range(1, drag + 1):
        canvas._on_mouse_move(MouseEvent("mouse_move", pos=at + [dx, 0], button=1, press_event=press))
    canvas._on_mouse_release(MouseEvent("mouse_release", pos=at + [drag, 0], button=1, press_event=press))


def framed(view):
    """The labels whose tiles are framed."""
    labels, frames = view.model.layers["labels"], view.model.layers["frames"]
    return [t for t, c in zip(labels.features["label"], frames.edge_color) if c[3] > 0]


def test_an_ambiguous_sweep_shows_every_candidate_to_pick_by_eye(app, win):
    at, frames = _ambiguous_sweep(app, win)
    # One layer, a candidate on the slider at a time, the best first, all on its window.
    model = at.view.model
    assert names(at.view) == ["sweep"] and model.layers["sweep"].data.shape == (4, 8, 8)
    assert tuple(model.layers["sweep"].contrast_limits) == window(frames[2])
    assert model.dims.current_step[0] == 2 and model.text_overlay.text == "center 65.00 px (best)"
    assert at._picked("center_px") == 65.0


def test_the_sweep_asks_the_binning_set_and_says_the_one_it_read_at(app, win, monkeypatch):
    calls = []
    monkeypatch.setattr(win.runner, "run", lambda op, p, done, channel=None, failed=None: calls.append((op, p)))
    win.show_tab("Align")
    win.set_context(tag="s")
    at = win.tabs["Align"]
    assert at.bin.text() == "auto"
    at.sweep()
    at.bin.setValue(4)
    at.sweep()
    assert [p["bin"] for op, p in calls if op == "align.center_sweep"] == [None, 4]
    at, _ = _ambiguous_sweep(app, win)
    assert "center 65.00 px on slice 3 at bin 2, tilt 20°" in at.verdict.text()


def test_the_slider_or_a_click_on_the_plot_picks_a_sweep_candidate(app, win):
    at, frames = _ambiguous_sweep(app, win)
    model = at.view.model
    model.dims.set_current_step(0, 0)
    assert at._picked("center_px") == 63.0 and model.text_overlay.text == "center 63.00 px (rival)"
    assert at.plot._getMarker("picked").getXPosition() == 63.0
    at._clicked({"event": "mouseClicked", "x": 65.9})
    assert at._picked("center_px") == 66.0 and model.dims.current_step[0] == 3
    # The decision cites the candidate as shown.
    cited = PILImage.open(win.project.work_dir / at._candidate(66.0))
    assert np.array_equal(np.asarray(cited), to_u8(frames[3], window(frames[2])))


def test_a_graphs_markers_are_named_in_its_title_not_on_the_plot_where_close_ones_overlap(app, win):
    at, _ = _ambiguous_sweep(app, win)
    vt = win.tabs["Volume"]
    r = FocusResult(shape=(150, 8, 8), step=1, peak_z=70, peak_focus=1.0, band=(70, 149), air=[], wrap=None)
    vt._show_focus({"volume": win.volume}, r.with_arrays(focus=np.ones(150)))
    # best and picked both at 65, the peak and z0 both at 70.
    texts = {p: [m.getText() for m in p.getItems() if isinstance(m, MarkerBase)] for p in (at.plot, vt.plot)}
    assert texts == {at.plot: [""] * 3, vt.plot: [""] * 3}
    assert at.plot.getGraphTitle() == "best (green), rivals (orange), picked (blue)"
    assert vt.plot.getGraphTitle() == (
        "suggested band [70, 149] (gray)\npeak (gray line), first and last slice (blue lines, draggable)"
    )


def test_every_graph_names_its_axes_before_its_first_result(win):
    for tab in win.tabs.values():
        for name, g in tab.graphs.items():
            # silx's own names for a Plot1D's axes.
            assert g.getXAxis().getLabel() != "X" and g.getYAxis().getLabel() != "Y", name


def test_a_curve_s_peaks_and_ends_sit_inside_its_graph_s_frame(win):
    """On the frame, a peak or an end point is hidden under it."""
    curves = [p for tab in win.tabs.values() for p in tab.graphs.values() if isinstance(p, Plot1D)]
    assert len(curves) == 6
    for p in curves:
        p.addCurve([0, 1], [0, 1], legend="c")
        (x0, x1), (y0, y1) = p.getXAxis().getLimits(), p.getYAxis().getLimits()
        assert x0 < 0 < 1 < x1 and y0 < 0 < 1 < y1, p.getXAxis().getLabel()
        p.clear()


def test_a_graph_at_its_least_size_wraps_its_title_and_keeps_a_plot(app, win):
    from tomo_pal.gui.tabs.align import PICKED
    from tomo_pal.gui.tabs.base import GRAPH_SIZE, PLOT_LEAST
    from tomo_pal.mcp import figures

    vt = win.tabs["Volume"]
    p = vt.graph("least", "z", "focus")
    del vt.graphs["least"]
    p.show()
    key = figures.shades_key(figures.shaded((372, 1089), [(116, 371)], (0, 115)))
    marks = "peak (gray line), first and last slice (blue lines, draggable)"
    window = "slices [372, 1089), every 8th: window [-0.00012, 0.00034] → 0–65535"
    b = p.getBackend()
    for title in ("", f"each cycle's roll scan, the last black; the scan's roll (green); {PICKED}", f"{key}\n{marks}", window, "a long failure " * 30):
        p.setGraphTitle(title)
        # Drawn, its least height takes its title; drawn again at that size.
        for _ in range(2):
            p.resize(*GRAPH_SIZE)
            pump(app, 0.1)
            b.fig.canvas.draw()
        assert p.width() == GRAPH_SIZE[0], title
        text = b.fig.get_tightbbox(b.fig.canvas.get_renderer())
        page = b.fig.bbox_inches.padded(0.01)
        assert page.contains(*text.min) and page.contains(*text.max), title
        assert min(b.ax.bbox.width, b.ax.bbox.height) >= PLOT_LEAST, title
    p.close()


def _every_tab_shown(win) -> None:
    """The XANES tabs too, hidden in this project: a hidden tab's page is
    neither current nor laid out."""
    for i in range(win.tabWidget.count()):
        win.tabWidget.setTabVisible(i, True)


def test_a_graph_at_the_windows_least_size_draws_all_its_text_and_a_plot(app, win):
    from tomo_pal.gui.tabs.align import PICKED
    from tomo_pal.ops.export import WindowResult

    rng = np.random.default_rng(0)
    win.resize(1, 1)
    at, _ = _ambiguous_sweep(app, win)
    # Values that take a ×10ⁿ offset, under the longest title.
    at.plot.addCurve([63, 64, 65, 66], [6.5e-8, 6.0e-8, 6.6e-8, 6.2e-8], legend="focus")
    at.plot.setGraphTitle(f"each cycle's roll scan, the last black; the scan's roll (green); {PICKED}")
    vt = win.tabs["Volume"]
    f = rng.random(1090) * 1e-7
    r = FocusResult(
        shape=(1090, 8, 8), step=1, peak_z=397, peak_focus=1.0, band=(372, 1089), air=[(116, 371)], wrap=(0, 115)
    )
    vt._show_focus({"volume": win.volume}, r.with_arrays(focus=f))
    et = win.tabs["Export"]
    hist = list((1e5 * np.exp(-np.linspace(-3, 3, 256) ** 2)).astype(int))
    et._show_window(WindowResult(z=(372, 1089), window=(-1.2e-4, 3.4e-4), span=(-3.5e-4, 5.7e-4), hist=hist))
    for k, shape in (("z", (1090, 1024)), ("y", (717, 1024)), ("x", (717, 1090))):
        et.mips[k].addImage(rng.random(shape, dtype="f4"), legend="mip", resetzoom=True)
    pt = win.tabs["Preview"]
    pt.frc.addCurve(np.arange(256) / 512, np.linspace(1, 0, 256), legend="FRC")
    pt._result(pt.frc)
    _every_tab_shown(win)

    def fits(g):
        b = g.getBackend()
        b.fig.canvas.draw()
        text, page = b.fig.get_tightbbox(b.fig.canvas.get_renderer()), b.fig.bbox_inches.padded(0.01)
        return page.contains(*text.min) and page.contains(*text.max)

    for tab in win.tabs.values():
        win.show_tab(tab.NAME)
        # A draw raises a graph's least height to its text; the window grows to it as events come.
        pump(app, 5, lambda: all(fits(g) for g in tab.graphs.values()))
        for name, g in tab.graphs.items():
            assert fits(g), name
            b = g.getBackend()
            plot = b.ax.get_window_extent(b.fig.canvas.get_renderer())
            assert min(plot.width, plot.height) >= 80, name


def test_a_tilt_scan_shows_each_tilts_xz_plane_over_its_depth_under_its_slice(app, win):
    rng = np.random.default_rng(0)
    xz = np.full((2, 9, 8), np.nan, np.float32)
    xz[0, :7], xz[1] = rng.random((7, 8)), rng.random((9, 8))
    tilts = [
        {"tilt_deg": t, "focus": 1.0, "z_peak": 2, "band": None, "depth": d, "slice": d // 2}
        for t, d in ((19, 7), (21, 9))
    ]
    out = win.project.work_dir / "tilts.h5"
    save_h5(out, {}, layer=rng.random((2, 8, 8), dtype="f4"), xz=xz)
    result = {"center_px": 64.5, "tilts": tilts, "artifacts": [str(out)]}
    st = JobState(
        id="j", project="", op="align.tilt_scan", params={}, caller="gui", gpu=None, status="done", created="",
        result=result,
    )
    at = win.tabs["Align"]
    win.show_tab("Align")
    at.on_job(st)
    pump(app, 0.1)
    assert names(at.view) == ["tilts", "frames", "labels"]
    # What its focus is worth is said in the verdict's type, the title left to the graph's marker.
    assert at.plot.getGraphTitle() == "picked (blue)" and at.verdict.text().endswith("no basis to decide")
    # Slices in the top row, their xz planes under them.
    assert at._tiles == [(0, 0, 8, 8), (0, 12, 8, 8), (12, 0, 7, 8), (12, 12, 9, 8)]
    assert at._values == [19, 21, 19, 21]
    assert list(at.view.model.layers["labels"].features["label"]) == ["19°", "21°", "xz 19°", "xz 21°"]
    # None picked until a tile is clicked, not dragged from, nor clicked between.
    _click(at.view, 3, 3, drag=20)
    _click(at.view, 10, 10)
    assert at._picked("tilt_deg") is None and framed(at.view) == []
    # Either of a tilt's tiles picks it.
    _click(at.view, 20, 15)
    assert at._picked("tilt_deg") == 21 and framed(at.view) == ["21°", "xz 21°"]
    assert at.plot._getMarker("picked").getXPosition() == 21


def test_the_fields_typed_for_one_scan_are_cleared_for_the_next(app, win):
    pt, at = win.tabs["Preview"], win.tabs["Align"]
    win._select("scan", "s")
    pt.center.setText("70")
    pt.y.setValue(5)
    at.new_tag.setText("s_mine")
    at.slice.setText("3")
    pt._roi_layer()
    pt.view.model.layers["ROI"].add([[0, 0], [0, 4], [4, 4], [4, 0]], shape_type="rectangle")
    _scan(win.project, "t", shape=(32, 64))
    win.on_project()
    win._select("scan", "t")
    assert (pt.center.text(), pt.y.value(), pt.x.value()) == ("", -1, -1)
    assert (at.new_tag.text(), at.slice.text(), at.center.text()) == ("", "", "")
    # Its rectangles were drawn on s's slice: a compare of t would measure there.
    assert "ROI" not in pt.view.model.layers


def test_a_failed_preview_of_the_scan_picked_shows_nothing_of_the_last_one(app, win, monkeypatch):
    from tomo_pal.ops.recon import PreviewResult

    pt, rng, asked = win.tabs["Preview"], np.random.default_rng(0), []
    r = PreviewResult(center_px=64.5, tilt_deg=20.0, recipe=dict(win.project.data.recon), depth=12, at=(5, 8, 8), window=(0.0, 1.0))
    r.with_arrays(slice=rng.random((16, 16), dtype="f4"), xz=rng.random((12, 16), dtype="f4"), yz=rng.random((12, 16), dtype="f4"))

    def run(op, p, done=None, channel=None, failed=None):
        asked.append(p["tag"])
        if p["tag"] == "s":
            pt._show(r)
        else:
            failed("refused")

    monkeypatch.setattr(pt, "run", run)
    _scan(win.project, "t", shape=(32, 64))
    win.on_project()
    win._select("scan", "s")
    win.show_tab("Preview")
    pump(app, 0.2)
    assert names(pt.view) == ["slice", "xz", "yz"] and pt.z.maximum() == 11
    # Picked away and back while hidden: shown again, it is made again.
    win.show_tab("Data")
    win._select("scan", "t")
    win._select("scan", "s")
    win.show_tab("Preview")
    pump(app, 0.2)
    assert asked == ["s", "s"] and names(pt.view) == ["slice", "xz", "yz"]
    win._select("scan", "t")
    pump(app, 0.2)
    assert asked[-1] == "t" and names(pt.view) == [] and pt.z.maximum() == 0 and pt.zl.text() == "z: z band middle"
    assert pt.info.text() == "refused"


def test_auto_curve_and_hold_out_take_the_scans_own_volume_or_a_moved_scans(app, win, monkeypatch):
    at, submitted = win.tabs["Align"], []
    monkeypatch.setattr(win.runner, "submit", lambda op, p: submitted.append((op, p)))
    _scan(win.project, "t", shape=(32, 64))
    win.on_project()
    # v.h5 is s's: picking scan t keeps it in view.
    win.set_context(tag="t", volume="v.h5")
    for press in (at.curve_loop, at.curve_holdout):
        win.statusBar().clearMessage()
        press()
        assert not submitted and "v.h5 is of scan s, not of t or a scan moved from it" in win.statusBar().currentMessage()
    # s measured against the volume of its frames moved by a curve.
    _scan(win.project, "s_m", shape=(32, 64))
    with h5py.File(scans.find(win.project, "s_m")[1], "r+") as f:
        f.require_group("tomo_pal").attrs[curve.CORRECTED] = json.dumps({"source": "s", "curve": "c.h5"})
    with h5py.File(win.project.work_dir / "m.h5", "w") as f:
        f["exchange/data"] = np.zeros((4, 8, 8), "f4")
        f.require_group("tomo_pal/provenance").attrs.update(tag="s_m", bin=2, center_px=64.5, tilt_deg=20.0)
    win.on_project()
    win.set_context(tag="s", volume="m.h5")
    at.curve_holdout()
    assert submitted[-1][1] | {"new_tag": None} == {"tag": "s", "volume": "m.h5", "new_tag": None, "method": "climb"}


def test_auto_curve_submits_the_picked_method_on_the_volume_in_view_under_a_free_tag(app, win, monkeypatch):
    at, submitted = win.tabs["Align"], []
    monkeypatch.setattr(win.runner, "submit", lambda op, p: submitted.append((op, p)))
    at.curve_loop()
    assert not submitted and win.statusBar().currentMessage() == "Align: pick a volume in the project tree"
    win.set_context(tag="s", volume="v.h5")
    at.curve_loop()
    op, p = submitted[-1]
    assert (op, p) == ("align.curve_climb", {"tag": "s", "volume": "v.h5", "new_tag": "s_curve"})
    dispatch.validate(REGISTRY[op], p, win.project)
    assert not at.rounds.isEnabled()
    # The rounds method, and only it, takes at most the rounds asked.
    at.method.setCurrentText("reprojection rounds")
    at.curve_loop()
    op, p = submitted[-1]
    assert (op, p) == ("align.curve_loop", {"tag": "s", "volume": "v.h5", "new_tag": "s_curve", "max_rounds": 12})
    assert at.rounds.isEnabled()
    dispatch.validate(REGISTRY[op], p, win.project)
    _scan(win.project, "s_curve")
    at.curve_loop()
    assert submitted[-1][1]["new_tag"] == "s_curve2"
    at.new_tag.setText("mine")
    at.curve_loop()
    assert submitted[-1][1]["new_tag"] == "mine"
    # A stage curve in its field seeds the loop.
    at.seed.setText(" stage.h5 ")
    at.curve_loop()
    assert submitted[-1][1]["seed"] == "stage.h5"
    # Unchecked, the frames stay off the GPU.
    assert "frames_on_gpu" not in submitted[-1][1]
    at.on_gpu.setChecked(False)
    at.curve_loop()
    assert submitted[-1][1]["frames_on_gpu"] is False
    dispatch.validate(REGISTRY[submitted[-1][0]], submitted[-1][1] | {"seed": None}, win.project)
    # With roll, the picked method is the geometry loop's, under a tag of its own.
    at.new_tag.clear()
    at.seed.clear()
    at.on_gpu.setChecked(True)
    at.with_roll.setChecked(True)
    at.curve_loop()
    op, p = submitted[-1]
    loop = {"tag": "s", "volume": "v.h5", "new_tag": "s_geometry", "method": "rounds", "max_rounds": 12}
    assert (op, p) == ("align.geometry_loop", loop)
    dispatch.validate(REGISTRY[op], p, win.project)
    at.method.setCurrentText("focus climb")
    at.curve_loop()
    del loop["max_rounds"]
    assert submitted[-1] == ("align.geometry_loop", loop | {"method": "climb"})


def test_a_loop_that_ended_another_way_than_its_change_rule_says_which(app, win):
    win.set_context(tag="s")
    at = win.tabs["Align"]
    win.show_tab("Align")
    rounds = [{"center_px": 64.0, "band_focus": 1.0, "gain": g, "cc_median": 0.9, "mean_dx_px": 0.0,
               "next_center_px": 64.0, "change_px": c, "curve": "artifacts/a.h5"} for g, c in ((None, None), (0.0, 0.3))]

    def shown(**result):
        result = {"rounds": rounds, "curve": "artifacts/a.h5", "artifacts": []} | result
        at.on_job(
            JobState(
                id="j", project="", op="align.curve_loop", params={"tag": "s", "max_rounds": 12}, caller="gui",
                gpu=None, status="done", created="", result=result,
            )
        )
        return re.sub("<[^>]+>", "", at.verdict.text())

    # A job from before loops said why they ended, and the change rule's two ways: as before.
    assert shown(converged=True).endswith("; converged")
    assert shown(converged=True, stop_reason="converged").endswith("; converged")
    still = "; not converged within 12 rounds: the curve still moving 0.30 px"
    assert shown(converged=False).endswith(still) and shown(converged=False, stop_reason="budget").endswith(still)
    # The curve rule's others.
    assert shown(converged=True, stop_reason="stalled").endswith("; converged: stalled")
    assert shown(converged=True, stop_reason="focus fell").endswith("; converged: focus fell")
    assert shown(converged=False, stop_reason="cycle").endswith("; not converged: cycle")


def test_a_stage_curve_is_picked_shown_and_made_of_curves_kept_on_the_shelf(app, win, monkeypatch, shelf_dir):
    win.set_context(tag="s")
    at, wd = win.tabs["Align"], win.project.work_dir
    win.show_tab("Align")
    t = np.radians(np.arange(600) * 0.6)
    shapes = {"a": (10 * np.sin(2 * t), 20 * np.cos(2 * t)), "c": (8 * np.sin(3 * t), 6 * np.cos(5 * t))}
    shapes["b"] = tuple(1.1 * u for u in shapes["a"])
    for tag, (dy, dx) in shapes.items():
        meta = {"tag": tag, "cc_median": 0.8, "tilt_deg": 20.0}
        save_h5(wd / "artifacts" / f"{tag}.h5", meta, theta_deg=np.degrees(t), dy_px=dy, dx_px=dx)
    # A curve picked is put in the field relative to the project and drawn.
    a = wd / "artifacts" / "a.h5"
    monkeypatch.setattr(qt.QFileDialog, "getOpenFileName", lambda *_: (str(a), ""))
    at._pick_seed()
    assert at.seed.text() == "artifacts/a.h5" and at.mode == "seed"
    assert np.allclose(at.plot.getCurve("dx_px").getData()[1], 20 * np.cos(2 * t))
    assert at.verdict.text() == "artifacts/a.h5: scan a's curve, its smooth part"
    # A climb's curve with `drift` is drawn less the drift it read.
    ramp = -49 * np.linspace(-0.5, 0.5, t.size)
    e = wd / "artifacts" / "e.h5"
    dy, dx = shapes["a"]
    save_h5(e, {"tag": "e"}, theta_deg=np.degrees(t), dy_px=dy, dx_px=dx + ramp, dy_smooth=dy, dx_smooth=dx + ramp, dy_drift=0 * ramp, dx_drift=ramp)
    monkeypatch.setattr(qt.QFileDialog, "getOpenFileName", lambda *_: (str(e), ""))
    at._pick_seed()
    assert np.allclose(at.plot.getCurve("dx_px").getData()[1], 20 * np.cos(2 * t))
    assert at.verdict.text() == "artifacts/e.h5: scan e's curve, its smooth part less the drift its climb read"
    # Keep curve keeps a converged loop's last curve only.
    at.keep_curve()
    assert "run Auto curve first" in win.statusBar().currentMessage()
    rounds = [{"center_px": 64.0, "band_focus": 1.0, "gain": g, "cc_median": 0.9, "mean_dx_px": 0.0,
               "next_center_px": 64.0, "change_px": c, "curve": "artifacts/a.h5"} for g, c in ((None, None), (0.0, 0.3))]
    for converged in (False, True):
        result = {"rounds": rounds, "converged": converged, "curve": "artifacts/a.h5", "artifacts": []}
        at.on_job(
            JobState(
                id="j", project="", op="align.curve_loop", params={"tag": "s", "max_rounds": 12}, caller="gui",
                gpu=None, status="done", created="", result=result,
            )
        )
        at.keep_curve()
        if not converged:
            assert "did not converge" in win.statusBar().currentMessage() and not shelf_dir.exists()
    assert pump(app, 10, lambda: "kept on the shelf" in win.statusBar().currentMessage())
    # The dialog lists the shelf; a curve checked stays checked as files are added.
    at.stage_dialog()
    d = at._stage
    assert pump(app, 10, lambda: d.table.rowCount() == 1)
    d.table.item(0, 0).setCheckState(qt.Qt.Checked)
    files = [str(wd / "artifacts" / f"{tag}.h5") for tag in "bc"]
    monkeypatch.setattr(qt.QFileDialog, "getOpenFileNames", lambda *_: (files, ""))
    d._add()
    assert pump(app, 10, lambda: d.table.rowCount() == 3)
    row = {d.table.item(i, 0).text(): i for i in range(3)}
    assert d.checked() == [row["a"]]
    for tag in "bc":
        d.table.item(row[tag], 0).setCheckState(qt.Qt.Checked)
    # Each checked curve's r against their mean; one of another shape under STAGE_R.
    r_dx = {tag: float(d.table.item(i, 1).text()) for tag, i in row.items()}
    assert r_dx["a"] > 0.8 and r_dx["b"] > 0.8 and r_dx["c"] < 0.8
    assert d.table.item(row["c"], 1).foreground().color() == qt.QColor(WARN)
    d.table.selectRow(row["b"])
    assert d.dx.getCurve(f"curve {row['b']}").getColor() == qt.QColor("blue").getRgbF()
    assert d.dx.getCurve("mean") is not None
    d.table.item(row["c"], 0).setCheckState(qt.Qt.Unchecked)
    assert d.table.item(row["c"], 1).text() == "" and d.dx.getCurve(f"curve {row['c']}") is None
    # A shelf file that is no curve is left out of the rows, and named with why.
    (shelf_dir / "cut.h5").write_bytes(b"cut short")
    d.refresh()
    assert pump(app, 10, lambda: "\n1 file left out: cut.h5: " in d.where.text())
    assert d.where.text().startswith("3 curves kept on the shelf") and d.table.rowCount() == 3
    # Make writes their stage curve into the project and puts it in the field.
    d._make()
    assert pump(app, 10, lambda: at.seed.text().startswith("artifacts/stage_curve_"))
    assert not d.isVisible() and at.mode == "seed" and "the mean of 2 curves" in at.verdict.text()


def test_hold_out_test_submits_the_picked_method_and_shows_each_halfs_gains(app, win, monkeypatch):
    at, submitted = win.tabs["Align"], []
    monkeypatch.setattr(win.runner, "submit", lambda op, p: submitted.append((op, p)))
    at.curve_holdout()
    assert not submitted and win.statusBar().currentMessage() == "Align: pick a volume in the project tree"
    win.set_context(tag="s", volume="v.h5")
    at.curve_holdout()
    op, p = submitted[-1]
    assert (op, p) == ("align.curve_holdout", {"tag": "s", "volume": "v.h5", "new_tag": "s_holdout", "method": "climb"})
    dispatch.validate(REGISTRY[op], p, win.project)
    # A tag is free only with none of the scans the test writes under it.
    _scan(win.project, "s_holdout_odd_moved")
    at.method.setCurrentText("reprojection rounds")
    at.on_gpu.setChecked(False)
    at.curve_holdout()
    op, p = submitted[-1]
    assert p == {"tag": "s", "volume": "v.h5", "new_tag": "s_holdout2", "method": "loop", "frames_on_gpu": False}
    dispatch.validate(REGISTRY[op], p, win.project)

    def half(tag, held, own, kept, center, converged=True):
        return {"tag": tag, "held": held, "curve": f"{tag}.h5", "center_px": 64.9, "converged": converged,
                "own_gain": own, "held_gain": kept, "center_gain": center}

    def done(halves):
        result = {"method": "climb", "z": [3, 9], "halves": halves, "artifacts": []}
        return _job("align.curve_holdout", {"tag": "s"}, result)

    win.show_tab("Align")
    at.on_job(done([half("h_even", "h_odd", 0.568, 0.561, -0.052), half("h_odd", "h_even", 0.57, 0.56, -0.05)]))
    pump(app, 0.1)
    assert at.mode == "holdout" and names(at.view) == []
    assert list(at.plot.getCurve("h_even's curve").getData()[1]) == [0.568, 0.561, -0.052]
    assert list(at.plot.getCurve("h_odd's curve").getData()[1]) == [0.57, 0.56, -0.05]
    text = at.verdict.text()
    assert "h_even's curve +56.8% on its own half, +56.1% on h_odd, -5.2% by its center alone" in text
    assert "<span" not in text
    # A curve that does no more than its center on the other half fitted its own frames' noise.
    at.on_job(done([half("h_even", "h_odd", 0.5, -0.06, -0.05), half("h_odd", "h_even", 0.57, 0.56, -0.05)]))
    assert BAD in at.verdict.text() and "noise" in at.verdict.text()
    at.on_job(done([half("h_even", "h_odd", 0.5, 0.4, -0.05, converged=False), half("h_odd", "h_even", 0.5, 0.4, 0)]))
    assert WARN in at.verdict.text() and "h_even did not converge" in at.verdict.text()


def _climbed(curve, converged=True, railed=(), message="CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH"):
    """An align.curve_climb result whose last level ended as told."""
    levels = [
        {"bin": b, "climbed": c, "z": (2, 6), "focus": f, "center_px": 64.9, "converged": True, "message": "", "railed": []}
        for b, c, f in ((8, "harmonics", [1.0, 1.3, 1.4]), (4, "harmonics", [2.0, 2.2]), (4, "frames", [3.0, 3.03]))
    ]
    levels[-1] |= {"converged": converged, "message": message, "railed": list(railed)}
    return {
        "levels": levels, "converged": converged and not railed, "z": (40, 50), "center_px": 64.9, "curve": curve,
        "start_focus": 1.0, "end_focus": 1.5, "artifacts": [],
    }


def test_a_curve_climb_shows_each_levels_focus_and_its_curve_feeds_the_roll_scan(app, win, monkeypatch):
    win.set_context(tag="s")
    at, submitted = win.tabs["Align"], []
    monkeypatch.setattr(win.runner, "submit", lambda op, p: submitted.append((op, p)))
    at.roll_scan()
    assert not submitted and "run Auto curve first" in win.statusBar().currentMessage()

    def done(op, params, result):
        return JobState(
            id=op, project="", op=op, params=params, caller="mcp", gpu=None, status="done", created="", result=result
        )

    win.show_tab("Align")
    at.on_job(done("align.curve_climb", {"tag": "s"}, _climbed("c.h5")))
    pump(app, 0.1)
    assert at.mode == "loop" and names(at.view) == []
    # Each level's evaluations over its start, one after the other.
    got = {k: [list(a) for a in at.plot.getCurve(k).getData()[:2]] for k in ("bin 8 harmonics", "bin 4 harmonics", "bin 4 frames")}
    assert got == {
        "bin 8 harmonics": [[0, 1, 2], [1.0, 1.3, 1.4]],
        "bin 4 harmonics": [[3, 4], [1.0, 1.1]],
        "bin 4 frames": [[5, 6], [1.0, 1.01]],
    }
    assert "center 64.90 px, focus +50%" in at.verdict.text() and "; converged" in at.verdict.text()
    at.on_job(done("align.curve_climb", {"tag": "s"}, _climbed("c.h5") | {"seed_gain": 0.12}))
    assert "the stage curve gave the band focus +12%" in at.verdict.text()
    at.on_job(done("align.curve_climb", {"tag": "s"}, _climbed("c.h5", railed=["dx cos3", "center"])))
    assert "not converged: dx cos3, center at the bound" in at.verdict.text()
    at.on_job(done("align.curve_climb", {"tag": "s"}, _climbed("c.h5", railed=[f"dx frame {j}" for j in range(500)])))
    assert "not converged: dx frame 0, dx frame 1, dx frame 2 and 497 more at the bound" in at.verdict.text()
    stopped = _climbed("c.h5", converged=False, message="STOP: TOTAL NO. of f AND g EVALUATIONS EXCEEDS LIMIT")
    at.on_job(done("align.curve_climb", {"tag": "s"}, stopped))
    assert "not converged: STOP: TOTAL NO. of f AND g EVALUATIONS EXCEEDS LIMIT" in at.verdict.text()
    at.roll_scan()
    assert submitted == [("align.roll_scan", {"tag": "s", "curve": "c.h5", "rolls_deg": [-0.4, -0.2, 0.0, 0.2, 0.4]})]
    # The climb's center is its moved scan's, recorded with it: there is
    # none to decide here, and a tomo project's verdict names whose it is.
    decided = []
    monkeypatch.setattr(at, "decide", lambda *a: decided.append(a))
    at.decide_center()
    assert decided == []
    assert "Roll scan and Apply roll apply its curve" in at.verdict.text()
    dispatch.run("project.workflow", {"kind": "tomo", "xanes": False}, project=win.project, caller="gui")
    at.on_job(done("align.curve_climb", {"tag": "s", "new_tag": "s_curve"}, stopped))
    assert "it is scan s_curve's" in at.verdict.text()


@pytest.mark.parametrize(
    "message, tail_gain, said",
    [
        # Stopped at its cap, the focus flat over its last evaluations.
        (
            "STOP: TOTAL NO. of ITERATIONS REACHED LIMIT",
            2.23e-4,
            "converged (STOP: TOTAL NO. of ITERATIONS REACHED LIMIT, focus +0.02% over the last 20)",
        ),
        # L-BFGS-B's own convergence, the focus still rising at its end.
        (
            "CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH",
            4.1e-3,
            "converged (CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH)",
        ),
    ],
    ids=["cap_on_a_plateau", "optimizer_converged"],
)
def test_a_converged_climb_says_why_its_last_level_stopped_to_its_user_and_an_agent(app, win, message, tail_gain, said):
    win.set_context(tag="s")
    at = win.tabs["Align"]
    r = _climbed("c.h5", message=message)
    r["levels"][-1]["tail_gain"] = tail_gain
    st = JobState(
        id="j", project="", op="align.curve_climb", params={"tag": "s"}, caller="mcp", gpu=None, status="done",
        created="", result=r,
    )
    win.show_tab("Align")
    at.on_job(st)
    shown = qt.QTextDocument()
    shown.setHtml(at.verdict.text())
    assert shown.toPlainText().endswith(f"; {said}")
    assert _remote(app, win, "controls", scope="Align")["says"]["verdict"].endswith(f"; {said}")


def test_a_curve_loop_shows_each_rounds_focus_and_its_last_curve_feeds_the_roll_scan(app, win, monkeypatch):
    win.set_context(tag="s")
    at, submitted = win.tabs["Align"], []
    monkeypatch.setattr(win.runner, "submit", lambda op, p: submitted.append((op, p)))
    at.roll_scan()
    assert not submitted and "run Auto curve first" in win.statusBar().currentMessage()
    rounds = [
        {"center_px": c, "band_focus": f, "gain": None, "cc_median": 0.9, "mean_dx_px": 0.0, "next_center_px": c,
         "change_px": 1.7, "curve": f"c{k}.h5"}
        for k, (c, f) in enumerate([(66.0, 1.0), (65.0, 1.5), (64.9, 1.501)])
    ]
    result = {"rounds": rounds, "converged": True, "curve": "c2.h5", "artifacts": []}

    def done(op, params, result):
        return JobState(
            id=op, project="", op=op, params=params, caller="mcp", gpu=None, status="done", created="", result=result
        )

    win.show_tab("Align")
    at.on_job(done("align.curve_loop", {"tag": "s", "max_rounds": 12}, result))
    pump(app, 0.1)
    assert at.mode == "loop" and names(at.view) == []
    x, y = at.plot.getCurve("focus").getData()[:2]
    assert list(x) == [0, 1, 2] and list(y) == [1.0, 1.5, 1.501]
    assert "2 rounds, center 66.00 → 64.90 px, focus +50%" in at.verdict.text()
    assert "; converged" in at.verdict.text()
    # The frames are moved by the last round's curve: its center and band's focus end the line.
    at.on_job(done("align.curve_loop", {"tag": "s", "max_rounds": 12}, result | {"center_px": 64.8, "band_focus": 1.6}))
    assert list(at.plot.getCurve("focus").getData()[1]) == [1.0, 1.5, 1.501, 1.6]
    assert "2 rounds, center 66.00 → 64.80 px, focus +60%" in at.verdict.text()
    at.on_job(done("align.curve_loop", {"tag": "s", "max_rounds": 2}, result | {"converged": False}))
    assert "not converged within 2 rounds: the curve still moving 1.70 px" in at.verdict.text()
    # The bands' layers in the top row, their xz planes under them, while the loop's file of them is there.
    kept = win.project.work_dir / "s2_rounds.h5"
    rng = np.random.default_rng(1)
    save_h5(kept, {}, layer=rng.random((4, 8, 8), dtype="f4"), xz=rng.random((4, 9, 8), dtype="f4"))
    shown = done("align.curve_loop", {"tag": "s", "max_rounds": 12}, result | {"band_focus": 1.6, "planes": str(kept)})
    at.on_job(shown)
    pump(app, 0.1)
    assert names(at.view) == ["loop", "frames", "labels"] and at._values == [0, 1, 2, 3, 0, 1, 2, 3]
    assert list(at.view.model.layers["labels"].features["label"]) == [f"{row} {k}" for row in ("round", "xz") for k in range(4)]
    kept.unlink()
    at.on_job(shown)
    assert names(at.view) == []
    at.rolls.setText("-1 0 1")
    at.roll_scan()
    assert submitted == [("align.roll_scan", {"tag": "s", "curve": "c2.h5", "rolls_deg": [-1.0, 0.0, 1.0]})]

    rng = np.random.default_rng(0)
    out = win.project.work_dir / "rolls.h5"
    save_h5(out, {}, layer=rng.random((3, 8, 8), dtype="f4"), xz=rng.random((3, 9, 8), dtype="f4"))
    rolls = [{"roll_deg": r, "focus": f, "z_peak": 4, "slice": 4} for r, f in ((-1, 1.0), (0, 1.2), (1, 1.1))]
    result = {
        "center_px": 64.9, "tilt_deg": 20.0, "band": None, "depth": 9, "rolls": rolls,
        "verdict": {"kind": "resolved", "index": 1, "rivals": []}, "roll_deg": 0.1, "artifacts": [str(out)],
    }
    at.on_job(done("align.roll_scan", {}, result))
    pump(app, 0.1)
    # Slices in the top row, their xz planes under them.
    assert names(at.view) == ["rolls", "frames", "labels"] and at._values == [-1, 0, 1, -1, 0, 1]
    assert list(at.view.model.layers["labels"].features["label"]) == ["-1°", "0°", "1°", "xz -1°", "xz 0°", "xz 1°"]
    assert [m.getXPosition() for m in at.plot.getItems() if isinstance(m, MarkerBase)] == [0.1]
    assert "roll 0.1°" in at.verdict.text()
    at.on_job(done("align.roll_scan", {}, result | {"verdict": {"kind": "railed", "index": 2, "rivals": []}}))
    assert [m for m in at.plot.getItems() if isinstance(m, MarkerBase)] == []
    assert "move the rolls toward it" in at.verdict.text()
    # The loop's curve stays the one a roll scan applies.
    at.roll_scan()
    assert submitted[-1][1]["curve"] == "c2.h5"


def _job(op, params, result, id=None, status="done"):
    return JobState(
        id=id or op, project="", op=op, params=params, caller="gui", gpu=None, status=status, created="", result=result
    )


def test_the_register_summary_counts_an_energy_unmeasured_as_one_to_check(app, win):
    scans = [{"state": s} for s in ("reference", "registered", "unmeasured", "check")]
    win.tabs["Energy"].on_job(_job("energy.register", {"series": "x"}, {"reference": "a", "scans": scans}, id="j"))
    assert win.statusBar().currentMessage() == "Energy: job j: 1 of 3 energies registered to a; 2 to check"


def test_decide_roll_takes_the_picked_tile_else_the_found_one(app, win, monkeypatch):
    at, ran = win.tabs["Align"], []
    monkeypatch.setattr(win.runner, "run", lambda op, p, done, channel=None, failed=None: ran.append((op, p)))
    monkeypatch.setattr(at, "job_figure", lambda st: "fig.png")
    win.show_tab("Align")
    at.decide_roll()
    assert not ran and "run a roll scan" in win.statusBar().currentMessage()
    rng = np.random.default_rng(0)
    out = win.project.work_dir / "rolls.h5"
    save_h5(out, {}, layer=rng.random((3, 8, 8), dtype="f4"), xz=rng.random((3, 9, 8), dtype="f4"))
    rolls = [{"roll_deg": r, "focus": f, "z_peak": 4, "slice": 4} for r, f in ((-1, 1.0), (0, 1.2), (1, 1.1))]
    result = {
        "center_px": 64.9, "tilt_deg": 20.0, "band": None, "depth": 9, "rolls": rolls,
        "verdict": {"kind": "resolved", "index": 1, "rivals": []}, "roll_deg": 0.1, "artifacts": [str(out)],
    }
    at.on_job(_job("align.roll_scan", {}, result))
    pump(app, 0.1)
    at.decide_roll()
    decided = {"field": "roll_deg", "value": 0.1, "evidence": ["fig.png"], "method": "focus"}
    assert ran == [("geometry.decide", decided)]
    at._choose(-1)
    at.decide_roll()
    assert ran[-1] == ("geometry.decide", decided | {"value": -1, "method": "eye"})
    at.on_job(_job("align.roll_scan", {}, result | {"verdict": {"kind": "railed", "index": 2, "rivals": []}}))
    at.decide_roll()
    assert len(ran) == 2 and "found no roll: click a roll tile" in win.statusBar().currentMessage()


def test_a_geometry_loop_shows_its_last_roll_scan_and_gives_the_roll_and_the_curve(app, win, monkeypatch):
    win.set_context(tag="s")
    at, ran, submitted = win.tabs["Align"], [], []
    monkeypatch.setattr(win.runner, "run", lambda op, p, done, channel=None, failed=None: ran.append((op, p)))
    monkeypatch.setattr(win.runner, "submit", lambda op, p: submitted.append((op, p)))
    monkeypatch.setattr(at, "job_figure", lambda st: "fig.png")
    win.show_tab("Align")
    rng = np.random.default_rng(0)
    out = win.project.work_dir / "g_cycle2_rolls.h5"
    save_h5(out, {}, layer=rng.random((3, 8, 8), dtype="f4"), xz=rng.random((3, 9, 8), dtype="f4"))

    def cycle(roll, center, values, focus, nxt, converged=True):
        scan = {"values_deg": values, "focus": focus, "verdict": "resolved", "found_deg": nxt, "artifact": str(out)}
        return {"roll_deg": roll, "center_px": center, "curve_converged": converged, "roll": scan, "next_roll_deg": nxt}

    cycles = [
        cycle(0.0, 66.0, [-1.0, -0.8, -0.6], [1.0, 1.2, 1.1], -0.81),
        cycle(-0.81, 66.4, [-1.01, -0.81, -0.61], [1.3, 1.5, 1.4], -0.81),
    ]
    result = {"cycles": cycles, "converged": True, "center_px": 66.4, "tilt_deg": 20.0, "roll_deg": -0.81}
    result["curve"] = "c2.h5"
    at.on_job(_job("align.geometry_loop", {"tag": "s", "new_tag": "g"}, result))
    pump(app, 0.1)
    # The last cycle's rolls are the tiles, every cycle's scan a curve, the last black.
    assert at._labels == ["-1.01°", "-0.81°", "-0.61°", "xz -1.01°", "xz -0.81°", "xz -0.61°"]
    assert [c.getLegend() for c in at.plot.getAllCurves()] == ["cycle 1", "cycle 2"]
    assert at.plot._getMarker("found").getXPosition() == -0.81
    told = at.verdict.text()
    assert "2 cycles, center 66.00 → 66.40 px, roll 0 → -0.81°" in told and "converged, Decide roll records" in told
    at.decide_roll()
    decided = {"field": "roll_deg", "value": -0.81, "evidence": ["fig.png"], "method": "focus"}
    assert ran == [("geometry.decide", decided)]
    at._choose(-0.61)
    at.decide_roll()
    assert ran[-1] == ("geometry.decide", decided | {"value": -0.61, "method": "eye"})
    # Its curve is the one a roll scan applies and the shelf keeps.
    at.roll_scan()
    assert submitted[-1][0] == "align.roll_scan" and submitted[-1][1]["curve"] == "c2.h5"
    at.keep_curve()
    assert ran[-1] == ("align.stage_keep", {"curve": "c2.h5"})
    # A roll still moving is not decided by focus, and a last curve that did not converge is not kept.
    cycles[-1] = cycle(-0.81, 66.4, [-1.01, -0.81, -0.61], [1.5, 1.4, 1.3], -0.81, converged=False)
    cycles[-1]["roll"]["verdict"] = "railed"
    at.on_job(_job("align.geometry_loop", {"tag": "s", "new_tag": "g"}, result | {"converged": False}))
    assert "not converged: its roll scan railed, next roll -0.81°" in at.verdict.text()
    n = len(ran)
    at.decide_roll()
    assert len(ran) == n and "did not converge: click a roll tile" in win.statusBar().currentMessage()
    at.keep_curve()
    assert len(ran) == n and "keep a converged loop's curve only" in win.statusBar().currentMessage()


def test_a_result_whose_file_is_gone_is_said_not_raised(app, win, monkeypatch):
    at, pt, ex, vt = (win.tabs[n] for n in ("Align", "Preview", "Export", "Volume"))
    wd, submitted = win.project.work_dir, []
    gone = str(wd / "artifacts" / "gone.h5")
    said = win.statusBar().currentMessage
    win.set_context(tag="s")
    win.set_context(volume="v.h5")
    for tab, op, result in (
        (at, "align.tilt_scan", {"artifacts": [gone]}),
        (at, "align.roll_scan", {"artifacts": [gone]}),
        (at, "align.geometry_loop", {"cycles": [{"roll": {"artifact": gone}}]}),
        (pt, "recon.compare", {"artifacts": [gone]}),
        (pt, "recon.split", {"artifacts": [gone]}),
        (ex, "export.mip", {"artifacts": [gone], "z": [0, 4]}),
    ):
        win.statusBar().clearMessage()
        tab.on_job(_job(op, {"volume": "v.h5"} if tab is ex else {"tag": "s"}, result))
        assert said() == f"{tab.NAME}: artifacts/gone.h5 is gone", op
    assert at.kept("job") is None and at._loop is None and ex.exported.text() == ""
    # The loop's rounds are shown without the planes it kept.
    rnd = {"center_px": 64.0, "band_focus": 1.0, "gain": None, "cc_median": 0.9, "mean_dx_px": 0.0,
           "next_center_px": 64.0, "change_px": 0.1, "curve": "c.h5"}
    loop = {"tag": "s", "new_tag": "s_curve", "volume_out": str(wd / "v.h5"), "max_rounds": 12}
    at.on_job(_job("align.curve_loop", loop, {"rounds": [rnd], "converged": True, "curve": "c.h5", "planes": gone}))
    assert at.mode == "loop" and at._loop is not None
    # The volume in view deleted under the tabs.
    r = FocusResult(shape=vt.shape, step=1, peak_z=1, peak_focus=1.0, band=None, air=[], wrap=None)
    vt._show_focus({"volume": "v.h5"}, r.with_arrays(focus=np.ones(vt.shape[0])))
    os.remove(wd / "v.h5")
    monkeypatch.setattr(at, "submit", lambda op, p: submitted.append(op))
    win.project.commit(lambda f: setattr(f.geometry, "roll_deg", 0.1))
    for tab, press in ((vt, vt.decide_band), (vt, vt._load3d), (at, at.apply_roll)):
        win.statusBar().clearMessage()
        press()
        assert said() == f"{tab.NAME}: v.h5 is gone", press
    assert submitted == []


def test_apply_roll_moves_turns_and_reconstructs_the_loops_frames_in_one_job(win, monkeypatch):
    win.set_context(tag="s")
    at, submitted = win.tabs["Align"], []

    def submit(op, p):
        submitted.append((op, p))
        return _job(op, p, None, f"j{len(submitted)}", "queued")

    monkeypatch.setattr(win.runner, "submit", submit)
    at.apply_roll()
    assert not submitted and "run Auto curve first" in win.statusBar().currentMessage()
    vol, recipe = win.project.work_dir / "loop.h5", {"algorithm": "fourierrec", "filter_name": "shepp"}
    with h5py.File(vol, "w") as f:
        f["exchange/data"] = np.zeros((2, 4, 4), "f4")
        f.require_group("tomo_pal/provenance").attrs.update(
            tag="s_curve", center_px=65.0, tilt_deg=20.0, bin=2, recipe=json.dumps(recipe)
        )
    rounds = [
        {"center_px": c, "band_focus": 1.0, "gain": None, "cc_median": 0.9, "mean_dx_px": 0.0, "next_center_px": n,
         "curve": f"c{k}.h5"}
        for k, (c, n) in enumerate([(66.0, 65.0), (65.0, 64.9)])
    ]
    loop = {"tag": "s", "max_rounds": 12, "new_tag": "s_curve", "volume_out": str(vol)}
    at.on_job(_job("align.curve_loop", loop, {"rounds": rounds, "converged": True, "curve": "c1.h5", "artifacts": []}))
    at.apply_roll()
    assert not submitted and "decide a roll first" in win.statusBar().currentMessage()
    win.project.commit(lambda f: setattr(f.geometry, "roll_deg", 0.1))
    at.apply_roll()
    # The loop volume's recipe; the job takes the project's roll when it is submitted.
    applied = {"tag": "s", "curve": "c1.h5", "new_tag": "s_curve_roll", "recipe": recipe}
    assert submitted == [("align.roll_apply", applied)]
    save_h5(win.project.work_dir / "c1.h5", {"tag": "s", "next_center_px": 64.9, "tilt_deg": 20.0})
    p = dispatch.validate(REGISTRY["align.roll_apply"], applied, win.project)
    assert (p.roll_deg, p.recipe) == (0.1, recipe)
    # Its end submits nothing more: the job reconstructs the frames itself.
    at.on_job(_job("align.roll_apply", applied, {"tag": "s_curve_roll", "artifacts": []}, "j1"))
    assert len(submitted) == 1
    _scan(win.project, "s_curve_roll")
    at.apply_roll()
    assert submitted[-1][1]["new_tag"] == "s_curve_roll2"


def test_the_recipe_rows_are_named_plainly_and_set_tomoxides_fields(win):
    pt = win.tabs["Preview"]
    win.set_context(tag="s")
    form = pt.extra.parentWidget().layout()
    rows = {form.labelForField(c).text(): k for k, c in pt.combos.items()}
    assert rows == {"algorithm": "algorithm", "filter": "filter_name", "stripe removal": "remove_stripe_method",
                    "phase retrieval": "retrieve_phase_method"}
    assert pt.combos["filter_name"].toolTip() == "recipe field filter_name"
    for k, value in (("filter_name", "shepp"), ("remove_stripe_method", "fw"), ("retrieve_phase_method", "paganin")):
        pt.combos[k].setCurrentText(value)
    recipe = pt.setup()["recipe"]
    assert (recipe["filter_name"], recipe["remove_stripe_method"], recipe["retrieve_phase_method"]) == (
        "shepp", "fw", "paganin",
    )


@pytest.mark.parametrize("text", ["10", "[1]", "null", '[["num_iter", 10]]'])
def test_more_fields_that_are_no_json_object_are_said_not_raised(win, text):
    pt = win.tabs["Preview"]
    win.set_context(tag="s")
    pt.extra.setText(text)
    assert pt.setup() is None
    assert win.statusBar().currentMessage() == "Preview: more fields: not a JSON object"


def test_compare_is_not_submitted_on_an_roi_layer_short_of_its_two_rectangles(app, win, monkeypatch):
    pt, submitted = win.tabs["Preview"], []
    monkeypatch.setattr(pt, "submit", lambda op, p: submitted.append(p))
    win.set_context(tag="s")
    pt._roi_layer()
    roi = pt.view.model.layers["ROI"]
    for n in (0, 1):
        pt.compare()
        assert submitted == [] and f"the ROI layer has {n} of its two rectangles" in win.statusBar().currentMessage()
        roi.add([[n, n], [n, n + 4], [n + 4, n + 4], [n + 4, n]], shape_type="rectangle")
    pt.compare()
    assert [(p["signal"], p["background"]) for p in submitted] == [((0, 4, 0, 4), (1, 5, 1, 5))]


def test_a_compare_and_a_split_shown_take_the_others_layers_away(app, win):
    pt, wd, rng = win.tabs["Preview"], win.project.work_dir, np.random.default_rng(0)
    win.set_context(tag="s")
    save_h5(wd / "cmp.h5", {}, slice=rng.random((2, 8, 8), dtype="f4"), xz=rng.random((2, 4, 8), dtype="f4"))
    save_h5(wd / "split.h5", {}, slice=rng.random((2, 8, 8), dtype="f4"), frc=np.linspace(1, 0, 16))
    variant = {"label": "a", "signal_mean": None, "background_mean": None, "background_std": None, "cnr": None,
               "window": [0.0, 1.0]}
    compared = {"artifacts": [str(wd / "cmp.h5")], "variants": [variant, variant | {"label": "b"}], "at": [1, 2, 3]}
    halved = {"artifacts": [str(wd / "split.h5")], "nproj": [8, 8], "at": [1, 2, 3], "correlation": 0.9,
              "resolution_px": None}
    pt.on_job(_job("recon.compare", {"tag": "s"}, compared))
    assert names(pt.view) == ["variant slice", "variant xz"]
    pt.on_job(_job("recon.split", {"tag": "s"}, halved))
    assert names(pt.view) == ["half even", "half odd"]
    pt.on_job(_job("recon.compare", {"tag": "s"}, compared))
    assert names(pt.view) == ["variant slice", "variant xz"]


def test_a_compare_picked_of_another_scan_stays_and_no_preview_of_that_scan_replaces_it(app, win, monkeypatch):
    from tomo_pal.ops.recon import PreviewResult

    pt, wd, rng = win.tabs["Preview"], win.project.work_dir, np.random.default_rng(0)
    r = PreviewResult(center_px=64.5, tilt_deg=20.0, recipe=dict(win.project.data.recon), depth=12, at=(5, 8, 8), window=(0.0, 1.0))
    r.with_arrays(slice=rng.random((16, 16), dtype="f4"), xz=rng.random((12, 16), dtype="f4"), yz=rng.random((12, 16), dtype="f4"))
    real, gate, started = dispatch.run, threading.Event(), []

    def run(name, params, **kw):
        if name != "recon.preview":
            return real(name, params, **kw)
        started.append(params["tag"])
        if params["tag"] == "t":
            gate.wait(10)
        return r

    monkeypatch.setattr(dispatch, "run", run)
    _scan(win.project, "t", shape=(32, 64))
    win.on_project()
    win.set_context(tag="s")
    win.show_tab("Preview")
    assert pump(app, 10, lambda: "slice" in names(pt.view))
    save_h5(wd / "cmp.h5", {}, slice=rng.random((2, 8, 8), dtype="f4"), xz=rng.random((2, 4, 8), dtype="f4"))
    variant = {"label": "a", "signal_mean": None, "background_mean": None, "background_std": None, "cnr": None,
               "window": [0.0, 1.0]}
    compared = {"artifacts": [str(wd / "cmp.h5")], "variants": [variant, variant | {"label": "b"}], "at": [1, 2, 3]}
    monkeypatch.setattr(jobs, "list_", lambda *a, **kw: [_job("recon.compare", {"tag": "t"}, compared)])
    # The pick brings t into view, which makes its preview.
    win._artifact("cmp.h5")
    pump(app, 0.3)
    gate.set()
    pump(app, 0.5)
    assert win.tag == "t" and names(pt.view) == ["variant slice", "variant xz"] and not pt.cnr.isHidden()


def test_a_preview_the_users_input_started_shows_over_a_compare_that_ended_before_it(app, win, monkeypatch):
    from tomo_pal.ops.recon import PreviewResult

    pt, wd, rng = win.tabs["Preview"], win.project.work_dir, np.random.default_rng(0)
    real, gate = dispatch.run, threading.Event()
    gate.set()

    def run(name, params, **kw):
        if name != "recon.preview":
            return real(name, params, **kw)
        gate.wait(10)
        z = 5 if params["z"] is None else params["z"]
        r = PreviewResult(center_px=64.5, tilt_deg=20.0, recipe=dict(win.project.data.recon), depth=12, at=(z, 8, 8), window=(0.0, 1.0))
        return r.with_arrays(slice=rng.random((16, 16), dtype="f4"), xz=rng.random((12, 16), dtype="f4"), yz=rng.random((12, 16), dtype="f4"))

    monkeypatch.setattr(dispatch, "run", run)
    win.set_context(tag="s")
    win.show_tab("Preview")
    assert pump(app, 10, lambda: "slice" in names(pt.view))
    gate.clear()
    pt.z.setValue(9)
    save_h5(wd / "cmp.h5", {}, slice=rng.random((2, 8, 8), dtype="f4"), xz=rng.random((2, 4, 8), dtype="f4"))
    variant = {"label": "a", "signal_mean": None, "background_mean": None, "background_std": None, "cnr": None,
               "window": [0.0, 1.0]}
    compared = {"artifacts": [str(wd / "cmp.h5")], "variants": [variant, variant | {"label": "b"}], "at": [1, 2, 3]}
    win._job_ended(_job("recon.compare", {"tag": "s"}, compared))
    gate.set()
    assert pump(app, 5, lambda: names(pt.view) == ["slice", "xz", "yz"])
    assert pt.cnr.isHidden() and " z 9 " in pt.info.text()


def _gated_previews(win, monkeypatch):
    """recon.preview, each call's (tag, z) logged, waiting on the gate returned, which is set."""
    from tomo_pal.ops.recon import PreviewResult

    real, gate, started, rng = dispatch.run, threading.Event(), [], np.random.default_rng(1)
    gate.set()

    def run(name, params, **kw):
        if name != "recon.preview":
            return real(name, params, **kw)
        started.append((params["tag"], params["z"]))
        gate.wait(10)
        z = 5 if params["z"] is None else params["z"]
        r = PreviewResult(center_px=64.5, tilt_deg=20.0, recipe=dict(win.project.data.recon), depth=12, at=(z, 8, 8), window=(0.0, 1.0))
        return r.with_arrays(slice=rng.random((16, 16), dtype="f4"), xz=rng.random((12, 16), dtype="f4"), yz=rng.random((12, 16), dtype="f4"))

    monkeypatch.setattr(dispatch, "run", run)
    return gate, started


def _compare_artifact(win, monkeypatch, tag):
    """artifacts/cmp.h5 in the tree, written by a done recon.compare of scan `tag`; the jobs' poll stopped,
    so it is shown by a pick alone."""
    wd, rng = win.project.work_dir, np.random.default_rng(0)
    (wd / "artifacts").mkdir(exist_ok=True)
    save_h5(wd / "artifacts" / "cmp.h5", {}, slice=rng.random((2, 8, 8), dtype="f4"), xz=rng.random((2, 4, 8), dtype="f4"))
    variant = {"label": "a", "signal_mean": None, "background_mean": None, "background_std": None, "cnr": None,
               "window": [0.0, 1.0]}
    compared = {"artifacts": [str(wd / "artifacts" / "cmp.h5")], "variants": [variant, variant | {"label": "b"}],
                "at": [9, 2, 3]}
    win.jobs.timer.stop()
    monkeypatch.setattr(jobs, "list_", lambda *a, **kw: [_job("recon.compare", {"tag": tag}, compared)])
    win.on_project()


@pytest.mark.parametrize("gone", [False, True])
def test_a_compare_picked_as_the_preview_a_z_move_asked_for_runs_stays_unless_its_file_is_gone(app, win, monkeypatch, gone):
    pt = win.tabs["Preview"]
    gate, started = _gated_previews(win, monkeypatch)
    _compare_artifact(win, monkeypatch, "s")
    win.set_context(tag="s")
    win.show_tab("Preview")
    assert pump(app, 10, lambda: "slice" in names(pt.view))
    gate.clear()
    pt.z.setValue(9)
    assert pump(app, 5, lambda: ("s", 9) in started)
    if gone:
        (win.project.work_dir / "artifacts" / "cmp.h5").unlink()
    win.tree.pick(("artifact", "artifacts/cmp.h5"))
    gate.set()
    if gone:
        # Nothing was shown for the pick: the preview it would have dropped shows.
        assert pump(app, 5, lambda: " z 9 " in pt.info.text())
        assert names(pt.view) == ["slice", "xz", "yz"] and pt.cnr.isHidden()
        return
    pump(app, 0.5)
    assert names(pt.view) == ["slice", "xz", "yz", "variant slice", "variant xz"] and not pt.cnr.isHidden()
    assert pt.info.text().startswith("job recon.compare: 2 variants at z 9")


@pytest.mark.parametrize("answered", [True, False])
def test_a_compare_pressed_as_a_z_moves_preview_runs_shows_now_over_it_if_answered_else_once_it_ends(
    app, win, monkeypatch, answered
):
    pt, wd, rng = win.tabs["Preview"], win.project.work_dir, np.random.default_rng(0)
    gate, started = _gated_previews(win, monkeypatch)
    save_h5(wd / "cmp.h5", {}, slice=rng.random((2, 8, 8), dtype="f4"), xz=rng.random((2, 4, 8), dtype="f4"))
    variant = {"label": "a", "signal_mean": None, "background_mean": None, "background_std": None, "cnr": None,
               "window": [0.0, 1.0]}
    compared = {"artifacts": [str(wd / "cmp.h5")], "variants": [variant, variant | {"label": "b"}], "at": [9, 2, 3]}
    done = _job("recon.compare", {"tag": "s", "z": 9}, compared, id="c1")
    listed = []
    if answered:
        monkeypatch.setattr(jobs, "answering", lambda *a: listed.append(done) or done)
    else:
        monkeypatch.setattr(jobs, "answering", lambda *a: None)
        monkeypatch.setattr(jobs, "submit", lambda *a: listed.append(done.model_copy(update={"status": "queued"})) or listed[0])
    monkeypatch.setattr(jobs, "list_", lambda *a, **kw: list(listed))
    win.set_context(tag="s")
    win.show_tab("Preview")
    assert pump(app, 10, lambda: "slice" in names(pt.view))
    gate.clear()
    pt.z.setValue(9)
    assert pump(app, 5, lambda: ("s", 9) in started)
    by_hand(pt.compare)
    if answered:
        assert pump(app, 5, lambda: not pt.cnr.isHidden())
        gate.set()
        pump(app, 0.5)
        assert names(pt.view)[-2:] == ["variant slice", "variant xz"] and not pt.cnr.isHidden()
        return
    gate.set()
    # The press dropped nothing: the preview it found running shows, then the job's end.
    assert pump(app, 5, lambda: " z 9 " in pt.info.text())
    listed[0] = done
    assert pump(app, 5, lambda: not pt.cnr.isHidden())
    assert names(pt.view)[-2:] == ["variant slice", "variant xz"]


def test_a_compare_an_agent_picks_after_selecting_its_scan_stays_as_that_scans_preview_ends(app, win, monkeypatch):
    pt = win.tabs["Preview"]
    gate, started = _gated_previews(win, monkeypatch)
    _scan(win.project, "t", shape=(32, 64))
    _compare_artifact(win, monkeypatch, "t")
    win.set_context(tag="s")
    win.show_tab("Preview")
    assert pump(app, 10, lambda: "slice" in names(pt.view))
    gate.clear()
    _remote(app, win, "select", kind="scan", value="t")
    assert pump(app, 5, lambda: ("t", None) in started)
    _remote(app, win, "select", kind="artifact", value="artifacts/cmp.h5")
    gate.set()
    pump(app, 0.5)
    assert win.tag == "t" and names(pt.view) == ["variant slice", "variant xz"] and not pt.cnr.isHidden()


@pytest.mark.gpu
def test_a_preview_is_made_again_only_as_its_inputs_change_and_a_compare_shown_stays(app, win, monkeypatch):
    pt = win.tabs["Preview"]
    previews = []
    run = pt.run
    monkeypatch.setattr(pt, "run", lambda op, p, done=None, channel=None, failed=None: previews.append(failed))
    win.set_context(tag="s")
    win.show_tab("Preview")
    pump(app, 0.2)
    assert len(previews) == 1
    # A project change leaving them, then the scan's center a blank center px binds to.
    win.on_project()
    assert len(previews) == 1
    win.project.commit(lambda f: setattr(f.find_scan("s"), "center_px", 65.0))
    win.on_project()
    assert len(previews) == 2
    previews[-1]("refused")
    pt.preview()
    pt.preview(again=True)
    assert len(previews) == 4

    monkeypatch.setattr(pt, "run", run)
    ended = []
    win.jobs.ended.connect(ended.append)
    pt.compare()
    assert pump(app, 120, lambda: ended) and ended[0].status == "done"
    assert not pt.cnr.isHidden() and "variant slice" in names(pt.view)
    monkeypatch.setattr(pt, "run", lambda op, p, done=None, channel=None, failed=None: previews.append(failed))
    # The job's own artifact, the tab hidden and shown, the artifact picked.
    win.on_project()
    win.show_tab("Raw")
    win.show_tab("Preview")
    pump(app, 0.2)
    win._select("artifact", "artifacts/" + os.path.basename(ended[0].result["artifacts"][0]))
    pump(app, 0.2)
    assert len(previews) == 4
    assert not pt.cnr.isHidden() and "variant slice" in names(pt.view)


def test_a_graph_saved_to_a_file_is_drawn_without_its_on_screen_hold(app, win, monkeypatch):
    plot = win.tabs["Align"].plot
    # Else matplotlib prints a callback's error and goes on.
    monkeypatch.setattr(plot.getBackend().fig.canvas.callbacks, "exception_handler", None)
    plot.saveGraph(io.BytesIO(), fileFormat="png")


@pytest.mark.parametrize("unlisted", [False, True], ids=["drawn", "listed for Korean"])
def test_a_graph_draws_its_hangul_title_in_a_font_that_has_it(app, scene, monkeypatch, unlisted):
    from tomo_pal.gui.window import MainWindow

    if not qt.QFontDatabase.families(qt.QFontDatabase.WritingSystem.Korean):
        pytest.skip("no font here has Hangul")
    monkeypatch.setitem(matplotlib.rcParams, "font.family", ["sans-serif"])
    if unlisted:
        # Qt draws it with a font matplotlib does not list.
        monkeypatch.setattr(qt.QRawFont, "familyName", lambda self: ".Unlisted")
    w = MainWindow(scene)
    plot = w.tabs["Align"].plot
    # BL7C's folders: "360도 step".
    plot.setGraphTitle("360도 step/Step_N1000_0p18s")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plot.saveGraph(io.BytesIO(), fileFormat="png")
    w.close()
    assert [str(c.message) for c in caught if "missing from font" in str(c.message)] == []


def test_the_volume_planes_follow_one_slider_once_and_3d_shows_the_binned_volume(app, win):
    win._select("volume", "v.h5")
    vt = win.tabs["Volume"]
    nz, ny, nx = vt.shape
    assert all(names(v) == ["v.h5", "fov", "cross"] for v in vt.views.values())
    assert pump(app, 20, lambda: vt._fov is not None)  # its arrival moves the planes too
    calls = []
    goto = vt._goto
    vt._goto = lambda: (calls.append(1), goto())
    vt.views["z"].model.dims.set_current_step(0, 5)
    pump(app, 0.2)
    # Each viewer's step moved by _goto does not call it again.
    assert len(calls) == 1 and vt.at == [5, ny // 2, nx // 2]
    assert vt.views["y"].model.dims.current_step[0] == ny // 2
    vt.pages.setCurrentIndex(1)
    pump(app, 0.2)
    assert names(vt.view3d) == []  # no binned volume yet
    ended = []
    win.jobs.ended.connect(ended.append)
    vt.bin()
    assert pump(app, 60, lambda: ended) and ended[0].status == "done"
    assert pump(app, 5, lambda: names(vt.view3d) == ["3D"])
    assert vt.view3d.model.layers["3D"].scale.tolist() == [2.0, 2.0, 2.0]
    vt.rendering.setCurrentText("iso")
    assert vt.view3d.model.layers["3D"].rendering == "iso"
    for n in (2, 3):
        vt.view3d.model.dims.ndisplay = n
        pump(app, 0.1)
        assert vt.view3d.model.dims.ndisplay == n


def test_the_volume_planes_of_an_unheld_volume_leave_its_file_replaceable(app, win, monkeypatch):
    monkeypatch.setattr(volume, "HOLD", False)
    win._select("volume", "v.h5")
    vt = win.tabs["Volume"]
    assert pump(app, 20, lambda: vt._fov is not None)
    assert all(type(v.model.layers["v.h5"].data) is np.ndarray for v in vt.views.values())
    path = win.project.work_dir / "v.h5"
    part = path.with_name("v.part.h5")
    part.write_bytes(path.read_bytes())
    os.replace(part, path)


def test_the_3d_window_is_that_of_what_its_rendering_draws(app, win):
    with h5py.File(win.project.work_dir / "v.h5") as f:
        vol = f["exchange/data"][()]
    with h5py.File(win.project.work_dir / "v_binned.h5", "w") as f:
        f["exchange/data"] = vol[::2, ::2, ::2]
    win._select("volume", "v.h5")
    vt = win.tabs["Volume"]
    vt.pages.setCurrentIndex(1)
    assert pump(app, 5, lambda: names(vt.view3d) == ["3D"])
    layer = vt.view3d.model.layers["3D"]
    for r, ray in (("mip", np.max), ("minip", np.min), ("average", np.mean)):
        vt.rendering.setCurrentText(r)
        lo, hi = layer.contrast_limits
        p = ray(layer.data, axis=0)
        # No more of it clipped than the window's percentiles clip.
        assert (p < lo).mean() <= 0.01 and (p > hi).mean() <= 0.01, r


def test_a_double_click_on_a_volume_plane_moves_the_cross_and_not_the_camera(app, win):
    win._select("volume", "v.h5")
    win.show_tab("Volume")
    pump(app, 0.2)
    vt = win.tabs["Volume"]
    view = vt.views["z"]
    canvas = view.qt_viewer.canvas
    cam = (view.model.camera.zoom, view.model.camera.center)
    at = (canvas.view.transform * canvas.view.scene.transform).map([40, 20])[:2]
    canvas._on_mouse_double_click(MouseEvent("mouse_double_click", pos=at, button=1))
    assert vt.at[1:] == [20, 40]
    assert (view.model.camera.zoom, view.model.camera.center) == cam


def test_the_fov_disk_is_centered_on_the_z_slice(app, win):
    win._select("volume", "v.h5")
    vt = win.tabs["Volume"]
    assert pump(app, 20, lambda: vt._fov is not None)
    _, ny, nx = vt.shape
    rad = vt._fov.arrays["radius"][vt.at[0]]
    corners = vt.views["z"].model.layers["fov"].data[0]
    assert rad > 0
    center = np.array([ny / 2, nx / 2])
    np.testing.assert_allclose([corners.min(0), corners.max(0)], [center - rad, center + rad])


def test_the_export_slices_follow_the_band_and_keep_a_hand_edit(app, win):
    win._select("volume", "v.h5")
    ex = win.tabs["Export"]
    nz = win.tabs["Volume"].shape[0]
    assert (ex.z0.value(), ex.z1.value()) == (0, nz)
    (win.project.work_dir / "fig.png").write_bytes(b"")
    band = {"z": [2, 20], "bin": 2, "tilt_deg": 20.0, "depth": nz}
    decide = {"group": "m", "field": "z_band", "value": band, "evidence": ["fig.png"], "method": "focus"}
    _elsewhere(app, lambda: dispatch.run("group.decide", decide, project=win.project, caller="cli"))
    # The window hears project.toml change on its own.
    assert pump(app, 10, lambda: (ex.z0.value(), ex.z1.value()) == (2, 21))
    ex.z0.setValue(5)
    heard = []
    on_project = ex.on_project
    ex.on_project = lambda: (heard.append(1), on_project())
    win.project.commit(lambda f: f.recon.update(filter_name="shepp"))
    assert pump(app, 10, lambda: heard)
    assert (ex.z0.value(), ex.z1.value()) == (5, 21)


def test_an_export_job_leaves_the_header_naming_the_volume(app, win):
    win._select("volume", "v.h5")
    ex = win.tabs["Export"]
    head = ex.info.text()
    assert head.startswith("<b>v.h5</b>")
    ended = []
    win.jobs.ended.connect(ended.append)
    ex.export("export.mip")
    assert pump(app, 60, lambda: ended) and ended[0].status == "done"
    pump(app, 0.1)
    assert ex.info.text() == head
    assert ex.exported.text().startswith(f"job {ended[0].id}: MIPs of slices")
    assert [p.getGraphTitle() for p in ex.mips.values()] == [f"MIP {t}" for _, t in MIPS]


def test_a_job_another_process_submits_shows_its_end_in_its_tab(app, win, project):
    ex = win.tabs["Export"]
    ended = []
    win.jobs.ended.connect(ended.append)
    win._select("volume", "v.h5")
    # Ended before a poll sees it running: told all the same.
    st = jobs.wait(project, jobs.submit(project, "export.mip", {"volume": "v.h5", "z": [0, 4]}, "mcp").id, JOB_S)
    assert st.status == "done"
    assert pump(app, 5, lambda: ended) and [s.id for s in ended] == [st.id]
    assert ex.exported.text().startswith(f"job {st.id}: MIPs of slices [0, 4)")
    pump(app, 1.5)
    assert len(ended) == 1


def test_a_volumes_jobs_artifact_picked_shows_with_its_volume_brought_into_view(app, win, project):
    ex = win.tabs["Export"]
    st = jobs.wait(project, jobs.submit(project, "export.mip", {"volume": "v.h5", "z": [0, 4]}, "mcp").id, JOB_S)
    assert st.status == "done"
    pump(app, 1.5)
    assert win.volume is None and ex.exported.text() == ""
    win._select("artifact", "artifacts/" + os.path.basename(st.result["artifacts"][0]))
    assert win.current_tab() is ex and (win.volume, win.tag) == ("v.h5", "s")
    assert ex.exported.text().startswith(f"job {st.id}: MIPs of slices [0, 4)")


def test_a_picked_artifact_is_told_to_its_tabs_on_pick_which_shows_it_as_a_jobs_end(win, monkeypatch):
    ex, heard = win.tabs["Export"], []
    result = {"artifacts": [str(win.project.work_dir / "v.tif")], "window": [0, 1], "shape": [1, 1, 1]}
    st = _job("export.tiff16", {"volume": "v.h5"}, result)
    monkeypatch.setattr(jobs, "list_", lambda *a, **kw: [st])
    monkeypatch.setattr(ex, "on_job", heard.append)
    win._artifact("v.tif")
    assert heard == [st]
    monkeypatch.setattr(ex, "on_pick", lambda st: heard.append("picked"))
    win._artifact("v.tif")
    assert heard == [st, "picked"]


def test_an_artifact_of_an_op_this_build_lacks_is_said_so(win, monkeypatch):
    st = _job("chem.face", {"series": "s"}, {"artifacts": [str(win.project.work_dir / "artifacts/s_stack_face.h5")]})
    monkeypatch.setattr(jobs, "list_", lambda *a, **kw: [st])
    win._artifact("artifacts/s_stack_face.h5")
    assert win.statusBar().currentMessage() == "artifacts/s_stack_face.h5: written by chem.face, which this build has not"
    assert not win.show_call("chem.face", {"series": "s"}, None)


def test_save_the_view_says_why_it_saves_nothing(win):
    vt = win.tabs["Volume"]
    vt.snapshot()
    assert win.statusBar().currentMessage() == "Volume: pick a volume in the project tree"
    (win.project.work_dir / "bad.h5").write_bytes(b"")
    win.set_context(volume="bad.h5")
    vt.snapshot()
    assert win.statusBar().currentMessage() == "Volume: bad.h5 could not be read: there is no view to save"
    assert not (win.project.work_dir / "artifacts" / "figures").exists()


def test_the_volume_header_reads_its_provenance_in_units(win):
    win._select("volume", "v.h5")
    assert win.tabs["Volume"].info.text().endswith("; tag s, bin 2, center 64.50 px, tilt 20°")


def test_a_volume_rewritten_at_its_path_is_loaded_again(app, win):
    vt, path = win.tabs["Volume"], win.project.work_dir / "v.h5"
    win._select("volume", "v.h5")
    nz = vt.shape[0]
    r = FocusResult(shape=vt.shape, step=1, peak_z=1, peak_focus=1.0, band=None, air=[], wrap=None)
    vt._show_focus({"volume": "v.h5"}, r.with_arrays(focus=np.ones(nz)))
    new = path.with_name("new.h5")
    with h5py.File(new, "w") as f:
        f["exchange/data"] = np.random.default_rng(1).random((nz + 2, 8, 8), dtype="f4")
    os.replace(new, path)
    win.on_project()
    # The focus by z was the old file's.
    assert vt.shape == (nz + 2, 8, 8) and vt.kept("focus") is None
    assert vt.info.text().endswith("; no provenance")


def test_the_volume_tab_shows_the_band_carried_to_the_volumes_tilt(app, win):
    (win.project.work_dir / "fig.png").write_bytes(b"")
    d20, d30 = _core.lamino_depth(32, 20.0), _core.lamino_depth(32, 30.0)
    band = {"z": [2, 20], "bin": 2, "tilt_deg": 20.0, "depth": d20}
    decide = {"group": "m", "field": "z_band", "value": band, "evidence": ["fig.png"], "method": "eye"}
    _elsewhere(app, lambda: dispatch.run("group.decide", decide, project=win.project, caller="cli"))
    with h5py.File(win.project.work_dir / "w.h5", "w") as f:
        f["exchange/data"] = np.random.default_rng(0).random((d30, 8, 8), dtype="f4")
        f.require_group("tomo_pal/provenance").attrs.update(tag="s", center_px=64.5, tilt_deg=30.0, bin=2)
    lo, hi = band_at((2, 20), d20, 20.0, 30.0, d30)
    assert (lo, hi) != (2, 20)
    win._select("volume", "w.h5")
    vt = win.tabs["Volume"]
    assert (vt.z0.value(), vt.z1.value()) == (lo, hi)
    # Read at bin 2, the band carried to bin 4 holds the rows that bin its own.
    with h5py.File(win.project.work_dir / "b.h5", "w") as f:
        f["exchange/data"] = np.random.default_rng(0).random((d30 // 2, 4, 4), dtype="f4")
        f.require_group("tomo_pal/provenance").attrs.update(tag="s", center_px=64.5, tilt_deg=30.0, bin=4)
    win._select("volume", "b.h5")
    assert (vt.z0.value(), vt.z1.value()) == band_at((1, 10), -(-d20 // 2), 20.0, 30.0, d30 // 2)


def test_the_volumes_band_is_its_scans_groups_whatever_group_is_in_view(app, win, monkeypatch):
    vt, wd, ran = win.tabs["Volume"], win.project.work_dir, []
    (wd / "fig.png").write_bytes(b"")
    depth = _core.lamino_depth(32, 20.0)
    band = {"z": [2, 20], "bin": 2, "tilt_deg": 20.0, "depth": depth}
    decide = {"group": "m", "field": "z_band", "value": band, "evidence": ["fig.png"], "method": "eye"}

    def elsewhere():
        dispatch.run("group.decide", decide, project=win.project, caller="cli")
        _scan(win.project, "t", shape=(32, 64))
        dispatch.run("scan.assign_group", {"tags": ["t"], "group": "n"}, project=win.project, caller="cli")

    _elsewhere(app, elsewhere)
    with h5py.File(wd / "o.h5", "w") as f:
        f["exchange/data"] = np.random.default_rng(0).random((depth, 8, 8), dtype="f4")
        f.require_group("tomo_pal/provenance").attrs.update(tag="gone", center_px=64.5, tilt_deg=20.0, bin=2)
    monkeypatch.setattr(vt, "figure", lambda op, r: "fig.png")
    r = FocusResult(shape=(depth, 8, 8), step=1, peak_z=5, peak_focus=1.0, band=None, air=[], wrap=None)
    r.with_arrays(focus=np.ones(depth))
    # Group n in view, the volume of a scan of group m: m's band, and m's to decide.
    win.set_context(tag="t")
    win.set_context(volume="v.h5")
    assert win.group == "n" and (vt.z0.value(), vt.z1.value()) == (2, 20)
    monkeypatch.setattr(win.runner, "run", lambda op, p, done, channel=None, failed=None: ran.append((op, p)))
    vt._show_focus({"volume": "v.h5"}, r)
    vt.z0.setValue(3)
    vt.decide_band()
    assert [(op, p["group"], p["value"]["z"]) for op, p in ran if op == "group.decide"] == [("group.decide", "m", [3, 20])]
    # A volume of a scan the project does not have is no group's.
    win.set_context(tag="s")
    win.set_context(volume="o.h5")
    assert win.group == "m" and (vt.z0.value(), vt.z1.value()) == (0, depth - 1)
    vt._show_focus({"volume": "o.h5"}, r)
    vt.decide_band()
    assert len([op for op, _ in ran if op == "group.decide"]) == 1
    assert "scan gone is not in the project" in win.statusBar().currentMessage()


def test_the_focus_curve_shades_the_band_air_and_z_wrap(app, win):
    vt = win.tabs["Volume"]
    f = [0.3] * 30 + [0.01] * 40 + [1.0] * 80
    r = FocusResult(shape=(150, 8, 8), step=1, peak_z=70, peak_focus=1.0, band=(70, 149), air=[(30, 69)], wrap=(0, 29))
    r.with_arrays(focus=np.array(f))
    vt._show_focus({"volume": win.volume}, r)
    x = {s.getName(): s.getPoints()[:, 0] for s in vt.plot.getItems() if isinstance(s, Shape)}
    shapes = {k: (v.min(), v.max()) for k, v in x.items()}
    assert shapes == {"suggested band 0": (70, 149), "air 0": (30, 69), "z wrap 0": (0, 29)}
    assert vt.plot.getGraphTitle().startswith(
        "suggested band [70, 149] (gray), air [30, 69] (blue), z wrap [0, 29] (orange)\n"
    )


def test_a_graph_shown_empty_names_the_button_that_draws_it(app, win):
    """Made, or cleared as a volume change clears Volume's and Export's, a
    graph shown with nothing says what draws it, in a caption of a label's
    type under its name alone for a title: silx's clear keeps the last
    result's title. Drawn, it has no caption. Preview's FRC is hidden while
    empty."""
    from tomo_pal.ops.export import WindowResult

    win._select("volume", "v.h5")
    r = FocusResult(shape=(150, 8, 8), step=1, peak_z=70, peak_focus=1.0, band=(70, 149), air=[(30, 69)], wrap=(0, 29))
    win.tabs["Volume"]._show_focus({"volume": win.volume}, r.with_arrays(focus=np.ones(150)))
    win.tabs["Export"]._show_window(WindowResult(z=(0, 8), window=(0.1, 0.9), span=(0.0, 1.0), hist=[1, 2, 3]))
    drawn = (win.tabs["Volume"].plot, win.tabs["Export"].hist)
    assert not any(p.caption.isVisibleTo(p) for p in drawn)
    win.set_context(volume=None)
    for tab in win.tabs.values():
        buttons = [b.text() for b in tab.controls.findChildren(qt.QPushButton)]
        for name, p in tab.graphs.items():
            if p.isVisibleTo(tab):
                assert p.getGraphTitle() == name and p.caption.isVisibleTo(p), (tab.NAME, name)
                assert p.caption.font() == tab.font() and p.caption.wordWrap(), (tab.NAME, name)
                assert any(b in p.caption.text() for b in buttons), (tab.NAME, name, p.caption.text())


def test_a_graph_cleared_shows_the_range_it_was_made_with(app, win):
    """silx's clear keeps the last result's limits, and with them its ×10ⁿ."""
    from tomo_pal.ops.export import WindowResult

    def limits():
        return {(t, n): (p.getXAxis().getLimits(), p.getYAxis().getLimits()) for t, tab in win.tabs.items()
                for n, p in tab.graphs.items()}

    made = limits()
    win._select("volume", "v.h5")
    r = FocusResult(shape=(150, 8, 8), step=1, peak_z=70, peak_focus=1.0, band=(70, 149), air=[(30, 69)], wrap=(0, 29))
    win.tabs["Volume"]._show_focus({"volume": win.volume}, r.with_arrays(focus=np.full(150, 1e-7)))
    win.tabs["Export"]._show_window(WindowResult(z=(0, 8), window=(0.1, 0.9), span=(0.0, 1.0), hist=[1, 2, 3]))
    assert limits() != made
    win.set_context(volume=None)
    assert limits() == made


@pytest.mark.parametrize("ndisplay, grid", [(2, True), (3, False)])
def test_a_canvas_made_over_layers_is_the_one_that_heard_them_inserted(app, ndisplay, grid):
    data = np.random.default_rng(0).random((3, 4, 8, 8), dtype="f4")

    def made(before: bool):
        v = Viewer("t")
        v.model.dims.ndisplay = ndisplay
        v.model.grid.enabled = grid
        for i in range(3 if before else 0):
            v.model.add_image(data[i], name=f"c {i}")
        v.show()
        pump(app, 0.1)
        for i in range(0 if before else 3):
            v.model.add_image(data[i], name=f"c {i}")
        # The scene is rebuilt as the event loop runs.
        pump(app, 0.1)
        qv, layers = v.qt_viewer, v.model.layers
        visuals = [qv.canvas.layer_to_visual[layer] for layer in layers]
        controls = qv.controls
        shown = [layer.name for layer in layers if controls.widgets[layer] is controls.currentWidget()]
        state = (
            [x.order for x in visuals],
            len({id(x.node.parent) for x in visuals}),
            shown,
            qv.canvas.camera._3D_camera.depth_value,
        )
        v.close_canvas()
        v.close()
        return state

    assert made(True) == made(False)


def test_a_canvas_rebuilds_its_scene_once_for_the_layers_changed_in_one_pass(app, monkeypatch):
    # napari rebuilds it, every layer's overlays, per layer, and collects
    # garbage, 0.3 s, per layer removed: 49 took minutes.
    built = []
    rebuild, collect = VispyCanvas._update_scenegraph, gc.collect

    def counted(self, event=None):
        built.append(len(self.viewer.layers))
        rebuild(self, event)

    def collected(*args):
        built.append("gc")
        return collect(*args)

    monkeypatch.setattr(VispyCanvas, "_update_scenegraph", counted)
    monkeypatch.setattr(gc, "collect", collected)
    v = Viewer("t")
    v.show()
    pump(app, 0.1)
    built.clear()
    v.model.grid.enabled = True
    for i in range(5):
        v.model.add_image(np.zeros((4, 4), "f4"), name=f"c {i}")
    pump(app, 0.1)
    v.clear()
    pump(app, 0.1)
    v.close_canvas()
    v.close()
    # The grid's at once, the layers' once each pass.
    assert built == [0, 5, "gc", 0]


def test_outlines_keep_their_width_in_screen_px_as_zoomed_refilled_and_drawn(app):
    v = Viewer("t")
    layer = v.add_outlines(name="o", px=2)
    v.model.camera.zoom = 0.25
    # Set as data, napari's width is 1; drawn by hand, the current one.
    layer.data = [(np.array([[0, 0], [0, 9]]), "line"), (np.array([[0, 0], [9, 0]]), "line")]
    assert layer.edge_width == [8, 8] and layer.current_edge_width == 8
    v.model.camera.zoom = 4
    assert layer.edge_width == [0.5, 0.5] and layer.current_edge_width == 0.5
    v.close()


def test_an_image_made_after_outlines_goes_under_them_and_one_refilled_stays(app):
    v = Viewer("t")
    v.replace("a", np.zeros((4, 4)))
    v.add_outlines(name="ROI")
    v.replace("b", np.zeros((4, 4)))
    v.replace("a", np.ones((4, 4)))
    assert names(v) == ["a", "b", "ROI"]
    v.close()


def test_a_viewers_mode_buttons_lead_naparis_row_and_name_its_3d_mode(app):
    v = Viewer("t")
    row = v.qt_viewer.viewerButtons.layout()
    assert [row.itemAt(i).widget() for i in (0, 1)] == [v.zoom_mode, v.pan_mode]
    assert v.zoom_mode.isChecked() and v.zoom_mode.toolTip() == "Zoom mode"
    v.model.dims.ndisplay = 3
    assert v.zoom_mode.toolTip() == "Rotate mode"
    v.pan_mode.click()
    assert v.pan_mode.isChecked() and not v.zoom_mode.isChecked()
    v.close()


def test_overlays_leave_the_image_active_and_its_controls_shown(app, win):
    from napari.layers import Image, Points

    v = Viewer("t")
    img = v.model.add_image(np.zeros((16, 16)))
    v.add_outlines(name="o")
    v.add_outlines(name="ROI", by_hand=True)
    v.add_overlay(Points(name="p"))
    assert v.model.layers.selection.active is img and set(v.model.layers.selection) == {img}
    # Once made, the controls are the image's.
    assert v.qt_viewer.controls.currentWidget() is v.qt_viewer.controls.widgets[img]
    v.close()
    # And in the window: the Volume planes under their fov and cross.
    win._select("volume", "v.h5")
    win.show_tab("Volume")
    pump(app, 0.2)
    for view in win.tabs["Volume"].views.values():
        assert isinstance(view.model.layers.selection.active, Image)


def test_outlines_are_highlighted_under_the_cursor_only_if_drawn_by_hand(app):
    v = Viewer("t")
    v.model.add_image(np.zeros((16, 16)))
    line = np.array([[8.0, 0], [8, 15]])
    for by_hand in (False, True):
        layer = v.add_outlines([line], shape_type="line", by_hand=by_hand)
        v.model.layers.selection.active = layer
        # The status bar's look up, as the cursor moves over it.
        assert layer.get_value((8, 4), world=True)[0] == 0
        assert (layer._outline_shapes()[0] is not None) == by_hand
    v.close()


def test_an_overlays_visual_is_made_once_a_pass_and_only_while_it_is_shown(app, monkeypatch):
    # napari makes every layer's four, hidden, as it maps the layer and again
    # as it rebuilds the scene: half of a sweep's 27 s.
    made = []

    def counted(overlay, **kwargs):
        made.append(type(overlay).__name__)
        return create_vispy_overlay(overlay, **kwargs)

    monkeypatch.setattr("napari._vispy.canvas.create_vispy_overlay", counted)
    v = Viewer("t")
    v.show()
    v.model.grid.enabled = True
    boxed = Image(np.zeros((4, 4), "f4"), name="boxed")
    boxed._overlays["bounding_box"].visible = True
    v.model.layers.extend([Image(np.zeros((4, 4), "f4"), name="c 0"), boxed])
    pump(app, 0.1)
    assert made == ["BoundingBoxOverlay"]
    made.clear()
    scale_bar, colorbar = v.model._overlays["scale_bar"], v.model.layers["c 0"]._overlays["colorbar"]
    scale_bar.visible = colorbar.visible = True
    pump(app, 0.1)
    canvas = v.qt_viewer.canvas
    try:
        assert sorted(made) == ["ColorBarOverlay", "ScaleBarOverlay"]
        assert canvas._overlay_to_visual[scale_bar][0].node.visible
        assert canvas._layer_overlay_to_visual[v.model.layers["c 0"]][colorbar].node.visible
    finally:
        v.close_canvas()
        v.close()


def test_a_layer_added_as_its_grid_is_turned_on_is_drawn_in_it(app):
    v = Viewer("t")
    v.show()
    # Align's rings, in one view, then its sweep in a grid.
    v.model.add_image(np.zeros((4, 4), "f4"), name="mean")
    pump(app, 0.1)
    v.clear()
    v.model.grid.enabled = True
    v.model.add_image(np.zeros((4, 4), "f4"), name="c 0")
    pump(app, 0.1)
    canvas = v.qt_viewer.canvas
    try:
        assert canvas.layer_to_visual[v.model.layers["c 0"]].node.parent is canvas.grid_views[0].scene
    finally:
        v.close_canvas()
        v.close()


def test_a_viewers_napari_buttons_and_its_docks_find_their_icons(app):
    v = Viewer("t")
    qv = v.qt_viewer
    for w in (qv, qv.dockLayerControls, qv.dockLayerList):
        icons = re.findall(r'url\("(theme_light:/[^"]+)"\)', w.styleSheet())
        assert icons and all(qt.QFile.exists(i) for i in icons)
    v.close_canvas()
    v.close()


def docks(v):
    """Whether viewer `v`'s layer controls and list show."""
    return [d.isVisible() for d in (v.qt_viewer.dockLayerControls, v.qt_viewer.dockLayerList)]


def fitted(app, win):
    """Events until the window has fitted its right column and laid it out:
    a viewer's first show makes its canvas, which with the events after it
    can outlast a fixed wait."""
    assert pump(app, 5, until=lambda: not win._fit.isActive())
    pump(app, 0.2)


def test_the_header_shows_the_workflow_and_a_click_switches_it(app, win, monkeypatch):
    bar = win.workflow_bar
    tomo, lamino = bar.geometry.buttons()
    single, xanes = bar.energy.buttons()
    assert lamino.isChecked() and single.isChecked() and "Lamino" in bar.workflow.text()
    assert 'kind = "lamino"' in bar.hint.text() and "[energy]" not in bar.hint.text()
    asked = []
    monkeypatch.setattr(qt.QMessageBox, "question", lambda *a: asked.append(a[2]) or qt.QMessageBox.No)
    tomo.click()
    # Tomo clears the tilt, asked first.
    assert "Clear the tilt 20°" in asked[0] and lamino.isChecked()
    assert win.project.reload().geometry.kind == "lamino"
    monkeypatch.setattr(qt.QMessageBox, "question", lambda *a: qt.QMessageBox.Yes)
    tomo.click()
    assert pump(app, 10, lambda: win.project.data.geometry.kind == "tomo" and win.labelTilt.isHidden())
    assert win.project.data.geometry.tilt_deg is None
    xanes.click()
    assert pump(app, 10, lambda: "XANES 3D" in bar.workflow.text()) and "[energy]" in bar.hint.text()

    def in_series(f):
        f.scan[0].series, f.scan[0].energy_ev = "e", 8333.0

    win.project.commit(in_series)
    win.on_project()
    # Refused: a scan is in an energy series. project.toml's watcher can put
    # the bar back on XANES before the refusal comes.
    single.click()
    assert pump(app, 10, lambda: "energy series" in win.statusBar().currentMessage() and xanes.isChecked())
    assert win.project.reload().energy == Energy()


def _fly(root, name, ev):
    _frames(root / name, [f"TOMO_{i:05}.tif" for i in range(4)] + ["FF_00000.tif"])
    meta = {"exptime": 0.5, "numprj": 4, "scan_speed": 180.0, "current_energy": ev}
    (root / name / "metadata.txt").write_text(json.dumps(meta))


def test_a_new_project_takes_the_workflow_picked_its_energies_suggested(app, tmp_path):
    raw = tmp_path / "raw"
    # A setpoint and its readback are one energy.
    _fly(raw, "a", 8333.0)
    _fly(raw, "b", 8332.9)
    assert detect(str(raw)) == ("2 scans · at 8332.9 eV", False)
    _fly(raw, "c", 8340.0)
    assert detect(str(raw)) == ("3 scans · energies 8332.9–8340.0 eV in 2 steps", True)
    with pytest.raises(TomoPalError, match=re.escape(str(tmp_path / "none"))):
        detect(str(tmp_path / "none"))

    d = NewProjectDialog()
    assert d.create_button.text() == "Create Lamino project" and not d.create_button.isEnabled()
    d.set_raw(str(raw))
    assert d.detected.text().endswith("→ suggests XANES") and d.create_button.text() == "Create Lamino XANES project"
    d.cards.button(WORKFLOWS.index(("tomo", True))).click()
    assert d.create_button.text() == "Create XANES 3D project" and not d.create_button.isEnabled()
    d.set_work(str(raw / "w"))
    d.create_button.click()
    assert "under the raw root" in d.error.text() and d.project is None and not (raw / "w").exists()
    d.set_work(str(tmp_path / "w"))
    d.create_button.click()
    assert d.result() == qt.QDialog.Accepted
    f = d.project.data
    assert (f.geometry.kind, f.energy, f.project.raw_root) == ("tomo", Energy(), str(raw))
    # Given project.toml's path, no work directory is asked.
    d = NewProjectDialog(str(tmp_path / "v" / "project.toml"))
    d.set_raw(str(tmp_path / "none"))
    assert str(tmp_path / "none") in d.detected.text() and d.create_button.isEnabled()
    d.create_button.click()
    assert d.project.data.geometry.kind == "lamino" and d.project.data.energy is None


def test_a_viewers_docks_leave_the_window_its_size(app, win):
    win.resize(1600, 1000)
    pump(app, 0.2)
    for name in ("Raw", "Align", "Preview", "Volume", "Batch"):
        win.show_tab(name)
        fitted(app, win)
        assert (win.width(), win.height()) == (1600, 1000), name


def test_the_window_fits_a_laptops_screen_and_a_tab_too_big_for_it_scrolls(app, win):
    assert win.minimumSizeHint().width() <= 1280 and win.minimumSizeHint().height() <= 720
    win.resize(1280, 720)
    win.show_tab("Export")
    pump(app, 0.2)
    et = win.tabs["Export"]
    assert et.width() >= et.minimumSizeHint().width() > et.parentWidget().width()
    assert et.parentWidget().parentWidget().horizontalScrollBar().maximum() > 0
    # The docks under the tabs ask a strip, three rows of jobs; the tabs take the rest.
    t = win.jobs.table
    assert t.viewport().height() == 3 * t.verticalHeader().defaultSectionSize()


def test_a_tab_scrolls_only_when_shorter_than_its_least_height(app, win):
    """Volume's and Export's word-wrapped labels give their layouts a height
    for width, which the scroll area reads as the least."""
    win.resize(1600, 1000)
    win._select("volume", "v.h5")
    _every_tab_shown(win)
    for tab in win.tabs.values():
        win.show_tab(tab.NAME)
        pump(app, 0.2)
        page = tab.parentWidget().parentWidget()
        assert tab.minimumSizeHint().height() <= page.viewport().height(), tab.NAME
        assert page.verticalScrollBar().maximum() == 0, tab.NAME
    win.resize(1280, 720)
    win.show_tab("Volume")
    pump(app, 0.2)
    vt = win.tabs["Volume"]
    assert vt.height() == vt.layout().totalMinimumHeightForWidth(vt.width()) > vt.parentWidget().height()


def test_a_right_column_too_short_for_its_docks_scrolls_each_to_its_last_control(app, win):
    """Align's parameters and a layer's controls ask more than a laptop's
    height: each dock scrolls over all of its widget, the Shift curve
    section's last row too."""
    win._select("scan", "s")
    at, _ = _ambiguous_sweep(app, win)
    for size in ((1100, 700), (1, 1)):
        win.resize(*size)
        fitted(app, win)
        docks = [
            d for d in win.findChildren(qt.QDockWidget)
            if d.isVisible() and win.dockWidgetArea(d) == qt.Qt.RightDockWidgetArea
        ]
        assert len(docks) == 3
        for d in docks:
            scroll = win.stackParams.currentWidget() if d is win.dockParams else d.widget()
            bar, inner = scroll.verticalScrollBar(), scroll.widget()
            assert inner.height() >= inner.minimumSizeHint().height(), (size, d.windowTitle())
            assert scroll.viewport().height() + bar.maximum() == inner.height(), (size, d.windowTitle())
        scroll = win.stackParams.currentWidget()
        assert scroll.widget() is at.controls and scroll.verticalScrollBar().maximum() > 0, size
        (last,) = [b for b in at.controls.findChildren(qt.QPushButton) if b.text() == "Apply roll"]
        scroll.ensureWidgetVisible(last, 0, 0)
        pump(app, 0.1)
        assert scroll.viewport().rect().contains(qt.QRect(last.mapTo(scroll.viewport(), qt.QPoint(0, 0)), last.size()))


def test_a_column_too_short_for_its_docks_whole_has_the_layer_docks_as_tabs(app, win):
    """One px under the height that shows the parameters, layer controls and
    layer list whole, the two layer docks are tabs of one another, the
    controls in front; at it they are apart again, the list last. The height
    alone decides: shrunk, grown and shrunk, the column is as it was."""
    win._select("scan", "s")
    at, _ = _ambiguous_sweep(app, win)
    fitted(app, win)
    qv = at.view.qt_viewer
    params, controls, layers = win.dockParams, qv.dockLayerControls, qv.dockLayerList
    gap = win.style().pixelMetric(qt.QStyle.PM_DockWidgetSeparatorExtent, None, win)
    whole = 2 * gap
    for d in (params, controls, layers):
        scroll = win.stackParams.currentWidget() if d is params else d.widget()
        whole += d.minimumSizeHint().height() - d.widget().minimumSizeHint().height() + scroll.want(barred=True)
    # The window's height over its column's.
    least = whole + win.height() - (win.statusBar().y() - params.y())

    def column(height):
        win.resize(win.width(), height)
        fitted(app, win)
        shown = [d for d in (params, controls, layers) if d.isVisible() and win.rect().contains(d.geometry())]
        return [(d.windowTitle(), d.geometry()) for d in sorted(shown, key=lambda d: d.y())]

    def tabbed():
        return layers in win.tabifiedDockWidgets(controls)

    short = column(least - 1)
    assert tabbed() and [name for name, _ in short] == ["Parameters", "layer controls"]
    apart = column(least)
    assert not tabbed() and [name for name, _ in apart] == ["Parameters", "layer controls", "layer list"]
    assert all(d.widget().verticalScrollBar().maximum() == 0 for d in (controls, layers))
    assert column(least - 1) == short and tabbed()
    assert column(700) == column(700) and tabbed()
    # Each with the room of both, where a dock of three had its least.
    both = controls.minimumSizeHint().height() + layers.minimumSizeHint().height() + gap
    assert win.statusBar().y() - controls.y() == both and params.height() < whole - both
    assert column(least) == apart and not tabbed()
    # The list the user picked stays in front, apart and tabbed again.
    column(700)
    layers.raise_()
    assert [name for name, _ in column(700)] == ["Parameters", "layer list"]
    column(least)
    assert [name for name, _ in column(700)] == ["Parameters", "layer list"] and tabbed()
    controls.raise_()
    # A tab with no layer docks keeps its column; a dock the user floated is left where it is.
    win.show_tab("Data")
    assert [name for name, _ in column(700)] == ["Parameters"]
    win.show_tab("Align")
    column(700)
    controls.setFloating(True)
    column(least)
    column(700)
    assert controls.isFloating() and not tabbed() and layers.isVisible() and not layers.isFloating()


def test_a_preview_result_and_the_focus_plot_leave_the_views_their_height(app, win):
    win.resize(1600, 1000)
    pt, vt = win.tabs["Preview"], win.tabs["Volume"]
    win.show_tab("Preview")
    pump(app, 0.2)
    pt.frc.addCurve(np.arange(256) / 512, np.linspace(1, 0, 256), legend="FRC")
    pt._result(pt.frc)
    pump(app, 0.2)
    h = pt.frc.height()
    assert pt.view.height() >= h >= pt.frc.minimumHeight()
    win.resize(1600, 1200)
    pump(app, 0.2)
    assert pt.frc.height() == h
    # The focus plot is on the Slices page, not under the 3D view.
    win._select("volume", "v.h5")
    vt.pages.setCurrentIndex(1)
    pump(app, 0.2)
    assert vt.view3d.height() > 0.8 * vt.height()


def test_the_right_columns_docks_show_their_contents_whole_and_the_layer_list_the_rest(app, win):
    win.resize(1600, 1000)
    win.tabs["Raw"].view.replace("img", np.zeros((8, 8), "f4"))
    for name in ("Raw", "Align", "Preview", "Volume", "Raw"):
        win.show_tab(name)
        fitted(app, win)
        assert win.stackParams.currentWidget().verticalScrollBar().maximum() == 0, name
    qv = win.tabs["Raw"].view.qt_viewer
    assert qv.dockLayerControls.widget().verticalScrollBar().maximum() == 0
    assert qv.dockLayerList.height() > qv.dockLayerList.minimumSizeHint().height()


def test_the_jobs_and_log_docks_stay_out_of_the_right_column_whose_docks_are_fitted(win):
    # The column's fit asks each of its docks its contents' height, which only a dock made for it answers.
    for dock in (win.dockJobs, win.dockLog):
        assert dock.allowedAreas() == qt.Qt.BottomDockWidgetArea


def test_a_viewer_makes_its_canvas_when_first_shown_and_shows_its_docks_while_it_is(app, win):
    at, vt = win.tabs["Align"], win.tabs["Volume"]
    assert not any(v._qt_viewer for t in win.tabs.values() for v in t.viewers)
    win.show_tab("Align")
    pump(app, 0.2)
    assert at.view._qt_viewer and docks(at.view) == [True, True]
    win._select("volume", "v.h5")
    pump(app, 0.2)
    # The 3D viewer is on a page not yet shown.
    assert [v._qt_viewer is not None for v in vt.viewers] == [True, True, True, False]
    assert docks(vt.views["z"]) == [True, True] and docks(at.view) == [False, False]
    vt.pages.setCurrentIndex(1)
    pump(app, 0.2)
    assert docks(vt.view3d) == [True, True] and docks(vt.views["z"]) == [False, False]
    vt.pages.setCurrentIndex(0)
    pump(app, 0.2)
    assert docks(vt.view3d) == [False, False] and docks(vt.views["z"]) == [True, True]


def test_naparis_buttons_act_on_the_viewer_whose_layer_list_shows(app, win, monkeypatch):
    from napari.layers.shapes._shapes_constants import Mode

    raised = []
    monkeypatch.setattr(sys, "excepthook", lambda t, e, tb: raised.append(e))
    vt, pt = win.tabs["Volume"], win.tabs["Preview"]
    win._select("volume", "v.h5")
    win.show_tab("Volume")
    pump(app, 0.2)
    # The z slice's: the xz and yz views have no layer list.
    vt.views["z"].qt_viewer.viewerButtons.gridViewButton.click()
    assert vt.views["z"].model.grid.enabled and not vt.views["y"].model.grid.enabled
    win.show_tab("Preview")
    pump(app, 0.2)
    pt._roi_layer()
    qv = pt.view.qt_viewer
    roi = pt.view.model.layers["ROI"]
    # A layer's, on the active layer.
    qv.controls.widgets[roi]._MODE_BUTTONS[Mode.SELECT].click()
    assert roi.mode == "select"
    qv.layerButtons.deleteButton.click()
    assert "ROI" not in pt.view.model.layers
    assert raised == [] and qv.viewerButtons.consoleButton.isHidden()


def _control(state, name):
    return next(c for c in state["controls"] if c["name"] == name)


class _Put(OutputParams):
    out: OutPath


def _put(ctx, p):
    """Write nothing."""
    return Result()


def test_an_agents_press_decides_as_the_agent_and_may_not_confirm_its_decisions(app, win):
    win.set_context(tag="s")
    (win.project.work_dir / "fig.png").write_bytes(b"")
    decide = {"field": "roll_deg", "value": -0.25, "evidence": ["fig.png"], "method": "focus"}
    with prompts.answering([], win.project):
        win.runner.run("geometry.decide", decide, lambda r: None)
    assert pump(app, 10, lambda: win.project.reload().geometry.decisions)
    assert status.source(win.project.reload().geometry, "roll_deg") == "agent"
    assert pump(app, 10, win.pushButtonConfirm.isVisible)
    with pytest.raises(TomoPalError, match="Confirm agent decisions makes the agent's decisions the user's: it is its user's to press"):
        _remote(app, win, "press", scope="Window", control="Confirm agent decisions")
    assert status.source(win.project.reload().geometry, "roll_deg") == "agent"


def test_an_agent_saves_only_to_a_new_file_and_answers_what_exists_within_its_press(app, win, project, monkeypatch):
    kept = win.project.work_dir / "kept.h5"
    kept.write_bytes(b"old")
    with prompts.answering([str(kept)], win.project) as asked:
        assert prompts.save_file(win, "Save results", str(win.project.work_dir), "*.h5") == ""
    assert asked[0]["declined"] == f"{kept} exists, and an agent saves only to a new file" and kept.read_bytes() == b"old"
    # Nor where an op writes no file: one of a series' files, which its ops find by name.
    fit = win.project.work_dir / "artifacts/t_chem_fit_wl_kernel.h5"
    with prompts.answering(["artifacts/t_chem_fit_wl_kernel.h5"], win.project) as asked:
        assert prompts.save_file(win, "Save results", str(win.project.work_dir), "*.h5") == ""
    assert asked[0]["declined"] == f"{fit} is named, case aside, as chem.fit's file of a series: give another name"
    # Nor the file a link so named opens, which the save would write by its real name.
    link, real = win.project.work_dir / "artifacts/u_stack.h5", win.project.work_dir / "big/u_stack.h5"
    link.parent.mkdir(exist_ok=True)
    try:
        link.symlink_to(real)
    except OSError:  # no links here
        pass
    else:
        with prompts.answering(["artifacts/u_stack.h5"], win.project) as asked:
            assert prompts.save_file(win, "Save results", str(win.project.work_dir), "*.h5") == ""
        said = "move away the link between them, or give another name"
        assert asked[0]["declined"] == f"{real} is {link}, named, case aside, as energy.stack's file of a series: {said}"
        link.unlink()
        # Nor a link that loops: it is there, though nothing opens through it.
        loop = win.project.work_dir / "artifacts/loop.h5"
        loop.symlink_to(loop)
        with prompts.answering(["artifacts/loop.h5"], win.project) as asked:
            assert prompts.save_file(win, "Save results", str(win.project.work_dir), "*.h5") == ""
        assert asked[0]["declined"] == f"{loop} exists, and an agent saves only to a new file"
        loop.unlink()
    # An output that exists is asked about in the press, which answers it.
    monkeypatch.setattr(qt.QMessageBox, "question", lambda *a: pytest.fail("a dialog opened"))
    o = build("test.put", cost="instant", params=_Put, result=Result, fn=_put)
    monkeypatch.setitem(REGISTRY, o.name, o)
    out = win.project.work_dir / "e.png"
    out.write_bytes(b"")
    ran = []
    monkeypatch.setattr(dispatch, "run", lambda name, params, **kw: ran.append(params) or Result())
    with prompts.answering([True], win.project) as asked:
        win.runner.run("test.put", {"out": str(out)}, lambda r: None)
    assert asked[0]["answer"] is True and pump(app, 10, lambda: ran)
    assert ran[-1]["overwrite"] is True


def test_an_agent_reads_sets_and_presses_a_tabs_controls_as_its_user_does(app, win):
    _remote(app, win, "select", kind="scan", value="s")
    st = _remote(app, win, "controls", scope="Raw")
    assert win.current_tab() is win.tabs["Raw"] and st["scope"] == "Raw"
    step = {"name": "every n-th", "kind": "number", "value": 10, "range": [1, 1000], "section": "Mean projection"}
    assert _control(st, "every n-th") == step and _control(st, "Mean")["kind"] == "button"
    # Names met twice carry their section; Qt's own buttons are no control.
    st = _remote(app, win, "controls", scope="Align")
    assert _control(st, "Shift curve: method")["section"] == "Shift curve"
    assert not [c for c in _remote(app, win, "controls", scope="Window")["controls"] if c["name"].startswith("button")]
    # Set and pressed, the op runs as the user's click runs it.
    st = _remote(app, win, "set", scope="Raw", control="every n-th", value=4)
    assert _control(st, "every n-th")["value"] == 4 and st["asked"] == []
    assert _remote(app, win, "press", scope="Raw", control="Mean")["asked"] == []
    assert pump(app, 20, lambda: "mean" in names(win.tabs["Raw"].view))
    log = [json.loads(line) for line in dispatch.log_path(win.project).read_text().splitlines()]
    assert [(e["caller"], e["params"]["step"]) for e in log if e["op"] == "raw.mean_projection"] == [("agent", 4)]
    # Text is entered as typed, a choice is one of its list.
    st = _remote(app, win, "set", scope="Align", control="Shift curve: method", value="reprojection rounds")
    assert _control(st, "at most rounds").get("enabled", True)
    assert _control(st, "Shift curve: method")["value"] == "reprojection rounds"
    st = _remote(app, win, "set", scope="Align", control="tilt °", value="19.5")
    assert win.tabs["Align"].tilt.text() == "19.5" and _control(st, "tilt °")["value"] == "19.5"
    for args, why in (
        ({"scope": "Raw", "control": "every n-th", "value": 0}, "Raw's every n-th takes 1 to 1000, not 0"),
        ({"scope": "Raw", "control": "every n-th", "value": "4"}, "takes a number, not '4'"),
        ({"scope": "Align", "control": "Shift curve: method", "value": "guess"}, "choices: focus climb, reprojection rounds"),
        ({"scope": "Raw", "control": "Mean", "value": 1}, "Raw's Mean is a button, not a text or"),
        ({"scope": "Raw", "control": "Median", "value": 1}, "Raw has no control Median; controls: every n-th, Mean,"),
        ({"scope": "Rwa", "control": "Mean", "value": 1}, "no tab Rwa; tabs: Data, Raw,"),
        ({"scope": "Energy", "control": "Mean", "value": 1}, "tab Energy is hidden"),
    ):
        with pytest.raises(TomoPalError, match=re.escape(why)):
            _remote(app, win, "set", **args)
    for name in ("Quit", "Open project…"):
        with pytest.raises(TomoPalError, match="ends the window"):
            _remote(app, win, "press", scope="Window", control=name)
    assert win.isVisible()


def test_an_agent_sets_the_op_dialogs_params_in_its_scroll_area_and_runs_it(app, win):
    win.set_context(tag="s")
    _remote(app, win, "press", scope="Window", control="Run op…")
    st = _remote(app, win, "controls", scope="Window")
    (op,) = [c for c in st["controls"] if c["kind"] == "choice" and any("raw.mean_projection" in x for x in c["choices"])]
    mean = next(x for x in op["choices"] if "raw.mean_projection" in x)
    st = _remote(app, win, "set", scope="Window", control=op["name"], value=mean)
    assert (_control(st, "tag")["value"], _control(st, "tag")["section"]) == ("s", "Run op")
    _remote(app, win, "set", scope="Window", control="step", value="4")
    _remote(app, win, "press", scope="Window", control="Run")
    log = dispatch.log_path(win.project)

    def ran():
        lines = log.read_text().splitlines() if log.exists() else []
        return [(e["caller"], e["params"]["step"]) for e in map(json.loads, lines) if e["op"] == "raw.mean_projection"]

    assert pump(app, 20, lambda: ran() == [("agent", 4)])
    win.findChild(RunOpDialog).close()


def test_a_tab_widgets_page_holds_controls_and_its_tab_bar_none(app, win):
    d = qt.QDialog(win, windowTitle="Pages")
    pages = qt.QTabWidget(tabsClosable=True)
    page = qt.QWidget()
    qt.QFormLayout(page).addRow("depth", qt.QLineEdit())
    pages.addTab(page, "one")
    qt.QVBoxLayout(d).addWidget(pages)
    d.show()
    pump(app, 0.1)
    st = _remote(app, win, "controls", scope="Window")
    assert {(c["name"], c["kind"]) for c in st["controls"] if c.get("section") == "Pages"} == {
        ("pages", "pages"),
        ("depth", "text"),
    }
    d.close()


def _reads(label):
    """What its user reads on `label`: Qt's own reading, a screen reader's."""
    return qt.QAccessible.queryAccessibleInterface(label).text(qt.QAccessible.Name)


@pytest.mark.parametrize("said", ["<b>x</b> and a <= b", "a <= b and <b>x</b>"], ids=["tag_first", "tag_after"])
def test_a_message_reads_on_its_label_as_it_is_to_its_user_and_an_agent(app, win, monkeypatch, said):
    def refuse(*_):
        raise TomoPalError(said)

    monkeypatch.setattr(dispatch, "gpu_busy", refuse)
    monkeypatch.setattr(dispatch, "allowed_gpus", lambda p: [1])
    monkeypatch.setattr("tomo_pal.gui.tabs.volume.data", refuse)
    bt, vt, at = win.tabs["Batch"], win.tabs["Volume"], win.tabs["Align"]
    win.set_context(tag="s", volume="v.h5")
    bt._locks()
    vt._no_fov(said)
    rounds = [{"center_px": 64.0, "band_focus": 1.0, "gain": g, "cc_median": 0.9, "mean_dx_px": 0.0,
               "next_center_px": 64.0, "change_px": c, "curve": "artifacts/a.h5"} for g, c in ((None, None), (0.0, 0.3))]
    loop = {"rounds": rounds, "curve": "artifacts/a.h5", "artifacts": [], "converged": False, "stop_reason": said}
    at.on_job(_job("align.curve_loop", {"tag": "s", "max_rounds": 12}, loop))
    shown = {
        "Batch": {"gpus": f"GPUs: {said}"},
        "Volume": {"info": f"v.h5: {said}", "fov": f"field of view: {said}"},
        "Align": {"verdict": f"; not converged: {said}"},
    }
    for scope, labels in shown.items():
        says = _remote(app, win, "controls", scope=scope)["says"]
        for name, end in labels.items():
            user = _reads(getattr(win.tabs[scope], name))
            assert user.endswith(end) and says[name] == user, (scope, name, user, says[name])


def test_a_controls_tip_reads_to_an_agent_as_its_user_reads_it(app, win):
    win.set_context(tag="s")
    RunOpDialog(win, "raw.mean_projection").show()
    tip = _control(_remote(app, win, "controls", scope="Window"), "tag")["tip"]
    assert tip == win.findChild(RunOpDialog).form()._fields["tag"][0].toolTip() == "<class 'str'>"
    win.findChild(RunOpDialog).close()


@pytest.mark.parametrize("said", ["<b>x</b> and a <= b", "a <= b and <b>x</b>"], ids=["tag_first", "tag_after"])
def test_a_question_or_a_warning_shows_its_text_as_it_is(app, win, monkeypatch, said):
    shown = []

    def box(parent, title, text, *_):
        b = qt.QMessageBox(qt.QMessageBox.Question, title, text)
        shown.append(_reads(b.findChild(qt.QLabel, "qt_msgbox_label")))
        return qt.QMessageBox.No

    monkeypatch.setattr(qt.QMessageBox, "question", box)
    monkeypatch.setattr(qt.QMessageBox, "warning", box)
    prompts.confirm(win, f"{said}?")
    prompts.warn(win, "Open project", said)
    assert shown == [f"{said}?", said]


def test_a_control_is_named_by_the_label_its_user_reads_whatever_it_shows_or_the_workflow(app, win, monkeypatch):
    names = lambda scope: [c["name"] for c in _remote(app, win, "controls", scope=scope)["controls"]]
    # Fields that share a row go by the label before each, as their user reads them.
    at = win.tabs["Align"]
    sweep = {"center px": "60.5", "slice": "7", "± px": 12, "step px": 0.25, "bin": 4}
    assert [n for n in names("Align") if n in sweep] == list(sweep)
    for name, value in sweep.items():
        _remote(app, win, "set", scope="Align", control=name, value=value)
    assert (at.center.text(), at.slice.text(), at.half.value(), at.cstep.value(), at.bin.value()) == tuple(sweep.values())
    # A label or button that also says a value keeps its name as the value moves.
    pt = win.tabs["Preview"]
    monkeypatch.setattr(pt, "preview", lambda again=False: None)
    pt.z.setRange(0, 40)
    before = names("Preview")
    st = _remote(app, win, "set", scope="Preview", control="z", value=12)
    assert pt.zl.text() == "z: 12" and _control(st, "z")["value"] == 12 and names("Preview") == before
    assert win.pushButtonNext.text().startswith("Next: ") and "Next" in names("Window")
    _remote(app, win, "press", scope="Window", control="Next")
    assert win.current_tab().NAME == win._status_now.next_tab
    # A label met twice is named by its section's title, its step number aside,
    # whether the workflow shows the other or not.
    assert "Shift curve: method" in names("Align") and "Center estimate: method" not in names("Align")
    dispatch.run("project.workflow", {"kind": "tomo", "xanes": False}, project=win.project, caller="gui")
    win.on_project()
    assert {"Center estimate: method", "Shift curve: method"} <= set(names("Align"))
    st = _remote(app, win, "set", scope="Align", control="Shift curve: method", value="reprojection rounds")
    assert at.method.currentText() == "reprojection rounds"


def test_what_a_press_asks_its_user_takes_the_agents_answers_and_opens_no_dialog(app, win, monkeypatch, shelf_dir):
    at, wd = win.tabs["Align"], win.project.work_dir

    def dialog(*_):
        raise AssertionError("a dialog opened")

    for name in ("getOpenFileName", "getOpenFileNames", "getSaveFileName"):
        monkeypatch.setattr(qt.QFileDialog, name, dialog)
    monkeypatch.setattr(qt.QMessageBox, "question", dialog)
    t = np.radians(np.arange(600) * 0.6)
    for k, tag in enumerate("ab", 1):
        meta = {"tag": tag, "cc_median": 0.8, "tilt_deg": 20.0}
        save_h5(wd / "artifacts" / f"{tag}.h5", meta, theta_deg=np.degrees(t), dy_px=k * np.sin(t), dx_px=k * np.cos(t))
    a = str(wd / "artifacts" / "a.h5")
    # Unanswered, a question is declined as its Cancel does, and the call says so.
    with pytest.raises(TomoPalError, match='Align\'s … asked "Stage curve" for a path; no answer was passed'):
        _remote(app, win, "press", scope="Align", control="…")
    with pytest.raises(TomoPalError, match=re.escape("the answer True is not a path")):
        _remote(app, win, "press", scope="Align", control="…", answers=[True])
    assert at.seed.text() == ""
    r = _remote(app, win, "press", scope="Align", control="…", answers=[a])
    assert r["asked"] == [{"question": "Stage curve", "wants": "a path", "answer": a}]
    assert at.seed.text() == "artifacts/a.h5" and _control(r, "stage curve")["value"] == "artifacts/a.h5"
    # An answer nothing asked for is refused.
    with pytest.raises(TomoPalError, match="1 of the answers were not asked for"):
        _remote(app, win, "press", scope="Align", control="…", answers=[a, a])
    # A dialog the press opens is the tab's: its buttons pressed, its table's rows checked.
    _remote(app, win, "press", scope="Align", control="Stage curve…")
    d = at._stage
    files = [str(wd / "artifacts" / f"{tag}.h5") for tag in "ab"]
    asked = _remote(app, win, "press", scope="Align", control="Add files…", answers=[files])["asked"]
    assert asked[0]["question"] == "Keep curves on the shelf" and asked[0]["answer"] == files
    assert pump(app, 10, lambda: d.table.rowCount() == 2)
    r = _remote(app, win, "table", scope="Align", table="table", check=[0, 1], select=[1])
    # Kept within a second, the two are in the order of their files' names, hashes of their curves.
    assert r["columns"] == list(d.COLUMNS) and sorted(row[0] for row in r["rows"]) == ["a", "b"]
    assert r["checked"] == [0, 1] and r["selected"] == [1] and d.dx.getCurve("mean") is not None
    with pytest.raises(TomoPalError, match="Align's table selects one row at a time"):
        _remote(app, win, "table", scope="Align", table="table", select=[0, 1])
    with pytest.raises(TomoPalError, match="has rows 0 to 1, not 2"):
        _remote(app, win, "table", scope="Align", table="table", check=[2])
    with pytest.raises(TomoPalError, match="row 0's tag is not typed into"):
        _remote(app, win, "table", scope="Align", table="table", cell={"row": 0, "column": "tag", "text": "x"})
    _remote(app, win, "press", scope="Align", control="Make")
    assert pump(app, 10, lambda: at.seed.text().startswith("artifacts/stage_curve_"))
    assert "Make" not in [c["name"] for c in _remote(app, win, "controls", scope="Align")["controls"]]
    # A yes or no: the workflow's switch to Tomo clears the tilt, asked first.
    with pytest.raises(TomoPalError, match="Clear the tilt 20°.* for true or false; no answer was passed"):
        _remote(app, win, "set", scope="Window", control="Tomo", value=True)
    assert win.project.reload().geometry.kind == "lamino" and win.workflow_bar.geometry.buttons()[1].isChecked()
    with pytest.raises(TomoPalError, match="one of a group"):
        _remote(app, win, "set", scope="Window", control="Lamino", value=False)
    r = _remote(app, win, "set", scope="Window", control="Tomo", value=True, answers=[True])
    assert r["asked"][0]["answer"] is True
    assert pump(app, 10, lambda: win.project.data.geometry.kind == "tomo")


def test_an_agent_works_a_viewer_and_a_graph_with_its_users_mouse(app, win):
    at, _ = _ambiguous_sweep(app, win)
    (sweep,) = _remote(app, win, "state")["tabs"]["Align"]["viewers"]
    # The slider, then a click on the graph, pick a candidate.
    r = _remote(app, win, "layers", tab="Align", viewer=sweep, step=[0])
    assert (r["step"], r["steps"]) == ([0], [4]) and at._picked("center_px") == 63.0
    assert [(lay["name"], lay["shape"]) for lay in r["layers"]] == [("sweep", [4, 8, 8])]
    marks = _remote(app, win, "graph_click", tab="Align", graph="focus", x=65.9)["markers"]
    assert at._picked("center_px") == 66.0 and {"name": "picked", "x": 66.0, "draggable": False} in marks
    with pytest.raises(TomoPalError, match=re.escape("900 is outside what Align's graph focus shows")):
        _remote(app, win, "graph_click", tab="Align", graph="focus", x=900)
    look = {"contrast_limits": [0.25, 0.5], "opacity": 0.5, "gamma": 1.5, "colormap": "viridis"}
    r = _remote(app, win, "layers", tab="Align", viewer=sweep, layer="sweep", **look)
    assert {k: r["layers"][0][k] for k in look} == look and r["step"] == [3]
    for args, why in (
        ({"step": [4]}, "has 1 sliders of [4] steps, from 0: not [4]"),
        ({"visible": False}, "name the layer to set visible of"),
        ({"layer": "sweeps"}, "has no layer sweeps; layers: sweep"),
        ({"layer": "sweep", "rectangles": []}, "layer sweep holds no shapes"),
        ({"layer": "sweep", "colormap": "grey"}, "no colormap grey; colormaps: "),
        ({"layer": "sweep", "opacity": 2}, "opacity is 0 to 1, not 2"),
    ):
        with pytest.raises(TomoPalError, match=re.escape(why)):
            _remote(app, win, "layers", tab="Align", viewer=sweep, **args)
    # A double click sets a volume's planes; a drag zooms to its box.
    _remote(app, win, "select", kind="volume", value="v.h5")
    pump(app, 0.2)
    vt = win.tabs["Volume"]
    z = vt.views["z"].model
    _remote(app, win, "click", tab="Volume", viewer=z.title, at=[20, 40], double=True)
    assert vt.at[1:] == [20, 40]
    zoom = z.camera.zoom
    _remote(app, win, "click", tab="Volume", viewer=z.title, at=[10, 10], to=[20, 20])
    assert z.camera.zoom > zoom and np.allclose(z.camera.center[-2:], [15, 15], atol=0.5)
    with pytest.raises(TomoPalError, match=re.escape("[0, 60] is outside what Volume's viewer")):
        _remote(app, win, "click", tab="Volume", viewer=z.title, at=[0, 60])
    with pytest.raises(TomoPalError, match="a double click is not dragged"):
        _remote(app, win, "click", tab="Volume", viewer=z.title, at=[15, 15], to=[16, 16], double=True)
    # The tab's own pages are a control of it.
    pages = _control(_remote(app, win, "controls", scope="Volume"), "pages")
    assert (pages["kind"], pages["value"], pages["choices"]) == ("pages", "Slices", ["Slices", "3D"])
    _remote(app, win, "set", scope="Volume", control="pages", value="3D")
    assert vt.pages.currentIndex() == 1
    with pytest.raises(TomoPalError, match=re.escape("Volume's pages has no page 2D; pages: Slices, 3D")):
        _remote(app, win, "set", scope="Volume", control="pages", value="2D")
    _remote(app, win, "set", scope="Volume", control="pages", value="Slices")
    # A draggable marker is dragged; another is not.
    r = FocusResult(shape=(150, 8, 8), step=1, peak_z=70, peak_focus=1.0, band=(70, 149), air=[], wrap=None)
    vt._show_focus({"volume": win.volume}, r.with_arrays(focus=np.ones(150)))
    (focus,) = [n for n, g in vt.graphs.items() if g is vt.plot]
    marks = _remote(app, win, "graph_marker", tab="Volume", graph=focus, marker="z0", x=5)["markers"]
    assert vt.z0.value() == 5 and {"name": "z0", "x": 5.0, "draggable": True} in marks
    with pytest.raises(TomoPalError, match="marker peak is not dragged"):
        _remote(app, win, "graph_marker", tab="Volume", graph=focus, marker="peak", x=80)
    with pytest.raises(TomoPalError, match="has no marker z2; markers: "):
        _remote(app, win, "graph_marker", tab="Volume", graph=focus, marker="z2", x=80)


def test_an_agent_draws_the_roi_and_sees_the_window(app, win):
    pt = win.tabs["Preview"]
    _remote(app, win, "press", scope="Preview", control="Add ROI layer")
    title = pt.view.model.title
    rects = [[2.0, 3.0, 10.0, 12.0], [20.0, 20.0, 28.0, 30.0]]
    r = _remote(app, win, "layers", tab="Preview", viewer=title, layer="ROI", rectangles=rects)
    roi = pt.view.model.layers["ROI"]
    assert next(lay for lay in r["layers"] if lay["name"] == "ROI")["rectangles"] == rects
    assert list(roi.shape_type) == ["rectangle"] * 2 and np.array_equal(roi.data[0][:, -2:].min(0), [2, 3])
    r = _remote(app, win, "layers", tab="Preview", viewer=title, layer="ROI", rectangles=rects[:1])
    assert len(roi.data) == 1
    shot = _remote(app, win, "screenshot")
    img = PILImage.open(io.BytesIO(base64.b64decode(shot["png"])))
    assert img.size == (shot["width"], shot["height"]) == (win.width(), win.height()) and shot["windows"] == []
    with pytest.raises(TomoPalError, match="no open dialog Stage curve; open: none"):
        _remote(app, win, "screenshot", window="Stage curve")
