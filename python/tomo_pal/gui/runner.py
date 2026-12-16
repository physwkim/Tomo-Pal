"""Ops run off the Qt thread, their results handed back on it.

GPU ops share one thread, as they share the interactive GPU. Calls on one
channel are latest-wins: a call superseded before it starts is skipped and a
superseded call's result dropped. A call a click starts asks whether to
cancel the one running on its channel, and is dropped on a no: the one
running keeps its result. One a slider, an edit or a context change starts
leaves it running.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from typing import Any, Callable

from pydantic import ValidationError
from silx.gui import qt
from silx.gui.utils.concurrent import submitToQtMainThread

from tomo_pal import Exists, TomoPalError, _core, dispatch, jobs
from tomo_pal.dispatch import message
from tomo_pal.gui import prompts
from tomo_pal.jobs import JobState
from tomo_pal.ops.registry import REGISTRY, Result
from tomo_pal.project import Project


_by_hand: ContextVar[bool] = ContextVar("by_hand", default=False)


def by_hand(slot: Callable[[], None]) -> None:
    """Call `slot` as a click's: a call it starts asks whether to cancel the
    one running on its channel."""
    t = _by_hand.set(True)
    try:
        slot()
    finally:
        _by_hand.reset(t)


class Runner(qt.QObject):
    failed = qt.Signal(str, str)  # op, message
    progressed = qt.Signal(str, float, str)  # channel, fraction, message
    ended = qt.Signal(str)  # channel: a call on it returned, raised or was cancelled
    submitted = qt.Signal(object)  # JobState: started, or done on the params

    def __init__(self, project: Project, ask: Callable[[str], bool], parent: qt.QObject | None = None):
        """`ask(question)` is the user's yes to it: to cancel the op running
        on the channel of a call a click started, and to call again with
        overwrite an op refused for what exists."""
        super().__init__(parent)
        self.project = project
        self._ask = ask
        self._gpu = ThreadPoolExecutor(1, "gui-gpu-op")
        self._cpu = ThreadPoolExecutor(2, "gui-op")
        self._lock = threading.Lock()
        self._gen: dict[str, int] = {}
        self._running: dict[_core.CancelToken, tuple[str, str]] = {}  # a call's cancel: its channel, op
        self._closed = False  # under the lock: no call starts or tells anything once set

    def _may_replace(self, e: Exists, params: dict[str, Any]) -> bool:
        return not params.get("overwrite") and self._ask(f"{e.what} exists. Replace it?")

    def running(self) -> list[str]:
        """The ops running now, one a call."""
        with self._lock:
            return sorted(op for _, op in self._running.values())

    def run(
        self,
        name: str,
        params: dict[str, Any],
        done: Callable[[Result], None],
        channel: str | None = None,
        failed: Callable[[str], None] | None = None,
    ) -> None:
        """Run instant or interactive op `name` and call `done` with its result
        on the Qt thread, unless a later call on `channel` (default: the op)
        superseded it; `failed` also hears a refusal or error. A click's call
        that was answered not to cancel the one running is not run."""
        ch = channel or name
        cancel = _core.CancelToken()
        with self._lock:
            running = [(op, c) for c, (on, op) in self._running.items() if on == ch]
        if running and _by_hand.get():
            ops = sorted({op for op, _ in running})
            if len(ops) == 1:
                question = f"{ops[0]} is still running. Cancel it?"
            else:
                question = f"{' and '.join(ops)} are still running. Cancel them?"
            # The question's event loop runs other slots, which no click started.
            t = _by_hand.set(False)
            try:
                if not self._ask(question):
                    return
                for _, c in running:
                    c.cancel()
            finally:
                _by_hand.reset(t)
        with self._lock:
            gen = self._gen[ch] = self._gen.get(ch, 0) + 1
        agent = prompts.by_agent()
        caller = "agent" if agent else "gui"

        def current() -> bool:
            with self._lock:
                return not self._closed and self._gen[ch] == gen

        def on_qt(fn: Callable[..., None], *args: Any) -> None:
            # Superseded between the worker's end and the Qt thread's turn,
            # it is dropped there. What it raises is the call's failure: silx
            # keeps it in a future no one reads.
            def call() -> None:
                if current():
                    try:
                        fn(*args)
                    except Exception as e:
                        self.failed.emit(name, message(e))

            submitToQtMainThread(call)

        def replace(e: Exists, ask: bool) -> None:
            # On the Qt thread. A call started as the question is up
            # supersedes it, answered or not.
            if not current():
                return
            yes = ask and self._may_replace(e, params)
            if not current():
                return
            if yes:
                self.run(name, {**params, "overwrite": True}, done, channel, failed)
                return
            self._tell(self.failed, name, message(e))
            if failed is not None:
                failed(message(e))

        def work() -> None:
            with self._lock:
                if self._closed or self._gen[ch] != gen:
                    return
                self._running[cancel] = (ch, name)
            try:
                r = dispatch.run(
                    name,
                    params,
                    project=self.project,
                    caller=caller,
                    progress=lambda frac, msg: self._tell(self.progressed, ch, frac, msg),
                    cancel=cancel,
                )
            except Exists as e:
                # After an agent's press returned, its question has no answer
                # and would open a dialog on the user's screen.
                on_qt(replace, e, not agent)
                return
            except Exception as e:
                if current():
                    self._tell(self.failed, name, message(e))
                    if failed is not None:
                        on_qt(failed, message(e))
                return
            finally:
                with self._lock:
                    del self._running[cancel]
                self._tell(self.ended, ch)
            on_qt(done, r)

        # What exists is asked about now, within the press that asked for the
        # call; the run reports any other refusal itself.
        try:
            dispatch.validate(dispatch.lookup(name, job=False), params, self.project)
        except Exists as e:
            replace(e, True)
            return
        except (TomoPalError, ValidationError, OSError):
            pass
        (self._gpu if REGISTRY[name].gpu else self._cpu).submit(work)

    def _tell(self, signal: Any, *args: Any) -> None:
        """Emit `signal` from a worker, unless shut down: the window is going."""
        with self._lock:
            if not self._closed:
                signal.emit(*args)

    def supersede(self, channel: str) -> None:
        """Drop the result of the call on `channel` queued or running."""
        with self._lock:
            self._gen[channel] = self._gen.get(channel, 0) + 1

    def submit(self, name: str, params: dict[str, Any]) -> JobState | None:
        """Start job op `name`, or answer with the done job that ran these
        params (`jobs.answering`); None, with `failed` emitted, when refused."""
        try:
            caller = "agent" if prompts.by_agent() else "gui"
            st = jobs.answering(self.project, name, params) or jobs.submit(self.project, name, params, caller)
        except Exists as e:
            if self._may_replace(e, params):
                return self.submit(name, {**params, "overwrite": True})
            self.failed.emit(name, message(e))
            return None
        except (TomoPalError, ValidationError, OSError) as e:
            self.failed.emit(name, message(e))
            return None
        self.submitted.emit(st)
        return st

    def shutdown(self) -> None:
        """Cancel every call running and drop the queued ones."""
        with self._lock:
            self._closed = True
            for cancel in self._running:
                cancel.cancel()
        for pool in (self._gpu, self._cpu):
            pool.shutdown(wait=False, cancel_futures=True)
