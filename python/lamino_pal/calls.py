"""The interactive op calls of other processes in progress, for the GUI to
list beside the jobs: a call the MCP server or `lamino-pal run` makes keeps
`work_dir/calls/<id>.json` while it runs, with its progress, and holds
`<id>.lock` from before the record is written until after it is removed. A
record whose lock a reader can take is a gone process's. `<id>.cancel` asks
the call to stop. The GUI's own calls are on its status bar instead.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator

from pydantic import BaseModel, ValidationError

from lamino_pal import Refused, _core, locks
from lamino_pal.project import Project

# How often a call's record takes its progress and looks for a cancel.
TICK_S = 0.25


class Call(BaseModel):
    id: str
    op: str
    caller: str
    gpu: int | None
    started: str
    progress: float = 0.0
    message: str = ""
    eta_s: float | None = None


class Eta:
    """Seconds left of a run by its progress, measured from a phase's first
    report: the share it opens with (a stack load, a reserved step) took no
    time in proportion. Each restart from 0 (after a GPU wait, a stack
    load) restarts it."""

    def __init__(self) -> None:
        self._since: tuple[float, float] | None = None  # (time, fraction)

    def __call__(self, frac: float) -> float | None:
        now = time.monotonic()
        if frac <= 0:
            self._since = None
        elif self._since is None:
            self._since = (now, frac)
        if self._since is None or frac <= self._since[1]:
            return None
        return (now - self._since[0]) * (1 - frac) / (frac - self._since[1])


def calls_dir(project: Project) -> Path:
    return project.work_dir / "calls"


@contextmanager
def recording(
    project: Project,
    op: str,
    caller: str,
    gpu: int | None,
    cancel: _core.CancelToken,
    progress: Callable[[float, str], None] | None,
) -> Iterator[Callable[[float, str], None]]:
    """A record of this call of `op` through the block; yields `progress`
    also reporting there. A cancel asked through `cancel_call` fires
    `cancel`."""
    d = calls_dir(project)
    d.mkdir(parents=True, exist_ok=True)
    now = datetime.now().astimezone()
    cid = f"{now:%Y%m%d-%H%M%S}-{op}-{secrets.token_hex(2)}"
    rec = Call(id=cid, op=op, caller=caller, gpu=gpu, started=now.isoformat(timespec="microseconds"))
    latest, eta, stop = [rec], Eta(), threading.Event()

    def report(frac: float, msg: str) -> None:
        latest[0] = latest[0].model_copy(update={"progress": frac, "message": msg, "eta_s": eta(frac)})
        if progress is not None:
            progress(frac, msg)

    def tick() -> None:
        # Off the op's thread: a report costs it no write, and a tomoxide
        # call holding the cancel hears it inside the call.
        shown = rec
        while not stop.wait(TICK_S):
            if (d / f"{cid}.cancel").exists():
                cancel.cancel()
            if latest[0] is not shown:
                shown = latest[0]
                try:
                    _write(d, shown)
                except OSError:
                    pass  # the next tick's write, or none: the record is no part of the call

    with locks.locked(d / f"{cid}.lock"):
        _write(d, rec)
        t = threading.Thread(target=tick, name=f"call {cid}", daemon=True)
        t.start()
        try:
            yield report
        finally:
            stop.set()
            t.join()
            _remove(d, cid, "json", "cancel")
    _remove(d, cid, "lock")


def list_(project: Project) -> list[Call]:
    """The calls in progress, oldest first; the record of a call whose
    process is gone is removed."""
    d = calls_dir(project)
    if not d.is_dir():
        return []
    out = []
    for f in d.glob("*.json"):
        with locks.locked(d / f"{f.stem}.lock", wait_s=0) as gone:
            if gone is None:
                try:
                    out.append(Call.model_validate_json(f.read_text(encoding="utf-8")))
                except (OSError, ValidationError):
                    pass  # it ended since the glob
        if gone is not None:
            _remove(d, f.stem, "json", "cancel", "lock")
    return sorted(out, key=lambda c: c.started)


def cancel_call(project: Project, cid: str) -> None:
    """Ask call `cid` to stop: its op stops at its next progress report, a
    tomoxide call that takes the cancel inside the call."""
    d = calls_dir(project)
    if Path(cid).name != cid or not (d / f"{cid}.json").is_file():
        raise Refused(f"no call {cid} in progress")
    (d / f"{cid}.cancel").touch()


def _write(d: Path, rec: Call) -> None:
    tmp = d / f".{rec.id}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(rec.model_dump(mode="json")), encoding="utf-8")
    locks.replace(tmp, d / f"{rec.id}.json")


def _remove(d: Path, cid: str, *suffixes: str) -> None:
    for s in suffixes:
        try:
            (d / f"{cid}.{s}").unlink(missing_ok=True)
        except OSError:
            pass  # Windows: another holds it open; list_ removes a record left, a lock left locks nothing
