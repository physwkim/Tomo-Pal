"""`tomo-pal run`: one op from the shell, its result as JSON on stdout.

A job op is submitted as a job, which the GUI lists and can cancel, to take
GPUs of those `--gpu` or the shell's TOMOXIDE_CUDA_DEVICES names, else of the
batch GPUs, and followed here to its end: its progress and out.log on
stderr, Ctrl-C its cancel. Ctrl-C cancels a call that is no job too. `tomo-pal job <dir>` is the body of a job that `jobs.submit` started.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from tomo_pal import Refused, TomoPalError, _core, artifacts, dispatch, gpus, jobs, launch
from tomo_pal.ops import REGISTRY, load_all
from tomo_pal.ops.registry import Result
from tomo_pal.project import Project


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tomo-pal")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one op and print its result")
    r.add_argument("--project", required=True, help="project.toml")
    r.add_argument("op")
    r.add_argument("params", nargs="?", help="params JSON file, - for stdin; default {}")
    r.add_argument(
        "--gpu",
        type=_cards,
        help="the batch GPUs a GPU job op may take, as N or N,M,…: the machine's cards of those numbers as the "
        "project's [gpu] counts them; default those TOMOXIDE_CUDA_DEVICES names, else every batch GPU",
    )
    j = sub.add_parser("job")
    j.add_argument("dir")
    a = ap.parse_args(argv)
    # Not the locale's: Windows' cannot write a Korean path into a job's out.log.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    load_all()
    if a.cmd == "job":
        return jobs.run(Path(a.dir))

    def progress(frac: float, msg: str) -> None:
        print(f"{frac:6.1%} {msg}", file=sys.stderr)

    try:
        project = Project(a.project)
        op = REGISTRY.get(a.op)
        job = op is not None and op.cost == "job"
        if op is not None and op.gpu and not job:
            # Before stdin is read: the process this becomes reads the params.
            launch.pin(lambda: project.data.gpu.interactive)
        if a.params is None:
            params = {}
        else:
            params = json.load(sys.stdin.buffer if a.params == "-" else open(a.params, "rb"))
        if a.gpu is not None and not (job and op.gpu):
            raise Refused(f"--gpu: {a.op} is no job op on a GPU")
        if job:
            st = jobs.submit(project, a.op, params, "cli", gpus=(a.gpu or _shell_gpus()) if op.gpu else None)
            return _follow(project, st)
        # Stdout is the result's: what an op writes there goes to stderr.
        cancel = _core.CancelToken()
        with redirect_stdout(sys.stderr):
            res = _heeding_ctrl_c(
                lambda: dispatch.run(a.op, params, project=project, caller="cli", progress=progress, cancel=cancel), cancel
            )
    except dispatch.Cancelled:
        print("tomo-pal: cancelled", file=sys.stderr)
        return 128 + signal.SIGINT
    except (TomoPalError, ValidationError) as e:
        print(f"tomo-pal: {dispatch.message(e)}", file=sys.stderr)
        return 2
    print(res.model_dump_json(indent=1))
    return 0


def _heeding_ctrl_c(call: Callable[[], Result], cancel: _core.CancelToken) -> Result:
    """`call`'s result, Ctrl-C its `cancel`. In a thread: the main one runs
    no handler while it is inside a tomoxide call. A call that does not heed
    the cancel in `jobs.CANCEL_GRACE_S` is left as a job's is, the process
    exiting from under it."""
    end: list[Any] = []

    def work() -> None:
        try:
            end.append((call(), None))
        except BaseException as e:
            end.append((None, e))

    old = signal.signal(signal.SIGINT, lambda *_: cancel.cancel())
    try:
        w = threading.Thread(target=work, name="call", daemon=True)
        w.start()
        deadline = None
        while w.is_alive():
            w.join(0.2)
            if deadline is None and cancel.is_cancelled():
                deadline = time.monotonic() + jobs.CANCEL_GRACE_S
            if deadline is not None and w.is_alive() and time.monotonic() >= deadline:
                dispatch.abandon("cancelled", "stopped inside a call")
                artifacts.discard()
                print("tomo-pal: cancelled: stopped inside a call", file=sys.stderr)
                sys.stderr.flush()
                os._exit(128 + signal.SIGINT)
    finally:
        signal.signal(signal.SIGINT, old)
    res, e = end[0]
    if e is not None:
        raise e
    return res


def _cards(v: str) -> list[int]:
    try:
        return [int(t) for t in v.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r} is not GPU numbers separated by commas") from None


def _shell_gpus() -> list[int] | None:
    """The cards that are the CUDA devices the shell gave
    TOMOXIDE_CUDA_DEVICES, if it named any: empty, it names none, as
    tomoxide reads it."""
    v = os.environ.get(launch.ENV, "")
    if not v.strip():
        return None
    found = []
    for t in v.split(","):
        try:
            gpu = gpus.card(int(t))
        except ValueError:
            raise Refused(f"{launch.ENV}={v}: name the GPUs by their numbers, separated by commas") from None
        if gpu is None:
            # tomoxide would leave it out.
            raise Refused(f"{launch.ENV}={v}: CUDA shows this process no device {t.strip()}")
        found.append(gpu)
    return found


def _follow(project: Project, st: jobs.JobState) -> int:
    """Job `st` followed to its end, its result printed once done."""
    # A handler, not KeyboardInterrupt: that can land between two polls.
    interrupted = threading.Event()
    old = signal.signal(signal.SIGINT, lambda *_: interrupted.set())
    shown, sent = None, False
    try:
        print(f"job {st.id}" + (f" for {gpus.named(st.pool)}" if st.pool else ""), file=sys.stderr)
        with open(jobs.jobs_dir(project) / st.id / "out.log", "rb") as log:
            while True:
                st = jobs.get(project, st.id)
                if out := log.read():
                    sys.stderr.flush()
                    sys.stderr.buffer.write(out)
                    sys.stderr.buffer.flush()
                if not st.active:
                    break
                if st.message and (st.progress, st.message) != shown:
                    shown = (st.progress, st.message)
                    print(f"{st.progress:6.1%} {st.message}", file=sys.stderr)
                if interrupted.is_set() and not sent:
                    sent = True
                    print(f"cancelling job {st.id}", file=sys.stderr)
                    try:
                        jobs.cancel(project, st.id)
                    except Refused:
                        pass  # it ended meanwhile
                time.sleep(0.25)
    finally:
        signal.signal(signal.SIGINT, old)
    if st.status != "done":
        print(f"tomo-pal: job {st.id} {st.status}: {st.error or st.message}", file=sys.stderr)
        return 1
    print(json.dumps(st.result, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
