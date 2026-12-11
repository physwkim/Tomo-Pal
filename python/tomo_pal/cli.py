"""`tomo-pal run`: one op from the shell, its result as JSON on stdout.

A job op is submitted as a job, which the GUI lists and can cancel, on the
GPU the shell gave TOMOXIDE_CUDA_DEVICES, else on the batch GPU picked for it,
and followed here to its end: its progress and out.log on stderr, Ctrl-C its
cancel. `tomo-pal job <dir>` is the body of a job that `jobs.submit` started.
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

from pydantic import ValidationError

from tomo_pal import Refused, TomoPalError, dispatch, gpus, jobs, launch
from tomo_pal.ops import REGISTRY, load_all
from tomo_pal.project import Project


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tomo-pal")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one op and print its result")
    r.add_argument("--project", required=True, help="project.toml")
    r.add_argument("op")
    r.add_argument("params", nargs="?", help="params JSON file, - for stdin; default {}")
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
        if job:
            st = jobs.submit(project, a.op, params, "cli", gpu=_shell_gpu() if op.gpu else None)
            return _follow(project, st)
        # Stdout is the result's: what an op writes there goes to stderr.
        with redirect_stdout(sys.stderr):
            res = dispatch.run(a.op, params, project=project, caller="cli", progress=progress)
    except (TomoPalError, ValidationError) as e:
        print(f"tomo-pal: {dispatch.message(e)}", file=sys.stderr)
        return 2
    print(res.model_dump_json(indent=1))
    return 0


def _shell_gpu() -> int | None:
    """The card that is the CUDA device the shell gave TOMOXIDE_CUDA_DEVICES,
    if it gave one."""
    v = os.environ.get(launch.ENV)
    if v is None:
        return None
    try:
        gpu = gpus.card(int(v))
    except ValueError:
        raise Refused(f"{launch.ENV}={v}: a job runs on one GPU, named by its number") from None
    if gpu is None:
        # tomoxide would run it on device 0.
        raise Refused(f"{launch.ENV}={v}: CUDA shows this process no device {v}")
    return gpu


def _follow(project: Project, st: jobs.JobState) -> int:
    """Job `st` followed to its end, its result printed once done."""
    # A handler, not KeyboardInterrupt: that can land between two polls.
    interrupted = threading.Event()
    old = signal.signal(signal.SIGINT, lambda *_: interrupted.set())
    shown, sent = None, False
    try:
        print(f"job {st.id}" + ("" if st.gpu is None else f" on GPU {st.gpu}"), file=sys.stderr)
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
