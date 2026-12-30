"""Job ops as detached processes that outlive the GUI or MCP server that
started them. Each job owns `work_dir/jobs/<id>/`: `state.json`, written
atomically under `state.lock`, and the process's output in `out.log`.

The job process runs its op through `dispatch.run_job`. A GPU op's first
takes the project's GPUs (`share` says how many) and hands over to a process
of itself whose TOMOXIDE_CUDA_DEVICES names them, since CUDA's devices are
fixed by the environment a process starts with. A job's pid and GPUs are its
host's: a work directory shared between hosts holds jobs another host checks
and runs.
Its own host ends a job whose process it sees gone; one whose process
cannot be seen (another host's, another user's) is ended once its state
went `SILENT_S` without the beat a live job renews every `BEAT_S`.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import IO, Any, Iterator, Literal, NamedTuple

import psutil
from pydantic import BaseModel, ValidationError, model_validator

from tomo_pal import Refused, TomoPalError, _core, artifacts, calls, dispatch, gpus, launch, locks
from tomo_pal.dispatch import Caller
from tomo_pal.ops.registry import REGISTRY, _Housekeeping, _In, _Out
from tomo_pal.project import Project, ProjectFile

Status = Literal["queued", "running", "done", "failed", "cancelled"]
ACTIVE = ("queued", "running")

# argv before the job directory; tests swap it to load their own ops.
COMMAND = [sys.executable, "-m", "tomo_pal.cli", "job"]
# How long a cancelled job may take to reach its next progress call before it
# exits from under the op. An op inside one long tomoxide call hears the
# cancel only when the call returns.
CANCEL_GRACE_S = 10.0
HOST = socket.gethostname()
# How often a running job renews `beat`, and how long without one another
# host takes it for gone: long enough for the hosts' clocks to disagree and a
# file server to stall.
BEAT_S = 30.0
SILENT_S = 600.0
# How often a GPU job waiting for its GPUs looks for free ones.
TAKE_S = 0.25


class JobState(BaseModel):
    id: str
    project: str  # project.toml
    op: str
    params: dict[str, Any]
    caller: Caller
    pool: list[int] = []  # the GPUs a GPU op's job may take, fixed at its submit
    gpus: list[int] = []  # those it took when it started, held to its end
    host: str = HOST  # where its process runs; a state written before hosts were is this host's
    status: Status = "queued"
    progress: float = 0.0
    message: str = ""  # the last progress line; empty once done, where it would read as the result
    eta_s: float | None = None
    created: str
    finished: str | None = None
    pid: int | None = None  # the job's while its last argument is the job's directory
    result: dict[str, Any] | None = None
    error: str | None = None
    cancel_sent: str | None = None  # when `cancel` asked the job to stop
    beat: str | None = None  # its last sign of life; None from a version that gave none
    # The project file's digest as a done job left it when none but the job
    # wrote it while it ran; None otherwise, or from a version that kept none.
    project_left: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _one_gpu(cls, v: Any) -> Any:
        """A state 0.2.x wrote, of a job on one GPU or none (`gpu`)."""
        if isinstance(v, dict) and "gpu" in v:
            v = dict(v)
            g = v.pop("gpu")
            v.setdefault("gpus", [] if g is None else [g])
        return v

    @property
    def active(self) -> bool:
        return self.status in ACTIVE


def jobs_dir(project: Project) -> Path:
    return project.work_dir / "jobs"


def submit(
    project: Project, name: str, params: dict[str, Any], caller: Caller, gpus: list[int] | None = None
) -> JobState:
    """Validate job op `name`'s params here, so a bad call is refused now and
    not minutes later, and start its process: a GPU op's takes GPUs of
    `gpus`, else of the project's (`_pool`), as it starts (`_take`). The
    submit is logged as a call of `name` that ended queued."""
    with ExitStack() as held:
        entry = held.enter_context(dispatch.logged(name, params, project, caller))
        op = dispatch.lookup(name, job=True)
        p = dispatch.validate(op, params, project)
        entry["params"] = p.model_dump(mode="json")
        jobs_dir(project).mkdir(parents=True, exist_ok=True)
        # GUI and MCP submit concurrently: the checks and the queued state go
        # down under one lock, so the next submitter counts this job.
        with locks.locked(jobs_dir(project) / "submit.lock"):
            # Each job checks its outputs when it starts; two queued at once
            # would both pass and the second overwrite the first.
            refuse_busy(project, dispatch.reads(op, p, project), dispatch.writes(op, p, project))
            pool = _pool(project, name, gpus) if op.gpu else []
            now = datetime.now().astimezone()
            jid = f"{now:%Y%m%d-%H%M%S}-{name}-{secrets.token_hex(2)}"
            d = jobs_dir(project) / jid
            d.mkdir(parents=True)
            st = JobState(
                id=jid,
                project=str(project.path),
                op=name,
                params=p.model_dump(mode="json"),
                caller=caller,
                pool=pool,
                # To the microsecond, taken under the lock: jobs sort by it.
                created=now.isoformat(timespec="microseconds"),
                beat=_now(),
            )
            # Held from the queued state to the pid: whoever reads an active
            # job under it finds its pid.
            held.enter_context(_lock(d))
            _write(d, st)
        try:
            with open(d / "out.log", "wb") as log:
                proc = subprocess.Popen(
                    [*COMMAND, str(d)],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=project.work_dir,
                    # Out of the reach of the terminal or console the GUI runs in.
                    start_new_session=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except OSError as e:
            _write(d, st.model_copy(update={"status": "failed", "error": f"could not start: {e}", "finished": _now()}))
            raise
        try:
            threading.Thread(target=_reap, args=(proc, project.path), daemon=True).start()
            st = st.model_copy(update={"pid": proc.pid})
            _write(d, st)
        except BaseException:
            # Refused here, it must not run: it waits for this lock still.
            proc.kill()
            raise
        entry.update(status="queued", job=st.id)
    return st


def _pool(project: Project, name: str, asked: list[int] | None) -> list[int]:
    """The GPUs a job of GPU op `name` may take: `asked`, each refused unless
    the project names it (gpu.cards, every GPU when it names none) and CUDA
    shows it this process, which the job's CUDA counts as this process's
    does; else `dispatch.allowed_gpus`."""
    if asked is None:
        pool = dispatch.allowed_gpus(project)
        if not pool:
            raise Refused(f"{name} runs on a GPU; {dispatch.no_gpu(project)}")
        return pool
    if not asked:
        raise Refused(f"{name} runs on a GPU; none was named")
    mine = project.data.gpu.cards
    for n in asked:
        if mine is not None and n not in mine:
            raise Refused(f"{name} runs on the project's GPUs {mine}; GPU {n} is not one")
        gpus.device(n)
    return sorted(set(asked))


def _reap(proc: subprocess.Popen, path: Path) -> None:
    """Wait for the job process, and put back at once what one that did not
    end by itself held: stopped inside a commit or a step, it left files
    half replaced. Its end is in its state already; a failure here is the
    next open's to raise."""
    if proc.wait() != 0:
        try:
            Project(path)
        except Exception:
            pass


def answering(project: Project, name: str, params: dict[str, Any]) -> JobState | None:
    """The done job a submit of job op `name` on `params` would only redo: the
    newest job writing its outputs, which still exist, ran these params but
    overwrite and its housekeeping (`_Housekeeping`), and nothing an op
    reads as it runs changed after it: the project file since the job left
    it, the stacks, its input files and what its `reads` names since it was
    submitted. None when a submit is to start a job or be refused."""
    try:
        op = dispatch.lookup(name, job=True)
        p = dispatch.resolve(op, params, project)
    except (TomoPalError, ValidationError):
        return None  # the submit refuses them, logged
    outs = dispatch.outputs(op, p, project)
    if not outs or getattr(p, "overwrite") or not all(Path(o).exists() for o in outs):
        return None
    last = next((st for st in reversed(list_(project)) if outs & _outs(st, project)), None)
    if last is None or last.status != "done" or last.op != name:
        return None
    aside = {"overwrite", *op.path_fields(_Housekeeping)}
    if {k: v for k, v in last.params.items() if k not in aside} != p.model_dump(mode="json", exclude=aside):
        return None
    if last.project_left is None or last.project_left != project.digest():
        return None
    try:
        reads = set(dispatch.reads(op, p, project))
    except TomoPalError:
        return None  # the submit refuses it, logged
    reads |= {str(project.work_dir / s.h5) for s in project.reload().scan}
    # File times lag the clock by up to a kernel tick: a write in the second
    # the job was submitted in counts as after it.
    since = int(datetime.fromisoformat(last.created).timestamp())
    if any(Path(f).stat().st_mtime >= since for f in reads - outs if Path(f).exists()):
        return None
    return last


def _outs(st: JobState, project: Project) -> set[str]:
    """`dispatch.outputs` of job `st`; its output paths where that cannot
    tell now."""
    o = REGISTRY.get(st.op)
    if o is None:
        return set()
    try:
        return dispatch.outputs(o, o.params.model_validate(st.params), project)
    except (TomoPalError, ValueError, OSError):
        return {st.params.get(k) for k in o.path_fields(_Out)}


def _writes(st: JobState, project: Project, f: ProjectFile) -> set[str]:
    """`dispatch.writes` of job `st`; its output paths where that cannot
    tell now."""
    o = REGISTRY.get(st.op)
    try:
        return set() if o is None else dispatch.writes(o, o.params.model_validate(st.params), project, f)
    except (TomoPalError, ValueError, OSError):
        return _outs(st, project)


def _reads(st: JobState, project: Project, f: ProjectFile) -> set[str] | None:
    """`dispatch.reads` of job `st`; None when it cannot tell now: an op or
    params of another version, a `reads` that fails."""
    o = REGISTRY.get(st.op)
    try:
        return None if o is None else dispatch.reads(o, o.params.model_validate(st.params), project, f)
    except (TomoPalError, ValueError, OSError):
        return None


def _ins(st: JobState, project: Project, f: ProjectFile) -> set[str]:
    """The files job `st` reads by their names: `_reads`; where that cannot
    tell, every scan's file, which it may read, and the input paths its
    params hold."""
    r, o = _reads(st, project, f), REGISTRY.get(st.op)
    if r is not None:
        return r
    r = {str((project.work_dir / s.h5).resolve()) for s in f.scan}
    return r | ({st.params.get(k) for k in o.path_fields(_In)} - {None} if o else set())


def held(project: Project, states: list[JobState]) -> tuple[ProjectFile, list[tuple[JobState, set[str], set[str]]]]:
    """The project's file as it is now, and each active job of `states`
    with the files it writes and those it reads, told from that file: read
    once for every call `clash` is asked about."""
    f = project.reload()
    return f, [(st, _writes(st, project, f), _ins(st, project, f)) for st in states if st.active]


def clash(jobs: list[tuple[JobState, set[str], set[str]]], reads: set[str], writes: set[str]) -> Busy | None:
    """The first of `jobs`, as `held` gives them, that writes one of the
    files `reads` or `writes`, or reads one of `writes`: a call on them
    would run on a file other than the one it was checked against."""
    for st, outs, ins in jobs:
        if hit := outs & (reads | writes):
            return Busy(st, "writing", min(hit))
        if hit := ins & writes:
            return Busy(st, "reading", min(hit))
    return None


class Busy(NamedTuple):
    job: JobState
    doing: Literal["writing", "reading"]
    path: str


def busy(project: Project, states: list[JobState], reads: set[str], writes: set[str]) -> Busy | None:
    """`clash` of `reads` and `writes` with the active jobs of `states`."""
    return clash(held(project, states)[1], reads, writes)


def refuse_busy(project: Project, reads: set[str], writes: set[str]) -> None:
    """Refused when one of `writes` is a file no call writes
    (`dispatch.write_target`), when a job is `busy` on `reads` or `writes`
    now, or a call that is no job has `claimed` them. Every call's writes
    come here before it writes: a job's at its submit, another's in
    `claimed`."""
    for w in sorted(writes - {None}):
        dispatch.write_target(project, w)
    if b := busy(project, list_(project), reads, writes):
        raise Refused(f"job {b.job.id} is {b.doing} {b.path}")
    for what, theirs in _claims(project):
        if hit := set(theirs["writes"]) & (reads | writes):
            raise Refused(f"a call of {what} is writing {min(hit)}")
        if hit := set(theirs["reads"]) & writes:
            raise Refused(f"a call of {what} is reading {min(hit)}")


def _claims(project: Project) -> list[tuple[str, dict[str, list[str]]]]:
    """What each running call that is no job `claimed`, with what it is. A
    claim is locked for as long as its call lives: one that can be locked
    is a dead call's, and removed."""
    live = []
    for path in sorted((jobs_dir(project) / "claims").glob("*.json")):
        try:
            with locks.locked(path, "r+", wait_s=0) as f:
                if f is None:
                    c = json.loads(path.read_text(encoding="utf-8"))
                    live.append((c["what"], c))
                    continue
            _unclaim(path)
        except FileNotFoundError:
            pass  # ended since it was listed
    return live


def _unclaim(path: Path) -> None:
    # Windows removes no file another has open, as a `_claims` reading it may:
    # left, it is a dead call's to the next `_claims`.
    with suppress(PermissionError):
        path.unlink(missing_ok=True)


@contextmanager
def claimed(project: Project, what: str, reads: set[str], writes: set[str]) -> Iterator[None]:
    """For call `what`, which is no job: `refuse_busy`, and through the
    block every `refuse_busy` counts the call as reading `reads` and
    writing `writes`. The submits' lock is held for the check alone."""
    at = jobs_dir(project) / "claims"
    at.mkdir(parents=True, exist_ok=True)
    path = at / f"{os.getpid()}-{secrets.token_hex(4)}.json"
    with ExitStack() as held:
        with locks.locked(jobs_dir(project) / "submit.lock"):
            refuse_busy(project, reads, writes)
            # Removed once unlocked: Windows removes no open file.
            held.callback(_unclaim, path)
            f = held.enter_context(locks.locked(path, "x"))
            json.dump({"what": what, "reads": sorted(reads - {None}), "writes": sorted(writes - {None})}, f)
            f.flush()
        yield


def _dir(project: Project, jid: str) -> Path:
    d = jobs_dir(project) / jid
    if Path(jid).name != jid or not (d / "state.json").is_file():
        raise Refused(f"no job {jid}")
    return d


def get(project: Project, jid: str) -> JobState:
    """Job `jid`'s state; one whose process is gone without a result is
    marked failed, or cancelled when the cancel killed it before it ran."""
    d = _dir(project, jid)
    with _lock(d):
        return _settle(d, _load(d, project))


def list_(project: Project) -> list[JobState]:
    d = jobs_dir(project)
    if not d.is_dir():
        return []
    return sorted(
        (get(project, j.name) for j in d.iterdir() if (j / "state.json").is_file()),
        key=lambda s: s.created,
    )


def wait(project: Project, jid: str, timeout_s: float) -> JobState:
    """Job `jid`'s state once it ends or `timeout_s` passes."""
    deadline = time.monotonic() + timeout_s
    while True:
        st = get(project, jid)
        if not st.active or time.monotonic() >= deadline:
            return st
        time.sleep(0.25)


def cancel(project: Project, jid: str) -> JobState:
    """Ask job `jid` to stop: a running job stops its op and its children
    itself; one whose process has not started its op yet is terminated, once
    its pid is checked to still be that job's process."""
    d = _dir(project, jid)
    with _lock(d):
        st = _settle(d, _load(d, project))
        if not st.active:
            raise Refused(f"job {jid} is {st.status}")
        if st.status == "queued" and _life(st) is Life.ALIVE:
            # `run` marks it running under this lock: it has run nothing yet.
            # One not seen here, or not this user's to stop, hears the
            # cancel once `run` starts; one gone is settled as stopped
            # before it ran.
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                psutil.Process(st.pid).terminate()
        st = st.model_copy(update={"cancel_sent": _now()})
        _write(d, st)
    return st


def run(d: Path) -> int:
    """The job process: run the op `d`'s state names and record how it
    ended; a GPU op once it took its GPUs, in the process it hands over to."""
    cancel_ = _core.CancelToken()
    signal.signal(signal.SIGTERM, lambda *_: cancel_.cancel())
    st = _start(d)
    if st is None:
        print(f"job {d.name} was ended before it started: nothing run")
        return 1
    project = Project(st.project)
    op = REGISTRY.get(st.op)
    eta = calls.Eta(op is not None and op.open_ended)

    told = False

    def progress(frac: float, msg: str) -> None:
        nonlocal told
        try:
            _update(d, progress=frac, message=msg, eta_s=eta(frac))
        except OSError as e:
            # Progress is no part of the op's work; the end is written past it.
            if not told:
                print(f"progress not recorded ({type(e).__name__}: {e}); the job runs on", flush=True)
                told = True

    end: dict[str, Any] = {}
    taken: list[Taken] = []
    # Its op runs in the process it hands over to once it holds them.
    taking = op is not None and op.gpu and not st.gpus

    def work() -> None:
        try:
            if taking:
                taken.append(_ready(d, project, st, progress, cancel_))
                return
            r = dispatch.run_job(
                st.op, st.params, project=project, caller=st.caller, gpus=st.gpus, progress=progress, cancel=cancel_
            )
            end.update(status="done", progress=1.0, message="", eta_s=0.0, result=r.model_dump(mode="json"))
            try:
                end["project_left"] = project.untouched()
            except (OSError, TomoPalError) as e:
                # Only `answering` reads it; the op is done all the same.
                print(f"project file not read at the end ({type(e).__name__}: {e}): no submit is answered by this job")
        except dispatch.Cancelled:
            end.update(status="cancelled")
        except BaseException as e:
            if not isinstance(e, Refused):
                traceback.print_exc()
            end.update(status="failed", error=dispatch.message(e))

    artifacts.gate(lambda: _live(d))
    w = threading.Thread(target=work, name=f"job {st.id}")
    w.start()
    deadline, beaten = None, time.monotonic()
    try:
        while w.is_alive():
            w.join(0.2)
            if time.monotonic() - beaten >= BEAT_S:
                _beat(d)
                beaten = time.monotonic()
            if deadline is None and (cancel_.is_cancelled() or _cancel_asked(d)):
                # The token first: an op whose child dies under it is cancelled.
                cancel_.cancel()
                _stop_children()
                deadline = time.monotonic() + CANCEL_GRACE_S
            if deadline is not None and w.is_alive() and time.monotonic() >= deadline:
                dispatch.abandon("cancelled", "stopped inside a call")
                artifacts.discard()
                _update(d, status="cancelled", message="stopped inside a call", finished=_now())
                sys.stdout.flush()
                os._exit(128 + signal.SIGTERM)
    finally:
        # However the watch ended, the op runs on to its end, which is the job's.
        w.join()
        artifacts.gate()
        # Into out.log before the end is told: a follower reads it to there.
        sys.stdout.flush()
        sys.stderr.flush()
        if not taken:
            st = _update(d, **end, finished=_now())
    if taken:
        return _hand_over(d, taken[0], cancel_)
    if st.status != end["status"]:
        print(f"job {d.name} was ended as {st.status} ({st.error}) while it ran: its end, {end['status']}, is not recorded")
        return 1
    return {"done": 0, "cancelled": 128 + signal.SIGTERM}.get(end["status"], 1)


@contextmanager
def _live(d: Path) -> Iterator[None]:
    """Held across each file `d`'s job puts: under the state's lock, so one
    that ends the job has it put no file from then on, and gives its files
    to another."""
    with _lock(d):
        st = _read(d)
        if not st.active:
            raise Refused(f"job {d.name} was ended as {st.status}: its files are another's to write now, and it puts none")
        yield


def _start(d: Path) -> JobState | None:
    """The state of `d`'s job marked running under this process's pid, the
    one place a job starts; None for a job ended already (its submit failed,
    or it was taken for dead), which must not run after all."""
    with _lock(d):
        st = _read(d)
        if not st.active:
            return None
        st = st.model_copy(update={"status": "running", "pid": os.getpid(), "beat": _now()})
        _write(d, st)
        return st


def _beat(d: Path) -> None:
    """Renew the sign of life of `d`'s job; a write that fails is left to
    the next."""
    try:
        _update(d, beat=_now())
    except (OSError, ValueError):
        pass


def _cancel_asked(d: Path) -> bool:
    """Whether the job of `d` is to stop: `cancel` asked it to, or another
    ended it, and its files are no longer kept for it. A read that fails (a
    stale handle, an I/O error) is no cancel: the next one asks again."""
    try:
        st = _state(d)
        return st.cancel_sent is not None or not st.active
    except (OSError, ValueError):
        return False


def _settle(d: Path, st: JobState) -> JobState:
    """`st`, read under `d`'s lock, ended once its process is shown gone.
    Where that cannot be told (another host's job, a process this user may
    not read, one still starting), it is ended once it gave no sign of life
    for `SILENT_S`: a host that died or changed its name ends none."""
    if not st.active:
        return st
    life = _life(st)
    if life is Life.ALIVE:
        return st
    if life is Life.UNKNOWN:
        if st.beat is None:
            return st
        silent = time.time() - datetime.fromisoformat(st.beat).timestamp()
        if silent < SILENT_S:
            return st
        end = {"status": "failed", "error": f"no sign of the job from host {st.host} for {silent:.0f} s"}
    elif st.pid is None:
        # `submit` holds the lock until the pid is written; a process it
        # left behind finds this end in `_start` and runs nothing.
        end = {"status": "failed", "error": "the submitting process ended before starting the job"}
    elif st.status == "queued" and st.cancel_sent is not None:
        # The process records every end it lives through, but `cancel`
        # terminates it until `run` starts the op.
        end = {"status": "cancelled", "message": "stopped before it ran"}
    else:
        end = {"status": "failed", "error": f"the job process ended without a result; see {d / 'out.log'}"}
    st = st.model_copy(update={**end, "finished": _now()})
    _write(d, st)
    return st


def share(free: int, most: int, waiting: list[int]) -> int:
    """How many of `free` GPUs (one at least) a job starting now that
    can use `most` takes: an even share with the jobs waiting that could
    start, `waiting` the most each can use, every one taking no more than
    that and leaving the rest to the others. A lone job takes all it can
    use; what an uneven share leaves over is the starter's."""
    left, others = free, len(waiting) + 1
    for m in sorted(waiting):
        if m * others > left:
            break
        left, others = left - m, others - 1
    return max(1, min(most, -(-left // others)))


class Taken(NamedTuple):
    held: ExitStack  # a slot of each GPU's lock
    devices: list[int]  # the GPUs as this process's CUDA, and its children's, counts them
    files: list[IO]  # the slots' open files


def _ready(d: Path, project: Project, st: JobState, progress: dispatch.Progress, cancel: _core.CancelToken) -> Taken:
    """What GPU job `st` does before its op runs: its checks and `prepare`
    (`dispatch.prepare_job`), then the GPUs `_take` gives it. Logged as the
    call's end where either raises; else the call goes on, and is logged,
    in the process the job hands over to."""
    try:
        dispatch.prepare_job(st.op, st.params, project=project, caller=st.caller, progress=progress, cancel=cancel)
        return _take(d, project, st, progress, cancel)
    except BaseException:
        with dispatch.logged(st.op, st.params, project, st.caller, cancel.is_cancelled):
            raise


def _take(d: Path, project: Project, st: JobState, progress: dispatch.Progress, cancel: _core.CancelToken) -> Taken:
    """GPUs of job `st`'s pool, as many as `share` gives it of those free
    once one is, recorded as its own in its state `d`. Each is taken only if
    it is free then, so no two starting jobs wait for each other, and under
    the machine's lock for taking (`dispatch.taking_gpus`), so each sees the
    other's."""
    most = _most(st, project)
    told = False
    while True:
        if cancel.is_cancelled():
            raise dispatch.Cancelled("cancelled")
        if not all(dispatch.gpu_busy(n) for n in st.pool):
            with dispatch.taking_gpus():
                t = _take_free(d, project, st, most)
            if t is not None:
                return t
        if not told:
            told = True
            progress(0.0, f"waiting for {gpus.one_of(st.pool)}")
        time.sleep(TAKE_S)


def _take_free(d: Path, project: Project, st: JobState, most: int) -> Taken | None:
    """`_take`'s one try, under the lock for taking: None with none free."""
    with ExitStack() as tried:
        free: dict[int, tuple[ExitStack, IO]] = {}
        for n in st.pool:
            slot = tried.enter_context(ExitStack())
            f = slot.enter_context(dispatch.gpu_slot(n))
            if f is None:
                slot.close()
            else:
                free[n] = (slot, f)
        if not free:
            return None
        waiting = _waiting(project, st, set(free))
        # The ones fewest of them could take first.
        keep = sorted(free, key=lambda n: (sum(n in pool for _, pool in waiting), n))
        keep = sorted(keep[: share(len(free), most, [m for m, _ in waiting])])
        for n in set(free) - set(keep):
            free[n][0].close()
        devices = [gpus.device(n) for n in keep]
        with _lock(d):
            now = _read(d)
            if not now.active or now.cancel_sent is not None:
                raise dispatch.Cancelled("cancelled")
            _write(d, now.model_copy(update={"gpus": keep}))
        for n in keep:
            dispatch.mark_held(free[n][1])
        return Taken(tried.pop_all(), devices, [free[n][1] for n in keep])


def _waiting(project: Project, me: JobState, free: set[int]) -> list[tuple[int, set[int]]]:
    """The project's jobs on this host but `me` that wait for GPUs and could
    start on one of `free`: how many GPUs each can use (`_most`), and the
    GPUs it may take."""
    others = (get(project, j.name) for j in jobs_dir(project).iterdir() if j.name != me.id and (j / "state.json").is_file())
    return [
        (_most(s, project), set(s.pool))
        for s in others
        if s.active and s.host == HOST and not s.gpus and free & set(s.pool)
    ]


def _most(st: JobState, project: Project) -> int:
    """How many GPUs job `st` can use (`Op.max_gpus`), by its params and the
    project as they are now; one where that cannot be told (an op or params
    of another version)."""
    o = REGISTRY.get(st.op)
    if o is None or o.max_gpus is None:
        return 1
    try:
        return max(1, int(o.max_gpus(o.params.model_validate(st.params), project)))
    except (TomoPalError, ValueError, OSError, KeyError):
        return 1


def _hand_over(d: Path, t: Taken, cancel: _core.CancelToken) -> int:
    """`d`'s job handed over with the GPUs `t` holds to this process's
    command run again, its TOMOXIDE_CUDA_DEVICES naming them, which ends
    the job however it ends. Their locks pass to it as files it is given
    open; on Windows, where it is a child this process waits for, they stay
    held here."""
    with t.held:
        if cancel.is_cancelled():
            # A SIGTERM since: the process handed over to hears it as `cancel`'s.
            _update(d, cancel_sent=_now())
        for f in t.files:
            os.set_inheritable(f.fileno(), True)
        env = {**os.environ, launch.ENV: ",".join(map(str, t.devices))}
        try:
            launch.replace([sys.executable, *sys.orig_argv[1:]], env)
        except OSError as e:
            _update(d, status="failed", error=f"the job could not start on its GPUs: {e}", finished=_now())
            return 1


def _stop_children() -> None:
    """Terminate the processes this job process started, theirs too."""
    for c in psutil.Process().children(recursive=True):
        try:
            c.terminate()
        except psutil.NoSuchProcess:
            pass


class Life(Enum):
    ALIVE = "alive"  # its process, seen
    GONE = "gone"  # no process, a zombie, or another program under its pid
    UNKNOWN = "unknown"  # not to be told from here


def _life(st: JobState) -> Life:
    """What this host can tell of job `st`'s process, by its argv, not its
    start time: that moves with the system clock. A pid of None, read under
    the state's lock `submit` holds until it writes one, is a submit that
    died."""
    if st.host != HOST:
        return Life.UNKNOWN
    if st.pid is None:
        return Life.GONE
    try:
        p = psutil.Process(st.pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            return Life.GONE
        argv = p.cmdline()
    except psutil.ZombieProcess:
        return Life.GONE
    except psutil.NoSuchProcess:
        return Life.UNKNOWN if _hidden(st.pid) else Life.GONE
    except psutil.Error:
        return Life.UNKNOWN  # another user's
    if not argv:
        return Life.UNKNOWN  # still exec'ing
    return Life.ALIVE if Path(argv[-1]).name == st.id else Life.GONE


def _hidden(pid: int) -> bool:
    """Whether process `pid` is there though psutil finds none: Linux's
    hidepid=2 hides another user's. Windows' os.kill would end it."""
    if os.name != "posix":
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@contextmanager
def _lock(d: Path) -> Iterator[None]:
    with locks.locked(d / "state.lock"):
        yield


def _state(d: Path) -> JobState:
    with _lock(d):
        return _read(d)


def _read(d: Path) -> JobState:
    return JobState.model_validate_json((d / "state.json").read_text(encoding="utf-8"))


def _load(d: Path, project: Project) -> JobState:
    """`d`'s state as one outside the job reads it: a state that is none
    (cut short by a power loss, another version's, removed) is a failed job
    naming the file, so one such job does not hide the others. The file is
    left as it is. A read that fails otherwise is raised: the job may be
    running, and its files are not to be given to another."""
    try:
        return _read(d)
    except (FileNotFoundError, ValueError) as e:
        path = d / "state.json"
        # <date>-<time>-<op>-<token>, as `submit` names it.
        parts = d.name.split("-")
        try:
            at = path.stat().st_mtime
        except OSError:
            at = time.time()
        at = datetime.fromtimestamp(at).astimezone().isoformat(timespec="microseconds")
        why = "; ".join(str(e).splitlines()[:2])
        return JobState(
            id=d.name,
            project=str(project.path),
            op="-".join(parts[2:-1]) if len(parts) > 3 else d.name,
            params={},
            caller="cli",  # unknown
            status="failed",
            created=at,
            finished=at,
            error=f"{path} is unreadable ({type(e).__name__}: {why}); remove {d} to forget the job",
        )


def _write(d: Path, st: JobState) -> None:
    tmp = d / f".state.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(st.model_dump(mode="json"), indent=1))
        # Before the rename: a power loss must not leave the name on no bytes.
        f.flush()
        os.fsync(f.fileno())
    locks.replace(tmp, d / "state.json")


def _update(d: Path, **fields: Any) -> JobState:
    """The job's own write of its state `d`, `fields` changed; an ended
    state is final, and returned as it is: another ended the job (`_settle`,
    which took it for gone)."""
    with _lock(d):
        st = _read(d)
        if st.active:
            st = st.model_copy(update=fields)
            _write(d, st)
        return st
