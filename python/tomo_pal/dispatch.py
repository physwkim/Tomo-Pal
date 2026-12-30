"""The one path every op call takes: validate, guard paths, lock a GPU, run, log.

The log entry is written here, in `finally`, so no op call escapes log.jsonl.
"""

from __future__ import annotations

import errno
import json
import os
import time
from contextlib import AbstractContextManager, ExitStack, contextmanager
from functools import cache
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Callable, Iterator, Literal

from pydantic import BaseModel, ValidationError

from tomo_pal import Exists, Refused, TomoPalError, _core, calls, gpus, locks, remote, scans
from tomo_pal.ops.registry import REGISTRY, Op, Params, Result, _In, _Out, _whose, earlier, series_file_why, series_meta, series_name
from tomo_pal.project import Project, ProjectFile, is_under

# "agent": an agent's press in the GUI, which the GUI runs and shows as its
# user's clicks; the decisions it makes are the agent's, as an MCP call's are.
Caller = Literal["gui", "agent", "mcp", "cli"]
IN_GUI: tuple[Caller, ...] = ("gui", "agent")
AGENTS: tuple[Caller, ...] = ("agent", "mcp")
Progress = Callable[[float, str], None]

# The entries of this process's op calls in progress, for a job that exits
# from under one.
_open: dict[int, tuple[Path, dict[str, Any], float]] = {}


class Cancelled(Exception):
    """An op call its cancel cut short, whatever the op raised."""


def message(e: BaseException) -> str:
    """`e` as its reader is told it, by every caller: a refusal as it is,
    invalid params or project values as each field and what is wrong with
    it, without pydantic's header and links."""
    if isinstance(e, ValidationError):
        return "; ".join(": ".join(filter(None, [".".join(map(str, x["loc"])), x["msg"]])) for x in e.errors())
    if isinstance(e, TomoPalError):
        return str(e)
    return f"{type(e).__name__}: {e}"


def log_path(project: Project) -> Path:
    return project.work_dir / "log.jsonl"


def log_lines(project: Project) -> list[str]:
    """The op log's whole lines: a last one without its newline is another
    process's, still being written."""
    path = log_path(project)
    if not path.exists():
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return lines if not lines or lines[-1].endswith("\n") else lines[:-1]


def log_entries(project: Project) -> list[dict[str, Any]]:
    """The op log's entries, oldest first; a line that does not parse, as
    one a process died writing, is none."""
    entries = []
    for line in log_lines(project):
        try:
            entries.append(json.loads(line))
        except ValueError:
            continue
    return entries


def import_lock_path(project: Project) -> Path:
    return project.work_dir / ".import.lock"


def _own(project: Project, path: Path) -> str | None:
    """What of the program's own records resolved `path` is, which no op
    writes as an output; None for any other path."""
    from tomo_pal import jobs  # it imports this module

    pf = project.path
    files = {
        pf: "the project file",
        pf.with_name(pf.name + ".lock"): "the project file's lock",
        log_path(project): "the call log",
        import_lock_path(project): "the import lock",
    }
    dirs = {jobs.jobs_dir(project): "the jobs' directory", calls.calls_dir(project): "the calls' directory"}
    for f, what in files.items():
        if f.resolve() == path:
            return what
    return next((f"in {what}" for d, what in dirs.items() if is_under(path, d)), None)


def write_target(
    project: Project, path: str | os.PathLike[str], field: str | None = None, series: bool = False
) -> Path:
    """The file a call writes or removes by `path`, named from the work
    directory: its real path, which a link in the work directory may lead
    anywhere. Refused where that is, or is under, a link still, one that
    loops, which a write would replace or not get through; under the raw
    root, as one of the program's records, and outside the work directory
    but for a file the project records as a scan's; with `series`, as an
    out is, where `path` makes a series' file (`series_file_why`), told by
    the name it is given."""
    wd, raw = project.work_dir, project.raw_root
    named = Path(os.path.abspath(wd / path))
    real = Path(os.path.realpath(named))
    loop = next((q for q in (real, *real.parents) if os.path.islink(q) or os.path.isjunction(q)), None)
    if loop == real:
        why = "is a link that loops: no call writes over one"
    elif loop is not None:
        why = f"is under {loop}, a link that loops: no call writes there"
    elif is_under(real, raw):
        why = f"is under the raw root {raw}: no call writes there"
    elif what := _own(project, real):
        why = f"is {what}"
    elif not is_under(real, wd) and real not in {(wd / s.h5).resolve() for s in project.reload().scan}:
        why = f"is outside the work directory {wd}"
    elif series and (said := series_file_why(project, named)) is not None:
        raise Refused(f"{field}: {said}" if field else said)
    else:
        return real
    at = f"{field}: " if field else ""
    raise Refused(f"{at}{named} leads to {real}, which {why}" if named != real else f"{at}{real} {why}")


@dataclass
class Context:
    """What an op sees besides its params."""

    project: Project
    caller: Caller
    progress: Progress  # raises `Cancelled` once `cancel` fired
    cancel: _core.CancelToken  # for a tomoxide call that takes one
    gpus: list[int] = field(default_factory=list)  # the cards its GPU work runs on

    def waiting(self, what: str) -> Callable[[], None]:
        """What a lock calls once another holds it: reports waiting for
        `what`. The message the op reports with the lock held ends it."""
        return lambda: self.progress(0.0, f"waiting for {what}")

    def heed(self) -> None:
        """Raises `Cancelled` once `cancel` fired, reporting nothing."""
        if self.cancel.is_cancelled():
            raise Cancelled("cancelled")

    @contextmanager
    def spare_gpu(self) -> Iterator[bool]:
        """Whether a GPU runs the block's GPU work, which has a CPU way too:
        the op's own, else one of the project's free now (`free_gpu`), held
        for the block."""
        if self.gpus:
            yield True
            return
        with free_gpu(allowed_gpus(self.project)) as n:
            if n is None:
                yield False
                return
            with _core.Devices([gpus.device(n)]):
                yield True


def run(
    name: str,
    params: dict[str, Any] | Params,
    *,
    project: Project,
    caller: Caller,
    progress: Progress | None = None,
    cancel: _core.CancelToken | None = None,
    gpu_wait_s: float = 30.0,
) -> Result:
    """Run instant or interactive op `name` here, a GPU op on the first of
    the project's GPUs (`allowed_gpus`) free, waiting up to `gpu_wait_s` for
    one. Once `cancel` fires, the op stops at its next progress call and
    whatever it raises is raised as `Cancelled`."""
    return _run(name, params, project, caller, progress, gpu_wait_s, job=False, cancel=cancel)


def run_job(
    name: str,
    params: dict[str, Any] | Params,
    *,
    project: Project,
    caller: Caller,
    gpus: list[int] | None = None,
    progress: Progress | None = None,
    cancel: _core.CancelToken | None = None,
) -> Result:
    """Run job op `name` in this job process, a GPU op on the project's GPUs
    `gpus`, which this process holds and its CUDA runs on (`jobs.run`).
    `cancel` as `run`'s."""
    return _run(name, params, project, caller, progress, None, job=True, cancel=cancel, cards=gpus or [])


def prepare_job(
    name: str,
    params: dict[str, Any] | Params,
    *,
    project: Project,
    caller: Caller,
    progress: Progress | None = None,
    cancel: _core.CancelToken | None = None,
) -> None:
    """What job op `name` does in its job process before it takes its GPUs:
    check `params` and run its `prepare`. Unlogged: the call is logged
    where it runs on them, or by the caller where this raises."""
    if cancel is None:
        cancel = _core.CancelToken()
    op = lookup(name, job=True)
    p = validate(op, params, project)
    if op.prepare is not None:
        op.prepare(Context(project, caller, _heeding(cancel, progress), cancel), p)


def _run(
    name: str,
    params: dict[str, Any] | Params,
    project: Project,
    caller: Caller,
    progress: Progress | None,
    gpu_wait_s: float | None,
    job: bool,
    cancel: _core.CancelToken | None,
    cards: list[int] | None = None,
) -> Result:
    if cancel is None:
        cancel = _core.CancelToken()
    with logged(name, params, project, caller, cancel.is_cancelled) as entry:
        op = lookup(name, job)
        p = validate(op, params, project)
        entry["params"] = p.model_dump(mode="json")
        with ExitStack() as held:
            # The GUI's own calls show on its status bar, a job in its state.
            rec = None
            if op.cost == "interactive" and caller not in IN_GUI:
                rec = held.enter_context(calls.recording(project, name, caller, cancel, progress, op.open_ended))
                progress = rec.progress
            ctx = Context(project, caller, _heeding(cancel, progress), cancel)
            outs = writes(op, p, project)
            if outs and not job:
                # A job's submit checked it against the other jobs; a short
                # call checks here and claims its files until it ends.
                from tomo_pal import jobs  # it imports this module

                held.enter_context(jobs.claimed(project, f"{name} ({caller})", reads(op, p, project), outs))
            if op.prepare is not None and not (op.gpu and job):
                op.prepare(ctx, p)
            if op.gpu and job:
                mine = project.data.gpu.cards
                if not cards or (mine is not None and not set(cards) <= set(mine)):
                    raise Refused(f"{name} runs on the project's GPUs {mine}; its job holds {cards or 'none'}")
                if sorted(process_gpus()) != sorted(cards):
                    raise Refused(f"{name} runs on its job's {gpus.named(cards)}; this process's CUDA runs on {process_gpus()}")
                ctx.gpus = list(cards)
                ctx.progress(0.0, f"on {gpus.named(cards)}")
            elif op.gpu:
                pool = allowed_gpus(project)
                if not pool:
                    raise Refused(f"{name} runs on a GPU; {no_gpu(project)}")
                n = held.enter_context(gpu_lock(pool, gpu_wait_s, ctx.waiting(gpus.one_of(pool)), cancel))
                ctx.gpus = [n]
                if rec is not None:
                    rec.holds(n)
            if ctx.gpus:
                held.enter_context(_core.Devices([gpus.device(n) for n in ctx.gpus]))
            r = op.fn(ctx, p)
        if not isinstance(r, op.result):
            raise TypeError(f"{name} returned {type(r).__name__}, not {op.result.__name__}")
        entry.update(status="ok", result=r.model_dump(mode="json"))
    # Past the log entry and the GPU: a GUI's drawing is not the call's.
    if caller not in IN_GUI and not job:
        remote.show(project, name, entry["params"], r)
    return r


def _heeding(cancel: _core.CancelToken, progress: Progress | None) -> Progress:
    def heed(frac: float, msg: str) -> None:
        if cancel.is_cancelled():
            raise Cancelled("cancelled")
        if progress is not None:
            progress(frac, msg)

    return heed


def lookup(name: str, job: bool) -> Op:
    """Op `name`, refused unless it is a job op exactly when `job`, and a GPU
    op on a core built without CUDA."""
    op = REGISTRY.get(name)
    if op is None:
        raise TomoPalError(f"unknown op {name}")
    if (op.cost == "job") != job:
        raise TomoPalError(f"{name} is a job op; submit it through jobs" if not job else f"{name} is not a job op")
    # Such a core sees no GPU, which `_run` would tell as CUDA showing none.
    if op.gpu and not _core.cuda_enabled():
        raise Refused(f"{name} runs on an NVIDIA GPU; this core is built without CUDA")
    return op


@contextmanager
def logged(
    name: str,
    params: dict[str, Any] | Params,
    project: Project,
    caller: Caller,
    cancelled: Callable[[], bool] = lambda: False,
) -> Iterator[dict[str, Any]]:
    """The log entry of one call of op `name`, written however the call ends:
    the caller records its checked params and its success, an exception its
    failure. Once `cancelled()`, whatever is raised is raised as `Cancelled`."""
    t0 = time.monotonic()
    entry: dict[str, Any] = {
        "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "op": name,
        "caller": caller,
        "revision": project.revision,
        "tomoxide": _core.tomoxide_rev(),
    }
    _open[id(entry)] = (log_path(project), entry, t0)
    try:
        yield entry
    except BaseException as e:
        # A tomoxide call that took the cancel raises its own error, and a
        # job's cancel stops the op's children too.
        if cancelled():
            entry.update(status="cancelled", error=f"{type(e).__name__}: {e}")
            if isinstance(e, Cancelled):
                raise
            raise Cancelled(entry["error"]) from e
        status = "refused" if isinstance(e, Refused) else "invalid" if isinstance(e, ValidationError) else "error"
        entry.update(status=status, error=message(e))
        raise
    finally:
        _open.pop(id(entry), None)
        _close(log_path(project), entry, params, t0)


def abandon(status: str, error: str) -> None:
    """Log the op calls still running here as ended `status`: this process
    exits from under them."""
    for path, entry, t0 in list(_open.values()):
        entry.update(status=status, error=error)
        _close(path, entry, entry.get("params"), t0)
    _open.clear()


def _close(path: Path, entry: dict[str, Any], params: Any, t0: float) -> None:
    entry.setdefault("params", params)
    entry["elapsed_s"] = round(time.monotonic() - t0, 4)
    _append_log(path, entry)


def validate(op: Op, params: dict[str, Any] | Params, project: Project) -> Params:
    """`params` checked against `op`, with its paths resolved and checked: an
    output that exists is refused without overwrite, and one that is a scan's
    file or final volume unless `op` writes that scan or makes that final.
    The scan `op` writes, and what its `also_writes` names, is refused
    without overwrite too, wherever its file is, and with it while another
    scan's frames were made from it (`scans.refuse_made_from`); a series'
    file there that is not its op's (`series_meta`) nor one an earlier build
    of it left (`earlier`), even with it, and any other that lands on a
    series' file (`series_file_why`)."""
    p = resolve(op, params, project)
    overwrite = getattr(p, "overwrite", False)
    mine = getattr(p, op.writes_scan) if op.writes_scan else None
    tags, files = op.also_writes(p, project) if op.also_writes is not None else ([], [])
    series = getattr(p, "series", None)
    writes = {*([mine] if mine else []), *tags}
    final = op.records_final(p) if op.records_final else None
    f = project.reload()
    for t in [*([mine] if mine else []), *tags]:
        if f.find_scan(t):
            scans.refuse_made_from(project, t, writes)
    for k in op.path_fields(_Out):
        path = Path(getattr(p, k))
        if path.exists() and not overwrite:
            raise Exists(str(path), k)
        refuse_record(project, k, path, writes, final)
    if mine and f.find_scan(mine) and not overwrite:
        raise Exists(f"scan {mine}", op.writes_scan)
    for t in tags:
        if f.find_scan(t) and not overwrite:
            raise Exists(f"scan {t}")
    for path in files:
        if series is not None and (named := series_name(project, series, path)) is not None:
            name, by = named
            try:
                series_meta(project, series, name, REGISTRY[by].result)
            except OSError as e:
                why = f"it could not be read ({os.strerror(e.errno)}): make it readable, or move it away"
                raise Refused(f"{path} cannot be told to be {_whose(by)} file of series {series}: {why}") from e
            except Refused:
                if not earlier(project, series, name):
                    raise
        # The curve ops hand these resolved, so the advice is for a link and a name alike.
        elif (why := series_file_why(project, path, f"move away any link to it, or give {op.name} other names")) is not None:
            raise Refused(why)
        if path.exists() and not overwrite:
            raise Exists(str(path))
        refuse_record(project, None, path, writes, final)
    return p


def refuse_record(project: Project, field: str | None, path: Path, writes: set[str], final: str | None = None) -> None:
    """Refused when output `path` is the file or the recorded final volume of
    a scan the op does not write (`writes`), the final unless the op makes
    it (`final`): a scan's frames are what everything else is made from, its
    final volume what the energy, texture and chemistry ops read. A scan
    written again has no final recorded."""
    if not path.exists():
        return
    path = path.resolve()
    at = f"{field}: " if field else ""
    for s in project.reload().scan:
        if s.tag in writes:
            continue
        if (project.work_dir / s.h5).resolve() == path:
            raise Refused(f"{at}{path} is scan {s.tag}'s file")
        if s.final is not None and s.tag != final and (project.work_dir / s.final).resolve() == path:
            raise Refused(f"{at}{path} is scan {s.tag}'s final volume")


def resolve(op: Op, params: dict[str, Any] | Params, project: Project) -> Params:
    """`params` checked against `op`, with its paths resolved and checked, an
    output that exists allowed but for the program's own records, and none
    named as a series' file (`SERIES_FILES`). Refused in a project `op` is
    not for."""
    why = op.refusal(project.data)
    if why is not None:
        raise Refused(why)
    if isinstance(params, BaseModel):
        params = params.model_dump()
    p = _resolve_inputs(op, op.params.model_validate(params), project)
    if op.bind is not None:
        p = _resolve_inputs(op, op.bind(p, project), project)
    # Past `bind`: a default name may be made of what it read in an input.
    return _resolve_outputs(op, p, project)


def outputs(op: Op, p: Params, project: Project) -> set[str]:
    """The files a call of `op` on checked params `p` writes by name: its
    output paths and the files its `also_writes` names."""
    _, files = op.also_writes(p, project) if op.also_writes is not None else ([], [])
    named = {getattr(p, k) for k in op.path_fields(_Out) if getattr(p, k) is not None}
    return named | {str(Path(x).resolve()) for x in files}


def writes(op: Op, p: Params, project: Project, f: ProjectFile | None = None) -> set[str]:
    """The files a call of `op` on checked params `p` writes or removes: its
    `outputs`, and the file each scan it writes has now, which a commit
    under another name deletes."""
    w = outputs(op, p, project)
    tags, _ = op.also_writes(p, project) if op.also_writes is not None else ([], [])
    if op.writes_scan and getattr(p, op.writes_scan):
        tags = [getattr(p, op.writes_scan), *tags]
    f = f or project.reload()
    return w | {str((project.work_dir / s.h5).resolve()) for s in f.scan if s.tag in tags}


def reads(op: Op, p: Params, project: Project, f: ProjectFile | None = None) -> set[str]:
    """The files a call of `op` on checked params `p` reads by their names:
    its input paths, what its `reads` names and the files of the scans its
    `scans` names, found in the project's file as it is now, or in `f`
    where the caller read it for several."""
    r = {getattr(p, k) for k in op.path_fields(_In) if getattr(p, k) is not None}

    def told(by: Callable[[Any, Any], Iterable[str]]) -> list[str]:
        # The op's functions read the files as they are; its own refusal of
        # one missing or cut short comes only when it runs.
        try:
            return list(by(p, project))
        except (OSError, KeyError) as e:
            raise Refused(f"{op.name}: what it reads cannot be told ({type(e).__name__}: {e})") from e

    if op.reads is not None:
        r |= set(told(op.reads))
    if op.scans:
        f = f or project.reload()
        named = (getattr(p, k) for k in op.scans) if not callable(op.scans) else [told(op.scans)]
        for v in named:
            for s in map(f.find_scan, [v] if isinstance(v, str) else v or []):
                if s is not None:
                    r.add(str((project.work_dir / s.h5).resolve()))
    return r


def _resolve_inputs(op: Op, p: Params, project: Project) -> Params:
    wd = project.work_dir
    upd: dict[str, str] = {}
    for k in op.path_fields(_In):
        if getattr(p, k) is None:
            continue
        path = (wd / getattr(p, k)).resolve()
        if not path.exists():
            raise Refused(f"{k}: {path} does not exist")
        upd[k] = str(path)
    return p.model_copy(update=upd)


def _resolve_outputs(op: Op, p: Params, project: Project) -> Params:
    unset = [k for k in op.path_fields(_Out) if getattr(p, k) is None]
    if unset:
        names = op.default_out(p, project)
        p = p.model_copy(update={k: names[k] for k in unset})
    upd = {k: write_target(project, getattr(p, k), k, series=True) for k in op.path_fields(_Out)}
    return p.model_copy(update={k: str(path) for k, path in upd.items()})


@cache
def process_gpus() -> list[int]:
    """The GPUs this process's CUDA may run on, as the machine's cards of
    those numbers (`gpus`) whatever CUDA_VISIBLE_DEVICES hides, in its
    order: those TOMOXIDE_CUDA_DEVICES names, else every one CUDA shows it;
    none without CUDA. Set where the process starts: setenv racing another
    thread's getenv is undefined. A GPU op runs on those it holds, in a
    `_core.Devices` block."""
    return [gpus.card(d) for d in _core.cuda_devices()]


def allowed_gpus(project: Project) -> list[int]:
    """The GPUs a GPU op or job of `project` may take here: those of
    `process_gpus` the project names (gpu.cards), every one when it names
    none, in the order of their numbers."""
    mine = project.data.gpu.cards
    return sorted({n for n in process_gpus() if mine is None or n in mine})


def no_gpu(project: Project) -> str:
    """Why `allowed_gpus` is empty."""
    mine = project.data.gpu.cards
    if not process_gpus():
        return "CUDA shows this process no GPU"
    if not mine:
        return "the project names no GPU (gpu.cards)"
    return f"this process's CUDA runs on {gpus.named(process_gpus())}, none of the project's GPUs {mine} (gpu.cards)"


def gpu_lock_path(n: int, slot: int = 0) -> Path:
    return locks.gpu_dir() / (f"gpu{n}.lock" if slot == 0 else f"gpu{n}.{slot}.lock")


def _gpu_slot(n: int, slot: int) -> AbstractContextManager[IO | None]:
    """Slot `slot` of GPU `n` held, or None with another holding it."""
    return _machine_lock(gpu_lock_path(n, slot), 0)


@contextmanager
def taking_gpus() -> Iterator[None]:
    """Held by a job while it takes GPUs: one at a time on the machine."""
    with _machine_lock(locks.gpu_dir() / "take.lock", None):
        yield


@contextmanager
def _machine_lock(path: Path, wait_s: float | None) -> Iterator[IO | None]:
    """Lock `path`, of the directory where every user's processes lock GPUs
    (`locks.gpu_dir`), held, or None once `wait_s` passed with another
    holding it."""
    with ExitStack() as held:
        try:
            f = held.enter_context(locks.locked(path, "a+", wait_s, opener=locks.shared))
        except PermissionError as e:
            raise Refused(locks.unwritable(path, e)) from e
        except OSError as e:
            if e.errno != errno.ELOOP:
                raise
            raise TomoPalError(f"{path} is a link, not a lock: remove it") from e
        yield f


def gpu_slots(n: int) -> int:
    """How many ops may hold GPU `n` at once: the whole number in
    `gpu<n>.slots` beside the locks, else 1. An op that holds the GPU also
    reads, filters and measures on the CPU, so one at a time can leave a
    large card mostly idle; the file changes it for running processes too."""
    try:
        return max(1, int((locks.gpu_dir() / f"gpu{n}.slots").read_text(encoding="utf-8").split()[0]))
    except (OSError, ValueError, IndexError):
        return 1


@contextmanager
def gpu_slot(n: int) -> Iterator[IO | None]:
    """A slot of GPU `n` held for the block, or None with every one held now."""
    for s in range(gpu_slots(n)):
        with _gpu_slot(n, s) as f:
            if f is not None:
                yield f
                return
    yield None


def gpu_busy(n: int) -> bool:
    """Whether every slot of GPU `n` is held now."""
    with gpu_slot(n) as f:
        return f is None


def mark_held(f: IO) -> None:
    """GPU lock `f`, held, names this process as its holder."""
    f.seek(0)
    f.truncate()
    f.write(f"pid {os.getpid()}")
    f.flush()


def free_gpu(cards: list[int]) -> AbstractContextManager[int | None]:
    """A slot of the first of GPUs `cards` with one free now, held for the
    block: its card, or None with every one held. Slot 0 of each before slot
    1 of any (`gpu_slots`), so ops spread over the GPUs before sharing one."""
    return _free_slot(cards, [gpu_slots(n) for n in cards])


@contextmanager
def _free_slot(cards: list[int], slots: list[int]) -> Iterator[int | None]:
    for s in range(max(slots, default=0)):
        for n, k in zip(cards, slots):
            if s < k:
                with _gpu_slot(n, s) as f:
                    if f is not None:
                        mark_held(f)
                        yield n
                        return
    yield None


@contextmanager
def gpu_lock(
    cards: list[int],
    wait_s: float | None,
    waiting: Callable[[], None] | None = None,
    cancel: _core.CancelToken | None = None,
) -> Iterator[int]:
    """Hold a slot of one of GPUs `cards` across processes (`free_gpu`), its
    card yielded; refuse after `wait_s`, or wait for good with None,
    `waiting` called before that wait; a wait `cancel` fires in raises
    `Cancelled`."""
    deadline = None if wait_s is None else time.monotonic() + wait_s
    slots, read_at = [gpu_slots(n) for n in cards], time.monotonic()
    while True:
        with _free_slot(cards, slots) as n:
            if n is not None:
                yield n
                return
        if cancel is not None and cancel.is_cancelled():
            raise Cancelled("cancelled")
        if deadline is not None and time.monotonic() >= deadline:
            held = [gpu_lock_path(n).read_text(encoding="utf-8").strip() or "holder unknown" for n in cards]
            if len(cards) == 1:
                raise Refused(f"GPU {cards[0]} is busy ({held[0]})")
            raise Refused(f"{gpus.named(cards)} are busy ({'; '.join(f'{n}: {h}' for n, h in zip(cards, held))})")
        if waiting is not None and wait_s is None:
            waiting()
            waiting = None
        time.sleep(0.05)
        if time.monotonic() - read_at > 2.0:
            slots, read_at = [gpu_slots(n) for n in cards], time.monotonic()


def _append_log(path: Path, entry: dict[str, Any]) -> None:
    line = json.dumps(entry, default=str, ensure_ascii=False) + "\n"
    with locks.locked(path, encoding="utf-8") as f:
        f.write(line)
