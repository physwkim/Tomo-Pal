"""Files job ops leave for the eye: the arrays their results describe."""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext, suppress
from itertools import count
from pathlib import Path
from typing import IO, Any

import h5py
import numpy as np

from tomo_pal import locks


# This process's scratch files in open `scratch` blocks.
_scratch: set[Path] = set()
# The records of the projects this process has opened.
_records: set[Path] = set()


def record(path: Path) -> None:
    """A scratch file under record `path`'s directory is journalled beside
    it from here on, for `recover` to remove after a killed process."""
    _records.add(path)


@contextmanager
def scratch(path: Path) -> Iterator[Path]:
    """`path`, removed when the block ends, by `discard` when the process
    exits from under the block, or by `recover` once a killed one is gone."""
    at = Path(os.path.abspath(path))
    beside = max((r for r in _records if at.is_relative_to(r.parent)), key=lambda r: len(r.parts), default=None)
    with ExitStack() as held:
        if beside is not None:
            journal = beside.with_name(f".{beside.name}.{_me}.{next(_kept):08d}.scratch")
            _line(held.enter_context(_journal(journal)), {"scratch": str(at.relative_to(beside.parent))})
            held.callback(_forget, journal)
        _scratch.add(path)
        try:
            yield path
        finally:
            path.unlink(missing_ok=True)
            _scratch.discard(path)


def _forget(journal: Path) -> None:
    # Windows removes no file its maker has open: `recover` removes it.
    with suppress(PermissionError):
        journal.unlink(missing_ok=True)


def discard() -> None:
    """Remove the scratch files of the open `scratch` blocks: the process is
    exiting from under them. What its `restored` blocks hold is `recover`'s
    to put back, once the process is gone: its thread may be in a commit."""
    for path in list(_scratch):
        path.unlink(missing_ok=True)


# The journals of this process's open `restored` blocks, each with what
# journals a file `put` at a path it holds.
_held: dict[Path, Callable[[Path, Path], Callable[[], None] | None]] = {}
# No pid: another host's processes write beside the same record.
_me = uuid.uuid4().hex[:12]
_kept = count()
# Held across each `put`; it raises where this process may put no file.
_gate: Callable[[], AbstractContextManager] = nullcontext


def gate(held: Callable[[], AbstractContextManager] = nullcontext) -> None:
    """Every `put` of this process is made inside `held()` from here on."""
    global _gate
    _gate = held


def _keep(path: Path, old: Path) -> bool:
    """`path`'s file kept as `old` too; whether it has one."""
    try:
        os.link(path, old)
    except FileNotFoundError:
        return False
    except OSError:
        # A filesystem without hard links.
        shutil.copy2(path, old)
    return True


def _file(path: Path) -> list[int] | None:
    """What tells `path`'s file from another put at the name, for as long
    as the file has a name: a number freed is the next file's. None with
    none."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return [st.st_dev, st.st_ino]


def put(part: str | os.PathLike[str], path: str | os.PathLike[str]) -> None:
    """`part` renamed to `path`, the one way a file a record names is
    replaced: this process's `restored` blocks that hold `path` journal
    first which file it is, for `recover` to put back over it and over no
    file another put there since."""
    path = Path(os.path.abspath(path))
    with _gate():
        landed = [mark(Path(part), path) for mark in list(_held.values())]
        locks.replace(part, path)
        for tell in landed:
            if tell is not None:
                tell()


def in_place(path: str | os.PathLike[str]) -> Path:
    """`path`, to open for writing in place, as every such open of a file
    does: where a `restored` block keeps the file, by a hard link beside
    it, the name first takes a copy of its own by `put`, so what is kept
    stays as the block found it and the write is put back as a file put
    there is."""
    path = Path(os.path.abspath(path))
    here = os.stat(path)
    for old in path.parent.glob(f".{glob.escape(path.name)}.*.kept"):
        with suppress(FileNotFoundError):
            if os.path.samestat(here, os.stat(old)):
                with staged(path) as part:
                    shutil.copy2(path, part)
                    put(part, path)
                break
    return path


def _line(f: IO, d: dict[str, Any]) -> None:
    f.write(json.dumps(d) + "\n")
    f.flush()
    os.fsync(f.fileno())


@contextmanager
def _journal(path: Path) -> Iterator[IO]:
    """`path` made and locked for the block, which is how long its holder
    lives: `recover` takes a journal it can lock for a dead holder's."""
    while True:
        with locks.locked(path, "x") as f:
            # Not the same file: `recover` locked it first, empty, and removed it.
            try:
                ours = os.path.samestat(os.fstat(f.fileno()), os.stat(path))
            except FileNotFoundError:
                ours = False
            if ours:
                yield f
                return


@contextmanager
def restored(
    beside: Path, paths: Iterable[Path], back: Callable[[], None], note: Any = None
) -> Iterator[Callable[[Any], None]]:
    """Unless the block ends, each of `paths` is put back as the block found
    it, with the file it held or with none. A file some record names is
    replaced only in such a block, which ends once the record names the new
    content. The block replaces a file by `put`, as `written` does, and
    writes in one through `in_place`: a path that holds a file another put
    there since is left, and said to be.

    The block only journals beside the record `beside` what it holds, with
    `note`, and keeps each file beside its own: `recover` under the record's
    lock puts back, which is what `back` does as the block leaves, and what
    the next taker of that lock does for a block that could not, its process
    killed or its `back` failed. The block is given a function that adds a
    note to the journal's."""
    n = next(_kept)
    journal = beside.with_name(f".{beside.name}.{_me}.{n:08d}.held")
    olds = {p: p.with_name(f".{p.name}.{_me}.{n}.kept") for p in dict.fromkeys(Path(os.path.abspath(p)) for p in paths)}
    root = beside.parent

    def name(p: Path) -> str:
        return str(p.relative_to(root) if p.is_relative_to(root) else p)

    try:
        with _journal(journal) as f:

            pins = count()
            # Each path's files put that may have a name yet, by the name this block gave each.
            put_: dict[Path, list[tuple[Path, list[int] | None]]] = {p: [] for p in olds}

            def mark(part: Path, p: Path) -> Callable[[], None] | None:
                if p not in olds:
                    return None
                # Another name of the file put: while it has one, a file
                # another puts at `p` after removing it has another number.
                pin, file = p.with_name(f".{p.name}.{_me}.{n}.{next(pins)}.put"), _file(part)
                _line(f, {"put": {name(p): file}, "pin": pin.name})
                with suppress(OSError):  # a filesystem without hard links: the number alone
                    os.link(part, pin)

                def landed() -> None:
                    for was in list(put_[p]):
                        with suppress(FileNotFoundError):
                            # At no name but this one, it comes back at none: its
                            # number is let go, and told as put no longer.
                            if os.stat(was[0]).st_nlink == 1:
                                _line(f, {"gone": {name(p): was[1]}})
                                was[0].unlink()
                                put_[p].remove(was)
                    put_[p].append((pin, file))

                return landed

            _held[journal] = mark
            try:
                _line(f, {"files": {name(p): old.name for p, old in olds.items()}, "note": note})
                absent = [name(p) for p, old in olds.items() if not _keep(p, old)]
                # Only from here on is a file replaced: before it, the kept ones are all there is to remove.
                _line(f, {"absent": absent, "found": {name(p): _file(p) for p in olds}})
                _sync_dir(root)
                yield lambda more: _line(f, {"note": more})
                _line(f, {"done": True})
            finally:
                del _held[journal]
    finally:
        # The journal's lock is free: it tells `recover` whether the block ended.
        back()


def _sync_dir(path: Path) -> None:
    # Windows opens no directory to fsync.
    if not hasattr(os, "O_DIRECTORY"):
        return
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _lines(f: IO) -> list[dict[str, Any]]:
    """The journal's lines that were written whole."""
    lines = []
    f.seek(0)
    for raw in f:
        try:
            lines.append(json.loads(raw))
        except ValueError:
            break
    return lines


def recover(
    beside: Path, landed: Callable[[list[Any]], bool | None], undo: Callable[[list[Any]], None]
) -> None:
    """Called under the lock of the record `beside`: what the `restored`
    blocks of dead processes held is put back, and `undo` called with each
    one's notes; or only its kept files removed, where the block had ended,
    or the record it was writing landed (`landed` of its notes; None for a
    block that wrote none of its own). A holder is dead when its journal's
    lock is free, as the record's lock tells a dead committer: no pid, which
    another host's process may bear. The scratch files of dead processes are
    removed."""
    root = beside.parent
    for journal in root.glob(f".{glob.escape(beside.name)}.*.scratch"):
        with ExitStack() as lock:
            try:
                f = lock.enter_context(locks.locked(journal, "r+", 0))
            except FileNotFoundError:
                continue
            if f is None:
                continue
            for x in _lines(f):
                (root / x["scratch"]).unlink(missing_ok=True)
            _drop(journal, lock)
    dead: list[tuple[Path, ExitStack, list[dict[str, Any]], bool | None]] = []
    try:
        # A process's inner blocks before its outer ones.
        for journal in sorted(root.glob(f".{glob.escape(beside.name)}.*.held"), reverse=True):
            if journal in _held:
                continue
            lock = ExitStack()
            try:
                f = lock.enter_context(locks.locked(journal, "r+", 0))
            except FileNotFoundError:
                continue
            if f is None:
                continue
            lines = _lines(f)
            dead.append((journal, lock, lines, landed([x["note"] for x in lines if "note" in x]) if lines else None))
        # Those with a record of their own first: an `undo` moves the record on.
        for journal, lock, lines, did in sorted(dead, key=lambda d: d[3] is None):
            if lines:
                files = {root / p: (root / p).with_name(old) for p, old in lines[0]["files"].items()}
                absent, found = next(((x["absent"], x["found"]) for x in lines if "absent" in x), (None, {}))
                if absent is not None and not did and not any("done" in x for x in lines):
                    for p in lines[0]["files"]:
                        old, now = files[root / p], _file(root / p)
                        if p not in absent and not old.exists():
                            # Put back already, by a recovery that did not end.
                            continue
                        # The block's own: what it found there, and what it put there.
                        own = [found[p]]
                        for x in lines:
                            if p in x.get("put", {}):
                                own.append(x["put"][p])
                            if p in x.get("gone", {}):
                                own.remove(x["gone"][p])
                        # A number alone: a journal of before the device was noted.
                        if now is not None and not any(o in (now, now[1]) for o in own):
                            print(f"{root / p} was replaced since a stopped step wrote it: left as it is", file=sys.stderr)
                        elif p in absent:
                            (root / p).unlink(missing_ok=True)
                        else:
                            locks.replace(old, root / p)
                    undo([x["note"] for x in lines if "note" in x])
                pins = [(root / p).with_name(x["pin"]) for x in lines if "pin" in x for p in x["put"]]
                for old in [*files.values(), *pins]:
                    old.unlink(missing_ok=True)
            _drop(journal, lock)
    finally:
        for _, lock, _, _ in dead:
            lock.close()


def _drop(journal: Path, lock: ExitStack) -> None:
    """A dead holder's `journal`, which `lock` holds, removed and let go:
    removed first, so a maker that takes the lock next finds the name gone
    and makes it again (`_journal`). Windows removes no open file: there it
    is removed once let go, unless its maker has it open."""
    try:
        journal.unlink(missing_ok=True)
    except PermissionError:
        lock.close()
        with suppress(PermissionError):
            journal.unlink(missing_ok=True)
    lock.close()


@contextmanager
def staged(path: str | os.PathLike[str]) -> Iterator[Path]:
    """A scratch name beside `path` to write, for `Project.commit` to rename
    to `path` with the record that names it; removed when the block ends. It
    keeps `path`'s suffix: a writer that appends a missing one writes the
    name given, and this process's own: none removes another's with a dead
    one's of the same output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with scratch(path.with_name(f".{path.stem}.{_me}.part{path.suffix}")) as part:
        yield part


@contextmanager
def written(path: str | os.PathLike[str]) -> Iterator[Path]:
    """`staged`'s scratch name, renamed to `path` when the block ends, so a
    stopped job leaves no half file."""
    with staged(path) as part:
        yield part
        put(part, path)


def save_h5(path: str | os.PathLike[str], meta: dict[str, Any], **arrays: np.ndarray) -> None:
    """`arrays` as datasets and `meta` as JSON in attribute `meta`."""
    with written(path) as part, h5py.File(part, "w") as f:
        f.attrs["meta"] = json.dumps(meta)
        for k, a in arrays.items():
            f.create_dataset(k, data=a)


def load_h5(path: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with h5py.File(path, "r") as f:
        return json.loads(f.attrs["meta"]), {k: f[k][()] for k in f}
