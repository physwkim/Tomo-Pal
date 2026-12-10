"""Files job ops leave for the eye: the arrays their results describe."""

from __future__ import annotations

import glob
import json
import os
import shutil
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from itertools import count
from pathlib import Path
from typing import IO, Any

import h5py
import numpy as np

from tomo_pal import locks


# This process's scratch files in open `scratch` blocks.
_scratch: set[Path] = set()


@contextmanager
def scratch(path: Path) -> Iterator[Path]:
    """`path`, removed when the block ends, or by `discard` when the process
    exits from under the block."""
    _scratch.add(path)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)
        _scratch.discard(path)


def discard() -> None:
    """Remove the scratch files of the open `scratch` blocks and put back
    what the open `restored` blocks hold: the process is exiting from under
    them."""
    for path in list(_scratch):
        path.unlink(missing_ok=True)
    for journal, kept, undo in reversed(_held):
        # The process is exiting: nothing hears a failure.
        with suppress(Exception):
            _put_back(kept, undo)
            journal.unlink(missing_ok=True)


# The open `restored` blocks, innermost last: each one's journal, each path's
# file as the block found it, None for none, and its `undo`.
_held: list[tuple[Path, dict[Path, Path | None], Callable[[], None] | None]] = []
# No pid: another host's processes write beside the same record.
_me = uuid.uuid4().hex[:12]
_kept = count()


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


def _put_back(kept: dict[Path, Path | None], undo: Callable[[], None] | None) -> None:
    for path, old in kept.items():
        if old is None:
            path.unlink(missing_ok=True)
        else:
            locks.replace(old, path)
            # Still there when `path` was never replaced: a file renamed onto itself.
            old.unlink(missing_ok=True)
    if undo is not None:
        undo()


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
            with suppress(FileNotFoundError):
                if os.path.samestat(os.fstat(f.fileno()), os.stat(path)):
                    yield f
                    return


@contextmanager
def restored(
    beside: Path, paths: Iterable[Path], undo: Callable[[], None] | None = None, note: Any = None
) -> Iterator[None]:
    """Unless the block ends, each of `paths` is put back as the block found
    it, with the file it held or with none, and `undo` is called: when it
    raises, and when `discard` takes the process from under it. A file some
    record names is replaced only in such a block, which ends once the
    record names the new content. The block replaces a file by a rename
    onto it, as `written` does: one written in place is not put back.

    A process killed in the block leaves a journal beside the record
    `beside`, holding `note`, and the files as it found them beside their
    own: `recover` puts them back."""
    n = next(_kept)
    journal = beside.with_name(f".{beside.name}.{_me}.{n:08d}.held")
    olds = {p: p.with_name(f".{p.name}.{_me}.{n}.kept") for p in dict.fromkeys(Path(os.path.abspath(p)) for p in paths)}
    root = beside.parent

    def name(p: Path) -> str:
        return str(p.relative_to(root) if p.is_relative_to(root) else p)

    try:
        with _journal(journal) as f:
            _line(f, {"files": {name(p): old.name for p, old in olds.items()}, "note": note})
            kept = {p: old if _keep(p, old) else None for p, old in olds.items()}
            # Only from here on is a file replaced: before it, the kept ones are all there is to remove.
            _line(f, {"absent": [name(p) for p, old in kept.items() if old is None]})
            _sync_dir(root)
            hold = (journal, kept, undo)
            _held.append(hold)
            try:
                yield
            except BaseException:
                _put_back(kept, undo)
                raise
            else:
                _line(f, {"done": True})
                for old in olds.values():
                    old.unlink(missing_ok=True)
            finally:
                _held.remove(hold)
    finally:
        journal.unlink(missing_ok=True)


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
    another host's process may bear."""
    mine = {journal for journal, _, _ in _held}
    root = beside.parent
    dead: list[tuple[Path, ExitStack, list[dict[str, Any]], bool | None]] = []
    try:
        # A process's inner blocks before its outer ones.
        for journal in sorted(root.glob(f".{glob.escape(beside.name)}.*.held"), reverse=True):
            if journal in mine:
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
                absent = next((x["absent"] for x in lines if "absent" in x), None)
                if absent is not None and not did and not any("done" in x for x in lines):
                    for p, old in lines[0]["files"].items():
                        if p in absent:
                            (root / p).unlink(missing_ok=True)
                        # Else put back already, by a recovery that did not end.
                        elif files[root / p].exists():
                            locks.replace(files[root / p], root / p)
                    undo([x["note"] for x in lines if "note" in x])
                for old in files.values():
                    old.unlink(missing_ok=True)
            lock.close()
            # Windows removes no file its maker has open: an empty one's lives.
            with suppress(PermissionError):
                journal.unlink(missing_ok=True)
    finally:
        for _, lock, _, _ in dead:
            lock.close()


@contextmanager
def staged(path: str | os.PathLike[str]) -> Iterator[Path]:
    """A scratch name beside `path` to write, for `Project.commit` to rename
    to `path` with the record that names it; removed when the block ends. It
    keeps `path`'s suffix: a writer that appends a missing one writes the
    name given."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with scratch(path.with_name(f".{path.stem}.part{path.suffix}")) as part:
        yield part


@contextmanager
def written(path: str | os.PathLike[str]) -> Iterator[Path]:
    """`staged`'s scratch name, renamed to `path` when the block ends, so a
    stopped job leaves no half file."""
    with staged(path) as part:
        yield part
        locks.replace(part, path)


def save_h5(path: str | os.PathLike[str], meta: dict[str, Any], **arrays: np.ndarray) -> None:
    """`arrays` as datasets and `meta` as JSON in attribute `meta`."""
    with written(path) as part, h5py.File(part, "w") as f:
        f.attrs["meta"] = json.dumps(meta)
        for k, a in arrays.items():
            f.create_dataset(k, data=a)


def load_h5(path: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with h5py.File(path, "r") as f:
        return json.loads(f.attrs["meta"]), {k: f[k][()] for k in f}
