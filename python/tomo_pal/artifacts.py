"""Files job ops leave for the eye: the arrays their results describe."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from itertools import count
from pathlib import Path
from typing import Any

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
    for kept, undo in reversed(_held):
        # The process is exiting: nothing hears a failure.
        with suppress(Exception):
            _put_back(kept, undo)


# The open `restored` blocks, innermost last: each path's file as the block
# found it, None for none, and its `undo`.
_held: list[tuple[dict[Path, Path | None], Callable[[], None] | None]] = []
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


@contextmanager
def restored(paths: Iterable[Path], undo: Callable[[], None] | None = None) -> Iterator[None]:
    """Unless the block ends, each of `paths` is put back as the block found
    it, with the file it held or with none, and `undo` is called: when it
    raises, and when `discard` takes the process from under it. A file some
    record names is replaced only in such a block, which ends once the
    record names the new content. The block replaces a file by a rename
    onto it, as `written` does: one written in place is not put back."""
    kept: dict[Path, Path | None] = {}
    hold = (kept, undo)
    _held.append(hold)
    try:
        for path in map(Path, paths):
            if path not in kept:
                old = path.with_name(f".{path.name}.{os.getpid()}.{next(_kept)}.kept")
                kept[path] = old if _keep(path, old) else None
        yield
    except BaseException:
        _put_back(kept, undo)
        raise
    else:
        for old in kept.values():
            if old is not None:
                old.unlink(missing_ok=True)
    finally:
        _held.remove(hold)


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
