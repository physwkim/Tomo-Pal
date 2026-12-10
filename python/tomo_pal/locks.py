"""Exclusive file locks between processes, as flock(2)'s on every platform:
one per open file, held until the `locked` block ends. And `replace`, the
one rename onto a file others read."""

from __future__ import annotations

import os
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator

if os.name == "nt":
    import msvcrt

    # Windows locks a byte range, and a locked byte refuses other handles'
    # reads and writes: lock one byte past anything written.
    _AT = 2**31 - 2

    def _lock(f: IO, op: int) -> bool:
        fd = f.fileno()
        pos = os.lseek(fd, 0, os.SEEK_CUR)
        os.lseek(fd, _AT, os.SEEK_SET)
        try:
            msvcrt.locking(fd, op, 1)
            return True
        except OSError:
            if op == msvcrt.LK_UNLCK:
                raise
            return False
        finally:
            os.lseek(fd, pos, os.SEEK_SET)

    def _try(f: IO) -> bool:
        return _lock(f, msvcrt.LK_NBLCK)

    def _wait(f: IO) -> None:
        # LK_LOCK gives up after ten seconds.
        while not _try(f):
            time.sleep(0.05)

    def _unlock(f: IO) -> None:
        # Closing the handle frees it only some time later.
        _lock(f, msvcrt.LK_UNLCK)

else:
    import fcntl

    def _try(f: IO) -> bool:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def _wait(f: IO) -> None:
        fcntl.flock(f, fcntl.LOCK_EX)

    def _unlock(f: IO) -> None:
        fcntl.flock(f, fcntl.LOCK_UN)


def runtime_dir() -> Path:
    """Where this user's processes keep the locks and sockets they share: a
    directory of this user's alone, so no other plants a file or a link
    there for them to open."""
    from tomo_pal import TomoPalError

    d = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()) / "tomo-pal"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt":
        st = d.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise TomoPalError(f"{d} is not a directory of this user's: remove it, or set XDG_RUNTIME_DIR")
        if st.st_mode & 0o077:
            d.chmod(0o700)
    return d


@contextmanager
def locked(
    path: str | os.PathLike[str], mode: str = "a", wait_s: float | None = None, encoding: str = "utf-8"
) -> Iterator[IO | None]:
    """`path` open in `mode` and locked: waited for for good with None, else
    None once `wait_s` passes with another holding it."""
    with open(path, mode, encoding=encoding) as f:
        if wait_s is None:
            _wait(f)
        else:
            deadline = time.monotonic() + wait_s
            while not _try(f):
                if time.monotonic() >= deadline:
                    yield None
                    return
                time.sleep(0.05)
        try:
            yield f
        finally:
            f.flush()
            _unlock(f)


# Windows replaces no file another handle has open, and a reader of ours holds
# one only for a read: a replace there waits the readers out.
REPLACE_WAIT_S = 60.0 if os.name == "nt" else 0.0


def replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    """`os.replace`, once no reader holds `dst`."""
    deadline = time.monotonic() + REPLACE_WAIT_S
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            if not REPLACE_WAIT_S:
                raise
            if time.monotonic() >= deadline:
                raise PermissionError(
                    f"{dst} was not replaced in {REPLACE_WAIT_S:g} s: "
                    "another program holds it open, or it is read-only"
                ) from e
            time.sleep(0.05)
