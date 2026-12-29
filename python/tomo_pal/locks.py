"""Exclusive file locks between processes, as flock(2)'s on every platform:
one per open file, held until the `locked` block ends. And `replace`, the
one rename onto a file others read."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import IO, Callable, Iterator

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
    there for them to open. Without XDG_RUNTIME_DIR it is in the temporary
    directory, which every user of the machine may share, under this user's
    own name."""
    from tomo_pal import TomoPalError

    if xdg := os.environ.get("XDG_RUNTIME_DIR"):
        d = Path(xdg) / "tomo-pal"
    else:
        d = Path(tempfile.gettempdir()) / ("tomo-pal" if os.name == "nt" else f"tomo-pal-{os.getuid()}")
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt":
        st = d.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise TomoPalError(f"{d} is not a directory of this user's: remove it, or set XDG_RUNTIME_DIR")
        if st.st_mode & 0o077:
            d.chmod(0o700)
    return d


# Outlives a logout, which removes XDG_RUNTIME_DIR under a detached job, and
# is one place for every user and session of the machine.
GPU_DIR = "/var/lock/tomo-pal"
# Windows' Users, by its SID (its name is the system language's): modify,
# inherited by every file and folder made in the folder granted it.
EVERY_USER = "*S-1-5-32-545:(OI)(CI)M"


def gpu_dir() -> Path:
    """Where the machine's processes keep the GPU locks: the directory
    TOMO_PAL_GPU_LOCK_DIR names, on every platform, else `GPU_DIR`, open to
    every user as /tmp is; one made here on Windows grants every user
    modify, which the locks made in it inherit. Without it, Windows and a
    machine without /var/lock use this user's `runtime_dir`: a file made
    in a directory every Windows user may write is its maker's alone to
    write, a lock no other user could take. One this user may not make is
    refused, not replaced by a directory of their own: locks no other user
    sees hold no GPU."""
    from tomo_pal import TomoPalError

    named = os.environ.get("TOMO_PAL_GPU_LOCK_DIR")
    if not named and (os.name == "nt" or not Path(GPU_DIR).parent.is_dir()):
        return runtime_dir()
    d = Path(named or GPU_DIR)
    try:
        os.mkdir(d)
        if os.name != "nt":
            os.chmod(d, 0o1777)
    except FileExistsError:
        pass
    except OSError as e:
        raise TomoPalError(f"{d} cannot be made ({e.strerror}): {_shared_by_all(d)}") from e
    else:
        if os.name == "nt":
            _grant(d)
    st = d.lstat()
    if not stat.S_ISDIR(st.st_mode):
        raise TomoPalError(f"{d} is not a directory: remove it")
    if os.name == "nt":
        return d
    if st.st_mode & 0o1777 != 0o1777:
        if st.st_uid != os.getuid():
            raise TomoPalError(f"{d} is not open to every user: its owner must chmod 1777 it")
        os.chmod(d, 0o1777)
    return d


def _shared_by_all(d: Path) -> str:
    if os.name == "nt":
        how = f"makes it and runs `icacls {d} /grant {EVERY_USER}`"
    else:
        how = (
            f"makes it with `install -d -m 1777 {d}` (kept across reboots by a tmpfiles.d line "
            f"`d {d} 1777 root root -`)"
        )
    return (
        f"the GPU locks of every user live there. An administrator {how}, or "
        "TOMO_PAL_GPU_LOCK_DIR names another directory every user shares"
    )


def _grant(d: Path) -> None:
    """Every user granted modify on `d`, just made, or `d` removed again,
    for the next call to make and grant, and refused."""
    from tomo_pal import TomoPalError

    try:
        r = subprocess.run(
            ["icacls", str(d), "/grant", EVERY_USER],
            capture_output=True,
            encoding="oem",  # a console program's, on Windows alone, where this runs
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        why = None if r.returncode == 0 else (r.stderr or r.stdout).strip() or f"icacls exited {r.returncode}"
    except OSError as e:
        why = e.strerror
    if why is not None:
        with suppress(OSError):
            os.rmdir(d)
        raise TomoPalError(f"{d} cannot be opened to every user ({why}): {_shared_by_all(d)}")


def unwritable(path: Path, e: OSError) -> str:
    """Why lock `path` of a directory every user shares cannot be opened
    for writing, and what lets every user write it."""
    if os.name == "nt":
        how = f"an administrator runs `icacls {path.parent} /grant {EVERY_USER} /T`"
    else:
        how = f"its owner runs `chmod 666 {path}` or removes it"
    return f"{path} is not this user's to write ({e.strerror}): every user takes the locks in {path.parent}; {how}"


def shared(path: str, flags: int) -> int:
    """An `open` opener for a file of a directory every user writes in: no
    link is followed, and the file is every user's to open."""
    flags = (flags & ~os.O_CREAT) | getattr(os, "O_NOFOLLOW", 0)
    for _ in range(2):
        try:
            # Without O_CREAT: fs.protected_regular refuses it on another's file.
            return os.open(path, flags)
        except FileNotFoundError:
            pass
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        if os.name != "nt":
            os.fchmod(fd, 0o666)
        return fd
    return os.open(path, flags)


@contextmanager
def locked(
    path: str | os.PathLike[str],
    mode: str = "a",
    wait_s: float | None = None,
    encoding: str = "utf-8",
    opener: Callable[[str, int], int] | None = None,
    waiting: Callable[[], None] | None = None,
    heed: Callable[[], None] | None = None,
) -> Iterator[IO | None]:
    """`path` open in `mode` and locked: waited for for good with None, else
    None once `wait_s` passes with another holding it. `waiting` is called
    before a wait for good, and not where the lock is free; `heed` between
    its tries, and what it raises ends the wait."""
    with open(path, mode, encoding=encoding, opener=opener) as f:
        if wait_s is None:
            if waiting is None and heed is None:
                _wait(f)
            elif not _try(f):
                if waiting is not None:
                    waiting()
                if heed is None:
                    _wait(f)
                else:
                    while not _try(f):
                        heed()
                        time.sleep(0.05)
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


@contextmanager
def made(path: str | os.PathLike[str]) -> Iterator[IO]:
    """`path` made and locked for the block, which is how long its maker
    lives: one another can lock is a dead maker's, to `drop`. Made again
    where another locked it first, before its maker, and dropped it."""
    while True:
        with locked(path, "x") as f:
            try:
                ours = os.path.samestat(os.fstat(f.fileno()), os.stat(path))
            except FileNotFoundError:
                ours = False
            if ours:
                yield f
                return


def drop(path: str | os.PathLike[str], held: ExitStack) -> None:
    """`path`, a file of `made` locked in `held`, by its maker as it ends or
    by another once its maker is dead, removed and let go: removed first,
    so a maker that locks it next finds the name gone and makes it again.
    Windows removes no open file: there it is removed once let go, unless
    another has it open."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except PermissionError:
        held.close()
        with suppress(FileNotFoundError, PermissionError):
            os.unlink(path)
    held.close()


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
