"""`project.READER` for the tests: each path it reads appended to the file
its first argument names; a file named crash.h5 kills it (a segfault on
POSIX; status 3 on Windows, whose fault dialog would hang it), hang.h5 hangs
it, ghost.h5 is told gone, swap.h5 is replaced as it is read (the old file
kept as swap.h5.was), churn.h5 is written to as each read opens it,
once.h5 as the first does, flee.h5 as the first does and is gone after the
second, and with a second argument "cut" every file's
attributes fail as h5py's do on ones cut short."""

import ctypes
import json
import os
import sys
import time

import h5py

from tomo_pal import dxchange, project

log, cut = sys.argv[1], sys.argv[2:] == ["cut"]
real = project._found


def found(path):
    with open(log, "a", encoding="utf-8") as f:
        print(path, file=f)
    if path.endswith("crash.h5"):
        if os.name == "posix":
            ctypes.string_at(0)
        os._exit(3)
    if path.endswith("hang.h5"):
        time.sleep(600)
    if path.endswith("ghost.h5"):
        return {"marks": None, "why": None, "stat": None}
    if path.endswith(("churn.h5", "once.h5", "flee.h5")):
        # Written to each time it is opened, or the first time; flee.h5 is gone once read again.
        opened = h5py.File

        def touching(name, *a, **k):
            f = opened(name, *a, **k)
            if name.endswith("flee.h5") and seen:
                return _Gone(f, name)
            if name.endswith("churn.h5") or not seen:
                os.utime(name, ns=(time.time_ns(), time.time_ns() + 10**9 * (len(seen) + 1)))
            seen.append(name)
            return f

        seen = []
        project.h5py.File = touching
    if path.endswith("swap.h5"):
        # Another file put there as it is read.
        os.replace(path, path + ".was")
        with h5py.File(path, "w") as f:
            f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "new"})
    return real(path)


class _Gone:
    """File `f` of `name`, which goes once it is closed."""

    def __init__(self, f, name):
        self.f, self.name = f, name

    def __enter__(self):
        return self.f.__enter__()

    def __exit__(self, *exc):
        self.f.__exit__(*exc)
        os.unlink(self.name)


def damaged(*_):
    raise RuntimeError("Error iterating over attributes (ran off end of input buffer while decoding)")


with open(log, "a", encoding="utf-8") as f:
    print("start", file=f)
project._found = found
if cut:
    dxchange.attrs = damaged
project._serve()
