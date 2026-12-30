"""`project.READER` for the tests: each path it reads appended to the file
its first argument names; a file named crash.h5 kills it (a segfault on
POSIX; status 3 on Windows, whose fault dialog would hang it), hang.h5 hangs
it, ghost.h5 is told gone, swap.h5 is replaced as it is read (the old file
kept as swap.h5.was), churn.h5 is written to as each read opens it, and with a second argument "cut" every file's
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
    if path.endswith("churn.h5"):
        # Written to each time it is opened.
        opened = h5py.File

        def touching(name, *a, **k):
            f = opened(name, *a, **k)
            os.utime(name, ns=(time.time_ns(), time.time_ns() + 10**9 * len(seen)))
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


def damaged(*_):
    raise RuntimeError("Error iterating over attributes (ran off end of input buffer while decoding)")


with open(log, "a", encoding="utf-8") as f:
    print("start", file=f)
project._found = found
if cut:
    dxchange.attrs = damaged
project._serve()
