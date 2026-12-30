"""`project.READER` for the tests: each path it reads appended to the file
its first argument names; a file named crash.h5 kills it (a segfault on
POSIX; status 3 on Windows, whose fault dialog would hang it), hang.h5 hangs
it, ghost.h5 is told gone, and with a second argument "cut" every file's
attributes fail as h5py's do on ones cut short."""

import ctypes
import os
import sys
import time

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
        return {"marks": None, "why": None}
    return real(path)


def damaged(*_):
    raise RuntimeError("Error iterating over attributes (ran off end of input buffer while decoding)")


with open(log, "a", encoding="utf-8") as f:
    print("start", file=f)
project._found = found
if cut:
    dxchange.attrs = damaged
project._serve()
