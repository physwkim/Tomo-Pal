"""BL7C laminography reconstruction on tomoxide."""

import os
import sys

# Windows looks for an extension's DLLs nowhere on PATH: a core built with CUDA
# finds cudart and cufft only here, the toolkit's in bin up to CUDA 12, bin\x64
# from 13, or a conda environment's, which a built package installs them into.
if os.name == "nt":
    _dirs = [os.path.join(sys.prefix, "Library", "bin")]
    if "CUDA_PATH" in os.environ:
        _dirs += [os.path.join(os.environ["CUDA_PATH"], d) for d in (r"bin\x64", "bin")]
    for _p in _dirs:
        if os.path.isdir(_p):
            os.add_dll_directory(_p)

from tomo_pal._core import Refused, TomoPalError  # noqa: E402


class Exists(Refused):
    """Refused for `what` a call would write, which exists: the refusal the
    same call with overwrite answers."""

    def __init__(self, what: str, field: str | None = None):
        self.what = what
        super().__init__((f"{field}: " if field else "") + f"{what} exists; pass overwrite to replace it")


__all__ = ["TomoPalError", "Refused", "Exists"]
