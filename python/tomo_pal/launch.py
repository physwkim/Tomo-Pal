"""Starting a process that runs GPU ops (the GUI, the MCP server, `tomo-pal run`).

tomoxide reads TOMOXIDE_CUDA_DEVICES on every call and nothing may set it in a
running process (`dispatch.process_gpu`), so a launcher that finds it unset
puts the project's GPU there by executing itself again.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from typing import NoReturn
from pathlib import Path

from tomo_pal import gpus
from tomo_pal.project import Gpu, Project

ENV = "TOMOXIDE_CUDA_DEVICES"


def open_or_pin(path: str | os.PathLike[str] | None) -> Project | None:
    """Project `path`, None when it does not exist yet, with this process
    re-executed on its interactive GPU unless TOMOXIDE_CUDA_DEVICES already
    names the GPUs. A project still to be created pins the GPU it will be
    created with. Raises what reading an existing project raises."""
    if path is None:
        return None
    project = Project(path) if Path(path).exists() else None
    pin(lambda: (project.data.gpu if project else Gpu()).interactive)
    return project


def pin(gpu: Callable[[], int]) -> None:
    """This process re-executed on GPU `gpu()`, as `device` names it, unless
    TOMOXIDE_CUDA_DEVICES already names the GPUs or `device` is None."""
    if ENV in os.environ or (d := device(gpu())) is None:
        return
    replace([sys.executable, *sys.orig_argv[1:]], {**os.environ, ENV: str(d)})


def device(card: int) -> int | None:
    """The CUDA device `pin` names GPU `card` by; None where CUDA shows this
    process none, as on a machine without NVIDIA's driver, where it runs on
    the CPU. Refused for a card CUDA does not show it."""
    return gpus.device(card) if gpus.devices() else None


def replace(argv: list[str], env: dict[str, str]) -> NoReturn:
    """This process replaced by `argv`, run in `env`. On Windows it runs as a
    child this process waits for and exits with: Windows's exec ends this
    process, which whoever started it (an MCP client on its pipes) takes for
    its end, and joins the arguments unquoted, splitting a path at a space."""
    if os.name == "nt":
        sys.exit(subprocess.call(argv, env=env))
    os.execve(argv[0], argv, env)


def handover(argv: list[str], env: dict[str, str]) -> NoReturn:
    """`argv` run in `env` in place of this process, its work done: replaced
    by it on POSIX; on Windows started apart, as this process ends at once,
    the threads it left with it as an exec ends them."""
    # pythonw has neither.
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.flush()
    if os.name == "nt":
        subprocess.Popen(argv, env=env)
        os._exit(0)
    os.execve(argv[0], argv, env)
