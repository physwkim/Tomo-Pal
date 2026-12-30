"""Starting a process in place of this one: a job on the GPUs it took, the
GUI on another project.

TOMOXIDE_CUDA_DEVICES, the GPUs a process's CUDA may run on, is read where
the process starts (`dispatch.process_gpus`): a job names its GPUs there by
executing itself again.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import NoReturn
from pathlib import Path

from tomo_pal.project import Project

ENV = "TOMOXIDE_CUDA_DEVICES"


def existing(path: str | os.PathLike[str] | None) -> Project | None:
    """Project `path`, None when it does not exist yet. Raises what reading
    an existing project raises."""
    if path is None or not Path(path).exists():
        return None
    return Project.open(path)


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
