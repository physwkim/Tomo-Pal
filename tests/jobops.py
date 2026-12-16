"""Job ops for test_jobs, registered in the test process by its fixture and
in the job process by job_main.py."""

import hashlib
import subprocess
import sys
import time
from pathlib import Path

from pydantic import Field

from tomo_pal import project
from tomo_pal.artifacts import staged, written
from tomo_pal.ops.registry import OptInPath, OptOutPath, OutputParams, Params, Result, build


class StepsParams(OutputParams):
    n: int = 3
    dt: float = Field(0.05, ge=0)
    fail_at: int | None = None
    child: bool = False  # start SLEEP as the job's child; its pid in out.child
    child_step: bool = False  # first wait on SLEEP, failing if it fails; its pid in out.child
    reserved: float = 0.0  # a share reported at once before the steps, as recon ops reserve one
    say: str = ""  # printed to out.log first
    note: bool = False  # commit the project file once the steps are done
    pinned: bool = False  # its part cannot be removed, as Windows keeps one a writer holds open
    src: OptInPath = None  # a file it is to read
    gpus_used: int = 8  # the GPUs a test.wide_steps job can use
    out: OptOutPath = None


# A minute's sleep on every platform.
SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


class StepsResult(Result):
    n: int
    gpus: list[int]
    child: int | None


def _steps(ctx, p):
    """Sleep `dt` `n` times, reporting progress after each, while writing `out`."""
    if p.say:
        print(p.say, flush=True)
    with written(p.out) as part:
        part.write_text("")
        if p.pinned:
            unlink = Path.unlink

            def held_open(path, missing_ok=False):
                if path == part:
                    raise PermissionError(13, "The process cannot access the file", str(path))
                unlink(path, missing_ok=missing_ok)

            Path.unlink = held_open
        child = subprocess.Popen(SLEEP).pid if p.child else None
        if child:
            Path(p.out + ".child").write_text(str(child))
        if p.child_step:
            proc = subprocess.Popen(SLEEP)
            Path(p.out + ".child").write_text(str(proc.pid))
            if proc.wait() != 0:
                raise RuntimeError(f"sleep exited {proc.returncode}")
        if p.reserved:
            ctx.progress(p.reserved, "reserved")
        for i in range(p.n):
            if i == p.fail_at:
                raise RuntimeError(f"failed at step {i}")
            time.sleep(p.dt)
            ctx.progress(p.reserved + (1 - p.reserved) * (i + 1) / p.n, f"step {i + 1}")
        part.write_text(str(p.n))
    if p.note:
        ctx.project.commit(lambda f: None)
    return StepsResult(n=p.n, gpus=ctx.gpus, child=child, artifacts=[p.out])


def _held(ctx, p):
    """Replace `out` in a commit that sleeps before it writes its record."""
    project._write = lambda *_: time.sleep(60)
    with staged(p.out) as part:
        part.write_text("new")
        ctx.project.commit(lambda f: None, {Path(p.out): part})
    return StepsResult(n=p.n, gpus=ctx.gpus, child=None, artifacts=[p.out])


class BusyParams(Params):
    n: int  # rounds of a hash: no signal is handled inside it


def _busy(ctx, p):
    """Hash `n` rounds in one native call."""
    ctx.progress(0.0, "busy")
    hashlib.pbkdf2_hmac("sha256", b"", b"", p.n)
    return Result()


def _out(p, _):
    return {"out": f"artifacts/steps{p.n}.txt"}


OPS = [
    build("test.steps", cost="job", params=StepsParams, result=StepsResult, fn=_steps, default_out=_out, scans=()),
    build("test.held", cost="job", params=StepsParams, result=StepsResult, fn=_held, default_out=_out, scans=()),
    build("test.gpu_steps", cost="job", params=StepsParams, result=StepsResult, fn=_steps, gpu=True,
          default_out=_out, scans=()),
    build("test.wide_steps", cost="job", params=StepsParams, result=StepsResult, fn=_steps, gpu=True,
          default_out=_out, scans=(), max_gpus=lambda p, project: p.gpus_used),
    build("test.open_steps", cost="job", params=StepsParams, result=StepsResult, fn=_steps, default_out=_out,
          scans=(), open_ended=True),
    build("test.busy", cost="interactive", params=BusyParams, result=Result, fn=_busy, scans=()),
]
