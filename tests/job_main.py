"""`tomo-pal job <dir>` and `tomo-pal run` with the ops of jobops.py registered."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import jobops  # noqa: E402

from tomo_pal import jobs  # noqa: E402
from tomo_pal.cli import main  # noqa: E402
from tomo_pal.ops import REGISTRY  # noqa: E402

REGISTRY.update({o.name: o for o in jobops.OPS})
jobs.CANCEL_GRACE_S = 1.0
# `tomo-pal run` submits its jobs to this same entry point.
jobs.COMMAND = [sys.executable, str(Path(__file__).resolve()), "job"]
sys.exit(main())
