"""What the canvases draw. Qt has one platform a process and test_gui's
offscreen has no GL, so gl_render.py runs in a process of its own on xcb,
where DISPLAY has GLX."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
PROBE = """
from PySide6.QtGui import QGuiApplication, QOpenGLContext
app = QGuiApplication([])
raise SystemExit(0 if QOpenGLContext().create() else 1)
"""


def _has_glx(env: dict[str, str]) -> bool:
    """Whether Qt makes a GL context on xcb; a DISPLAY that never answers has none."""
    try:
        return subprocess.run([sys.executable, "-c", PROBE], env=env, capture_output=True, timeout=60).returncode == 0
    except subprocess.TimeoutExpired:
        return False


# PySide6 has xcb on Linux alone. Elsewhere a DISPLAY, which Windows users set
# for an X server, leaves the probe waiting on an error box nobody sees.
@pytest.mark.skipif(sys.platform != "linux", reason="xcb, Qt's platform with GLX, is Linux's")
def test_the_canvases_draw_with_gl():
    env = {**os.environ, "QT_QPA_PLATFORM": "xcb", "QT_API": "pyside6"}
    if "DISPLAY" not in env or not _has_glx(env):
        pytest.skip("DISPLAY has no GLX")
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(HERE / "gl_render.py")],
        env=env,
        cwd=HERE.parent,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
