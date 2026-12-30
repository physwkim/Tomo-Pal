"""The map colours of BL7C's display rule: coolwarm beside two HSV ramps
from hue 0 (red) at the low, reduced end to hue h0 at the oxidised, full
saturation and value (BL7C's cmap3.py)."""

import numpy as np
from napari.utils.colormaps import AVAILABLE_COLORMAPS

from tomo_pal.gui import colormaps


def test_the_two_hsv_map_colours_run_from_red_at_the_low_end_to_their_hue():
    g, b = colormaps.hsv_ramp(0.33), colormaps.hsv_ramp(0.67)
    assert np.allclose(g[0], [1, 0, 0, 1]) and np.allclose(b[0], [1, 0, 0, 1])  # low (reduced) end: red
    assert np.allclose(g[-1, :3], [0.02, 1, 0], atol=0.01) and np.allclose(b[-1, :3], [0.02, 0, 1], atol=0.01)  # green, blue
    assert np.allclose(g[128, :3], [1, 1, 0], atol=0.03)  # halfway, hue 0.165: yellow
    mid = colormaps.hsv_ramp(0.67, n=3)[1, :3]  # hue 0.335: green
    assert np.allclose(mid, [0, 1, 0.01], atol=0.02)
    assert (g[:, :3].max(1) == 1).all() and (b[:, :3].max(1) == 1).all()  # full value all along


def test_the_ramps_are_napari_colormaps_once_registered():
    colormaps.register()
    colormaps.register()  # again: no change
    assert {"hsv_r2g", "hsv_r2b"} <= set(AVAILABLE_COLORMAPS)
    assert np.allclose(AVAILABLE_COLORMAPS["hsv_r2b"].map(np.array([0.0, 1.0])), [[1, 0, 0, 1], [0.02, 0, 1, 1]], atol=0.01)
