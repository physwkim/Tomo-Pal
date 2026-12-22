"""The map colours of BL7C's display rule: an energy map opens in `MAP`
(2026-12-21), and a figure shows it in coolwarm (napari's own: reduced blue,
oxidised red) and in two HSV ramps, side by side on one fixed scale
(2026-12-17). The ramps run at full saturation and
value with hue h = h0 x from hue 0 (red) at the scale's low end, x = 0 the
reduced end and 1 the oxidised: `hsv_r2g` (HSV 0 -> 0.33: reduced red ->
orange -> yellow -> oxidised green) and `hsv_r2b` (HSV 0 -> 0.67: reduced red
-> yellow -> green -> cyan -> oxidised blue). Red is the reduced end in these
two, the oxidised in coolwarm: a figure names its end colours. `register`
adds them to napari's colormaps, so a map layer (and the MCP's gui.view
`colormap`) can take them."""

from __future__ import annotations

import colorsys

import numpy as np

HSV_MAPS = {"hsv_r2g": 0.33, "hsv_r2b": 0.67}
MAP = "hsv_r2g"  # what an energy map opens in; its layer's controls give it another


def hsv_ramp(h0: float, n: int = 256) -> np.ndarray:
    """[n, 4] RGBA from the scale's low (reduced) end, hue 0 (red), to its
    high (oxidised) end, hue `h0`."""
    x = np.linspace(0.0, 1.0, n)
    rgb = np.array([colorsys.hsv_to_rgb(h0 * v, 1.0, 1.0) for v in x])
    return np.c_[rgb, np.ones(n)]


def register() -> None:
    """Add the two HSV ramps to napari's colormaps (again: no change)."""
    from napari.utils.colormaps import AVAILABLE_COLORMAPS, Colormap, ensure_colormap

    for name, h0 in HSV_MAPS.items():
        if name not in AVAILABLE_COLORMAPS:
            ensure_colormap(Colormap(hsv_ramp(h0), name=name, display_name=name))
