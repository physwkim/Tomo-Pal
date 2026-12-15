"""What an agent may do to the window through `tomo_pal.remote`: show a
tab, select a project tree item, set a viewer's camera, set a graph's limits,
show another process's op result, and work what its user does: the controls
(`gui.controls`), a click or a drag on a viewer, its sliders and layers, a
click on a graph and its markers; and see the window as a picture. Each
command runs on the Qt thread and returns what it left."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
from napari.layers import Image, Shapes
from napari.utils.colormaps import AVAILABLE_COLORMAPS
from silx.gui import qt
from silx.gui.plot import PlotWidget
from silx.gui.plot.items import MarkerBase
from silx.gui.plot.PlotEvents import prepareMarkerSignal, prepareMouseSignal
from silx.gui.utils.concurrent import submitToQtMainThread
from vispy.app.canvas import MouseEvent

from tomo_pal import TomoPalError, remote
from tomo_pal.artifacts import load_h5
from tomo_pal.gui import controls as ctl
from tomo_pal.gui.viewer import Viewer
from tomo_pal.ops.registry import REGISTRY


def _tab(win, tab: str):
    t = win.tabs.get(tab)
    if t is None:
        raise TomoPalError(f"no tab {tab}; tabs: {', '.join(win.tabs)}")
    return t


def _viewer(win, tab: str, viewer: str) -> Viewer:
    t = _tab(win, tab)
    v = next((v for v in t.viewers if v.model.title == viewer), None)
    if v is None:
        raise TomoPalError(f"{tab} has no viewer {viewer}; viewers: {', '.join(v.model.title for v in t.viewers)}")
    if not v.model.layers:
        raise TomoPalError(f"{tab}'s viewer {viewer} shows nothing yet")
    return v


def _graph(win, tab: str, graph: str) -> PlotWidget:
    t = _tab(win, tab)
    p = t.graphs.get(graph)
    if p is None:
        raise TomoPalError(f"{tab} has no graph {graph}; graphs: {', '.join(t.graphs)}")
    if not p.getItems():
        raise TomoPalError(f"{tab}'s graph {graph} shows nothing yet")
    return p


def state(win) -> dict[str, Any]:
    """The tab shown, the group, scan and volume in view, and each tab's
    viewers and graphs."""
    return {
        "tab": win.current_tab().NAME,
        "context": {"group": win.group, "tag": win.tag, "volume": win.volume},
        "tabs": {
            name: {"viewers": [v.model.title for v in t.viewers], "graphs": list(t.graphs)}
            for name, t in win.tabs.items()
            if win.shown(name)
        },
    }


def show_tab(win, tab: str) -> dict[str, Any]:
    if not win.show_tab(_tab(win, tab).NAME):
        raise TomoPalError(f"tab {tab} is hidden: the project offers none of its ops")
    return state(win)


def select(win, kind: str, value: str) -> dict[str, Any]:
    """Select `kind` `value` in the project tree as the user's click does."""
    keys = win.tree.keys(kind)
    if value not in keys:
        raise TomoPalError(f"the project tree has no {kind} {value}; {kind}s: {', '.join(keys)}")
    win.tree.pick((kind, value))
    return state(win)


def view(
    win,
    tab: str,
    viewer: str,
    zoom: float | None = None,
    center: list[float] | None = None,
    angles: list[float] | None = None,
    fit: bool = False,
    mode: str | None = None,
    display: int | None = None,
    grid: bool | None = None,
    order: list[int] | None = None,
) -> dict[str, Any]:
    """The camera, after what the viewer's own buttons set: what a left
    drag does, 2D or 3D, its layers side by side, its axes' order."""
    v = _viewer(win, tab, viewer)
    dims, modes = v.model.dims, {"zoom": v.zoom_mode, "pan": v.pan_mode}
    if mode is not None:
        if mode not in modes:
            raise TomoPalError(f"no mode {mode}; modes: {', '.join(modes)}")
        modes[mode].click()
    if display is not None:
        if display not in (2, 3):
            raise TomoPalError(f"display takes 2 or 3, not {display}")
        dims.ndisplay = display
    if grid is not None:
        v.model.grid.enabled = grid
    if order is not None:
        if sorted(order) != list(range(dims.ndim)):
            raise TomoPalError(f"order takes the axes 0 to {dims.ndim - 1}, each once, not {order}")
        dims.order = tuple(order)
    return {
        **v.look(zoom, center, angles, fit),
        "mode": "pan" if v.pan_mode.isChecked() else "zoom",
        "display": dims.ndisplay,
        "grid": v.model.grid.enabled,
        "order": list(dims.order),
    }


def graph(
    win,
    tab: str,
    graph: str,
    x: list[float] | None = None,
    y: list[float] | None = None,
    reset: bool = False,
    x_log: bool | None = None,
    y_log: bool | None = None,
    grid: bool | None = None,
) -> dict[str, Any]:
    p = _graph(win, tab, graph)
    axes = {"x": p.getXAxis(), "y": p.getYAxis()}
    for k, log in (("x", x_log), ("y", y_log)):
        if log is not None:
            axes[k].setScale("log" if log else "linear")
    if grid is not None:
        p.setGraphGrid(grid)
    if reset:
        p.resetZoom()
    if x is not None:
        p.getXAxis().setLimits(*x)
    if y is not None:
        p.getYAxis().setLimits(*y)
    return {
        **{k: list(a.getLimits()) for k, a in axes.items()},
        **{f"{k}_log": a.getScale() == "log" for k, a in axes.items()},
        "grid": p.getGraphGrid() is not None,
    }


def _shown(win, tab: str) -> None:
    """Tab `tab` shown: the mouse and the layers are worked on what is seen."""
    if not win.show_tab(tab):
        raise TomoPalError(f"tab {tab} is hidden: the project offers none of its ops")


def _shown_viewer(win, tab: str, viewer: str) -> Viewer:
    v = _viewer(win, tab, viewer)
    _shown(win, tab)
    return v


def _layers(v: Viewer) -> dict[str, Any]:
    dims = v.model.dims
    out = []
    for layer in v.model.layers:
        one: dict[str, Any] = {"name": layer.name, "visible": layer.visible}
        if isinstance(layer, Image):
            one["shape"] = list(layer.data.shape)
            one["contrast_limits"] = [float(c) for c in layer.contrast_limits]
            one |= {"opacity": layer.opacity, "gamma": layer.gamma, "colormap": layer.colormap.name}
        elif isinstance(layer, Shapes):
            one["mode"] = str(layer.mode)
            rects = (d for d, t in zip(layer.data, layer.shape_type) if t == "rectangle")
            one["rectangles"] = [[float(c) for c in (*d[:, -2:].min(0), *d[:, -2:].max(0))] for d in rects]
        out.append(one)
    sliders = list(dims.not_displayed)
    return {
        # The sliders: the axes not drawn, each at its step of its count.
        "step": [int(dims.current_step[a]) for a in sliders],
        "steps": [int(dims.nsteps[a]) for a in sliders],
        "layers": out,
    }


def layers(
    win,
    tab: str,
    viewer: str,
    step: list[int] | None = None,
    layer: str | None = None,
    visible: bool | None = None,
    contrast_limits: list[float] | None = None,
    rectangles: list[list[float]] | None = None,
    opacity: float | None = None,
    gamma: float | None = None,
    colormap: str | None = None,
) -> dict[str, Any]:
    v = _shown_viewer(win, tab, viewer)
    model, what = v.model, f"{tab}'s viewer {viewer}"
    if step is not None:
        sliders = list(model.dims.not_displayed)
        counts = [int(model.dims.nsteps[a]) for a in sliders]
        if len(step) != len(sliders) or not all(0 <= s < n for s, n in zip(step, counts)):
            raise TomoPalError(f"{what} has {len(sliders)} sliders of {counts} steps, from 0: not {step}")
        for a, s in zip(sliders, step):
            model.dims.set_current_step(a, s)
    image = {"contrast_limits": contrast_limits, "opacity": opacity, "gamma": gamma, "colormap": colormap}
    asked = {"visible": visible, "rectangles": rectangles, **image}
    if layer is None:
        given = [k for k, val in asked.items() if val is not None]
        if given:
            raise TomoPalError(f"name the layer to set {given[0]} of")
        return _layers(v)
    if layer not in model.layers:
        raise TomoPalError(f"{what} has no layer {layer}; layers: {', '.join(lay.name for lay in model.layers)}")
    lay = model.layers[layer]
    if visible is not None:
        lay.visible = visible
    given = [k for k, val in image.items() if val is not None]
    if given and not isinstance(lay, Image):
        raise TomoPalError(f"{what}'s layer {layer} is no image: it has no {given[0]}")
    if contrast_limits is not None:
        lo, hi = contrast_limits
        if not lo < hi:
            raise TomoPalError(f"contrast limits are [low, high], not {contrast_limits}")
        lay.contrast_limits = (lo, hi)
    if opacity is not None:
        if not 0 <= opacity <= 1:
            raise TomoPalError(f"opacity is 0 to 1, not {opacity}")
        lay.opacity = opacity
    if gamma is not None:
        if not gamma > 0:
            raise TomoPalError(f"gamma is above 0, not {gamma}")
        lay.gamma = gamma
    if colormap is not None:
        if colormap not in AVAILABLE_COLORMAPS:
            raise TomoPalError(f"no colormap {colormap}; colormaps: {', '.join(AVAILABLE_COLORMAPS)}")
        lay.colormap = colormap
    if rectangles is not None:
        if not isinstance(lay, Shapes):
            raise TomoPalError(f"{what}'s layer {layer} holds no shapes")
        if any(len(r) != 4 for r in rectangles):
            raise TomoPalError("a rectangle is [y0, x0, y1, x1] in data pixels")
        lay.selected_data = set(range(len(lay.data)))
        lay.remove_selected()
        if rectangles:
            lay.add_rectangles([np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]]) for y0, x0, y1, x1 in rectangles])
    return _layers(v)


_BUTTONS = {"left": 1, "right": 2, "middle": 3}
_MOVES = 8  # the moves a drag is made of


def click(
    win,
    tab: str,
    viewer: str,
    at: list[float],
    to: list[float] | None = None,
    double: bool = False,
    button: str = "left",
) -> dict[str, Any]:
    """The mouse pressed at data pixel `at` [y, x] of the viewer and released
    there, or at `to`, as its user's is: through the canvas, so whatever
    hears a click or a drag there does."""
    v = _shown_viewer(win, tab, viewer)
    what = f"{tab}'s viewer {viewer}"
    if v.model.dims.ndisplay != 2:
        raise TomoPalError(f"{what} is in 3D: a click names no data pixel there")
    if button not in _BUTTONS:
        raise TomoPalError(f"no button {button}; buttons: {', '.join(_BUTTONS)}")
    if double and to is not None:
        raise TomoPalError("a double click is not dragged")
    canvas = v.qt_viewer.canvas
    to_canvas = canvas.view.transform * canvas.view.scene.transform
    width, height = canvas.view.size  # the view box the transform maps into

    def pixel(p: list[float]) -> np.ndarray:
        y, x = p
        px = np.asarray(to_canvas.map([x, y])[:2], float)
        if not (0 <= px[0] < width and 0 <= px[1] < height):
            raise TomoPalError(f"[{y}, {x}] is outside what {what} shows: zoom or center it with gui_view first")
        return px

    a, b, n = pixel(at), pixel(to if to is not None else at), _BUTTONS[button]
    if double:
        canvas._on_mouse_double_click(MouseEvent("mouse_double_click", pos=a, button=n))
        return _layers(v)
    press = MouseEvent("mouse_press", pos=a, button=n)
    canvas._on_mouse_press(press)
    if to is not None:
        for i in range(1, _MOVES + 1):
            pos = a + (b - a) * i / _MOVES
            canvas._on_mouse_move(MouseEvent("mouse_move", pos=pos, button=n, press_event=press))
    canvas._on_mouse_release(MouseEvent("mouse_release", pos=b, button=n, press_event=press))
    return _layers(v)


def _markers(p: PlotWidget) -> dict[str, Any]:
    marks = [m for m in p.getItems() if isinstance(m, MarkerBase)]
    return {"markers": [{"name": m.getName(), "x": m.getXPosition(), "draggable": m.isDraggable()} for m in marks]}


def _shown_graph(win, tab: str, graph: str) -> PlotWidget:
    p = _graph(win, tab, graph)
    _shown(win, tab)
    return p


def graph_click(win, tab: str, graph: str, x: float, y: float | None = None) -> dict[str, Any]:
    """A left click at data (x, y) of the graph, as its user's; at mid height without `y`."""
    p = _shown_graph(win, tab, graph)
    px = p.dataToPixel(x, y)
    if px is None:
        at = x if y is None else [x, y]
        raise TomoPalError(f"{at} is outside what {tab}'s graph {graph} shows: zoom it with gui_graph first")
    x, y = p.pixelToData(*px, check=False)
    p.sigPlotSignal.emit(prepareMouseSignal("mouseClicked", "left", x, y, *px))
    return _markers(p)


def graph_marker(win, tab: str, graph: str, marker: str | None = None, x: float | None = None) -> dict[str, Any]:
    """The graph's markers; draggable marker `marker` dragged to `x` first."""
    p = _shown_graph(win, tab, graph)
    if marker is None:
        return _markers(p)
    what = f"{tab}'s graph {graph}"
    m = next((m for m in p.getItems() if isinstance(m, MarkerBase) and m.getName() == marker), None)
    if m is None:
        names = ", ".join(k["name"] for k in _markers(p)["markers"])
        raise TomoPalError(f"{what} has no marker {marker}; markers: {names}")
    if not m.isDraggable():
        raise TomoPalError(f"{what}'s marker {marker} is not dragged")
    if x is None:
        raise TomoPalError("give the x to drag the marker to")
    m.setPosition(x, m.getYPosition())
    at = (m.getXPosition(), m.getYPosition() or 0)  # where its constraint let it rest
    p.sigPlotSignal.emit(prepareMarkerSignal("markerMoved", "left", marker, "marker", True, False, at))
    return _markers(p)


def screenshot(win, window: str | None = None) -> dict[str, Any]:
    """The main window as its user sees it, or its open dialog titled
    `window`: {png (base64), width, height, windows}."""
    others = {
        w.windowTitle(): w for w in win.findChildren(qt.QWidget) if w.isWindow() and w.isVisible() and w.windowTitle()
    }
    if window is not None and window not in others:
        raise TomoPalError(f"no open dialog {window}; open: {', '.join(others) or 'none'}")
    shot = (win if window is None else others[window]).grab()
    data = qt.QByteArray()
    buffer = qt.QBuffer(data)
    buffer.open(qt.QIODevice.WriteOnly)
    shot.save(buffer, "PNG")
    return {
        "png": base64.b64encode(bytes(data)).decode(),
        "width": shot.width(),
        "height": shot.height(),
        "windows": list(others),
    }


def show(win, op: str, params: dict[str, Any], result: dict[str, Any], arrays: str | None) -> bool:
    """Op `op`'s result `result` on `params`, with the arrays in file `arrays`,
    shown as the window's own call's is (`remote.show`): whether a tab shows it."""
    r = REGISTRY[op].result.model_validate(result)
    if arrays is not None:
        r.with_arrays(**load_h5(arrays)[1])
    return win.show_call(op, params, r)


def controls(win, scope: str) -> dict[str, Any]:
    return ctl.Scope(win, scope).state()


def set_(win, scope: str, control: str, value: Any, answers: list[Any] | None = None) -> dict[str, Any]:
    asked = ctl.set_(ctl.Scope(win, scope), control, value, answers or [])
    # What it left: it may have shown or hidden controls.
    return {"asked": asked, **ctl.Scope(win, scope).state()}


def press(win, scope: str, control: str, answers: list[Any] | None = None) -> dict[str, Any]:
    asked = ctl.press(ctl.Scope(win, scope), control, answers or [])
    return {"asked": asked, **ctl.Scope(win, scope).state()}


def table(
    win,
    scope: str,
    table: str,
    select: list[int] | None = None,
    check: list[int] | None = None,
    cell: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return ctl.table(ctl.Scope(win, scope), table, select, check, cell)


COMMANDS = {
    "state": state,
    "show_tab": show_tab,
    "select": select,
    "view": view,
    "graph": graph,
    "show": show,
    "controls": controls,
    "set": set_,
    "press": press,
    "table": table,
    "layers": layers,
    "click": click,
    "graph_click": graph_click,
    "graph_marker": graph_marker,
    "screenshot": screenshot,
}


def serve(win) -> remote.Server:
    """The window's commands served on its project's socket."""

    def handle(cmd: str, args: dict[str, Any]) -> Any:
        fn = COMMANDS.get(cmd)
        if fn is None:
            raise TomoPalError(f"unknown command {cmd}; commands: {', '.join(COMMANDS)}")
        call, wait = submitToQtMainThread(fn, win, **args), remote.TIMEOUT_S
        try:
            return call.result(wait)
        except TimeoutError:
            if call.cancel():
                raise TomoPalError(f"the GUI was busy for {wait:g} s: {cmd} was not run") from None
            if call.running():
                raise TomoPalError(f"{cmd} still runs in the GUI after {wait:g} s: see what it left before asking again") from None
        # Ended as the wait did, or raised TimeoutError itself.
        return call.result()

    return remote.Server(win.project.path, handle)
