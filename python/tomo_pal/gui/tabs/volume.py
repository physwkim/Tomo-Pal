"""Volume: a final volume sliced three ways, the disk every projection saw,
the focus of every slice to read the z band from, and the 3D view."""

from __future__ import annotations

import contextlib
import io
from datetime import datetime
from pathlib import Path

import dask.array as da
import h5py
import numpy as np
from PIL import Image
from silx.gui import qt

from tomo_pal import Refused, TomoPalError, scans, units
from tomo_pal.gui.tabs.base import BAD, GOOD, WARN, Tab, badge, button, spin
from tomo_pal.gui.text import esc
from tomo_pal.jobs import JobState
from tomo_pal.mcp import figures
from tomo_pal.ops.registry import Result
from tomo_pal.ops.volume import Unheld, data, provenance, tilt_of
from tomo_pal.project import Group
from tomo_pal.render import window

# What each rendering draws along a ray; None draws the voxels themselves.
RENDERING = {
    "mip": np.max,
    "attenuated_mip": np.max,
    "translucent": None,
    "iso": None,
    "average": np.mean,
    "minip": np.min,
}
# The axes each viewer's slider and plane are: the volume's [z, y, x] transposed.
VIEWS = {"z": (0, 1, 2), "y": (1, 0, 2), "x": (2, 0, 1)}


def lazy(d: np.ndarray | h5py.Dataset | Unheld):
    """A mapped volume as it is; a chunked h5 one read a slice at a time; an
    unheld one read whole, the views then holding nothing of its file."""
    if isinstance(d, Unheld):
        return np.asarray(d)
    return d if isinstance(d, np.ndarray) else da.from_array(d, chunks=(1, *d.shape[1:]))


def binned(path: Path) -> Path | None:
    """The volume the 3D view loads for `path`: itself when binned already,
    else its `export.bin` sibling when made."""
    if "binned_from" in provenance(path):
        return path
    sib = path.with_name(f"{path.stem}_binned.h5")
    return sib if sib.exists() else None


def window3d(d: np.ndarray, rendering: str) -> tuple[float, float]:
    """The window of what `rendering` draws of `d` seen down z, as the 3D view
    resets to: its projection, or its middle slice when it draws the voxels."""
    ray = RENDERING[rendering]
    return window(d[len(d) // 2] if ray is None else ray(d, axis=0))


def _fill(v, name: str, shapes: list[np.ndarray], kind: str) -> None:
    """Shapes layer `name` of viewer `v` holding `shapes`, each a `kind`."""
    v.model.layers[name].data = [(a, kind) for a in shapes]


class VolumeTab(Tab):
    NAME = "Volume"
    default_op = "volume.focus_by_z"

    def __init__(self, win):
        super().__init__(win)
        self.on_result("volume.valid_fov", lambda p, r: self._show_fov(r), channel="volume-fov")
        self.on_result("volume.focus_by_z", self._show_focus, channel="volume-focus")
        self.on_done("export.bin", self._binned)
        self.views = {
            "z": self.viewer("z slice"),
            "y": self.viewer("xz", docked=False),
            "x": self.viewer("yz", docked=False),
        }
        self.view3d = self.viewer("3D")
        self.view3d.model.dims.ndisplay = 3
        self.info = qt.QLabel(wordWrap=True, textFormat=qt.Qt.RichText)
        self.fov = qt.QLabel(wordWrap=True)
        self.plot = self.graph(
            "focus by z", "slice z", "focus", empty="Focus by z draws each slice's focus here"
        )
        self.plot.sigPlotSignal.connect(self._marker_moved)
        aux = qt.QSplitter(qt.Qt.Vertical)
        aux.addWidget(self.views["y"])
        aux.addWidget(self.views["x"])
        slices = qt.QSplitter(qt.Qt.Horizontal)
        slices.addWidget(self.views["z"])
        slices.addWidget(aux)
        slices.setSizes([700, 500])
        # The focus plot is read with the planes; the 3D view takes its page whole.
        page = qt.QSplitter(qt.Qt.Vertical)
        page.addWidget(slices)
        page.addWidget(self.plot)
        page.setSizes([750, 200])
        self.pages = qt.QTabWidget()
        self.pages.addTab(page, "Slices")
        self.pages.addTab(self.view3d, "3D")
        self.pages.currentChanged.connect(self._page)
        layout = qt.QVBoxLayout(self)
        layout.addWidget(self.info)
        layout.addWidget(self.fov)
        layout.addWidget(self.pages, 1)
        self.path: Path | None = None
        self._file: tuple | None = None  # `volume_file` of the one shown
        self.shape: tuple[int, int, int] | None = None
        self.at = [0, 0, 0]  # (z, y, x) the three planes cross at
        self._fov: Result | None = None  # kept: "focus", the focus by z drawn
        self._syncing = False
        for axis, v in self.views.items():
            v.model.dims.events.current_step.connect(lambda e, axis=axis: self._stepped(axis))
            # The cross's alone: napari's own zooms in.
            v.model.mouse_double_click_callbacks[:] = [lambda m, ev, axis=axis: self._clicked(axis, ev)]

        band = self.section("z band")
        self.step = spin(1, 64, 4)
        band.addRow("every n-th slice", self.step)
        band.addRow(button("Focus by z", self.focus))
        self.z0, self.z1 = spin(0, 0), spin(0, 0)
        for s in (self.z0, self.z1):
            s.valueChanged.connect(self._band_edited)
        band.addRow("first slice", self.z0)
        band.addRow("last slice", self.z1)
        band.addRow(button("Decide z band", self.decide_band, "the slices above, inclusive, for the group"))
        view3d = self.section("3D")
        self.rendering = qt.QComboBox()
        self.rendering.addItems(list(RENDERING))
        self.rendering.currentTextChanged.connect(self._render)
        self.depiction = qt.QComboBox()
        self.depiction.addItems(("volume", "plane"))
        self.depiction.currentTextChanged.connect(lambda t: self._set3d(depiction=t))
        view3d.addRow("rendering", self.rendering)
        view3d.addRow("depiction", self.depiction)
        view3d.addRow(button("Bin 2×2×2 for 3D", self.bin, "export.bin of this volume (job)"))
        snap = self.section("Snapshot")
        snap.addRow(button("Save the view", self.snapshot, "the shown canvas as a PNG under artifacts/figures"))
        self.panel.addStretch(1)

    # Volume ----------------------------------------------------------------

    def on_context(self) -> None:
        super().on_context()
        vol = self.win.volume
        path = None if vol is None else self.project.work_dir / vol
        file = self.volume_file()
        if file == self._file:
            return
        self._file = file
        self.path = path
        # Of the same params when the file was rewritten, and no longer its.
        self.keep("focus", {}, None)
        self.runner.supersede("volume-focus")
        self.shape = None  # no plane follows the sliders until the layers exist
        self._fov = None
        self.plot.clear()
        self.fov.clear()
        for v in (*self.views.values(), self.view3d):
            v.clear()
        if path is None:
            self.info.setText("Pick a volume in the project tree.")
            return
        try:
            d = data(path)
            prov = provenance(path)
        except (TomoPalError, OSError) as e:
            self.info.setText(f"{esc(vol)}: {esc(e)}")
            self.path = None
            return
        nz, ny, nx = d.shape
        mid = np.asarray(d[nz // 2], dtype=np.float32)
        w = window(mid)
        src = lazy(d)
        # The overlays are refilled, never re-added: adding or removing a
        # layer moves the slider.
        for axis, v in self.views.items():
            v.model.add_image(src.transpose(VIEWS[axis]), name=vol, contrast_limits=w, colormap="gray")
            v.add_outlines(name="fov", edge_color="cyan", face_color="transparent")
            v.add_outlines(name="cross", edge_color="yellow")
        self.shape = d.shape
        self.at = [nz // 2, ny // 2, nx // 2]
        shown = {"tag": "tag {}", "bin": "bin {}", "center_px": "center {:.2f} px"}
        parts = [f.format(prov[k]) for k, f in shown.items() if k in prov]
        with contextlib.suppress(Refused):
            parts.append(units.beam(tilt_of(prov)))
        what = ", ".join(parts)
        self.info.setText(f"<b>{esc(vol)}</b> {nz}×{ny}×{nx} {d.dtype}" + (f"; {esc(what)}" if what else "; no provenance"))
        for s in (self.z0, self.z1):
            s.setRange(0, nz - 1)
        # The group's band, else every slice: never the last volume's band.
        z0, z1 = 0, nz - 1
        g = self._group(prov)
        zb = None if g is None else g.z_band
        if zb is not None and "bin" in prov:
            # A volume of unknown tilt shows no band.
            with contextlib.suppress(Refused):
                z0, z1 = units.band_for(zb, prov["bin"], tilt_of(prov), nz)
        self.z0.setValue(z0)
        self.z1.setValue(z1)
        self._goto()
        self.run("volume.valid_fov", {"volume": vol}, failed=self._no_fov)
        if self.pages.currentIndex() == 1:
            self._load3d()

    def _group(self, prov: dict) -> Group | None:
        """The group of the scan the volume was made from, the one whose z
        band is the volume's, as `export` binds it; None when the project has
        no such scan."""
        scan = self.project.data.find_scan(prov.get("tag", ""))
        return None if scan is None else scans.group_of(self.project, scan)

    def on_project(self) -> None:
        if self.win.volume is not None and not (self.project.work_dir / self.win.volume).exists():
            self.win.set_context(volume=None)
        else:
            self.on_context()

    # The three planes ------------------------------------------------------

    def _stepped(self, axis: str) -> None:
        if self._syncing or self.shape is None:
            return
        i = "zyx".index(axis)
        step = int(self.views[axis].model.dims.current_step[0])
        # napari repeats the event for one step, and sends it when a displayed axis moves.
        if step != self.at[i]:
            self.at[i] = step
            self._goto()

    def _clicked(self, axis: str, event) -> None:
        """A double click sets the plane's two other coordinates."""
        if self.shape is None:
            return
        r, c = event.position[-2:]
        order = VIEWS[axis]
        for k, val in zip(order[1:], (r, c)):
            self.at[k] = int(np.clip(round(val), 0, self.shape[k] - 1))
        self._goto()

    def _goto(self) -> None:
        """Every viewer at `at`, its crosshair through the other two planes."""
        self._syncing = True
        try:
            for axis, v in self.views.items():
                order = VIEWS[axis]
                v.model.dims.set_current_step(0, self.at[order[0]])
                r, c = self.at[order[1]], self.at[order[2]]
                h, w = self.shape[order[1]], self.shape[order[2]]
                _fill(v, "cross", [np.array([[r, 0], [r, w - 1]]), np.array([[0, c], [h - 1, c]])], "line")
            self._draw_fov()
        finally:
            self._syncing = False

    # Field of view ---------------------------------------------------------

    def _show_fov(self, r: Result) -> None:
        self._fov = r
        full = "none" if r.full_z is None else f"slices {r.full_z[0]}–{r.full_z[1]}"
        badge(
            self.fov,
            f"every projection saw a disk of up to {r.r_lateral:.0f} px; its whole disk on {full} (the cyan lines)",
            GOOD if r.full_z is not None else WARN,
        )
        if self.shape is not None:
            self._goto()

    def _no_fov(self, msg: str) -> None:
        badge(self.fov, f"field of view: {msg}", BAD)

    def _draw_fov(self) -> None:
        """The disk every projection saw on the z slice; the slices it is
        whole on across the xz and yz planes."""
        r = self._fov
        if r is None or self.shape is None:
            return
        nz, ny, nx = self.shape
        z, _, _ = self.at
        rad = r.arrays["radius"][z]
        # napari reads an ellipse of two rows as its center and radii.
        disk = [np.array([[ny / 2, nx / 2], [rad, rad]])] if rad > 0 else []
        _fill(self.views["z"], "fov", disk, "ellipse")
        rows = [] if r.full_z is None else list(r.full_z)
        for axis in ("y", "x"):
            n = self.shape[VIEWS[axis][2]]
            _fill(self.views[axis], "fov", [np.array([[q, 0], [q, n - 1]]) for q in rows], "line")

    # Focus and the z band --------------------------------------------------

    def focus(self) -> None:
        vol = self.need("volume")
        if vol:
            self.plot.setGraphTitle("focus by z …")
            self.run("volume.focus_by_z", {"volume": vol, "step": self.step.value()}, failed=self.plot.setGraphTitle)

    def _show_focus(self, p: dict, r: Result) -> None:
        self.keep("focus", p, r)
        self.plot.clear()
        spans = figures.shaded(r.band, r.air, r.wrap)
        # The markers named here: silx writes a marker's text at the plot's
        # top, where z0's and the peak's overlap.
        marks = "peak (gray line), first and last slice (blue lines, draggable)"
        # Two lines: on one they are wider than the graph.
        self.plot.setGraphTitle("\n".join(filter(None, (figures.shades_key(spans), marks))))
        f = r.arrays["focus"]
        top = max(f, default=0.0)
        for k, v in spans.items():
            for i, (a, b) in enumerate(v):
                color = figures.SHADES[k][0]
                self.plot.addShape((a, b), (0, top), legend=f"{k} {i}", shape="rectangle", color=color, z=0)
        z = np.arange(len(f)) * r.step
        self.plot.addCurve(z, f, legend="focus", color="black")
        self.plot.addXMarker(r.peak_z, legend="peak", color="gray")
        if r.band is not None:
            self.z0.setValue(r.band[0])
            self.z1.setValue(r.band[1])
        self._band_edited()

    def _band_edited(self) -> None:
        if self.kept("focus") is None:
            return
        for name, s in (("z0", self.z0), ("z1", self.z1)):
            self.plot.addXMarker(s.value(), legend=name, color="blue", draggable=True)

    def _marker_moved(self, event: dict) -> None:
        if event.get("event") == "markerMoved" and event.get("label") in ("z0", "z1"):
            s = self.z0 if event["label"] == "z0" else self.z1
            s.blockSignals(True)
            s.setValue(int(round(event["x"])))
            s.blockSignals(False)

    def decide_band(self) -> None:
        r = self.kept("focus")
        if r is None or self.path is None:
            self.say("Volume: run Focus by z first")
            return
        prov = self.load(self.path, provenance)
        if prov is None:
            return
        unknown = "Volume: this volume has no provenance: its bin and tilt are unknown"
        try:
            tilt = tilt_of(prov, unknown)
        except Refused as e:
            self.say(str(e))
            return
        if "bin" not in prov:
            self.say(unknown)
            return
        g = self._group(prov)
        if g is None:
            scan = f"scan {prov['tag']}" if "tag" in prov else "the scan this volume was made from"
            lacks = "has no group" if self.project.data.find_scan(prov.get("tag", "")) else "is not in the project"
            self.say(f"Volume: {scan} {lacks}: no group's z band is this volume's")
            return
        z0, z1 = sorted((self.z0.value(), self.z1.value()))
        band = {"z": [z0, z1], "bin": int(prov["bin"]), "tilt_deg": tilt, "depth": self.shape[0]}
        suggested = r.band is not None and tuple(r.band) == (z0, z1)
        self.decide("z_band", band, [self.figure("volume.focus_by_z", r)], "focus" if suggested else "eye", g.name)

    # 3D --------------------------------------------------------------------

    def _page(self, i: int) -> None:
        if i == 1:
            self._load3d()

    def _load3d(self) -> None:
        if self.path is None or "3D" in self.view3d.model.layers:
            return
        if self.load(self.path, provenance) is None:
            return
        b = binned(self.path)
        if b is None:
            self.say("Volume: no binned volume yet: Bin 2×2×2 for 3D", 30)
            return
        d = self.load(b, lambda p: np.asarray(data(p), dtype=np.float32))
        if d is None:
            return
        k = 1 if b == self.path else 2
        self.view3d.model.add_image(
            d,
            name="3D",
            scale=(k, k, k),
            contrast_limits=window3d(d, self.rendering.currentText()),
            colormap="gray",
            rendering=self.rendering.currentText(),
            depiction=self.depiction.currentText(),
        )
        self.view3d.model.reset_view()

    def _render(self, rendering: str) -> None:
        """The 3D layer drawn as `rendering`, in the window of what it draws."""
        if "3D" in self.view3d.model.layers:
            layer = self.view3d.model.layers["3D"]
            layer.rendering = rendering
            layer.contrast_limits = window3d(layer.data, rendering)

    def _set3d(self, **kw) -> None:
        if "3D" in self.view3d.model.layers:
            for k, v in kw.items():
                setattr(self.view3d.model.layers["3D"], k, v)

    def bin(self) -> None:
        vol = self.need("volume")
        if vol:
            self.submit("export.bin", {"volume": vol})

    def _binned(self, st: JobState) -> None:
        if self.pages.currentIndex() == 1:
            self._load3d()

    # Snapshot --------------------------------------------------------------

    def snapshot(self) -> None:
        vol = self.need("volume")
        if vol is None:
            return
        if self.path is None:
            self.say(f"Volume: {vol} could not be read: there is no view to save")
            return
        what = "3d" if self.pages.currentIndex() == 1 else f"z{self.at[0]}"
        v = self.view3d if what == "3d" else self.views["z"]
        img = v.qt_viewer.screenshot(flash=False)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "PNG")
        name = f"{self.path.stem}-{datetime.now():%Y%m%d-%H%M%S}-{what}.png"
        rel = figures.save(self.project.work_dir, name, buf.getvalue())
        self.say(f"Volume: saved {rel}", 20)
