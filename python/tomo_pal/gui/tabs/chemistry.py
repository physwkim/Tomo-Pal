"""Chemistry: a XANES series' fit by chem.fit, its maps a z slice at a time,
the spectrum under a click, and the white line's histogram split in two."""

from __future__ import annotations

import os
import re
import shutil
from functools import partial
from pathlib import Path

import h5py
import numpy as np
from napari.layers import Image, Points
from silx.gui import qt

from tomo_pal import Refused, artifacts
from tomo_pal.gui import colormaps, prompts
from tomo_pal.gui.charge3d import Charge3D
from tomo_pal.gui.filled import Filled
from tomo_pal.gui.tabs.base import GOOD, WARN, Tab, badge, button, dspin, floats, refill, spin
from tomo_pal.gui.text import esc
from tomo_pal.gui.viewer import clicked
from tomo_pal.jobs import JobState
from tomo_pal.ops.chem import FitParams, FitResult, fit_holds, fit_params, fits
from tomo_pal.ops.energy import _stamp, stack_keys, stacked
from tomo_pal.ops.texture import grains
from tomo_pal.render import opened, window

colormaps.register()  # the maps' layers can take coolwarm and BL7C's two HSV ramps

# The viewer's layers, bottom to top: the stack at one energy, then each map's
# dataset in the fit.
ABSORBANCE = "Absorbance"
MAPS = {"Edge jump": "edge_jump", "e50": "e50", "White-line energy": "peak_energies"}
SHOWN = (ABSORBANCE, "White-line energy")  # at first; the rest are a click in the layer list
ENERGIES = ("White-line energy", "e50")  # the layers in eV, in the energy maps' colours
SPACE = {"Gaussian, 3D": "gaussian", "Median, 3D": "median"}
SPECTRUM = {"None": "none", "Savitzky–Golay": "savgol", "Median": "median"}
METRIC = {"White line, quadratic": "quadratic", "White line, Gaussian kernel": "kernel"}
MARKS = ("start", "split", "stop")
GAP = 0.01  # eV start stays below stop by, at least
DRAG = "Drag the lines: start and stop color the white-line map, split divides it."
CUBE = 1  # the spectrum at a click: the mean of the cube of this radius about it
NECK = 3  # the neck a picked grain is cut at, where none is set


def _said(box) -> str:
    return ", ".join(f"{k} {a}-{b}" for k, (a, b) in zip("zyx", box))


class ChemistryTab(Tab):
    NAME = "Chemistry"
    default_op = "chem.fit"

    def __init__(self, win):
        super().__init__(win)
        self.series = qt.QComboBox()
        self.series.currentTextChanged.connect(lambda _: self._newest())
        self.held = qt.QLabel()
        self.info = qt.QLabel(wordWrap=True, textFormat=qt.Qt.RichText)
        self.energy = qt.QComboBox()
        self.energy.setToolTip("the energy of the Absorbance layer, eV")
        self.energy.currentTextChanged.connect(lambda _: self._draw(levels=True))
        self.span_label = qt.QLabel("range")
        self.range = qt.QLineEdit(placeholderText="from, to eV")
        self.range.setToolTip("the color range of the layer picked, White-line energy or e50; the white line's is the histogram's start and stop")
        self.range.editingFinished.connect(self._ranged)
        self.z = qt.QSlider(qt.Qt.Horizontal)
        self.z.valueChanged.connect(lambda _: self._moved_z())
        self.z_at = qt.QLabel()
        self.view = self.viewer("map")
        self.view.model.mouse_drag_callbacks.append(self._press)
        self.view.model.layers.selection.events.active.connect(lambda _: self._say_range())
        # The 3D view draws a map as the image layer of its name now is (_look): whatever changes which layer that is, or its look, redraws it.
        self.view.model.layers.events.inserted.connect(lambda e: self._heard(e.value))
        self.view.model.layers.events.removed.connect(lambda e: self._redraw_3d(e.value.name) if isinstance(e.value, Image) else None)
        self.spectrum = self.graph(
            "spectrum", "energy (eV)", "μ normalized", empty="Run fit, then a click on its map, draws a spectrum here"
        )
        self.hist = self.graph(
            "white-line histogram", "white line (eV)", "voxels", empty="Run fit draws the white line's histogram here"
        )
        self.hist.sigPlotSignal.connect(self._marker_moved)
        self.split = qt.QLabel(wordWrap=True)

        top = qt.QHBoxLayout()
        top.addWidget(qt.QLabel("series"))
        top.addWidget(self.series)
        top.addStretch(1)
        top.addWidget(self.held)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("absorbance at"))
        row.addWidget(self.energy)
        row.addWidget(self.span_label)
        row.addWidget(self.range)
        row.addWidget(qt.QLabel("z"))
        row.addWidget(self.z, 1)
        row.addWidget(self.z_at)
        hist = qt.QWidget()
        lay = qt.QVBoxLayout(hist)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.hist, 1)
        lay.addWidget(self.split)
        # One row: two graphs stacked hold the tab taller than its page.
        page = qt.QSplitter(qt.Qt.Horizontal)
        for w in (self.view, self.spectrum, hist):
            page.addWidget(w)
        page.setSizes([600, 400, 400])
        layout = qt.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.info)
        layout.addLayout(row)
        layout.addWidget(page, 1)

        edge = self.section("Edge jump", "chem.fit")
        self.pre = qt.QLineEdit(placeholderText="eV")
        self.pre.setToolTip("the pre-edge: the energies below it, averaged")
        edge.addRow("pre-edge below", self.pre)
        self.post = qt.QLineEdit(placeholderText="eV")
        self.post.setToolTip("the post-edge: the energies above it, averaged; the jump is its mean less the pre-edge's")
        edge.addRow("post-edge above", self.post)
        mask = self.section("Mask", "chem.fit")
        self.fraction = dspin(0.01, 0.99, 0.25, 2, 0.05)
        self.fraction.setToolTip("of the edge jump's 99.5th percentile: the voxels over it, holes filled")
        mask.addRow("jump fraction", self.fraction)
        self.largest = qt.QCheckBox("Largest connected component")
        self.largest.setChecked(True)
        mask.addRow(self.largest)
        region = self.section("Region", "chem.fit")
        self.box = qt.QLineEdit(placeholderText="z from-to, y from-to, x from-to; empty: all")
        self.box.setToolTip("the stack's voxels fitted, from and up to on z, y and x: one grain of many")
        region.addRow("box", self.box)
        self.neck = spin(0, 99, 0)
        self.neck.setToolTip(
            "with Largest connected component: voxels the mask is cut deep to part the grain from those it touches; "
            "0: not cut"
        )
        region.addRow("neck (voxels)", self.neck)
        tip = (
            "the series' largest particles whole within its stack, each one's box; "
            "found first by chem.particles (job) where the reference's volume has none"
        )
        region.addRow(button("Find grains", self.find, tip))
        self.grains = qt.QComboBox()
        self.grains.setToolTip("a grain Find grains found: its box, and a neck where none is set")
        self.grains.activated.connect(self._grain)
        region.addRow("grain", self.grains)
        self._region_form = region
        region.setRowVisible(self.grains, False)
        sm = self.section("Smoothing", "chem.fit")
        # From 1 by 2: every step is an odd size, and 1 is no median.
        self.median = spin(1, 15, 1)
        self.median.setSingleStep(2)
        self.median.setSpecialValueText("none")
        self.median.setToolTip("each energy's slices, first of all: the square of a median that takes out hot and dead voxels; odd")
        sm.addRow("slice median (px)", self.median)
        self.space = qt.QComboBox()
        self.space.addItems(list(SPACE))
        self.space.setToolTip("how each energy's volume is smoothed, among the mask's voxels alone")
        self.space.currentTextChanged.connect(lambda _: self._rows())
        sm.addRow("voxels", self.space)
        self.sigma = dspin(0.0, 10.0, 1.0, 1, 0.5)
        self.sigma.setToolTip("of the Gaussian each energy's volume is smoothed by; 0: none")
        sm.addRow("sigma (voxels)", self.sigma)
        self.size = spin(3, 9, 3)
        self.size.setSingleStep(2)
        self.size.setToolTip("voxels across the median's cube, odd")
        sm.addRow("size (voxels)", self.size)
        self.smooth = qt.QComboBox()
        self.smooth.addItems(list(SPECTRUM))
        self.smooth.setToolTip("how each voxel's spectrum is smoothed after")
        self.smooth.currentTextChanged.connect(lambda _: self._rows())
        sm.addRow("spectra", self.smooth)
        self.span = spin(3, 99, 5)
        self.span.setSingleStep(2)
        self.span.setToolTip("energies in each spectrum's window, odd")
        sm.addRow("width (energies)", self.span)
        self.cap = qt.QCheckBox("Half-moon cap correction")
        self.cap.setToolTip(
            "after the fit, before the map gaussian: per particle size, depth below the surface and direction to z, "
            "the mean deviation from the particle's mean, less its mean over the directions, is taken out (laminography's caps)"
        )
        self.cap.toggled.connect(lambda on: self.voxel.setEnabled(on))
        sm.addRow(self.cap)
        self.voxel = dspin(0.001, 100.0, 0.27, 3, 0.01)
        self.voxel.setToolTip("the stack's voxel in um: the cap's depths and particle sizes are in um")
        self.voxel.setEnabled(False)
        sm.addRow("voxel (um)", self.voxel)
        self.map_sigma = dspin(0.0, 10.0, 0.0, 1, 0.5)
        self.map_sigma.setToolTip("last of all: the gaussian of the fitted maps, reading the mask's voxels alone; 0: none")
        sm.addRow("map gaussian (voxels)", self.map_sigma)
        self._smooth_form = sm
        fit = self.section("Fit", "chem.fit")
        self.wl_method = qt.QComboBox()
        self.wl_method.addItems(list(METRIC))
        self.wl_method.currentTextChanged.connect(lambda _: self._rows())
        fit.addRow("metric", self.wl_method)
        self.points = spin(3, 99, 5)
        self.points.setSingleStep(2)
        self.points.setToolTip("energies the quadratic is fitted to about each spectrum's maximum, odd")
        fit.addRow("fit points", self.points)
        self.kernel = dspin(0.1, 20.0, 1.5, 2, 0.1)
        self.kernel.setToolTip("of the Gaussian weights of the kernel regression")
        fit.addRow("kernel sigma eV", self.kernel)
        self.wl_range = qt.QLineEdit(placeholderText="from, to eV")
        self.wl_range.setToolTip("where the white line is looked for; the concentration runs 0..1 across it")
        fit.addRow("WL range", self.wl_range)
        self._fit_form = fit
        tip = "edge jump, mask, e50 and white line of each voxel of the stack (job); stacks the series first if due"
        fit.addRow(button("Run fit", self.fit, tip))
        res = self.section("Results", "chem.fit")
        tip = "a copy of the fit shown: peak_energies, concentration, e50, edge_jump, mask, energies, histogram"
        res.addRow(button("Save results h5", self.save, tip))
        tip = "the fit shown in 3D, in a window of its own: its box, each map coloured as its layer is"
        res.addRow(button("3D view", self.view3d, tip))
        tex = self.section("Texture", "chem.texture")
        tip = (
            "takes the linear dichroism of radially textured particles out of each voxel's spectrum (job): "
            "its spectrum read from the frames, then the series' newest fit run again without it, as a fit of its own"
        )
        tex.addRow(button("Run texture correction", self.texture, tip))
        self.other = button("Show before / after", self.swap, "the series' fit with the dichroism in, or with it out")
        tex.addRow(self.other)
        self.panel.addStretch(1)
        self._rows()
        self._filled = Filled(
            self.pre, self.post, self.wl_range, self.fraction, self.largest, self.box, self.neck, self.space,
            self.sigma, self.size, self.smooth, self.span, self.median, self.map_sigma, self.cap, self.voxel,
            self.wl_method, self.points, self.kernel,
        )

        self.path: Path | None = None  # the fit shown
        self.meta: FitResult | None = None
        self.attrs: dict = {}
        self.marks = [0.0, 0.0, 0.0]  # start, split and stop on the histogram, eV
        self.e50: tuple[float, float] | None = None  # the e50 map's color range, eV
        self.at: tuple[int, int] | None = None  # the (y, x) clicked
        self._seen: tuple | None = None  # _newest_of the series when it was last shown
        self.volume: Charge3D | None = None  # the 3D view's window
        self._chain: tuple[str, dict] | None = None  # the stack's job id, and chem.fit's params waiting on it

    def _rows(self) -> None:
        gauss = SPACE[self.space.currentText()] == "gaussian"
        self._smooth_form.setRowVisible(self.sigma, gauss)
        self._smooth_form.setRowVisible(self.size, not gauss)
        self._smooth_form.setRowVisible(self.span, SPECTRUM[self.smooth.currentText()] != "none")
        quad = METRIC[self.wl_method.currentText()] == "quadratic"
        self._fit_form.setRowVisible(self.points, quad)
        self._fit_form.setRowVisible(self.kernel, not quad)

    # The fit shown ---------------------------------------------------------

    def _newest_of(self, series: str) -> tuple:
        """Series `series`, its newest fit and that one's mtime."""
        found = fits(self.project, series) if series else []
        return (series, found[0], found[0].stat().st_mtime_ns) if found else (series, None, None)

    def _see(self, series: str) -> None:
        """Series `series` the one seen, as `_newest_of` finds it now: the
        grains Find grains listed of another go, and the box and neck, of
        one of its grains or typed for its stack."""
        if self._seen is None or self._seen[0] != series:
            self.grains.clear()
            self._region_form.setRowVisible(self.grains, False)
            self._filled.reset(self.box, "")
            self._filled.reset(self.neck, 0)
        self._seen = self._newest_of(series)

    def _newest(self) -> None:
        self._see(self.series.currentText())
        self._show(self._seen[1])

    def _show(self, path: Path | None) -> None:
        if path is not None:
            # Read whole first: one that does not read leaves the fit shown.
            with h5py.File(path, "r") as h:
                meta = FitResult.model_validate_json(h.attrs["meta"])
                attrs = dict(h.attrs)
                shape = h["mask"].shape
                counts, edges = h["histogram"][()], h["histogram_edges"][()]
                mean = h["mean_spectrum"][()]
            p = FitParams.model_validate_json(attrs["params"])
        self._close_3d()
        self.path, self.at = path, None
        self.spectrum.clear()
        if path is None:
            self.meta, self.attrs = None, {}
            self.view.clear()
            self._say_range()
            self.hist.clear()
            self.split.clear()
            badge(self.held, "")
            series = self.series.currentText()
            self.info.setText(
                f"Series {esc(series)} has no fit yet: state its edge and Run fit."
                if series
                else "Put scans in an energy series in Data first."
            )
            return
        self.spectrum.caption.setText("A click on the map draws the spectrum there")
        self.meta, self.attrs, self.shape, self.counts, self.edges, self.mean = meta, attrs, shape, counts, edges, mean
        self.E = np.array(self.meta.energies_ev)
        self.keys = stack_keys(self.meta.energies_ev, path.name)  # each energy's volume in the stack
        self._fill(p)
        lo, hi = p.wl_range_ev
        if p.wl == "quadratic":
            how = f"quadratic vertex, {p.points} points"
        else:
            how = f"Gaussian kernel, {p.kernel_sigma_ev:g} eV"
        if p.dichroism:
            how += ", each voxel's dichroism taken out"
        m = self.meta
        self.info.setText(
            f"<b>{esc(path.name)}</b>: {len(m.energies_ev)} energies; white line by {how}, in {lo:g}–{hi:g} eV; "
            f"{m.voxels} voxels in the mask, of {m.objects} object{'s' if m.objects != 1 else ''}; "
            "its white line and e50 transparent out of it"
            + ("" if m.e50_ev else f"<br>{self._no_e50(p.pre_below_ev)}")
        )
        self._badge()
        self.energy.blockSignals(True)
        self.energy.clear()
        self.energy.addItems(self.keys)
        self.energy.blockSignals(False)
        self.z.blockSignals(True)
        self.z.setRange(0, self.shape[0] - 1)
        self.z.setValue(sum(m.box[0]) // 2 if p.box else self.shape[0] // 2)
        self.z.blockSignals(False)
        start, split, stop = m.white_line_ev or (lo, (lo + hi) / 2, hi)
        start, stop = opened(start, stop)
        self.marks = [start, split, stop]
        self.e50 = opened(m.e50_ev[0], m.e50_ev[2]) if m.e50_ev else None
        self._draw(levels=True)
        self._draw_hist()

    def _no_e50(self, pre_below: float) -> str:
        """Why the fit found no voxel's e50: where its energies miss the edge."""
        E, k = self.E, int(np.searchsorted(self.E, pre_below))
        if 0 < k < len(E) and self.mean[k - 1] < 0.5 <= self.mean[k]:
            return (
                f"No voxel has an e50 at these energies: the mask's mean is under half at {E[k - 1]:.1f} eV "
                f"and past it at {E[k]:.1f} eV, the first above the pre-edge; e50 needs an energy measured between."
            )
        return f"No voxel has an e50: none rises through half between two energies above the pre-edge, {pre_below:g} eV."

    def _fill(self, p: FitParams) -> None:
        """The parameters as fit `p` was run with, but those edited since
        they were last filled."""
        put = self._filled.put
        put(self.pre, f"{p.pre_below_ev:g}")
        put(self.post, f"{p.post_above_ev:g}")
        put(self.wl_range, f"{p.wl_range_ev[0]:g}, {p.wl_range_ev[1]:g}")
        put(self.fraction, p.mask_fraction)
        put(self.largest, p.largest)
        put(self.box, "" if p.box is None else _said(p.box))
        put(self.neck, p.neck_vox)
        put(self.space, next(k for k, v in SPACE.items() if v == p.space))
        put(self.sigma, p.sigma_vox)
        put(self.size, p.size)
        put(self.smooth, next(k for k, v in SPECTRUM.items() if v == p.spectrum))
        put(self.span, p.width)
        put(self.median, p.median_px)
        put(self.map_sigma, p.map_sigma_vox)
        put(self.cap, p.cap)
        if p.voxel_um is not None:
            put(self.voxel, p.voxel_um)
        put(self.wl_method, next(k for k, v in METRIC.items() if v == p.wl))
        put(self.points, p.points)
        put(self.kernel, p.kernel_sigma_ev)

    def _badge(self) -> None:
        if fit_holds(self.project, self.path):
            badge(self.held, "of the stack as it stands", GOOD)
        else:
            badge(self.held, "of an earlier stack or registration: Run fit again", WARN)

    def _stack(self) -> Path | None:
        """The stack the fit read, while it is still that file; None, said, once not."""
        path = (self.path.parent / self.attrs["input_file"]).resolve()
        if path.is_file() and _stamp(path) == tuple(self.meta.stack):
            return path
        self.say(f"Chemistry: {path.name} is not the stack this fit read: Run fit again")
        return None

    # The map ---------------------------------------------------------------

    def _moved_z(self) -> None:
        self._draw()
        if self.at is not None:
            self._spectrum()

    def _draw(self, levels: bool = False) -> None:
        """Slice z of every layer; with `levels`, the gray ones windowed anew:
        of another fit or energy."""
        if self.path is None:
            return
        z = self.z.value()
        self.z_at.setText(f"{z} of {self.shape[0]}")
        layers = self.view.model.layers
        stack = self._stack()
        if stack is not None:
            with h5py.File(stack, "r") as h:
                self._layer(ABSORBANCE, h[f"reconstructions/{self.energy.currentText()}"][z], levels)
            layers.move(layers.index(ABSORBANCE), 0)
        elif ABSORBANCE in layers:
            layers.remove(ABSORBANCE)
        with h5py.File(self.path, "r") as h:
            for name, key in MAPS.items():
                self._layer(name, h[key][z], levels)
        if layers.selection.active is None:
            layers.selection.active = layers["White-line energy"]
        self._cursor()
        self._say_range()

    def _layer(self, name: str, a: np.ndarray, levels: bool) -> None:
        layers = self.view.model.layers
        made = name not in layers
        layer = self.view.replace(name, a)
        if made:
            layer.visible = name in SHOWN
            layer.events.contrast_limits.connect(lambda _, name=name: self._limits(name))
            if name in ENERGIES:  # set once: one picked in its controls stays from slice to slice and fit to fit
                layer.colormap = colormaps.MAP
        span = self._span(name)
        if span is not None:
            layer.contrast_limits = span
        elif made or levels:
            layer.contrast_limits = window(a)

    def _span(self, name: str | None) -> tuple[float, float] | None:
        """The color range of an energy layer, eV; None: the layer is no energy's."""
        if name == "White-line energy":
            return self.marks[0], self.marks[2]
        return self.e50 if name == "e50" else None

    def _look(self, name: str) -> tuple[float, float, str, float] | None:
        """Energy layer `name`'s range, colormap and gamma, as the 3D view colours it."""
        span, layers = self._span(name), self.view.model.layers
        if span is None:
            return None
        layer = layers[name] if name in layers else None
        if not isinstance(layer, Image):  # none, or another kind renamed so: no map's
            return (*span, colormaps.MAP, 1.0)
        return (*span, layer.colormap.name, float(layer.gamma))

    def _heard(self, layer) -> None:
        """Layer `layer`, put in the map's viewer: a change of its look or name redraws the 3D view if it is a map's;
        no other kind than an image is one."""
        if not isinstance(layer, Image):
            return
        for event in (layer.events.colormap, layer.events.gamma):
            event.connect(lambda _: self._redraw_3d(layer.name))
        was = [layer.name]

        def renamed(_) -> None:
            for name in {was[0], layer.name}:
                self._redraw_3d(name)
            was[0] = layer.name

        layer.events.name.connect(renamed)
        self._redraw_3d(layer.name)

    def _redraw_3d(self, name: str) -> None:
        if self.volume is not None:
            self.volume.changed(name)

    def _set_span(self, name: str, lo: float, hi: float) -> None:
        if name == "White-line energy":
            self.marks[0], self.marks[2] = lo, hi
            self._draw_hist()
        else:
            self.e50 = (lo, hi)
        self.view.model.layers[name].contrast_limits = (lo, hi)
        self._say_range()
        self._redraw_3d(name)

    def _limits(self, name: str) -> None:
        """An energy layer's contrast set in its controls is its range."""
        span = self._span(name)
        lo, hi = (float(v) for v in self.view.model.layers[name].contrast_limits)
        if span is not None and (lo, hi) != tuple(span):
            self._set_span(name, lo, hi)

    def _picked(self) -> str | None:
        """The energy layer picked in the layer list."""
        active = self.view.model.layers.selection.active
        return None if active is None or self._span(active.name) is None else active.name

    def _say_range(self) -> None:
        name = self._picked()
        self.span_label.setVisible(name is not None)
        self.range.setVisible(name is not None)
        if name is not None:
            lo, hi = self._span(name)
            self.range.setText(f"{lo:.2f}, {hi:.2f}")

    def _ranged(self) -> None:
        """The range as typed, if it is one, of the layer picked."""
        name = self._picked()
        try:
            lo, hi = floats(self.range.text())
            typed = lo < hi
        except ValueError:
            typed = False
        if typed and name is not None:
            self._set_span(name, lo, hi)
        else:
            self._say_range()

    def _cursor(self) -> None:
        layers = self.view.model.layers
        if self.at is None:
            if "cursor" in layers:
                layers.remove("cursor")
        elif "cursor" in layers:
            layers["cursor"].data = [self.at]
        else:
            self.view.add_overlay(
                Points([self.at], name="cursor", symbol="cross", size=12, face_color="black", border_color="white")
            )

    def _press(self, viewer, event):
        """A click on the map, not a drag of the view, draws the spectrum there."""
        if event.button != 1 or self.path is None:
            return
        at = yield from clicked(event)
        if at is None:
            return
        y, x = at
        if 0 <= y < self.shape[1] and 0 <= x < self.shape[2]:
            self.at = (y, x)
            self._cursor()
            self._spectrum()

    def _spectrum(self) -> None:
        """The stack's spectrum at the click, normalised by its own edge jump,
        over the mask's mean; the white line the fit found there."""
        stack = self._stack()
        if stack is None:
            return
        z, (y, x) = self.z.value(), self.at
        cube = tuple(slice(max(0, c - CUBE), c + CUBE + 1) for c in (z, y, x))
        with h5py.File(stack, "r") as h:
            s = np.array([h[f"reconstructions/{k}"][cube].mean(dtype=np.float64) for k in self.keys])
        with h5py.File(self.path, "r") as h:
            wl, e50, inside = h["peak_energies"][z, y, x], h["e50"][z, y, x], h["mask"][z, y, x]
        pre, post = self.E < self.attrs["pre_max"], self.E > self.attrs["post_min"]
        with np.errstate(divide="ignore", invalid="ignore"):
            mun = (s - s[pre].mean()) / (s[post].mean() - s[pre].mean())
        self.spectrum.clear()
        self.spectrum.addCurve(self.E, self.mean, legend="mask mean", color="gray", linestyle="--")
        self.spectrum.addCurve(self.E, mun, legend="cursor", color="black", symbol="o")
        if np.isfinite(wl):
            self.spectrum.addXMarker(float(wl), legend="white line", color="red")
        if not inside:
            said = "out of the mask"
        else:
            found = (("white line", wl), ("e50", e50))
            said = ", ".join(f"{what} {v:.1f} eV" if np.isfinite(v) else f"no {what}" for what, v in found)
        self.spectrum.setGraphTitle(
            f"x {x}, y {y}, z {z} (cube r {CUBE}): {said}\nblack: here; gray dashed: the mask's mean; red: white line"
        )

    # The histogram ---------------------------------------------------------

    def _draw_hist(self) -> None:
        self.hist.clear()
        self.hist.addHistogram(self.counts, self.edges, legend="voxels", color="gray")
        for name, x in zip(MARKS, self.marks):
            color = "black" if name == "split" else "blue"
            kept = lambda x, y, name=name: (self._stays(name, x), y)  # noqa: E731
            self.hist.addXMarker(x, legend=name, color=color, draggable=True, constraint=kept)
        self.hist.setGraphTitle("start and stop (blue), split (black)")
        self._said_split()

    def _stays(self, name: str, x: float) -> float:
        """Where mark `name` dragged to `x` stays: start below stop, which
        are the map's color range."""
        if name == "start":
            return min(x, self.marks[2] - GAP)
        return max(x, self.marks[0] + GAP) if name == "stop" else x

    def _marker_moved(self, event: dict) -> None:
        if event.get("event") != "markerMoved" or event.get("label") not in MARKS:
            return
        self.marks[MARKS.index(event["label"])] = self._stays(event["label"], float(event["x"]))
        self._said_split()
        if self.path is not None and event["label"] != "split":
            self.view.model.layers["White-line energy"].contrast_limits = (self.marks[0], self.marks[2])
            self._say_range()
            self._redraw_3d("White-line energy")

    def _said_split(self) -> None:
        cum = np.concatenate([[0], np.cumsum(self.counts)])
        if cum[-1] == 0:
            self.split.setText("No voxel of the mask has a white line in the range.")
            return
        split = self.marks[1]
        below = float(np.interp(split, self.edges, cum)) / cum[-1]
        self.split.setText(
            f"{below:.0%} below {split:.1f} eV, {1 - below:.0%} above, "
            f"of the mask's {cum[-1]} voxels with a white line\n{DRAG}"
        )

    # Running ---------------------------------------------------------------

    def _params(self) -> dict | None:
        series = self._series()
        if not series:
            return None
        texts = [w.text().strip() for w in (self.pre, self.post, self.wl_range)]
        if not all(texts):
            self.say("Chemistry: state the pre-edge, the post-edge and the WL range")
            return None
        try:
            pre, post, wl = float(texts[0]), float(texts[1]), floats(texts[2])
        except ValueError as e:
            self.say(f"Chemistry: {e}")
            return None
        ends = [int(v) for v in re.findall(r"\d+", self.box.text())]
        if len(ends) not in (0, 6):
            self.say("Chemistry: a box is six voxels: z from-to, y from-to, x from-to")
            return None
        return {
            "series": series,
            "pre_below_ev": pre,
            "post_above_ev": post,
            "wl_range_ev": wl,
            "mask_fraction": self.fraction.value(),
            "largest": self.largest.isChecked(),
            "box": list(zip(ends[::2], ends[1::2])) or None,
            "neck_vox": self.neck.value(),
            "space": SPACE[self.space.currentText()],
            "sigma_vox": self.sigma.value(),
            "size": self.size.value(),
            "spectrum": SPECTRUM[self.smooth.currentText()],
            "width": self.span.value(),
            "median_px": self.median.value() if self.median.value() > 1 else 0,
            "map_sigma_vox": self.map_sigma.value(),
            "cap": self.cap.isChecked(),
            "voxel_um": self.voxel.value() if self.cap.isChecked() else None,
            "wl": METRIC[self.wl_method.currentText()],
            "points": self.points.value(),
            "kernel_sigma_ev": self.kernel.value(),
            "overwrite": True,
        }

    def fit(self) -> None:
        p = self._params()
        if p is None:
            return
        self._filled.settle()
        try:
            stacked(self.project, p["series"])
        except Refused:
            # The stack first, the fit once it is written; its refusal, the
            # registration's, ends the job and the chain.
            st = self.submit("energy.stack", {"series": p["series"], "overwrite": True})
            self._chain = None if st is None else (st.id, p)
            return
        self._chain = None
        self.submit("chem.fit", p)

    def _series(self) -> str:
        """The series picked; "" with the user told there is none."""
        series = self.series.currentText()
        if not series:
            self.say("Chemistry: put scans in an energy series first")
        return series

    def find(self) -> None:
        series = self._series()
        if not series:
            return
        try:
            found = grains(self.project, series)
        except Refused as e:
            self.say(f"Chemistry: {e}")
            return
        if found is None:
            self.submit("chem.particles", {"series": series, "overwrite": True})
            return
        self.grains.clear()
        for box, voxels, radius in found:
            self.grains.addItem(f"{_said(box)}: {voxels} voxels, {radius:.0f} deep", box)
        self.grains.setCurrentIndex(-1)
        self._region_form.setRowVisible(self.grains, bool(found))
        n = len(found)
        then = "pick one, then Run fit" if found else "no particle lies whole within the stack"
        self.say(f"Chemistry: series {series}'s {n} largest grain{'s' if n != 1 else ''}: {then}", 10)

    def _grain(self, i: int) -> None:
        self.box.setText(_said(self.grains.itemData(i)))
        if not self.neck.value():
            self.neck.setValue(NECK)

    def texture(self) -> None:
        series = self._series()
        if not series:
            return
        self.submit("chem.texture", {"series": series, "overwrite": True})

    def swap(self) -> None:
        series = self.series.currentText()
        if self.path is None:
            self.say(f"Chemistry: series {series} has no fit: Run fit first")
            return
        asked = fit_params(self.path)
        found = fits(self.project, series, dichroism=not asked.dichroism, box=asked.box, corrected=asked.corrected)
        if not found:
            self.say(f"Chemistry: series {series} has no texture correction: Run texture correction first")
            return
        self._filled.settle()
        self._show(found[0])

    def view3d(self) -> None:
        if self.path is None:
            self.say("Chemistry: no fit to view: Run fit first")
            return
        # The one window: a fit's box of a wide stack holds the GPU's memory twice over otherwise.
        self._close_3d()
        self.volume = Charge3D(self.path, self._look, self)
        self.volume.destroyed.connect(partial(self._deleted_3d, self.volume))
        self.volume.show()

    def _close_3d(self) -> None:
        """The 3D view off the tab, and closed once the event loop is back:
        its canvas's close runs queued events, a press of 3D view among them,
        which must find the tab with no view, not between two."""
        v, self.volume = self.volume, None
        if v is not None:
            v.hide()
            qt.QTimer.singleShot(0, v, v.close)

    def _deleted_3d(self, v: Charge3D) -> None:
        """3D view `v` closed by its user: the tab draws on it no more."""
        if self.volume is v:
            self.volume = None

    def close_viewers(self) -> None:
        super().close_viewers()
        self._close_3d()

    def save(self) -> None:
        if self.path is None:
            self.say("Chemistry: no fit to save: Run fit first")
            return
        start = str(self.project.work_dir / self.path.name)
        dest = prompts.save_file(self, "Save results h5", start, "HDF5 (*.h5)")
        if not dest:
            return
        try:
            # A new file put at `dest`: one there may be kept by another name.
            with artifacts.written(dest) as part:
                shutil.copyfile(self.path, part)
                # Where the stack is, from the copy's place.
                stack = (self.path.parent / self.attrs["input_file"]).resolve()
                try:
                    where = os.path.relpath(stack, Path(dest).resolve().parent)
                except ValueError:  # on another drive
                    where = str(stack)
                with h5py.File(part, "r+") as h:
                    h.attrs["input_file"] = where
        except OSError as e:
            self.say(f"Chemistry: {e}")
            return
        self.say(f"Chemistry: saved {dest}", 10)

    def on_job(self, st: JobState) -> None:
        if self._chain is not None and st.id == self._chain[0] and not st.active:
            params, self._chain = self._chain[1], None
            if st.status == "done":
                self.submit("chem.fit", params)
        if st.status == "done" and st.op == "chem.texture":
            self.series.setCurrentText(st.params["series"])
            self._see(st.params["series"])
            self._show(Path(st.result["artifacts"][0]))
            before, after = (
                ", ".join("-" if x is None else f"{x:+.2f}" for x in st.result[k]) for k in ("before_ev", "after_ev")
            )
            self.say(f"Chemistry: job {st.id} equator less mid-latitude per layer, eV: {before} before, {after} after", 20)
            return
        if st.status == "done" and st.op == "chem.particles" and st.params["series"] == self.series.currentText():
            self.find()
            return
        if st.status != "done" or st.op not in ("energy.stack", "chem.fit"):
            return
        if st.op == "energy.stack":
            # Its series' fit shows, now of an earlier stack.
            self.series.setCurrentText(st.params["series"])
            self._refresh()
            return
        r, series = st.result, st.params["series"]
        self.series.blockSignals(True)
        self.series.setCurrentText(series)
        self.series.blockSignals(False)
        self._see(series)
        self._show(Path(r["artifacts"][0]))
        wl = "none" if r["white_line_ev"] is None else f"median {r['white_line_ev'][1]:.1f} eV"
        self.say(f"Chemistry: job {st.id} fit {r['voxels']} voxels; white line {wl}", 10)

    def on_pick(self, st: JobState) -> None:
        """A fit picked in the tree shows with all it ran with, edits or not."""
        self._filled.settle()
        self.on_job(st)

    def on_project(self) -> None:
        refill(self.series, sorted({s.series for s in self.project.data.scan if s.series is not None}))
        self._refresh()

    def _refresh(self) -> None:
        """A new fit of the series shows; one picked from the tree stays
        until then, its badge read again."""
        if self._newest_of(self.series.currentText()) != self._seen:
            self._newest()
        elif self.path is not None:
            if self.path.is_file():
                self._badge()
            else:
                self._newest()
