"""Align, in the guide's order: the center estimate (rings; a tomo project's
by Vo, entropy or phase correlation), the center sweep, the tilt by eye, then
the frames' shift curve and the detector's roll. Each decision cites the
figure it was read from."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from napari.layers import Points, Shapes
from silx.gui import qt

from tomo_pal import Refused, scans, units
from tomo_pal.artifacts import load_h5
from tomo_pal.gui import prompts
from tomo_pal.gui.actions import figure_name
from tomo_pal.gui.tabs.base import BAD, GOOD, WARN, Tab, badge, button, dspin, floats, offers, spin, tilted
from tomo_pal.gui.text import as_is
from tomo_pal.gui.viewer import clicked
from tomo_pal.jobs import JobState
from tomo_pal.mcp import figures
from tomo_pal.ops.curve import PLATEAU_EVALS, PLATEAU_GAIN, _moved_from, runout, stage_mean
from tomo_pal.ops.registry import REGISTRY, Result
from tomo_pal.ops.volume import provenance
from tomo_pal.project import ProjectFile, under
from tomo_pal.render import GAP, grid, origins, png, to_u8, window

TRUSTWORTHY = 8.0  # ring prominence, `align.rings`
OPEN_ARC = "open arcs — the rings center is invalid (README: 462–467, 40 px off)"
TILT_FOCUS = "for reference: its trend with tilt differs from run to run, no basis to decide"
# The graph's markers are named in its title: silx writes a marker's text at
# the plot's top, where the texts of close markers overlap.
PICKED = "picked (blue)"
# align.stage_curve: a source under it is of another stage or detector, or did not converge.
STAGE_R = 0.8


def _opt(edit: qt.QLineEdit) -> float | None:
    t = edit.text().strip()
    return float(t) if t else None


# Center estimate's methods: the op each runs and its method. A kind's first
# is the one align.center_sweep estimates by when given no center.
ESTIMATES = {
    "Vo": ("align.center_estimate", "vo"),
    "Entropy": ("align.center_estimate", "entropy"),
    "Phase correlation": ("align.center_estimate", "pc"),
    "Half turns": ("align.center_halves", "halves"),
    "Rings": ("align.rings", "rings"),
}

# Auto curve's methods: the op each submits, the first the default.
CURVE_METHODS = {"focus climb": "align.curve_climb", "reprojection rounds": "align.curve_loop"}


class AlignTab(Tab):
    NAME = "Align"
    default_op = "align.center_sweep"

    def __init__(self, win):
        super().__init__(win)
        self.on_result("align.rings", self._show_rings)
        self.on_result("align.center_estimate", lambda p, r: self._show_estimate(r))
        self.on_result("align.center_sweep", self._show_sweep, channel="align-sweep")
        for op in ("align.tilt_scan", "align.center_compare"):
            self.on_done(op, self._show_scan)
        self.on_done("align.center_halves", self._show_halves)
        self.on_done("align.curve_loop", self._show_rounds)
        self.on_done("align.curve_climb", self._show_climb)
        self.on_done("align.geometry_loop", self._show_geometry)
        self.on_done("align.curve_holdout", self._show_holdout)
        self.on_done("align.roll_scan", self._show_rolls)
        self.view = self.viewer("align")
        self.plot = self.graph(
            "focus",
            "center px (full resolution)",
            "focus",
            empty="Sweep, Compare by eye, Tilt scan, Auto curve, Hold-out or Roll scan draws its focus here",
        )
        self.plot.sigPlotSignal.connect(self._clicked)
        self.view.model.mouse_drag_callbacks.append(self._press)
        self.view.model.dims.events.current_step.connect(self._stepped)
        text = self.view.model.text_overlay
        text.position, text.color, text.font_size = "top_left", "yellow", 14
        self.verdict = qt.QLabel(wordWrap=True)
        split = qt.QSplitter(qt.Qt.Vertical)
        split.addWidget(self.view)
        split.addWidget(self.plot)
        split.setSizes([700, 220])
        layout = qt.QVBoxLayout(self)
        layout.addWidget(self.verdict)
        layout.addWidget(split, 1)
        self.mode: str | None = None  # what the viewer shows
        # The value of `_key` each sweep candidate or montage tile shows, its
        # label, the one picked, and the tiles as (y, x, height, width).
        self._values: list[float] = []
        self._labels: list[str] = []
        self._key: str | None = None
        self._pick: float | None = None
        self._tiles: list[tuple[int, int, int, int]] = []
        # Kept: "rings" and "sweep", those results; "job", the tilt scan,
        # center compare or roll scan shown.
        # The curve or geometry loop shown last: Roll scan and Apply roll apply
        # its curve to its own scan, whichever is in view.
        self._loop: JobState | None = None
        self._stage: StageDialog | None = None
        self._tag: str | None = None
        self._turn: str | None = None  # the scan in view's, `raw.range_check`

        estimate_ops = ("align.rings", "align.center_estimate", "align.center_halves")
        self.estimates = self.section("Center estimate", *estimate_ops, step=True)
        self.estimator = qt.QComboBox()
        self.estimator.setToolTip(
            "Vo: the sinogram's Fourier symmetry; entropy: the slice's least entropy; phase correlation: the first"
            " projection against the mirror of the one 180° from it; half turns (a full turn): where the two half"
            " turns, each reconstructed alone, agree; rings: the mean projection's over a full turn"
        )
        self.estimates.addRow("method", self.estimator)
        self.ring_step = spin(1, 1000, 10)
        self.ring_bands = spin(1, 16, 4)
        self.estimates.addRow("every n-th", self.ring_step)
        self.estimates.addRow("row bands", self.ring_bands)
        self.estimate_button = button("Estimate center", self.estimate, "the sweep's center, not a decision")
        self.decide_rings_button = button("Decide center (rings)", self.decide_rings)
        self.estimates.addRow(self.estimate_button, self.decide_rings_button)
        self.estimate_out = qt.QLabel(wordWrap=True)
        self.estimates.addRow(self.estimate_out)
        self.estimator.currentTextChanged.connect(self._estimator)

        sweep = self.section("Center sweep", step=True)
        self.center = qt.QLineEdit()
        self.half = dspin(0, 2000, 24, 1)
        self.cstep = dspin(0.05, 100, 1, 2, 0.5)
        self.tilt = qt.QLineEdit(placeholderText="project's, else 20")
        self.slice = qt.QLineEdit(placeholderText="z band middle")
        self.bin = spin(0, 64, 0)
        self.bin.setSpecialValueText("auto")
        self.bin.setToolTip(
            "reconstruct binned to this, a multiple of the scan's binning; auto: the scan's, at least 2, as noise"
            " hides the sample of a scan whose pixels are finer than what it resolves; slice is then a row of that volume"
        )
        # Two fields a row: a row each would not fit the parameters in a 1000 px window.
        at = qt.QHBoxLayout()
        at.addWidget(self.center, 1)
        at.addWidget(qt.QLabel("slice"))
        at.addWidget(self.slice, 1)
        sweep.addRow("center px", at)
        around = qt.QHBoxLayout()
        around.addWidget(self.half, 1)
        around.addWidget(qt.QLabel("step px"))
        around.addWidget(self.cstep, 1)
        around.addWidget(qt.QLabel("bin"))
        around.addWidget(self.bin, 1)
        sweep.addRow("± px", around)
        self.tilt_row(sweep, self.tilt)
        sweep.addRow(button("Sweep", self.sweep))
        self.widen = button("Widen range", self._widen, "the peak is at an edge: sweep again around it, twice as wide")
        self.widen.hide()
        sweep.addRow(self.widen)
        sweep.addRow(
            button("Compare by eye", self.compare, "the best and its rivals reconstructed whole (job)"),
            button("Decide selected center", self.decide_center),
        )

        tilt = self.section("Tilt", "align.tilt_scan", step=True)
        self.tilts = qt.QLineEdit("16 18 20 22 24")
        tilt.addRow("tilts °", self.tilts)
        tip = "each tilt's band-middle slice, by the scan's center (job)"
        tilt.addRow(button("Tilt scan", self.tilt_scan, tip), button("Decide selected tilt", self.decide_tilt))

        curve = self.section("Shift curve", *CURVE_METHODS.values(), step=True)
        self.new_tag = qt.QLineEdit(placeholderText="<scan>_curve, the first free")
        self.rounds = spin(1, 100, 12)
        self.rounds.setPrefix("at most ")
        self.rounds.setSuffix(" rounds")
        self.with_roll = qt.QCheckBox("with roll")
        self.with_roll.setToolTip(
            "the curve and a roll scan repeated until the roll stops moving, the frames turned by it"
            " (align.geometry_loop): a center is that of the roll its curve was found at"
        )
        # Beside the one field of the group that gives way: a row or a wider row would not fit the least window.
        new = qt.QHBoxLayout()
        new.addWidget(self.new_tag, 1)
        new.addWidget(self.with_roll)
        curve.addRow("new tag", new)
        self.seed = qt.QLineEdit(placeholderText="none: the frames as they are")
        tip = "an align.stage_curve artifact: the stage's runout, taken out before the curve is found; Enter draws it"
        self.seed.setToolTip(tip)
        self.seed.returnPressed.connect(self._show_seed)
        pick = button("…", self._pick_seed, "pick a stage curve, or any scan's curve")
        pick.setMaximumWidth(32)
        seed = qt.QHBoxLayout()
        seed.addWidget(self.seed, 1)
        seed.addWidget(pick)
        curve.addRow("stage curve", seed)
        stage = button("Stage curve…", self.stage_dialog, "one made of curves kept on the shelf, of any beamtime")
        keep = button("Keep curve", self.keep_curve, "the shown loop's curve kept on the shelf, outside projects")
        curve.addRow(stage, keep)
        self.method = qt.QComboBox()
        self.method.setToolTip(
            "focus climb: the curve and the center climbed on the focus of a band of the volume;"
            " reprojection rounds: each round the frames measured against the volume, which the next round rebuilds"
        )
        self.method.currentTextChanged.connect(lambda m: self.rounds.setEnabled(CURVE_METHODS.get(m) == "align.curve_loop"))
        self.rounds.setEnabled(False)
        self.on_gpu = qt.QCheckBox("on GPU", checked=True)
        self.on_gpu.setToolTip(
            "the scan's frames held on the GPU while the curve is found;"
            " off: in host memory, for a GPU the scan does not fit"
        )
        method = qt.QHBoxLayout()
        method.addWidget(self.method, 1)
        method.addWidget(self.on_gpu)
        curve.addRow("method", method)
        tip = (
            "the frames' shift curve found on the volume picked in the project tree,"
            " the frames moved by it and reconstructed (job)"
        )
        auto = button("Auto curve", self.curve_loop, tip)
        tip = (
            "whether the method finds the stage's motion or fits the frames' noise: the even and the odd frames"
            " aligned apart, each half's curve scored on the other half (job, about as long as Auto curve)"
        )
        holdout = button("Hold-out", self.curve_holdout, tip)
        run = qt.QHBoxLayout()
        run.addWidget(self.rounds, 1)
        run.addWidget(holdout)
        curve.addRow(auto, run)
        self.gate(self.rounds.setVisible, offers("align.curve_loop"))
        self.gate(holdout.setVisible, offers("align.curve_holdout"))
        self.rolls = qt.QLineEdit("-0.4 -0.2 0 0.2 0.4", toolTip="rolls °")
        tip = "the shown loop's curve applied, the frames turned by each roll and reconstructed (job)"
        curve.addRow(button("Roll scan", self.roll_scan, tip), self.rolls)
        tip = "the shown loop's curve applied, the frames turned by the decided roll and reconstructed (job)"
        curve.addRow(
            button("Decide roll", self.decide_roll, "the picked roll tile, else the roll scan's found roll"),
            button("Apply roll", self.apply_roll, tip),
        )
        # A roll is a tilted axis's: without it the rows go, and the box unchecks so no call states one.
        rows = curve.rowCount()

        def roll(on: bool) -> None:
            for r in (rows - 2, rows - 1):
                curve.setRowVisible(r, on)
            self.with_roll.setVisible(on)
            if not on:
                self.with_roll.setChecked(False)

        self.gate(roll, offers("align.roll_scan"))
        self.panel.addStretch(1)

    # Context ---------------------------------------------------------------

    def _offer_methods(self, f: ProjectFile) -> None:
        """The curve methods project file `f` runs, the picked one kept if it is one."""
        names = [m for m, o in CURVE_METHODS.items() if REGISTRY[o].refusal(f) is None]
        if names != [self.method.itemText(i) for i in range(self.method.count())]:
            picked = self.method.currentText()
            self.method.clear()
            self.method.addItems(names)
            if picked in names:
                self.method.setCurrentText(picked)

    def follow(self, f: ProjectFile) -> None:
        super().follow(f)
        self._offer_methods(f)
        names = [n for n, (op, _) in ESTIMATES.items() if REGISTRY[op].refusal(f) is None]
        # Every project.toml change calls this: the method picked stays.
        if names != [self.estimator.itemText(i) for i in range(self.estimator.count())]:
            self.estimator.clear()
            self.estimator.addItems(names)
        # A choice of one is not offered: the panel fits a 1000 px window.
        self.estimates.setRowVisible(self.estimator, len(names) > 1)
        self.center.setPlaceholderText(f"scan's, else {names[0]}")

    def on_context(self) -> None:
        super().on_context()
        if self.win.tag == self._tag:
            return
        self._tag = self.win.tag
        self._show_mode(None)
        self.verdict.clear()
        # The center stated, or estimated, the slice and the new tag are the
        # last scan's.
        self.center.clear()
        self.slice.clear()
        self.new_tag.clear()
        self.estimate_out.clear()
        self._turn = None
        self._open_arc()

    def on_turn(self, r: Result) -> None:
        self._turn = r.kind
        self._open_arc()

    def _estimator(self, name: str) -> None:
        """The rows of the method picked: rings has its own."""
        rings = name == "Rings"
        for w in (self.ring_step, self.ring_bands):
            self.estimates.setRowVisible(w, rings)
        self.decide_rings_button.setVisible(rings)
        self.estimate_out.clear()
        self._open_arc()

    def _open_arc(self) -> None:
        """Rings, which refuses a scan short of a full turn, not offered on one."""
        if self.estimator.currentText() != "Rings" or self._turn in (None, "full"):
            self.estimate_button.setEnabled(True)
            return
        self.estimate_button.setEnabled(False)
        badge(self.estimate_out, f"{self._turn} turn: {OPEN_ARC}; estimate this scan's center another way", BAD)

    def _show_mode(self, mode: str | None) -> None:
        self.mode = mode
        self._values, self._labels, self._key, self._pick, self._tiles = [], [], None, None, []
        self.view.clear()
        self.view.model.text_overlay.visible = False
        self.plot.clear()
        self.plot.getYAxis().setLabel("focus")
        self.widen.hide()

    def _montage(self, rows: list[list[tuple[np.ndarray, float, str]]], key: str) -> None:
        """Each (image, value of `key`, label) in `rows`, on its own window, a
        labelled tile of one montage layer: napari takes 0.1 s a layer. A tile
        is picked by a click on it or the plot."""
        tiles = [[to_u8(a, window(a)) for a, _, _ in r] for r in rows]
        # A frame drawn in the gap stays visible zoomed out to the whole montage.
        gap = max(GAP, max(max(t.shape) for r in tiles for t in r) // 32)
        at, _ = origins(tiles, gap)
        self._tiles = [(y, x, *t.shape) for r, ats in zip(tiles, at) for t, (y, x) in zip(r, ats)]
        self._values = [v for r in rows for _, v, _ in r]
        self._labels = [label for r in rows for _, _, label in r]
        self._key = key
        self.view.model.add_image(grid(tiles, gap), name=self.mode, contrast_limits=(0, 255), colormap="gray")
        # Pixel i spans i ± 0.5: the frame's line runs mid-gap.
        e = (gap + 1) / 2
        self.view.add_overlay(
            Shapes(
                [np.array([[y - e, x - e], [y + h - 1 + e, x + w - 1 + e]]) for y, x, h, w in self._tiles],
                shape_type="rectangle",
                name="frames",
                edge_width=gap,
                edge_color="transparent",
                face_color="transparent",
            )
        )
        # A label in screen px hangs from its tile's corner into the tile
        # ("lower_left" of a point): the gaps are too narrow for it zoomed out.
        self.view.add_overlay(
            Points(
                [(y - 0.5, x - 0.5) for y, x, _, _ in self._tiles],
                name="labels",
                size=0,
                border_width=0,
                face_color="transparent",
                features={"label": self._labels},
                text={"string": "{label}", "anchor": "lower_left", "color": "yellow", "size": 12},
            )
        )

    def _choose(self, v: float) -> None:
        """`v` picked: the sweep's candidate showing it on the slider, or the
        tiles showing it framed; marked on the plot."""
        self._pick = v
        model = self.view.model
        if self.mode == "sweep":
            i = self._values.index(v)
            model.dims.set_current_step(0, i)
            model.text_overlay.text = self._labels[i]
        else:
            model.layers["frames"].edge_color = ["blue" if x == v else "transparent" for x in self._values]
        self.plot.removeMarker("picked")
        self.plot.addXMarker(v, legend="picked", color="blue")

    def _stepped(self, event=None) -> None:
        # The slider moved: its candidate picked.
        if self.mode == "sweep" and self._values:
            self._choose(self._values[self.view.model.dims.current_step[0]])

    def _press(self, viewer, event):
        """A click on a tile, not a drag of the view, picks it."""
        if event.button != 1 or not self._tiles:
            return
        at = yield from clicked(event)
        if at is None:
            return
        y, x = at
        for (ty, tx, h, w), v in zip(self._tiles, self._values):
            if ty <= y < ty + h and tx <= x < tx + w:
                self._choose(v)

    def _picked(self, key: str) -> float | None:
        """The picked tile's `key`, None with the user told to pick one."""
        if self._key != key or self._pick is None:
            self.say(f"{self.NAME}: click a {key} tile")
            return None
        return self._pick

    # Center estimate -------------------------------------------------------

    def estimate(self) -> None:
        tag = self.need("tag")
        if not tag:
            return
        op, method = ESTIMATES[self.estimator.currentText()]
        if op == "align.rings":
            params = {"tag": tag, "step": self.ring_step.value(), "bands": self.ring_bands.value()}
        elif op == "align.center_halves":
            try:
                self.submit(op, {"tag": tag, "center_px": _opt(self.center)})
            except ValueError as e:
                self.say(f"Align: {e}")
            return
        else:
            params = {"tag": tag, "method": method}
        self.run(op, params, failed=lambda msg: badge(self.estimate_out, msg))

    def _show_estimate(self, r: Result) -> None:
        name = next(n for n, (_, m) in ESTIMATES.items() if m == r.method)
        if r.slices is not None:
            on = f"slices {r.slices[0]}–{r.slices[1]}"
        else:
            on = "projections {:g}° and {:g}°".format(*r.pair_deg)
        badge(self.estimate_out, f"{name}: center {r.center_px:.2f} px on {on}, the sweep's center", GOOD)
        self.center.setText(f"{r.center_px:.2f}")

    def _show_halves(self, st: JobState) -> None:
        r = st.result
        at = f"{r['center_px']:.2f} px on slices {r['slices'][0]}–{r['slices'][1]}"
        if not r["trustworthy"]:
            best = max(r["agreement"])
            badge(self.estimate_out, f"Half turns: best agreement {best:.2f} at {at}: the halves differ (the sample moved?)", BAD)
            return
        badge(self.estimate_out, f"Half turns: center {at}, the sweep's center", GOOD)
        self.center.setText(f"{r['center_px']:.2f}")

    def _show_rings(self, p: dict, r: Result) -> None:
        self.keep("rings", p, r)
        self._show_mode("rings")
        mean = r.arrays["mean"]
        scan, _ = scans.find(self.project, p["tag"])
        col = units.center_for_scan(scan, r.center_px)
        h = mean.shape[0]
        self.view.model.add_image(mean, name="mean", contrast_limits=window(mean), colormap="gray")
        lines = [np.array([[0, col], [h - 1, col]])]
        for b in r.bands:
            c = units.center_for_scan(scan, b.center_px)
            lines.append(np.array([[b.rows[0], c], [b.rows[1] - 1, c]]))
        self.view.add_outlines(
            lines,
            shape_type="line",
            name="centers",
            edge_color=["yellow"] + ["cyan"] * len(r.bands),
            px=2,
        )
        color = GOOD if r.prominence >= TRUSTWORTHY else WARN
        bands = ", ".join(f"{b.center_px:.1f}" for b in r.bands)
        badge(
            self.estimate_out,
            f"center {r.center_px:.2f} px, prominence {r.prominence:.1f}; bands {bands} "
            f"(spread {r.band_spread_px:.1f} px), the sweep's center",
            color,
        )
        self.center.setText(f"{r.center_px:.2f}")

    def decide_rings(self) -> None:
        r = self.kept("rings")
        if r is None:
            self.say("Align: run Rings first")
            return
        self.decide("center_px", r.center_px, [self.figure("align.rings", r)], "rings")

    # Center sweep ----------------------------------------------------------

    def sweep(self, center: float | None = None, half: float | None = None) -> None:
        tag = self.need("tag")
        if not tag:
            return
        try:
            params = {
                "tag": tag,
                "center_px": center if center is not None else _opt(self.center),
                "half_width_px": half if half is not None else self.half.value(),
                "step_px": self.cstep.value(),
                "tilt_deg": _opt(self.tilt),
                "slice": None if not self.slice.text().strip() else int(self.slice.text()),
                "bin": self.bin.value() or None,
            }
        except ValueError as e:
            self.say(f"Align: {e}")
            return
        badge(self.verdict, f"sweeping {tag} …")
        self.run("align.center_sweep", params, failed=lambda msg: badge(self.verdict, msg))

    def _show_sweep(self, p: dict, r: Result) -> None:
        self.keep("sweep", p, r)
        self._show_mode("sweep")
        v = r.verdict
        model = self.view.model
        # One candidate at a time, full size, flipped through on the slider:
        # side by side, 49 are too small to judge. On the best's window, so a
        # flip changes the focus alone.
        frames = r.arrays["frames"]
        model.add_image(frames, name="sweep", contrast_limits=window(frames[v.index]), colormap="gray")
        model.dims.axis_labels = ("candidate", "y", "x")
        role = {x.index: " (rival)" for x in v.rivals} | {v.index: " (best)"}
        self._values = list(r.candidates_px)
        self._labels = [f"center {c:.2f} px{role.get(i, '')}" for i, c in enumerate(self._values)]
        self._key = "center_px"
        model.text_overlay.visible = True
        self._choose(self._values[v.index])
        self.plot.addCurve(r.candidates_px, r.focus, legend="focus", symbol="o", color="black")
        self.plot.addXMarker(v.center_px, legend="best", color="green")
        for x in v.rivals:
            self.plot.addXMarker(x.center_px, legend=f"rival {x.index}", color="orange")
        self.plot.setGraphTitle(", ".join(["best (green)", *(["rivals (orange)"] if v.rivals else []), PICKED]))
        self.plot.getXAxis().setLabel("center px (full resolution)")
        lo, hi = r.scored
        on = f"slice {lo}" if lo == hi else f"slices {lo}-{hi}"
        head = f"{v.kind}: center {v.center_px:.2f} px on {on} at bin {r.bin}, {units.beam(r.tilt_deg)}"
        head += f" (center from {r.center_from})"
        if v.kind == "resolved":
            badge(self.verdict, head, GOOD)
        elif v.kind == "railed":
            badge(self.verdict, f"{head}; the peak is at the sweep's edge", WARN)
            self.widen.show()
        elif v.kind == "ambiguous":
            rivals = ", ".join(f"{x.center_px:.2f} (−{x.deficit:.1%})" for x in v.rivals)
            badge(self.verdict, f"{head}; rivals {rivals}: compare them by eye", WARN)
        else:
            badge(self.verdict, f"{head}; no sample on this slice: check the z band", BAD)

    def _clicked(self, event: dict) -> None:
        """A click on the plot picks the candidate or tiles nearest it."""
        if event.get("event") == "mouseClicked" and self._values:
            self._choose(min(self._values, key=lambda v: abs(v - event["x"])))

    def _widen(self) -> None:
        r = self.kept("sweep")
        if r is not None:
            self.sweep(center=r.verdict.center_px, half=r.candidates_px[-1] - r.candidates_px[0])

    def compare(self) -> None:
        r = self.kept("sweep")
        tag = self.need("tag")
        if r is None or not tag:
            self.say("Align: sweep first")
            return
        v = r.verdict
        centers = [v.center_px] + [x.center_px for x in v.rivals]
        if self._key == "center_px" and self._pick not in (None, *centers):
            centers.append(self._pick)
        if len(centers) < 2:
            self.say("Align: no rivals; flip to another candidate to compare with the best")
            return
        self.submit("align.center_compare", {"tag": tag, "centers_px": centers, "tilt_deg": r.tilt_deg})

    def decide_center(self) -> None:
        r, st = self.kept("sweep"), self.kept("job")
        if self.mode == "sweep" and r is not None:
            c = self._picked("center_px")
            if c is None:
                return
            method = "sweep" if r.verdict.kind == "resolved" and c == r.verdict.center_px else "eye"
            evidence = [self.figure("align.center_sweep", r), self._candidate(c)]
            self.decide("center_px", c, evidence, method)
        elif self.mode == "centers" and st is not None:
            c = self._picked("center_px")
            if c is not None:
                self.decide("center_px", c, [self.job_figure(st)], "eye")
        else:
            self.say("Align: sweep or compare first, then pick a center")

    def _candidate(self, c: float) -> str:
        """The picked candidate alone, as shown, saved to cite."""
        layer = self.view.model.layers["sweep"]
        img = png(to_u8(layer.data[self._values.index(c)], tuple(layer.contrast_limits)))
        name = figure_name("align.center_sweep").replace(".png", f"-c{c:.2f}.png")
        return figures.save(self.project.work_dir, name, img)

    # Tilt ------------------------------------------------------------------

    def tilt_scan(self) -> None:
        tag = self.need("tag")
        if not tag:
            return
        try:
            tilts = floats(self.tilts.text())
        except ValueError as e:
            self.say(f"Align: tilts: {e}")
            return
        self.submit("align.tilt_scan", {"tag": tag, "tilts_deg": tilts})

    def _show_scan(self, st: JobState) -> None:
        got = self.load(st.result["artifacts"][0])
        if got is None:
            return
        self.keep("job", st.params, st)
        arrays = got[1]
        layer = arrays["layer"]
        if st.op == "align.tilt_scan":
            self._show_mode("tilts")
            rows = st.result["tilts"]
            # The tilts' slices in one row, their xz planes in the row below.
            self._montage(
                [
                    [(a, t["tilt_deg"], f"{t['tilt_deg']:g}°") for t, a in zip(rows, layer)],
                    [(a[: t["depth"]], t["tilt_deg"], f"xz {t['tilt_deg']:g}°") for t, a in zip(rows, arrays["xz"])],
                ],
                "tilt_deg",
            )
            x = [t["tilt_deg"] for t in rows]
            self.plot.addCurve(x, [t["focus"] for t in rows], legend="focus", symbol="o", color="gray")
            self.plot.setGraphTitle(PICKED)
            self.plot.getXAxis().setLabel("tilt °")
            badge(
                self.verdict,
                f"job {st.id}: each tilt's band-middle slice at center {st.result['center_px']:.2f} px,"
                f" its xz plane below. The focus is {TILT_FOCUS}",
            )
        else:
            self._show_mode("centers")
            rows = st.result["centers"]
            self._montage([[(a, c["center_px"], f"{c['center_px']:.2f}") for c, a in zip(rows, layer)]], "center_px")
            x = [c["center_px"] for c in rows]
            self.plot.addCurve(x, [c["focus"] for c in rows], legend="focus", symbol="o", color="black")
            self.plot.setGraphTitle(PICKED)
            self.plot.getXAxis().setLabel("center px (full resolution)")
            badge(self.verdict, f"job {st.id}: each center's band-middle slice, {units.beam(st.result['tilt_deg'])}")

    def decide_tilt(self) -> None:
        st = self.kept("job")
        if self.mode != "tilts" or st is None:
            self.say("Align: run a tilt scan, then click a tilt tile")
            return
        t = self._picked("tilt_deg")
        if t is not None:
            self.decide("tilt_deg", t, [self.job_figure(st)], "eye")

    # Shift curve -----------------------------------------------------------

    def _scan_and_volume(self) -> tuple[str, str] | None:
        """The scan and the volume in view, the volume the scan's own or of
        a scan moved from it, as a curve measures frames against their own
        reconstruction; None, the user told, when they are not."""
        volume = self.need("volume")
        tag = volume and self.need("tag")
        if not tag:
            return None
        try:
            of = provenance(self.project.work_dir / volume).get("tag")
            s = self.project.data.find_scan(of) if of else None
            moved = s is not None and _moved_from(self.project.work_dir / s.h5) == tag
        except (OSError, Refused) as e:
            self.say(f"Align: {e}")
            return None
        if of != tag and not moved:
            self.say(f"Align: {volume} is of scan {of}, not of {tag} or a scan moved from it: pick {tag}'s volume")
            return None
        return tag, volume

    def curve_loop(self) -> None:
        if (picked := self._scan_and_volume()) is None:
            return
        tag, volume = picked
        with_roll = self.with_roll.isChecked()
        stem = f"{tag}_{'geometry' if with_roll else 'curve'}"
        new = self.new_tag.text().strip() or self.free_tag(stem)
        params = {"tag": tag, "volume": volume, "new_tag": new}
        name = CURVE_METHODS[self.method.currentText()]
        rounds = name == "align.curve_loop"
        if with_roll:
            name = "align.geometry_loop"
            params["method"] = "rounds" if rounds else "climb"
        if rounds:
            params["max_rounds"] = self.rounds.value()
        if seed := self.seed.text().strip():
            params["seed"] = seed
        if not self.on_gpu.isChecked():
            params["frames_on_gpu"] = False
        self.submit(name, params)

    def _show_rounds(self, st: JobState) -> None:
        self._loop = st
        self._show_mode("loop")
        rounds = st.result["rounds"]
        first, last = rounds[0], rounds[-1]
        # A job from before the frames were moved by the last round's curve has neither.
        center = st.result.get("center_px", last["center_px"])
        focus = [r["band_focus"] for r in rounds] + ([st.result["band_focus"]] if "band_focus" in st.result else [])
        self.plot.addCurve(list(range(len(focus))), focus, legend="focus", symbol="o", color="black")
        self.plot.setGraphTitle("each round's mean focus over the band, round 0 the volume it started from")
        self.plot.getXAxis().setLabel("round")
        # The bands' layers in one row, their xz planes in the row below, if the loop kept them and the file is there.
        planes = st.result.get("planes")
        got = planes and self.load(planes)
        if got:
            arrays = got[1]
            self._montage(
                [
                    [(a, k, f"round {k}") for k, a in enumerate(arrays["layer"])],
                    [(a, k, f"xz {k}") for k, a in enumerate(arrays["xz"])],
                ],
                "round",
            )
        head = (
            f"job {st.id}: {len(rounds) - 1} rounds, center {first['center_px']:.2f} → {center:.2f} px,"
            f" focus {focus[-1] / focus[0] - 1:+.0%}; Roll scan and Apply roll apply its last curve"
        )
        if st.result.get("seed_gain") is not None:
            head += f"; the stage curve gave round 0 focus {st.result['seed_gain']:+.0%}"
        # The curve rule's other ways to end; the change rule's two need no word.
        reason = st.result.get("stop_reason")
        reason = None if reason in ("converged", "budget") else reason
        if st.result["converged"]:
            badge(self.verdict, f"{head}; converged" + (f": {reason}" if reason else ""), GOOD)
        elif reason:
            badge(self.verdict, f"{head}; not converged: {reason}", WARN)
        else:
            moving = f"the curve still moving {last['change_px']:.2f} px"
            badge(self.verdict, f"{head}; not converged within {st.params['max_rounds']} rounds: {moving}", WARN)

    def _show_climb(self, st: JobState) -> None:
        self._loop = st
        self._show_mode("loop")
        r = st.result
        levels = r["levels"]
        x = 0
        for i, level in enumerate(levels):
            # The last level black, the ones before it lighter.
            grey = round(0xD0 * (len(levels) - 1 - i) / max(len(levels) - 1, 1))
            focus = level["focus"]
            gain = [f / focus[0] for f in focus]
            xs = list(range(x, x + len(gain)))
            legend = f"bin {level['bin']} {level['climbed']}"
            self.plot.addCurve(xs, gain, legend=legend, symbol="o", color=f"#{grey:02x}{grey:02x}{grey:02x}")
            x += len(gain)
        self.plot.setGraphTitle("each evaluation's band focus over its level's start, the coarsest level first")
        self.plot.getXAxis().setLabel("evaluation")
        head = (
            f"job {st.id}: center {r['center_px']:.2f} px, focus {r['end_focus'] / r['start_focus'] - 1:+.0%}; "
            + ("Roll scan and Apply roll apply its curve" if tilted(self.project.data) else f"it is scan {st.params['new_tag']}'s")
        )
        if r.get("seed_gain") is not None:
            head += f"; the stage curve gave the band focus {r['seed_gain']:+.0%}"
        last = levels[-1]
        stop = last["message"]
        if r["converged"]:
            gain = last.get("tail_gain")
            flat = f", focus {gain:+.2%} over the last {PLATEAU_EVALS}" if gain is not None and gain < PLATEAU_GAIN else ""
            badge(self.verdict, f"{head}; converged ({stop}{flat})", GOOD)
        elif railed := last["railed"]:
            # A frames level can rail thousands of frames.
            named = ", ".join(railed[:3]) + (f" and {len(railed) - 3} more" if len(railed) > 3 else "")
            badge(self.verdict, f"{head}; not converged: {named} at the bound", WARN)
        else:
            badge(self.verdict, f"{head}; not converged: {stop}", WARN)

    def _show_geometry(self, st: JobState) -> None:
        """The last cycle's roll scan as a roll scan shows, every cycle's on
        the plot: the loop is the curve to keep and the roll to decide."""
        r = st.result
        cycles = r["cycles"]
        last = cycles[-1]["roll"]
        got = self.load(last["artifact"])
        if got is None:
            return
        arrays = got[1]
        self._loop = st
        self.keep("job", st.params, st)
        self._show_mode("geometry")
        self._roll_tiles(last["values_deg"], arrays)
        for i, c in enumerate(cycles):
            # The last cycle black, the ones before it lighter.
            grey = round(0xD0 * (len(cycles) - 1 - i) / max(len(cycles) - 1, 1))
            scan, color = c["roll"], f"#{grey:02x}{grey:02x}{grey:02x}"
            self.plot.addCurve(scan["values_deg"], scan["focus"], legend=f"cycle {i + 1}", symbol="o", color=color)
        self.plot.addXMarker(r["roll_deg"], legend="found", color="green")
        self.plot.setGraphTitle(f"each cycle's roll scan, the last black; the scan's roll (green); {PICKED}")
        self.plot.getXAxis().setLabel("roll °")
        head = (
            f"job {st.id}: {len(cycles)} cycles, center {cycles[0]['center_px']:.2f} → {r['center_px']:.2f} px,"
            f" roll {cycles[0]['roll_deg']:.3g} → {r['roll_deg']:.3g}°; the last cycle's roll scan shown"
        )
        if r["converged"]:
            badge(self.verdict, f"{head}; converged, Decide roll records the roll", GOOD)
        else:
            left = f"its roll scan {last['verdict']}, next roll {cycles[-1]['next_roll_deg']:.3g}°"
            badge(self.verdict, f"{head}; not converged: {left}", WARN)

    def curve_holdout(self) -> None:
        if (picked := self._scan_and_volume()) is None:
            return
        tag, volume = picked

        def free(t: str) -> bool:
            halves = (f"{t}_{half}{moved}" for half in ("even", "odd") for moved in ("", "_moved"))
            return all(self.project.data.find_scan(h) is None for h in halves)

        new = self.new_tag.text().strip() or self.free_tag(f"{tag}_holdout", free)
        method = CURVE_METHODS[self.method.currentText()].removeprefix("align.curve_")
        params = {"tag": tag, "volume": volume, "new_tag": new, "method": method}
        if not self.on_gpu.isChecked():
            params["frames_on_gpu"] = False
        self.submit("align.curve_holdout", params)

    def _show_holdout(self, st: JobState) -> None:
        self._show_mode("holdout")
        halves = st.result["halves"]
        for h, color in zip(halves, ("black", "gray")):
            gains = [h["own_gain"], h["held_gain"], h["center_gain"]]
            self.plot.addCurve([0, 1, 2], gains, legend=f"{h['tag']}'s curve", symbol="o", color=color)
        self.plot.setGraphTitle("each half's curve: the even frames' (black), the odd frames' (gray)")
        self.plot.getXAxis().setLabel("0: its own half, 1: the half it never saw, 2: that half by its center alone")
        self.plot.getYAxis().setLabel("band focus gain")
        told = "; ".join(
            f"{h['tag']}'s curve {h['own_gain']:+.1%} on its own half, {h['held_gain']:+.1%} on {h['held']},"
            f" {h['center_gain']:+.1%} by its center alone"
            for h in halves
        )
        head = f"job {st.id}: {st.result['method']} held out: {told}"
        if loose := [h["tag"] for h in halves if not h["converged"]]:
            badge(self.verdict, f"{head}; {', '.join(loose)} did not converge", WARN)
        elif any(h["held_gain"] <= h["center_gain"] for h in halves):
            badge(self.verdict, f"{head}; a curve does no more than its center on the half it never saw: noise", BAD)
        else:
            badge(self.verdict, f"{head}; the stage's where the first two are near and well over the third")

    def _pick_seed(self) -> None:
        path = self.pick_curve("Stage curve")
        if path:
            self.set_seed(path)

    def set_seed(self, path: str) -> None:
        """`path` in the stage-curve field, under the work directory as
        relative to it, and shown."""
        self.seed.setText(under(path, self.project.work_dir))
        self._show_seed()

    def _show_seed(self) -> None:
        """The curve in the stage-curve field as Auto curve starts from it:
        its smooth part, mean removed."""
        name = self.seed.text().strip()
        if not name:
            return
        try:
            meta, a = load_h5(self.project.work_dir / name)
        except (OSError, KeyError, ValueError) as e:
            self.say(f"Align: stage curve {name}: {e}")
            return
        if not {"theta_deg", "dy_px", "dx_px"} <= set(a):
            self.say(f"Align: {name} is not a stage curve or a curve")
            return
        self._show_mode("seed")
        u = runout(a)
        for k, color in (("dx_px", "black"), ("dy_px", "gray")):
            self.plot.addCurve(a["theta_deg"], u[k] - u[k].mean(), legend=k, color=color)
        self.plot.setGraphTitle("the stage curve: dx (black), dy (gray)")
        self.plot.getXAxis().setLabel("stage angle °")
        self.plot.getYAxis().setLabel("shift px (full resolution)")
        if meta.get("kind") != "stage_curve":
            less = " less the drift its climb read" if "dx_drift" in a else ""
            badge(self.verdict, f"{name}: scan {meta.get('tag')}'s curve, its smooth part{less}")
            return
        rs = ", ".join(f"{s['tag']} {s['r_dx']:.2f}/{s['r_dy']:.2f}" for s in meta["sources"])
        head = f"{name}: the mean of {meta['n_curves']} curves, r dx/dy {rs}"
        if min(min(s["r_dx"], s["r_dy"]) for s in meta["sources"]) < STAGE_R:
            badge(self.verdict, f"{head}; under {STAGE_R}: another stage or detector, or an unconverged loop", WARN)
        else:
            badge(self.verdict, head, GOOD)

    def stage_dialog(self) -> None:
        if self._stage is None:
            self._stage = StageDialog(self)
        self._stage.show()
        self._stage.raise_()
        self._stage.refresh()

    def keep_curve(self) -> None:
        st = self._loop
        if st is None:
            self.say("Align: run Auto curve first")
            return
        # A geometry loop's `converged` is its roll's; the curve to keep is its last cycle's.
        cycles = st.result.get("cycles")
        if not (cycles[-1]["curve_converged"] if cycles else st.result["converged"]):
            self.say(f"Align: job {st.id} did not converge; keep a converged loop's curve only")
            return
        self.run(
            "align.stage_keep",
            {"curve": st.result["curve"]},
            lambda r: self.say(f"Align: {'kept' if r.new else 'already kept'} on the shelf: {r.kept}", 10),
        )

    def roll_scan(self) -> None:
        st = self._loop
        if st is None:
            self.say("Align: run Auto curve first, or pick one of its curves under artifacts in the project tree")
            return
        try:
            rolls = floats(self.rolls.text())
        except ValueError as e:
            self.say(f"Align: rolls: {e}")
            return
        self.submit("align.roll_scan", {"tag": st.params["tag"], "curve": st.result["curve"], "rolls_deg": rolls})

    def _show_rolls(self, st: JobState) -> None:
        r = st.result
        got = self.load(r["artifacts"][0])
        if got is None:
            return
        arrays = got[1]
        self.keep("job", st.params, st)
        self._show_mode("rolls")
        rolls = r["rolls"]
        self._roll_tiles([x["roll_deg"] for x in rolls], arrays)
        x, focus = [t["roll_deg"] for t in rolls], [t["focus"] for t in rolls]
        self.plot.addCurve(x, focus, legend="focus", symbol="o", color="black")
        self.plot.getXAxis().setLabel("roll °")
        v = r["verdict"]
        self.plot.setGraphTitle(f"found (green); {PICKED}" if v["kind"] == "resolved" else PICKED)
        head = f"job {st.id}: {v['kind']}, each roll's band-middle slice at center {r['center_px']:.2f} px"
        if v["kind"] == "resolved":
            self.plot.addXMarker(r["roll_deg"], legend="found", color="green")
            badge(self.verdict, f"{head}: roll {r['roll_deg']:.3g}°, Decide roll records it", GOOD)
        elif v["kind"] == "railed":
            badge(self.verdict, f"{head}; the peak is at the range's edge: move the rolls toward it", WARN)
        elif v["kind"] == "ambiguous":
            badge(self.verdict, f"{head}; rivals {', '.join(f'{x:g}°' for x in v['rivals'])}: compare by eye", WARN)
        else:
            badge(self.verdict, f"{head}; the focus does not change with roll", BAD)

    def _roll_tiles(self, rolls: list[float], arrays: dict[str, np.ndarray]) -> None:
        """The rolls' slices in one row, their xz planes in the row below."""
        self._montage(
            [
                [(a, x, f"{x:g}°") for x, a in zip(rolls, arrays["layer"])],
                [(a, x, f"xz {x:g}°") for x, a in zip(rolls, arrays["xz"])],
            ],
            "roll_deg",
        )

    def decide_roll(self) -> None:
        st = self.kept("job")
        if self.mode not in ("rolls", "geometry") or st is None:
            self.say("Align: run a roll scan, then click a roll tile or take the roll it found")
            return
        if self._pick is not None:
            self.decide("roll_deg", self._pick, [self.job_figure(st)], "eye")
        elif self.mode == "geometry":
            # The roll the loop's scan is turned by, which its last roll scan did not move.
            if st.result["converged"]:
                self.decide("roll_deg", st.result["roll_deg"], [self.job_figure(st)], "focus")
            else:
                self.say("Align: the loop did not converge: click a roll tile")
        elif st.result["verdict"]["kind"] == "resolved":
            self.decide("roll_deg", st.result["roll_deg"], [self.job_figure(st)], "focus")
        else:
            self.say("Align: the roll scan found no roll: click a roll tile")

    def apply_roll(self) -> None:
        """The loop's curve again, its frames also turned by the decided roll."""
        st = self._loop
        if st is None:
            self.say("Align: run Auto curve first, or pick one of its curves under artifacts in the project tree")
            return
        if self.project.data.geometry.roll_deg is None:
            self.say("Align: decide a roll first: Roll scan, then Decide roll")
            return
        new = self.free_tag(f"{st.params['new_tag']}_roll")
        params = {"tag": st.params["tag"], "curve": st.result["curve"], "new_tag": new}
        # Its recipe is the loop's volume's: without the file, the project's would be taken for it.
        prov = self.load(st.params["volume_out"], provenance)
        if prov is None:
            return
        if "recipe" in prov:
            params["recipe"] = json.loads(prov["recipe"])
        self.submit("align.roll_apply", params)


class StageDialog(qt.QDialog):
    """A stage curve made from curves kept on the shelf (`align.stage_keep`):
    the checked ones drawn as `align.stage_curve` averages them, with their
    mean and each one's correlation with it; Make writes that mean into the
    project and puts it in the Align tab's stage-curve field."""

    COLUMNS = ("tag", "r dx", "r dy", "cc", "tilt °", "kept", "project")

    def __init__(self, tab: AlignTab):
        super().__init__(tab)
        self.tab = tab
        self.setWindowTitle("Stage curve")
        self.resize(900, 760)
        self.where = qt.QLabel(wordWrap=True, textFormat=qt.Qt.PlainText)
        self.table = qt.QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(qt.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._draw)
        self.table.itemSelectionChanged.connect(self._draw)
        empty = "check kept curves to draw them and their mean"
        self.dx = tab.graph("stage dx", "stage angle °", "dx px (full resolution)", empty=empty)
        self.dy = tab.graph("stage dy", "stage angle °", "dy px (full resolution)", empty=empty)
        self.made = qt.QLabel(wordWrap=True, textFormat=qt.Qt.PlainText)
        tip = "curve files kept on the shelf: last curves of converged loops, of this stage and detector"
        add = button("Add files…", self._add, tip)
        make = button("Make", self._make, "the checked curves' mean written under artifacts and put in the field")
        row = qt.QHBoxLayout()
        row.addWidget(add)
        row.addStretch(1)
        row.addWidget(make)
        split = qt.QSplitter(qt.Qt.Vertical, childrenCollapsible=False)
        for w in (self.table, self.dx, self.dy):
            split.addWidget(w)
        layout = qt.QVBoxLayout(self)
        layout.addWidget(self.where)
        layout.addWidget(split, 1)
        layout.addWidget(self.made)
        layout.addLayout(row)
        self._shelf: Result | None = None

    def refresh(self) -> None:
        self.tab.run("align.stage_shelf", {}, self._fill, channel="align-shelf", failed=self.made.setText)

    def checked(self) -> list[int]:
        """The checked rows: the shelf's curves, oldest first."""
        return [i for i in range(self.table.rowCount()) if self.table.item(i, 0).checkState() == qt.Qt.Checked]

    def _fill(self, r: Result) -> None:
        was = {self._shelf.curves[i].curve for i in self.checked()} if self._shelf is not None else set()
        self._shelf = r
        n = len(r.left_out)
        left_out = f"\n{n} file{'s' if n > 1 else ''} left out: {'; '.join(r.left_out)}" if n else ""
        self.where.setText(f"{len(r.curves)} curves kept on the shelf, {r.shelf}{left_out}")
        self.table.blockSignals(True)
        self.table.setRowCount(len(r.curves))
        for i, c in enumerate(r.curves):
            tag = qt.QTableWidgetItem(c.tag or "")
            tag.setFlags(tag.flags() | qt.Qt.ItemIsUserCheckable)
            tag.setCheckState(qt.Qt.Checked if c.curve in was else qt.Qt.Unchecked)
            tag.setToolTip(as_is(f"{c.curve}\nkept from {c.kept_from}"))
            cc = "" if c.cc_median is None else f"{c.cc_median:.2f}"
            kept = (c.kept_at or "")[:10]
            project = Path(c.kept_project).name if c.kept_project else ""
            tilt = "parallel" if c.tilt_deg is None else f"{c.tilt_deg:g}"
            for j, item in enumerate((tag, "", "", cc, tilt, kept, project)):
                self.table.setItem(i, j, item if j == 0 else qt.QTableWidgetItem(item))
        self.table.blockSignals(False)
        self._draw()

    def _draw(self) -> None:
        """The checked curves (gray, the selected blue) and their mean
        (black), each one's r against it in the table."""
        r = self._shelf
        if r is None:
            return
        rows = self.checked()
        parts = [{k: r.arrays[k][i] for k in ("dy_px", "dx_px")} for i in rows]
        self.table.blockSignals(True)
        for i in range(self.table.rowCount()):
            for j in (1, 2):
                self.table.item(i, j).setText("")
                self.table.item(i, j).setForeground(qt.QBrush())
        self.table.blockSignals(False)
        for plot in (self.dx, self.dy):
            plot.clear()
        if not parts:
            return
        mean, _, rs = stage_mean(parts)
        self.table.blockSignals(True)
        for i, (r_dy, r_dx) in zip(rows, rs):
            for j, v in ((1, r_dx), (2, r_dy)):
                self.table.item(i, j).setText(f"{v:.2f}")
                if v < STAGE_R:
                    self.table.item(i, j).setForeground(qt.QColor(WARN))
        self.table.blockSignals(False)
        picked = {x.row() for x in self.table.selectionModel().selectedRows()}
        theta = r.arrays["theta_deg"]
        title = "the checked curves less their object's move (gray), their mean (black), the selected (blue)"
        for plot, k in ((self.dx, "dx_px"), (self.dy, "dy_px")):
            for i, u in zip(rows, parts):
                color, z = ("blue", 2) if i in picked else ("gray", 1)
                plot.addCurve(theta, u[k], legend=f"curve {i}", color=color, z=z)
            plot.addCurve(theta, mean[k], legend="mean", color="black", linewidth=2, z=3)
            plot.setGraphTitle(title)

    def _add(self) -> None:
        start = str(self.tab.project.work_dir / "artifacts")
        paths = prompts.open_files(self, "Keep curves on the shelf", start, "curves (*.h5)")
        for p in paths:
            self.tab.run(
                "align.stage_keep",
                {"curve": p},
                lambda _: self.refresh(),
                channel=f"align-keep {p}",
                failed=self.made.setText,
            )

    def _make(self) -> None:
        r = self._shelf
        rows = self.checked()
        if r is None or not rows:
            self.made.setText("check the curves to make the stage curve of")
            return
        # The same curves make the same stage curve: its default name is theirs.
        params = {"curves": [r.curves[i].curve for i in rows], "overwrite": True}
        self.tab.run("align.stage_curve", params, self._made, channel="align-stage", failed=self.made.setText)

    def _made(self, r: Result) -> None:
        self.made.setText(f"made {r.artifacts[0]}: rms dx {r.rms_dx_px:.2f} px, dy {r.rms_dy_px:.2f} px")
        self.tab.set_seed(r.artifacts[0])
        self.accept()
