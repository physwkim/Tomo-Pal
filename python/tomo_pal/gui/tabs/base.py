"""What every tab has: the window's context, a panel in the parameters dock,
its napari viewers and silx graphs, and the ops it runs through the window's
runner."""

from __future__ import annotations

import itertools
import math
from functools import partial
from pathlib import Path
from typing import Any, Callable

from matplotlib import rcParams
from matplotlib.backend_bases import DrawEvent
from matplotlib.text import Text
from silx import config
from silx.gui import qt
from silx.gui.plot import Plot1D, PlotWidget

from tomo_pal import gpus
from tomo_pal.artifacts import load_h5
from tomo_pal.gui import prompts
from tomo_pal.gui.actions import figure_name, job_figure, save_figure
from tomo_pal.gui.prompts import by_hand
from tomo_pal.gui.text import esc
from tomo_pal.gui.viewer import Viewer
from tomo_pal.jobs import JobState
from tomo_pal.ops.registry import REGISTRY, Result
from tomo_pal.project import TILTED, Method, ProjectFile, under

GOOD, WARN, BAD = "#070", "#b60", "#b00"

# silx's margins are fixed fractions of a graph, which in a short one clip its
# title and tick labels; its tight layout, read as a graph is made, fits them
# to the text.
config._MPL_TIGHT_LAYOUT = True
# A graph's least size: its toolbar, position bar and colorbar, its ticks and
# labels, and a plot PLOT_LEAST px or more each way; until it is drawn, with no
# title.
GRAPH_SIZE = (300, 228)
PLOT_LEAST = 80


def _wrap_width(title: Text) -> float:
    """matplotlib's width to wrap a centered title at, twice the way to the
    figure's nearer side, without its way to the figure's top: that is
    negative while the title is above the figure, as it is before the layout
    makes room, and matplotlib then gives every word a line."""
    x = title.get_transform().transform(title.get_position())[0]
    box = title.get_figure().get_window_extent()
    return 2 * min(x - box.x0, box.x1 - x)


def _hold_plot(p: PlotWidget, e: DrawEvent) -> None:
    """A graph's least height is its bars, the text drawn around its plot with
    the layout's pads, and PLOT_LEAST: its title wraps to more lines as it
    narrows, a failure can take many, and an axis's ×10ⁿ pushes the title up.
    Measured from the text, not the plot's place, which a layout too big for
    the figure leaves where it was."""
    # A draw to a file is laid out by none, on another renderer.
    if e.canvas.is_saving():
        return
    b = p.getBackend()
    fig = b.fig
    pad = 2 * fig.get_layout_engine().get()["pad"] * rcParams["font.size"] / 72
    text = fig.get_tightbbox(e.renderer).height + pad - b.ax.bbox.height / fig.dpi
    ppi = b.height() / fig.get_figheight()
    p.setMinimumHeight(p.height() - b.height() + math.ceil(text * ppi) + PLOT_LEAST)


def _caption_plot(p: PlotWidget, e: DrawEvent) -> None:
    """A graph's caption over its plot, as drawn. No layout's: one would
    give the graph the caption's least size."""
    if e.canvas.is_saving():
        return
    b = p.getBackend()
    box, r = b.ax.bbox, b.device_pixel_ratio
    y = b.fig.bbox.height - box.y1
    p.caption.setGeometry(*(round(v / r) for v in (box.x0, y, box.width, box.height)))


def _blank(p: PlotWidget, clear: Callable[[], None], name: str, empty: str) -> None:
    clear()
    p.setGraphTitle(name)
    p.caption.setText(empty)
    p.caption.show()
    p.resetZoom()


def badge(label: qt.QLabel, text: str, color: str | None = None) -> None:
    """`text` on `label` as it is, in `color` and bold if given. `label` is
    rich text from then on: whatever else it shows goes through here too."""
    label.setTextFormat(qt.Qt.RichText)
    label.setText(esc(text) if color is None else f"<span style='color:{color}'><b>{esc(text)}</b></span>")


def refill(combo: qt.QComboBox, names: list[str]) -> None:
    """`combo` offering `names`, its text kept and nothing told, when it offered others."""
    if names != [combo.itemText(i) for i in range(combo.count())]:
        current = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(names)
        combo.setCurrentText(current)
        combo.blockSignals(False)


def button(text: str, slot: Callable[[], None], tip: str = "") -> qt.QPushButton:
    b = qt.QPushButton(text)
    b.clicked.connect(lambda _=False: by_hand(slot))
    b.setToolTip(tip)
    return b


def spin(lo: int, hi: int, value: int = 0) -> qt.QSpinBox:
    s = qt.QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    return s


def dspin(lo: float, hi: float, value: float, decimals: int = 2, step: float = 1.0) -> qt.QDoubleSpinBox:
    s = qt.QDoubleSpinBox()
    s.setDecimals(decimals)
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(value)
    return s


Fits = Callable[[ProjectFile], bool]


def offers(*ops: str) -> Fits:
    """Whether a project offers one of `ops`: the dispatcher would run it."""
    return lambda f: any(REGISTRY[o].refusal(f) is None for o in ops)


def tilted(f: ProjectFile) -> bool:
    return f.geometry.kind in TILTED


def floats(text: str) -> list[float]:
    """Numbers separated by commas or spaces."""
    return [float(x) for x in text.replace(",", " ").split()]


def owner(params: dict[str, Any]) -> tuple[str, str] | None:
    """Whose `params` are: ("tag", its scan) or, naming no scan, ("volume",
    its volume); None when they name neither."""
    for what in ("tag", "volume"):
        if params.get(what) is not None:
            return what, params[what]
    return None


class Tab(qt.QWidget):
    NAME = ""
    default_op: str | None = None

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.project = win.project
        self.runner = win.runner
        self.controls = qt.QWidget()
        self.panel = qt.QVBoxLayout(self.controls)
        self.viewers: list[Viewer] = []
        self.graphs: dict[str, PlotWidget] = {}
        self._shows: dict[str, tuple[Callable[[dict[str, Any], Result], None], str]] = {}
        self._ends: dict[str, Callable[[JobState], None]] = {}
        self._kept: dict[str, tuple[dict[str, Any], Any]] = {}  # what: its params, a result shown
        self._gates: list[tuple[Callable[[bool], None], Fits]] = []
        self._steps: list[tuple[qt.QGroupBox, str]] = []

    def heightForWidth(self, w: int) -> int:
        # Read by the _Page scrolling the tab as its least height; a layout's
        # is its preferred, and a word-wrapped label in it would have the tab
        # scroll at any window size.
        return self.layout().totalMinimumHeightForWidth(w)

    def section(self, title: str, *ops: str, step: bool = False) -> qt.QFormLayout:
        """A titled form in the parameters panel; given the `ops` it runs, shown
        only in a project that offers one of them. A `step` is numbered among
        the steps shown."""
        box = qt.QGroupBox(title)
        form = qt.QFormLayout(box)
        self.panel.addWidget(box)
        if step:
            self._steps.append((box, title))
            box.setTitle(f"{len(self._steps)}. {title}")
            box.setAccessibleName(title)
        if ops:
            self.gate(box.setVisible, offers(*ops))
        return form

    def gate(self, show: Callable[[bool], None], fits: Fits) -> None:
        """`show(on)` as the project file `fits` or not."""
        self._gates.append((show, fits))

    def tilt_row(self, form: qt.QFormLayout, edit: qt.QLineEdit) -> None:
        """`edit`, a tilt, a row of `form` in a project with a tilt; hidden,
        it is emptied, so a call does not state the tilt of another kind."""

        def show(on: bool) -> None:
            form.setRowVisible(edit, on)
            if not on:
                edit.clear()

        form.addRow("tilt °", edit)
        self.gate(show, tilted)

    def follow(self, f: ProjectFile) -> None:
        """Show what project file `f` offers, and hide the rest."""
        for show, fits in self._gates:
            show(fits(f))
        shown = [(box, title) for box, title in self._steps if not box.isHidden()]
        for n, (box, title) in enumerate(shown, 1):
            box.setTitle(f"{n}. {title}")

    def viewer(self, title: str, docked: bool = True) -> Viewer:
        """A viewer of this tab; a docked one's layer list and controls show
        in the window while it does, from when its canvas is made."""
        v = Viewer(title)
        if docked:
            v.made.connect(lambda qv: self.win.attach_docks(v, qv))
        self.viewers.append(v)
        return v

    def graph(self, title: str, x: str, y: str, cls: type[PlotWidget] = Plot1D, empty: str = "") -> PlotWidget:
        """A graph of this tab with axes `x` and `y`, named `title` to an agent
        and, while cleared, to the user: `empty`, what draws it, is then its
        caption, in a label's type over the plot."""
        p = cls()
        p.getXAxis().setLabel(x)
        p.getYAxis().setLabel(y)
        p.setMinimumSize(*GRAPH_SIZE)
        if cls is Plot1D:
            # matplotlib's margins: a curve's peak or end on the frame is
            # hidden under it. An image fills its frame.
            p.setDataMargins(0.05, 0.05, 0.05, 0.05)
        # Its title wrapped at draw time, so the layout and the drawing agree,
        # and its least height held to that drawing.
        b = p.getBackend()
        b.ax.title.set_wrap(True)
        b.ax.title._get_wrap_line_width = partial(_wrap_width, b.ax.title)
        b.mpl_connect("draw_event", partial(_hold_plot, p))
        p.caption = qt.QLabel(b, wordWrap=True, alignment=qt.Qt.AlignCenter)
        p.caption.setAttribute(qt.Qt.WA_TransparentForMouseEvents)
        b.mpl_connect("draw_event", partial(_caption_plot, p))
        p.sigItemAdded.connect(lambda _: p.caption.hide())
        # silx's clear keeps the title and limits, of a result no longer shown.
        p.clear = partial(_blank, p, p.clear, title, empty)
        p.clear()
        self.graphs[title] = p
        return p

    def close_viewers(self) -> None:
        for v in self.viewers:
            v.close_canvas()

    def say(self, text: str, secs: int = 20) -> None:
        self.win.say(self, text, secs * 1000)

    def free_tag(self, stem: str, free: Callable[[str], bool] | None = None) -> str:
        """The first of `stem`, `stem`2, `stem`3, … that `free` passes: by
        default, that no scan has for its tag."""
        free = free or (lambda t: self.project.data.find_scan(t) is None)
        return next(t for n in itertools.count(1) if free(t := f"{stem}{n if n > 1 else ''}"))

    def pick_curve(self, title: str) -> str:
        """The curve file the user picks, the artifacts shown first, as named
        from the work directory; "" for none."""
        path = prompts.open_file(self, title, str(self.project.work_dir / "artifacts"), "curves (*.h5)")
        return path and under(path, self.project.work_dir)

    def need(self, what: str) -> Any:
        """The window's current `what` (tag, group or volume), or None with
        the user told to pick one."""
        v = getattr(self.win, what)
        if v is None:
            noun = {"tag": "a scan", "group": "a group", "volume": "a volume"}[what]
            self.say(f"{self.NAME}: pick {noun} in the project tree")
        return v

    def in_view(self, params: dict[str, Any]) -> bool:
        """Whether `params` are of the scan in view or, naming no scan, of the
        volume in view; they are when they name neither."""
        match owner(params):
            case ("tag", tag):
                return tag == self.win.tag
            case ("volume", vol):
                named, root = self.win.volume, self.project.work_dir
                return named is not None and under(vol, root) == under(named, root)
        return True

    def load(self, path: str | Path, read: Callable[[Any], Any] = load_h5) -> Any:
        """`read(path)` of a file a result or the view names; None, the user
        told, when it is gone or cannot be read."""
        try:
            return read(path)
        except OSError as e:
            name = under(path, self.project.work_dir)
            self.say(f"{self.NAME}: {name} " + ("is gone" if not Path(path).exists() else f"cannot be read: {e}"))
            return None

    def volume_file(self) -> tuple | None:
        """The file of the volume in view, as `ops.volume.data` keys it: one
        rewritten at its path is another."""
        vol = self.win.volume
        if vol is None:
            return None
        try:
            st = (self.project.work_dir / vol).stat()
        except OSError:
            return (vol,)
        return (vol, st.st_mtime_ns, st.st_size, st.st_ino)

    def on_result(self, op: str, show: Callable[[dict[str, Any], Result], None], channel: str | None = None) -> None:
        """`show(params, r)` shows op `op`'s result `r` on `params`, of this
        tab's calls on `channel` (default: the op) and another process's, while
        `params` are in view."""
        self._shows[op] = (show, channel or op)

    def on_done(self, op: str, show: Callable[[JobState], None]) -> None:
        """`show(st)` shows job op `op`'s done job `st`, while its params are in view."""
        self._ends[op] = show

    def keep(self, what: str, params: dict[str, Any], value: Any) -> None:
        """`value`, shown of `params`, kept as `what` for a later press to act on."""
        self._kept[what] = (params, value)

    def kept(self, what: str) -> Any:
        """What was kept as `what`; None once its params left the view."""
        params, value = self._kept.get(what, ({}, None))
        return value if self.in_view(params) else None

    def shows(self, op: str) -> bool:
        return op in self._shows

    def show_result(self, op: str, params: dict[str, Any], r: Result) -> None:
        """Another process's result `r` of op `op` on `params` shown, and the
        call of this tab's on its channel dropped: it would replace it."""
        show, channel = self._shows[op]
        if self.in_view(params):
            self.runner.supersede(channel)
            show(params, r)

    def run(
        self,
        op: str,
        params: dict[str, Any],
        done: Callable[[Result], None] | None = None,
        channel: str | None = None,
        failed: Callable[[str], None] | None = None,
    ) -> None:
        """Run op `op`, its result to `done` on `channel`; without `done`, to
        its `on_result` show, on that one's channel, and its failure to
        `failed`, while `params` are in view."""
        if done is None:
            show, channel = self._shows[op]
            done = self._while_in_view(params, partial(show, params))
            failed = failed and self._while_in_view(params, failed)
        self.runner.run(op, params, done, channel=channel, failed=failed)

    def _while_in_view(self, params: dict[str, Any], tell: Callable[[Any], None]) -> Callable[[Any], None]:
        return lambda x: tell(x) if self.in_view(params) else None

    def submit(self, op: str, params: dict[str, Any]) -> JobState | None:
        st = self.runner.submit(op, params)
        if st is not None and not st.active:
            self.say(f"{op}: job {st.id} ran these params; its result is shown", 10)
        elif st is not None:
            self.say(f"{op}: job {st.id} queued" + (f" for {gpus.named(st.pool)}" if st.pool else ""), 10)
        return st

    def figure(self, op: str, r: Result) -> str | None:
        """Op `op`'s figure of result `r`, saved to cite: its path under the
        work directory, None for an op without one."""
        fig = save_figure(self.project, op, r.model_dump(mode="json"), r.arrays, figure_name(op))
        return None if fig is None else fig[0]

    def job_figure(self, st: JobState) -> str | None:
        fig = job_figure(self.project, st)
        return None if fig is None else fig[0]

    def decide(
        self, field: str, value: Any, evidence: list[str | None], method: Method, group: str | None = None
    ) -> None:
        """Decide as the user `field` of the project's geometry (tilt_deg,
        roll_deg), of the scan in view (center_px) or of `group` (default:
        the current one)."""
        params = {"field": field, "value": value, "evidence": [e for e in evidence if e], "method": method}
        if field in ("tilt_deg", "roll_deg"):
            op, whose = "geometry.decide", "project"
        elif field == "center_px":
            op, whose = "scan.decide", self.need("tag")
            if whose is None:
                return
            params["tag"] = whose
        else:
            op, whose = "group.decide", group or self.need("group")
            if whose is None:
                return
            params["group"] = whose
        if not params["evidence"]:
            self.say(f"{field}: no figure to cite; run the op that shows it first")
            return
        # A channel a field of an owner: latest-wins must not drop another's decision.
        said = f"{whose}: {field} decided ({method})"
        self.run(op, params, lambda r: self.say(said, 10), channel=f"decide-{whose}-{field}")

    def on_context(self) -> None:
        """The group, scan or volume in view changed: what was kept of
        another is dropped."""
        self._kept = {k: v for k, v in self._kept.items() if self.in_view(v[0])}

    def on_turn(self, r: Result) -> None:
        """What the scan in view's angles cover, `raw.range_check`'s, is known."""

    def on_project(self) -> None:
        """project.toml or the work directory changed."""

    def on_job(self, st: JobState) -> None:
        """A job ended: every tab hears every job, and shows a done one of an
        `on_done` op whose params are in view."""
        show = self._ends.get(st.op)
        if show is None or st.status != "done":
            return
        if self.in_view(st.params):
            show(st)
            return
        what, name = owner(st.params)
        whose = f"{'scan' if what == 'tag' else what} {name}"
        self.say(f"{self.NAME}: {st.op} job {st.id} is {whose}'s, not in view: pick that, then the job's artifact")

    def on_pick(self, st: JobState) -> None:
        """The artifact of this tab's job `st` was picked: shown as its end is,
        unless the tab shows what is asked for otherwise."""
        self.on_job(st)
