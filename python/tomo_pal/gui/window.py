"""The main window: the project tree, one tab per step, the jobs and log."""

from __future__ import annotations

import os
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any

from matplotlib import font_manager, rcParams
from silx.gui import qt

from tomo_pal import TomoPalError, jobs, remote
from tomo_pal.jobs import JobState
from tomo_pal.launch import ENV
from tomo_pal.ops.registry import REGISTRY, Result
from tomo_pal.ops.volume import provenance
from tomo_pal.project import TILTED, Group, Project, Scan, under
from tomo_pal.gui import prompts, status
from tomo_pal.gui.actions import ACTIONS, RunOpDialog
from tomo_pal.gui.docks import JobsWidget, LogWidget
from tomo_pal.gui.remote import serve
from tomo_pal.gui.runner import Runner, by_hand, message
from tomo_pal.gui.tabs import TABS
from tomo_pal.gui.tabs.base import offers, owner
from tomo_pal.gui.tree import ProjectTree
from tomo_pal.gui.workflow import WorkflowBar

DEBOUNCE_MS = 200


def _relaunch(path: Path) -> None:
    """This GUI again on project `path`, pinned to that project's GPU."""
    env = {k: v for k, v in os.environ.items() if k != ENV}
    os.execve(sys.executable, [sys.executable, "-m", "tomo_pal.gui", "--project", str(path)], env)


def _hangul_in_graphs() -> None:
    """matplotlib, which draws the graphs, takes one font for its generic
    sans-serif, DejaVu Sans, with no Hangul; a glyph falls back only to the
    later families of its list, so list one Qt draws Hangul with, else one it
    lists for Korean: on the macOS runner matplotlib knew none Qt drew with."""
    lay = qt.QTextLayout("한", qt.QApplication.font())
    lay.beginLayout()
    lay.createLine()
    lay.endLayout()
    drawn = [r.rawFont().familyName() for r in lay.glyphRuns()]
    korean = qt.QFontDatabase.families(qt.QFontDatabase.WritingSystem.Korean)
    known = {f.name for f in font_manager.fontManager.ttflist}
    rcParams["font.family"] = ["sans-serif", *[f for f in [*drawn, *korean] if f in known][:1]]


class _Scroll(qt.QScrollArea):
    """`widget` in a dock of the right column, its height scrolled once the
    window is too short for it: the column's docks, each as tall as its
    widget, would make the window grow. Asks for the widget's whole height,
    not a scroll area's 24 lines at most."""

    # The widget asks for another size.
    asked = qt.Signal()

    def __init__(self, widget: qt.QWidget):
        super().__init__(widgetResizable=True, frameShape=qt.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        self.setWidget(widget)

    def sizeHint(self) -> qt.QSize:
        return self.widget().sizeHint() + qt.QSize(self.verticalScrollBar().sizeHint().width(), 0)

    def minimumSizeHint(self) -> qt.QSize:
        w = self.widget().minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()
        return qt.QSize(w, super().minimumSizeHint().height())

    def want(self, barred: bool = False) -> int:
        """Its height showing the widget whole at the width it is given: a
        wrapped label is taller than at its hint's width. `barred`, at the
        width its scroll bar leaves, shown or not: the same either way."""
        w, bar = self.widget(), self.verticalScrollBar()
        width = self.viewport().width() - (bar.sizeHint().width() if barred and not bar.isVisible() else 0)
        h = w.heightForWidth(width) if w.hasHeightForWidth() else w.sizeHint().height()
        # A style's frame, as napari's.
        return h + self.height() - self.viewport().height()

    def eventFilter(self, obj: qt.QObject, event: qt.QEvent) -> bool:
        # Filtering its widget's events already.
        if obj is self.widget() and event.type() == qt.QEvent.LayoutRequest:
            self.asked.emit()
        return super().eventFilter(obj, event)


class _Page(qt.QScrollArea):
    """A tab, scrolled once the window is smaller than it: three graphs side
    by side would hold the window wider than a laptop's screen. Asks for the
    tab's size, not a scroll area's 24 lines at most, or the docks under the
    tabs take the rest."""

    def __init__(self, tab: qt.QWidget):
        super().__init__(widgetResizable=True, frameShape=qt.QFrame.NoFrame)
        self.setWidget(tab)

    def sizeHint(self) -> qt.QSize:
        return self.widget().sizeHint()


class MainWindow(qt.QMainWindow):
    def __init__(self, project: Project, parent: qt.QWidget | None = None):
        super().__init__(parent)
        # Else it outlives app.exec(), left to PySide's exit, which deletes in no order.
        self.setAttribute(qt.Qt.WA_DeleteOnClose)
        _hangul_in_graphs()
        qt.loadUi(str(files("tomo_pal.gui") / "ui" / "main.ui"), self)
        self.project = project
        self.setWindowTitle(f"Tomo-Pal — {project.path}")
        self.workflow_bar = WorkflowBar(self)
        # Beside the menus: a row of its own would take the tabs' height.
        self.menuBar().setCornerWidget(self.workflow_bar)
        self.group: str | None = None
        self.tag: str | None = None
        self.volume: str | None = None

        self.runner = Runner(project, self._cancel_running, self)
        self.runner.failed.connect(lambda op, msg: self.statusBar().showMessage(f"{op}: {msg}", 20000))
        self.runner.progressed.connect(self._progress)
        self.runner.ended.connect(self._progress_ended)
        self._progress_said: dict[str, str] = {}  # channel: its call's last progress line
        self._said: tuple[Any, str] | None = None  # the tab that spoke last, and what it said
        self.jobs = JobsWidget(project)
        self.layoutJobs.addWidget(self.jobs)
        self.runner.submitted.connect(self.jobs.track)
        self.jobs.ended.connect(self._job_ended)
        self.layoutLog.addWidget(LogWidget(project))
        self.tabifyDockWidget(self.dockJobs, self.dockLog)
        # The right column the window's height, the jobs under the tabs only.
        self.setCorner(qt.Qt.BottomRightCorner, qt.Qt.RightDockWidgetArea)
        self.dockJobs.raise_()

        self.tree = ProjectTree(self.treeProject, project)
        self.tree.selected.connect(self._select)
        # The viewers' layer lists, which take what the column has left.
        self._lists: set[qt.QDockWidget] = set()
        # Each viewer's layer controls and list, and the one of them in front
        # while the two are tabs: the controls, until the user picks the list.
        self._layers: list[tuple[qt.QDockWidget, qt.QDockWidget]] = []
        self._front: dict[qt.QDockWidget, qt.QDockWidget] = {}
        self.tabifiedDockWidgetActivated.connect(self._fronted)
        # Once the pages, docks and contents changed in one pass are.
        self._fit = qt.QTimer(self, singleShot=True, interval=0)
        self._fit.timeout.connect(self._fit_column)
        self.tabs = {}
        for cls in TABS:
            tab = cls(self)
            self.tabs[cls.NAME] = tab
            getattr(self, f"layout{cls.NAME}").addWidget(_Page(tab))
            # Each its own: a stack is as tall as its tallest page.
            self.stackParams.addWidget(self._scroll(tab.controls))
        self.tabWidget.currentChanged.connect(self._tab_changed)
        self.splitterMain.setSizes([260, 1340])

        self.pushButtonNext.clicked.connect(self._next)
        self.pushButtonConfirm.clicked.connect(lambda _=False: by_hand(self._confirm))
        self.actionRunOp.triggered.connect(lambda: RunOpDialog(self, self.current_tab().default_op).show())
        self.actionOpen.triggered.connect(self._open)
        self.actionQuit.triggered.connect(self.close)

        self.watcher = qt.QFileSystemWatcher(self)
        self._debounce = qt.QTimer(self, singleShot=True, interval=DEBOUNCE_MS)
        self._debounce.timeout.connect(self.on_project)
        self.watcher.fileChanged.connect(lambda _: self._debounce.start())
        self.watcher.directoryChanged.connect(lambda _: self._debounce.start())
        self._watch()
        self.on_project()
        self._tab_changed(self.tabWidget.currentIndex())

        self.remote: remote.Server | None = None
        try:
            self.remote = serve(self)
        except OSError as e:
            self.statusBar().showMessage(f"no agent commands: {e}", 30000)
        else:
            if not self.remote.serving:
                self.statusBar().showMessage("another GUI on this project takes the agent's commands", 30000)

    # Context ---------------------------------------------------------------

    def find_group(self) -> Group | None:
        return next((g for g in self.project.data.group if g.name == self.group), None)

    def _scans(self, g: Group) -> list[Scan]:
        return [s for s in self.project.data.scan if s.group == g.name]

    def group_tags(self) -> list[str]:
        return [s.tag for s in self.project.data.scan if self.group and s.group == self.group]

    def set_context(self, **kw: Any) -> None:
        """Set any of group, tag and volume; a scan brings its group along,
        and a tag the project has no scan of is left out."""
        if kw.get("tag") is not None:
            s = self.project.data.find_scan(kw["tag"])
            if s is None:
                del kw["tag"]
            elif "group" not in kw:
                kw["group"] = s.group
        tag, changed = self.tag, False
        for k, v in kw.items():
            if getattr(self, k) != v:
                setattr(self, k, v)
                changed = True
        if changed:
            self._status()
            for tab in self.tabs.values():
                self._tell(tab, "on_context")
        if self.tag is None:
            self.runner.supersede("raw-range")
        elif self.tag != tag:
            self.runner.run("raw.range_check", {"tag": self.tag}, self.turned, channel="raw-range")

    def turned(self, r: Result) -> None:
        """`raw.range_check` of the scan in view, run once for every tab."""
        for tab in self.tabs.values():
            self._tell(tab, "on_turn", r)

    def _tell(self, tab, hook: str, *args: Any) -> None:
        """Tab `tab`'s `hook` called; an artifact it could not read is said,
        and the tabs after it are told all the same."""
        try:
            getattr(tab, hook)(*args)
        except (OSError, KeyError, ValueError) as e:
            self.say(tab, f"{tab.NAME}: {message(e)}", 30000)

    def say(self, tab, text: str, ms: int) -> None:
        """Tab `tab`'s `text` on the status bar, known as its own."""
        self._said = (tab, text)
        self.statusBar().showMessage(text, ms)

    def context_params(self, op: str) -> dict[str, Any]:
        """The params of op `op` the context fills."""
        fields = REGISTRY[op].params.model_fields
        have = {"group": self.group, "tag": self.tag, "volume": self.volume}
        return {k: v for k, v in have.items() if k in fields and v is not None}

    def _select(self, kind: str, value: str) -> None:
        if kind == "group":
            tags = [s.tag for s in self.project.data.scan if s.group == value]
            self.set_context(group=value, tag=self.tag if self.tag in tags else (tags[0] if tags else None))
        elif kind == "scan":
            self.set_context(tag=value)
        elif kind == "volume":
            if self._volume(value):
                self.show_tab("Volume")
        elif kind == "artifact":
            self._artifact(value)

    def _volume(self, value: str) -> bool:
        """Volume `value` in view with the scan it was made from; False, the
        user told, when it cannot be read."""
        try:
            tag = provenance(self.project.work_dir / value).get("tag")
        except OSError as e:
            self.statusBar().showMessage(f"{value}: {e}", 20000)
            return False
        self.set_context(volume=value, **({} if tag is None else {"tag": tag}))
        return True

    def _view(self, params: dict[str, Any]) -> None:
        """The scan or volume `params` are of in view: what a tab shows them by."""
        match owner(params):
            case ("tag", tag):
                self.set_context(tag=tag)
            case ("volume", vol):
                self._volume(under(vol, self.project.work_dir))

    def show_call(self, op: str, params: dict[str, Any], r: Result) -> bool:
        """Another process's result `r` of op `op` on `params` shown in its tab,
        on the volume or scan it was made from; False when no tab shows `op`."""
        tab = self.tabs.get(ACTIONS[op])  # log.tail's place is the dialog only
        if tab is None or not (tab.shows(op) and self.shown(tab.NAME)):
            return False
        self._view(params)
        self.show_tab(tab.NAME)
        tab.show_result(op, params, r)
        return True

    def _artifact(self, rel: str) -> None:
        """The tab of the job that wrote artifact `rel` shows it."""
        path = str((self.project.work_dir / rel).resolve())
        for st in reversed(jobs.list_(self.project)):
            if st.status == "done" and path in [str(Path(a).resolve()) for a in st.result.get("artifacts", [])]:
                tab = self.tabs[ACTIONS[st.op]]
                if not self.shown(tab.NAME):
                    why = f"tab {tab.NAME} is hidden: the project offers none of its ops"
                    self.statusBar().showMessage(f"{rel}: {why}", 20000)
                    return
                self._view(st.params)
                self.show_tab(tab.NAME)
                # Asked for: a tab may show it as it does not a job's end.
                self._tell(tab, "on_pick", st)
                return
        self.statusBar().showMessage(f"{rel}: no job of this project wrote it", 20000)

    # Tabs ------------------------------------------------------------------

    def current_tab(self):
        return list(self.tabs.values())[self.tabWidget.currentIndex()]

    def show_tab(self, name: str) -> bool:
        """Tab `name` current; False, and nothing done, when it is hidden."""
        if not self.shown(name):
            return False
        self.tabWidget.setCurrentIndex(list(self.tabs).index(name))
        return True

    def shown(self, name: str) -> bool:
        """Whether tab `name` shows: the project offers one of its ops."""
        return self.tabWidget.isTabVisible(list(self.tabs).index(name))

    def _tab_changed(self, i: int) -> None:
        self.stackParams.setCurrentIndex(i)
        # What another tab said, still on the bar, would read as this one's.
        tab, said = self._said or (None, None)
        if tab not in (None, self.current_tab()) and self.statusBar().currentMessage() == said:
            self.statusBar().clearMessage()
        self._fit.start()

    def resizeEvent(self, event: qt.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit.start()

    def _fronted(self, dock: qt.QDockWidget) -> None:
        for controls, layers in self._layers:
            if dock in (controls, layers):
                self._front[controls] = dock

    def _fit_column(self) -> None:
        """The right column's docks as tall as their contents ask, the layer
        list what is left: Qt keeps a dock's height across pages and takes a
        shortfall from every dock alike. A column too short to show all its
        docks whole has a viewer's layer controls and list as tabs of one
        another, each with the room of both; by the column's height and what
        the docks ask alone, not by how they are arranged, so a height holds
        one arrangement."""
        self.layout().activate()
        column = [
            d for d in self.findChildren(qt.QDockWidget)
            if d.isVisible() and not d.isFloating() and self.dockWidgetArea(d) == qt.Qt.RightDockWidgetArea
        ]
        # Not a pair with one of its docks closed or floated: the user's.
        pairs = [p for p in self._layers if p[0] in column and p[1] in column]

        def tabbed(controls: qt.QDockWidget, layers: qt.QDockWidget) -> bool:
            return layers in self.tabifiedDockWidgets(controls)

        def whole(d: qt.QDockWidget, barred: bool = False) -> int:
            # The page shown, not the stack's tallest.
            scroll = self.stackParams.currentWidget() if d is self.dockParams else d.widget()
            return d.minimumSizeHint().height() - d.widget().minimumSizeHint().height() + scroll.want(barred)

        # A tab behind another is visible to Qt, at no place of the column.
        behind = {d for p in pairs if tabbed(*p) for d in p if d is not self._front.get(p[0], p[0])}
        gap = self.style().pixelMetric(qt.QStyle.PM_DockWidgetSeparatorExtent, None, self)
        if pairs:
            # The corner is the column's: it ends at the status bar.
            end = self.statusBar().y() if self.statusBar().isVisible() else self.height()
            room = end - min(d.y() for d in column if d not in behind)
            short = sum(whole(d, barred=True) for d in column) + gap * (len(column) - 1) > room
            moved = [p for p in pairs if tabbed(*p) != short]
            for controls, layers in moved:
                if short:
                    self.tabifyDockWidget(controls, layers)
                    # Qt fronts the one added.
                    self._front.get(controls, controls).raise_()
                else:
                    # Qt splits no tab: taken out, it comes back last in the column, as it was.
                    self.removeDockWidget(layers)
                    self.addDockWidget(qt.Qt.RightDockWidgetArea, layers)
                    layers.show()
            if moved:
                # Sized once laid out as they now are.
                self._fit.start()
                return
        docks = [d for d in column if d not in behind]
        # What takes the column's rest: a layer list, or the tab in front with
        # the least of both, so the other docks have what they had beside two.
        least = {d: d.minimumSizeHint().height() for d in docks if d in self._lists}
        both = {d: sum(x.minimumSizeHint().height() for x in p) + gap for p in pairs if tabbed(*p) for d in p}
        least |= {d: h for d, h in both.items() if d in docks}
        if not least:
            return
        want = {d: max(whole(d), d.minimumSizeHint().height()) for d in docks if d not in least}
        # Tabs are sized with their tab bar, which is what of the column no dock has.
        heights = room - gap * (len(docks) - 1) if both else sum(d.height() for d in docks)
        left = heights - sum(want.values())
        # Short of those leasts, the other docks give what they have over
        # their own: Qt would take of every dock by its size.
        spare = {d: h - d.minimumSizeHint().height() for d, h in want.items()}
        over = min(sum(least.values()) - left, sum(spare.values()))
        if over > 0:
            want = {d: h - over * spare[d] // sum(spare.values()) for d, h in want.items()}
            left += over
        for d in least:
            want[d] = max(left // len(least), least[d])
        self.resizeDocks(list(want), list(want.values()), qt.Qt.Vertical)

    def _scroll(self, widget: qt.QWidget) -> _Scroll:
        scroll = _Scroll(widget)
        scroll.asked.connect(self._fit.start)
        return scroll

    def attach_docks(self, v, qv) -> None:
        """Viewer `v`'s QtViewer `qv`'s layer controls and list beside the
        parameters, shown while `v` is: a tab or page hides it."""
        docks = (qv.dockLayerControls, qv.dockLayerList)
        for dock in docks:
            dock.setWidget(self._scroll(dock.widget()))
            self.addDockWidget(qt.Qt.RightDockWidgetArea, dock)
            # Made before it is shown, or as it is: its show follows.
            dock.hide()
        self._lists.add(qv.dockLayerList)
        self._layers.append(docks)
        v.shown.connect(lambda on: [*(d.setVisible(on) for d in docks), self._fit.start()])

    def _job_ended(self, st: JobState) -> None:
        if st.status == "failed":
            self.statusBar().showMessage(f"{st.op} job {st.id} failed: {st.error}", 30000)
        # Not only the op's own tab: Volume bins for its 3D view.
        for tab in self.tabs.values():
            self._tell(tab, "on_job", st)

    def _progress(self, channel: str, frac: float, msg: str) -> None:
        # Until the call ends: a step may take minutes and say nothing more.
        self._progress_said[channel] = f"{channel}: {frac:.0%} {msg}"
        self.statusBar().showMessage(self._progress_said[channel])

    def _progress_ended(self, channel: str) -> None:
        if self.statusBar().currentMessage() == self._progress_said.pop(channel, None):
            self.statusBar().clearMessage()

    # Project ---------------------------------------------------------------

    def _watch(self) -> None:
        """Watch project.toml, the work directory and artifacts/, again after
        an atomic rename replaced a watched file."""
        want = [self.project.path, self.project.work_dir, self.project.work_dir / "artifacts"]
        have = set(self.watcher.files()) | set(self.watcher.directories())
        add = [str(p) for p in want if p.exists() and str(p) not in have]
        if add:
            self.watcher.addPaths(add)

    def on_project(self) -> None:
        self._watch()
        try:
            self.project.reload()
        except Exception as e:  # a hand edit that does not parse
            self.statusBar().showMessage(f"project.toml: {message(e)}", 30000)
            return
        gone = {}
        if self.group is not None and self.find_group() is None:
            gone["group"] = None
        if self.tag is not None and self.project.data.find_scan(self.tag) is None:
            gone["tag"] = None
        if gone:
            self.set_context(**gone)
        self.tree.refresh()
        self.workflow_bar.sync()
        self._status()
        f = self.project.data
        for i, (name, tab) in enumerate(self.tabs.items()):
            tab.follow(f)
            self._tell(tab, "on_project")
            # A tab shows in a project that offers one of its ops.
            self.tabWidget.setTabVisible(i, offers(*(o for o, t in ACTIONS.items() if t == name))(f))

    def _status(self) -> None:
        g = self.find_group()
        st = status.status(self.project, g)
        self._status_now = st
        self.labelGroup.setText(f"group <b>{g.name}</b>" if g else "no group")

        def show(label: qt.QLabel, what: str, value: str | None, how: str | None) -> None:
            if value is None:
                label.setText(f"{what}: <span style='color:#b00'>undecided</span>")
            else:
                color = "#b60" if how == "agent" else "#070"
                label.setText(f"{what}: {value} <span style='color:{color}'>({how})</span>")

        geo = self.project.data.geometry
        if g is None:
            for label in (self.labelCenter, self.labelTilt, self.labelRoll, self.labelZBand, self.labelRecon):
                label.clear()
        else:
            s = self.project.data.find_scan(self.tag) if self.tag else None
            if s is None or s.group != g.name:
                self.labelCenter.setText(f"centers {st.centers[0]}/{st.centers[1]}")
            else:
                c = None if s.center_px is None else f"{s.center_px:.2f} px"
                show(self.labelCenter, f"{s.tag} center", c, status.source(s, "center_px"))
            show(self.labelTilt, "tilt", None if geo.tilt_deg is None else f"{geo.tilt_deg:g}°", st.tilt)
            if geo.roll_deg is None:
                # Not needed: the frames are reconstructed unturned.
                self.labelRoll.setText("roll: <span style='color:#777'>undecided</span>")
            else:
                show(self.labelRoll, "roll", f"{geo.roll_deg:.2f}°", st.roll)
            zb = g.z_band
            show(self.labelZBand, "z band", None if zb is None else f"{zb.z[0]}–{zb.z[1]} (bin {zb.bin})", st.z_band)
            self.labelRecon.setText(f"finals {st.finals[0]}/{st.finals[1]}")
        self.labelTilt.setVisible(geo.kind in TILTED)
        owners = [] if g is None else [g, geo, *self._scans(g)]
        self.pushButtonConfirm.setVisible(any(status.unconfirmed(o) for o in owners))
        self.pushButtonNext.setText(f"Next: {st.next_tab} — {st.next_why}")

    def _next(self) -> None:
        self.show_tab(self._status_now.next_tab)

    def _cancel_running(self, op: str) -> bool:
        q = f"{op} is still running. Cancel it?"
        return prompts.confirm(self, q)

    def _confirm(self) -> None:
        """The agent's standing decisions decided again by the user."""
        g = self.find_group()
        if g is None:
            return
        geo = self.project.data.geometry
        owners = [("group.decide", g, {"group": g.name}), ("geometry.decide", geo, {})]
        owners += [("scan.decide", s, {"tag": s.tag}) for s in self._scans(g)]
        for op, owner, whose in owners:
            for d in status.unconfirmed(owner):
                params = {
                    **whose,
                    "field": d.field,
                    "value": d.value if isinstance(d.value, float) else d.value.model_dump(),
                    "evidence": d.evidence,
                    "method": d.method,
                    "note": d.note,
                }
                self.runner.run(op, params, lambda r: None, channel=f"confirm-{whose.get('tag', '')}-{d.field}")

    def _open(self) -> None:
        path = prompts.open_file(self, "Open project", str(self.project.work_dir), "project.toml")
        if not path:
            return
        try:
            Project(path)
        except (TomoPalError, OSError, ValueError) as e:  # read here: the window is gone once it runs again
            qt.QMessageBox.warning(self, "Open project", f"{path}: {message(e)}")
            return
        self.close()
        _relaunch(Path(path))

    def closeEvent(self, event: qt.QCloseEvent) -> None:
        if self.remote is not None:
            self.remote.close()
        self.runner.shutdown()
        for tab in self.tabs.values():
            tab.close_viewers()
        super().closeEvent(event)
