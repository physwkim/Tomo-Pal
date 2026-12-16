"""The bottom docks: the project's jobs, and log.jsonl as it grows."""

from __future__ import annotations

import json
import math

from silx.gui import qt

from tomo_pal import TomoPalError, calls, dispatch, jobs
from tomo_pal.jobs import JobState
from tomo_pal.project import Project
from tomo_pal.gui.runner import message
from tomo_pal.gui.table import fill

POLL_MS = 1000
COLUMNS = ("job", "status", "progress", "ETA", "GPU", "message")


def _eta(s: float | None) -> str:
    if s is None:
        return ""
    m, s = divmod(int(s), 60)
    return f"{m}:{s:02d}"


class JobsWidget(qt.QWidget):
    """Every job of the project, newest first, polled, under the calls the
    MCP server and `tomo-pal run` have in progress; `ended` carries each
    job not ended when the window opened, whoever submitted it, once it
    ends, and each job answering this window's submits; `polled` every
    job's state at each poll; `says` a line for the window's status bar,
    and for how many ms (0: until another)."""

    ended = qt.Signal(object)
    polled = qt.Signal(object)
    says = qt.Signal(str, int)

    def __init__(self, project: Project, parent: qt.QWidget | None = None):
        super().__init__(parent)
        self.project = project
        # The ended jobs whose end is told, or was before the window: one
        # that runs between two polls is told too. None until they list.
        self._told: set[str] | None = None
        self._tracked: set[str] = set()  # before they listed
        self._said = ""  # why they do not list, said once
        try:
            self._seed(jobs.list_(project))
        except (OSError, ValueError):
            pass  # poll says so
        self._calls: set[str] = set()  # the ids of the call rows shown
        self.table = qt.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        # The id names the op: elided, every job reads the same.
        self.table.horizontalHeader().setSectionResizeMode(qt.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.cancel = qt.QPushButton("Cancel selected")
        self.cancel.clicked.connect(self._cancel)
        layout = qt.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)
        layout.addWidget(self.cancel, alignment=qt.Qt.AlignRight)
        self.timer = qt.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(POLL_MS)

    def sizeHint(self) -> qt.QSize:
        """Three rows, the newest jobs: the window gives a dock what it asks,
        and the tabs, which scroll, the rest."""
        t = self.table
        rows = t.horizontalHeader().sizeHint().height() + 3 * t.verticalHeader().defaultSectionSize()
        h = rows + 2 * t.frameWidth() + self.layout().spacing() + self.cancel.sizeHint().height()
        return qt.QSize(super().sizeHint().width(), h)

    def _seed(self, states: list[JobState]) -> None:
        self._told = {st.id for st in states if not st.active} - self._tracked

    def track(self, st: JobState) -> None:
        if self._told is None:
            self._tracked.add(st.id)
        else:
            self._told.discard(st.id)
        # After the submitter has its id: a done job ends on this poll.
        qt.QTimer.singleShot(0, self.poll)

    def poll(self) -> None:
        try:
            live = calls.list_(self.project)[::-1]
            states = jobs.list_(self.project)[::-1]
        except (OSError, ValueError) as e:
            # The table stays as last listed; the next poll tries again.
            if self._said != (said := f"Jobs: {message(e)}"):
                self._said = said
                self.says.emit(said, 0)
            return
        self._said = ""
        if self._told is None:
            self._seed(states)
        self._calls = {c.id for c in live}
        rows = []
        for c in live:
            gpu = "" if c.gpu is None else str(c.gpu)
            cells = (c.id, "running", f"{c.progress:.0%}", _eta(c.eta_s), gpu, c.message)
            rows.append([qt.QTableWidgetItem(text) for text in cells])
        for st in states:
            cells = (
                f"{st.id}",
                st.status,
                f"{st.progress:.0%}",
                _eta(st.eta_s) if st.active else "",
                "" if st.gpu is None else str(st.gpu),
                st.error or st.message,
            )
            rows.append([qt.QTableWidgetItem(text) for text in cells])
            if not st.active and st.id not in self._told:
                self._told.add(st.id)
                self.ended.emit(st)
        fill(self.table, rows)
        self.polled.emit(states)

    def _cancel(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            self.says.emit("Jobs: select a job to cancel", 10000)
        for idx in rows:
            jid = self.table.item(idx.row(), 0).text()
            try:
                if jid in self._calls:
                    calls.cancel_call(self.project, jid)
                else:
                    jobs.cancel(self.project, jid)
            except TomoPalError as e:  # it ended meanwhile
                self.says.emit(message(e), 10000)
        self.poll()


def _line(e: dict) -> str:
    head = f"{e.get('ts', '')[11:23]}  {e.get('caller', ''):3}  {e.get('op', '')}  {e.get('status', '')}"
    tail = e.get("error") or ""
    return f"{head}  {e.get('elapsed_s', 0):.2f} s  {tail}".rstrip()


def _tail(f, lines: int) -> int:
    """Where the last `lines` whole lines of `f` start, read from its end."""
    pos = f.seek(0, 2)
    need = lines + 1  # newlines: one more ends the line before them
    while pos > 0:
        step = min(1 << 16, pos)
        pos -= step
        f.seek(pos)
        block = f.read(step)
        n = block.count(b"\n")
        if n >= need:
            i = len(block)
            for _ in range(need):
                i = block.rfind(b"\n", 0, i)
            return pos + i + 1
        need -= n
    return 0


class LogWidget(qt.QPlainTextEdit):
    """log.jsonl's last entries, one line each, followed from where it was
    read."""

    KEEP = 2000

    def __init__(self, project: Project, parent: qt.QWidget | None = None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(self.KEEP)
        self.setLineWrapMode(qt.QPlainTextEdit.NoWrap)
        self.path = dispatch.log_path(project)
        self._offset: int | None = None  # None: not read yet
        self.timer = qt.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(POLL_MS)
        self.poll()

    def sizeHint(self) -> qt.QSize:
        """Three lines, as the jobs tabbed with it ask three rows."""
        h = 3 * self.fontMetrics().lineSpacing() + 2 * (self.frameWidth() + self.document().documentMargin())
        return qt.QSize(super().sizeHint().width(), math.ceil(h))

    def poll(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            if self._offset is None:
                self._offset = _tail(f, self.KEEP)
            f.seek(self._offset)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1  # a line still being written waits
        self._offset += end
        for raw in chunk[:end].splitlines():
            try:
                self.appendPlainText(_line(json.loads(raw)))
            except ValueError:
                self.appendPlainText(raw.decode(errors="replace"))
