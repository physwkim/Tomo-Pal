"""Batch: the group's final volumes, each with the center, tilt and recipe it
will be made at, queued as jobs or copied as shell commands for another GPU."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

from pydantic import ValidationError
from silx.gui import qt

from tomo_pal import TomoPalError, _core, dispatch, gpus, jobs, scans
from tomo_pal.gui.runner import message
from tomo_pal.gui.table import fill
from tomo_pal.gui.tabs.base import BAD, GOOD, WARN, Tab, badge, button, tilted
from tomo_pal.gui.text import as_is, esc
from tomo_pal.jobs import JobState
from tomo_pal.ops.registry import REGISTRY
from tomo_pal.project import Project, ProjectFile

COLUMNS = ("scan", "center px", "tilt °", "algorithm", "filter", "output", "state")


class BatchTab(Tab):
    NAME = "Batch"
    default_op = "recon.run"

    def __init__(self, win):
        super().__init__(win)
        self.table = qt.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        # The header sizes the columns: a resize of its own would end the
        # last one's stretch.
        self.table.horizontalHeader().setSectionResizeMode(qt.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        tilt = COLUMNS.index("tilt °")
        self.gate(lambda on: self.table.setColumnHidden(tilt, not on), tilted)
        self.head = qt.QLabel(wordWrap=True, textFormat=qt.Qt.RichText)
        self.gpus = qt.QLabel()
        layout = qt.QVBoxLayout(self)
        layout.addWidget(self.head)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.gpus)
        self._params: dict[str, dict] = {}  # tag -> the params that bind
        self._unrecorded: dict[str, str] = {}  # tag -> its whole volume the project does not record
        self._active: list[JobState] = []  # as last polled
        win.jobs.polled.connect(self._jobs)

        run = self.section("Run")
        self.overwrite = qt.QCheckBox("overwrite an existing volume")
        self.overwrite.toggled.connect(lambda _: self.refresh())
        run.addRow(self.overwrite)
        run.addRow(button("Run selected", self.run_selected, "one job per scan, each on a free GPU of the project's"))
        cards = qt.QHBoxLayout()
        self.cards: dict[int, qt.QCheckBox] = {}
        for n in sorted(dispatch.process_gpus()):
            self.cards[n] = qt.QCheckBox(f"GPU {n}", toolTip=f"whether the project's GPU ops and jobs may take GPU {n}")
            # A click's, not a sync's.
            self.cards[n].clicked.connect(lambda _: self._set_cards())
            cards.addWidget(self.cards[n])
        cards.addStretch(1)
        run.addRow("project GPUs", cards)
        self.gpu = qt.QComboBox()
        run.addRow("copy for GPU", self.gpu)
        run.addRow(button("Copy commands", self.copy, "shell commands for the selected scans, to run elsewhere"))
        run.addRow(button("Adopt selected", self.adopt_selected, "record the selected not recorded volumes as their scans' final volumes"))
        self.panel.addStretch(1)
        self.timer = qt.QTimer(self, interval=2000)
        self.timer.timeout.connect(self._locks)

    def showEvent(self, event: qt.QShowEvent) -> None:
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event: qt.QHideEvent) -> None:
        self.timer.stop()
        super().hideEvent(event)

    def on_context(self) -> None:
        if self.isVisible():
            self.refresh()

    def on_project(self) -> None:
        self.on_context()

    def _jobs(self, states: list[JobState]) -> None:
        """Refreshed as a job, of this window or not, starts, runs or ends."""
        active = [st for st in states if st.active]
        if [(st.id, st.status) for st in active] != [(st.id, st.status) for st in self._active]:
            self._active = active
            self.win._tell(self, "on_context")

    def refresh(self) -> None:
        g = self.win.find_group()
        mine = self.project.data.gpu.cards
        for n, b in self.cards.items():
            b.setChecked(mine is None or n in mine)
        keep = self.gpu.currentText()
        self.gpu.clear()
        self.gpu.addItems([str(n) for n in self._copy_cards()])
        self.gpu.setCurrentText(keep)
        self._locks()
        tags = self.win.group_tags()
        self._params.clear()
        self._unrecorded.clear()
        if g is None:
            fill(self.table, [])
            self.head.setText("Pick a group in the project tree.")
            return
        recipe = self.project.data.recon
        fields = ", ".join(f"{k} = {v!r}" for k, v in recipe.items()) or "tomoxide's defaults"
        self.head.setText(f"group <b>{esc(g.name)}</b>: recipe [recon] {esc(fields)}")
        op = REGISTRY["recon.run"]
        # The project's file and the jobs' files read once for every row.
        project = self.project.as_read()
        f, held = jobs.held(project, self._active)
        rows = []
        for tag in tags:
            params = {"tag": tag, "overwrite": self.overwrite.isChecked()}
            try:
                p = dispatch.resolve(op, params, project)
            except (TomoPalError, ValidationError) as e:
                cells = [tag, "", "", "", "", "", message(e)]
                color = BAD
            else:
                self._params[tag] = params
                out = Path(p.out)
                c = json.loads(_core.recipe_config(json.dumps(p.recipe)))
                busy = self._busy(held, dispatch.reads(op, p, project, f), p.out)
                state, color = (busy, None) if busy else self._made(project, f, tag, out)
                cells = [
                    tag,
                    f"{p.center_px:.2f}",
                    "parallel" if p.tilt_deg is None else f"{p.tilt_deg:g}",
                    c["algorithm"],
                    c["filter_name"],
                    out.name,
                    state,
                ]
            items = []
            for col, text in enumerate(cells):
                item = qt.QTableWidgetItem(text)
                item.setToolTip(as_is(text))
                if col == len(cells) - 1 and color is not None:
                    item.setForeground(qt.QColor(color))
                items.append(item)
            rows.append(items)
        fill(self.table, rows)

    def _made(self, project: Project, f: ProjectFile, tag: str, out: Path) -> tuple[str, str | None]:
        """What of scan `tag`'s volume `out` there is, and its color: none,
        the final volume `f` records, a whole one it does not (made before
        finals were recorded: Adopt records it), or a file that is not one,
        and why."""
        if not out.exists():
            return "to make", None
        s = f.find_scan(tag)
        if why := scans.why_not_final(out, s):
            return f"not a final volume: {why}", BAD
        if s.final is not None and (project.work_dir / s.final).resolve() == out.resolve():
            return "exists", GOOD
        self._unrecorded[tag] = str(out)
        return "not recorded", WARN

    def _busy(self, held: list, reads: set[str], out: str) -> str | None:
        """What a submit of the row reading `reads` into `out` would be
        refused for among the jobs `held` (`jobs.clash`): the status of the
        job writing its volume, else that job and what it does."""
        b = jobs.clash(held, reads, {out})
        if b is None:
            return None
        if (b.doing, b.path) == ("writing", out):
            return b.job.status
        return f"job {b.job.id} is {b.doing} {Path(b.path).name}"

    def _locks(self) -> None:
        try:
            held = [f"GPU {n} {'busy' if dispatch.gpu_busy(n) else 'free'}" for n in dispatch.allowed_gpus(self.project)]
        except TomoPalError as e:  # no place for the locks: what a submit is refused with
            badge(self.gpus, f"GPUs: {e}", BAD)
            return
        badge(self.gpus, "GPUs: " + (", ".join(held) or f"none ({dispatch.no_gpu(self.project)})"))

    def _copy_cards(self) -> list[int]:
        """The GPUs a copied command may name, to run elsewhere: the
        project's, else this machine's."""
        mine = self.project.data.gpu.cards
        if mine is not None:
            return mine
        try:
            return list(range(len(gpus.cards())))
        except TomoPalError:
            return []

    def _set_cards(self) -> None:
        """The project's GPUs set to those checked: every one when they are
        all the machine's."""
        on = [n for n, b in self.cards.items() if b.isChecked()]
        if not on:
            self.say("Batch: the project keeps one GPU at least")
            self.refresh()
            return
        cards = None if len(on) == len(gpus.cards()) else on
        self.run("project.gpus", {"cards": cards}, lambda r: self.win.on_project(), channel="gpus", failed=lambda _: self.refresh())

    def _selected(self, among: dict[str, object]) -> list[str]:
        """The selected scans in `among`; the others, or that none is
        selected, said on the status bar."""
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        tags = [self.table.item(r, 0).text() for r in rows]
        bad = [t for t in tags if t not in among]
        if not tags:
            self.say("Batch: select scans")
        elif bad:
            self.say(f"Batch: skipped {', '.join(bad)}: see the state column")
        return [t for t in tags if t in among]

    def run_selected(self) -> None:
        for tag in self._selected(self._params):
            self.submit("recon.run", self._params[tag])

    def adopt_selected(self) -> None:
        for tag in self._selected(self._unrecorded):
            said = f"Batch: {Path(self._unrecorded[tag]).name} recorded as scan {tag}'s final volume"
            self.run("recon.adopt", {"tag": tag, "volume": self._unrecorded[tag]}, lambda r, said=said: self.say(said, 10), channel=f"adopt-{tag}")

    def commands(self, tags: list[str], gpu: str) -> str:
        """A `tomo-pal run` line for each of `tags` on card `gpu`, its params
        written to batch/<tag>.json for it to read: a shell of any OS takes
        a quoted path as it is, not a JSON text."""
        q = subprocess.list2cmdline if os.name == "nt" else lambda a: shlex.quote(a[0])
        at = self.project.work_dir / "batch"
        at.mkdir(exist_ok=True)
        lines = []
        for tag in tags:
            params = at / f"{tag}.json"
            params.write_text(json.dumps(self._params[tag]), encoding="utf-8")
            lines.append(f"tomo-pal run --project {q([str(self.project.path)])} --gpu {gpu} recon.run {q([str(params)])}")
        return "\n".join(lines)

    def copy(self) -> None:
        tags = self._selected(self._params)
        if tags and not self.gpu.currentText():
            # Named empty, the variable still pins the run: to no GPU.
            named = self.project.data.gpu.cards is not None
            why = "the project names none (gpu.cards)" if named else "this machine shows none: name the project's (gpu.cards)"
            self.say(f"Batch: no GPU to copy commands for: {why}")
        elif tags:
            qt.QApplication.clipboard().setText(self.commands(tags, self.gpu.currentText()))
            self.say(f"Batch: {len(tags)} commands for GPU {self.gpu.currentText()} copied", 10)
