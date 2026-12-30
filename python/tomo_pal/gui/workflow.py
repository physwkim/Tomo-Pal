"""The project's workflow, its geometry and whether its scans form energy
series: the header row that shows and switches it, and the dialog that
creates a project in one."""

from __future__ import annotations

import json
import os
from typing import Any

from silx.gui import qt

from tomo_pal import TomoPalError, _core
from tomo_pal.gui import prompts
from tomo_pal.gui.prompts import by_hand
from tomo_pal.gui.runner import message
from tomo_pal.gui.text import as_is, esc
from tomo_pal.project import TILTED, Kind, Project

NAMES: dict[tuple[Kind, bool], str] = {
    ("tomo", False): "Tomo",
    ("lamino", False): "Lamino",
    ("tomo", True): "XANES 3D",
    ("lamino", True): "Lamino XANES",
}
WORKFLOWS = list(NAMES)
KINDS: tuple[Kind, ...] = ("tomo", "lamino")
ABOUT = {
    ("tomo", False): "Parallel-beam CT at one energy.\nAlign estimates the center by Vo, entropy or phase correlation.",
    ("lamino", False): "Tilted rotation axis at one energy.\nAlign estimates the center by rings and scans the tilt.",
    ("tomo", True): "CT at every energy across an absorption edge.\nThe scans form energy series.",
    ("lamino", True): "Tilted axis at every energy across an edge.\nThe scans form energy series.",
}
# A step scan's E0 is the setpoint, a fly scan's the readback: 8333.0 and
# 8332.9 eV are one energy.
SAME_EV = 0.15


def workflow_of(project: Project) -> tuple[Kind, bool]:
    return project.data.geometry.kind, project.data.energy is not None


def detect(raw_root: str) -> tuple[str, bool | None]:
    """The scans under `raw_root` in a line, and whether their energies make
    a series: None when none states one. No metadata holds the tilt."""
    d = json.loads(_core.bl7c_discover(raw_root))
    n = len(d["scans"])
    said = f"{n} scan{'' if n == 1 else 's'}" + (f", {len(d['skipped'])} skipped" if d["skipped"] else "")
    evs = sorted(s["energy_ev"] for s in d["scans"] if s["energy_ev"] is not None)
    if not evs:
        return f"{said} · no energy in their metadata", None
    steps = 1 + sum(b - a > SAME_EV for a, b in zip(evs, evs[1:]))
    if steps == 1:
        return f"{said} · at {evs[0]:.1f} eV", False
    return f"{said} · energies {evs[0]:.1f}–{evs[-1]:.1f} eV in {steps} steps", True


def _toggles(layout: qt.QHBoxLayout, title: str, labels: tuple[str, str], parent: qt.QWidget) -> qt.QButtonGroup:
    layout.addWidget(qt.QLabel(f"<span style='color:#5b6472'>{title}</span>"))
    group = qt.QButtonGroup(parent, exclusive=True)
    for i, text in enumerate(labels):
        b = qt.QPushButton(text, checkable=True)
        group.addButton(b, i)
        layout.addWidget(b)
    return group


class WorkflowBar(qt.QFrame):
    """The project, and its workflow switched by hand through
    `project.workflow`; shown again from project.toml on every change."""

    def __init__(self, win: Any):
        super().__init__()
        self.win = win
        lay = qt.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.name = qt.QLabel(textFormat=qt.Qt.RichText)
        lay.addWidget(self.name)
        lay.addStretch(1)
        self.geometry = _toggles(lay, "Geometry", ("Tomo", "Lamino"), self)
        lay.addSpacing(12)
        self.energy = _toggles(lay, "Energy", ("Single", "XANES"), self)
        lay.addSpacing(12)
        self.workflow = qt.QLabel()
        self.hint = qt.QLabel()
        lay.addWidget(self.workflow)
        lay.addWidget(self.hint)
        for group in (self.geometry, self.energy):
            # A click's, not a sync's.
            group.idClicked.connect(lambda _: by_hand(self._switch))

    def sync(self) -> None:
        p = self.win.project
        kind, xanes = workflow_of(p)
        self.geometry.button(KINDS.index(kind)).setChecked(True)
        self.energy.button(int(xanes)).setChecked(True)
        self.name.setText(f"<b>{esc(p.work_dir.name)}</b>")
        self.name.setToolTip(as_is(str(p.path)))
        self.workflow.setText(f"<b>{NAMES[kind, xanes]}</b>")
        e = p.data.energy
        hint = f'[geometry] kind = "{kind}"'
        if e is not None:
            hint += " · [energy]" + ("" if e.ref_ev is None else f" ref_ev = {e.ref_ev:g}")
        self.hint.setText(f"<span style='color:#5b6472; font-family:monospace'>{hint}</span>")

    def _switch(self) -> None:
        kind, xanes = KINDS[self.geometry.checkedId()], bool(self.energy.checkedId())
        geo = self.win.project.data.geometry
        if (kind, xanes) == workflow_of(self.win.project):
            return
        if kind not in TILTED and geo.tilt_deg is not None:
            q = f"{NAMES[kind, xanes]} has no tilt. Clear the tilt {geo.tilt_deg:g}°? Its decisions stay as the record."
            if not prompts.confirm(self, q):
                self.sync()
                return
        # A refusal, leaving XANES while scans are in a series, is in the status bar.
        self.win.runner.run(
            "project.workflow",
            {"kind": kind, "xanes": xanes},
            lambda r: self.win.on_project(),
            failed=lambda _: self.sync(),
        )


class NewProjectDialog(qt.QDialog):
    """A project created in one of the four workflows; the raw root's scans
    suggest the energy, nothing the geometry. `path`: project.toml's, else a
    work directory is asked for; created there by another process, as
    project_open creates it, it is the project."""

    def __init__(self, path: str | None = None, parent: qt.QWidget | None = None):
        super().__init__(parent, windowTitle="New project")
        self.path = path
        self.project: Project | None = None
        form = qt.QFormLayout()
        self.raw = qt.QLineEdit(readOnly=True)
        form.addRow("raw root", self._browse(self.raw, "Raw data root (read only)", self.set_raw))
        self.work = qt.QLineEdit(readOnly=True)
        if path is None:
            work = self._browse(self.work, "Work directory (project.toml goes here)", self.set_work)
            form.addRow("work directory", work)
        else:
            form.addRow("project", qt.QLabel(path, textFormat=qt.Qt.PlainText))
        self.detected = qt.QLabel(wordWrap=True, textFormat=qt.Qt.RichText)
        form.addRow("detected", self.detected)

        grid = qt.QGridLayout()
        for i, text in enumerate(("Tomo", "Lamino")):
            grid.addWidget(qt.QLabel(f"<b>{text}</b>"), 0, 1 + i, qt.Qt.AlignHCenter)
        for i, text in enumerate(("Single", "XANES")):
            grid.addWidget(qt.QLabel(f"<b>{text}</b>"), 1 + i, 0)
        self.cards = qt.QButtonGroup(self, exclusive=True)
        for i, (kind, xanes) in enumerate(WORKFLOWS):
            b = qt.QPushButton(f"{NAMES[kind, xanes]}\n{ABOUT[kind, xanes]}", checkable=True)
            b.setSizePolicy(qt.QSizePolicy.Expanding, qt.QSizePolicy.Expanding)
            self.cards.addButton(b, i)
            grid.addWidget(b, 1 + xanes, 1 + KINDS.index(kind))
        self.cards.button(WORKFLOWS.index(("lamino", False))).setChecked(True)
        self.cards.idToggled.connect(lambda *_: self._ready())
        if path is not None:
            made = qt.QTimer(self, interval=500)
            made.timeout.connect(self._made_elsewhere)
            self.finished.connect(made.stop)
            made.start()

        note = qt.QLabel(
            "Written to project.toml as [geometry] kind and [energy]; changed later in the window's header.",
            wordWrap=True,
        )
        self.error = qt.QLabel(wordWrap=True, styleSheet="color:#b00", textFormat=qt.Qt.PlainText)
        buttons = qt.QDialogButtonBox(qt.QDialogButtonBox.Cancel)
        self.create_button = buttons.addButton("Create", qt.QDialogButtonBox.ActionRole)
        self.create_button.clicked.connect(self._create)
        buttons.rejected.connect(self.reject)
        lay = qt.QVBoxLayout(self)
        for item in (form, grid):
            lay.addLayout(item)
        for w in (note, self.error, buttons):
            lay.addWidget(w)
        self._ready()

    def _browse(self, edit: qt.QLineEdit, title: str, set_: Any) -> qt.QWidget:
        w = qt.QWidget()
        lay = qt.QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(edit)
        b = qt.QPushButton("Browse…")

        def pick() -> None:
            d = qt.QFileDialog.getExistingDirectory(self, title, edit.text())
            if d:
                set_(d)

        b.clicked.connect(pick)
        lay.addWidget(b)
        return w

    def chosen(self) -> tuple[Kind, bool]:
        return WORKFLOWS[self.cards.checkedId()]

    def set_raw(self, raw: str) -> None:
        self.raw.setText(raw)
        try:
            said, xanes = detect(raw)
        except TomoPalError as e:
            self.detected.setText(f"<span style='color:#b00'>{esc(message(e))}</span>")
        else:
            if xanes is not None:
                self.cards.button(WORKFLOWS.index((self.chosen()[0], xanes))).setChecked(True)
                said += f" → suggests {'XANES' if xanes else 'Single'}"
            self.detected.setText(said)
        self._ready()

    def set_work(self, work: str) -> None:
        self.work.setText(work)
        self._ready()

    def _ready(self) -> None:
        self.error.clear()
        self.create_button.setText(f"Create {NAMES[self.chosen()]} project")
        self.create_button.setEnabled(bool(self.raw.text() and (self.path or self.work.text())))

    def _made_elsewhere(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            self.project = Project.open(self.path)
        except (TomoPalError, OSError, ValueError) as e:
            self.error.setText(f"{self.path}: {message(e)}")
            return
        self.accept()

    def _create(self) -> None:
        path = self.path or os.path.join(self.work.text(), "project.toml")
        try:
            self.project = Project.create(path, self.raw.text(), *self.chosen())
        except (TomoPalError, OSError) as e:
            self.error.setText(message(e))
            return
        self.accept()
