"""Energy: a XANES project's energy series, each one sample's scans across an
absorption edge, and the reference energy the others are registered to."""

from __future__ import annotations

from silx.gui import qt

from lamino_pal.gui.table import fill
from lamino_pal.gui.tabs.base import BAD, GOOD, Tab, badge, button, floats
from lamino_pal.ops.energy import scales

COLUMNS = ("E (eV)", "tag", "kind", "bin", "group", "scale", "state")


class EnergyTab(Tab):
    NAME = "Energy"
    default_op = "energy.reference"

    def __init__(self, win):
        super().__init__(win)
        self.series = qt.QComboBox()
        self.series.currentTextChanged.connect(lambda _: self._fill())
        self.ref = qt.QLabel()
        self.table = qt.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        tip = "to the reference's magnification: frames read at c + scale (o - c) about the optical axis c"
        self.table.horizontalHeaderItem(COLUMNS.index("scale")).setToolTip(tip)
        top = qt.QHBoxLayout()
        top.addWidget(qt.QLabel("series"))
        top.addWidget(self.series)
        top.addStretch(1)
        top.addWidget(self.ref)
        layout = qt.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.table, 1)

        ref = self.section("Reference energy", "energy.reference")
        tip = "where the center and sample band are decided, and what every other energy is registered to"
        ref.addRow(button("Make selected the reference", self.make_reference, tip))
        ref.addRow(button("Clear the reference", lambda: self.reference(None)))

        opt = self.section("Zone-plate optics", "energy.optics")
        self.magnification = qt.QLineEdit(placeholderText="unstated")
        self.magnification.setToolTip("nominal, at a series' lowest energy")
        opt.addRow("magnification", self.magnification)
        self.axis = qt.QLineEdit(placeholderText="unstated")
        self.axis.setToolTip("x, y where the optical axis meets the detector, full-resolution px")
        opt.addRow("optical axis px", self.axis)
        tip = "the focal length grows with energy: each energy is scaled about the axis to the reference's"
        opt.addRow(button("State the optics", self.state_optics, tip))
        self.panel.addStretch(1)

    def _fill(self) -> None:
        f = self.project.data
        ref = None if f.energy is None else f.energy.ref_ev
        scans = sorted((s for s in f.scan if s.series == self.series.currentText()), key=lambda s: s.energy_ev)
        scale = scales(f, self.series.currentText())
        rows = []
        for s in scans:
            sc = f"{scale[s.tag]:.5f}" if s.tag in scale else ""
            cells = (f"{s.energy_ev:.2f}", s.tag, s.kind, str(s.bin), s.group or "", sc, "")
            items = [qt.QTableWidgetItem(text) for text in cells]
            if s.energy_ev == ref:
                items[-1].setText("reference")
                items[-1].setForeground(qt.QColor(GOOD))
            rows.append(items)
        fill(self.table, rows)
        self.table.resizeColumnsToContents()
        if ref is None:
            badge(self.ref, "reference: undecided", BAD)
        else:
            badge(self.ref, f"reference: {ref:.2f} eV", GOOD)

    def make_reference(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        if not rows:
            self.say("Energy: select an energy")
            return
        s = self.project.data.find_scan(self.table.item(rows.pop(), 1).text())
        self.reference(s.energy_ev)

    def reference(self, ev: float | None) -> None:
        said = "undecided" if ev is None else f"{ev:.2f} eV"
        self.run("energy.reference", {"ref_ev": ev}, lambda r: self.say(f"Energy: reference {said}", 10))

    def state_optics(self) -> None:
        m, axis = self.magnification.text().strip(), self.axis.text().strip()
        try:
            params = {"magnification": float(m) if m else None, "optical_axis_px": floats(axis) if axis else None}
        except ValueError as e:
            self.say(f"Energy: {e}")
            return
        self.run("energy.optics", params, lambda r: self.say("Energy: optics stated", 10))

    def on_project(self) -> None:
        e = self.project.data.energy
        self.magnification.setText("" if e is None or e.magnification is None else f"{e.magnification:g}")
        xy = None if e is None else e.optical_axis_px
        self.axis.setText("" if xy is None else f"{xy[0]:g}, {xy[1]:g}")
        names = sorted({s.series for s in self.project.data.scan if s.series is not None})
        if names != [self.series.itemText(i) for i in range(self.series.count())]:
            current = self.series.currentText()
            self.series.blockSignals(True)
            self.series.clear()
            self.series.addItems(names)
            self.series.setCurrentText(current)
            self.series.blockSignals(False)
        self._fill()
