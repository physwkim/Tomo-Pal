"""Data: the raw root's scan folders, imported at a bin and grouped by mount."""

from __future__ import annotations

from silx.gui import qt

from tomo_pal.gui.actions import RunOpDialog
from tomo_pal.gui.table import fill
from tomo_pal.gui.tabs.base import Tab, button, floats, offers, spin
from tomo_pal.jobs import JobState
from tomo_pal.ops.registry import Result

COLUMNS = (
    "folder", "tag", "kind", "N", "flats", "range °", "speed °/s", "exposure s", "energy eV", "imported", "group",
    "series",
)


def _num(x: float | None) -> str:
    return "" if x is None else f"{x:g}"


class DataTab(Tab):
    NAME = "Data"
    default_op = "scan.discover"

    def __init__(self, win):
        super().__init__(win)
        self.on_result("scan.discover", lambda p, r: self._show(r))
        self._found: list[dict] = []
        self._shown = False
        self.root = qt.QLabel(textFormat=qt.Qt.PlainText)
        self.root.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        self.table = qt.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qt.QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(qt.QAbstractItemView.DoubleClicked)
        self.table.setSortingEnabled(True)
        self._refill = False  # a fill waits on the cell being edited
        self.table.itemDelegate().closeEditor.connect(lambda *_: qt.QTimer.singleShot(0, self._edited))
        series = COLUMNS.index("series")
        self.gate(lambda on: self.table.setColumnHidden(series, not on), offers("energy.series"))
        self.skipped = qt.QLabel(wordWrap=True, textFormat=qt.Qt.PlainText)
        layout = qt.QVBoxLayout(self)
        layout.addWidget(self.root)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.skipped)

        imp = self.section("Import")
        self.bin = spin(1, 8, 2)
        imp.addRow("bin", self.bin)
        imp.addRow(button("Discover", self.discover, "list the scan folders under the raw root"))
        imp.addRow(button("Import selected", self.import_, "one job per folder; the tag column is editable"))
        imp.addRow(button("Import another beamline's…", lambda: RunOpDialog(self.win, "scan.import_from").show()))
        imp.addRow(button("Adopt an h5…", lambda: RunOpDialog(self.win, "scan.adopt").show()))
        imp.addRow(button("DXchange metadata…", lambda: RunOpDialog(self.win, "scan.conform").show()))
        grp = self.section("Mount group")
        self.group = qt.QLineEdit(placeholderText="group name")
        grp.addRow("group", self.group)
        grp.addRow(button("Assign selected", self.assign_named))
        grp.addRow(button("Ungroup selected", lambda: self.assign(None)))
        ser = self.section("Energy series", "energy.series")
        self.series = qt.QLineEdit(placeholderText="series name")
        ser.addRow("series", self.series)
        self.energies = qt.QLineEdit(placeholderText="each scan file's")
        self.energies.setToolTip("one per selected scan, from the top; empty: the energy each import recorded")
        ser.addRow("E (eV)", self.energies)
        ser.addRow(button("Put selected in series", self.put_in_series, "a series holds each energy once"))
        ser.addRow(button("Take selected out", lambda: self.in_series(None)))
        self.panel.addStretch(1)

    def showEvent(self, event: qt.QShowEvent) -> None:
        if not self._shown:
            self._shown = True
            self.discover()
        super().showEvent(event)

    def discover(self) -> None:
        self.root.setText(f"raw root (read only): {self.project.raw_root}")
        self.run("scan.discover", {})

    def _show(self, r: Result) -> None:
        d = r.model_dump(mode="json")
        self._found = d["scans"]
        self._fill()
        self.skipped.setText(
            "" if not d["skipped"] else "skipped: " + "; ".join(f"{raw} ({why})" for raw, why in d["skipped"])
        )

    def _edited(self) -> None:
        if self._refill:
            self._fill()

    def _fill(self) -> None:
        t = self.table
        if t.state() == qt.QAbstractItemView.EditingState:
            self._refill = True  # filled now, the cell's editor would close
            return
        self._refill = False
        # A tag typed for a folder stays its tag until the folder is imported.
        cells = [(t.item(r, 0), t.item(r, 1)) for r in range(t.rowCount())]
        typed = {raw.text(): tag.text() for raw, tag in cells if tag.flags() & qt.Qt.ItemIsEditable}
        groups = {s.tag: s.group for s in self.project.data.scan}
        series = {s.tag: s.series for s in self.project.data.scan}
        rows = []
        for f in self._found:
            cells = (
                f["raw"],
                f["imported"][0] if f["imported"] else typed.get(f["raw"], f["tag"]),
                f["kind"],
                str(f["n"]) if f["frames_per_angle"] == 1 else f"{f['n']} ×{f['frames_per_angle']}",
                str(f["n_flat"]),
                _num(f["range_deg"]),
                _num(f["speed_dps"]),
                _num(f["exptime_s"]),
                _num(f["energy_ev"]),
                ", ".join(f["imported"]),
                ", ".join(sorted({groups.get(t) or "" for t in f["imported"]} - {""})),
                ", ".join(sorted({series.get(t) or "" for t in f["imported"]} - {""})),
            )
            items = [qt.QTableWidgetItem(text) for text in cells]
            for col, item in enumerate(items):
                if col != 1 or f["imported"]:
                    item.setFlags(item.flags() & ~qt.Qt.ItemIsEditable)
            rows.append(items)
        fill(self.table, rows)
        self.table.resizeColumnsToContents()

    def _rows(self) -> list[tuple[str, str, bool]]:
        """The selected rows' (folder, tag, imported)."""
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [
            (self.table.item(r, 0).text(), self.table.item(r, 1).text(), bool(self.table.item(r, 9).text()))
            for r in rows
        ]

    def import_(self) -> None:
        rows = [r for r in self._rows() if not r[2]]
        if not rows:
            self.say("Data: select folders not imported yet")
        for raw, tag, _ in rows:
            self.submit("scan.import", {"raw": raw, "tag": tag, "bin": self.bin.value()})

    def _imported(self) -> list[str]:
        """The selected rows' imported tags, every one a folder was imported
        under; none with the user told to select some."""
        made = {f["raw"]: f["imported"] for f in self._found}
        tags = [t for raw, _, _ in self._rows() for t in made.get(raw, [])]
        if not tags:
            self.say("Data: select imported scans")
        return tags

    def assign_named(self) -> None:
        name = self.group.text().strip()
        if not name:
            self.say("Data: name the group")
            return
        self.assign(name)

    def assign(self, group: str | None) -> None:
        tags = self._imported()
        if not tags:
            return
        self.run("scan.assign_group", {"tags": tags, "group": group}, lambda r: self._assigned(group))

    def put_in_series(self) -> None:
        name = self.series.text().strip()
        if not name:
            self.say("Data: name the series")
            return
        self.in_series(name)

    def in_series(self, series: str | None) -> None:
        tags = self._imported()
        if not tags:
            return
        params = {"tags": tags, "series": series}
        if series is not None and self.energies.text().strip():
            try:
                params["energies_ev"] = floats(self.energies.text())
            except ValueError as e:
                self.say(f"Data: E: {e}")
                return
        said = f"in series {series}" if series else "out of their series"
        self.run("energy.series", params, lambda r: self.say(f"Data: {len(tags)} scans {said}", 10))

    def _assigned(self, group: str | None) -> None:
        if group is not None:
            self.win.set_context(group=group)

    def on_project(self) -> None:
        self._fill()

    def on_job(self, st: JobState) -> None:
        if st.op == "scan.import":
            self.discover()
