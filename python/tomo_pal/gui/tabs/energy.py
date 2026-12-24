"""Energy: a XANES project's energy series, each one sample's scans across an
absorption edge, and the reference energy the others are registered to."""

from __future__ import annotations


from silx.gui import qt

from tomo_pal import Refused
from tomo_pal.gui.filled import Filled
from tomo_pal.gui.table import fill
from tomo_pal.gui.tabs.base import BAD, GOOD, WARN, Tab, badge, button, floats, refill
from tomo_pal.jobs import JobState
from tomo_pal.ops.curve import _moved_from
from tomo_pal.ops.energy import registration, scales

COLUMNS = ("E (eV)", "tag", "kind", "bin", "group", "scale", "shift x, y, z (vox)", "fit", "residual", "state")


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
        tip = "what the middle of the registered band moves by in this energy's final volume, as energy.register found it"
        self.table.horizontalHeaderItem(COLUMNS.index("shift x, y, z (vox)")).setToolTip(tip)
        tip = "the magnification, turn (°) and longest deformation (vox) energy.register found from paired particles"
        self.table.horizontalHeaderItem(COLUMNS.index("fit")).setToolTip(tip)
        tip = "RMS of the shifts left once read through the fit: in the blocks held out of it, or, of an object that cuts into no blocks, in the quarters of its outline"
        self.table.horizontalHeaderItem(COLUMNS.index("residual")).setToolTip(tip)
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
        self.axis = qt.QLineEdit(placeholderText="detector middle")
        self.axis.setToolTip("x, y where the optical axis meets the detector, full-resolution px")
        opt.addRow("optical axis px", self.axis)
        self._filled = Filled(self.magnification, self.axis)
        tip = "the focal length grows with energy: each energy is scaled about the axis to the reference's"
        opt.addRow(button("State the optics", self.state_optics, tip))

        mag = self.section("Magnification correction", "energy.apply")
        self.new_tag = qt.QLineEdit(placeholderText="<scan>_m, the first free")
        self.new_tag.setToolTip("the corrected frames take the energy's place in the series; the original leaves it")
        mag.addRow("new tag", self.new_tag)
        self.curve = qt.QLineEdit(placeholderText="none: no shift curve")
        tip = "an align.curve_measure of the original frames: each frame moved too; its center becomes the new scan's"
        self.curve.setToolTip(tip)
        pick = button("…", self._pick_curve, "pick the scan's shift curve")
        pick.setMaximumWidth(32)
        curve = qt.QHBoxLayout()
        curve.addWidget(self.curve, 1)
        curve.addWidget(pick)
        mag.addRow("shift curve", curve)
        tip = "the selected energy's frames scaled about the optical axis to the reference's magnification (job)"
        mag.addRow(button("Correct selected", self.correct, tip))

        reg = self.section("3D registration to reference", "energy.register")
        self.limit = qt.QLineEdit(placeholderText="0.5")
        self.limit.setToolTip("voxels: an energy whose residual exceeds it reads check")
        reg.addRow("residual limit vox", self.limit)
        tip = (
            "each energy's final volume moved, turned, magnified and bent onto the reference's, "
            "over the group's sample band once decided"
        )
        self.register_all = button("Register all to the reference", self.register, tip)
        self.register_all.setAccessibleName(self.register_all.text())
        reg.addRow(self.register_all)
        self.panel.addStretch(1)

    def _fill(self) -> None:
        f = self.project.data
        series = self.series.currentText()
        ref = None if f.energy is None else f.energy.ref_ev
        scans = sorted((s for s in f.scan if s.series == series), key=lambda s: s.energy_ev)
        scale = scales(f, series)
        try:
            reg = registration(self.project, series) if series else None
        except Refused as e:  # a file at its name that is not its registration: the scans without one
            reg = None
            self.say(f"Energy: {e}")
        done, stale = ({e.tag: e for e in reg[0].scans}, reg[1]) if reg else ({}, set())
        rows = []
        for s in scans:
            sc = f"{scale[s.tag]:.5f}" if s.tag in scale else ""
            h5 = self.project.work_dir / s.h5
            moved = h5.is_file() and _moved_from(h5) is not None
            # A registration that no longer holds shows none of its numbers.
            e = done.get(s.tag) if s.tag not in stale else None
            e = None if e is None or e.state == "reference" else e
            shift = "" if e is None else ", ".join(f"{v:+.2f}" for v in e.shift_vox)
            fit = "" if e is None else f"x{e.scale:.5f}, {e.turn_deg:.3f}°, {e.bend_vox:.2f}"
            res = "" if e is None else "unmeasured" if e.residual_vox is None else f"{e.residual_vox:.2f} {e.residual_by or ''}".strip()
            marks = (
                ("reference", s.energy_ev == ref),
                ("corrected", moved),
                ("" if e is None else e.state, e is not None),
                ("registration stale", s.tag in stale),
            )
            state = ", ".join(w for w, on in marks if on)
            cells = (f"{s.energy_ev:.2f}", s.tag, s.kind, str(s.bin), s.group or "", sc, shift, fit, res, state)
            items = [qt.QTableWidgetItem(text) for text in cells]
            if e is not None:
                more = 100 * (e.stretch[0][0] - 1)
                items[cells.index(fit)].setToolTip(f"magnified on top by its blocks' shifts: {more:+.2f} %")
            if s.tag in stale or (e is not None and e.state != "registered"):
                items[-1].setForeground(qt.QColor(WARN))
            elif s.energy_ev == ref:
                items[-1].setForeground(qt.QColor(GOOD))
            rows.append(items)
        fill(self.table, rows)
        self.table.resizeColumnsToContents()
        if ref is None:
            badge(self.ref, "reference: undecided", BAD)
            self.register_all.setText("Register all to the reference")
        else:
            badge(self.ref, f"reference: {ref:.2f} eV", GOOD)
            self.register_all.setText(f"Register all to {ref:.2f} eV")

    def _selected(self) -> str | None:
        """The selected energy's scan tag; None, said, for none."""
        rows = {i.row() for i in self.table.selectedIndexes()}
        if not rows:
            self.say("Energy: select an energy")
            return None
        return self.table.item(rows.pop(), 1).text()

    def make_reference(self) -> None:
        if tag := self._selected():
            self.reference(self.project.data.find_scan(tag).energy_ev)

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
        self._filled.settle()
        self.run("energy.optics", params, lambda r: self.say("Energy: optics stated", 10))

    def correct(self) -> None:
        tag = self._selected()
        if not tag:
            return
        new = self.new_tag.text().strip() or self.free_tag(f"{tag}_m")
        params = {"tag": tag, "new_tag": new}
        if curve := self.curve.text().strip():
            params["curve"] = curve
        self.submit("energy.apply", params)

    def register(self) -> None:
        series = self.series.currentText()
        if not series:
            self.say("Energy: put scans in an energy series first")
            return
        params = {"series": series, "overwrite": True}
        if limit := self.limit.text().strip():
            try:
                params["residual_limit_vox"] = float(limit)
            except ValueError as e:
                self.say(f"Energy: {e}")
                return
        self.submit("energy.register", params)

    def _pick_curve(self) -> None:
        path = self.pick_curve("Shift curve")
        if path:
            self.curve.setText(path)

    def on_job(self, st: JobState) -> None:
        if st.status == "done" and st.op == "energy.apply":
            r = st.result
            c = "undecided" if r["center_px"] is None else f"{r['center_px']:.2f} px"
            said = f"{r['source']} as {r['tag']}, scale {r['scale']:.5f}, center {c}"
            self.say(f"Energy: job {st.id} corrected {said}", 10)
        if st.status == "done" and st.op == "energy.register":
            others = [e for e in st.result["scans"] if e["state"] != "reference"]
            check = sum(e["state"] != "registered" for e in others)
            said = f"{len(others) - check} of {len(others)} energies registered to {st.result['reference']}"
            self.say(f"Energy: job {st.id}: {said}" + (f"; {check} to check" if check else ""), 10)
            self.series.setCurrentText(st.params["series"])
        # A registration reads the final volumes: a new one may leave it stale.
        if st.status == "done" and st.op in ("energy.register", "recon.run"):
            self._fill()

    def on_project(self) -> None:
        # The project's optics, but in a field edited and not yet stated.
        e = self.project.data.energy
        self._filled.put(self.magnification, "" if e is None or e.magnification is None else f"{e.magnification:g}")
        xy = None if e is None else e.optical_axis_px
        self._filled.put(self.axis, "" if xy is None else f"{xy[0]:g}, {xy[1]:g}")
        refill(self.series, sorted({s.series for s in self.project.data.scan if s.series is not None}))
        self._fill()
