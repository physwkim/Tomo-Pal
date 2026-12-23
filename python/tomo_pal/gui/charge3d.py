"""A chem.fit's white line or e50 in 3D: each voxel of the mask coloured by
its energy, the rest clear, the fit's box alone."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
from napari.utils.colormaps import ensure_colormap
from silx.gui import qt
from vispy import scene
from vispy.color import Colormap

from tomo_pal.gui import colormaps, prompts
from tomo_pal.ops.chem import FitResult

MAPS = {"White-line energy": "peak_energies", "e50": "e50"}
CUTS = {"none": None, "above a z slice": 0, "in front of a y slice": 1, "left of an x slice": 2}
SIDE = 256  # voxels the box's longest side is drawn with at most: binned to it
Look = tuple[float, float, str, float]  # a map's colour range, eV, napari colormap and gamma
FLOOR = 0.1  # the drawn volume's least value in the mask; under it a voxel is clear


def _binned(a: np.ndarray, bins: tuple[int, int, int]) -> np.ndarray:
    """Means of `a`'s blocks of `bins` (z, y, x) voxels, NaN where a block
    has no value; what is left past the last whole block is dropped."""
    (bz, by, bx), (nz, ny, nx) = bins, (s // b for s, b in zip(a.shape, bins))
    cubes = a[: nz * bz, : ny * by, : nx * bx].reshape(nz, bz, ny, by, nx, bx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(cubes, axis=(1, 3, 5)).astype(np.float32)


class Charge3D(qt.QWidget):
    """Fit `path` in a window of its own, each map coloured as `look` gives
    it when drawn, the Chemistry tab's layer of it; None: the map has no
    range, as e50 has none where no voxel has one."""

    def __init__(self, path: Path, look: Callable[[str], Look | None], parent: qt.QWidget | None = None):
        super().__init__(parent, qt.Qt.Window)
        # Else each one closed stays its parent's child, with its maps.
        self.setAttribute(qt.Qt.WA_DeleteOnClose)
        self._closed = False
        self.setWindowTitle(f"{path.name} in 3D")
        with h5py.File(path, "r") as h:
            meta = FitResult.model_validate_json(h.attrs["meta"])
            if meta.box is None:
                # A fit from before `box`: where its mask is.
                at = [np.flatnonzero(h["mask"][()].any(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
                self.box = tuple((int(a[0]), int(a[-1]) + 1) if a.size else (0, n) for a, n in zip(at, h["mask"].shape))
            else:
                self.box = meta.box
            cut = tuple(slice(a, b) for a, b in self.box)
            self.bin = max(1, -(-max(b - a for a, b in self.box) // SIDE))
            # A side shorter than a cube is binned whole, not dropped.
            self.bins = tuple(min(self.bin, b - a) for a, b in self.box)
            self.maps = {name: _binned(h[key][cut], self.bins) for name, key in MAPS.items()}
        self.look = look
        self._data: tuple | None = None  # the map and the range the volume's data was made of
        colormaps.register()

        # No keys of vispy's: its Escape closes the canvas alone, leaving the window open and blank, and a
        # callable of this window kept by the canvas would keep the maps past the window's deletion.
        self.canvas = scene.SceneCanvas(keys=None, bgcolor="black", size=(720, 720))
        qt.QShortcut(qt.QKeySequence(qt.Qt.Key_Escape), self).activated.connect(self.close)
        view = self.canvas.central_widget.add_view()
        view.camera = scene.TurntableCamera(fov=30, elevation=15, azimuth=-60)
        # Each side as long as it is, in cubes.
        thick = tuple(b / self.bin for b in self.bins)
        nz, ny, nx = (n * t for n, t in zip(self.maps["e50"].shape, thick))
        # z down the screen, as the slices are numbered.
        root = scene.Node(parent=view.scene)
        root.transform = scene.transforms.STTransform(scale=(1, 1, -1), translate=(0, 0, nz - 1))
        self.volume = scene.visuals.Volume(
            np.zeros((2, 2, 2), np.float32),
            parent=root,
            method="translucent",
            interpolation="nearest",
            clim=(0, 1),
            clipping_planes_coord_system="visual",
        )
        self.volume.transform = scene.transforms.STTransform(scale=thick[::-1])
        view.camera.set_range(x=(0, nx), y=(0, ny), z=(0, nz))

        self.map = qt.QComboBox()
        self.map.addItems(list(MAPS))
        self.map.currentTextChanged.connect(lambda _: self.draw())
        self.opacity = qt.QSlider(qt.Qt.Horizontal)
        self.opacity.setRange(1, 100)
        self.opacity.setValue(15)
        self.opacity.setToolTip("of each voxel drawn: low shows the inside through the surface")
        self.opacity.valueChanged.connect(lambda _: self.draw())
        self.cut = qt.QComboBox()
        self.cut.addItems(list(CUTS))
        self.cut.setToolTip("the part of the volume left out, to see a section")
        self.cut.currentTextChanged.connect(lambda _: self._cut_changed())
        self.at = qt.QSlider(qt.Qt.Horizontal)
        self.at.valueChanged.connect(lambda _: self._clip())
        self.at_said = qt.QLabel()
        self.said = qt.QLabel(textFormat=qt.Qt.PlainText)
        save = qt.QPushButton("Save screenshot")
        save.clicked.connect(lambda _=False: self._save())
        row = qt.QHBoxLayout()
        for label, w in (("map", self.map), ("opacity", self.opacity), ("cut away", self.cut)):
            row.addWidget(qt.QLabel(label))
            row.addWidget(w)
        row.addWidget(self.at, 1)
        row.addWidget(self.at_said)
        row.addWidget(save)
        layout = qt.QVBoxLayout(self)
        layout.addWidget(self.canvas.native, 1)
        layout.addLayout(row)
        layout.addWidget(self.said)
        self.resize(900, 900)
        self._cut_changed()
        self.draw()

    def draw(self) -> None:
        """The map picked, as its look is now."""
        name = self.map.currentText()
        look = self.look(name)
        lo, hi, cmap, gamma = look or (np.nan, np.nan, colormaps.MAP, 1.0)  # no range: every voxel clear
        colors = ensure_colormap(cmap)
        data = (name, None if look is None else (lo, hi))
        if data != self._data:  # a colormap, gamma or opacity alone leaves the data as it is
            t = np.clip((self.maps[name] - lo) / max(hi - lo, 1e-6), 0, 1)
            self.volume.set_data(np.where(np.isfinite(t), FLOOR + (1 - FLOOR) * np.nan_to_num(t), 0).astype(np.float32))
            self._data = data
        alpha = self.opacity.value() / 100
        steps = np.linspace(0, 1, 32)
        rgba = np.r_[[[0, 0, 0, 0]] * 2, [[*c[:3], alpha] for c in colors.map(steps)]]
        # Colour u at t = u ** (1 / gamma) of the range: the colour of t ** gamma there, as napari's 2D map.
        self.volume.cmap = Colormap(rgba, controls=np.r_[0.0, FLOOR - 1e-3, FLOOR + (1 - FLOOR) * steps ** (1 / gamma)])
        box = ", ".join(f"{k} {a}-{b}" for k, (a, b) in zip("zyx", self.box))
        binned = f", drawn in cubes of {self.bin} voxels" if self.bin > 1 else ""
        shown = f"{name}, {colors.name} from {lo:.1f} to {hi:.1f} eV" if look is not None else f"{name}: no voxel of the fit has one"
        self.said.setText(f"{shown}; the stack's {box}{binned}. Drag turns, the wheel zooms.")
        self.canvas.update()

    def let_go(self) -> None:
        """Taken off its tab: hidden now, closed from the event loop, as
        vispy's canvas close runs the events queued. Queued in Qt alone: a
        Python callable queued behind a deletion its user asked is kept. A
        save under way finds it closed."""
        self._closed = True
        self.hide()
        qt.QMetaObject.invokeMethod(self, "close", qt.Qt.QueuedConnection)

    def changed(self, name: str) -> None:
        """Map `name`'s look changed: drawn again if it is the one shown."""
        if name == self.map.currentText():
            self.draw()

    def _cut_changed(self) -> None:
        axis = CUTS[self.cut.currentText()]
        self.at.setVisible(axis is not None)
        self.at_said.setVisible(axis is not None)
        if axis is not None:
            a, b = self.box[axis]
            self.at.blockSignals(True)
            self.at.setRange(a, b - 1)
            self.at.setValue((a + b) // 2)
            self.at.blockSignals(False)
        self._clip()

    def _clip(self) -> None:
        axis = CUTS[self.cut.currentText()]
        if axis is None:
            self.volume.clipping_planes = None
        else:
            # The visual's axes are x, y, z, in drawn voxels.
            position, normal = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            position[2 - axis] = (self.at.value() - self.box[axis][0]) / self.bins[axis]
            normal[2 - axis] = 1.0
            self.volume.clipping_planes = np.array([[position, normal]])
            self.at_said.setText(f"{'zyx'[axis]} {self.at.value()}")
        self.canvas.update()

    def _save(self) -> None:
        dest = prompts.save_file(self, "Save screenshot", "charge3d.png", "PNG (*.png)", ".png")
        # Closed as it was asked, by another fit shown, it is no more to save.
        if not dest or self._closed:
            return
        if self.grab().save(dest, "PNG"):
            self.said.setText(f"Saved {dest}.")
        else:
            self.said.setText(f"Not saved: {dest} could not be written.")

    def closeEvent(self, event: qt.QCloseEvent) -> None:
        self._closed = True
        self.canvas.close()
        super().closeEvent(event)
