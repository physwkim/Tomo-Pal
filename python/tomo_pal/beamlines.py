"""Other beamlines' scans, read into the DXchange file the program works on.

Where each format keeps its frames is tomoxide's `io::layouts` to say (its
port of dxchange's readers); here they are copied as they are stored, a batch at
a time. Angles are degrees, a format that states no angles needs them
given, and flats taken along the scan keep their place in it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import h5py
import numpy as np
import tifffile

from tomo_pal import Refused, _core, dxchange

BATCH = 32


@dataclass
class H5Frames:
    """Frames `index` (increasing) of 3-D dataset `name`."""

    path: Path
    name: str
    index: np.ndarray

    def _of(self, f: h5py.File) -> h5py.Dataset:
        d = f.get(self.name)
        if not isinstance(d, h5py.Dataset) or d.ndim != 3:
            raise Refused(f"{self.path} has no 3-D {self.name}")
        return d

    def about(self) -> tuple[int, tuple[int, int], np.dtype]:
        with h5py.File(self.path, "r") as f:
            d = self._of(f)
            return len(self.index), d.shape[1:], d.dtype

    def read(self, a: int, b: int) -> np.ndarray:
        i = self.index[a:b]
        with h5py.File(self.path, "r") as f:
            d = self._of(f)
            # A run of neighbours is one slab; h5py reads a list frame by frame.
            return d[i[0] : i[-1] + 1] if i[-1] - i[0] + 1 == len(i) else d[i]


@dataclass
class H5Stack:
    """Datasets `names` of group `group`, one frame each ([1, h, w] or [h, w])."""

    path: Path
    group: str
    names: list[str]

    def _frame(self, f: h5py.File, name: str) -> np.ndarray:
        d = f[self.group].get(name)
        if not isinstance(d, h5py.Dataset):
            raise Refused(f"{self.path} has no {self.group}/{name}")
        return d[()].reshape(d.shape[-2:])

    def about(self) -> tuple[int, tuple[int, int], np.dtype]:
        with h5py.File(self.path, "r") as f:
            a = self._frame(f, self.names[0])
        return len(self.names), a.shape, a.dtype

    def read(self, a: int, b: int) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            return np.stack([self._frame(f, n) for n in self.names[a:b]])


@dataclass
class Tiffs:
    """One TIFF a frame; `swap`: its bytes are in the other order."""

    paths: list[Path]
    swap: bool = False

    def _frame(self, p: Path) -> np.ndarray:
        if not p.is_file():
            raise Refused(f"no {p}")
        a = tifffile.imread(p)
        if a.ndim != 2:
            raise Refused(f"{p} is {a.shape}, not one frame")
        return a.byteswap() if self.swap else a

    def about(self) -> tuple[int, tuple[int, int], np.dtype]:
        a = self._frame(self.paths[0])
        return len(self.paths), a.shape, a.dtype

    def read(self, a: int, b: int) -> np.ndarray:
        frames = [self._frame(p) for p in self.paths[a:b]]
        for p, f in zip(self.paths[a:b], frames):
            if f.shape != frames[0].shape:
                raise Refused(f"{p} is {f.shape}; {self.paths[a]} is {frames[0].shape}")
        return np.stack(frames)


@dataclass
class Level:
    """One frame of `value` throughout, as large as the projections."""

    value: float

    def about(self) -> tuple[int, None, np.dtype]:
        return 1, None, np.dtype("f4")


Frames = H5Frames | H5Stack | Tiffs | Level


@dataclass
class Layout:
    proj: Frames
    flat: Frames
    dark: Frames
    theta: np.ndarray | None = None  # degrees; None: the format states none
    # Where each flat was taken, as a projection index (n: after the last);
    # None: all before the scan.
    flat_at: Sequence[float] | None = None
    theta_white: np.ndarray | None = None  # degrees, when the file states them


@dataclass
class Given:
    """What the caller states about a scan beyond its path."""

    ind_tomo: list[int] | None = None
    ind_flat: list[int] | None = None
    ind_dark: list[int] | None = None
    exchange_rank: int = 0
    layer: int = 0
    data_path: str = "/entry1/tomo_entry/data"
    image_key_path: str = "/entry1/instrument/image_key/image_key"


def _frames(j: dict) -> Frames:
    match j["kind"]:
        case "h5":
            return H5Frames(Path(j["path"]), j["dataset"], np.asarray(j["index"], np.intp))
        case "h5_stack":
            return H5Stack(Path(j["path"]), j["group"], j["names"])
        case "tiffs":
            return Tiffs([Path(p) for p in j["paths"]], j["swap"])
        case _:
            return Level(j["value"])


def layout(format: str, src: Path, g: Given) -> Layout:
    """Where the scan at `src`, laid out as `format`, keeps its frames."""
    j = json.loads(_core.beamline_layout(format, src, json.dumps(asdict(g))))
    degrees = lambda v: None if v is None else np.asarray(v, "f8")  # noqa: E731
    return Layout(
        _frames(j["proj"]), _frames(j["flat"]), _frames(j["dark"]), degrees(j["theta"]), j["flat_at"], degrees(j["theta_white"])
    )


def angles(lay: Layout, n: int, first_deg: float | None, last_deg: float | None, what: str) -> np.ndarray:
    """The `n` projections' angles: the layout's own, or `first_deg` to
    `last_deg` in equal steps for a format that states none."""
    given = first_deg is not None and last_deg is not None
    if lay.theta is None:
        if not given:
            raise Refused(f"{what} states no angles: pass first_deg and last_deg, the first and last projection's")
        return np.linspace(first_deg, last_deg, n)
    if first_deg is not None or last_deg is not None:
        raise Refused(f"{what} states its own angles: first_deg and last_deg are for a format that does not")
    if len(lay.theta) != n:
        raise Refused(f"{what} has {n} projections and {len(lay.theta)} angles")
    return np.asarray(lay.theta, "f8")


def write(
    lay: Layout,
    out: Path,
    theta: np.ndarray,
    attrs: dict[str, object],
    progress: Callable[[int, int], None],
) -> tuple[int, int, int]:
    """`lay` as DXchange file `out` with `attrs` in /tomo_pal: the frames
    as they are stored, flats at their place in the scan. The shape of
    exchange/data."""
    n, hw, dtype = lay.proj.about()
    counts = {"data": n}
    with h5py.File(out, "w") as f:
        ex = f.create_group("exchange")
        for name, frames in [("data_white", lay.flat), ("data_dark", lay.dark)]:
            k, shape, kind = frames.about()
            counts[name] = k
            if isinstance(frames, Level):
                ex.create_dataset(name, data=np.full((1, *hw), frames.value, kind))
            elif shape != hw:
                raise Refused(f"{name} frames are {shape}; the projections are {hw}")
            else:
                ex.create_dataset(name, (k, *hw), kind)
        data = ex.create_dataset("data", (n, *hw), dtype)
        total, done = sum(counts.values()), 0
        for name, frames in [("data", lay.proj), ("data_white", lay.flat), ("data_dark", lay.dark)]:
            if isinstance(frames, Level):
                done += 1
                continue
            d = data if name == "data" else ex[name]
            for a in range(0, counts[name], BATCH):
                b = min(a + BATCH, counts[name])
                d[a:b] = frames.read(a, b)
                done += b - a
                progress(done, total)
        ex.create_dataset("theta", data=theta.astype("f4"))
        if lay.theta_white is not None and len(lay.theta_white) == counts["data_white"]:
            ex.create_dataset("theta_white", data=np.asarray(lay.theta_white, "f4"))
        elif lay.flat_at is not None:
            # Projection `i` is at first + i * step; `n` is one step past the last.
            step = (theta[-1] - theta[0]) / max(n - 1, 1)
            ex.create_dataset("theta_white", data=(theta[0] + step * np.asarray(lay.flat_at, "f8")).astype("f4"))
        dxchange.record(f, write=True).attrs.update(attrs)
    dxchange.conform(out)
    return (n, *hw)
