"""Other beamlines' scans, read into the DXchange file the program works on.

Each format is one of dxchange's `exchange.py` readers
(data-exchange/dxchange 93c0f11): the file names, HDF5 paths and log entries
are that reader's. What differs is said where it does: frames are copied a
batch at a time, angles are degrees, a format that states no angles needs
them given, and flats taken along the scan keep their place in it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import Callable, Sequence

import h5py
import numpy as np
import tifffile

from lamino_pal import Refused, dxchange

BATCH = 32


@dataclass
class H5Frames:
    """Frames `index` (increasing; None: all) of 3-D dataset `name`."""

    path: Path
    name: str
    index: np.ndarray | None = None

    def _of(self, f: h5py.File) -> h5py.Dataset:
        d = f.get(self.name)
        if not isinstance(d, h5py.Dataset) or d.ndim != 3:
            raise Refused(f"{self.path} has no 3-D {self.name}")
        return d

    def about(self) -> tuple[int, tuple[int, int], np.dtype]:
        with h5py.File(self.path, "r") as f:
            d = self._of(f)
            return (d.shape[0] if self.index is None else len(self.index)), d.shape[1:], d.dtype

    def read(self, a: int, b: int) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            d = self._of(f)
            return d[a:b] if self.index is None else d[self.index[a:b]]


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


def _stack(first: Path, ind: Sequence[int] | None) -> Tiffs:
    """The TIFFs named as `first` with its trailing number replaced by each
    of `ind`, zero-padded to that number's width; None: every one there."""
    digits = len(re.search(r"\d*$", first.stem).group())
    body = first.stem[: len(first.stem) - digits]
    if ind is None:
        name = re.compile(re.escape(body) + r"(\d+)" + re.escape(first.suffix))
        found = [name.fullmatch(p.name) for p in first.parent.iterdir()] if first.parent.is_dir() else []
        ind = sorted(int(m.group(1)) for m in found if m)
        if not ind:
            raise Refused(f"no {body}{'N' * max(digits, 1)}{first.suffix} in {first.parent}")
    return Tiffs([first.with_name(f"{body}{str(i).zfill(digits)}{first.suffix}") for i in ind])


def _prefixed(prefix: Path, tail: str) -> Path:
    return prefix.with_name(prefix.name + tail)


def _scalar(f: h5py.File, name: str) -> float | None:
    return float(np.ravel(f[name][()])[0]) if name in f else None


def aps_tomoscan(src: Path, g: Given) -> Layout:
    """APS tomoscan HDF5 (2-BM, 13-BM, 32-ID, SESAME BEATS): /exchange, or
    /exchange<rank> of an intermediate result."""
    ex = f"exchange{g.exchange_rank}" if g.exchange_rank > 0 else "exchange"
    acq = "/process/acquisition"
    with h5py.File(src, "r") as f:
        def frames(name: str, level: str) -> Frames | None:
            d = f.get(f"{ex}/{name}")
            if d is not None and not (d.shape[0] == 1 and d[0].max() == 0):
                return H5Frames(src, f"{ex}/{name}")
            v = _scalar(f, level)
            return None if v is None else Level(v)

        flat = frames("data_white", f"{acq}/flat_fields/flat_field_value")
        if flat is None:
            raise Refused(f"{src} has no flat field: neither {ex}/data_white nor flat_field_value")
        dark = frames("data_dark", f"{acq}/dark_fields/dark_field_value") or Level(0.0)
        theta = white = None
        if f"{ex}/theta" in f:
            theta = f[f"{ex}/theta"][()]
        elif f"{acq}/rotation/rotation_start" in f:
            rot = f"{acq}/rotation"
            n = int(_scalar(f, f"{rot}/num_angles"))
            theta = _scalar(f, f"{rot}/rotation_start") + _scalar(f, f"{rot}/rotation_step") * np.arange(n)
        if f"{ex}/theta_white" in f and isinstance(flat, H5Frames):
            white = f[f"{ex}/theta_white"][()]
    return Layout(H5Frames(src, f"{ex}/data"), flat, dark, theta, theta_white=white)


def aps_7bm(src: Path, g: Given) -> Layout:
    """APS 7-BM HDF5: /exchange/data and theta alone, already normalised."""
    with h5py.File(src, "r") as f:
        theta = f["exchange/theta"][()] if "exchange/theta" in f else None
    return Layout(H5Frames(src, "exchange/data"), Level(1.0), Level(0.0), theta)


def nexus(src: Path, g: Given) -> Layout:
    """NeXus tomo HDF5 (NXtomo, as Diamond writes): one stack whose
    `image_key` says projection (0), flat (1) or dark (2) of each frame."""
    with h5py.File(src, "r") as f:
        if g.image_key_path not in f or f"{g.data_path}/rotation_angle" not in f:
            raise Refused(f"{src} has no {g.image_key_path} and {g.data_path}/rotation_angle")
        key = f[g.image_key_path][()].astype(int)
        angle = f[f"{g.data_path}/rotation_angle"][()]
    proj, flat, dark = (np.flatnonzero(key == k) for k in (0, 1, 2))
    if not len(proj) or not len(flat):
        raise Refused(f"{src}: image_key names {len(proj)} projections and {len(flat)} flats")
    data = f"{g.data_path}/data"
    return Layout(
        H5Frames(src, data, proj),
        H5Frames(src, data, flat),
        H5Frames(src, data, dark) if len(dark) else Level(0.0),
        angle[proj],
        flat_at=np.searchsorted(proj, flat),
    )


def nsls2_fxi18(src: Path, g: Given) -> Layout:
    """NSLS-II FXI (18-ID) HDF5: img_tomo, img_bkg, img_dark, angle."""
    with h5py.File(src, "r") as f:
        theta = f["angle"][()] if "angle" in f else None
    return Layout(H5Frames(src, "img_tomo"), H5Frames(src, "img_bkg"), H5Frames(src, "img_dark"), theta)


def lnls_imx(src: Path, g: Given) -> Layout:
    """LNLS IMX: a folder with tomo.h5, tomo_flat_before.h5, tomo_dark_before.h5."""
    return Layout(
        H5Frames(src / "tomo.h5", "images"),
        H5Frames(src / "tomo_flat_before.h5", "flats"),
        H5Frames(src / "tomo_dark_before.h5", "darks"),
    )


def _als_group(f: h5py.File) -> h5py.Group:
    """The group of an ALS 8.3.2 file whose datasets are its frames."""
    node = f
    while True:
        keys = list(node.keys())
        if not keys or not isinstance(node[keys[0]], h5py.Group):
            raise Refused(f"{f.filename} has no group of frame datasets")
        node = node[keys[0]]
        if isinstance(node[list(node.keys())[0]], h5py.Dataset):
            return node


def _als_flats(nproj: int, cycle_: int) -> list[int] | None:
    """The projections ALS 8.3.2 took flats at; None: once, unplaced."""
    if cycle_ < 0:
        return None
    if cycle_ == 0:
        return [0, nproj - 1]
    at = list(range(0, nproj, cycle_))
    return at if at[-1] == nproj - 1 else at + [nproj - 1]


def als_832h5(src: Path, g: Given) -> Layout:
    """ALS 8.3.2 HDF5: a group of one dataset a frame, with the counts in
    its attributes; flats are numbered by the projection they were taken at."""
    with h5py.File(src, "r") as f:
        grp = _als_group(f)
        name, keys, attrs = grp.name.split("/")[-1], list(grp.keys()), grp.attrs
        if "nangles" not in attrs or "i0cycle" not in attrs:
            raise Refused(f"{src}: {grp.name} has no nangles and i0cycle")
        nproj, at = int(attrs["nangles"]), _als_flats(int(attrs["nangles"]), int(attrs["i0cycle"]))
        bak = sum(f"{name}bak_" in k for k in keys)
        nflat = int(attrs["num_bright_field"]) if "num_bright_field" in attrs else bak // len(at or [0])
        ndark = int(attrs["num_dark_fields"]) if "num_dark_fields" in attrs else sum(f"{name}drk_" in k for k in keys)
        group = grp.name
    ind = list(range(nproj)) if g.ind_tomo is None else g.ind_tomo
    if at is None:
        flats, flat_at = [f"{name}bak_{k:04}.tif" for k in range(nflat)], None
    else:
        flats = [f"{name}bak_{k:04}_{a:04}.tif" for a in at for k in range(nflat)]
        flat_at = [a for a in at for _ in range(nflat)]
    return Layout(
        H5Stack(src, group, [f"{name}_0000_{i:04}.tif" for i in ind]),
        H5Stack(src, group, flats),
        H5Stack(src, group, [f"{name}drk_{k:04}_{nproj - 1:04}.tif" for k in range(ndark)]),
        flat_at=flat_at,
    )


def als_832(src: Path, g: Given) -> Layout:
    """ALS 8.3.2 TIFFs: `src` is the scan's name without index or extension,
    beside its `.sct` log."""
    log = _prefixed(src, ".sct")
    if not log.is_file():
        raise Refused(f"no {log}")
    n: dict[str, int] = {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        # The 0 of `i0cycle` is the line's first number.
        for word, which in [("-nangles", 0), ("-num_bright_field", 0), ("-i0cycle", 1), ("-num_dark_fields", 0)]:
            if word in line:
                n[word] = int(re.findall(r"\d+", line)[which])
    if len(n) < 4:
        raise Refused(f"{log} does not state -nangles, -num_bright_field, -i0cycle and -num_dark_fields")
    nproj, every = n["-nangles"], n["-i0cycle"]
    if every > 0:
        at = list(range(0, nproj, every))
        flats, flat_at = [f"bak_0000_{a:04}.tif" for a in at], at
    else:
        at = [0, nproj - 1]
        flats = [f"bak_{k:04}_{a:04}.tif" for k in range(n["-num_bright_field"]) for a in at]
        flat_at = at * n["-num_bright_field"]
    ind = list(range(nproj)) if g.ind_tomo is None else g.ind_tomo
    return Layout(
        Tiffs([_prefixed(src, f"_0000_{i:04}.tif") for i in ind]),
        Tiffs([_prefixed(src, t) for t in flats]),
        Tiffs([_prefixed(src, f"drk_{k:04}_{nproj - 1:04}.tif") for k in range(n["-num_dark_fields"])]),
        flat_at=flat_at,
    )


def aps_1id(src: Path, g: Given) -> Layout:
    """APS 1-ID TIFFs: `src` is the image prefix, beside its
    `TomoStillScan.dat`, which numbers the frames of layer `layer`. Only the
    flats before the scan are read."""
    log = _prefixed(src, "TomoStillScan.dat")
    if not log.is_file():
        raise Refused(f"no {log}")
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    heads = [i for i, ln in enumerate(lines) if "Beginning of tomography" in ln] + [len(lines)]
    layers = {
        k: lines[a:b]
        for k, (a, b) in enumerate(zip(heads, heads[1:]))
        if any("End of the full scan" in ln for ln in lines[a:b])
    }
    if g.layer not in layers:
        raise Refused(f"{log} has no complete layer {g.layer}: its layers are {sorted(layers)}")
    kinds = cycle(["pre_white", "still", "post_white", "post_dark"])
    seq: dict[str | None, list[int]] = {}
    kind, col = None, None
    for ln in layers[g.layer]:
        if "num    nSeq" in ln:
            col = re.split("  +", ln.strip()).index("nSeq")
        elif col is not None and ln.strip():
            seq.setdefault(kind, []).append(int(re.split("  +", ln.strip())[col]))
        elif col is not None:
            col = None
        elif ln.split(":")[0].lower() == "new omega position":
            kind = next(kinds)
    for k in ("still", "pre_white", "post_dark"):
        if k not in seq:
            raise Refused(f"{log}: layer {g.layer} has no {k} frames")
    first = _prefixed(src, "000001.tif")
    return Layout(
        _stack(first, seq["still"] if g.ind_tomo is None else g.ind_tomo),
        _stack(first, seq["pre_white"]),
        _stack(first, seq["post_dark"]),
    )


def sls_tomcat(src: Path, g: Given) -> Layout:
    """SLS TOMCAT TIFFs: `src` is the scan's name without index or
    extension, beside its `.log`: darks, then flats, then projections, in
    one numbering from 1."""
    log = _prefixed(src, ".log")
    if not log.is_file():
        raise Refused(f"no {log}")
    n: dict[str, int] = {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        w = line.split()
        if len(w) > 4 and w[0] == "Number" and w[2] in ("projections", "flats", "darks"):
            n[w[2]] = int(w[4])
    if len(n) < 3:
        raise Refused(f"{log} does not state the number of projections, flats and darks")
    first = _prefixed(src, "0001.tif")
    flat0 = 1 + n["darks"]
    proj0 = flat0 + n["flats"]
    return Layout(
        _stack(first, list(range(proj0, proj0 + n["projections"])) if g.ind_tomo is None else g.ind_tomo),
        _stack(first, list(range(flat0, proj0))),
        _stack(first, list(range(1, flat0))),
    )


def _folder(proj: str, flat: str, dark: str | None, swap: bool = False) -> Callable[[Path, Given], Layout]:
    """A folder of TIFF sequences named as `proj`, `flat` and `dark` (None:
    no darks; a name without a number: that one file)."""

    def read(src: Path, g: Given) -> Layout:
        def seq(name: str, ind: Sequence[int] | None) -> Tiffs:
            t = _stack(src / name, ind) if re.search(r"\d$", Path(name).stem) else Tiffs([src / name])
            t.swap = swap
            return t

        return Layout(seq(proj, g.ind_tomo), seq(flat, g.ind_flat), seq(dark, g.ind_dark) if dark else Level(0.0))

    return read


def diamond_l12(src: Path, g: Given) -> Layout:
    """Diamond I12 (JEEP) TIFFs: im_NNNNNN.tif and the one flat_000000.tif."""
    return Layout(_stack(src / "im_001000.tif", g.ind_tomo), Tiffs([src / "flat_000000.tif"]), Level(0.0))


FORMATS: dict[str, Callable[[Path, Given], Layout]] = {
    "als_832": als_832,
    "als_832h5": als_832h5,
    "anka_topotomo": _folder("radios/image_00000.tif", "flats/image_00000.tif", "darks/image_00000.tif"),
    "aps_1id": aps_1id,
    "aps_2bm": aps_tomoscan,
    "aps_5bm": _folder("sdat0000.xmt", "snor0000.xmt", "sdarkfile.xmt", swap=True),
    "aps_7bm": aps_7bm,
    "aps_13bm": aps_tomoscan,
    "aps_32id": aps_tomoscan,
    "aps_tomoscan_hdf5": aps_tomoscan,
    "aus_microct": _folder("SAMPLE_T_0000.tif", "BG__BEFORE_00.tif", "DF__BEFORE_00.tif"),
    "diamond_l12": diamond_l12,
    "elettra_syrmep": _folder("tomo_0001.tif", "flat_1.tif", "dark_1.tif"),
    "lnls_imx": lnls_imx,
    "nexus": nexus,
    "nsls2_fxi18_h5": nsls2_fxi18,
    "petraIII_p05": _folder(
        "scan_0002/ccd/pco01/ccd_0000.tif", "scan_0001/ccd/pco01/ccd_0000.tif", "scan_0000/ccd/pco01/ccd_0000.tif"
    ),
    "sesame_beats": aps_tomoscan,
    "sls_tomcat": sls_tomcat,
}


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
    """`lay` as DXchange file `out` with `attrs` in /lamino_pal: the frames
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
        f.create_group("lamino_pal").attrs.update(attrs)
    dxchange.conform(out)
    return (n, *hw)
