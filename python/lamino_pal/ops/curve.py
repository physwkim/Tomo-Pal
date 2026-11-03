"""Per-frame shift curve: the frames against the reprojection of their own
volume, for motion that repeats with angle and that even/odd FRC cannot see.

Measure the curve on a scan's original frames, write the frames moved by it as
a new scan, reconstruct that at the center the measurement suggests, and measure
again on the original frames (`mcp/alignment.md`, "the shift curve"). Shifts and centers
in params, results and curves are full-resolution pixels.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from pydantic import Field
from scipy import ndimage

from lamino_pal import Refused, _core, scans, units
from lamino_pal.artifacts import load_h5, save_h5, written
from lamino_pal.dispatch import Context, refuse_scan_file
from lamino_pal.ops.align import _digest, _stem
from lamino_pal.ops.registry import InPath, OptOutPath, OutputParams, Result, op
from lamino_pal.ops.scan import _import_lock, _put, _relative
from lamino_pal.ops.volume import FocusParams, focus_by_z, provenance
from lamino_pal.project import Project, Scan, Tag

# The attribute of a scan's /lamino_pal that says its frames were already moved.
CORRECTED = "curve"
# Rows kept either side of the focus peak when no band is given.
BAND_HALF = 100
WORKERS = min(16, os.cpu_count() or 1)


def _halved(a: np.ndarray) -> np.ndarray:
    """Means of 2-pixel blocks along every axis, an odd end dropped."""
    for ax in range(a.ndim):
        n = a.shape[ax] // 2
        a = np.take(a, np.arange(2 * n), axis=ax)
        a = a.reshape(*a.shape[:ax], n, 2, *a.shape[ax + 1 :]).mean(axis=ax + 1)
    return a


def project(
    band: np.ndarray, z0: int, depth: int, theta_deg: float, tilt_deg: float, center: float, shape: tuple[int, int]
) -> np.ndarray:
    """The sum of `band`'s slices over a detector of `shape`. `band` [z, y, x]
    and `center` (a column) are at half the volume's resolution, the band's
    first slice is row `z0` of the `depth`-deep volume. The geometry is
    tomoxide's lamino as found on the 261031 scans: the wrong signs correlate
    near 0.09 against 0.72-0.83."""
    th, a = np.radians(-theta_deg), np.radians(tilt_deg)
    ny, nx = band.shape[1:]
    w0 = (shape[0] - 1) / 2
    m = np.array([[np.cos(th) / np.sin(a), -np.sin(th)], [np.sin(th) / np.sin(a), np.cos(th)]])
    out = np.zeros(shape, np.float32)
    for i, s in enumerate(band):
        z = (2 * i + z0 + 0.5 - depth / 2) / 2
        y0 = (-w0 - z * np.cos(a)) / np.sin(a)
        offset = (
            center * np.sin(th) + y0 * np.cos(th) + (ny - 1) / 2,
            -center * np.cos(th) + y0 * np.sin(th) + (nx - 1) / 2,
        )
        out += ndimage.affine_transform(s, m, offset, output_shape=shape, order=1, mode="constant")
    return out


def _bandpassed(a: np.ndarray, lp: float = 0.2, hp: float = 0.015) -> np.ndarray:
    a = a - a.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.rfftfreq(a.shape[1]), indexing="ij"))
    return np.fft.rfft2(a * w) * np.exp(-((f / lp) ** 2)) * (1 - np.exp(-((f / hp) ** 2)))


def register(ref: np.ndarray, mov: np.ndarray) -> tuple[float, float, float]:
    """The shift (rows, columns) of `mov` against `ref`, sub-pixel by a
    parabola through the correlation peak, and the normalised peak."""
    F, G = _bandpassed(ref), _bandpassed(mov)
    cc = np.fft.irfft2(G * F.conj(), s=ref.shape)
    norm = np.sqrt((np.abs(F) ** 2).sum() * (np.abs(G) ** 2).sum()) * 2 / np.prod(ref.shape)
    i = np.unravel_index(cc.argmax(), cc.shape)
    out = []
    for ax, n in enumerate(cc.shape):
        lo, hi = list(i), list(i)
        lo[ax] = (i[ax] - 1) % n
        hi[ax] = (i[ax] + 1) % n
        a, b, c = cc[tuple(lo)], cc[i], cc[tuple(hi)]
        den = a - 2 * b + c
        v = i[ax] + ((a - c) / (2 * den) if den else 0.0)
        out.append(v - n if v > n / 2 else v)
    return float(out[0]), float(out[1]), float(cc[i] / norm)


def _refuse_corrected(path: Path, tag: str) -> None:
    with h5py.File(path, "r") as f:
        if "lamino_pal" in f and CORRECTED in f["lamino_pal"].attrs:
            raise Refused(f"scan {tag} is already moved by a curve: use the scan it was made from")


class MeasureParams(OutputParams):
    tag: str  # the scan with the original frames
    volume: InPath  # a reconstruction of this scan or of one moved from it
    center_px: float | None = None  # the volume's; default: its provenance
    tilt_deg: float | None = None  # the volume's; default: its provenance
    z: tuple[int, int] | None = None  # [z0, z1) of the volume; default: its focus peak ±100
    step_deg: float = Field(0.5, gt=0)  # the spacing of the measured frames
    smooth_deg: float = Field(1.0, ge=0)  # gaussian sigma of the curve
    out: OptOutPath = None  # default artifacts/<tag>_curve_c<center>_<digest>.h5


class MeasureResult(Result):
    center_px: float
    tilt_deg: float
    z: tuple[int, int]
    n_measured: int
    cc_median: float
    mean_dy_px: float
    mean_dx_px: float
    rms_dy_px: float  # of the measurements, mean removed
    rms_dx_px: float
    next_center_px: float  # center_px + mean_dx_px


def _measure_out(p: MeasureParams, _: Project) -> dict[str, str]:
    c = "volume" if p.center_px is None else _stem(p.center_px)
    return {"out": f"artifacts/{p.tag}_curve_c{c}_{_digest(p)}.h5"}


@op("align.curve_measure", cost="job", params=MeasureParams, result=MeasureResult, default_out=_measure_out)
def curve_measure(ctx: Context, p: MeasureParams) -> MeasureResult:
    """Reproject the sample band of `volume` at the angles of scan `tag` and
    register each frame to it: the shift of every frame from where the volume
    says it should be. `next_center_px` is where the center goes for the next
    round. Read `cc_median` first (0.72-0.84 on the 261031 scan; near 0.1 the
    geometry or volume is wrong, and the curve means nothing). A shift that
    follows one turn in dx, dy can be a harmless in-plane move of the object.
    Arrays in `out`: `theta_deg`, `dy_px` and `dx_px` for every frame, mean
    removed and smoothed, and `measured` [n, 4]: angle, dy, dx, correlation."""
    scan, path = scans.find(ctx.project, p.tag)
    _refuse_corrected(path, p.tag)
    prov = provenance(p.volume)
    if prov.get("bin", scan.bin) != scan.bin:
        raise Refused(f"{p.volume} is bin {prov['bin']}; scan {p.tag} is bin {scan.bin}")
    center = p.center_px if p.center_px is not None else prov.get("center_px")
    tilt = p.tilt_deg if p.tilt_deg is not None else prov.get("tilt_deg")
    if center is None or tilt is None:
        raise Refused(f"{p.volume} has no provenance: pass center_px and tilt_deg")
    center, tilt = float(center), float(tilt)
    theta = scans.theta_deg(path)
    if (np.diff(theta) <= 0).any():
        raise Refused(f"scan {p.tag}: the angles do not increase")
    with h5py.File(p.volume, "r") as f:
        depth = f["exchange/data"].shape[0]
    if p.z is not None:
        z0, z1 = p.z
    else:
        peak = focus_by_z(ctx, FocusParams(volume=p.volume)).peak_z
        z0, z1 = max(0, peak - BAND_HALF), min(depth, peak + BAND_HALF)
    if not 0 <= z0 < z1 - 1 < depth:
        raise Refused(f"z {(z0, z1)}: not inside the volume's {depth} rows")
    ctx.progress(0.0, f"loading slices {z0}-{z1}")
    with h5py.File(p.volume, "r") as f:
        band = _halved(np.asarray(f["exchange/data"][z0:z1], np.float32)).astype(np.float32)
    band -= band.mean(axis=(1, 2), keepdims=True)
    half_center = (units.center_for_scan(scan, center) + 0.5) / 2 - 0.5
    step = float(np.median(np.diff(theta)))
    stride = max(1, round(p.step_deg / step))
    index = list(range(0, theta.size, stride))

    def one(q: tuple[int, np.ndarray]) -> tuple[float, float, float]:
        i, frame = q
        g = _halved(frame)
        return register(project(band, z0, depth, float(theta[i]), tilt, half_center, g.shape), g)

    res: list[tuple[float, float, float]] = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for s in range(0, len(index), 40):
            chunk = index[s : s + 40]
            res += pool.map(one, zip(chunk, np.asarray(_core.prep_frames(path, chunk))))
            ctx.progress(len(res) / len(index), f"{len(res)}/{len(index)} frames")
    m = np.array(res)
    m[:, :2] *= 2 * scan.bin
    th = theta[index]

    def curve(u: np.ndarray) -> np.ndarray:
        sigma = p.smooth_deg / (stride * step)
        s = ndimage.gaussian_filter1d(u, sigma, mode="nearest") if sigma else u
        return np.interp(theta, th, s - s.mean())

    mean_dx = float(m[:, 1].mean())
    r = MeasureResult(
        center_px=center,
        tilt_deg=tilt,
        z=(z0, z1),
        n_measured=len(index),
        cc_median=float(np.median(m[:, 2])),
        mean_dy_px=float(m[:, 0].mean()),
        mean_dx_px=mean_dx,
        rms_dy_px=float(m[:, 0].std()),
        rms_dx_px=float(m[:, 1].std()),
        next_center_px=center + mean_dx,
        artifacts=[p.out],
    )
    arrays = {
        "theta_deg": theta,
        "dy_px": curve(m[:, 0]),
        "dx_px": curve(m[:, 1]),
        "measured": np.column_stack([th, m]),
    }
    meta = r.model_dump(mode="json", exclude={"artifacts"}) | {"tag": p.tag}
    save_h5(p.out, meta, **arrays)
    return r.with_arrays(**arrays)


class ApplyParams(OutputParams):
    tag: str  # the scan the curve was measured on
    curve: InPath  # an `align.curve_measure` artifact
    new_tag: Tag
    roll_deg: float = 0.0  # also turn each frame about its middle, scipy.ndimage.rotate's sign
    out: OptOutPath = None  # default h5/<new_tag>_bin<bin>.h5


class ApplyResult(Result):
    tag: str
    h5: str
    shape: tuple[int, int, int]


def _apply_out(p: ApplyParams, project: Project) -> dict[str, str]:
    s = project.reload().find_scan(p.tag)
    if s is None:
        raise Refused(f"no scan {p.tag}")
    return {"out": f"h5/{p.new_tag}_bin{s.bin}.h5"}


def _moved(frame: np.ndarray, dark: np.ndarray, span: np.ndarray, dy: float, dx: float, roll: float) -> np.ndarray:
    """`frame` moved by -(dy, dx) scan pixels, in transmission, cubic."""
    t = (frame.astype(np.float32) - dark) / span
    if roll:
        t = ndimage.rotate(t, roll, reshape=False, order=3, mode="nearest")
    if dy or dx:
        t = ndimage.shift(t, (-dy, -dx), order=3, mode="nearest")
    t = t * span + dark
    if np.issubdtype(frame.dtype, np.integer):
        r = np.iinfo(frame.dtype)
        t = np.clip(np.rint(t), r.min, r.max)
    return t.astype(frame.dtype)


@op(
    "align.curve_apply",
    cost="job",
    params=ApplyParams,
    result=ApplyResult,
    default_out=_apply_out,
    writes_scan="new_tag",
)
def curve_apply(ctx: Context, p: ApplyParams) -> ApplyResult:
    """Write the frames of scan `tag` moved by `curve` as new scan `new_tag`
    in the same group, so each round interpolates the original frames once.
    The new file is as large as the scan. An existing tag other than `tag` is
    replaced only with `overwrite`. Its center is the curve's
    `next_center_px`, not necessarily the group's: pass it to the
    reconstruction."""
    if p.new_tag == p.tag:
        raise Refused(f"new_tag: scan {p.tag} keeps the original frames every round measures; name the moved ones")
    scan, path = scans.find(ctx.project, p.tag)
    _refuse_corrected(path, p.tag)
    meta, arrays = load_h5(p.curve)
    if meta.get("tag") != p.tag:
        raise Refused(f"{p.curve} was measured on scan {meta.get('tag')}, not {p.tag}")
    dy, dx = arrays["dy_px"] / scan.bin, arrays["dx_px"] / scan.bin
    out = Path(p.out)
    with _import_lock(ctx, p.new_tag):
        if ctx.project.reload().find_scan(p.new_tag) and not p.overwrite:
            raise Refused(f"scan {p.new_tag} exists; pass overwrite to replace it")
        refuse_scan_file(ctx.project, "out", out, p.new_tag)
        with written(out) as part, h5py.File(path, "r") as f, h5py.File(part, "w") as g:
            src = f["exchange/data"]
            if src.shape[0] != dy.size or not np.array_equal(f["exchange/theta"][()].astype("f8"), arrays["theta_deg"]):
                raise Refused(f"{p.curve}: its angles are not those of scan {p.tag}")
            for k, v in f.attrs.items():
                g.attrs[k] = v
            for n in f:
                if n != "exchange":
                    f.copy(n, g)
            ex = g.require_group("exchange")
            for n in f["exchange"]:
                if n != "data":
                    f.copy(f"exchange/{n}", ex)
            g.require_group("lamino_pal").attrs[CORRECTED] = json.dumps(
                {"source": p.tag, "curve": _relative(ctx, p.curve), "roll_deg": p.roll_deg}
            )
            dark = f["exchange/data_dark"][()].astype(np.float32).mean(0)
            span = np.maximum(f["exchange/data_white"][()].astype(np.float32).mean(0) - dark, 1)
            d = ex.create_dataset("data", src.shape, dtype=src.dtype)
            with ThreadPoolExecutor(WORKERS) as pool:
                for s in range(0, src.shape[0], 64):
                    e = min(s + 64, src.shape[0])
                    moved = pool.map(
                        lambda q: _moved(q[0], dark, span, q[1], q[2], p.roll_deg), zip(src[s:e], dy[s:e], dx[s:e])
                    )
                    d[s:e] = np.stack(list(moved))
                    ctx.progress(e / src.shape[0], f"{e}/{src.shape[0]} frames")
            shape = src.shape
        h5 = _relative(ctx, p.out)
        entry = Scan(tag=p.new_tag, kind=scan.kind, raw=scan.raw, h5=h5, bin=scan.bin, group=scan.group)
        ctx.project.commit(lambda f: _put(f, entry, p.overwrite))
    return ApplyResult(tag=p.new_tag, h5=h5, shape=shape, artifacts=[p.out])
