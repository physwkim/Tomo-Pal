"""Chemistry (XANES): the linear dichroism of particles whose crystallites
lie along the radius, measured and taken out of a series' frames.

The beam is polarised along the detector's columns, ê = (cos θ, sin θ) over
the volume's (x, y) at angle θ, in parallel beam as at a tilt: the axis is
across the polarisation in both. A voxel of density ρ at unit direction g from
its particle's middle and strength k of alignment adds k ρ (1/6 - (ê·g)²/2)
times the energy's coefficient to a frame's absorbance: its lines turn with θ
as no density's do, and a reconstruction reads them as a shell."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from pydantic import Field, model_validator
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.registration import phase_cross_correlation
from skimage.segmentation import watershed

from lamino_pal import Refused, _core, scans, units
from lamino_pal.artifacts import load_h5, save_h5, scratch, written
from lamino_pal.dispatch import Context, refuse_scan_file
from lamino_pal.ops.chem import FitParams, fit_holds, fits
from lamino_pal.ops.curve import WORKERS, _refuse_part, _within, _write_moved
from lamino_pal.ops.energy import _final, _stamp, stacked
from lamino_pal.ops.registry import OptOutPath, OutputParams, Result, op
from lamino_pal.ops.scan import _import_lock, _put
from lamino_pal.ops.volume import provenance, tilt_of
from lamino_pal.project import Project, ProjectFile, Scan, Tag

LEVEL = 0.2  # a particle is where the reference exceeds this fraction of its sample band's 99.9th percentile
REACH = 80  # full-resolution voxels past the group's sample band the particles are found in
SMOOTH = 1.5  # voxels: the depth below the surface is smoothed by it before its peaks are taken
APART = 5  # voxels two particles' middles lie apart at least
CORE = 2.0  # voxels from a particle's middle within which the direction is not defined: the strength rises as r²
# r/R a particle's strength is held at, linear between them and flat past the
# last; below the first it continues the line through the first two, not below 0.
NODES = np.array([0.42, 0.68, 0.9, 1.07])
EDGES = (0.3, 0.55, 0.8, 1.0, 1.15)  # r/R of the layers a strength is measured in, a node in each
EQUATOR = 0.15  # g_z² below it: the directions the dichroism raises the white line in
MID = (0.3, 0.6)  # g_z² within it: those it lowers it in; a chemical shell reads the same in both
VOXELS = (60, 120)  # a layer's voxels at least, equator and mid-latitude, for a contrast of its own
SLOPE = -0.03  # eV per unit strength: a layer's contrast falls at least so fast, or it measures nothing
RESIDUAL = 0.08  # eV: the runs' contrasts lie as near the line at least
MOST = 2.5  # the largest strength a layer is given
CLASSES = (0, 16, 24, 32, 48)  # full-resolution voxels of radius: where the classes of particle size start
BANDS = ((64, 128), (128, 256))  # full-resolution pixels: the structure sizes the coefficients are read in
SECTORS = 12  # directions of structure, over half a turn
NEAR = 60  # full-resolution pixels two energies' frames lie apart at most
EVERY = 8  # frames between those the lines are laid on their frame anew
SLAB = 16  # slices a band's voxels are worked at a time


def _members(project: Project, series: str) -> list[Scan]:
    """Series `series`' scans in energy order."""
    out = sorted((s for s in project.reload().scan if s.series == series), key=lambda s: s.energy_ev)
    if not out:
        raise Refused(f"no series {series}")
    return out


def _reference(project: Project, series: str) -> tuple[Scan, Path]:
    """Series `series`' scan at the reference energy and its final volume."""
    e = project.reload().energy
    if e is None or e.ref_ev is None:
        raise Refused("the reference energy is undecided: decide it with energy.reference")
    ref = next((s for s in _members(project, series) if s.energy_ev == e.ref_ev), None)
    if ref is None:
        raise Refused(f"series {series} does not hold the reference energy {e.ref_ev:g} eV")
    return ref, _final(project, ref.tag)


class ParticlesParams(OutputParams):
    series: Tag
    # Slices [start, stop) of the reference's final volume. Default: its
    # group's sample band and 80 full-resolution voxels each side.
    z: tuple[int, int] | None = None
    out: OptOutPath = None  # default artifacts/<series>_particles.h5


class ParticlesResult(Result):
    series: str
    reference: str  # the reference energy's scan
    volume: tuple[int, int]  # its final volume's mtime_ns and size as read
    bin: int
    z: tuple[int, int]
    floor: float  # the density a particle's voxels exceed
    particles: int
    radius_vox: tuple[float, float, float]  # 10th percentile, median, 90th


def _left(project: Project, series: str, what: str) -> Path:
    """Series `series`' file `what`, at its op's default out."""
    return project.work_dir / f"artifacts/{series}_{what}.h5"


def _particles_out(p: Any, project: Project) -> dict[str, str]:
    return {"out": _left(project, p.series, "particles").relative_to(project.work_dir).as_posix()}


def _spectrum_out(p: Any, project: Project) -> dict[str, str]:
    return {"out": _left(project, p.series, "texture_spectrum").relative_to(project.work_dir).as_posix()}


def _strengths_out(p: Any, project: Project) -> dict[str, str]:
    return {"out": _left(project, p.series, "texture_strengths").relative_to(project.work_dir).as_posix()}


def _run_path(project: Project, series: str, name: str) -> Path:
    """Where chem.texture_run leaves run `name` of series `series`."""
    return project.work_dir / f"artifacts/{series}_texture_run_{name}.h5"


def _reference_reads(p: Any, project: Project) -> list[str]:
    try:
        return [str(_reference(project, p.series)[1])]
    except Refused:
        return []  # its submit is refused


def segment(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Band `s`, zero off the object, cut into particles at the saddles of
    its depth below the surface: each voxel's particle (0: none), and each
    particle's middle (z, y, x), its deepest voxel, and radius, that depth."""
    m = s > 0
    dep = ndimage.distance_transform_edt(m).astype(np.float32)
    d = ndimage.gaussian_filter(dep, SMOOTH)
    pk = peak_local_max(d, min_distance=APART, labels=m.astype(np.int32), exclude_border=False)
    mk = np.zeros(m.shape, np.int32)
    mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    lab = watershed(-d, mk, mask=m).astype(np.int32)
    idx = np.arange(1, len(pk) + 1)
    center = np.array(ndimage.maximum_position(dep, lab, idx), np.float32).reshape(-1, 3)
    return lab, center, np.asarray(ndimage.maximum(dep, lab, idx), np.float32).reshape(-1)


def _density(volume: Path, z: tuple[int, int], floor: float) -> np.ndarray:
    """Slices `z` of `volume`, zero where not above `floor`."""
    with h5py.File(volume, "r") as h:
        s = np.asarray(h["exchange/data"][z[0] : z[1]], np.float32)
    s[s < floor] = 0
    return s


@op(
    "chem.particles",
    cost="job",
    params=ParticlesParams,
    result=ParticlesResult,
    default_out=_particles_out,
    xanes=True,
    reads=_reference_reads,
)
def particles(ctx: Context, p: ParticlesParams) -> ParticlesResult:
    """Cut the reference energy's final volume of series `series`, over
    slices `z`, into its particles: the voxels above 0.2 of the 99.9th percentile of
    its group's sample band (of `z` where it has none), parted at the saddles of their depth below the surface
    (a watershed from that depth's peaks, 5 voxels apart at least). Each
    particle's middle is its deepest voxel and its radius that depth: what
    chem.texture_run takes the direction along the radius from."""
    ref, vol = _reference(ctx.project, p.series)
    prov = provenance(vol)
    _refuse_part(str(vol), prov)
    b = prov.get("bin", ref.bin)
    with h5py.File(vol, "r") as h:
        depth = h["exchange/data"].shape[0]
    g = scans.group_of(ctx.project, ref)
    band = None  # the sample's slices [start, stop): the level is taken there
    if g is not None and g.z_band is not None:
        lo, hi = units.band_for(g.z_band, b, tilt_of(prov), depth)
        band = (lo, hi + 1)
    z = p.z
    if z is None:
        m = round(REACH / b)
        z = (0, depth) if band is None else (max(0, band[0] - m), min(depth, band[1] + m))
    if not 0 <= z[0] < z[1] <= depth:
        raise Refused(f"z: {z[0]}-{z[1]} is not slices of the volume's {depth}")
    if band is None or not z[0] <= band[0] < band[1] <= z[1]:
        band = z
    stamp = _stamp(vol)
    ctx.progress(0.0, "reading the band")
    s = _density(vol, z, 0.0)
    floor = LEVEL * float(np.percentile(s[band[0] - z[0] : band[1] - z[0]], 99.9))
    if not floor > 0:
        raise Refused(f"slices {band[0]}-{band[1]} of {vol.name} hold no object: their 99.9th percentile is {floor / LEVEL:g}")
    s[s < floor] = 0
    ctx.progress(0.2, "parting the particles")
    lab, center, radius = segment(s)
    if not len(radius):
        raise Refused(f"slices {z[0]}-{z[1]} of {vol.name} hold no particle")
    res = ParticlesResult(
        series=p.series,
        reference=ref.tag,
        volume=stamp,
        bin=b,
        z=z,
        floor=floor,
        particles=len(radius),
        radius_vox=tuple(float(x) for x in np.percentile(radius, (10, 50, 90))),
        artifacts=[p.out],
    )
    with written(p.out) as part, h5py.File(part, "w") as f:
        f.attrs["meta"] = json.dumps(res.model_dump(mode="json", exclude={"artifacts"}))
        f.create_dataset("labels", data=lab, compression="lzf", chunks=(1, *lab.shape[1:]))
        f["center"] = center
        f["radius"] = radius
    return res


@dataclass(frozen=True)
class _Parts:
    """A series' particles as chem.particles left them, and the geometry the
    reference's volume was made in."""

    meta: ParticlesResult
    volume: Path
    labels: np.ndarray  # [nb, y, x] of the band `meta.z`
    center: np.ndarray  # [P, 3] (z, y, x) in the band
    radius: np.ndarray  # [P]
    depth: int
    tilt: float | None  # None: in parallel beam
    column: float | None  # the axis' column in the series' scan files; None: the volume names none

    def density(self) -> np.ndarray:
        return _density(self.volume, self.meta.z, self.meta.floor)


def _parts(project: Project, series: str) -> _Parts:
    """Series `series`' particles at chem.particles' default out; refused
    while there are none or the reference's volume is another."""
    path = _left(project, series, "particles")
    if not path.is_file():
        raise Refused(f"series {series} has no particles: find them with chem.particles")
    ref, vol = _reference(project, series)
    with h5py.File(path, "r") as f:
        meta = ParticlesResult.model_validate_json(f.attrs["meta"])
        if meta.volume != _stamp(vol) or meta.reference != ref.tag:
            raise Refused(f"series {series}'s particles are of another reference volume: find them again")
        lab, center, radius = f["labels"][()], f["center"][()], f["radius"][()]
    prov = provenance(vol)
    with h5py.File(vol, "r") as h:
        depth = h["exchange/data"].shape[0]
    column = units.center_for_scan(ref, prov["center_px"]) if "center_px" in prov else None
    return _Parts(meta, vol, lab, center, radius, depth, tilt_of(prov), column)


def _polar(parts: _Parts, a: int, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Over slices [a, b) of the band: each voxel's particle, its distance
    from that one's middle and the offset (z, y, x) it is the length of."""
    lab = parts.labels[a:b]
    cen = np.vstack([np.zeros((1, 3), np.float32), parts.center])[lab]
    ax = np.ogrid[a:b, : lab.shape[1], : lab.shape[2]]
    g = np.stack([x.astype(np.float32) - cen[..., i] for i, x in enumerate(ax)])
    return lab, np.sqrt((g * g).sum(0)), g


def _radii(parts: _Parts) -> np.ndarray:
    """Each label's radius, a voxel at least; label 0's too."""
    return np.concatenate([[1.0], np.maximum(parts.radius, 1.0)]).astype(np.float32)


def components(s: np.ndarray, parts: _Parts, table: np.ndarray) -> np.ndarray:
    """[3, nb, y, x]: the bands A, B, D whose frames P make the texture's
    lines, P[A] - cos 2θ P[B] - sin 2θ P[D], of density `s` and strengths
    `table`, [P, 4] at NODES of each particle's r/R."""
    slope = (table[:, 1] - table[:, 0]) / (NODES[1] - NODES[0])
    inner = np.clip(table[:, 0] - slope * NODES[0], 0, None)
    nodes = np.concatenate([[0.0], NODES]).astype(np.float32)
    val = np.vstack([np.zeros((1, 5)), np.column_stack([inner, table])]).astype(np.float32)
    rad = _radii(parts)
    out = np.empty((3, *s.shape), np.float32)
    for a in range(0, s.shape[0], SLAB):
        b = min(s.shape[0], a + SLAB)
        lab, n, g = _polar(parts, a, b)
        q = n / rad[lab]
        j = np.clip(np.searchsorted(nodes, q, side="right") - 1, 0, 3)
        t = np.clip((q - nodes[j]) / (nodes[j + 1] - nodes[j]), 0, 1)
        k = val[lab, j] * (1 - t) + val[lab, j + 1] * t
        w = s[a:b] * np.clip(n / CORE, 0, 1) ** 2 * (lab > 0) * k
        g /= np.maximum(n, 1e-6)
        gx, gy = g[2], g[1]
        out[0, a:b] = w * (1 / 6 - (gx * gx + gy * gy) / 4)
        out[1, a:b] = w * (gx * gx - gy * gy) / 4
        out[2, a:b] = w * gx * gy / 2
    return out


def zones(parts: _Parts) -> np.ndarray:
    """Each voxel of the band by its layer of r/R and direction: 1 + 2 layer
    for the equator, 2 + 2 layer for mid-latitude; 0: in neither, or no layer."""
    rad = _radii(parts)
    out = np.zeros(parts.labels.shape, np.int8)
    for a in range(0, out.shape[0], SLAB):
        b = min(out.shape[0], a + SLAB)
        lab, n, g = _polar(parts, a, b)
        layer = np.digitize(n / rad[lab], EDGES)
        nz2 = (g[0] / np.maximum(n, 1e-6)) ** 2
        where = np.where(nz2 < EQUATOR, 1, np.where((nz2 >= MID[0]) & (nz2 < MID[1]), 2, 0))
        ok = (lab > 0) & (layer >= 1) & (layer <= len(NODES)) & (where > 0)
        out[a:b] = np.where(ok, (layer - 1) * 2 + where, 0)
    return out


def contrast(parts: _Parts, fit: Path, box: tuple[tuple[int, int], ...]) -> tuple[np.ndarray, np.ndarray]:
    """Per particle and layer, the white line of fit `fit` at the equator
    less that at mid-latitude, eV [P, 4], and the voxels each is the mean of,
    [P, 4, 2]. `box` is the fit's voxels in the reference's volume."""
    z0, z1 = parts.meta.z
    if not z0 <= box[0][0] < box[0][1] <= z1:
        raise Refused(f"{fit.name} holds slices {box[0][0]}-{box[0][1]}; the particles were found in {z0}-{z1}")
    sl = tuple(slice(a - o, b - o) for (a, b), o in zip(box, (z0, 0, 0)))
    code, lab = zones(parts)[sl], parts.labels[sl]
    with h5py.File(fit, "r") as h:
        wl = h["peak_energies"][()].astype(np.float64)
        ok = (h["mask"][()] > 0) & np.isfinite(wl) & (code > 0)
    n = 1 + 2 * len(NODES)
    key = lab[ok].astype(np.int64) * n + code[ok]
    size = (len(parts.radius) + 1) * n
    count = np.bincount(key, minlength=size).reshape(-1, n)[1:, 1:]
    total = np.bincount(key, wl[ok] - np.median(wl[ok]) if ok.any() else None, minlength=size).reshape(-1, n)[1:, 1:]
    mean = total / np.maximum(count, 1)
    return mean[:, 0::2] - mean[:, 1::2], np.stack([count[:, 0::2], count[:, 1::2]], -1)


class _Lines:
    """The frames of bands of a series' reference volume, as a
    reconstruction in its geometry reads them."""

    def __init__(self, parts: _Parts, rows: int, bands: np.ndarray):
        z0 = parts.meta.z[0]
        if parts.column is None:
            raise Refused(f"{parts.volume.name} names no center: its lines cannot be drawn")
        tilt = parts.tilt or 0.0  # the reprojector's parallel beam: every slice its own row
        self.rp = [_core.LaminoReprojector(b, z0, parts.depth, tilt, parts.column, rows) for b in bands]

    def frames(self, k: int, theta: np.ndarray) -> np.ndarray:
        return np.asarray(self.rp[k].project([float(t) for t in theta]))

    def texture(self, k: int, theta: np.ndarray) -> np.ndarray:
        """The lines at angles `theta` of the components at bands k, k+1, k+2."""
        t = 2 * np.deg2rad(theta)[:, None, None]
        a, b, d = (self.frames(k + i, theta) for i in range(3))
        return (a - np.cos(t) * b - np.sin(t) * d).astype(np.float32)


def _rows(path: Path) -> tuple[int, int, int]:
    with h5py.File(path, "r") as h:
        return h["exchange/data"].shape


def _shift_to(ref: np.ndarray, img: np.ndarray, near: int) -> list[float]:
    """The (rows, columns) to move `img` by onto `ref`, within `near`: the
    peak of their correlation, by a parabola through its neighbours."""
    c = np.fft.irfft2(np.fft.rfft2(ref - ref.mean()) * np.conj(np.fft.rfft2(img - img.mean())), ref.shape)
    c[near + 1 : -near] = -np.inf
    c[:, near + 1 : -near] = -np.inf
    p = np.unravel_index(c.argmax(), c.shape)
    out = []
    for ax, n in enumerate(c.shape):
        q = [list(p), list(p), list(p)]
        q[0][ax], q[2][ax] = (p[ax] - 1) % n, (p[ax] + 1) % n
        a, b, d = (c[tuple(x)] for x in q)
        bend = a - 2 * b + d
        s = p[ax] + (0.5 * (a - d) / bend if np.isfinite(bend) and bend < 0 else 0.0)
        out.append(float(s - n if s > n / 2 else s))
    return out


class SpectrumParams(OutputParams):
    series: Tag
    stride: int = Field(10, ge=1)  # every `stride`th angle is read
    out: OptOutPath = None  # default artifacts/<series>_texture_spectrum.h5


class SpectrumResult(Result):
    series: str
    energies_ev: list[float]
    coefficient: list[float]  # per energy; 0 at the lowest and the highest
    # Per band of structure size, how the unit texture's lines follow the edge
    # jump along the polarisation against across it: what the frames' is over.
    lines: list[float]
    angles: int


def _particles_reads(p: Any, project: Project) -> list[str]:
    return [str(project.work_dir / _particles_out(p, project)["out"]), *_reference_reads(p, project)]


@op(
    "chem.texture_spectrum",
    cost="job",
    params=SpectrumParams,
    result=SpectrumResult,
    gpu=True,
    default_out=_spectrum_out,
    xanes=True,
    reads=_particles_reads,
)
def spectrum(ctx: Context, p: SpectrumParams) -> SpectrumResult:
    """Read the dichroism's coefficient at each energy of series `series`
    from its frames alone. With a_E a frame's absorbance and J that at the
    highest energy less that at the lowest, a_E - a_lowest follows J by the
    spectrum, the same along every direction of structure, and by the
    coefficient times how the texture's lines follow J, which differs between
    structure along the polarisation and across it. The cos 2ψ part of the
    first over that of the second, the lines those of the series' particles
    at unit strength, fitted over the structure of 64-128 and 128-256
    full-resolution pixels and averaged over every `stride`th angle, is the
    coefficient. It is 0 at the lowest and highest energy by construction: a
    dichroism in proportion to the edge jump moves no white line. The frames
    are those at the reference's magnification (energy.apply's)."""
    members = _members(ctx.project, p.series)
    parts = _parts(ctx.project, p.series)
    paths = [scans.find(ctx.project, s.tag)[1] for s in members]
    shape = _rows(paths[0])
    theta = scans.theta_deg(paths[0])
    for s, q in zip(members, paths):
        if _rows(q) != shape or not np.array_equal(scans.theta_deg(q), theta):
            raise Refused(f"scan {s.tag}'s frames or angles are not those of {members[0].tag}")
    index = list(range(0, shape[0], p.stride))
    ctx.progress(0.0, "the unit texture's lines")
    s = parts.density()
    one = np.ones((len(parts.radius), len(NODES)))
    lines = _Lines(parts, shape[1], np.concatenate([s[None], components(s, parts, one)]))
    del s
    b = parts.meta.bin
    ky, kx = np.meshgrid(np.fft.fftfreq(shape[1]), np.fft.fftfreq(shape[2]), indexing="ij")
    kr, psi = np.hypot(ky, kx), np.mod(np.arctan2(ky, kx), np.pi)
    sel = [
        [
            (kr > b / hi) & (kr <= b / lo) & (psi >= np.pi * k / SECTORS) & (psi < np.pi * (k + 1) / SECTORS)
            for k in range(SECTORS)
        ]
        for lo, hi in BANDS
    ]
    mid = (np.arange(SECTORS) + 0.5) * np.pi / SECTORS
    cos2 = np.linalg.pinv(np.stack([np.ones(SECTORS), np.cos(2 * mid), np.sin(2 * mid)], 1))[1]
    win = np.outer(np.hanning(shape[1]), np.hanning(shape[2])).astype(np.float32)
    near = round(NEAR / b)

    def along(x: np.ndarray, fj: np.ndarray, pj: np.ndarray) -> np.ndarray:
        """Per band, the cos 2ψ part of how `x` follows J."""
        cr = (np.fft.fft2((x - x.mean()) * win) * np.conj(fj)).real
        return np.array([cos2 @ np.array([cr[m].sum() / pj[m].sum() for m in row]) for row in sel])

    frames, unit = [], []
    for n, i in enumerate(index):
        a = np.stack([np.asarray(_core.prep_frames(q, [i]))[0] for q in paths])
        for k in range(len(a) - 1):
            a[k] = ndimage.shift(a[k], _shift_to(a[-1], a[k], near), order=1, mode="nearest")
        j = a[-1] - a[0]
        fj = np.fft.fft2((j - j.mean()) * win)
        pj = np.abs(fj) ** 2
        frames.append([along(x - a[0], fj, pj) for x in a])
        at = _shift_to(j, lines.frames(0, theta[i : i + 1])[0], near)
        tex = ndimage.shift(lines.texture(1, theta[i : i + 1])[0], at, order=1, mode="nearest")
        unit.append(along(tex, fj, pj))
        ctx.progress((n + 1) / len(index), f"{n + 1}/{len(index)} angles")
    c, g = np.mean(frames, 0), np.mean(unit, 0)  # [energies, bands], [bands]
    if not np.all(np.isfinite(g)) or not (g @ g) > 0:
        raise Refused(f"series {p.series}'s texture lines follow its edge jump the same in every direction")
    m = c @ g / (g @ g)
    res = SpectrumResult(
        series=p.series,
        energies_ev=[s.energy_ev for s in members],
        coefficient=[float(x) for x in m],
        lines=[float(x) for x in g],
        angles=len(index),
        artifacts=[p.out],
    )
    save_h5(
        p.out,
        res.model_dump(mode="json", exclude={"artifacts"}),
        coefficient=m,
        frames=c,
        frames_se=np.std(frames, 0) / np.sqrt(len(index)),
        lines=g,
    )
    return res


def _coefficients(project: Project, series: str) -> dict[float, float]:
    """Each energy of series `series` to its coefficient, as
    chem.texture_spectrum left them at its default out."""
    path = _left(project, series, "texture_spectrum")
    if not path.is_file():
        raise Refused(f"series {series} has no texture spectrum: read it with chem.texture_spectrum")
    r = SpectrumResult.model_validate(load_h5(path)[0])
    return dict(zip(r.energies_ev, r.coefficient))


class RunParams(OutputParams):
    series: Tag
    new_series: Tag  # the series the corrected scans form; its scans are replaced
    name: Tag  # the run's
    strength: float | None = Field(None, ge=0)  # of every particle alike; default: chem.texture_strengths' of the series
    fit: dict[str, Any] | None = None  # chem.fit's params; default: those of the series' newest fit
    residual_limit_vox: float = Field(0.5, gt=0)  # energy.register's
    out: OptOutPath = None  # default artifacts/<series>_texture_run_<name>.h5

    @model_validator(mode="after")
    def _apart(self) -> RunParams:
        if self.new_series == self.series:
            raise ValueError("new_series is the series itself")
        return self


class RunResult(Result):
    series: str
    new_series: str
    name: str
    tags: list[str]  # the corrected scans, in energy order
    fit: str
    particles: list[int]  # per layer of r/R, those the contrast is read in
    contrast_ev: list[float | None]  # per layer, their median: equator less mid-latitude


def _run_out(p: RunParams, project: Project) -> dict[str, str]:
    return {"out": _run_path(project, p.series, p.name).relative_to(project.work_dir).as_posix()}


def _run_reads(p: RunParams, project: Project) -> list[str]:
    more = [_spectrum_out(p, project)] + ([] if p.strength is not None else [_strengths_out(p, project)])
    return [*_particles_reads(p, project), *(str(project.work_dir / o["out"]) for o in more)]


def _table(project: Project, series: str, parts: _Parts) -> np.ndarray:
    """Series `series`' strengths [P, 4] as chem.texture_strengths left them."""
    path = _left(project, series, "texture_strengths")
    if not path.is_file():
        raise Refused(f"series {series} has no strengths: pass strength, or measure them with chem.texture_strengths")
    table = load_h5(path)[1]["strengths"]
    if len(table) != len(parts.radius):
        raise Refused(f"series {series}'s strengths are of other particles: measure them again")
    return table


def _base_fit(project: Project, series: str) -> Path:
    """Series `series`' newest fit, while it is of the stack as that stands."""
    found = fits(project, series)
    if not found:
        raise Refused(f"series {series} has no fit: fit it with chem.fit")
    if not fit_holds(project, found[0]):
        raise Refused(f"series {series}'s fit {found[0].name} is of an earlier stack: fit it again")
    return found[0]


def _new_tag(new_series: str, ev: float) -> str:
    return f"{new_series}_{ev:.2f}".replace(".", "p")


def _corrected(ctx: Context, p: RunParams, parts: _Parts, table: np.ndarray, span: tuple[float, float]) -> list[str]:
    """Write series `series`' scans with the texture of strengths `table`
    out of their frames as the scans of `new_series`; their tags."""
    lo, hi = span
    members = _members(ctx.project, p.series)
    coef = _coefficients(ctx.project, p.series)
    missing = [s.tag for s in members if s.energy_ev not in coef]
    if missing:
        raise Refused(f"series {p.series}'s texture spectrum does not hold {missing}: read it again")
    new = {s.tag: _new_tag(p.new_series, s.energy_ev) for s in members}
    wd = ctx.project.work_dir
    with _import_lock(ctx, p.new_series):
        f = ctx.project.reload()
        other = [s.tag for s in f.scan if s.series == p.new_series and s.tag not in new.values()]
        if other:
            raise Refused(f"new_series: series {p.new_series} holds scans {other}, which are not this series' corrected")
        taken = [t for t in new.values() if (s := f.find_scan(t)) is not None and s.series != p.new_series]
        if taken:
            raise Refused(f"new_series: scans {taken} exist outside series {p.new_series}")
        if not p.overwrite and any(f.find_scan(t) for t in new.values()):
            raise Refused(f"new_series: series {p.new_series} exists; pass overwrite to replace it")
        s = parts.density()
        bands = np.concatenate([s[None], components(s, parts, table)])
        del s
        made: list[np.ndarray] = []  # the angles the lines on disk are of
        entries = []
        with scratch(wd / "artifacts" / f".{p.new_series}_texture_lines.h5") as tmp:
            tmp.parent.mkdir(parents=True, exist_ok=True)
            for k, scan in enumerate(members):
                path = scans.find(ctx.project, scan.tag)[1]
                n, rows, cols = _rows(path)
                theta = scans.theta_deg(path)
                at = (lo + (hi - lo) * k / len(members), lo + (hi - lo) * (k + 1) / len(members))
                if not made or not np.array_equal(made[0], theta) or made[1] != (rows, cols):
                    lines = _Lines(parts, rows, bands)
                    with h5py.File(tmp, "w") as h:
                        tex = h.create_dataset("texture", (n, rows, cols), np.float32)
                        den = h.create_dataset("density", (len(range(0, n, EVERY)), rows, cols), np.float32)
                        for a in range(0, n, 40):
                            tex[a : a + 40] = lines.texture(1, theta[a : a + 40])
                            ctx.progress(at[0], f"the texture's lines, {min(n, a + 40)}/{n} frames")
                        every = theta[::EVERY]
                        for a in range(0, len(every), 40):
                            den[a : a + 40] = lines.frames(0, every[a : a + 40])
                    del lines
                    made = [theta, (rows, cols)]
                out = wd / "h5" / f"{new[scan.tag]}_bin{scan.bin}.h5"
                refuse_scan_file(ctx.project, "new_series", out.resolve(), new[scan.tag])
                m = coef[scan.energy_ev]
                with h5py.File(tmp, "r") as h, written(out) as part, ThreadPoolExecutor(WORKERS) as pool:
                    tex, den = h["texture"], h["density"]
                    wy, wx = rows * 25 // 128, cols * 25 // 128
                    win = (slice(wy, rows - wy), slice(wx, cols - wx))

                    def move(t: np.ndarray, a: int, b: int) -> np.ndarray:
                        if not m:
                            return t
                        lines = tex[a:b]
                        shift = {}
                        for i in range(a, b, EVERY):
                            absorbance = -np.log(np.maximum(t[i - a][win], 1e-4))
                            shift[i] = phase_cross_correlation(absorbance, den[i // EVERY][win], upsample_factor=4)[0]

                        def one(i: int) -> np.ndarray:
                            at = shift[i - i % EVERY]
                            return t[i - a] * np.exp(m * ndimage.shift(lines[i - a], at, order=1, mode="nearest"))

                        return np.stack(list(pool.map(one, range(a, b))))

                    mark = {"source": scan.tag, "texture": {"series": p.series, "run": p.name, "coefficient": m}}
                    _write_moved(
                        path,
                        part,
                        move,
                        mark,
                        lambda e, n: ctx.progress(at[0] + (at[1] - at[0]) * e / n, f"{scan.tag}, {e}/{n} frames"),
                    )
                entries.append(
                    Scan(
                        tag=new[scan.tag],
                        kind=scan.kind,
                        raw=scan.raw,
                        h5=out.relative_to(wd).as_posix(),
                        bin=scan.bin,
                        group=scan.group,
                        series=p.new_series,
                        energy_ev=scan.energy_ev,
                    )
                )

        def mutate(f: ProjectFile) -> None:
            for e in entries:
                _put(f, e, True)

        ctx.project.commit(mutate)
    return [e.tag for e in entries]


@op(
    "chem.texture_run",
    cost="job",
    params=RunParams,
    result=RunResult,
    gpu=True,
    default_out=_run_out,
    xanes=True,
    reads=_run_reads,
)
def run(ctx: Context, p: RunParams) -> RunResult:
    """Take the dichroism of series `series`' particles out of its frames at
    strength `strength`, or at each particle's own as chem.texture_strengths
    left them, and fit the result: each frame's transmission is multiplied by
    exp(coefficient × lines), the coefficient its energy's by
    chem.texture_spectrum and the lines the frames of the particles' texture
    at its angle, laid on the frame every 8th frame by the phase correlation
    of its absorbance with the density's lines. The frames become series
    `new_series`, whose scans this replaces; they are reconstructed,
    registered, stacked and fitted as `fit` says, by default as `series`'
    newest fit was. `out` holds, per particle and layer of r/R (0.3-0.55,
    0.55-0.8, 0.8-1.0, 1.0-1.15), the white line at the equator (g_z² < 0.15)
    less that at mid-latitude (0.3-0.6) and the strengths applied: what
    chem.texture_strengths reads. A dichroism left in reads positive there,
    one overdone negative; a chemical shell reads 0."""
    parts = _parts(ctx.project, p.series)
    table = (
        np.full((len(parts.radius), len(NODES)), p.strength)
        if p.strength is not None
        else _table(ctx.project, p.series, parts)
    )
    fit = p.fit
    if fit is None:
        with h5py.File(_base_fit(ctx.project, p.series), "r") as h:
            fit = json.loads(h.attrs["params"])
    fit = FitParams.model_validate({**fit, "series": p.new_series, "out": None, "overwrite": True}).model_dump(mode="json")
    tags = _corrected(ctx, p, parts, table, (0.0, 0.2))
    what = f"run {p.name}"
    for k, t in enumerate(tags):
        at = (0.2 + 0.5 * k / len(tags), 0.2 + 0.5 * (k + 1) / len(tags))
        _within(ctx, "recon.run", {"tag": t, "overwrite": True}, at, what)
    reg = {"series": p.new_series, "residual_limit_vox": p.residual_limit_vox, "overwrite": True}
    _within(ctx, "energy.register", reg, (0.7, 0.8), what)
    box = _within(ctx, "energy.stack", {"series": p.new_series, "overwrite": True}, (0.8, 0.92), what).box
    made = Path(_within(ctx, "chem.fit", fit, (0.92, 1.0), what).artifacts[0])
    con, count = contrast(parts, made, box)
    own = (count >= VOXELS).all(-1)
    res = RunResult(
        series=p.series,
        new_series=p.new_series,
        name=p.name,
        tags=tags,
        fit=made.relative_to(ctx.project.work_dir).as_posix(),
        particles=[int(x) for x in own.sum(0)],
        contrast_ev=[float(np.median(con[own[:, j], j])) if own[:, j].any() else None for j in range(len(NODES))],
        artifacts=[p.out],
    )
    save_h5(p.out, res.model_dump(mode="json", exclude={"artifacts"}), strengths=table, contrast=con, count=count)
    return res


def pair(project: Project, series: str) -> tuple[str, str] | None:
    """The series chem.texture_run last corrected and the series it made,
    `series` being either; None while it is neither."""
    runs = sorted(
        (project.work_dir / "artifacts").glob("*_texture_run_*.h5"), key=lambda q: q.stat().st_mtime_ns, reverse=True
    )
    for path in runs:
        try:
            r = RunResult.model_validate(load_h5(path)[0])
        except (OSError, KeyError, ValueError):
            continue  # half written, or another's file
        if series in (r.series, r.new_series):
            return r.series, r.new_series
    return None


class StrengthsParams(OutputParams):
    series: Tag
    runs: list[Tag] = Field(min_length=1)  # chem.texture_run's names, the last the profile unmeasured particles keep
    out: OptOutPath = None  # default artifacts/<series>_texture_strengths.h5


class StrengthsResult(Result):
    series: str
    runs: list[str]
    particles: int
    own: list[int]  # per layer of r/R, the particles with a strength of their own
    strength: list[float | None]  # per layer, their median
    slope_ev: list[float | None]  # per layer, their median contrast per unit strength
    residual_ev: list[float | None]  # per layer, the median distance of their runs' contrasts from the line


def _strengths_reads(p: StrengthsParams, project: Project) -> list[str]:
    return [*_particles_reads(p, project), *(str(_run_path(project, p.series, n)) for n in p.runs)]


def null(S: np.ndarray, C: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """From strengths `S` and contrasts `C`, both [runs, P, layers]: the
    strength each layer's contrast is 0 at by the line through its runs
    (NaN: none), whether it has one, the line's slope and the runs' RMS
    distance from it. `ok` says where every run read a contrast."""
    sm, cm = S.mean(0), C.mean(0)
    slope = ((S - sm) * (C - cm)).sum(0) / np.maximum(((S - sm) ** 2).sum(0), 1e-9)
    at0 = cm - slope * sm
    res = np.sqrt(((C - at0 - slope * S) ** 2).mean(0))
    ok = ok & (slope < SLOPE) & (res < RESIDUAL)
    return np.where(ok, np.clip(-at0 / np.where(ok, slope, -1), 0, MOST), np.nan), ok, slope, res


def spread(new: np.ndarray, ok: np.ndarray, last: np.ndarray, radius: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """`new` with the layers that have no strength of their own given their
    `last` one, moved as the measured layers of the particles of their size
    class moved (the median ratio; of every class where a class measures 5
    or fewer; unmoved where none does)."""
    out = new.copy()
    cls = np.digitize(radius, starts)
    for j in range(new.shape[1]):
        ratio = np.where(ok[:, j], new[:, j] / np.maximum(last[:, j], 1e-3), np.nan)
        every = np.nanmedian(ratio) if ok[:, j].any() else 1.0
        for c in np.unique(cls):
            v = (cls == c) & ok[:, j]
            rest = (cls == c) & ~ok[:, j]
            out[rest, j] = last[rest, j] * (np.median(ratio[v]) if v.sum() > 5 else every)
    return out


@op(
    "chem.texture_strengths",
    cost="job",
    params=StrengthsParams,
    result=StrengthsResult,
    default_out=_strengths_out,
    xanes=True,
    reads=_strengths_reads,
)
def strengths(ctx: Context, p: StrengthsParams) -> StrengthsResult:
    """Each particle's strength of alignment per layer of r/R, from series
    `series`' newest fit (strength 0) and the chem.texture_run runs `runs`,
    two at least: the strength at which the layer's white line stops
    depending on the direction from the particle's middle, by the line
    through the runs' contrasts against the strengths they applied. Nothing
    is assumed of the white line along the radius. A layer has a strength of
    its own, at most 2.5, where every run read 60 voxels at the equator and
    120 at mid-latitude, the contrast falls by 0.03 eV per unit strength at
    least and the runs lie within 0.08 eV RMS of the line; the others keep
    the last run's, moved as the measured layers of the particles of their
    radius class (from 0, 16, 24, 32 and 48 full-resolution voxels) moved."""
    if len(p.runs) < 2:
        raise Refused("runs: a line and its residual take two runs besides the uncorrected fit")
    parts = _parts(ctx.project, p.series)
    n = len(parts.radius)
    base = _base_fit(ctx.project, p.series)
    ctx.progress(0.0, f"the contrast of {base.name}")
    con, count = contrast(parts, base, stacked(ctx.project, p.series)[0].box)
    S, C, ok = [np.zeros((n, len(NODES)))], [con], (count >= VOXELS).all(-1)
    for name in p.runs:
        path = _run_path(ctx.project, p.series, name)
        if not path.is_file():
            raise Refused(f"series {p.series} has no run {name}: make it with chem.texture_run")
        a = load_h5(path)[1]
        if len(a["strengths"]) != n:
            raise Refused(f"run {name} is of other particles: make it again")
        S.append(a["strengths"])
        C.append(a["contrast"])
        ok &= (a["count"] >= VOXELS).all(-1)
    new, ok, slope, res = null(np.array(S), np.array(C), ok)
    out = spread(new, ok, S[-1], parts.radius, np.array(CLASSES[1:]) / parts.meta.bin)

    def median(x: np.ndarray) -> list[float | None]:
        return [float(np.median(x[ok[:, j], j])) if ok[:, j].any() else None for j in range(len(NODES))]

    r = StrengthsResult(
        series=p.series,
        runs=p.runs,
        particles=n,
        own=[int(x) for x in ok.sum(0)],
        strength=median(new),
        slope_ev=median(slope),
        residual_ev=median(res),
        artifacts=[p.out],
    )
    save_h5(p.out, r.model_dump(mode="json", exclude={"artifacts"}), strengths=out, own=ok, slope=slope, residual=res)
    return r


class TextureParams(OutputParams):
    series: Tag
    new_series: Tag  # the corrected series
    trial_strengths: list[float] = Field([0.5, 1.0], min_length=2)  # of the runs the strengths are first measured from
    refine: int = Field(0, ge=0)  # times the strengths are measured again from every run so far, and applied
    residual_limit_vox: float = Field(0.5, gt=0)  # energy.register's


class TextureResult(Result):
    series: str
    new_series: str
    runs: list[str]  # in order; the last is what `new_series` holds
    fit: str  # of `new_series`
    before_ev: list[float | None]  # per layer, the median contrast of the series' own fit
    after_ev: list[float | None]  # and of the last run's


@op("chem.texture", cost="job", params=TextureParams, result=TextureResult, gpu=True, xanes=True)
def texture(ctx: Context, p: TextureParams) -> TextureResult:
    """Take the dichroism of radially textured particles out of series
    `series`, leaving the corrected frames as series `new_series` with its
    volumes, registration, stack and fit: chem.particles, then
    chem.texture_spectrum, a chem.texture_run at each of `trial_strengths`
    (every particle alike), chem.texture_strengths from them, and a run at
    those strengths; `refine` times more, the strengths from every run so
    far and a run at them. Each run rebuilds the whole series. `series` is
    read and left as it is: it needs its final volumes, stack and fit."""
    over = {"series": p.series, "overwrite": p.overwrite}
    n = len(p.trial_strengths) + 1 + p.refine
    step = 0.9 / n
    _base_fit(ctx.project, p.series)
    _within(ctx, "chem.particles", over, (0.0, 0.02), "the particles")
    _within(ctx, "chem.texture_spectrum", over, (0.02, 0.1), "the coefficients")
    run = {"series": p.series, "new_series": p.new_series, "residual_limit_vox": p.residual_limit_vox}
    names: list[str] = []
    last = None

    def one(name: str, more: dict[str, Any]) -> None:
        nonlocal last
        at = 0.1 + step * len(names)
        # A later run replaces what an earlier one of this job made of the new series.
        replace = {"overwrite": p.overwrite or bool(names)}
        last = _within(ctx, "chem.texture_run", run | more | replace | {"name": name}, (at, at + step), name)
        names.append(name)

    for k in p.trial_strengths:
        one(f"trial{k:g}".replace(".", "p"), {"strength": k})
    for i in range(1 + p.refine):
        measured = {"runs": list(names), "overwrite": p.overwrite or i > 0}
        _within(ctx, "chem.texture_strengths", {"series": p.series} | measured, (0.1 + step * len(names),) * 2, "strengths")
        one(f"fitted{i + 1}", {})
    parts = _parts(ctx.project, p.series)
    con, count = contrast(parts, _base_fit(ctx.project, p.series), stacked(ctx.project, p.series)[0].box)
    own = (count >= VOXELS).all(-1)
    return TextureResult(
        series=p.series,
        new_series=p.new_series,
        runs=names,
        fit=last.fit,
        before_ev=[float(np.median(con[own[:, j], j])) if own[:, j].any() else None for j in range(len(NODES))],
        after_ev=last.contrast_ev,
        artifacts=[*last.artifacts, str(ctx.project.work_dir / last.fit)],
    )
