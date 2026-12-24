"""Chemistry (XANES): the linear dichroism of particles whose crystallites
lie along the radius, its spectrum measured in a series' frames and taken out
of each voxel's by chem.fit.

The beam is polarised along the detector's columns, ê = (cos θ, sin θ) over
the volume's (x, y) at angle θ, in parallel beam as at a tilt: the axis is
across the polarisation in both. A voxel of density ρ at unit direction g from
its particle's middle and strength k of alignment adds k ρ (1/6 - (ê·g)²/2)
times the energy's coefficient to a frame's absorbance: its lines turn with θ
as no density's do, and a reconstruction reads them as a shell."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from pydantic import Field
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from tomo_pal import Exists, Refused, _core, scans, units
from tomo_pal.artifacts import save_h5, written
from tomo_pal.dispatch import Context, validate
from tomo_pal.ops.chem import Box, FitParams, _fit_reads, fit_holds, fit_params, fit_path, fits, spectrum_path
from tomo_pal.ops.curve import _refuse_part, _within
from tomo_pal.ops.energy import _stamp, off_reference, stacked
from tomo_pal.ops.registry import REGISTRY, OptInPath, OutputParams, Result, ZRange, op
from tomo_pal.ops.volume import provenance, seen, tilt_of
from tomo_pal.project import Project, Scan, Tag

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
BANDS = ((64, 128), (128, 256))  # full-resolution pixels: the structure sizes the coefficients are read in
SECTORS = 12  # directions of structure, over half a turn
NEAR = 60  # full-resolution pixels two energies' frames lie apart at most
PAD = 3  # voxels a grain's box is wider than the grain, each side
SLAB = 16  # slices a band's voxels are worked at a time


def _members(project: Project, series: str) -> list[Scan]:
    """Series `series`' scans in energy order."""
    out = sorted((s for s in project.reload().scan if s.series == series), key=lambda s: s.energy_ev)
    if not out:
        raise Refused(f"no series {series}")
    return out


def _reference(project: Project, series: str, volume: str | None = None) -> tuple[Scan, Path]:
    """Series `series`' scan at the reference energy and its final volume,
    `volume` (`scans.submitted_final`)."""
    e = project.reload().energy
    if e is None or e.ref_ev is None:
        raise Refused("the reference energy is undecided: decide it with energy.reference")
    ref = next((s for s in _members(project, series) if s.energy_ev == e.ref_ev), None)
    if ref is None:
        raise Refused(f"series {series} does not hold the reference energy {e.ref_ev:g} eV")
    return ref, scans.submitted_final(project, ref, volume)


class ParticlesParams(OutputParams):
    series: Tag
    volume: OptInPath = None  # the reference energy's final volume; default: the one recorded at the submit
    # Slices [start, stop) of the reference's final volume. Default: its
    # group's sample band and 80 full-resolution voxels each side.
    z: ZRange | None = None


class ParticlesResult(Result):
    series: str
    reference: str  # the reference energy's scan
    volume: tuple[int, int]  # its final volume's mtime_ns and size as read
    bin: int
    z: tuple[int, int]
    floor: float  # the density a particle's voxels exceed
    particles: int
    radius_vox: tuple[float, float, float]  # 10th percentile, median, 90th


def particles_path(project: Project, series: str) -> Path:
    """Where chem.particles leaves series `series`' particles: their one
    place, where the ops after it read them."""
    return project.work_dir / f"artifacts/{series}_particles.h5"


def _series_scans(p: Any, project: Project) -> list[str]:
    """The series' scans `scans` (`_as_bound`): their frames are read."""
    return _as_bound(p, project).scans or []


def _as_bound(p: Any, project: Project) -> Any:
    """`p` as its bind fills it in: where no bind did, params a job of an
    earlier version recorded, with the volume, series scans and base fit
    the project records now; None where it records none."""
    now: dict[str, Any] = {}
    if p.volume is None:
        try:
            now["volume"] = str(_reference(project, p.series)[1])
        except Refused:
            pass  # its submit is refused
    if "scans" in type(p).model_fields and p.scans is None:
        now["scans"] = [s.tag for s in project.reload().scan if s.series == p.series]
    if "base" in type(p).model_fields:
        base = p.base or next((str(q.resolve()) for q in fits(project, p.series, dichroism=False, box=None, corrected=False)), None)
        if base is not None:
            now["base"] = base
            if p.fit is None:
                now["fit"] = _asked(project.work_dir / base)
    return p.model_copy(update=now)


def _reference_reads(p: Any, project: Project) -> list[str]:
    """The reference's final volume `volume` (`_as_bound`)."""
    volume = _as_bound(p, project).volume
    return [] if volume is None else [volume]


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


def whole(lab: np.ndarray, center: np.ndarray, radius: np.ndarray, within: np.ndarray):
    """`segment`'s particles less those with a voxel off `within`, numbered anew."""
    keep = np.ones(len(radius) + 1, bool)
    keep[np.unique(lab[~within])] = False
    keep[0] = False
    new = np.where(keep, np.cumsum(keep), 0).astype(np.int32)
    return new[lab], center[keep[1:]], radius[keep[1:]]


def _density(volume: Path, z: tuple[int, int], floor: float) -> np.ndarray:
    """Slices `z` of `volume`, zero where not above `floor`."""
    with h5py.File(volume, "r") as h:
        s = np.asarray(h["exchange/data"][z[0] : z[1]], np.float32)
    s[s < floor] = 0
    return s


def _cut(project: Project, p: ParticlesParams) -> tuple[Scan, Path, int, tuple[int, int] | None, tuple[int, int]]:
    """Series `series`' reference scan, its final volume and that one's bin,
    its group's sample band there (slices [start, stop); None with none) and
    the slices chem.particles cuts: `z`, refused outside the volume."""
    ref, vol = _reference(project, p.series, p.volume)
    prov = provenance(vol)
    _refuse_part(str(vol), prov)
    b = prov.get("bin", ref.bin)
    with h5py.File(vol, "r") as h:
        depth = h["exchange/data"].shape[0]
    g = scans.group_of(project, ref)
    band = None
    if g is not None and g.z_band is not None:
        lo, hi = units.band_for(g.z_band, b, tilt_of(prov), depth)
        band = (lo, hi + 1)
    z = p.z
    if z is None:
        m = round(REACH / b)
        z = (0, depth) if band is None else (max(0, band[0] - m), min(depth, band[1] + m))
    if not 0 <= z[0] < z[1] <= depth:
        raise Refused(f"z: {z[0]}-{z[1]} is not slices of the volume's {depth}")
    return ref, vol, b, band, z


def _bind_particles(p: ParticlesParams, project: Project) -> ParticlesParams:
    _, vol, _, _, z = _cut(project, p)
    return p.model_copy(update={"z": z, "volume": str(vol)})


@op(
    "chem.particles",
    cost="job",
    params=ParticlesParams,
    result=ParticlesResult,
    also_writes=lambda p, project: ([], [particles_path(project, p.series)]),
    bind=_bind_particles,
    xanes=True,
    reads=_reference_reads,
    scans=(),
)
def particles(ctx: Context, p: ParticlesParams) -> ParticlesResult:
    """Cut the reference energy's final volume of series `series`, over
    slices `z`, into its particles: the voxels above 0.2 of the 99.9th percentile of
    its group's sample band (of `z` where it has none), parted at the saddles of their depth below the surface
    (a watershed from that depth's peaks, 5 voxels apart at least). Each
    particle's middle is its deepest voxel and its radius that depth: what
    chem.texture_spectrum takes the direction along the radius from. Kept are
    the particles whole within what every projection saw (volume.valid_fov)."""
    ref, vol, b, band, z = _cut(ctx.project, p)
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
    lab, center, radius = whole(*segment(s), seen(ctx.project, vol, [z, *((0, n) for n in s.shape[1:])]))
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
        artifacts=[str(particles_path(ctx.project, p.series))],
    )
    with written(res.artifacts[0]) as part, h5py.File(part, "w") as f:
        f.attrs["meta"] = json.dumps(res.model_dump(mode="json", exclude={"artifacts"}))
        f.create_dataset("labels", data=lab, compression="lzf", chunks=(1, *lab.shape[1:]))
        f["center"] = center
        f["radius"] = radius
        # Each particle's box of the volume's voxels and its voxels: what `grains` reads without the labels.
        found = ndimage.find_objects(lab)
        f["box"] = np.array([[(s.start + o, s.stop + o) for s, o in zip(b, (z[0], 0, 0))] for b in found], np.int32)
        f["voxels"] = np.bincount(lab.ravel(), minlength=len(radius) + 1)[1:]
    return res


def _found(project: Project, series: str, volume: str | None = None) -> tuple[Path, Scan, Path] | None:
    """Series `series`' particles file, its reference scan and that one's
    final volume, `volume` (`_reference`); None while there are no particles
    of that volume as it stands. Refused where the file is another op's:
    particles.table's default out had this name."""
    path = particles_path(project, series)
    ref, vol = _reference(project, series, volume)
    if not path.is_file():
        return None
    with h5py.File(path, "r") as f:
        held = json.loads(f.attrs.get("meta", "{}"))
        if not {"reference", "volume", "floor"} <= held.keys() or "center" not in f:
            raise Refused(f"{path.name} is not chem.particles' file: move it away, then find the particles")
        meta = ParticlesResult.model_validate(held)
    return (path, ref, vol) if meta.volume == _stamp(vol) and meta.reference == ref.tag else None


def grains(project: Project, series: str, count: int = 12) -> list[tuple[Box, int, float]] | None:
    """Series `series`' largest particles whole within its stack, `count` at
    most and the largest first: each one's box of the stack's voxels, PAD
    wider each side, its voxels and its radius. None while chem.particles has
    not found the particles of the reference's volume as it stands."""
    s, _ = stacked(project, series)
    at = _found(project, series)
    if at is None:
        return None
    with h5py.File(at[0], "r") as f:
        if "box" not in f:
            return None
        box, voxels, radius = f["box"][()], f["voxels"][()], f["radius"][()]
    out = []
    for i in np.argsort(-voxels, kind="stable"):
        if len(out) == count:
            break
        ends = [(int(a) - o, int(b) - o, n - o) for (a, b), (o, n) in zip(box[i], s.box)]
        if all(a >= 0 and b <= n for a, b, n in ends):
            out.append((tuple((max(0, a - PAD), min(n, b + PAD)) for a, b, n in ends), int(voxels[i]), float(radius[i])))
    return out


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


def _parts(project: Project, series: str, volume: str | None = None) -> _Parts:
    """Series `series`' particles at chem.particles' default out; refused
    while there are none or the reference's volume, `volume` (`_reference`),
    is another."""
    path = particles_path(project, series)
    if not path.is_file():
        raise Refused(f"series {series} has no particles: find them with chem.particles")
    at = _found(project, series, volume)
    if at is None:
        raise Refused(f"series {series}'s particles are of another reference volume: find them again")
    _, ref, vol = at
    with h5py.File(path, "r") as f:
        meta = ParticlesResult.model_validate_json(f.attrs["meta"])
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
        self.rp = [_core.LaminoReprojector(b, z0, parts.depth, parts.tilt, parts.column, rows) for b in bands]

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
    volume: OptInPath = None  # the reference energy's final volume; default: the one recorded at the submit
    scans: list[str] | None = None  # the series' scans, whose frames it reads; default: those it holds at the submit
    stride: int = Field(10, ge=1)  # every `stride`th angle is read


class SpectrumResult(Result):
    series: str
    energies_ev: list[float]
    coefficient: list[float]  # per energy; 0 at the lowest and the highest
    # Per band of structure size, how the unit texture's lines follow the edge
    # jump along the polarisation against across it: what the frames' is over.
    lines: list[float]
    angles: int


def _particles_reads(p: Any, project: Project) -> list[str]:
    return [str(particles_path(project, p.series)), *_reference_reads(p, project)]


def _frames(
    project: Project, series: str, tags: list[str] | None
) -> tuple[list[Scan], list[Path], tuple[int, int, int], np.ndarray]:
    """Series `series`' scans in energy order, their files, and the frames'
    shape and angles they share; refused while the series holds others than
    `tags`, one is not at the reference's magnification or its frames or
    angles differ: at chem.texture_spectrum's submit and again at its run.
    Its particles are not asked for here: chem.texture submits it before
    they are made."""
    members = _members(project, series)
    if tags is not None and set(tags) != {s.tag for s in members}:
        now = ", ".join(s.tag for s in members)
        raise Refused(f"series {series} holds {now} now, not the scans submitted: submit it again")
    off = off_reference(project, series)
    if off:
        raise Refused(
            f"{', '.join(off)} of series {series} are not at the reference's magnification:"
            " write their frames at it with energy.apply"
        )
    paths = [scans.find(project, s.tag)[1] for s in members]
    shape = _rows(paths[0])
    theta = scans.theta_deg(paths[0])
    for s, q in zip(members, paths):
        if _rows(q) != shape or not np.array_equal(scans.theta_deg(q), theta):
            raise Refused(f"scan {s.tag}'s frames or angles are not those of {members[0].tag}")
    return members, paths, shape, theta


def _bind_spectrum(p: SpectrumParams, project: Project) -> SpectrumParams:
    members = _frames(project, p.series, p.scans)[0]
    vol = str(_reference(project, p.series, p.volume)[1])
    return p.model_copy(update={"volume": vol, "scans": [s.tag for s in members]})


@op(
    "chem.texture_spectrum",
    cost="job",
    params=SpectrumParams,
    result=SpectrumResult,
    gpu=True,
    also_writes=lambda p, project: ([], [spectrum_path(project, p.series)]),
    bind=_bind_spectrum,
    xanes=True,
    reads=_particles_reads,
    scans=_series_scans,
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
    are those at the reference's magnification (energy.apply's): with the
    magnification stated, refused while a scan's are not."""
    members, paths, shape, theta = _frames(ctx.project, p.series, p.scans)
    parts = _parts(ctx.project, p.series, p.volume)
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
    if not all(m.any() for row in sel for m in row):
        raise Refused(
            f"scan {members[0].tag}'s frames of {shape[1]}x{shape[2]} are too small for structure of"
            f" {BANDS[-1][1]} pixels in every direction"
        )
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
        artifacts=[str(spectrum_path(ctx.project, p.series))],
    )
    save_h5(
        res.artifacts[0],
        res.model_dump(mode="json", exclude={"artifacts"}),
        coefficient=m,
        frames=c,
        frames_se=np.std(frames, 0) / np.sqrt(len(index)),
        lines=g,
    )
    return res


def _base_fit(project: Project, series: str, at: Path | None = None) -> Path:
    """Series `series`' fit of its whole stack with its dichroism left in,
    `at` or else its newest, while it is of the stack as that stands."""
    found = fits(project, series, dichroism=False, box=None, corrected=False)
    if not found:
        if fits(project, series, dichroism=False, box=None, corrected=True):
            raise Refused(
                f"series {series} has fits of chem.correct's stack only: "
                "the texture builds on one of energy.stack's, chem.fit with corrected false"
            )
        raise Refused(f"series {series} has no fit: fit it with chem.fit")
    base = found[0] if at is None else next((q for q in found if q.resolve() == at.resolve()), None)
    if base is None:
        raise Refused(f"base: {at} is no fit of series {series}'s whole stack with the dichroism left in")
    if not fit_holds(project, base):
        raise Refused(f"series {series}'s fit {base.name} is of an earlier stack: fit it again")
    return base


class TextureParams(OutputParams):
    series: Tag
    volume: OptInPath = None  # the reference energy's final volume; default: the one recorded at the submit
    scans: list[str] | None = None  # the series' scans, whose frames it reads; default: those it holds at the submit
    base: OptInPath = None  # the fit it starts from, of the whole stack with the dichroism left in; default: the newest
    fit: dict[str, Any] | None = None  # chem.fit's params; default: those of `base`


class TextureResult(Result):
    series: str
    fit: str  # with the dichroism out
    particles: list[int]  # per layer of r/R, those the contrast is read in
    before_ev: list[float | None]  # per layer, the median contrast of the series' own fit
    after_ev: list[float | None]  # and of the fit with the dichroism out


def _bind_texture(p: TextureParams, project: Project) -> TextureParams:
    """Refused as its chem.particles and chem.texture_spectrum are: a file
    of theirs that exists is replaced only with `overwrite`. Fills in
    `volume`, `scans`, `base` and `fit`: what a job reads and writes is told
    by them, not by the volumes, series and fits there are as it runs."""
    base = _base_fit(project, p.series, None if p.base is None else Path(p.base))
    vol = str(_reference(project, p.series, p.volume)[1])
    over = {"series": p.series, "overwrite": p.overwrite, "volume": vol}
    bound = {}
    for name, more in (("chem.particles", {}), ("chem.texture_spectrum", {"scans": p.scans})):
        try:
            bound[name] = validate(REGISTRY[name], over | more, project)
        except Exists as e:
            raise Exists(e.what, name) from e
        except Refused as e:
            raise Refused(f"{name}: {e}") from e
    fit = _asked(base) if p.fit is None else p.fit
    return p.model_copy(update={"base": str(base), "fit": fit, "volume": vol, "scans": bound["chem.texture_spectrum"].scans})


def _asked(base: Path) -> dict[str, Any]:
    """The params fit `base` was asked, as chem.texture's `fit` takes them."""
    return fit_params(base).model_dump(mode="json", exclude={"series", "dichroism", "corrected", "overwrite"})


def _texture_fit(p: TextureParams) -> FitParams | None:
    """The chem.fit chem.texture runs: `fit` with the dichroism out, of
    energy.stack's stack as its base is (`_base_fit`); None without `fit`."""
    if p.fit is None:
        return None
    return FitParams.model_validate({**p.fit, "series": p.series, "dichroism": True, "corrected": False, "overwrite": True})


def _texture_writes(p: TextureParams, project: Project) -> tuple[list[str], list[Path]]:
    """Its chem.particles', chem.texture_spectrum's and chem.fit's outs."""
    outs = [particles_path(project, p.series), spectrum_path(project, p.series)]
    if (fit := _texture_fit(_as_bound(p, project))) is not None:
        outs.append(fit_path(project, fit))
    return [], outs


def _texture_reads(p: TextureParams, project: Project) -> list[str]:
    """The fit it starts from, `base`, and what its chem.particles,
    chem.texture_spectrum and chem.fit read (`_as_bound`)."""
    p = _as_bound(p, project)
    fit = _texture_fit(p)
    return [*_particles_reads(p, project), *([p.base] if p.base else []), *(_fit_reads(fit, project) if fit else [])]


@op(
    "chem.texture",
    cost="job",
    params=TextureParams,
    result=TextureResult,
    gpu=True,
    bind=_bind_texture,
    also_writes=_texture_writes,
    xanes=True,
    reads=_texture_reads,
    scans=_series_scans,
)
def texture(ctx: Context, p: TextureParams) -> TextureResult:
    """Take the dichroism of radially textured particles out of series
    `series`' fit: chem.particles, then chem.texture_spectrum, then a
    chem.fit with `dichroism`, as `fit` says and by default as the series'
    newest fit was. The frames, volumes, registration and stack are read and
    left as they are; the series needs its final volumes, stack and a fit.
    The result holds, per layer of r/R (0.3-0.55, 0.55-0.8, 0.8-1.0,
    1.0-1.15), the median over the particles of the white line at the equator
    (g_z² < 0.15) less that at mid-latitude (0.3-0.6), before and after: a
    dichroism left in reads positive there, one overdone negative; a chemical
    shell reads 0."""
    base, fit = Path(p.base), _texture_fit(p)
    over = {"series": p.series, "overwrite": p.overwrite, "volume": p.volume}
    _within(ctx, "chem.particles", over, (0.0, 0.05), "the particles")
    _within(ctx, "chem.texture_spectrum", over | {"scans": p.scans}, (0.05, 0.5), "the coefficients")
    made = Path(_within(ctx, "chem.fit", fit.model_dump(mode="json"), (0.5, 1.0), "the fit").artifacts[0])
    parts = _parts(ctx.project, p.series, p.volume)
    box = stacked(ctx.project, p.series)[0].box
    read = [contrast(parts, q, box) for q in (base, made)]
    own = (read[0][1] >= VOXELS).all(-1) & (read[1][1] >= VOXELS).all(-1)

    def median(con: np.ndarray) -> list[float | None]:
        return [float(np.median(con[own[:, j], j])) if own[:, j].any() else None for j in range(len(NODES))]

    return TextureResult(
        series=p.series,
        fit=made.relative_to(ctx.project.work_dir).as_posix(),
        particles=[int(x) for x in own.sum(0)],
        before_ev=median(read[0][0]),
        after_ev=median(read[1][0]),
        artifacts=[str(made)],
    )
