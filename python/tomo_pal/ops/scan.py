"""Scans: find them under the raw root, bring them in as h5, group them."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal

import h5py
import numpy as np
from pydantic import BaseModel, Field

from tomo_pal import Exists, Refused, _core, beamlines, dxchange, locks
from tomo_pal.artifacts import staged
from tomo_pal.dispatch import Context, import_lock_path, refuse_record
from tomo_pal.ops.registry import InPath, OptOutPath, OutputParams, Params, Result, op
from tomo_pal.project import Group, ProjectFile, Scan, Tag, is_under
from tomo_pal.scans import file as scan_file
from tomo_pal.scans import refuse_made_from


class RawScan(BaseModel):
    """A scan folder as `bl7c` reads it."""

    kind: Literal["step", "fly"]
    raw: str
    tag: str  # proposed
    n: int  # projections, one per angle
    frames_per_angle: int  # a step scan's frames at each angle, averaged on import
    n_flat: int
    range_deg: float
    speed_dps: float | None
    exptime_s: float | None
    energy_ev: float | None
    # The stage's readings: a step scan's .dat, a fly scan's position.dat.
    # Else a fly scan's angles are n·speed·exptime cut evenly.
    angles_measured: bool


class Found(RawScan):
    imported: list[str]  # project tags made from this folder


class DiscoverParams(Params):
    pass


class DiscoverResult(Result):
    scans: list[Found]
    skipped: list[tuple[str, str]]  # (raw, why)


@op("scan.discover", cost="instant", params=DiscoverParams, result=DiscoverResult)
def discover(ctx: Context, p: DiscoverParams) -> DiscoverResult:
    """List every BL7C step and fly scan under the raw root, with the project
    tags already made from each, and the scan folders that cannot be imported.
    A fly scan folder holds TIFFs and metadata.txt, or the camera's h5
    (TOMO__*.h5, FF_bff__*.h5, FF_aff__*.h5) and metadata_from_db.txt."""
    d = json.loads(_core.bl7c_discover(str(ctx.project.raw_root)))
    scans = ctx.project.reload().scan
    return DiscoverResult(
        scans=[
            Found(**s, imported=[x.tag for x in scans if x.raw == s["raw"]])
            for s in d["scans"]
        ],
        skipped=d["skipped"],
    )


def _put(f: ProjectFile, scan: Scan, overwrite: bool) -> None:
    """Add `scan`, or replace the scan with its tag, keeping what was said of
    that tag: its group and, unless `scan` names its own, its energy series
    and energy."""
    old = f.find_scan(scan.tag)
    if old is None:
        f.scan.append(scan)
        return
    if not overwrite:
        raise Exists(f"scan {scan.tag}")
    scan.group = old.group
    if scan.series is None:
        scan.series, scan.energy_ev = old.series, old.energy_ev
    f.scan[f.scan.index(old)] = scan


def _relative(ctx: Context, path: str) -> str:
    wd = ctx.project.work_dir
    return Path(path).relative_to(wd).as_posix() if is_under(Path(path), wd) else path


@contextmanager
def _import_lock(ctx: Context, raw: str) -> Iterator[None]:
    """One import per project at a time, from its checks through its commit:
    an import's output path and tag cannot change hands while it runs."""
    with locks.locked(import_lock_path(ctx.project), waiting=ctx.waiting("another import"), heed=ctx.heed):
        ctx.progress(0.0, f"importing {raw}")
        yield


class ImportParams(OutputParams):
    raw: str  # a `scan.discover` raw
    tag: Tag
    bin: int = Field(2, ge=1)
    out: OptOutPath = None  # default h5/<tag>_bin<bin>.h5


class ImportResult(Result):
    scan: RawScan
    tag: str
    h5: str
    bin: int
    shape: tuple[int, int, int]
    saturated: int  # projection frame pixels at 65535, before averaging and binning
    saturated_frac: float


@op(
    "scan.import",
    cost="job",
    params=ImportParams,
    result=ImportResult,
    default_out=lambda p, _: {"out": f"h5/{p.tag}_bin{p.bin}.h5"},
    writes_scan="tag",
    scans=(),
)
def import_(ctx: Context, p: ImportParams) -> ImportResult:
    """Import raw scan folder `raw` as DXchange h5 `out`, bin×bin mean binned,
    with the frames a step scan took at one angle averaged into its
    projection, and add it to the project as `tag`. A fly scan folder that
    kept the camera's h5 instead of TIFFs imports as its TIFF copy would.
    An existing tag is replaced only with `overwrite`, and keeps its group."""
    out = Path(p.out)
    with _import_lock(ctx, p.raw):
        # Rechecked under the lock; the dispatcher checked both before it.
        if ctx.project.reload().find_scan(p.tag) and not p.overwrite:
            raise Exists(f"scan {p.tag}")
        if out.exists() and not p.overwrite:
            raise Exists(str(out), "out")
        refuse_record(ctx.project, "out", out, {p.tag})
        with staged(out) as part:
            r = json.loads(
                _core.bl7c_import(
                    str(ctx.project.raw_root),
                    p.raw,
                    str(part),
                    p.bin,
                    lambda done, total: ctx.progress(done / total, f"{done}/{total} frames"),
                )
            )
            dxchange.conform(part)
            scan = RawScan(**r["scan"])
            h5 = _relative(ctx, p.out)
            entry = Scan(tag=p.tag, kind=scan.kind, raw=scan.raw, h5=h5, bin=p.bin)
            # No entry (an adopt may have taken the tag), no file.
            ctx.project.commit(lambda f: _put(f, entry, p.overwrite), {out: part})
    return ImportResult(
        scan=scan,
        tag=p.tag,
        h5=h5,
        bin=p.bin,
        shape=r["shape"],
        saturated=r["saturated"],
        saturated_frac=r["saturated_frac"],
        artifacts=[p.out],
    )


# Named as dxchange's readers are (`dxchange.read_<format>`).
Format = Literal[
    "als_832",
    "als_832h5",
    "anka_topotomo",
    "aps_1id",
    "aps_2bm",
    "aps_5bm",
    "aps_7bm",
    "aps_13bm",
    "aps_32id",
    "aps_tomoscan_hdf5",
    "aus_microct",
    "diamond_l12",
    "elettra_syrmep",
    "lnls_imx",
    "nexus",
    "nsls2_fxi18_h5",
    "petraIII_p05",
    "sesame_beats",
    "sls_tomcat",
]


class ImportFromParams(OutputParams):
    format: Format
    # The file, the folder, or (als_832, aps_1id, sls_tomcat) the scan's file
    # name without index and extension; under the raw root unless absolute.
    path: str
    tag: Tag
    bin: int = Field(1, ge=1)  # the binning the frames already have; they are copied as they are
    kind: Literal["step", "fly"] = "step"
    first_deg: float | None = None  # the first and last projection's angles,
    last_deg: float | None = None  # for a format that states none
    ind_tomo: list[int] | None = None  # file numbers to read; default: the format's own, or every file there
    ind_flat: list[int] | None = None
    ind_dark: list[int] | None = None
    exchange_rank: int = Field(0, ge=0)  # APS tomoscan: read /exchange<rank>
    layer: int = Field(0, ge=0)  # aps_1id
    data_path: str = "/entry1/tomo_entry/data"  # nexus
    image_key_path: str = "/entry1/instrument/image_key/image_key"  # nexus
    out: OptOutPath = None  # default h5/<tag>_bin<bin>.h5


class ImportFromResult(Result):
    tag: str
    h5: str
    shape: tuple[int, int, int]
    n_flat: int
    n_dark: int


@op(
    "scan.import_from",
    cost="job",
    params=ImportFromParams,
    result=ImportFromResult,
    default_out=lambda p, _: {"out": f"h5/{p.tag}_bin{p.bin}.h5"},
    writes_scan="tag",
    scans=(),
)
def import_from(ctx: Context, p: ImportFromParams) -> ImportFromResult:
    """Import another beamline's scan at `path`, laid out as dxchange's
    `read_<format>` reads it, as DXchange h5 `out`, and add it to the project
    as `tag`. The frames are copied as stored. A format whose files state no
    angles (the TIFF ones, als_832h5, lnls_imx) needs `first_deg` and
    `last_deg`; flats taken along the scan (als_832, als_832h5, nexus) are
    filed at their place in it. aps_7bm has no flats: its frames are taken as
    already normalised. An existing tag is replaced only with `overwrite`."""
    src = Path(ctx.project.raw_root) / p.path
    out = Path(p.out)
    given = beamlines.Given(p.ind_tomo, p.ind_flat, p.ind_dark, p.exchange_rank, p.layer, p.data_path, p.image_key_path)
    with _import_lock(ctx, p.path):
        if ctx.project.reload().find_scan(p.tag) and not p.overwrite:
            raise Exists(f"scan {p.tag}")
        if out.exists() and not p.overwrite:
            raise Exists(str(out), "out")
        refuse_record(ctx.project, "out", out, {p.tag})
        if not src.exists() and not src.parent.is_dir():
            raise Refused(f"no {src}")
        lay = beamlines.layout(p.format, src, given)
        theta = beamlines.angles(lay, lay.proj.about()[0], p.first_deg, p.last_deg, f"{p.format} {src}")
        attrs = {"binning": np.uint32(p.bin), "kind": p.kind, "source": p.path, "format": p.format}
        with staged(out) as part:
            shape = beamlines.write(
                lay, part, theta, attrs, lambda done, total: ctx.progress(done / total, f"{done}/{total} frames")
            )
            h5 = _relative(ctx, p.out)
            entry = Scan(tag=p.tag, kind=p.kind, raw=p.path, h5=h5, bin=p.bin)
            ctx.project.commit(lambda f: _put(f, entry, p.overwrite), {out: part})
    return ImportFromResult(
        tag=p.tag, h5=h5, shape=shape, n_flat=lay.flat.about()[0], n_dark=lay.dark.about()[0], artifacts=[p.out]
    )


class AdoptParams(Params):
    tag: Tag
    h5: InPath
    bin: int = Field(ge=1)
    kind: Literal["step", "fly"]
    raw: str | None = None  # default: the file's /tomo_pal source
    overwrite: bool = False  # replace the scan entry with this tag


class AdoptResult(Result):
    tag: str
    h5: str
    shape: tuple[int, int, int]


@op("scan.adopt", cost="instant", params=AdoptParams, result=AdoptResult)
def adopt(ctx: Context, p: AdoptParams) -> AdoptResult:
    """Add an existing DXchange h5 to the project as `tag`, with its binning
    stated: `bin` and `kind` must agree with the file's /tomo_pal attributes
    when it has them. An existing tag is replaced only with `overwrite`.
    Refused while a job writes `h5`: it would record the file that job
    replaces; and under the raw root: ops write a scan's file in place. A
    tag another scan's frames were made from keeps its file."""
    from tomo_pal import jobs

    if is_under(Path(p.h5), ctx.project.raw_root):
        raise Refused(f"h5: {p.h5} is under the raw root {ctx.project.raw_root}, which no call writes: adopt a copy")
    old = ctx.project.reload().find_scan(p.tag)
    was = {str((ctx.project.work_dir / old.h5).resolve())} - {str(Path(p.h5).resolve())} if old else set()
    # Claimed as written: no job reads it to make a scan from it meanwhile.
    with jobs.claimed(ctx.project, f"scan.adopt ({ctx.caller})", {p.h5}, was if p.overwrite else set()):
        if was:
            refuse_made_from(ctx.project, p.tag)
        with h5py.File(p.h5, "r") as f:
            data, theta = f.get("exchange/data"), f.get("exchange/theta")
            if data is None or theta is None:
                raise Refused(f"{p.h5} has no exchange/data and exchange/theta")
            if data.ndim != 3 or theta.shape != data.shape[:1]:
                raise Refused(f"{p.h5}: data {data.shape} with theta {theta.shape}")
            shape = data.shape
            attrs = dxchange.attrs(f)
        raw = p.raw
        for k, want in [("binning", p.bin), ("kind", p.kind), ("source", raw)]:
            have = attrs.get(k)
            if have is not None and want is not None and have != want:
                raise Refused(f"{p.h5}: /tomo_pal {k} is {have!r}, not {want!r}")
        raw = raw or attrs.get("source")
        h5 = _relative(ctx, p.h5)
        entry = Scan(tag=p.tag, kind=p.kind, raw=raw, h5=h5, bin=p.bin)
        ctx.project.commit(lambda f: _put(f, entry, p.overwrite))
    return AdoptResult(tag=p.tag, h5=h5, shape=shape)


class ConformParams(Params):
    tags: list[str] | None = None  # default: every scan


class ConformResult(Result):
    files: list[str]


@op("scan.conform", cost="instant", params=ConformParams, result=ConformResult)
def conform(ctx: Context, p: ConformParams) -> ConformResult:
    """Write the DXchange metadata (`implements`, the angles' units and the
    flats' angles, /measurement and /process) into the files of scans `tags`
    as an import now does, in place and without reading the raw frames. What
    a file's /tomo_pal does not record is taken from the project's entry
    and, when the raw root is there, from the scan folder's own header. A
    file that states it all already is left as it is; one that does not is
    refused while a job reads or writes it, or may: one whose op does not
    say which scans it reads."""
    from tomo_pal import jobs

    f = ctx.project.reload()
    scans = f.scan if p.tags is None else [f.find_scan(t) for t in p.tags]
    if None in scans:
        raise Refused(f"no scan {[t for t, s in zip(p.tags, scans) if s is None]}")
    found: dict[str, dict] = {}
    if Path(ctx.project.raw_root).is_dir():
        d = json.loads(_core.bl7c_discover(str(ctx.project.raw_root)))
        found = {s["raw"]: s for s in d["scans"]}
    todo: dict[Path, dict] = {}
    for s in scans:
        raw = found.get(s.raw, {})
        known = {
            "binning": s.bin,
            "source": s.raw,
            "energy_ev": s.energy_ev if s.energy_ev is not None else raw.get("energy_ev"),
            "exptime_s": raw.get("exptime_s"),
            "speed_dps": raw.get("speed_dps"),
        }
        todo[scan_file(ctx.project, s)] = {k: v for k, v in known.items() if v is not None}
    stale = {str(path.resolve()) for path, known in todo.items() if not dxchange.conforms(path, known)}
    if stale:
        with jobs.claimed(ctx.project, f"scan.conform ({ctx.caller})", set(), stale):
            for path, known in todo.items():
                dxchange.conform(path, known)
    return ConformResult(files=[str(path) for path in todo])


class AssignParams(Params):
    tags: list[str] = Field(min_length=1)
    group: Tag | None  # None takes the scans out of their group


class AssignResult(Result):
    created: bool  # `group` was new


@op("scan.assign_group", cost="instant", params=AssignParams, result=AssignResult)
def assign_group(ctx: Context, p: AssignParams) -> AssignResult:
    """Put the scans `tags` in mount group `group`, creating it if new; scans
    in one group share a center and sample band. `group` None takes them
    out of any group."""
    created = False

    def mutate(f: ProjectFile) -> None:
        nonlocal created
        missing = [t for t in p.tags if f.find_scan(t) is None]
        if missing:
            raise Refused(f"no scan {missing}")
        if p.group is not None and all(g.name != p.group for g in f.group):
            f.group.append(Group(name=p.group))
            created = True
        for t in p.tags:
            f.find_scan(t).group = p.group

    ctx.project.commit(mutate)
    return AssignResult(created=created)
