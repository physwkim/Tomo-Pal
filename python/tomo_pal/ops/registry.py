"""The op registry: every analysis exists only as a registered op.

GUI actions, MCP tools and the CLI are generated from `REGISTRY` and run ops
through `tomo_pal.dispatch`.
"""

from __future__ import annotations

import importlib
import json
import os
import pkgutil
import re
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Annotated, Any, Callable, ClassVar, Iterable, Literal, TypeVar, get_args, get_origin

import h5py
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PrivateAttr

from tomo_pal import Refused
from tomo_pal.project import Kind, Project, ProjectFile

Cost = Literal["instant", "interactive", "job"]
# The geometries an op runs in (`Geometry.kind`).
Kinds = tuple[Kind, ...]
BOTH: Kinds = ("tomo", "lamino")
LAMINO: Kinds = ("lamino",)
TOMO: Kinds = ("tomo",)


class _Out:
    """Marks a params field as an output path (see `OutPath`)."""


class _In:
    """Marks a params field as an input path (see `InPath`)."""


class _Housekeeping:
    """Marks a params field `bind` fills with what a call tidies up as it
    runs, not what it is asked: two calls that differ only in it ask for
    the same result (`jobs.answering`)."""


# Resolved against the work directory; the dispatcher refuses one outside it,
# under the raw root, existing without `overwrite`, a scan's file or final
# volume the op does not write (`writes_scan`, `records_final`), or one named
# as a series' file (`SERIES_FILES`).
OutPath = Annotated[str, _Out]
# An `OutPath` the caller may omit (`= None`); the op's `default_out` names it.
# Not `OutPath | None`: pydantic drops a marker inside a Union arm, which
# `build` refuses.
OptOutPath = Annotated[str | None, _Out]
# Resolved against the work directory and must exist.
InPath = Annotated[str, _In]
# An `InPath` the caller may omit (`= None`): the op does without it.
OptInPath = Annotated[str | None, _In]


# By name, glob-style, the files an op keeps for a series at one place,
# artifacts/<series>_<name>.h5 (`series_file`), where the ops after it find
# them by the series' name alone; and that op. A series named later finds
# its files by these names too.
SERIES_FILES = {
    "register": "energy.register",
    "stack": "energy.stack",
    "particles": "chem.particles",
    "texture_spectrum": "chem.texture_spectrum",
    "chem_fit_wl_*": "chem.fit",
    "stack_corrected": "chem.correct",
    "stack_repeats": "chem.repeats",  # source.step_path's of each step but energy.stack's and chem.place's, which keeps its own folder
    "chem_shift": "chem.shift",
    "chem_shift_raw": "chem.shift",
    "chem_shift_views": "chem.shift",
    "chem_shift_raw_views": "chem.shift",
}
# What a name of theirs, casefolded, ends in or holds (`_series_like`): most names fail it before the patterns.
_SERIES_ENDS = tuple(f"_{k}.h5" for k in SERIES_FILES if not re.search(r"[*?[]", k))
_SERIES_HEAD = re.compile(
    "|".join(re.escape(f"_{re.split(r'[*?[]', k)[0]}") for k in SERIES_FILES if re.search(r"[*?[]", k)) or "(?!)"
)


def series_file(project: Project, series: str, name: str) -> Path:
    """Series `series`' file `name`, a name of `SERIES_FILES`."""
    if not any(fnmatchcase(name, k) for k in SERIES_FILES):
        raise ValueError(f"{name} is no name of SERIES_FILES")
    return project.work_dir / f"artifacts/{series}_{name}.h5"


def series_name(project: Project, series: str, path: Path) -> tuple[str, str] | None:
    """The name of `SERIES_FILES` whose file of series `series` `path` is
    (`series_file`), and the op that writes it; None: it is none of them."""
    n = path.name
    if not (n.startswith(f"{series}_") and n.endswith(".h5")):
        return None
    name = n[len(series) + 1 : -3]
    by = next((by for k, by in SERIES_FILES.items() if fnmatchcase(name, k)), None)
    if by is None or os.path.abspath(path) != os.path.abspath(series_file(project, series, name)):
        return None
    return name, by


R = TypeVar("R", bound="Result")


def series_meta(project: Project, series: str, name: str, model: type[R]) -> tuple[R, Path] | None:
    """Series `series`' file `name` (`series_file`): its meta, validated by
    `model`, the result of the op that writes it, and its path; None while
    there is no file. Refused for a file there that is not it: no HDF5 file,
    no meta, a meta of another layout or of another series, or one without
    the datasets `model.holds`."""
    path = series_file(project, series, name)
    if not path.is_file():
        return None
    try:
        with h5py.File(path, "r") as f:
            meta = model.model_validate_json(f.attrs["meta"])
            ours = meta.series == series and all(k in f for k in model.holds)
    except OSError as e:
        if e.errno is not None:  # the OS refused the open: that tells nothing of what the file is
            raise
        ours = False
    except (KeyError, ValueError, RuntimeError):  # RuntimeError: h5py, in a damaged file
        ours = False
    if not ours:
        by = next(by for k, by in SERIES_FILES.items() if fnmatchcase(name, k))
        raise Refused(f"{path} is not {_whose(by)} file of series {series}: move it away, then make it again")
    return meta, path


# Of the files of `SERIES_FILES`, the layouts an earlier build left one in,
# which its op writes over as its own: the keys of its meta and its datasets.
EARLIER = {
    name: ({"series", "corrected", "views_at"}, ("slice", "slice_contact", "xz", "xz_contact", "above"))
    for name in ("chem_shift_views", "chem_shift_raw_views")
}


def earlier(project: Project, series: str, name: str) -> bool:
    """Whether series `series`' file `name` is in a layout an earlier build
    of its op left it in (`EARLIER`)."""
    if name not in EARLIER:
        return False
    keys, holds = EARLIER[name]
    try:
        with h5py.File(series_file(project, series, name), "r") as f:
            meta = json.loads(f.attrs["meta"])
            return isinstance(meta, dict) and meta.keys() == keys and meta["series"] == series and all(k in f for k in holds)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError):
        return False


def series_file_why(project: Project, path: Path, then: str | None = None) -> str | None:
    """Why no op but a series op writes `path` (`series_file_of`), and what to
    do: `then`, else as told by the name given; None: any may."""
    named = Path(os.path.abspath(path))
    try:
        found = series_file_of(project, path)
    except OSError as e:
        return f"{named} cannot be told from a series' file: artifacts/ could not be listed ({e.strerror}): make it listable"
    if found is None:
        return None
    by, at, linked = found
    if not linked:
        said = "" if at == named else f"{at}, "
        return f"{named} is {said}named, case aside, as {_whose(by)} file of a series: {then or 'give another name'}"
    then = then or "move away the link between them, or give another name"
    return f"{named} is {at}, named, case aside, as {_whose(by)} file of a series: {then}"


def series_file_of(project: Project, path: Path) -> tuple[str, Path, bool] | None:
    """The op whose file of some series a write to `path` makes, that file,
    and whether a link leads between them: `path`, in artifacts/ as the file
    system tells through links and named as a series' file (`SERIES_FILES`)
    in any case; else as artifacts/ names it, where `path` leads there, or
    where an entry of artifacts/ so named is a link to the file `path`
    writes or another name of it (a hard link, a FAT or SMB short name).
    None for a path of none. OSError: artifacts/ is there but cannot be
    listed."""
    art = project.work_dir / "artifacts"
    named = Path(os.path.abspath(path))
    real = Path(os.path.realpath(named))  # where the write lands: written() renames onto it
    there = _where(art)
    if (by := _series_op(named.name)) is not None and _where(named.parent) == there:
        return by, named, False
    if (by := _series_op(real.name)) is not None and _where(real.parent) == there:
        # A name no folder link changes: so named through a link of its own, or a short name Windows expands.
        return by, art / real.name, os.path.islink(named)
    if not os.path.isdir(art):  # none, a file, or a link that loops: nothing opens through it
        return None
    lands = _where(real)
    # Where the file written is there, a plain entry opens it as another name of it, of its inode on artifacts/'
    # volume; on a volume that gives no inodes, the names above tell it.
    inodes = isinstance(there[0], tuple) and isinstance(lands[0], tuple) and there[0][0] == lands[0][0]
    ino = lands[0][1] if lands[1] == () and inodes else None
    with os.scandir(art) as it:  # OSError: a directory not to be listed
        for e in it:
            if e.is_symlink():  # where it leads, the file written there or not yet
                if (by := _series_op(e.name)) is not None and _where(os.path.realpath(e.path)) == lands:
                    return by, Path(e.path), True
            elif ino is not None and _series_like(e.name):  # its name first: Windows stats for inode()
                try:
                    same = e.inode() == ino
                except OSError:  # gone since the listing
                    same = False
                if same and (by := _series_op(e.name)) is not None:
                    return by, Path(e.path), False
    return None


def _where(path: str | os.PathLike[str]) -> tuple:
    """Where `path` is, or would be once made: the identity of its deepest
    part that is there, where its links lead (a broken one where its target
    would be made), which no link, case or share hides, and the names of the
    parts past it, in any case. A volume that gives no file its own id
    (st_ino 0) tells that part by its real path instead."""
    at, rest = Path(os.path.realpath(path)), []
    while True:
        try:
            st = os.stat(at)
        except OSError:  # not there, or a link that loops or leads nowhere
            if at.parent == at:
                return None, tuple(reversed(rest))
            rest.append(at.name.casefold())
            at = at.parent
            continue
        return (st.st_dev, st.st_ino) if st.st_ino else os.path.realpath(at).casefold(), tuple(reversed(rest))


def _whose(op: str) -> str:
    """`op`'s, as an op named in a plural is said: chem.particles'."""
    return f"{op}'" if op.endswith("s") else f"{op}'s"


def _series_like(name: str) -> bool:
    """Whether `name` may be a series file's (`_series_op`): it ends in, or
    holds, what each name of `SERIES_FILES` does, in any case."""
    n = name.casefold()
    return n.endswith(_SERIES_ENDS) or _SERIES_HEAD.search(n) is not None


def _series_op(name: str) -> str | None:
    """The op whose series file name `name` is, in any case."""
    if not _series_like(name):
        return None
    return next((by for k, by in SERIES_FILES.items() if fnmatchcase(name.casefold(), f"*_{k}.h5")), None)


def _range(z: tuple[int, int]) -> tuple[int, int]:
    if not 0 <= z[0] < z[1]:
        raise ValueError(f"z {z} is not [z0, z1) with 0 <= z0 < z1")
    return z


def _rows(z: tuple[int, int]) -> tuple[int, int]:
    if not 0 <= z[0] <= z[1]:
        raise ValueError(f"slices {z} are not (first, last) with 0 <= first <= last")
    return z


# Every op's range of a volume's slices is one of the two.
ZRange = Annotated[tuple[int, int], AfterValidator(_range), Field(description="slices [z0, z1)")]
Rows = Annotated[tuple[int, int], AfterValidator(_rows), Field(description="slices first to last, inclusive")]


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OutputParams(Params):
    overwrite: bool = False


class Result(BaseModel):
    """JSON result plus in-process arrays, which never reach the log or MCP."""

    artifacts: list[str] = []
    _arrays: dict[str, Any] = PrivateAttr(default_factory=dict)
    # Datasets every file it is the meta of holds: what tells that file from
    # another of a meta alike, wherever it is read or replaced (`series_meta`).
    holds: ClassVar[tuple[str, ...]] = ()

    @property
    def arrays(self) -> dict[str, Any]:
        return self._arrays

    def with_arrays(self, **arrays: Any) -> Result:
        self._arrays.update(arrays)
        return self


@dataclass(frozen=True)
class Op:
    name: str
    cost: Cost
    params: type[Params]
    result: type[Result]
    fn: Callable[..., Result]
    gpu: bool
    # (params, project) -> output-path field -> name, from the validated
    # params and the project's fixed facts (a scan's bin); covers every
    # optional `OutPath` field (checked in `build`).
    default_out: Callable[[Any, Any], dict[str, str]] | None = None
    # (params, project) -> params with the defaults the project decides filled
    # in. It runs at validation, so a job runs with the values it was
    # submitted with and `default_out` names the file from them. It must
    # leave filled params as they are: the job validates them again. What
    # the op refuses by its params and the project alone it refuses here: a
    # job at its submit. It gets the input paths given resolved and checked
    # (`InPath`); those it fills in are resolved and checked after it.
    bind: Callable[[Any, Any], Any] | None = None
    # (ctx, params) -> None: the op's work that needs no GPU, which the
    # dispatcher runs before waiting for one, so the GPU stays free through
    # it: a GPU job's before it takes its GPUs (`dispatch.prepare_job`).
    prepare: Callable[[Any, Any], None] | None = None
    # The params field naming the scan this op writes: with the scans
    # `also_writes` names, the scans whose file and final volume its outputs
    # may replace.
    writes_scan: str | None = None
    # (params, project) -> the scans and the files the op writes besides its
    # output paths and `writes_scan`'s scan: validation refuses each that
    # exists without overwrite, as it does those, so a job at its submit.
    also_writes: Callable[[Any, Any], tuple[list[str], list[Path]]] | None = None
    # The dispatcher refuses the op in a project of another kind.
    kinds: Kinds = BOTH
    # The dispatcher refuses the op in a project whose scans form no energy
    # series (no [energy]).
    xanes: bool = False
    # (params, project) -> the files the op reads beyond its input-path
    # params and the scan files: `jobs.answering` checks them as it does those.
    reads: Callable[[Any, Any], list[str]] | None = None
    # The scans whose files the op reads, and no other scan's: the params
    # fields naming them (a tag, or a list of them), or (params, project) ->
    # their tags where no field names them. A job op states it.
    scans: tuple[str, ...] | Callable[[Any, Any], Iterable[str]] = ()
    # params -> the scan whose final volume the call makes and records, or
    # None: the one scan whose recorded final its outputs may replace.
    records_final: Callable[[Any], str | None] | None = None
    # Its work has no amount known when it starts (an optimizer up to its
    # evaluation cap, a loop up to its rounds, or such an op run inside): its
    # progress counts against caps it may stop short of and foretells no
    # time, so its run gives no ETA (`calls.Eta`).
    open_ended: bool = False
    # (params, project) -> how many GPUs tomoxide spreads the call's GPU work
    # over, to its gain: a job of it takes up to that many of the free batch
    # GPUs (`jobs.share`). None: one.
    max_gpus: Callable[[Any, Any], int] | None = None

    def refusal(self, f: ProjectFile) -> str | None:
        """Why the dispatcher refuses this op in project file `f`; None if not."""
        kind = f.geometry.kind
        if kind not in self.kinds:
            return f"{self.name} is for a {' or '.join(self.kinds)} project; this one is {kind}"
        if self.xanes and f.energy is None:
            return f"{self.name} is for a XANES project; this one has no [energy]"
        return None

    @property
    def doc(self) -> str:
        return self.fn.__doc__ or ""

    def path_fields(self, marker: type) -> list[str]:
        return [
            k for k, f in self.params.model_fields.items() if marker in f.metadata
        ]


REGISTRY: dict[str, Op] = {}


def _buried(ann: Any, marker: type) -> bool:
    if get_origin(ann) is Annotated:
        return marker in ann.__metadata__ or _buried(get_args(ann)[0], marker)
    return any(_buried(a, marker) for a in get_args(ann))

_NAME = re.compile(r"^[a-z]+\.[a-z0-9_]+$")


def build(
    name: str,
    *,
    cost: Cost,
    params: type[Params],
    result: type[Result],
    fn: Callable[..., Result],
    gpu: bool = False,
    default_out: Callable[[Any, Any], dict[str, str]] | None = None,
    bind: Callable[[Any, Any], Any] | None = None,
    prepare: Callable[[Any, Any], None] | None = None,
    writes_scan: str | None = None,
    also_writes: Callable[[Any, Any], tuple[list[str], list[Path]]] | None = None,
    kinds: Kinds = BOTH,
    xanes: bool = False,
    reads: Callable[[Any, Any], list[str]] | None = None,
    scans: tuple[str, ...] | Callable[[Any, Any], Iterable[str]] | None = None,
    records_final: Callable[[Any], str | None] | None = None,
    open_ended: bool = False,
    max_gpus: Callable[[Any, Any], int] | None = None,
) -> Op:
    if not _NAME.match(name):
        raise ValueError(f"op name {name!r} is not `area.verb`")
    if not (fn.__doc__ or "").strip():
        raise ValueError(f"op {name} has no docstring (its MCP description)")
    if not (issubclass(params, Params) and issubclass(result, Result)):
        raise TypeError(f"op {name}: params/result must derive Params/Result")
    for k, f in params.model_fields.items():
        for m, what in ((_Out, "path"), (_In, "path"), (_Housekeeping, "housekeeping")):
            if m not in f.metadata and _buried(f.annotation, m):
                raise TypeError(f"op {name}: {k} hides its {what} marker from the dispatcher")
    if scans is None:
        if cost == "job":
            raise TypeError(f"op {name}: a job op states the scans it reads (scans)")
        scans = ()
    if max_gpus is not None and not (gpu and cost == "job"):
        raise TypeError(f"op {name}: only a GPU job op takes several GPUs (max_gpus)")
    o = Op(name, cost, params, result, fn, gpu, default_out, bind, prepare, writes_scan, also_writes, kinds, xanes, reads, scans, records_final, open_ended, max_gpus)
    if unknown := set(() if callable(scans) else scans) - set(params.model_fields):
        raise TypeError(f"op {name}: scans names no params field {sorted(unknown)}")
    if (o.path_fields(_Out) or also_writes) and not issubclass(params, OutputParams):
        raise TypeError(f"op {name} writes files; its params must derive OutputParams")
    optional = [k for k in o.path_fields(_Out) if not params.model_fields[k].is_required()]
    if optional and default_out is None:
        raise TypeError(f"op {name}: optional output paths {optional} need default_out")
    return o


def op(
    name: str,
    *,
    cost: Cost,
    params: type[Params],
    result: type[Result],
    gpu: bool = False,
    default_out: Callable[[Any, Any], dict[str, str]] | None = None,
    bind: Callable[[Any, Any], Any] | None = None,
    prepare: Callable[[Any, Any], None] | None = None,
    writes_scan: str | None = None,
    also_writes: Callable[[Any, Any], tuple[list[str], list[Path]]] | None = None,
    kinds: Kinds = BOTH,
    xanes: bool = False,
    reads: Callable[[Any, Any], list[str]] | None = None,
    scans: tuple[str, ...] | Callable[[Any, Any], Iterable[str]] | None = None,
    records_final: Callable[[Any], str | None] | None = None,
    open_ended: bool = False,
    max_gpus: Callable[[Any, Any], int] | None = None,
) -> Callable[[Callable[..., Result]], Callable[..., Result]]:
    def register(fn: Callable[..., Result]) -> Callable[..., Result]:
        if name in REGISTRY:
            raise ValueError(f"op {name} registered twice")
        REGISTRY[name] = build(
            name,
            cost=cost,
            params=params,
            result=result,
            fn=fn,
            gpu=gpu,
            default_out=default_out,
            bind=bind,
            prepare=prepare,
            writes_scan=writes_scan,
            also_writes=also_writes,
            kinds=kinds,
            xanes=xanes,
            reads=reads,
            scans=scans,
            records_final=records_final,
            open_ended=open_ended,
            max_gpus=max_gpus,
        )
        return fn

    return register


def load_all() -> dict[str, Op]:
    """Import every module of `tomo_pal.ops`, registering its ops."""
    pkg = importlib.import_module("tomo_pal.ops")
    for m in pkgutil.iter_modules(pkg.__path__):
        if m.name != "registry":
            importlib.import_module(f"tomo_pal.ops.{m.name}")
    return REGISTRY
