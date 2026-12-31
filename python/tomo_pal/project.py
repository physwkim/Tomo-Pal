"""project.toml: the one store of scans, the geometry and mount groups, and their decisions.

The work directory is the directory holding project.toml; it is not stored.
Every write goes through `Project.commit`.
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import json
import os
import queue
import stat
import subprocess
import sys
import threading
import tomllib
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Annotated, Any, Callable, Iterable, Iterator, Literal, Mapping, NamedTuple

import h5py
import tomli_w
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, model_validator

from tomo_pal import Refused, dxchange, locks
from tomo_pal.artifacts import put, record, recover, restored


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# A scan tag or group name: it becomes part of file names.
Tag = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]
_TAG = TypeAdapter(Tag)

# A project's geometry: tomo's axis is perpendicular to the beam (parallel
# beam), lamino's tilted toward it.
Kind = Literal["tomo", "lamino"]
TILTED: frozenset[Kind] = frozenset({"lamino"})  # the kinds that have a tilt


class Meta(_Model):
    raw_root: str
    revision: int = 0


class Gpu(_Model):
    # The GPUs a GPU op or job may take, as nvidia-smi numbers the machine's
    # cards; None: every one.
    cards: list[int] | None = None

    @model_validator(mode="before")
    @classmethod
    def _from_roles(cls, v: Any) -> Any:
        """A file of the interactive GPU and the batch GPUs, the roles
        before any GPU took either: their cards, or every card for the
        roles' defaults."""
        if not isinstance(v, dict) or not {"interactive", "batch"} & v.keys():
            return v
        v = dict(v)
        roles = (v.pop("interactive", 0), v.pop("batch", [1, 2, 3]))
        if "cards" not in v and roles != (0, [1, 2, 3]):
            v["cards"] = sorted({roles[0], *roles[1]})
        return v


class ZBand(_Model):
    """Sample rows `z` of the `depth`-deep bin-`bin` volume reconstructed at
    `tilt_deg` (None: in parallel beam) it was read from; `units.band_for`
    carries it to another."""

    z: tuple[int, int]
    bin: int = Field(ge=1)
    tilt_deg: float | None = None
    depth: int = Field(ge=1)


# How a value was read off its evidence.
Method = Literal["rings", "vo", "entropy", "pc", "halves", "sweep", "eye", "focus", "curve"]


class Decision(_Model):
    """A mount group's."""

    field: Literal["z_band"]
    value: ZBand
    by: Literal["user", "agent"]
    evidence: list[str] = Field(min_length=1)
    method: Method | None = None
    note: str = ""


class CenterDecision(Decision):
    """A scan's."""

    field: Literal["center_px"]
    value: float


class GeometryDecision(Decision):
    field: Literal["tilt_deg", "roll_deg"]
    value: float


class Geometry(_Model):
    """The stage's tilt and the detector's roll, one for every mount: the
    center goes with the scan (261031: Quartz 1047.00 px, Tape 1047.93).
    A `tomo` project's axis is perpendicular to the beam: it has no tilt."""

    kind: Kind = "lamino"
    tilt_deg: float | None = None
    roll_deg: float | None = None  # `align.roll_apply`'s default roll_deg
    decisions: list[GeometryDecision] = []

    @model_validator(mode="after")
    def _tomo_has_no_tilt(self) -> Geometry:
        if self.kind not in TILTED and self.tilt_deg is not None:
            raise ValueError(f"a {self.kind} project has no tilt_deg")
        return self


class Energy(_Model):
    """Present when the scans form energy series (XANES): each series is one
    sample scanned at every energy across an absorption edge."""

    # An energy a series holds: where the sample band is decided, and what
    # every other energy is registered to. None: undecided.
    ref_ev: float | None = None
    # The zone plate's: its focal length grows with energy, so each energy
    # images the sample at its own scale. The nominal magnification is a
    # series' at its lowest energy, None: unstated; the optical axis, where
    # the scaling is about, a full-resolution detector (x, y), None: the
    # detector middle.
    magnification: float | None = Field(default=None, gt=1)
    optical_axis_px: tuple[float, float] | None = None


class Group(_Model):
    """Scans sharing one mount, hence one sample band. Not one center:
    the 261209 NCM needle's 17 energies, one mount, have theirs at
    817.0-821.5 px, and each reconstructed at the reference energy's 822
    registered to it 0.10 voxel off where its own is 821.5 and 0.57-1.53
    where it is 817-818.5."""

    name: Tag
    z_band: ZBand | None = None
    decisions: list[Decision] = []


class Marks(_Model):
    """What a scan file's marks say (`marks_of`)."""

    # The scans its frames were made from, moved (energy.apply, the curve
    # ops) or less the added light (energy.light); none: its own frames.
    made_from: list[Tag] = []
    # The fraction and keep energy.light took off them; "unreadable": a
    # mark no scan wrote; None: none.
    light: tuple[float, float] | Literal["unreadable"] | None = None
    # True: `light` is what energy.state_light was told, the file gone; None: what its marks say.
    stated: Literal[True] | None = None


class Scan(_Model):
    tag: Tag
    kind: Literal["step", "fly"]
    raw: str | None = None  # under raw_root, the on-disk (NFD) name
    h5: str  # resolved against the work directory
    bin: int = Field(ge=1)
    group: str | None = None
    series: Tag | None = None  # the energy series it is one energy of
    energy_ev: float | None = None
    # Its own rotation center, a full-resolution detector column, read off
    # its own frames: no scan takes another's.
    center_px: float | None = None
    decisions: list[CenterDecision] = []
    # Its final volume, resolved against the work directory: the whole
    # volume recon.run last made of `h5`, or the one recon.adopt named. A
    # scan whose file is written again is a new entry, without one.
    final: str | None = None
    # What its file's marks say, where a commit read them; None before, in a
    # file of an earlier version.
    marks: Marks | None = None

    @model_validator(mode="before")
    @classmethod
    def _earlier_marks(cls, data: Any) -> Any:
        """A file from when the record kept less of the marks (moved_from,
        made_from): read again from the scan's file at the next commit."""
        if isinstance(data, dict) and data.keys() & {"moved_from", "made_from"}:
            data = {k: v for k, v in data.items() if k not in ("moved_from", "made_from")}
        return data


# A new project's [recon]: the recipe the 261003 test settled on. tomoxide's
# own default algorithm is fbp.
RECIPE: dict[str, Any] = {"algorithm": "fourierrec", "filter_name": "parzen", "dtype": "float32"}


class ProjectFile(_Model):
    project: Meta
    gpu: Gpu = Gpu()
    geometry: Geometry = Geometry()
    energy: Energy | None = None
    group: list[Group] = []
    scan: list[Scan] = []
    recon: dict[str, Any] = {}  # tomoxide Config fields

    @model_validator(mode="before")
    @classmethod
    def _group_tilts(cls, data: Any) -> Any:
        """A file from when each group held a tilt: their one tilt and its
        decisions moved to [geometry]."""
        groups = data.get("group", []) if isinstance(data, dict) else []
        old = [
            g
            for g in groups
            if isinstance(g, dict)
            and ("tilt_deg" in g or any(d["field"] == "tilt_deg" for d in g.get("decisions", [])))
        ]
        if not old:
            return data
        tilts = {g["tilt_deg"] for g in old if "tilt_deg" in g}
        if len(tilts) > 1 or "geometry" in data:
            raise ValueError(f"groups {[g['name'] for g in old]} each hold a tilt; the project holds one, in [geometry]")
        geometry: dict[str, Any] = {
            "decisions": [d for g in old for d in g.get("decisions", []) if d["field"] == "tilt_deg"]
        }
        if tilts:
            geometry["tilt_deg"] = tilts.pop()
        moved = [
            g
            if g not in old
            else {k: v for k, v in g.items() if k != "tilt_deg"}
            | {"decisions": [d for d in g.get("decisions", []) if d["field"] != "tilt_deg"]}
            for g in groups
        ]
        return {**data, "geometry": geometry, "group": moved}

    @model_validator(mode="before")
    @classmethod
    def _group_centers(cls, data: Any) -> Any:
        """A file from when each group held one center for its scans: that
        center and its decisions are dropped, each scan's is to be decided
        on its own frames."""
        groups = data.get("group", []) if isinstance(data, dict) else []
        if not any(isinstance(g, dict) and ("center_px" in g or _of_center(g)) for g in groups):
            return data
        kept = [
            g
            if not isinstance(g, dict)
            else {k: v for k, v in g.items() if k != "center_px"}
            | {"decisions": [d for d in g.get("decisions", []) if d not in _of_center(g)]}
            for g in groups
        ]
        return {**data, "group": kept}

    @model_validator(mode="after")
    def _references(self) -> ProjectFile:
        for what, names in [
            ("scan tag", [s.tag for s in self.scan]),
            ("group", [g.name for g in self.group]),
        ]:
            dup = {n for n in names if names.count(n) > 1}
            if dup:
                raise ValueError(f"{what} {sorted(dup)} repeated")
        groups = {g.name for g in self.group}
        for s in self.scan:
            if s.group is not None and s.group not in groups:
                raise ValueError(f"scan {s.tag}: no group {s.group}")
        series = [s for s in self.scan if s.series is not None]
        if series and self.energy is None:
            raise ValueError(f"scans {[s.tag for s in series]} are in energy series; the project has no [energy]")
        for s in series:
            if s.energy_ev is None:
                raise ValueError(f"scan {s.tag}: in series {s.series} without energy_ev")
        at = [(s.series, s.energy_ev) for s in series]
        dup = sorted({a for a in at if at.count(a) > 1})
        if dup:
            raise ValueError(f"series {dup[0][0]} holds {dup[0][1]} eV twice")
        ref = None if self.energy is None else self.energy.ref_ev
        if ref is not None and ref not in {e for _, e in at}:
            raise ValueError(f"ref_ev {ref} eV: no series holds it")
        return self

    def find_scan(self, tag: str) -> Scan | None:
        return next((s for s in self.scan if s.tag == tag), None)


def _named(f: ProjectFile) -> dict[tuple[str, str], list[float]]:
    """The energies of each series of `f` under each name a stack gives
    them, to 0.01 eV (`energy.stack_keys`)."""
    at: dict[tuple[str, str], list[float]] = {}
    for s in f.scan:
        if s.series is not None and s.energy_ev is not None:
            at.setdefault((s.series, f"{s.energy_ev:.2f}"), []).append(s.energy_ev)
    return {k: sorted(v) for k, v in at.items()}


def _refuse_one_name(before: ProjectFile, after: ProjectFile) -> None:
    """Refused where the change from `before` to `after` puts an energy of a
    series under a name that holds another: a rule on the change, so a file
    that holds such a series is read, and changed elsewhere, as it is."""
    was = _named(before)
    for (n, k), es in _named(after).items():
        if len(es) > 1 and es != was.get((n, k)):
            twice = " and ".join(repr(e) for e in es)
            raise Refused(f"series {n} holds {twice} eV: a stack names its energies to 0.01 eV, and these are one, {k}")


def _refuse_band(before: ProjectFile, after: ProjectFile) -> None:
    """Refused where the change from `before` to `after` gives a group a z
    band, decided or in a decision, that is not rows first < last of its
    volume: a rule on the change, as `_refuse_one_name` is."""
    was = {g.name: g for g in before.group}
    for g in after.group:
        old = was.get(g.name)
        had = [] if old is None else [old.z_band, *(d.value for d in old.decisions)]
        for zb in [g.z_band, *(d.value for d in g.decisions)]:
            if zb is not None and zb not in had and not 0 <= zb.z[0] < zb.z[1] < zb.depth:
                raise Refused(f"group {g.name}: z {list(zb.z)} is not rows first < last of the {zb.depth}-deep volume")


def _owners(f: ProjectFile, work_dir: Path) -> dict[Path, list[str]]:
    """The scans of each scan file, by tag."""
    at: dict[Path, list[str]] = {}
    for s in f.scan:
        at.setdefault((work_dir / s.h5).resolve(), []).append(s.tag)
    return at


def _refuse_one_file(before: ProjectFile, after: ProjectFile, work_dir: Path) -> None:
    """Refused where the change from `before` to `after` gives a scan the
    file of another: a scan's file is one scan's. A rule on the change, as
    `_refuse_one_name` is."""
    was = _owners(before, work_dir)
    for path, tags in _owners(after, work_dir).items():
        if len(tags) > 1 and tags != was.get(path):
            new = next((t for t in tags if t not in was.get(path, [])), tags[-1])
            raise Refused(f"scan {new}: {path} is scan {next(t for t in tags if t != new)}'s file")


def _replaced(before: ProjectFile, after: ProjectFile, work_dir: Path, put_: Iterable[Path]) -> list[Path]:
    """The scan files the change from `before` to `after` leaves no scan's,
    of the scans it gives one of the files `put_`, in the work directory:
    a scan's file its commit replaced under another name."""
    new = {os.path.abspath(p) for p in put_}
    still = {os.path.abspath(work_dir / s.h5) for s in after.scan}
    gone = []
    for old in before.scan:
        s, at = after.find_scan(old.tag), work_dir / old.h5
        if s is None or os.path.abspath(work_dir / s.h5) not in new or os.path.abspath(at) in still:
            continue
        if is_under(at, work_dir) and at.is_file():
            gone.append(at)
    return gone


def _of_center(group: dict[str, Any]) -> list[Any]:
    return [d for d in group.get("decisions", []) if isinstance(d, dict) and d.get("field") == "center_px"]


def _marks(path: str | os.PathLike[str]) -> Marks | None:
    """What scan file `path`'s marks say (`marks_of`), a move mark no scan
    wrote naming none of the project's scans; None: no file read there now."""
    try:
        with h5py.File(path, "r") as f:
            try:
                moved = dxchange.moved_from(f)
            except ValueError:  # a mark no scan wrote
                moved = None
            return marks_of(f, moved)
    except dxchange.UNREADABLE:
        return None


class Read(NamedTuple):
    """What reading a scan file's marks apart (`read_marks`) found."""

    marks: Marks | None  # as `_marks` takes them; None: none read
    # Why a reader that takes them as they are refuses them: a move mark no
    # scan wrote, a file unreadable or one that stopped the reader; None: none.
    why: str | None


# How long the reader of marks may take to start, and over one scan file
# before it is taken for hung on it.
START_S = 60.0
READ_S = 30.0
# The process `read_marks` reads in: `_serve`.
READER = [sys.executable, "-m", "tomo_pal.project"]
# Each file `read_marks` read in this process, by its path and stat (`_key`), while it is unchanged.
_READ: dict[tuple[str, int, int, int, int], Read] = {}


def _key(path: str | os.PathLike[str], st: os.stat_result) -> tuple[str, int, int, int, int]:
    """File `path` as `_READ` keeps it: a change of its content, its name's
    file or its mode (ctime) is another key."""
    return (os.path.abspath(path), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _stat(path: str | os.PathLike[str]) -> os.stat_result | None:
    """`path`'s stat; None where nothing is there. OSError: a stat that
    cannot tell (a directory it may not search)."""
    try:
        return os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None


def holds_file(path: Path) -> bool | None:
    """Whether a file is at `path` (`_stat`); None where a stat cannot tell."""
    try:
        st = _stat(path)
    except OSError:
        return None
    return st is not None and stat.S_ISREG(st.st_mode)


def marks_unread(s: Scan, work_dir: Path) -> bool:
    """Whether scan `s`'s marks are read from its file: no commit recorded
    them, or they were stated while it was gone (energy.state_light) and it
    may be back."""
    return s.marks is None or bool(s.marks.stated) and holds_file(work_dir / s.h5) is not False


def read_marks(paths: Iterable[Path]) -> dict[Path, Read]:
    """What reading the marks of each of scan files `paths` finds, read in a
    process of their own: h5py on a damaged file can kill or hang the one it
    runs in. A file that does is told to be moved away, and is not read
    again by this process until it changes; one a reader that failed on its
    own left unread is read again at the next ask."""
    out: dict[Path, Read] = {}
    todo: dict[Path, tuple[str, int, int, int, int]] = {}
    for p in paths:
        try:
            st = _stat(p)
        except OSError as e:
            out[p] = Read(None, str(e))
            continue
        if st is None or not stat.S_ISREG(st.st_mode):
            out[p] = Read(None, None)
        elif (key := _key(p, st)) in _READ:
            out[p] = _READ[key]
        else:
            todo[p] = key
    rest = list(todo)
    while rest:
        try:
            got = _reader(rest)
        except _ReaderFailed as e:
            print(f"the reader of marks failed ({e}): those of {len(rest)} scan files are left unread", file=sys.stderr)
            out.update((p, Read(None, f"the reader of its marks failed ({e})")) for p in rest)
            break
        for p, (r, read) in zip(rest, got):
            out[p] = r
            # Kept by the file the reader read; one that stopped it, by the stat it was asked by.
            if (at := todo[p] if read == "stopped" else read) is not None:
                _READ[at] = r
        rest = rest[len(got) :]
    return out


class _ReaderFailed(Exception):
    """The reader of marks failed on its own, on no file."""


def _reader(paths: list[Path]) -> list[tuple[Read, Any]]:
    """What one reader process finds of `paths`, up to and with the one it
    stopped on, if any; each with the `_key` of the file it read, None where
    it read none or one that changed as it read, "stopped" for that one."""
    try:
        proc = subprocess.Popen(
            READER,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as e:
        raise _ReaderFailed(f"it did not start: {e}") from e
    lines: queue.Queue[str | None] = queue.Queue()

    def feed() -> None:
        with suppress(OSError):  # the reader stopped
            for p in paths:
                proc.stdin.write(json.dumps(str(p)) + "\n")
            proc.stdin.close()

    def drain() -> None:
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    def ended() -> str:
        try:
            rc = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return "closed its output without ending"
        return f"was killed by signal {-rc}" if rc < 0 else f"ended with status {rc}"

    for f in (feed, drain):
        threading.Thread(target=f, daemon=True).start()
    got: list[tuple[Read, Any]] = []
    try:
        # Before a file: what stops it here is its own failure (another version's install, say).
        try:
            ready = lines.get(timeout=START_S)
        except queue.Empty:
            raise _ReaderFailed(f"it gave no sign in {START_S:g} s") from None
        if ready != "ready\n":
            raise _ReaderFailed(f"it {ended()}" if ready is None else f"it said {ready!r}")
        for p in paths:
            try:
                line = lines.get(timeout=READ_S)
            except queue.Empty:
                how = f"gave no answer in {READ_S:g} s"
            else:
                if line is not None:
                    try:
                        d = json.loads(line)
                        r = Read(None if d["marks"] is None else Marks.model_validate(d["marks"]), d["why"])
                        got.append((r, None if d["stat"] is None else (os.path.abspath(p), *map(int, d["stat"]))))
                    except (ValueError, TypeError, KeyError) as e:  # another version's answer
                        raise _ReaderFailed(f"its answer {line.strip()!r} is none this version reads") from e
                    continue
                how = ended()
            why = f"the reader of its marks {how}: move it away"
            print(f"{p}: {why}", file=sys.stderr)
            got.append((Read(None, why), "stopped"))
            break
    finally:
        proc.kill()
        # One in a read no signal ends (a hung network mount) is left to end on its own.
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)
    return got


def _found(path: str) -> dict[str, Any]:
    """What reading scan file `path`'s marks finds (`Read`), as the reader
    process tells it, with the stat (`_key`) of the file it read; None where
    none was there. One that changes as it is read is read again, once."""
    gone = {"marks": None, "why": None, "stat": None}
    for _ in range(2):
        try:
            st = os.stat(path)
        except (FileNotFoundError, NotADirectoryError):  # gone since
            return gone
        except OSError as e:
            return {**gone, "why": str(e)}
        try:
            with h5py.File(path, "r") as f:
                try:
                    moved, why = dxchange.moved_from(f), None
                except ValueError as e:  # a mark no scan wrote
                    moved, why = None, str(e)
                got = {"marks": marks_of(f, moved).model_dump(mode="json"), "why": why}
        except FileNotFoundError:  # gone since
            return gone
        except dxchange.UNREADABLE as e:
            got = {"marks": None, "why": str(e)}
        try:
            after = os.stat(path)
        except (FileNotFoundError, NotADirectoryError):  # gone since
            return gone
        except OSError as e:
            return {**gone, "why": str(e)}
        if _key(path, after) == _key(path, st):
            return {**got, "stat": list(_key(path, st)[1:])}
    return {**gone, "why": "it changed each time its marks were read"}


def _serve() -> None:
    """The reader process: for each path its stdin names, a line of what
    reading its marks finds."""
    if os.name == "nt":
        # No fault dialog to hang on: the parent names the file that stopped it.
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)  # SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX
    print("ready", flush=True)
    for line in sys.stdin:
        print(json.dumps(_found(json.loads(line))), flush=True)


def marks_of(f: h5py.File, moved: str | None) -> Marks:
    """What scan file `f`'s marks say, its move mark naming scan `moved`."""
    try:
        m = dxchange.light_mark(f)
    except ValueError:  # a mark no scan wrote: what was taken off, and off which scan's frames, unknown
        m, light = None, "unreadable"
    else:
        light = None if m is None else (float(m["fraction"]), float(m["keep"]))
    lit = None if m is None else m["source"]
    return Marks(made_from=[t for t in (moved, lit) if t is not None and _is_tag(t)], light=light)


def _is_tag(name: str) -> bool:
    try:
        _TAG.validate_python(name)
    except ValueError:  # a source no tag is: none of the project's scans
        return False
    return True


def is_under(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def under(path: str | os.PathLike[str], root: Path) -> str:
    """`path`, a relative one from `root`, as named from `root`: relative
    to it when under it, else whole."""
    r = root.resolve()
    p = (r / path).resolve()
    return p.relative_to(r).as_posix() if p.is_relative_to(r) else str(p)


class Project:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            # Before its lock file is made beside it.
            raise Refused(f"no project file {self.path}")
        record(self.path)
        # The open `whole` blocks: each one's tags, its journal's note and the scans it last noted.
        self._steps: list[list[Any]] = []
        with self._lock():
            raw = self.path.read_bytes()
        self.data = _parse(raw)
        # The file as this object first read it, then as each of its commits
        # wrote it; None once another writer has been in between.
        self._own: str | None = _digest(raw)

    @classmethod
    def create(
        cls,
        path: str | os.PathLike[str],
        raw_root: str,
        kind: Kind = "lamino",
        xanes: bool = False,
    ) -> Project:
        path = Path(path).resolve()
        if path.exists():
            raise Refused(f"{path} exists")
        if is_under(path.parent, Path(raw_root)):
            raise Refused(f"work directory {path.parent} is under the raw root")
        path.parent.mkdir(parents=True, exist_ok=True)
        _write(
            path,
            ProjectFile(
                project=Meta(raw_root=raw_root),
                geometry=Geometry(kind=kind),
                energy=Energy() if xanes else None,
                recon=dict(RECIPE),
            ),
        )
        return cls(path)

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> Project:
        """Project `path` as a user opens it: the marks no commit has read of
        its scans whose files read now recorded (`Scan.marks`), so deleting
        those files later loses none; left to a later open while a job of it
        runs, which may be an earlier version's that refuses a file holding
        them. Jobs and checks construct `Project`."""
        project = cls(path)
        found = read_marks(project.work_dir / s.h5 for s in project.data.scan if marks_unread(s, project.work_dir))
        if any(r.marks is not None for r in found.values()) and not _job_runs(project):
            try:
                project.commit(lambda f: None)
            except OSError as e:
                # Every reader takes marks no commit read: the next commit records them.
                print(f"{project.path}: its scans' marks are not recorded ({e.strerror or e}): its next commit records them", file=sys.stderr)
        return project

    def as_read(self) -> Project:
        """This project as one read of its file finds it, for one that asks
        many things of one state of the file: its `reload` reads nothing
        more, and nothing is committed through it."""
        return _AsRead(self)

    @property
    def work_dir(self) -> Path:
        return self.path.parent

    @property
    def raw_root(self) -> Path:
        return Path(self.data.project.raw_root)

    @property
    def revision(self) -> int:
        return self.data.project.revision

    def reload(self) -> ProjectFile:
        # Under the lock: Windows refuses to replace a file another handle has open.
        with self._lock():
            self.data = self._read()
        return self.data

    def commit(self, mutation: Callable[[ProjectFile], None], files: Mapping[Path, Path] | None = None) -> ProjectFile:
        """Apply `mutation` to the file as it is now on disk.

        Concurrent committers serialize on the lock, and each one rereads, so
        none overwrites another's change and revisions never repeat.

        `files` are the files the mutation's record names, each by the
        scratch file (`artifacts.staged`) holding its new content: they take
        their places once the record has passed its checks, and what was
        there is back if it is not written.
        """
        with self._lock():
            before = self.digest()
            new = self._commit(mutation, files or {})
            self._own = self.digest() if self._own == before else None
            return new

    def digest(self) -> str:
        """The project file's content now, as a digest."""
        return _digest(self.path.read_bytes())

    def untouched(self) -> str | None:
        """The file's digest when none but this object has written it since
        it first read it; None when another has."""
        with self._lock():
            return self._own if self.digest() == self._own else None

    def _commit(self, mutation: Callable[[ProjectFile], None], files: Mapping[Path, Path]) -> ProjectFile:
        cur = self._read()
        was = cur.model_copy(deep=True)
        mutation(cur)
        put_ = {os.path.abspath(k): v for k, v in files.items()}
        # Read apart but what this commit puts, which this process wrote: any other may be damaged.
        asked = [
            (s, Path(at))
            for s in cur.scan
            if (at := os.path.abspath(self.work_dir / s.h5)) not in put_ and marks_unread(s, self.work_dir)
        ]
        found = read_marks(p for _, p in asked)
        for s in cur.scan:
            # A file this commit puts is read again, whatever the entry kept.
            if (at := os.path.abspath(self.work_dir / s.h5)) in put_:
                s.marks = _marks(put_[at])
        for s, p in asked:
            # A read that finds none leaves a statement: the file may go again.
            if (read := found[p].marks) is not None:
                s.marks = read
        cur.project.revision += 1
        new = ProjectFile.model_validate(cur.model_dump())
        _refuse_one_name(was, new)
        _refuse_one_file(was, new, self.work_dir)
        _refuse_band(was, new)
        gone = _replaced(was, new, self.work_dir, files)
        with ExitStack() as held:
            if files:
                keep = [*files, *gone]
                held.enter_context(restored(self.path, keep, self._recover, {"revision": new.project.revision}))
            for path, part in files.items():
                put(part, path)
            for path in gone:
                path.unlink()
            for step in self._steps:
                # Before it is written: a step killed in between wrote it or not.
                if (scans := _scans(new, step[0])) != step[2]:
                    step[1]({"scans": scans})
                    step[2] = scans
            _write(self.path, new)
        self.data = new
        return new

    @contextmanager
    def whole(self, tags: Iterable[str], files: Iterable[Path]) -> Iterator[None]:
        """A step of several commits, done or not at all: unless the block
        ends, the scans `tags` are back as it found them, there or not, and
        so is each of `files` (`artifacts.restored`). A scan another has
        written since the step last did is left as that one wrote it."""
        tags = list(tags)
        found = _scans(self.reload(), tags)
        # A commit of the step may replace a scan's file under another name.
        theirs = [self.work_dir / s["h5"] for s in found.values() if s is not None]
        with restored(self.path, [*files, *theirs], self.reload, {"scans": found}) as note:
            step = [tags, note, found]
            self._steps.append(step)
            try:
                yield
            finally:
                self._steps.remove(step)

    def _recover(self) -> None:
        """Under the lock."""
        # `_write`'s, of a committer killed before its rename: the lock's holder is the one writer.
        for tmp in self.path.parent.glob(f".{glob.escape(self.path.name)}.*.tmp"):
            tmp.unlink(missing_ok=True)
        recover(self.path, self._landed, self._undo)

    def _landed(self, notes: list[dict[str, Any]]) -> bool | None:
        """Whether the commit that left `notes` wrote its record; None for a `whole`."""
        at = notes[0].get("revision")
        return None if at is None else self._read().project.revision >= at

    def _undo(self, notes: list[dict[str, Any]]) -> None:
        """Under the lock: the scans a `whole` that left `notes` found, back,
        where they are as it wrote them."""
        if "scans" not in notes[0]:
            return
        now = self._read()
        # A note of an earlier version lacks the fields added since: each as this version dumps it.
        noted = [{t: s and Scan.model_validate(s).model_dump(mode="json") for t, s in n["scans"].items()} for n in notes]
        mine = {
            t: old
            for t, old in noted[0].items()
            if (cur := _scans(now, [t])[t]) != old and any(n[t] == cur for n in noted)
        }
        # Left as another wrote it since, its marks maybe read from a file the
        # step put: read again from the file at its h5 now, put back or
        # another's, or one a stat cannot tell; with none there, what the step
        # found at that h5 (the record of a file gone before it). A stated
        # value stays: the commit reads its file where it may be back, and
        # keeps it where that finds none.
        def want(old: dict[str, Any] | None, cur: Scan) -> Marks | None:
            if cur.marks is not None and cur.marks.stated:
                return cur.marks
            if holds_file(self.work_dir / cur.h5) is not False:
                return None
            return Scan.model_validate(old).marks if old is not None and old["h5"] == cur.h5 else None

        theirs = {
            t: w
            for t, old in noted[0].items()
            if t not in mine
            and (cur := _scans(now, [t])[t]) not in (None, old)
            and (w := want(old, Scan.model_validate(cur))) != Scan.model_validate(cur).marks
        }

        def back(f: ProjectFile) -> None:
            for t, old in mine.items():
                cur = f.find_scan(t)
                if old is None:
                    f.scan.remove(cur)
                elif cur is None:
                    f.scan.append(Scan.model_validate(old))
                else:
                    f.scan[f.scan.index(cur)] = Scan.model_validate(old)
            for t, marks in theirs.items():
                f.find_scan(t).marks = marks

        if mine or theirs:
            self._commit(back, {})

    def _read(self) -> ProjectFile:
        return _parse(self.path.read_bytes())

    @contextmanager
    def _lock(self) -> Iterator[None]:
        # A side file: the atomic rename replaces project.toml's inode.
        with locks.locked(self.path.with_name(self.path.name + ".lock")):
            # Every holder first: none reads or writes over what a killed one left half done.
            self._recover()
            yield


class _AsRead(Project):
    def __init__(self, project: Project):
        self.path, self._steps = project.path, []
        self.data = project.reload()

    def reload(self) -> ProjectFile:
        return self.data

    def commit(self, mutation: Callable[[ProjectFile], None], files: Mapping[Path, Path] | None = None) -> ProjectFile:
        raise TypeError("a project as read commits nothing")


def _job_runs(project: Project) -> bool:
    """Whether a job of `project` is queued or running, as far as can be told."""
    from tomo_pal import jobs  # which reads project files through this module

    try:
        return any(st.active for st in jobs.list_(project))
    except OSError:  # a job's state unread: it may run
        return True


def _scans(f: ProjectFile, tags: Iterable[str]) -> dict[str, dict[str, Any] | None]:
    """Each of scans `tags` as a journal notes it, None for none."""
    return {t: (s := f.find_scan(t)) and s.model_dump(mode="json") for t in tags}


def _parse(raw: bytes) -> ProjectFile:
    return ProjectFile.model_validate(tomllib.loads(raw.decode()))


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write(path: Path, data: ProjectFile) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        tomli_w.dump(data.model_dump(mode="json", exclude_none=True), f)
        f.flush()
        os.fsync(f.fileno())
    locks.replace(tmp, path)
    # Windows opens no directory to fsync.
    if not hasattr(os, "O_DIRECTORY"):
        return
    dfd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


if __name__ == "__main__":
    _serve()
