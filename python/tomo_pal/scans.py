"""A project scan as the analysis ops read it: its file, angles and stack."""

from __future__ import annotations

import re
import threading
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import h5py
import numpy as np

from tomo_pal import Refused, _core, dxchange
from tomo_pal.artifacts import in_place
from tomo_pal.project import Group, Marks, Project, ProjectFile, Scan, marks_unread, read_marks


MOVED = dxchange.MOVED


def moved_mark(path: Path) -> dict | None:
    """Scan file `path`'s move mark (`dxchange.moved_mark`); None: its frames
    are the original ones."""
    try:
        with h5py.File(path, "r") as f:
            return dxchange.moved_mark(f)
    except dxchange.UNREADABLE as e:
        # h5py's own names no file.
        raise Refused(f"{path} is not a scan's h5 file ({e})") from e


def moved_from(path: Path) -> str | None:
    """The scan whose frames scan file `path`'s were moved from, by a curve or
    to the reference magnification; None: they are the original frames."""
    m = moved_mark(path)
    return None if m is None else m["source"]


def refuse_made_from(project: Project, tag: str, writes: Collection[str] = ()) -> None:
    """Refused while another scan's frames were made from scan `tag`'s
    (`marks`), but for one of `writes`, which the same call makes
    again: each reads them again by `tag` to be made again (energy.apply,
    the curve ops, energy.light), so no call puts other frames there."""
    others = [s for s in project.reload().scan if s.tag != tag and s.tag not in writes]
    made = [t for t, m in marks(project, others).items() if tag in m.made_from]
    if made:
        raise Refused(f"scan {tag} keeps the frames {', '.join(made)} {'was' if len(made) == 1 else 'were'} made from: name another scan")


def marks(project: Project, of: Iterable[Scan]) -> dict[str, Marks]:
    """`known_marks`; none where those are unknown."""
    return {t: Marks() if m is None else m for t, m in known_marks(project, of).items()}


def known_marks(project: Project, of: Iterable[Scan]) -> dict[str, Marks | None]:
    """What the file of each of scans `of` has its marks say (`Scan.marks`),
    by tag: as a commit read them; else as they say now, all read at once
    (`read_marks`), refused for a file that does not read or a move mark no
    scan wrote; None where no commit read them and the file is gone."""
    of = list(of)
    # Not read at a commit, or stated while the file was gone: the file's marks.
    unread = {s.tag: project.work_dir / s.h5 for s in of if marks_unread(s, project.work_dir)}
    found = read_marks(unread.values())
    out: dict[str, Marks | None] = {}
    for s in of:
        if s.tag not in unread:
            out[s.tag] = s.marks
        elif (r := found[path := unread[s.tag]]).why is not None:
            raise Refused(f"{path} is not a scan's h5 file ({r.why})")
        else:
            # A read that finds none leaves a statement, as a commit does.
            out[s.tag] = s.marks if r.marks is None else r.marks
    return out


def find(project: Project, tag: str) -> tuple[Scan, Path]:
    """Scan `tag` as the project file has it now, and its h5."""
    s = project.reload().find_scan(tag)
    if s is None:
        raise Refused(f"no scan {tag}")
    return s, file(project, s)


def file(project: Project, s: Scan) -> Path:
    """Scan `s`'s h5, which every op that opens one takes from here: refused
    where the file is gone."""
    path = project.work_dir / s.h5
    if not path.exists():
        raise Refused(f"scan {s.tag}: {path} does not exist")
    return path


@contextmanager
def rewritten(project: Project, tag: str) -> Iterator[Path]:
    """Scan `tag`'s file, to write in place what a reconstruction of it is
    made of, as every such write takes it: the scan's final volume is
    dropped first, as a scan whose file is written again has none, and the
    file states its angles again once written (`dxchange.conform`)."""
    s, path = find(project, tag)
    if s.final is not None:

        def unmade(f: ProjectFile) -> None:
            if (now := f.find_scan(tag)) is None:
                raise Refused(f"no scan {tag}")
            now.final = None

        project.commit(unmade)
    yield in_place(path)
    dxchange.conform(path)


def final(project: Project, tag: str) -> Path:
    """Scan `tag`'s final volume as the project file names it now."""
    s = project.reload().find_scan(tag)
    if s is None:
        raise Refused(f"no scan {tag}")
    return final_of(project, s)


def final_of(project: Project, s: Scan) -> Path:
    """Scan `s`'s final volume, which every reader of one takes from here:
    refused while it names none, or the file is gone or no longer one."""
    if s.final is None:
        raise Refused(f"scan {s.tag} has no final volume: make it with recon.run, or name one with recon.adopt")
    path = project.work_dir / s.final
    if not path.is_file():
        raise Refused(f"scan {s.tag}'s final volume {path} does not exist")
    if why := why_not_final(path, s):
        raise Refused(f"scan {s.tag}'s final volume {path} {why}: make it again with recon.run, or name one with recon.adopt")
    return path.resolve()


def submitted_final(project: Project, s: Scan, path: str | None) -> Path:
    """Scan `s`'s final volume as a job reads it: `path`, the one recorded
    at its submit, else the one the project records now (`final_of`), which
    a submit records; refused where `path` no longer exists or is no final
    volume of `s`."""
    if path is None:
        return final_of(project, s)
    at = project.work_dir / path
    if not at.is_file():
        raise Refused(f"scan {s.tag}'s final volume {at}, recorded at the submit, does not exist")
    if why := why_not_final(at, s):
        raise Refused(f"scan {s.tag}'s final volume {at}, recorded at the submit, {why}")
    return at.resolve()


def why_not_final(path: Path, s: Scan) -> str | None:
    """Why volume `path` is not one recon.run made of scan `s` whole, which
    is what a final volume is: its provenance names the scan, its bin and
    its file, every slice and every frame, and no binned copy. None when it
    is."""
    from tomo_pal.ops.volume import provenance  # it imports this module

    try:
        with h5py.File(path, "r") as f:
            d = f.get("exchange/data")
            if not isinstance(d, h5py.Dataset) or d.ndim != 3:
                return "holds no 3D exchange/data"
            depth = d.shape[0]
        prov = provenance(path)
    except OSError as e:
        return f"does not read: {e}"
    if prov.get("tag") != s.tag or prov.get("bin") != s.bin:
        made = f"scan {prov['tag']} at bin {prov.get('bin')}" if "tag" in prov else "no scan its provenance names"
        return f"is of {made}, not scan {s.tag} at bin {s.bin}"
    if "binned_from" in prov:
        return f"is a binned copy of {prov['binned_from']}"
    # By name: the project may have moved since; a file put under a name the
    # scan had before has no final recorded (refuse_record).
    if "source" in prov and re.split(r"[\\/]", str(prov["source"]))[-1] != Path(s.h5).name:
        return f"is of {prov['source']}, not scan {s.tag}'s file {s.h5}"
    if "z0" in prov:
        return f"holds {depth} of the volume's {prov['whole_depth']} slices"
    if prov.get("frames", "all") != "all":
        return f"is of the {prov['frames']} frames only"
    return None


def group_of(project: Project, scan: Scan) -> Group | None:
    return next((g for g in project.data.group if g.name == scan.group), None)


def theta_deg(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f["exchange/theta"][()].astype("f8")


@dataclass(frozen=True)
class Turn:
    """What a scan's angles cover."""

    nproj: int
    first_deg: float
    last_deg: float
    step_deg: float  # median
    step_spread_deg: float  # largest |step - median|
    kind: Literal["full", "half", "partial"]
    turn_index: int | None  # the projection at first + 360, if any
    warnings: list[str]


def turn(path: Path) -> Turn:
    t = theta_deg(path)
    if t.size < 2:
        raise Refused(f"{path}: {t.size} angles")
    d = np.diff(t)
    step = float(np.median(d))
    span = float(t[-1] - t[0])
    warnings = []
    if (d <= 0).any():
        warnings.append(f"angles do not increase at projection {int(np.argmax(d <= 0)) + 1}")
    spread = float(np.abs(d - step).max())
    if spread > step / 2:
        warnings.append(f"uneven steps: one is {spread:.3g} deg off the median {step:.3g}")

    # A turn is covered with or without its closing frame: span is 360 - step
    # (fly, endpoint excluded) or 360 (step scans repeat 0 deg at 360).
    def covers(r: float) -> bool:
        return min(abs(span - r), abs(span + step - r)) <= step / 2

    kind = "full" if covers(360) else "half" if covers(180) else "partial"
    hit = np.flatnonzero(np.abs(t - (t[0] + 360)) <= step / 2)
    return Turn(
        nproj=int(t.size),
        first_deg=float(t[0]),
        last_deg=float(t[-1]),
        step_deg=step,
        step_spread_deg=spread,
        kind=kind,
        turn_index=int(hit[0]) if hit.size else None,
        warnings=warnings,
    )


_lock = threading.Lock()
_cached: tuple[tuple[str, int, int], _core.Stack] | None = None


def stack(path: Path) -> _core.Stack:
    """The prepped stack of `path`, kept for the next op on the same file; one
    at a time, as a bin-2 stack is 4 GB."""
    global _cached
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    with _lock:
        if _cached is None or _cached[0] != key:
            _cached = None  # drop the old one before loading the next
            _cached = (key, _core.Stack(path))
        return _cached[1]
