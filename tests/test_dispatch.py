import errno
import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from conftest import GPU
from pydantic import ValidationError
from test_jobs import until

from tomo_pal import Refused, TomoPalError, _core, artifacts, calls, dispatch, gpus, locks, remote
from tomo_pal.ops import registry
from tomo_pal.ops.registry import (
    LAMINO,
    REGISTRY,
    TOMO,
    InPath,
    OptInPath,
    OptOutPath,
    OutPath,
    OutputParams,
    Params,
    Result,
    build,
)


def _log(project):
    return [json.loads(x) for x in dispatch.log_path(project).read_text().splitlines()]


class WriteParams(OutputParams):
    out: OutPath


class WriteResult(Result):
    path: str


def _write(ctx, p):
    """Write a marker file."""
    with open(p.out, "w") as f:
        f.write("x")
    return WriteResult(path=p.out, artifacts=[p.out])


@pytest.fixture
def write_op(monkeypatch):
    o = build("test.write", cost="instant", params=WriteParams, result=WriteResult, fn=_write)
    monkeypatch.setitem(REGISTRY, o.name, o)
    return o


def test_every_outcome_is_logged(project, write_op):
    dispatch.run("log.tail", {}, project=project, caller="cli")
    with pytest.raises(ValidationError):
        dispatch.run("log.tail", {"n": 0}, project=project, caller="mcp")
    with pytest.raises(TomoPalError):
        dispatch.run("no.such", {}, project=project, caller="gui")
    with pytest.raises(Refused):
        dispatch.run("test.write", {"out": "/etc/x"}, project=project, caller="cli")
    log = _log(project)
    assert [(e["op"], e["status"], e["caller"]) for e in log] == [
        ("log.tail", "ok", "cli"),
        ("log.tail", "invalid", "mcp"),
        ("no.such", "error", "gui"),
        ("test.write", "refused", "cli"),
    ]
    assert all(e["tomoxide"] and "elapsed_s" in e for e in log)


def test_output_paths_resolve_under_the_work_dir(project, write_op):
    r = dispatch.run("test.write", {"out": "a/../m.txt"}, project=project, caller="cli")
    assert r.path == str(project.work_dir / "m.txt")
    assert _log(project)[-1]["params"]["out"] == r.path
    with pytest.raises(Refused, match="exists"):
        dispatch.run("test.write", {"out": "m.txt"}, project=project, caller="cli")
    dispatch.run("test.write", {"out": "m.txt", "overwrite": True}, project=project, caller="cli")


@pytest.mark.parametrize(
    "out, what",
    [
        ("project.toml", "the project file"),
        ("a/../project.toml.lock", "the project file's lock"),
        ("log.jsonl", "the call log"),
        (".import.lock", "the import lock"),
        ("jobs/x/state.json", "in the jobs' directory"),
        ("jobs", "in the jobs' directory"),
        ("calls/x.json", "in the calls' directory"),
    ],
)
def test_the_programs_own_records_are_no_ops_output(project, write_op, out, what):
    before = project.path.read_bytes()
    for overwrite in (False, True):
        with pytest.raises(Refused, match=f"out: .* is {what}$"):
            dispatch.run("test.write", {"out": out, "overwrite": overwrite}, project=project, caller="cli")
    assert project.path.read_bytes() == before and not (project.work_dir / "jobs").exists()
    assert [e["status"] for e in _log(project)] == ["refused"] * 2


def test_raw_root_inside_work_dir_is_still_read_only(tmp_path, write_op):
    from tomo_pal.project import Project

    work = tmp_path / "w"
    p = Project.create(work / "project.toml", str(work / "raw"))
    with pytest.raises(Refused, match="raw root"):
        dispatch.run("test.write", {"out": "raw/x"}, project=p, caller="cli")


def test_registration_requires_output_params():
    class P(Params):
        out: OutPath

    with pytest.raises(TypeError, match="OutputParams"):
        build("test.bad", cost="instant", params=P, result=Result, fn=_write)


class NamedParams(OutputParams):
    tag: str
    out: OptOutPath = None


def test_no_out_is_a_link_that_loops(project, write_op):
    # Its real path is still a link: the write would put a file in its place, and a series' name through the loop
    # would open that file.
    wd = project.work_dir
    try:
        (wd / "y.h5").symlink_to(wd / "artifacts/q_stack.h5")
    except OSError:
        pytest.skip("no links here")
    (wd / "artifacts").mkdir(exist_ok=True)
    (wd / "artifacts/q_stack.h5").symlink_to(wd / "y.h5")
    # Which of the two the real path stops at is the platform's: Windows's stops at the other.
    with pytest.raises(Refused, match=r"out: .*y\.h5 (leads to .*q_stack\.h5, which )?is a link that loops: no call writes over one$"):
        dispatch.run("test.write", {"out": "y.h5"}, project=project, caller="mcp")
    # Nor a file under one.
    (wd / "d").symlink_to(wd / "d")
    said = f"out: {wd / 'd/x.h5'} is under {wd / 'd'}, a link that loops: no call writes there"
    with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
        dispatch.run("test.write", {"out": "d/x.h5"}, project=project, caller="mcp")
    if os.name == "nt":  # nor under a junction, Windows's link of a folder, which islink does not tell
        # mklink, as _winapi.CreateJunction makes none to a folder not there.
        subprocess.run(["cmd", "/c", "mklink", "/J", str(wd / "j"), str(wd / "j")], capture_output=True, check=True)
        said = f"out: {wd / 'j/x.h5'} is under {wd / 'j'}, a link that loops: no call writes there"
        with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
            dispatch.run("test.write", {"out": "j/x.h5"}, project=project, caller="mcp")


def test_no_file_an_op_writes_beside_its_outs_lands_on_a_series_file(project, monkeypatch):
    # align.curve_loop writes artifacts/<new_tag>_rounds.h5 beside its out, as the link there leads.
    art = project.work_dir / "artifacts"
    art.mkdir(exist_ok=True)
    (art / "s_stack.h5").write_bytes(b"stack")
    try:
        (art / "l_rounds.h5").symlink_to(art / "s_stack.h5")
    except OSError:
        pytest.skip("no links here")
    then = "move away any link to it, or give test.beside other names"
    # Handed resolved, as the curve ops hand theirs, or as named; or so named by its tag.
    for beside, said in (
        (lambda p, project: [dispatch.write_target(project, "artifacts/l_rounds.h5")],
         f"{art / 's_stack.h5'} is named, case aside, as energy.stack's file of a series: {then}"),
        (lambda p, project: [art / "l_rounds.h5"],
         f"{art / 'l_rounds.h5'} is {art / 's_stack.h5'}, named, case aside, as energy.stack's file of a series: {then}"),
        (lambda p, project: [dispatch.write_target(project, "artifacts/a_chem_fit_wl_rounds.h5")],
         f"{art / 'a_chem_fit_wl_rounds.h5'} is named, case aside, as chem.fit's file of a series: {then}"),
    ):
        o = build("test.beside", cost="instant", params=WriteParams, result=WriteResult, fn=_write,
                  also_writes=lambda p, project, beside=beside: ([], beside(p, project)))
        monkeypatch.setitem(REGISTRY, o.name, o)
        for overwrite in (False, True):
            with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
                dispatch.run("test.beside", {"out": "o.h5", "overwrite": overwrite}, project=project, caller="mcp")
    assert (art / "s_stack.h5").read_bytes() == b"stack" and not (art / "a_chem_fit_wl_rounds.h5").exists()
    # A link made after its submit leaves a job's writes as they were, which the lock checks list on every submit.
    o = build("test.beside", cost="instant", params=WriteParams, result=WriteResult, fn=_write,
              also_writes=lambda p, project: ([], [dispatch.write_target(project, "artifacts/g_rounds.h5")]))
    monkeypatch.setitem(REGISTRY, o.name, o)
    p = dispatch.validate(o, {"out": "o2.h5"}, project)
    (art / "z_stack.h5").symlink_to(art / "g_rounds.h5")
    assert str((art / "g_rounds.h5").resolve()) in dispatch.writes(o, p, project)


class _SeriesWriteParams(WriteParams):
    series: str


def test_a_file_in_a_series_folder_is_no_series_file_by_its_name(project, monkeypatch):
    # chem.place's artifacts/<series>_repeats/<series>_repeat_<repeat>.h5: series a's repeat b_stack, named as a stack.
    beside = project.work_dir / "artifacts/a_repeats/a_repeat_b_stack.h5"
    o = build("test.beside", cost="instant", params=_SeriesWriteParams, result=WriteResult, fn=_write,
              also_writes=lambda p, project: ([], [beside]))
    monkeypatch.setitem(REGISTRY, o.name, o)
    dispatch.validate(o, {"series": "a", "out": "o.h5"}, project)


@pytest.mark.parametrize("raw", ["", "_raw"])
def test_a_chem_shift_views_file_an_earlier_build_left_is_written_over_as_chem_shifts(project, monkeypatch, raw):
    views = registry.series_file(project, "a", f"chem_shift{raw}_views")
    o = build("test.views", cost="instant", params=_SeriesWriteParams, result=WriteResult, fn=_write,
              also_writes=lambda p, project: ([], [views]))
    monkeypatch.setitem(REGISTRY, o.name, o)
    views.parent.mkdir()
    planes = {k: np.zeros((2, 2)) for k in ("slice", "slice_contact", "xz", "xz_contact", "above")}
    artifacts.save_h5(views, {"series": "a", "corrected": not raw, "views_at": [0, 0]}, **planes)
    dispatch.validate(o, {"series": "a", "out": "o.h5", "overwrite": True}, project)
    # Of another series, or short of a plane, it is none of series a's.
    for meta, held in (({"series": "b", "corrected": not raw, "views_at": [0, 0]}, planes), ({"series": "a", "corrected": not raw, "views_at": [0, 0]}, {"slice": planes["slice"]})):
        artifacts.save_h5(views, meta, **held)
        with pytest.raises(Refused, match=f"^{re.escape(str(views))} is not chem.shift's file of series a"):
            dispatch.validate(o, {"series": "a", "out": "o.h5", "overwrite": True}, project)
    # A meta that is no text, as another program's file may hold.
    artifacts.save_h5(views, {}, **planes)
    with h5py.File(views, "r+") as f:
        f.attrs["meta"] = 3
    with pytest.raises(Refused, match=f"^{re.escape(str(views))} is not chem.shift's file of series a"):
        dispatch.validate(o, {"series": "a", "out": "o.h5", "overwrite": True}, project)


def test_omitted_output_path_takes_the_default_name(project, monkeypatch):
    o = build(
        "test.named",
        cost="instant",
        params=NamedParams,
        result=WriteResult,
        fn=_write,
        default_out=lambda p, _: {"out": f"{p.tag}.h5"},
    )
    monkeypatch.setitem(REGISTRY, o.name, o)
    r = dispatch.run("test.named", {"tag": "a"}, project=project, caller="mcp")
    assert r.path == str(project.work_dir / "a.h5")
    assert _log(project)[-1]["params"]["out"] == r.path
    with pytest.raises(Refused, match="exists"):
        dispatch.run("test.named", {"tag": "a"}, project=project, caller="mcp")
    with pytest.raises(Refused, match="outside"):
        dispatch.run("test.named", {"tag": "../x"}, project=project, caller="mcp")
    with pytest.raises(Refused, match=r"out: .* is named, case aside, as energy\.stack's file of a series: give another name"):
        dispatch.run("test.named", {"tag": "artifacts/x_stack"}, project=project, caller="mcp")
    said = f"out: {project.work_dir / 'artifacts/x_particles.h5'} is named, case aside, as chem.particles' file of a series: give another name"
    with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
        dispatch.run("test.named", {"tag": "artifacts/x_particles"}, project=project, caller="mcp")
    r = dispatch.run("test.named", {"tag": "a", "out": "b.h5"}, project=project, caller="mcp")
    assert r.path == str(project.work_dir / "b.h5")


# The trees no write may land on a series' file in: each item one thing in a work dir, made or not.
TREE = {
    "arts": lambda w: (w / "arts").symlink_to(w / "artifacts", target_is_directory=True),
    "a": lambda w: (w / "artifacts/a_stack.h5").write_bytes(b"a"),
    "b": lambda w: (w / "artifacts/b_stack.h5").symlink_to(w / "out/b.h5"),
    "b there": lambda w: (w / "out/b.h5").write_bytes(b"b"),
    "loop": lambda w: (w / "artifacts/c_stack.h5").symlink_to(w / "artifacts/c_stack.h5"),
    "notes": lambda w: (w / "artifacts/notes.h5").symlink_to(w / "out/n.h5"),
    "x": lambda w: (w / "x.h5").symlink_to(w / "artifacts/d_stack.h5"),
    "hard": lambda w: os.link(w / "artifacts/a_stack.h5", w / "out/h.h5") if (w / "artifacts/a_stack.h5").exists() else None,
    "outl": lambda w: ((w / "outl").symlink_to(w / "out", target_is_directory=True),
                       (w / "artifacts/k_stack.h5").symlink_to(w / "outl/k.h5")),
    "y": lambda w: ((w / "y.h5").symlink_to(w / "artifacts/q_stack.h5"), (w / "artifacts/q_stack.h5").symlink_to(w / "y.h5")),
}
OUTS = ("plain.h5", "artifacts/new_stack.h5", "artifacts/notes2.h5", "arts/e_stack.h5", "out/b.h5", "out/n.h5", "x.h5",
        "artifacts/a_stack.h5", "out/h.h5", "artifacts/c_stack.h5", "artifacts/s_Stack.H5", "ARTIFACTS/f_stack.h5",
        "out/k.h5", "y.h5")
# Unrelated to any series' file in every tree: never refused.
FREE = {"plain.h5", "artifacts/notes2.h5", "out/n.h5"}


def _built(w: Path, tree: list[str]) -> Path:
    (w / "artifacts").mkdir(parents=True, exist_ok=True)
    (w / "out").mkdir()
    for name in tree:
        TREE[name](w)
    return w


def _unbuilt(w: Path) -> None:
    import shutil

    for p in (w / "arts", w / "outl", w / "x.h5", w / "y.h5", *(w / "artifacts").iterdir()):
        if p.is_symlink() or p.is_file():
            p.unlink()
    shutil.rmtree(w / "out")


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


# A series' file's name as the reference reads it, apart from the code it checks.
_SERIES_NAME = re.compile("|".join(fnmatch.translate(f"*_{k}.h5") for k in registry.SERIES_FILES), re.IGNORECASE)


def _lands_on_a_series_file(w: Path, out: str) -> bool:
    """Whether writing `out` as artifacts.written does, onto its real path,
    changes what a series' name in w/artifacts opens: the reference the
    dispatcher's refusals are checked against, by doing it."""
    target = Path(os.path.realpath(w / out))
    target.parent.mkdir(parents=True, exist_ok=True)
    names = {e.name for e in (w / "artifacts").iterdir() if _SERIES_NAME.match(e.name)}
    if os.path.samefile(target.parent, w / "artifacts") and _SERIES_NAME.match(target.name):
        names.add(target.name)
    before = {n: _read(w / "artifacts" / n) for n in names}
    part = target.with_name(f".{target.name}.part")
    part.write_bytes(b"marker")
    os.replace(part, target)
    return any(_read(w / "artifacts" / n) != before[n] for n in names)


def test_no_write_lands_on_a_series_file(project, tmp_path):
    import itertools
    import shutil

    try:
        os.symlink(tmp_path, tmp_path / "probe")
    except OSError:
        pytest.skip("no links here")
    wd = project.work_dir
    for made in itertools.product((False, True), repeat=len(TREE)):
        tree = [name for name, on in zip(TREE, made) if on]
        _built(wd, tree)
        for out in OUTS:
            try:
                dispatch.write_target(project, out, "out", series=True)
                said = registry.series_file_of(project, wd / out)
            except Refused as e:
                said = str(e)
            lands = _lands_on_a_series_file(_built(tmp_path / "done", tree), out)
            shutil.rmtree(tmp_path / "done")
            assert said is not None or not lands, f"{out} in {tree} lands on a series' file, unrefused"
            assert said is None or out not in FREE, f"{out} in {tree} refused: {said}"
        _unbuilt(wd)


def test_no_write_lands_on_a_series_file_through_an_artifacts_not_made_yet(project, tmp_path):
    # artifacts/ missing, or a link to a directory there or not made yet: a write makes it where it leads.
    import shutil

    def made(w: Path, art: str) -> Path:
        w.mkdir(parents=True, exist_ok=True)
        if os.path.islink(w / "artifacts"):
            (w / "artifacts").unlink()
        shutil.rmtree(w / "artifacts", ignore_errors=True)
        shutil.rmtree(w / "store", ignore_errors=True)
        if art != "missing":
            (w / "artifacts").symlink_to("store", target_is_directory=True)
        if art == "link":
            (w / "store").mkdir()
        return w

    try:
        os.symlink(tmp_path, tmp_path / "probe")
    except OSError:
        pytest.skip("no links here")
    wd = project.work_dir
    for art in ("missing", "link", "broken"):
        made(wd, art)
        for out in ("artifacts/s_stack.h5", "store/s_stack.h5", "ARTIFACTS/s_stack.h5", "plain.h5", "store/notes.h5"):
            try:
                dispatch.write_target(project, out, "out", series=True)
                said = registry.series_file_of(project, wd / out)
            except Refused as e:
                said = str(e)
            done = made(tmp_path / "done", art)
            target = Path(os.path.realpath(done / out))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"marker")
            lands = os.path.isdir(done / "artifacts") and any(
                _SERIES_NAME.match(e.name) and _read(e) == b"marker" for e in (done / "artifacts").iterdir())
            shutil.rmtree(done)
            assert said is not None or not lands, f"{out} with artifacts/ {art} lands on a series' file, unrefused"
            assert said is None or "s_stack" in out, f"{out} refused: {said}"


def test_no_out_is_a_hard_link_of_a_series_file(project, monkeypatch):
    # A write in place, as h5py's "w", empties the file both names open.
    art = project.work_dir / "artifacts"
    art.mkdir(exist_ok=True)
    (art / "s_stack.h5").write_bytes(b"stack")
    try:
        os.link(art / "s_stack.h5", project.work_dir / "h.h5")
    except OSError:
        pytest.skip("no hard links here")
    said = f"out: {project.work_dir / 'h.h5'} is {art / 's_stack.h5'}, named, case aside, as energy.stack's file of a series: give another name"
    with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
        dispatch.write_target(project, "h.h5", "out", series=True)
    # A short name (FAT, SMB) opens the file as one link: told by its inode, as st_nlink counts it not.
    stat = os.stat

    def one_link(path, *a, **k):
        st = stat(path, *a, **k)
        return SimpleNamespace(**{k: getattr(st, k) for k in dir(st) if k.startswith("st_")} | {"st_nlink": 1})

    monkeypatch.setattr(os, "stat", one_link)
    with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
        dispatch.write_target(project, "h.h5", "out", series=True)


def test_an_artifacts_entry_gone_since_its_listing_opens_nothing(project, monkeypatch):
    # Windows stats an entry in DirEntry.inode(): one removed since the listing raises there.
    art = project.work_dir / "artifacts"
    art.mkdir(exist_ok=True)
    (project.work_dir / "o.h5").write_bytes(b"o")

    class Gone:
        name, path = "g_stack.h5", str(art / "g_stack.h5")

        def is_symlink(self):
            return False

        def inode(self):
            raise FileNotFoundError(2, "The system cannot find the file specified", self.path)

    class Listing(list):
        def __enter__(self):
            return iter(self)

        def __exit__(self, *_):
            return False

    listing = os.scandir
    def scandir(path="."):
        return Listing([Gone()]) if isinstance(path, (str, os.PathLike)) and Path(path) == art else listing(path)

    monkeypatch.setattr(os, "scandir", scandir)
    assert registry.series_file_why(project, project.work_dir / "o.h5") is None


def test_a_short_name_windows_expands_to_a_series_file_is_told_as_a_name(project, monkeypatch):
    # Its realpath gives artifacts\\S_STAC~1.H5 as the long name it is, which no link leads to.
    art = project.work_dir / "artifacts"
    art.mkdir(exist_ok=True)
    (art / "s_stack.h5").write_bytes(b"stack")
    short, realpath = art / "S_STAC~1.H5", os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p, **k: str(art / "s_stack.h5") if Path(p) == short else realpath(p, **k))
    said = f"{short} is {art / 's_stack.h5'}, named, case aside, as energy.stack's file of a series: give another name"
    assert registry.series_file_why(project, short) == said


def test_a_series_name_given_through_a_link_to_the_work_directory_is_told_as_a_name(project, tmp_path):
    # As /home/u/proj for /data/proj: no link to move away, but a name to give.
    try:
        (tmp_path / "alias").symlink_to(project.work_dir, target_is_directory=True)
    except OSError:
        pytest.skip("no links here")
    (project.work_dir / "artifacts").mkdir(exist_ok=True)
    out = tmp_path / "alias/artifacts/x_stack.h5"
    said = f"out: {out} is named, case aside, as energy.stack's file of a series: give another name"
    with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
        dispatch.write_target(project, out, "out", series=True)


def test_series_file_of_takes_an_artifacts_that_loops_as_holding_none(tmp_path, monkeypatch):
    try:
        (tmp_path / "artifacts").symlink_to(tmp_path / "artifacts")
    except OSError:
        pytest.skip("no links here")
    listing = os.scandir

    def as_windows(path="."):  # which tells the loop by EINVAL, not ELOOP
        if isinstance(path, (str, os.PathLike)) and Path(path) == tmp_path / "artifacts":
            raise OSError(errno.EINVAL, "Invalid argument", str(path))
        return listing(path)

    monkeypatch.setattr(os, "scandir", as_windows)
    assert registry.series_file_why(SimpleNamespace(work_dir=tmp_path), tmp_path / "plain.h5") is None


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="a mode refuses no listing here")
def test_an_artifacts_not_to_be_listed_refuses_every_out(tmp_path):
    art = tmp_path / "artifacts"
    art.mkdir()
    art.chmod(0o300)
    try:
        why = registry.series_file_why(SimpleNamespace(work_dir=tmp_path), tmp_path / "out/y.h5")
    finally:
        art.chmod(0o700)
    assert why == f"{tmp_path / 'out/y.h5'} cannot be told from a series' file: artifacts/ could not be listed (Permission denied): make it listable"


class BoundParams(OutputParams):
    tag: str
    level: int | None = None  # default: the project's recon.level
    out: OptOutPath = None


def test_bind_freezes_project_defaults_before_naming_the_output(project, monkeypatch):
    def bind(p, project):
        return p if p.level is not None else p.model_copy(update={"level": project.data.recon["level"]})

    o = build(
        "test.bound",
        cost="instant",
        params=BoundParams,
        result=WriteResult,
        fn=_write,
        default_out=lambda p, _: {"out": f"{p.tag}_{p.level}.h5"},
        bind=bind,
    )
    project.commit(lambda f: f.recon.update(level=1))
    p = dispatch.validate(o, {"tag": "a"}, project)
    assert (p.level, p.out) == (1, str(project.work_dir / "a_1.h5"))
    # A job validates its stored params again when it starts.
    project.commit(lambda f: f.recon.update(level=2))
    again = dispatch.validate(o, p.model_dump(mode="json"), project)
    assert (again.level, again.out) == (1, p.out)


class ReadParams(OutputParams):
    src: InPath
    more: OptInPath = None  # default: the file `src` names
    out: OptOutPath = None


def test_bind_reads_its_inputs_from_the_work_directory_and_what_it_fills_in_is_resolved(project, tmp_path, monkeypatch):
    def bind(p, project):
        return p if p.more is not None else p.model_copy(update={"more": Path(p.src).read_text()})

    o = build(
        "test.read",
        cost="instant",
        params=ReadParams,
        result=WriteResult,
        fn=_write,
        default_out=lambda p, _: {"out": f"{Path(p.more).stem}.out"},
        bind=bind,
    )
    wd = project.work_dir
    (wd / "a.txt").write_text("b.txt")
    (wd / "b.txt").touch()
    monkeypatch.chdir(tmp_path)
    p = dispatch.validate(o, {"src": "a.txt"}, project)
    assert (p.src, p.more, p.out) == (str(wd / "a.txt"), str(wd / "b.txt"), str(wd / "b.out"))
    (wd / "a.txt").write_text("c.txt")
    with pytest.raises(Refused, match=r"more: .*[/\\]c\.txt does not exist"):
        dispatch.validate(o, {"src": "a.txt"}, project)


def _noop(ctx, p):
    """Nothing."""
    return Result()


def test_an_op_of_one_kind_is_refused_in_a_project_of_the_other(project, monkeypatch):
    o = build("test.lamino", cost="instant", params=Params, result=Result, fn=_noop, kinds=LAMINO)
    monkeypatch.setitem(REGISTRY, o.name, o)
    dispatch.run("test.lamino", {}, project=project, caller="cli")
    dispatch.run("project.workflow", {"kind": "tomo", "xanes": False}, project=project, caller="cli")
    with pytest.raises(Refused, match="test.lamino is for a lamino project; this one is tomo"):
        dispatch.run("test.lamino", {}, project=project, caller="cli")
    lamino = {n for n, o in REGISTRY.items() if o.kinds == LAMINO} - {o.name}
    assert lamino == {
        "raw.tilt_flow",
        "align.rings",
        "align.tilt_scan",
        "align.roll_apply",
        "align.roll_scan",
        "align.geometry_loop",
        "chem.place",
        "chem.repeats",
        "chem.correct",
        "chem.shift",
    }
    assert {n for n, o in REGISTRY.items() if o.kinds == TOMO} == {"align.center_estimate", "align.center_halves"}


def test_registration_requires_default_out_for_an_optional_output():
    with pytest.raises(TypeError, match="default_out"):
        build("test.bad", cost="instant", params=NamedParams, result=Result, fn=_write)


def test_registration_refuses_scans_naming_no_params_field():
    with pytest.raises(TypeError, match=r"scans names no params field \['tag'\]"):
        build("test.bad", cost="instant", params=Params, result=Result, fn=_write, scans=("tag",))


def test_registration_refuses_a_job_op_that_does_not_state_the_scans_it_reads():
    with pytest.raises(TypeError, match="a job op states the scans it reads"):
        build("test.bad", cost="job", params=Params, result=Result, fn=_write)
    assert all(o.scans is not None for o in REGISTRY.values())


def test_registration_refuses_a_path_marker_inside_a_union():
    class P(OutputParams):
        out: OutPath | None = None

    with pytest.raises(TypeError, match="hides its path marker"):
        build("test.bad", cost="instant", params=P, result=Result, fn=_write)


def test_gpu_lock_is_exclusive():
    held = threading.Event()
    release = threading.Event()

    def holder():
        with dispatch.gpu_lock([3], 1.0):
            held.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    try:
        with pytest.raises(Refused, match="GPU 3 is busy"):
            with dispatch.gpu_lock([3], 0.1):
                pass
    finally:
        release.set()
        t.join()
    with dispatch.gpu_lock([3], 0.1) as n:
        assert n == 3


def test_a_gpu_lock_takes_a_free_gpu_of_its_cards_spreading_before_sharing():
    (locks.gpu_dir() / "gpu3.slots").write_text("2\n", encoding="utf-8")
    with ExitStack() as held:
        took = [held.enter_context(dispatch.gpu_lock([3, 5], 0.1)) for _ in range(3)]
        assert took == [3, 5, 3]
        with pytest.raises(Refused, match=r"GPUs 3, 5 are busy \(3: pid \d+; 5: pid \d+\)"):
            with dispatch.gpu_lock([3, 5], 0.1):
                pass
        with dispatch.free_gpu([3, 5]) as n:
            assert n is None
    with dispatch.free_gpu([3, 5]) as n, dispatch.free_gpu([3, 5]) as m:
        assert (n, m) == (3, 5)


def test_gpu_slots_let_that_many_hold_a_gpu():
    slots = locks.gpu_dir() / "gpu3.slots"
    slots.write_text("2\n", encoding="utf-8")
    with dispatch.gpu_lock([3], 0.1), dispatch.gpu_lock([3], 0.1):
        assert dispatch.gpu_busy(3)
        with pytest.raises(Refused, match="GPU 3 is busy"):
            with dispatch.gpu_lock([3], 0.1):
                pass
    assert not dispatch.gpu_busy(3)
    slots.unlink()
    with dispatch.gpu_lock([3], 0.1):
        assert dispatch.gpu_busy(3)
        with pytest.raises(Refused, match="GPU 3 is busy"):
            with dispatch.gpu_lock([3], 0.1):
                pass


@pytest.mark.skipif(os.name == "nt", reason="POSIX owners and modes")
def test_the_runtime_dir_is_this_users_alone(project, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    d = tmp_path / "tomo-pal"
    # One made open by an older version is closed.
    d.mkdir(mode=0o777)
    d.chmod(0o777)
    assert locks.runtime_dir() == d and d.stat().st_mode & 0o777 == 0o700
    # Another user's, as in a shared /tmp.
    with monkeypatch.context() as m:
        m.setattr(os, "getuid", lambda: d.stat().st_uid + 1)
        with pytest.raises(TomoPalError, match="tomo-pal is not a directory of this user's"):
            locks.runtime_dir()
        remote.show(project, "x", {}, None)  # nothing shown, nothing raised
    d.rmdir()
    d.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    (tmp_path / "elsewhere").mkdir()
    with pytest.raises(TomoPalError, match="tomo-pal is not a directory of this user's"):
        locks.runtime_dir()


@pytest.mark.skipif(os.name == "nt", reason="POSIX owners")
def test_the_runtime_dir_in_a_shared_tmp_is_each_users_own(tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    # The first user's.
    mine = locks.runtime_dir()
    assert mine.parent == tmp_path and mine.stat().st_mode & 0o777 == 0o700
    # A second user is not sent to it: only a directory of their own name made by another is refused.
    other = os.getuid() + 1
    monkeypatch.setattr(os, "getuid", lambda: other)
    (tmp_path / f"tomo-pal-{other}").mkdir()
    with pytest.raises(TomoPalError, match=rf"tomo-pal-{other} is not a directory of this user's"):
        locks.runtime_dir()
    assert mine.name != f"tomo-pal-{other}"


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX modes, as a user they bind")
def test_a_gpu_lock_directory_this_user_may_not_make_is_refused_saying_who_makes_it(tmp_path, monkeypatch):
    theirs = tmp_path / "lock"
    theirs.mkdir(mode=0o555)
    d = theirs / "tomo-pal"
    monkeypatch.setenv("TOMO_PAL_GPU_LOCK_DIR", str(d))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    said = rf"{d} cannot be made \(Permission denied\).*`install -d -m 1777 {d}`.*`d {d} 1777 root root -`.*TOMO_PAL_GPU_LOCK_DIR"
    # Every way to the locks says it; none falls to a directory of this user's or to one slot.
    for ask in (locks.gpu_dir, lambda: dispatch.gpu_slots(1), lambda: dispatch.gpu_busy(1)):
        with pytest.raises(TomoPalError, match=said):
            ask()
    with pytest.raises(TomoPalError, match=said):
        with dispatch.gpu_lock([1], 0.1):
            pass
    assert os.listdir(tmp_path) == ["lock"]


@pytest.mark.parametrize("platform", [
    pytest.param("posix", marks=pytest.mark.skipif(os.name == "nt", reason="POSIX owners")),
    "nt",
])
def test_the_gpu_lock_directory_named_is_the_one_used_on_every_platform(tmp_path, monkeypatch, platform):
    named = tmp_path / "shared" / "tomo-pal"
    monkeypatch.setenv("TOMO_PAL_GPU_LOCK_DIR", str(named))
    monkeypatch.setattr(locks, "os", SimpleNamespace(**{**vars(os), "name": platform}))
    # Where the default would be this user's own: no /var/lock.
    monkeypatch.setattr(locks, "GPU_DIR", str(tmp_path / "none" / "tomo-pal"))
    monkeypatch.setattr(locks.subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", ""))
    with pytest.raises(TomoPalError, match=f"{re.escape(str(named))} cannot be made"):
        locks.gpu_dir()
    named.parent.mkdir()
    assert locks.gpu_dir() == named and named.is_dir()


def test_a_gpu_lock_folder_made_on_windows_is_every_users_to_write_in(tmp_path, monkeypatch):
    named = tmp_path / "ProgramData" / "tomo-pal"
    named.parent.mkdir()
    monkeypatch.setenv("TOMO_PAL_GPU_LOCK_DIR", str(named))
    monkeypatch.setattr(locks, "os", SimpleNamespace(**{**vars(os), "name": "nt"}))
    ran, answer = [], [subprocess.CompletedProcess([], 5, "", "Access is denied.")]

    def icacls(argv, **kw):
        ran.append(argv)
        return answer[0]

    monkeypatch.setattr(locks.subprocess, "run", icacls)
    grant = ["icacls", str(named), "/grant", "*S-1-5-32-545:(OI)(CI)M"]
    said = rf"{re.escape(str(named))} cannot be opened to every user \(Access is denied.\).*`icacls {re.escape(str(named))} /grant"
    with pytest.raises(TomoPalError, match=said):
        locks.gpu_dir()
    # Removed, for the next call to make and grant.
    assert (ran, named.exists()) == ([grant], False)
    answer[0] = subprocess.CompletedProcess([], 0, "", "")
    assert locks.gpu_dir() == named and named.is_dir()
    # One there already is left as it is: its locks say what they need.
    assert locks.gpu_dir() == named and ran == [grant, grant]


@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root writes any file")
@pytest.mark.parametrize("platform", [
    pytest.param("posix", marks=pytest.mark.skipif(os.name == "nt", reason="POSIX owners")),
    "nt",
])
def test_a_gpu_lock_this_user_may_not_write_is_refused_saying_what_it_needs(monkeypatch, platform):
    lock = dispatch.gpu_lock_path(3)
    lock.write_text("")
    lock.chmod(0o444)
    monkeypatch.setattr(locks, "os", SimpleNamespace(**{**vars(os), "name": platform}))
    fix = (
        f"an administrator runs `icacls {lock.parent} /grant *S-1-5-32-545:(OI)(CI)M /T`"
        if platform == "nt"
        else f"its owner runs `chmod 666 {lock}` or removes it"
    )
    said = rf"{re.escape(str(lock))} is not this user's to write .*every user takes the locks in {re.escape(str(lock.parent))}; {re.escape(fix)}"
    for ask in (lambda: dispatch.gpu_busy(3), lambda: dispatch.gpu_lock([3], 0.1).__enter__()):
        with pytest.raises(Refused, match=said):
            ask()
    # What an op raises while it holds a GPU is its own.
    lock.chmod(0o644)
    with pytest.raises(PermissionError, match="the op's own"):
        with dispatch.gpu_lock([3], 0.1):
            raise PermissionError("the op's own")


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes and links")
def test_the_gpu_locks_are_the_machines_and_follow_no_link(tmp_path, monkeypatch):
    d = locks.gpu_dir()
    # Not where a logout removes them under a detached job, nor one per session.
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert locks.gpu_dir() == d and d.stat().st_mode & 0o1777 == 0o1777
    assert locks.GPU_DIR == "/var/lock/tomo-pal"
    old = os.umask(0o077)
    try:
        with dispatch.gpu_lock([3], 0.1):
            assert (d / "gpu3.lock").stat().st_mode & 0o777 == 0o666
    finally:
        os.umask(old)
    # Every user writes in it: a lock may be a link another planted.
    victim = tmp_path / "victim"
    victim.write_text("kept")
    (d / "gpu3.lock").unlink()
    (d / "gpu3.lock").symlink_to(victim)
    with pytest.raises(TomoPalError, match="gpu3.lock is a link, not a lock"):
        with dispatch.gpu_lock([3], 0.1):
            pass
    assert victim.read_text() == "kept"


def _gpu(ctx, p):
    """Record the GPUs it ran under."""
    ctx.progress(0.0, ", ".join(map(str, ctx.gpus)))
    return Result()


def _count(ctx, p):
    """Count to 3, firing the cancel at 1."""
    for i in range(3):
        ctx.progress(i / 3, str(i))
        if i == 1:
            ctx.cancel.cancel()
    return Result()


def test_a_fired_cancel_stops_the_op_at_its_next_progress_call(project, monkeypatch):
    o = build("test.count", cost="interactive", params=Params, result=Result, fn=_count)
    monkeypatch.setitem(REGISTRY, o.name, o)
    seen, cancel = [], _core.CancelToken()
    with pytest.raises(dispatch.Cancelled):
        dispatch.run(
            "test.count", {}, project=project, caller="gui", progress=lambda f, m: seen.append(m), cancel=cancel
        )
    assert seen == ["0", "1"] and cancel.is_cancelled()
    assert _log(project)[-1]["status"] == "cancelled"


def test_a_gpu_op_on_a_core_without_cuda_is_refused(project, monkeypatch):
    o = build("test.gpu", cost="interactive", params=Params, result=Result, fn=_gpu, gpu=True)
    monkeypatch.setitem(REGISTRY, "test.gpu", o)
    monkeypatch.setattr(_core, "cuda_enabled", lambda: False)
    with pytest.raises(Refused, match="test.gpu runs on an NVIDIA GPU; this core is built without CUDA"):
        dispatch.run("test.gpu", {}, project=project, caller="cli")
    assert _log(project)[-1]["status"] == "refused"


@pytest.mark.gpu
def test_a_gpu_op_runs_only_on_a_gpu_the_project_names(project, monkeypatch):
    def fn(ctx, p):
        """Record its GPU, and run GPU work."""
        _core.median3d(np.zeros((4, 4, 4), np.float32), None, 3)
        return _gpu(ctx, p)

    o = build("test.gpu", cost="interactive", params=Params, result=Result, fn=fn, gpu=True)
    monkeypatch.setitem(REGISTRY, "test.gpu", o)
    seen = []
    run = lambda: dispatch.run(  # noqa: E731
        "test.gpu", {}, project=project, caller="cli", progress=lambda f, m: seen.append(m)
    )
    run()
    assert seen == [str(GPU)]
    project.commit(lambda f: setattr(f.gpu, "cards", [GPU + 2]))
    said = rf"test.gpu runs on a GPU; this process's CUDA runs on GPU {GPU}, none of the project's GPUs \[{GPU + 2}\]"
    with pytest.raises(Refused, match=said):
        run()
    assert seen == [str(GPU)]
    # GPU work no op holds a GPU for is refused, as it would run on one no lock keeps.
    with pytest.raises(TomoPalError, match="GPU work runs in a GPU op, on the GPU the op holds"):
        _core.median3d(np.zeros((4, 4, 4), np.float32), None, 3)


def test_a_process_cuda_shows_no_device_works_on_none():
    # tomoxide's own list falls back to device 0, which is none here.
    env = {k: v for k, v in os.environ.items() if k != "TOMOXIDE_CUDA_DEVICES"} | {"CUDA_VISIBLE_DEVICES": ""}
    code = "from tomo_pal import _core, dispatch; print(_core.cuda_devices(), dispatch.process_gpus())"
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, encoding="utf-8", check=True)
    assert run.stdout.split() == ["[]", "[]"]


def test_a_gpu_is_the_machines_card_whatever_cuda_numbers_it(project, masked, monkeypatch):
    # What a lock and the project's numbers name: the card, not CUDA's index.
    assert dispatch.process_gpus() == [2]
    assert [gpus.card(d) for d in range(3)] == [2, 0, None]
    assert (gpus.device(2), gpus.device(0)) == (0, 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    with pytest.raises(Refused, match="GPU 1 is hidden from this process by CUDA_VISIBLE_DEVICES=2,0"):
        gpus.device(1)
    with pytest.raises(Refused, match=r"no GPU 3: this machine's are \[0, 1, 2\]"):
        gpus.device(3)
    seen, locked = [], []

    def fn(ctx, p):
        """Record the GPU it ran under and the locks held, once its call's record names the GPU."""
        assert until(lambda: [c.gpu for c in calls.list_(project)] == [2])
        locked.append(sorted(x.name for x in locks.gpu_dir().iterdir()))
        return _gpu(ctx, p)

    o = build("test.gpu", cost="interactive", params=Params, result=Result, fn=fn, gpu=True)
    monkeypatch.setitem(REGISTRY, "test.gpu", o)
    project.commit(lambda f: setattr(f.gpu, "cards", [2]))
    dispatch.run("test.gpu", {}, project=project, caller="cli", progress=lambda f, m: seen.append(m))
    # Its tomoxide work on CUDA's device 0.
    assert (seen, locked, masked) == (["2"], [["gpu2.lock"]], [[0]])
    project.commit(lambda f: setattr(f.gpu, "cards", [0]))
    with pytest.raises(Refused, match=r"this process's CUDA runs on GPU 2, none of the project's GPUs \[0\]"):
        dispatch.run("test.gpu", {}, project=project, caller="cli")


def test_gpu_work_with_a_cpu_way_takes_the_ops_gpu_else_one_free_now_else_none(project, masked):
    ctx = dispatch.Context(project, "cli", lambda f, m: None, _core.CancelToken())
    with ctx.spare_gpu() as on:
        # Card 2, CUDA's device 0.
        assert on and dispatch.gpu_busy(2) and masked == [[0]]
    assert not dispatch.gpu_busy(2)
    with dispatch.gpu_lock([2], 0), ctx.spare_gpu() as on:
        assert not on and masked == [[0]]
    # A GPU op's: in the block the dispatcher entered for it.
    ctx.gpus = [2]
    with ctx.spare_gpu() as on:
        assert on and not dispatch.gpu_busy(2) and masked == [[0]]


def test_a_call_cancelled_as_it_waits_for_its_gpu_stops_waiting(project, masked, monkeypatch):
    # A job waits for its GPUs before its op runs (test_jobs).
    o = build("test.gpu", cost="interactive", params=Params, result=Result, fn=_gpu, gpu=True)
    monkeypatch.setitem(REGISTRY, "test.gpu", o)
    cancel, raised = _core.CancelToken(), []

    def call():
        try:
            dispatch.run("test.gpu", {}, project=project, caller="cli", cancel=cancel)
        except BaseException as e:
            raised.append(e)

    with dispatch.gpu_lock([2], 0):
        t = threading.Thread(target=call)
        t.start()
        assert until(lambda: calls.list_(project))
        # Waiting, it holds none.
        assert calls.list_(project)[0].gpu is None
        calls.cancel_call(project, calls.list_(project)[0].id)
        t.join(5)
        assert not t.is_alive()
    t.join()
    assert [type(e) for e in raised] == [dispatch.Cancelled]
    assert _log(project)[-1]["status"] == "cancelled"


def test_a_gpu_op_of_a_process_on_several_devices_takes_the_first_free(project, masked, monkeypatch):
    monkeypatch.setattr(dispatch._core, "cuda_devices", lambda: [1, 0])
    dispatch.process_gpus.cache_clear()
    assert (dispatch.process_gpus(), dispatch.allowed_gpus(project)) == ([0, 2], [0, 2])
    o = build("test.gpu", cost="interactive", params=Params, result=Result, fn=_gpu, gpu=True)
    monkeypatch.setitem(REGISTRY, "test.gpu", o)
    seen = []
    run = lambda: dispatch.run(  # noqa: E731
        "test.gpu", {}, project=project, caller="cli", progress=lambda f, m: seen.append(m), gpu_wait_s=0.1
    )
    run()
    with dispatch.gpu_lock([0], 0):
        run()
        with dispatch.gpu_lock([2], 0), pytest.raises(Refused, match="GPUs 0, 2 are busy"):
            run()
    # Card 0 is CUDA's device 1.
    assert (seen, masked) == (["0", "2"], [[1], [0]])
    project.commit(lambda f: setattr(f.gpu, "cards", [2]))
    run()
    assert seen[-1] == "2"


def test_a_gpu_job_runs_on_the_gpus_its_process_holds_and_its_cuda_runs_on(project, masked, monkeypatch):
    monkeypatch.setattr(dispatch._core, "cuda_devices", lambda: [1, 0])
    dispatch.process_gpus.cache_clear()
    o = build("test.gpu", cost="job", params=Params, result=Result, fn=_gpu, gpu=True, scans=())
    monkeypatch.setitem(REGISTRY, "test.gpu", o)
    project.commit(lambda f: setattr(f.gpu, "cards", [0, 2]))
    seen = []
    dispatch.run_job("test.gpu", {}, project=project, caller="cli", gpus=[2, 0], progress=lambda f, m: seen.append(m))
    assert (seen[:1], masked) == (["on GPUs 2, 0"], [[0, 1]])
    with pytest.raises(Refused, match=r"its job's GPU 2; this process's CUDA runs on \[0, 2\]"):
        dispatch.run_job("test.gpu", {}, project=project, caller="cli", gpus=[2])
    with pytest.raises(Refused, match=r"runs on the project's GPUs \[0, 2\]; its job holds none"):
        dispatch.run_job("test.gpu", {}, project=project, caller="cli")
    project.commit(lambda f: setattr(f.gpu, "cards", [0]))
    with pytest.raises(Refused, match=r"runs on the project's GPUs \[0\]; its job holds \[2, 0\]"):
        dispatch.run_job("test.gpu", {}, project=project, caller="cli", gpus=[2, 0])


@pytest.mark.gpu
def test_a_process_under_a_mask_names_the_card_it_runs_on():
    """Each card alone, then all in reverse: the driver's answer, in a child."""
    n = len(gpus.cards())
    code = "from tomo_pal import dispatch; print(dispatch.process_gpus())"
    env = {k: v for k, v in os.environ.items() if k not in ("TOMOXIDE_CUDA_DEVICES", "CUDA_VISIBLE_DEVICES")}
    masks = [(str(i), "0", i) for i in range(n)] + [(",".join(map(str, reversed(range(n)))), "0", n - 1)]
    for mask, device, card in masks:
        e = {**env, "CUDA_VISIBLE_DEVICES": mask, "TOMOXIDE_CUDA_DEVICES": device}
        out = subprocess.run([sys.executable, "-c", code], env=e, capture_output=True, text=True, check=True).stdout
        assert out.strip() == str([card]), mask


def test_an_mcp_or_cli_interactive_call_is_listed_while_it_runs(project, held, monkeypatch):
    recorded, recording = [], calls.recording

    def spy(p, op, caller, *rest):
        recorded.append((op, caller))
        return recording(p, op, caller, *rest)

    monkeypatch.setattr(calls, "recording", spy)
    gui = held(project, "gui")
    h = held(project, "mcp")
    assert until(lambda: [(c.op, c.caller, c.progress, c.message) for c in calls.list_(project)]
                 == [("test.hold", "mcp", 0.5, "holding")])
    h.release.set()
    h.join(10)
    assert h.raised is None and calls.list_(project) == []
    assert list(calls.calls_dir(project).iterdir()) == []
    # The GUI's own call is on its status bar, an instant op over at once.
    dispatch.run("log.tail", {}, project=project, caller="mcp")
    gui.release.set()
    gui.join(10)
    assert recorded == [("test.hold", "mcp")]


def test_a_cancel_asked_through_its_record_stops_the_call(project, held):
    h = held(project, "cli")
    assert until(lambda: calls.list_(project))
    calls.cancel_call(project, calls.list_(project)[0].id)
    h.join(10)
    assert isinstance(h.raised, dispatch.Cancelled)
    assert _log(project)[-1]["status"] == "cancelled" and calls.list_(project) == []
    with pytest.raises(Refused, match="no call x in progress"):
        calls.cancel_call(project, "x")


@pytest.mark.parametrize("ends", ["cancelled", "unrecorded"])
def test_a_call_that_raises_leaves_none_of_its_files(project, held, monkeypatch, ends):
    if ends == "unrecorded":
        def full(d, rec):
            (d / f"{rec.id}.tmp").write_text("")
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(calls, "_write", full)
    h = held(project, "mcp")
    if ends == "cancelled":
        assert until(lambda: calls.list_(project))
        calls.cancel_call(project, calls.list_(project)[0].id)
    h.join(10)
    assert isinstance(h.raised, dispatch.Cancelled if ends == "cancelled" else OSError)
    # Before any listing removes what a gone call left.
    assert list(calls.calls_dir(project).iterdir()) == []


def test_a_scratch_files_journal_is_removed_as_its_block_ends_where_an_open_file_is_not(project, monkeypatch):
    held, wait, try_, unlock, unlink = set(), locks._wait, locks._try, locks._unlock, os.unlink

    def waiting(f):
        wait(f)
        held.add(f.name)

    def trying(f):
        ok = try_(f)
        if ok:
            held.add(f.name)
        return ok

    def unlocking(f):
        unlock(f)
        held.discard(f.name)

    def windows(path, *a, **kw):
        # Windows removes no file a handle has open.
        if os.fspath(path) in held:
            raise PermissionError(13, "The process cannot access the file", os.fspath(path))
        unlink(path, *a, **kw)

    for name, f in [("_wait", waiting), ("_try", trying), ("_unlock", unlocking)]:
        monkeypatch.setattr(locks, name, f)
    monkeypatch.setattr(os, "unlink", windows)
    with artifacts.staged(project.work_dir / "a.h5") as part:
        part.write_bytes(b"half")
        assert sorted(p.suffix for p in project.work_dir.iterdir() if p.name.startswith(".")) == [".h5", ".scratch"]
    assert [p.name for p in project.work_dir.iterdir() if p.name.startswith(".")] == []


def test_a_scratch_file_that_cannot_be_removed_yet_is_left_to_its_journal(project, monkeypatch):
    from tomo_pal.project import Project

    unlink, pinned = Path.unlink, []

    def held_open(path, missing_ok=False):
        # Windows, while the op's writer still has it open.
        if path in pinned:
            raise PermissionError(13, "The process cannot access the file", str(path))
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", held_open)
    journals = lambda: list(project.work_dir.glob(".project.toml.*.scratch"))  # noqa: E731
    with pytest.raises(RuntimeError, match="the op's own"):
        with artifacts.staged(project.work_dir / "a.h5") as part:
            part.write_bytes(b"half")
            pinned.append(part)
            raise RuntimeError("the op's own")
    assert part.exists() and journals()
    Project(project.path)
    assert part.exists() and journals()
    pinned.clear()
    Project(project.path)
    assert not part.exists() and journals() == []


def test_the_record_of_a_call_whose_process_is_gone_is_removed(project):
    script = (
        "import sys, time\n"
        "from tomo_pal import _core, calls\n"
        "from tomo_pal.project import Project\n"
        "with calls.recording(Project(sys.argv[1]), 'test.hold', 'mcp', _core.CancelToken(), None):\n"
        "    print('in', flush=True)\n"
        "    time.sleep(60)\n"
    )
    p = subprocess.Popen([sys.executable, "-c", script, str(project.path)], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline() == "in\n"
        assert [c.op for c in calls.list_(project)] == ["test.hold"]
    finally:
        p.kill()
        p.wait()
    assert calls.list_(project) == []
    assert list(calls.calls_dir(project).iterdir()) == []


def test_a_cancel_asked_as_its_call_ends_is_removed_with_its_files(project, held, monkeypatch):
    h = held(project, "cli")
    assert until(lambda: calls.list_(project))
    touch = Path.touch

    def ended_first(path, *args, **kw):
        # The call ends between the cancel's check and its file.
        h.release.set()
        h.join(10)
        touch(path, *args, **kw)

    with monkeypatch.context() as m:
        m.setattr(Path, "touch", ended_first)
        calls.cancel_call(project, calls.list_(project)[0].id)
    assert h.raised is None and list(calls.calls_dir(project).iterdir())
    assert calls.list_(project) == []
    assert list(calls.calls_dir(project).iterdir()) == []


_KILLED_CALL = """
import os, sys
from tomo_pal import _core, calls, locks
from tomo_pal.project import Project

def die(*_):
    os._exit(9)

if sys.argv[2] == "as it starts":
    locks.replace = die
else:
    remove = calls._remove
    calls._remove = lambda d, cid, *s: (remove(d, cid, *s), "json" in s and die())
with calls.recording(Project(sys.argv[1]), "test.hold", "mcp", _core.CancelToken(), None):
    pass
"""


@pytest.mark.parametrize("at", ["as it starts", "as it ends"])
def test_the_files_a_call_killed_without_its_record_leaves_are_removed(project, at):
    assert subprocess.run([sys.executable, "-c", _KILLED_CALL, str(project.path), at]).returncode == 9
    assert list(calls.calls_dir(project).iterdir())
    assert calls.list_(project) == []
    assert list(calls.calls_dir(project).iterdir()) == []


def test_a_call_whose_lock_a_listing_took_before_it_did_is_listed(project, monkeypatch):
    made, taken, entered, done = (threading.Event() for _ in range(4))
    wait, try_, unlock = locks._wait, locks._try, locks._unlock

    def maker():
        return threading.current_thread().name == "maker"

    def waiting(f):
        # The call has made its lock and not locked it yet as the listing takes it.
        if maker() and not made.is_set():
            made.set()
            taken.wait(10)
        wait(f)

    def trying(f):
        ok = try_(f)
        if ok and not maker():
            taken.set()
        return ok

    def unlocking(f):
        unlock(f)
        # The call locks it as the listing lets it go, and goes on before the listing does.
        if taken.is_set() and not maker():
            entered.wait(10)

    monkeypatch.setattr(locks, "_wait", waiting)
    monkeypatch.setattr(locks, "_try", trying)
    monkeypatch.setattr(locks, "_unlock", unlocking)

    def make():
        with calls.recording(project, "test.hold", "mcp", _core.CancelToken(), None):
            entered.set()
            done.wait(10)

    t = threading.Thread(target=make, name="maker")
    t.start()
    try:
        assert made.wait(10)
        assert calls.list_(project) == []
        assert entered.is_set()
        assert [c.op for c in calls.list_(project)] == ["test.hold"]
    finally:
        done.set()
        t.join(10)
    assert calls.list_(project) == []


def _nothing(ctx, p):
    """Nothing."""
    return Result()


def test_reads_refuses_naming_the_file_its_op_could_not_tell_its_reads_from(project):
    from tomo_pal.project import Scan

    project.commit(lambda f: f.scan.append(Scan(tag="f", kind="fly", raw="fly/F", h5="h5/f_bin2.h5", bin=2)))
    o = REGISTRY["energy.apply"]
    p = o.params.model_construct(tag="f", new_tag="n")
    # The scan's file is gone, then cut short.
    path = project.work_dir / "h5/f_bin2.h5"
    with pytest.raises(Refused, match=rf"scan f: {re.escape(str(path))} does not exist"):
        dispatch.reads(o, p, project)
    path.parent.mkdir()
    path.write_bytes(b"\x89HDF\r\n\x1a\n")
    with pytest.raises(Refused, match=rf"{re.escape(str(path))} is not a scan's h5 file \(.*Unable to"):
        dispatch.reads(o, p, project)

    def fn(p, project):
        return {}["exchange/theta"]

    for told in ({"reads": fn, "scans": ()}, {"scans": fn}):
        o = build("test.reads", cost="job", params=Params, result=Result, fn=_nothing, **told)
        with pytest.raises(Refused, match=r"test.reads: what it reads cannot be told \(KeyError: 'exchange/theta'\)"):
            dispatch.reads(o, Params(), project)


def test_a_short_call_from_elsewhere_than_the_gui_is_shown_on_it(project, monkeypatch, run_job):
    shown = []
    monkeypatch.setattr(remote, "show", lambda project, op, params, r: shown.append((op, params)))
    for cost in ("instant", "interactive", "job"):
        o = build(f"test.{cost}", cost=cost, params=Params, result=Result, fn=_nothing, scans=())
        monkeypatch.setitem(REGISTRY, o.name, o)
    for caller in ("gui", "mcp", "cli"):
        for cost in ("instant", "interactive"):
            dispatch.run(f"test.{cost}", {}, project=project, caller=caller)
    # A job's end reaches the GUI through its state.
    run_job(project, "test.job", {})
    assert shown == [("test.instant", {}), ("test.interactive", {})] * 2


def test_the_op_log_reads_whole_lines_and_skips_a_line_cut_short(project):
    with open(dispatch.log_path(project), "w", encoding="utf-8") as f:
        f.write('{"op": "a"}\nnot json\n{"op": "b"}\n{"op": "c", "sta')
    assert [e["op"] for e in dispatch.log_entries(project)] == ["a", "b"]
    assert [e["op"] for e in dispatch.run("log.tail", {}, project=project, caller="cli").entries][:2] == ["a", "b"]

