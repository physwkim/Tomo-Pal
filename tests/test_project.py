import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import threading
import tomllib
from pathlib import Path

import h5py
import pytest
import tomli_w

from tomo_pal import Refused, _core, artifacts, dxchange, launch, locks, scans
from tomo_pal import project as project_file
from tomo_pal.project import RECIPE, Energy, Group, Marks, Project, Scan, ZBand

READER = [sys.executable, str(Path(__file__).with_name("marks_reader.py"))]


def _unread(project):
    """The project file as an earlier version left it, no scan's marks
    recorded, to a process that has read none of its scan files."""
    data = tomllib.loads(project.path.read_text(encoding="utf-8"))
    for s in data["scan"]:
        s.pop("marks", None)
    project.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    project_file._READ.clear()


def test_a_new_project_starts_from_the_recipe_and_tomoxide_reads_it_so(project):
    assert project.data.recon == RECIPE
    c = json.loads(_core.recipe_config(json.dumps(project.data.recon)))
    assert {k: c[k] for k in RECIPE} == RECIPE


def test_commit_roundtrips_and_bumps_revision(project):
    def add(f):
        f.group.append(Group(name="mountA"))
        f.scan.append(Scan(tag="s", kind="step", h5="s.h5", bin=2, group="mountA", center_px=1008.5))
        f.geometry.tilt_deg = 20.0

    project.commit(add)
    again = Project(project.path)
    assert again.revision == 1
    assert (again.data.scan[0].center_px, again.data.geometry.tilt_deg) == (1008.5, 20.0)
    assert again.work_dir == project.path.parent


def test_failed_mutation_writes_nothing(project):
    before = project.path.read_bytes()

    def bad(f):
        f.group.append(Group(name="g"))
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        project.commit(bad)
    assert project.path.read_bytes() == before


def test_a_commits_files_take_their_places_only_with_its_record(project, monkeypatch):
    old, new = project.work_dir / "old.h5", project.work_dir / "new.h5"
    old.write_bytes(b"old")
    files = lambda: {p.name: p.read_bytes() for p in project.work_dir.iterdir() if p.suffix == ".h5"}

    def commit(mutation):
        with artifacts.staged(old) as a, artifacts.staged(new) as b:
            a.write_bytes(b"replaced")
            b.write_bytes(b"made")
            project.commit(mutation, {old: a, new: b})

    def refuse(f):
        raise Refused("no")

    def full(path, data):
        raise OSError("disk full")

    with pytest.raises(Refused):
        commit(refuse)
    assert files() == {"old.h5": b"old"}
    with monkeypatch.context() as m:
        # After the files took their places.
        m.setattr(project_file, "_write", full)
        with pytest.raises(OSError):
            commit(lambda f: None)
    assert files() == {"old.h5": b"old"}
    assert project.reload().project.revision == 0
    commit(lambda f: None)
    assert files() == {"old.h5": b"replaced", "new.h5": b"made"}
    assert project.reload().project.revision == 1


def test_a_job_stopped_inside_a_commit_leaves_the_files_to_its_record(project, monkeypatch):
    old, write = project.work_dir / "old.h5", project_file._write
    old.write_bytes(b"old")

    def stopped(path, data):
        # The watchdog's, as the op's thread goes on to write.
        artifacts.discard()
        write(path, data)

    monkeypatch.setattr(project_file, "_write", stopped)
    with artifacts.staged(old) as part:
        part.write_bytes(b"new")
        project.commit(lambda f: None, {old: part})
    assert (old.read_bytes(), project.reload().project.revision) == (b"new", 1)


def _put(path, data):
    """As an op writes a file: beside it, then renamed to it."""
    with artifacts.written(path) as part:
        part.write_bytes(data)


def test_files_are_put_back_as_the_innermost_block_that_did_not_end_found_them(tmp_path):
    a, b, record = tmp_path / "a", tmp_path / "b", tmp_path / "record"
    a.write_bytes(b"0")
    undone = []
    back = lambda: artifacts.recover(record, lambda notes: None, lambda notes: undone.append(notes[0]))
    with artifacts.restored(record, [a, b], back, "outer"):
        with artifacts.written(a) as part:
            part.write_bytes(b"1")
        with pytest.raises(KeyError), artifacts.restored(record, [a, b], back, "inner"):
            with artifacts.written(a) as part:
                part.write_bytes(b"2")
            _put(b, b"2")
            raise KeyError
        assert (a.read_bytes(), b.exists(), undone) == (b"1", False, ["inner"])
        b.write_bytes(b"1")
    assert (a.read_bytes(), b.read_bytes(), undone) == (b"1", b"1", ["inner"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b"]


def test_a_step_that_does_not_end_leaves_a_file_another_made_under_its_own_files_number(project, capfd, monkeypatch):
    a, n = project.work_dir / "a.h5", project.work_dir / "n.h5"
    a.write_bytes(b"old")
    stat, freed = os.stat, {}

    def reusing(path, *args, **kw):
        # A filesystem that gives a new file the number of the one removed
        # before it, as ext4 does, once that one has no name left.
        st = stat(path, *args, **kw)
        was = freed.get(str(path))
        if was is None or any(stat(x).st_ino == was for x in project.work_dir.iterdir()):
            return st
        return os.stat_result((st.st_mode, was, *st[2:]))

    monkeypatch.setattr(artifacts.os, "stat", reusing)

    def other(path):
        freed[str(path)] = stat(path).st_ino
        path.unlink()
        path.write_bytes(b"theirs")

    with pytest.raises(KeyError), project.whole([], [a, n]):
        for path in (a, n):
            _put(path, b"first")
            _put(path, b"new")
        other(a)
        other(n)
        raise KeyError
    assert [x.read_bytes() for x in (a, n)] == [b"theirs", b"theirs"]
    err = capfd.readouterr().err
    assert [f"{x} was replaced since" in err for x in (a, n)] == [True, True]
    assert sorted(x.name for x in project.work_dir.iterdir() if x.name.startswith(".") and "lock" not in x.name) == []


def test_a_step_that_ends_on_a_missing_file_raises_that_and_puts_its_files_back(tmp_path):
    record, a = tmp_path / "record.toml", tmp_path / "a.h5"
    record.write_text("")
    a.write_bytes(b"found")
    back = lambda: artifacts.recover(record, lambda notes: None, lambda notes: None)
    with pytest.raises(FileNotFoundError, match="gone.h5"), artifacts.restored(record, [a], back):
        _put(a, b"new")
        open(tmp_path / "gone.h5", "rb")
    assert a.read_bytes() == b"found"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["a.h5", "record.toml"]


def test_a_step_that_does_not_end_leaves_a_file_another_replaced_since_it_wrote_it(project, capfd):
    a, b, n, m = (project.work_dir / f"{x}.h5" for x in "abnm")
    a.write_bytes(b"old")
    b.write_bytes(b"old")

    def other(path):
        # Another process's: not through this one's `put`.
        part = path.with_name("theirs")
        part.write_bytes(b"theirs")
        os.replace(part, path)

    with pytest.raises(KeyError), project.whole([], [a, b, n, m]):
        for path in (a, b, n):
            _put(path, b"new")
        other(a)
        other(n)
        other(m)
        raise KeyError
    # Its own are back as it found them; theirs are left, and said to be.
    assert [x.read_bytes() if x.exists() else None for x in (a, b, n, m)] == [b"theirs", b"old", b"theirs", b"theirs"]
    err = capfd.readouterr().err
    assert [f"{x} was replaced since" in err for x in (a, b, n, m)] == [True, False, True, True]
    assert sorted(x.name for x in project.work_dir.iterdir() if x.name.endswith((".kept", ".held"))) == []


def test_a_whole_step_that_does_not_end_leaves_the_scans_and_files_it_found(project):
    scan = lambda tag, bin: Scan(tag=tag, kind="fly", h5=f"{tag}.h5", bin=bin)
    project.commit(lambda f: f.scan.extend([scan("a", 2), scan("b", 2)]))
    a, n = project.work_dir / "a.h5", project.work_dir / "n.h5"
    a.write_bytes(b"old")

    def step():
        with project.whole(["a", "n"], [a, n]):
            a.unlink()
            _put(n, b"new")
            project.commit(lambda f: f.scan.__setitem__(0, scan("a", 4)))
            project.commit(lambda f: f.scan.extend([scan("n", 2), scan("c", 2)]))
            raise KeyError

    with pytest.raises(KeyError):
        step()
    # Not c, which is not the step's.
    assert [(s.tag, s.bin) for s in project.reload().scan] == [("a", 2), ("b", 2), ("c", 2)]
    assert a.read_bytes() == b"old" and not n.exists()
    at = project.revision
    with pytest.raises(KeyError), project.whole(["a", "n"], [a, n]):
        raise KeyError
    assert project.reload().project.revision == at


def test_a_scans_file_replaced_under_another_name_goes_with_the_commit_and_is_back_with_its_step(project):
    scan = lambda h5: Scan(tag="a", kind="fly", h5=h5, bin=2)
    a, b = project.work_dir / "a.h5", project.work_dir / "b.h5"
    a.write_bytes(b"old")
    project.commit(lambda f: f.scan.append(scan("a.h5")))

    def replace(to, part=project.work_dir / "part"):
        part.write_bytes(to.name.encode())
        project.commit(lambda f: f.scan.__setitem__(0, scan(to.name)), {to: part})

    with pytest.raises(KeyError), project.whole(["a"], [b]):
        replace(b)
        assert not a.exists()
        raise KeyError
    assert a.read_bytes() == b"old" and not b.exists() and project.reload().scan[0].h5 == "a.h5"
    replace(b)
    assert not a.exists() and b.read_bytes() == b"b.h5"
    assert sorted(x.name for x in project.work_dir.iterdir() if x.name != "project.toml.lock") == ["b.h5", "project.toml"]


# A process that replaces a.h5 and makes n.h5, with the scans that name them, and is killed at `sys.argv[2]`.
_KILLED = """
import os, sys
from pathlib import Path
from tomo_pal import artifacts
from tomo_pal import project as project_file
from tomo_pal.project import Project, Scan

project, at = Project(sys.argv[1]), sys.argv[2]
a, n = project.work_dir / "a.h5", project.work_dir / "n.h5"
write, unlink = project_file._write, Path.unlink

def die(*_):
    os._exit(9)

def written(path, data):
    write(path, data)
    die()

def commit(mutation):
    with artifacts.staged(a) as x, artifacts.staged(n) as y:
        x.write_bytes(b"new")
        y.write_bytes(b"new")
        project.commit(mutation, {a: x, n: y})

def both(f):
    f.scan[0].bin = 4
    f.scan.append(Scan(tag="n", kind="fly", h5="n.h5", bin=2))

if at == "as it begins":
    keep = artifacts._keep
    artifacts._keep = lambda path, old: keep(path, old) and die()
    commit(both)
if at == "before its record":
    project_file._write = die
    commit(both)
if at == "after its record":
    project_file._write = written
    commit(both)
with project.whole(["a", "n"], [a, n]):
    commit(both)
    if at == "in a step":
        die()
    if at == "in a step's commit":
        project_file._write = die
        commit(lambda f: f.scan.pop())
    if at == "held":
        print("held", flush=True)
        sys.stdin.read()
        raise KeyError
    Path.unlink = lambda self, **k: die() if self.suffix == ".kept" else unlink(self, **k)
"""


@pytest.mark.parametrize("at", ["as it begins", "before its record", "after its record", "in a step", "in a step's commit", "as a step ends"])
def test_what_a_killed_process_held_is_put_back_by_the_next_to_open_the_project(project, at):
    project.commit(lambda f: f.scan.append(Scan(tag="a", kind="fly", h5="a.h5", bin=2)))
    a, n = project.work_dir / "a.h5", project.work_dir / "n.h5"
    a.write_bytes(b"old")
    assert subprocess.run([sys.executable, "-c", _KILLED, str(project.path), at]).returncode == 9
    scans = [(s.tag, s.bin) for s in Project(project.path).data.scan]
    # The record tells which: the files are those it names.
    if at in ("after its record", "as a step ends"):
        assert (scans, a.read_bytes(), n.read_bytes()) == ([("a", 4), ("n", 2)], b"new", b"new")
    else:
        assert (scans, a.read_bytes(), n.exists()) == ([("a", 2)], b"old", False)
    assert not [p.name for p in project.work_dir.iterdir() if p.suffix in (".kept", ".held", ".scratch", ".tmp") or ".part" in p.name]


_STAGED = """
import sys
from pathlib import Path
from tomo_pal import artifacts
from tomo_pal.project import Project

project = Project(sys.argv[1])
with artifacts.staged(project.work_dir / "h5/a.h5") as part, artifacts.scratch(part.with_suffix(".toml")) as config:
    part.write_bytes(b"half")
    config.write_bytes(b"its")
    print(part.name, flush=True)
    sys.stdin.read()
"""


def test_the_scratch_files_of_a_killed_process_are_removed_by_the_next_to_open_the_project(project):
    with subprocess.Popen([sys.executable, "-c", _STAGED, str(project.path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        part = project.work_dir / "h5" / child.stdout.readline().decode().strip()
        # A living process's are left to it, and its own name them: another's of the same output is another file.
        with artifacts.staged(project.work_dir / "h5/a.h5") as mine:
            assert mine != part
        Project(project.path)
        assert (part.read_bytes(), part.with_suffix(".toml").read_bytes()) == (b"half", b"its")
        child.kill()
    assert part.exists()
    Project(project.path)
    assert list((project.work_dir / "h5").iterdir()) == []
    assert [p.name for p in project.work_dir.iterdir() if p.suffix == ".scratch"] == []


@pytest.mark.parametrize("kind", ["held", "scratch"])
def test_a_journal_recover_took_before_its_maker_locked_it_is_left_to_the_maker(tmp_path, monkeypatch, kind):
    record = tmp_path / "record.toml"
    record.write_text("")
    monkeypatch.setattr(artifacts, "_records", {record})
    made, taken, entered, done = (threading.Event() for _ in range(4))
    wait, try_, unlock = locks._wait, locks._try, locks._unlock

    def maker():
        return threading.current_thread().name == "maker"

    def waiting(f):
        # The maker has made its journal and not locked it yet as `recover` takes it.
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
        # The maker locks it as `recover` lets it go, and goes on before `recover` does.
        if taken.is_set() and not maker():
            entered.wait(10)

    monkeypatch.setattr(locks, "_wait", waiting)
    monkeypatch.setattr(locks, "_try", trying)
    monkeypatch.setattr(locks, "_unlock", unlocking)

    def make():
        block = artifacts.restored(record, [], lambda: None) if kind == "held" else artifacts.scratch(tmp_path / "part")
        with block:
            entered.set()
            done.wait(10)

    t = threading.Thread(target=make, name="maker")
    t.start()
    try:
        assert made.wait(10)
        (journal,) = tmp_path.glob(f".record.toml.*.{kind}")
        artifacts.recover(record, lambda notes: None, lambda notes: None)
        assert entered.is_set()
        # Named still: a recover after its maker is killed finds what it holds.
        assert journal.exists() and journal.read_text()
    finally:
        done.set()
        t.join(10)


def test_what_a_living_process_holds_is_left_to_it(project):
    project.commit(lambda f: f.scan.append(Scan(tag="a", kind="fly", h5="a.h5", bin=2)))
    a, n = project.work_dir / "a.h5", project.work_dir / "n.h5"
    a.write_bytes(b"old")
    with subprocess.Popen(
        [sys.executable, "-c", _KILLED, str(project.path), "held"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as child:
        assert child.stdout.readline().strip() == b"held"
        assert [(s.tag, s.bin) for s in Project(project.path).data.scan] == [("a", 4), ("n", 2)]
        assert (a.read_bytes(), n.read_bytes()) == (b"new", b"new")
        child.stdin.close()
    assert [(s.tag, s.bin) for s in Project(project.path).data.scan] == [("a", 2)]
    assert (a.read_bytes(), n.exists()) == (b"old", False)


def test_a_step_whose_putting_back_fails_is_put_back_by_the_next_to_open_the_project(project, monkeypatch):
    scan = lambda tag, bin: Scan(tag=tag, kind="fly", h5=f"{tag}.h5", bin=bin)
    project.commit(lambda f: f.scan.append(scan("a", 2)))
    a, n = project.work_dir / "a.h5", project.work_dir / "n.h5"
    a.write_bytes(b"old")

    def full(path, data):
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"), project.whole(["a", "n"], [a, n]):
        a.unlink()
        _put(n, b"new")
        project.commit(lambda f: f.scan.__setitem__(0, scan("a", 4)))
        project.commit(lambda f: f.scan.append(scan("n", 2)))
        # The files go back and the scans cannot.
        monkeypatch.setattr(project_file, "_write", full)
        raise KeyError
    monkeypatch.undo()
    assert [(s.tag, s.bin) for s in Project(project.path).data.scan] == [("a", 2)]
    assert (a.read_bytes(), n.exists()) == (b"old", False)
    assert not [p.name for p in project.work_dir.iterdir() if p.suffix in (".kept", ".held")]


def test_a_step_that_does_not_end_leaves_the_scans_another_wrote_since(project):
    scan = lambda tag, bin: Scan(tag=tag, kind="fly", h5=f"{tag}.h5", bin=bin)
    project.commit(lambda f: f.scan.extend([scan("a", 2), scan("b", 2)]))
    other = Project(project.path)

    def theirs(f):
        f.scan[0] = scan("a", 8)
        f.scan.append(scan("n", 8))

    with pytest.raises(KeyError), project.whole(["a", "b", "n"], []):
        project.commit(lambda f: f.scan.__setitem__(slice(None), [scan("a", 4), scan("b", 4)]))
        other.commit(theirs)
        raise KeyError
    assert [(s.tag, s.bin) for s in project.reload().scan] == [("a", 8), ("b", 2), ("n", 8)]


# A process that puts x.h5, its mark naming scan u, with a new entry for it.
_PUTS_X = """
import json, sys
import h5py
from tomo_pal.project import Project, Scan

project = Project(sys.argv[1])
mine = project.work_dir / "x.mine"
with h5py.File(mine, "w") as f:
    f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "u"})
project.commit(lambda f: f.scan.__setitem__(0, Scan(tag="x", kind="fly", h5="x.h5", bin=8)), {project.work_dir / "x.h5": mine})
"""


@pytest.mark.parametrize("theirs", ["an entry", "a file"])
def test_a_step_that_does_not_end_leaves_a_scan_another_wrote_since_with_the_marks_of_the_file_there(project, theirs):
    def marked(path, source):
        with h5py.File(path, "w") as f:
            f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": source})

    x, part = project.work_dir / "x.h5", project.work_dir / "x.part"
    marked(x, "s")
    project.commit(lambda f: f.scan.append(Scan(tag="x", kind="fly", h5="x.h5", bin=2)))
    other = Project(project.path)
    with pytest.raises(KeyError), project.whole(["x"], [x]):
        marked(part, "t")
        project.commit(lambda f: f.scan.__setitem__(0, Scan(tag="x", kind="fly", h5="x.h5", bin=4)), {x: part})
        assert project.reload().find_scan("x").marks == Marks(made_from=["t"])
        if theirs == "an entry":
            other.commit(lambda f: setattr(f.find_scan("x"), "bin", 8))
        else:
            # Another process's: recover leaves it where it is.
            subprocess.run([sys.executable, "-c", _PUTS_X, str(project.path)], check=True)
        raise KeyError
    s, source = project.reload().find_scan("x"), "s" if theirs == "an entry" else "u"
    assert (s.bin, s.marks, scans.moved_from(x)) == (8, Marks(made_from=[source]), source)


def test_invalid_mutation_is_rejected(project):
    def bad(f):
        f.group.append(Group(name="g"))
        f.group[0].decisions = [{"field": "center_px", "value": 1.0, "by": "user"}]

    with pytest.raises(ValueError):
        project.commit(bad)
    assert Project(project.path).revision == 0


@pytest.mark.parametrize(
    "bad, why",
    [
        (lambda f: f.scan.extend([_scan("a"), _scan("a")]), r"scan tag \['a'\] repeated"),
        (lambda f: f.group.extend([Group(name="g"), Group(name="g")]), r"group \['g'\] repeated"),
        (lambda f: f.scan.append(_scan("a", group="nope")), "scan a: no group nope"),
        (lambda f: f.scan.append(_scan("../a")), "pattern"),
    ],
)
def test_scan_tags_and_groups_are_unique_and_resolve(project, bad, why):
    with pytest.raises(ValueError, match=why):
        project.commit(bad)
    assert Project(project.path).revision == 0


def _scan(tag, group=None):
    return Scan(tag=tag, kind="step", h5=f"{tag}.h5", bin=2, group=group)


def test_work_dir_under_raw_root_is_refused(tmp_path):
    with pytest.raises(Refused):
        Project.create(tmp_path / "raw" / "w" / "project.toml", str(tmp_path / "raw"))


def _writer(path, tag, n, out):
    p = Project(path)
    seen = []
    for i in range(n):

        def add(f, i=i):
            f.group.append(Group(name=f"{tag}{i}"))

        seen.append(p.commit(add).project.revision)
    out.put((tag, seen))


def test_concurrent_commits_never_repeat_or_lose_a_revision(project):
    n = 25
    # Not fork: an import earlier in the session leaves rayon threads running.
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ws = [ctx.Process(target=_writer, args=(project.path, t, n, q)) for t in "ab"]
    for w in ws:
        w.start()
    got = dict(q.get(timeout=60) for _ in ws)
    for w in ws:
        w.join(timeout=60)
        assert w.exitcode == 0
    for seen in got.values():
        assert seen == sorted(seen) and len(set(seen)) == n
    assert sorted(got["a"] + got["b"]) == list(range(1, 2 * n + 1))
    final = Project(project.path).data
    assert final.project.revision == 2 * n
    assert len(final.group) == 2 * n


def _old(path, *groups):
    """A project file from when each group held a tilt."""
    data = tomllib.loads(path.read_text())
    del data["geometry"]
    data["group"] = groups
    path.write_text(tomli_w.dumps(data))


def test_the_groups_one_tilt_moves_to_the_project_with_its_decisions(project):
    tilt = {"field": "tilt_deg", "value": 20.0, "by": "user", "evidence": ["e.png"], "method": "eye"}
    center = {"field": "center_px", "value": 1047.0, "by": "user", "evidence": ["e.png"]}
    a = {"name": "a", "center_px": 1047.0, "tilt_deg": 20.0, "decisions": [tilt, center]}
    _old(project.path, a, {"name": "b", "tilt_deg": 20.0}, {"name": "c"})
    f = Project(project.path).data
    assert f.geometry.tilt_deg == 20.0 and [d.method for d in f.geometry.decisions] == ["eye"]
    # The group's one center is not carried over: each scan's is its own.
    assert [(g.name, g.decisions) for g in f.group] == [("a", []), ("b", []), ("c", [])]
    assert "center_px" not in f.group[0].model_dump()


def test_groups_holding_different_tilts_are_refused(project):
    _old(project.path, {"name": "a", "tilt_deg": 20.0}, {"name": "b", "tilt_deg": 19.5})
    with pytest.raises(ValueError, match=r"groups \['a', 'b'\] each hold a tilt"):
        Project(project.path)


def test_a_file_without_a_workflow_is_single_energy_lamino(project):
    data = tomllib.loads(project.path.read_text())
    del data["geometry"]
    project.path.write_text(tomli_w.dumps(data))
    f = Project(project.path).data
    assert (f.geometry.kind, f.energy) == ("lamino", None)


def test_a_tomo_xanes_project_roundtrips_its_workflow(tmp_path):
    (tmp_path / "raw").mkdir()
    p = Project.create(tmp_path / "w" / "project.toml", str(tmp_path / "raw"), kind="tomo", xanes=True)
    f = Project(p.path).data
    assert (f.geometry.kind, f.energy) == ("tomo", Energy())


def test_a_parallel_beam_band_roundtrips_without_a_tilt(tmp_path):
    (tmp_path / "raw").mkdir()
    p = Project.create(tmp_path / "w" / "project.toml", str(tmp_path / "raw"), kind="tomo")
    p.commit(lambda f: f.group.append(Group(name="m", z_band=ZBand(z=(2, 5), bin=2, depth=8))))
    assert "tilt_deg" not in p.path.read_text()
    assert Project(p.path).data.group[0].z_band == ZBand(z=(2, 5), bin=2, tilt_deg=None, depth=8)


@pytest.mark.parametrize(
    "roles, cards",
    [
        ({}, None),
        ({"interactive": 0, "batch": [1, 2, 3]}, None),  # the roles' defaults: every GPU
        ({"interactive": 2}, [1, 2, 3]),
        ({"interactive": 1, "batch": [1, 3]}, [1, 3]),
        ({"batch": []}, [0]),
    ],
)
def test_a_file_of_the_gpu_roles_reads_as_the_gpus_they_name_together(project, roles, cards):
    data = tomllib.loads(project.path.read_text(encoding="utf-8"))
    data["gpu"] = roles
    project.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    assert Project(project.path).data.gpu.cards == cards
    # Written back in the one key.
    project.commit(lambda f: None)
    assert tomllib.loads(project.path.read_text(encoding="utf-8")).get("gpu", {}) == ({} if cards is None else {"cards": cards})


def test_a_tomo_project_holds_no_tilt(tmp_path):
    (tmp_path / "raw").mkdir()
    p = Project.create(tmp_path / "w" / "project.toml", str(tmp_path / "raw"), kind="tomo")
    with pytest.raises(ValueError, match="a tomo project has no tilt_deg"):
        p.commit(lambda f: setattr(f.geometry, "tilt_deg", 20.0))


def _series(tag, ev, series="s"):
    return Scan(tag=tag, kind="step", h5=f"{tag}.h5", bin=2, series=series, energy_ev=ev)


@pytest.mark.parametrize(
    "xanes, scans, why",
    [
        (False, [_series("a", 8350.0)], r"scans \['a'\] are in energy series; the project has no \[energy\]"),
        (True, [_series("a", None)], "scan a: in series s without energy_ev"),
        (True, [_series("a", 8350.0), _series("b", 8350.0)], "series s holds 8350.0 eV twice"),
    ],
)
def test_an_energy_series_is_xanes_and_holds_each_energy_once(project, xanes, scans, why):
    if xanes:
        project.commit(lambda f: setattr(f, "energy", Energy()))
    with pytest.raises(ValueError, match=why):
        project.commit(lambda f: f.scan.extend(scans))


def test_a_commit_is_refused_the_energy_it_puts_under_a_stack_name_that_holds_another(project):
    project.commit(lambda f: setattr(f, "energy", Energy()))
    with pytest.raises(Refused, match="series s holds 8350.001 and 8350.004 eV: .* one, 8350.00"):
        project.commit(lambda f: f.scan.extend([_series("a", 8350.001), _series("b", 8350.004)]))
    assert project.reload().scan == []


def test_two_series_may_share_an_energy(project):
    def add(f):
        f.scan.extend([_series("a", 8350.0), _series("b", 8350.0, series="t"), _series("d", 8350.01), _scan("c")])
        f.energy = Energy(ref_ev=8350.0)  # validated on assignment: after the series holding it

    f = project.commit(add)
    assert [(s.series, s.energy_ev) for s in f.scan] == [("s", 8350.0), ("t", 8350.0), ("s", 8350.01), (None, None)]


@pytest.mark.parametrize("mark", [json.dumps("x"), json.dumps(None), json.dumps({"a": 1}), "{", json.dumps({"source": "a b"})])
def test_a_scan_file_whose_mark_no_scan_wrote_is_made_from_none_of_the_projects(project, mark):
    with h5py.File(project.work_dir / "m.h5", "w") as f:
        f.create_group("tomo_pal").attrs["curve"] = mark
    project.commit(lambda f: f.scan.append(Scan(tag="m", kind="fly", h5="m.h5", bin=2)))
    assert project.reload().find_scan("m").marks == Marks()
    scans.refuse_made_from(project, "other")
    # Not yet recorded, as an earlier version left it: refused as no scan's file, not a crash.
    data = tomllib.loads(project.path.read_text(encoding="utf-8"))
    del data["scan"][0]["marks"]
    project.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    if "source" not in mark:  # one that names a source no tag is, as none of the project's
        with pytest.raises(Refused, match=r"m\.h5 is not a scan's h5 file \(its mark curve=.* names no scan\)"):
            scans.refuse_made_from(project, "other")
    else:
        scans.refuse_made_from(project, "other")


def test_a_commit_that_puts_a_scans_file_reads_its_source_again(project):
    def marked(path, source):
        with h5py.File(path, "w") as f:
            f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": source})

    marked(project.work_dir / "m.h5", "a")
    project.commit(lambda f: f.scan.append(Scan(tag="m", kind="fly", h5="m.h5", bin=2)))
    assert project.reload().find_scan("m").marks.made_from == ["a"]
    marked(part := project.work_dir / "m.part", "b")
    project.commit(lambda f: setattr(f.find_scan("m"), "bin", 4), {project.work_dir / "m.h5": part})
    assert project.reload().find_scan("m").marks.made_from == ["b"]


@pytest.mark.parametrize("kept", [{"moved_from": "a"}, {"made_from": ["a"]}])
def test_a_project_file_that_kept_less_of_the_marks_is_read_again_from_the_scans_files(project, kept):
    with h5py.File(project.work_dir / "m.h5", "w") as f:
        g = f.create_group("tomo_pal")
        g.attrs["curve"] = json.dumps({"source": "a"})
        g.create_group("added_light").attrs["added_light"] = json.dumps({"source": "b", "moved_from": "a", "fraction": 0.002, "keep": 0.3})
    project.commit(lambda f: f.scan.append(Scan(tag="m", kind="fly", h5="m.h5", bin=2)))
    data = tomllib.loads(project.path.read_text(encoding="utf-8"))
    del data["scan"][0]["marks"]
    data["scan"][0].update(kept)
    project.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    assert project.reload().find_scan("m").marks is None
    project.commit(lambda f: None)
    assert project.reload().find_scan("m").marks == Marks(made_from=["a", "b"], light=(0.002, 0.3))


def test_a_project_an_earlier_version_kept_records_its_scans_marks_as_a_user_opens_it(project):
    with h5py.File(project.work_dir / "m.h5", "w") as f:
        light = {"source": "b", "moved_from": None, "fraction": 0.002, "keep": 0.3}
        f.create_group("tomo_pal").create_group("added_light").attrs["added_light"] = json.dumps(light)
    project.commit(lambda f: f.scan.extend(Scan(tag=t, kind="fly", h5=f"{t}.h5", bin=2) for t in "mg"))
    data = tomllib.loads(project.path.read_text(encoding="utf-8"))
    for s in data["scan"]:
        s.pop("marks", None)
    project.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    # As a job's process or a check opens it: nothing written.
    before = Project(project.path)
    assert before.reload().find_scan("m").marks is None
    opened = launch.existing(project.path)
    assert opened.revision == before.revision + 1
    (project.work_dir / "m.h5").unlink()
    assert opened.reload().find_scan("m").marks == Marks(made_from=["b"], light=(0.002, 0.3))
    assert opened.data.find_scan("g").marks is None
    # Nothing left to read: opened again, it is not written.
    assert launch.existing(project.path).revision == opened.revision


def test_a_project_whose_marks_record_cannot_be_written_opens_and_its_next_commit_records_them(project, monkeypatch, capsys):
    with h5py.File(project.work_dir / "m.h5", "w") as f:
        f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "a"})
    project.commit(lambda f: f.scan.append(Scan(tag="m", kind="fly", h5="m.h5", bin=2)))
    data = tomllib.loads(project.path.read_text(encoding="utf-8"))
    del data["scan"][0]["marks"]
    project.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    written = project.path.read_bytes()

    def full(path, data):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(project_file, "_write", full)
        opened = launch.existing(project.path)
    assert opened.data.find_scan("m").marks is None and project.path.read_bytes() == written
    assert f"{project.path}: its scans' marks are not recorded (No space left on device)" in capsys.readouterr().err
    opened.commit(lambda f: None)
    assert opened.reload().find_scan("m").marks == Marks(made_from=["a"])


@pytest.mark.parametrize("damage", ["cut short", "a time"])
def test_a_scan_file_whose_marks_do_not_read_is_refused_by_their_readers_and_left_unread_by_an_open(project, monkeypatch, damage):
    from tomo_pal.ops import curve

    with h5py.File(project.work_dir / "m.h5", "w") as f:
        f.create_group("tomo_pal")
    project.commit(lambda f: f.scan.append(Scan(tag="m", kind="fly", h5="m.h5", bin=2)))
    _unread(project)
    if damage == "cut short":

        def damaged(*_):  # h5py's, on a file whose attributes are cut short
            raise RuntimeError("Error iterating over attributes (ran off end of input buffer while decoding)")

        monkeypatch.setattr(dxchange, "attrs", damaged)
        monkeypatch.setattr(project_file, "READER", [*READER, str(project.work_dir / "reads"), "cut"])
        said = "Error iterating"
    else:
        with h5py.File(project.work_dir / "m.h5", "a") as f:
            for g in (f["tomo_pal"], f["tomo_pal"].create_group("added_light")):
                h5py.h5a.create(g.id, b"at", h5py.h5t.UNIX_D32LE, h5py.h5s.create(h5py.h5s.SCALAR))
        said = "No NumPy equivalent for TypeTimeID"
    opened = launch.existing(project.path)
    assert opened.data.find_scan("m").marks is None and opened.revision == project.revision
    path = project.work_dir / "m.h5"
    for read in (lambda: scans.marks(opened, [opened.data.find_scan("m")]), lambda: scans.moved_from(path), lambda: curve.lit_from(path)):
        with pytest.raises(Refused, match=f"^{re.escape(str(path))} is not a scan's h5 file .{said}"):
            read()


def test_a_scan_file_that_kills_or_hangs_the_reader_of_marks_is_left_unread_and_told_to_be_moved(project, monkeypatch, capsys):
    tags = ["a", "crash", "b", "hang", "c"]
    for t in tags:
        with h5py.File(project.work_dir / f"{t}.h5", "w") as f:
            f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "s"})
    project.commit(lambda f: f.scan.extend(Scan(tag=t, kind="fly", h5=f"{t}.h5", bin=2) for t in tags))
    _unread(project)
    reads = project.work_dir / "reads"
    monkeypatch.setattr(project_file, "READER", [*READER, str(reads)])
    monkeypatch.setattr(project_file, "READ_S", 2.0)
    opened = launch.existing(project.path)
    assert [opened.data.find_scan(t).marks for t in tags] == [Marks(made_from=["s"]), None, Marks(made_from=["s"]), None, Marks(made_from=["s"])]
    err = capsys.readouterr().err
    for t, how in (("crash", "was killed by signal 11" if os.name == "posix" else "ended with status 3"), ("hang", "gave no answer in 2 s")):
        path = project.work_dir / f"{t}.h5"
        assert f"{path}: the reader of its marks {how}" in err
        with pytest.raises(Refused, match=rf"^{re.escape(str(path))} is not a scan's h5 file \(the reader of its marks {how}.*: move it away\)$"):
            scans.marks(opened, [opened.data.find_scan(t)])
    # Read once each by this process, the two that stopped it too, a reader started again past each.
    opened.commit(lambda f: None)
    at = [str(project.work_dir / f"{t}.h5") for t in tags]
    assert reads.read_text(encoding="utf-8").splitlines() == ["start", *at[:2], "start", *at[2:4], "start", at[4]]


def test_a_commit_reads_apart_the_marks_of_a_scan_file_it_does_not_put(project, monkeypatch):
    reads = project.work_dir / "reads"
    monkeypatch.setattr(project_file, "READER", [*READER, str(reads)])
    crash = project.work_dir / "crash.h5"
    with h5py.File(crash, "w") as f:
        f.create_group("tomo_pal")
    project.commit(lambda f: f.scan.append(Scan(tag="x", kind="fly", h5="crash.h5", bin=2)))
    assert project.reload().find_scan("x").marks is None
    # Put back by a step that does not end, it is read apart again: no commit read what is there now.
    with pytest.raises(KeyError), project.whole(["x"], [crash]):
        with h5py.File(part := project.work_dir / "x.part", "w") as f:
            f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "s"})
        project.commit(lambda f: f.scan.__setitem__(0, Scan(tag="x", kind="fly", h5="crash.h5", bin=4)), {crash: part})
        assert project.reload().find_scan("x").marks == Marks(made_from=["s"])
        project_file._READ.clear()
        raise KeyError
    assert project.reload().find_scan("x").marks is None
    assert reads.read_text(encoding="utf-8").splitlines() == ["start", str(crash)] * 2


def test_a_scan_file_gone_as_the_reader_opened_it_is_read_again_at_the_next_ask(project, monkeypatch):
    reads = project.work_dir / "reads"
    monkeypatch.setattr(project_file, "READER", [*READER, str(reads)])
    ghost = project.work_dir / "ghost.h5"
    with h5py.File(ghost, "w") as f:
        f.create_group("tomo_pal")
    for _ in range(2):
        assert project_file.read_marks([ghost]) == {ghost: project_file.Read(None, None)}
    assert reads.read_text(encoding="utf-8").splitlines() == ["start", str(ghost)] * 2


def test_marks_are_kept_by_the_file_the_reader_read_not_the_one_it_was_asked_by(project, monkeypatch):
    reads = project.work_dir / "reads"
    monkeypatch.setattr(project_file, "READER", [*READER, str(reads)])
    swap = project.work_dir / "swap.h5"
    with h5py.File(swap, "w") as f:
        f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "old"})
    assert project_file.read_marks([swap])[swap].marks == Marks(made_from=["new"])
    # The old one back, as a recovery puts it back, it is read for itself.
    os.replace(project.work_dir / "swap.h5.was", swap)
    monkeypatch.setattr(project_file, "READER", [*READER[:1], "-m", "tomo_pal.project"])
    assert project_file.read_marks([swap])[swap].marks == Marks(made_from=["old"])


def test_a_scan_file_that_changes_each_time_it_is_read_is_left_unread(project, monkeypatch):
    reads = project.work_dir / "reads"
    monkeypatch.setattr(project_file, "READER", [*READER, str(reads)])
    churn, once = project.work_dir / "churn.h5", project.work_dir / "once.h5"
    for path in (churn, once):
        with h5py.File(path, "w") as f:
            f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "s"})
    for _ in range(2):
        assert project_file.read_marks([churn])[churn] == project_file.Read(None, "it changed each time its marks were read")
    assert reads.read_text(encoding="utf-8").splitlines() == ["start", str(churn)] * 2
    # Read again once it holds still, or gone by then.
    assert project_file.read_marks([once])[once] == project_file.Read(Marks(made_from=["s"]), None)
    flee = project.work_dir / "flee.h5"
    with h5py.File(flee, "w") as f:
        f.create_group("tomo_pal")
    assert project_file.read_marks([flee])[flee] == project_file.Read(None, None)


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX modes, as a user they bind")
def test_a_scan_file_made_readable_is_read_again(project):
    path = project.work_dir / "m.h5"
    with h5py.File(path, "w") as f:
        f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "s"})
    path.chmod(0)
    try:
        assert "Permission denied" in project_file.read_marks([path])[path].why
    finally:
        path.chmod(0o644)
    assert project_file.read_marks([path])[path] == project_file.Read(Marks(made_from=["s"]), None)


def test_the_marks_of_many_unread_scan_files_are_read_by_one_reader(project, monkeypatch):
    tags = ["a", "b", "c"]
    for t in tags:
        with h5py.File(project.work_dir / f"{t}.h5", "w") as f:
            f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "s"})
    project.commit(lambda f: f.scan.extend(Scan(tag=t, kind="fly", h5=f"{t}.h5", bin=2) for t in ["s", *tags]))
    _unread(project)
    reads = project.work_dir / "reads"
    monkeypatch.setattr(project_file, "READER", [*READER, str(reads)])
    # As a job's process or a check opens it.
    seen = Project(project.path)
    with pytest.raises(Refused, match="^scan s keeps the frames a, b, c were made from"):
        scans.refuse_made_from(seen, "s")
    assert reads.read_text(encoding="utf-8").splitlines() == ["start", *(str(project.work_dir / f"{t}.h5") for t in tags)]


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX modes, as a user they bind")
def test_a_scan_file_whose_directory_cannot_be_searched_is_refused_not_taken_as_gone(project):
    locked = project.work_dir / "locked"
    locked.mkdir()
    with h5py.File(locked / "m.h5", "w") as f:
        f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "s"})
    project.commit(lambda f: f.scan.append(Scan(tag="m", kind="fly", h5="locked/m.h5", bin=2)))
    _unread(project)
    locked.chmod(0)
    try:
        opened = launch.existing(project.path)
        assert opened.data.find_scan("m").marks is None
        with pytest.raises(Refused, match=r"m\.h5 is not a scan's h5 file \(\[Errno 13\] Permission denied"):
            scans.known_marks(opened, [opened.data.find_scan("m")])
    finally:
        locked.chmod(0o755)


@pytest.mark.parametrize(
    "reader, said",
    [
        (["none"], "it did not start: "),
        ([sys.executable, "-c", "raise SystemExit(1)"], "it ended with status 1"),
        ([sys.executable, "-c", "print('ready', flush=True); print('another version', flush=True); input()"], "its answer 'another version' is none"),
    ],
)
def test_a_reader_of_marks_that_fails_on_its_own_leaves_them_unread_and_blames_no_file(project, monkeypatch, reader, said):
    with h5py.File(project.work_dir / "m.h5", "w") as f:
        f.create_group("tomo_pal").attrs["curve"] = json.dumps({"source": "s"})
    project.commit(lambda f: f.scan.append(Scan(tag="m", kind="fly", h5="m.h5", bin=2)))
    _unread(project)
    with monkeypatch.context() as m:
        m.setattr(project_file, "READER", [str(project.work_dir / reader[0]) if reader == ["none"] else reader[0], *reader[1:]])
        opened = launch.existing(project.path)
        assert opened.data.find_scan("m").marks is None
        with pytest.raises(Refused, match=rf"m\.h5 is not a scan's h5 file \(the reader of its marks failed \({re.escape(said)}"):
            scans.marks(opened, [opened.data.find_scan("m")])
        opened.commit(lambda f: setattr(f.find_scan("m"), "bin", 4))
        assert opened.reload().find_scan("m").marks is None
    opened.commit(lambda f: None)
    assert opened.reload().find_scan("m").marks == Marks(made_from=["s"])


def test_a_journal_an_earlier_version_left_puts_its_scans_back(project):
    with h5py.File(project.work_dir / "t.h5", "w") as f:
        f.create_group("tomo_pal")
    project.commit(lambda f: f.scan.append(Scan(tag="t", kind="fly", h5="t.h5", bin=2)))
    found = project.reload().find_scan("t").model_dump(mode="json", exclude={"marks"})
    project.commit(lambda f: setattr(f.find_scan("t"), "bin", 4))
    # Its whole step found t at bin 2 and wrote it at bin 4, and was killed: neither its notes nor its file have marks.
    data = tomllib.loads(project.path.read_text(encoding="utf-8"))
    del data["scan"][0]["marks"]
    project.path.write_text(tomli_w.dumps(data), encoding="utf-8")
    project._undo([{"scans": {"t": found}}, {"scans": {"t": dict(found, bin=4)}}])
    assert project.reload().find_scan("t").bin == 2
