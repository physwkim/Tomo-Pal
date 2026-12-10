import json
import multiprocessing as mp
import tomllib

import pytest
import tomli_w

from tomo_pal import Refused, _core, artifacts
from tomo_pal import project as project_file
from tomo_pal.project import RECIPE, Energy, Group, Project, Scan, ZBand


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


def test_files_are_put_back_as_the_innermost_block_that_did_not_end_found_them(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"0")
    undone = []
    with artifacts.restored([a, b], lambda: undone.append("outer")):
        with artifacts.written(a) as part:
            part.write_bytes(b"1")
        with pytest.raises(KeyError), artifacts.restored([a, b], lambda: undone.append("inner")):
            with artifacts.written(a) as part:
                part.write_bytes(b"2")
            b.write_bytes(b"2")
            raise KeyError
        assert (a.read_bytes(), b.exists(), undone) == (b"1", False, ["inner"])
        b.write_bytes(b"1")
    assert (a.read_bytes(), b.read_bytes(), undone) == (b"1", b"1", ["inner"])
    with artifacts.restored([a, b]):
        a.unlink()
        # As a job stopped inside a call leaves, the block never hearing of it.
        artifacts.discard()
        assert (a.read_bytes(), b.read_bytes()) == (b"1", b"1")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b"]


def test_a_whole_step_that_does_not_end_leaves_the_scans_and_files_it_found(project):
    scan = lambda tag, bin: Scan(tag=tag, kind="fly", h5=f"{tag}.h5", bin=bin)
    project.commit(lambda f: f.scan.extend([scan("a", 2), scan("b", 2)]))
    a, n = project.work_dir / "a.h5", project.work_dir / "n.h5"
    a.write_bytes(b"old")

    def step():
        with project.whole(["a", "n"], [a, n]):
            a.unlink()
            n.write_bytes(b"new")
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
        (True, [_series("a", 8350.001), _series("b", 8350.004)], "series s holds 8350.001 and 8350.004 eV: .* one, 8350.00"),
    ],
)
def test_an_energy_series_is_xanes_and_holds_each_energy_once(project, xanes, scans, why):
    if xanes:
        project.commit(lambda f: setattr(f, "energy", Energy()))
    with pytest.raises(ValueError, match=why):
        project.commit(lambda f: f.scan.extend(scans))


def test_two_series_may_share_an_energy(project):
    def add(f):
        f.scan.extend([_series("a", 8350.0), _series("b", 8350.0, series="t"), _series("d", 8350.01), _scan("c")])
        f.energy = Energy(ref_ev=8350.0)  # validated on assignment: after the series holding it

    f = project.commit(add)
    assert [(s.series, s.energy_ev) for s in f.scan] == [("s", 8350.0), ("t", 8350.0), ("s", 8350.01), (None, None)]
