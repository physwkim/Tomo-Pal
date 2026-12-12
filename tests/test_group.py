import tomllib

import pytest
import tomli_w
from pydantic import ValidationError

from tomo_pal import Refused, dispatch
from tomo_pal.ops.registry import REGISTRY
from tomo_pal.project import Energy, Group, Project, Scan, ZBand


def run(project, name, caller="cli", **params):
    return dispatch.run(name, params, project=project, caller=caller)


def test_decide_sets_the_field_and_records_who_and_why(project):
    def add(f):
        f.group.append(Group(name="m"))
        f.scan.extend(Scan(tag=t, kind="step", h5=f"{t}.h5", bin=2, group="m") for t in "ab")

    project.commit(add)
    ev = project.work_dir / "artifacts" / "sweep.png"
    ev.parent.mkdir()
    ev.write_bytes(b"")
    r = run(project, "scan.decide", tag="a", field="center_px", value=1008.5, evidence=[str(ev)])
    assert (r.previous, r.by) == (None, "user")
    r = run(project, "scan.decide", "mcp", tag="a", field="center_px", value=1009.0,
            evidence=["artifacts/sweep.png"], method="sweep", note="rival 976 blurred")
    assert (r.previous, r.by) == (1008.5, "agent")
    a, b = project.reload().scan
    # The center is scan a's alone: b, of the same mount, has none.
    assert (a.center_px, b.center_px, b.decisions) == (1009.0, None, [])
    assert [(d.value, d.by, d.evidence, d.method, d.note) for d in a.decisions] == [
        (1008.5, "user", ["artifacts/sweep.png"], None, ""),
        (1009.0, "agent", ["artifacts/sweep.png"], "sweep", "rival 976 blurred"),
    ]
    band = {"z": [420, 600], "bin": 2, "tilt_deg": 20.0, "depth": 1090}
    run(project, "group.decide", group="m", field="z_band", value=band, evidence=["artifacts/sweep.png"])
    g = project.reload().group[0]
    assert g.z_band == ZBand(**band) and [d.field for d in g.decisions] == ["z_band"]


BAND = {"z": [1, 2], "bin": 2, "tilt_deg": 20.0, "depth": 9}


@pytest.mark.parametrize(
    "name, params, why",
    [
        ("scan.decide", {"tag": "x", "field": "center_px", "value": 20.0}, "no scan x"),
        ("scan.decide", {"tag": "s", "field": "center_px", "value": 20.0, "evidence": ["none.png"]}, "evidence none.png"),
        ("scan.decide", {"tag": "s", "field": "center_px", "value": 20.0, "evidence": ["/etc/hostname"]},
         "evidence /etc/hostname"),
        ("group.decide", {"group": "x", "field": "z_band", "value": BAND}, "no group x"),
        ("group.decide", {"group": "m", "field": "z_band", "value": BAND, "evidence": ["none.png"]}, "evidence none.png"),
    ],
)
def test_decide_refuses(project, name, params, why):
    def add(f):
        f.group.append(Group(name="m"))
        f.scan.append(Scan(tag="s", kind="step", h5="s.h5", bin=2, group="m"))

    project.commit(add)
    (project.work_dir / "e.png").write_bytes(b"")
    with pytest.raises(Refused, match=why):
        run(project, name, **{"evidence": ["e.png"], **params})
    f = project.reload()
    assert f.group[0].decisions == [] == f.scan[0].decisions


@pytest.mark.parametrize(
    "name, params",
    [
        # A group has no center, a scan no band, and each takes its own kind of value.
        ("group.decide", {"group": "m", "field": "center_px", "value": 20.0}),
        ("group.decide", {"group": "m", "field": "z_band", "value": 20.0}),
        ("scan.decide", {"tag": "s", "field": "z_band", "value": BAND}),
        ("scan.decide", {"tag": "s", "field": "center_px", "value": BAND}),
    ],
)
def test_a_center_is_a_scans_and_a_band_a_groups(project, name, params):
    with pytest.raises(ValidationError):
        run(project, name, **{"evidence": ["e.png"], **params})


def test_a_z_band_is_decided_with_its_tilt_said_null_in_parallel_beam(project):
    project.commit(lambda f: f.group.append(Group(name="m")))
    (project.work_dir / "e.png").write_bytes(b"")
    band = {"z": [1, 2], "bin": 2, "depth": 9}
    # Left out, it was stored as a parallel-beam band, carried wrong to a tilted volume.
    with pytest.raises(ValidationError, match="tilt_deg"):
        run(project, "group.decide", group="m", field="z_band", value=band, evidence=["e.png"])
    assert project.reload().group[0].z_band is None
    run(project, "group.decide", group="m", field="z_band", value=band | {"tilt_deg": None}, evidence=["e.png"])
    g = project.reload().group[0]
    assert g.z_band == ZBand(z=(1, 2), bin=2, tilt_deg=None, depth=9) == g.decisions[0].value


def test_the_tilt_and_roll_are_the_projects_not_a_groups(project):
    project.commit(lambda f: f.group.append(Group(name="m")))
    (project.work_dir / "e.png").write_bytes(b"")
    with pytest.raises(ValidationError, match="field"):
        run(project, "group.decide", group="m", field="tilt_deg", value=20.0, evidence=["e.png"])
    r = run(project, "geometry.decide", field="tilt_deg", value=20.0, evidence=["e.png"], method="eye")
    assert (r.previous, r.by) == (None, "user")
    r = run(project, "geometry.decide", "mcp", field="roll_deg", value=-0.23, evidence=["e.png"], method="focus")
    assert (r.previous, r.by) == (None, "agent")
    r = run(project, "geometry.decide", field="tilt_deg", value=19.5, evidence=["e.png"])
    assert r.previous == 20.0
    geo = project.reload().geometry
    assert (geo.tilt_deg, geo.roll_deg) == (19.5, -0.23)
    assert [(d.field, d.value, d.by, d.method) for d in geo.decisions] == [
        ("tilt_deg", 20.0, "user", "eye"),
        ("roll_deg", -0.23, "agent", "focus"),
        ("tilt_deg", 19.5, "user", None),
    ]
    assert project.data.group[0].decisions == []


def test_geometry_decide_refuses_missing_evidence(project):
    with pytest.raises(Refused, match="evidence none.png"):
        run(project, "geometry.decide", field="roll_deg", value=0.1, evidence=["none.png"])
    assert project.reload().geometry.decisions == []


def test_workflow_to_tomo_clears_the_tilt_and_keeps_its_decisions(project):
    ev = project.work_dir / "e.png"
    ev.write_bytes(b"")
    run(project, "geometry.decide", field="tilt_deg", value=20.0, evidence=["e.png"])
    r = run(project, "project.workflow", kind="tomo", xanes=True)
    assert (r.previous_kind, r.previous_xanes) == ("lamino", False)
    f = project.reload()
    assert (f.geometry.kind, f.geometry.tilt_deg, f.energy) == ("tomo", None, Energy())
    assert [d.value for d in f.geometry.decisions] == [20.0]
    with pytest.raises(ValidationError, match="a tomo project has no tilt_deg"):
        run(project, "geometry.decide", field="tilt_deg", value=20.0, evidence=["e.png"])


def test_leaving_xanes_is_invalid_while_a_scan_is_in_a_series(project):
    run(project, "project.workflow", kind="lamino", xanes=True)
    project.commit(lambda f: f.scan.append(Scan(tag="a", kind="step", h5="a.h5", bin=2, series="s", energy_ev=8350.0)))
    with pytest.raises(ValidationError, match="are in energy series"):
        run(project, "project.workflow", kind="lamino", xanes=False)
    assert project.reload().energy == Energy()


@pytest.mark.parametrize("z", [[500, 300], [300, 300], [-1, 300], [300, 1090]])
def test_a_z_band_that_is_no_rows_of_its_volume_is_refused(project, z):
    project.commit(lambda f: f.group.append(Group(name="m")))
    (project.work_dir / "artifacts").mkdir()
    (project.work_dir / "artifacts/sweep.png").write_bytes(b"")
    band = {"z": z, "bin": 2, "tilt_deg": 20.0, "depth": 1090}
    with pytest.raises(Refused, match=r"group m: z .* is not rows first < last of the 1090-deep volume"):
        run(project, "group.decide", group="m", field="z_band", value=band, evidence=["artifacts/sweep.png"])
    assert project.reload().group[0].z_band is None


def test_a_project_holding_a_backwards_z_band_is_read_and_decided_again(project):
    project.commit(lambda f: f.group.append(Group(name="m")))
    (project.work_dir / "artifacts").mkdir()
    (project.work_dir / "artifacts/sweep.png").write_bytes(b"")
    band = {"z": [300, 500], "bin": 2, "tilt_deg": 20.0, "depth": 1090}
    run(project, "group.decide", group="m", field="z_band", value=band, evidence=["artifacts/sweep.png"])
    # As a file written before the rule holds it.
    d = tomllib.loads(project.path.read_text())
    d["group"][0]["z_band"]["z"] = d["group"][0]["decisions"][0]["value"]["z"] = [500, 300]
    project.path.write_text(tomli_w.dumps(d))
    assert Project(project.path).data.group[0].z_band.z == (500, 300)
    run(project, "group.decide", group="m", field="z_band", value=band, evidence=["artifacts/sweep.png"])
    f = project.reload().group[0]
    assert f.z_band.z == (300, 500) and [d.value.z for d in f.decisions] == [(500, 300), (300, 500)]


def test_every_ops_range_of_slices_is_refused_backwards_as_its_params():
    seen = set()
    for name, op in REGISTRY.items():
        for field, info in op.params.model_fields.items():
            if field in ("z", "slices") and "tuple[int, int]" in str(info.annotation):
                with pytest.raises(ValidationError) as e:
                    op.params.model_validate({field: [40, 4]})
                assert [x["msg"] for x in e.value.errors() if x["loc"] == (field,)][0].count("0 <= ") == 1, name
                seen.add(name)
    assert {"chem.particles", "particles.segment", "align.curve_measure", "align.center_estimate", "export.mip"} <= seen
