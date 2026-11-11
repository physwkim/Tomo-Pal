import pytest
from pydantic import ValidationError

from lamino_pal import Refused, dispatch
from lamino_pal.project import Energy, Group, Scan, ZBand


def run(project, name, caller="cli", **params):
    return dispatch.run(name, params, project=project, caller=caller)


def test_decide_sets_the_field_and_records_who_and_why(project):
    project.commit(lambda f: f.group.append(Group(name="m")))
    ev = project.work_dir / "artifacts" / "sweep.png"
    ev.parent.mkdir()
    ev.write_bytes(b"")
    r = run(project, "group.decide", group="m", field="center_px", value=1008.5, evidence=[str(ev)])
    assert (r.previous, r.by) == (None, "user")
    r = run(project, "group.decide", "mcp", group="m", field="center_px", value=1009.0,
            evidence=["artifacts/sweep.png"], method="sweep", note="rival 976 blurred")
    assert (r.previous, r.by) == (1008.5, "agent")
    g = project.reload().group[0]
    assert g.center_px == 1009.0
    assert [(d.value, d.by, d.evidence, d.method, d.note) for d in g.decisions] == [
        (1008.5, "user", ["artifacts/sweep.png"], None, ""),
        (1009.0, "agent", ["artifacts/sweep.png"], "sweep", "rival 976 blurred"),
    ]
    band = {"z": [420, 600], "bin": 2, "tilt_deg": 20.0, "depth": 1090}
    run(project, "group.decide", group="m", field="z_band", value=band, evidence=["artifacts/sweep.png"])
    assert project.reload().group[0].z_band == ZBand(**band)


@pytest.mark.parametrize(
    "params, why",
    [
        ({"group": "x", "field": "center_px", "value": 20.0}, "no group x"),
        ({"group": "m", "field": "z_band", "value": 20.0}, "z_band takes a z band"),
        ({"group": "m", "field": "center_px", "value": {"z": [1, 2], "bin": 2, "tilt_deg": 20.0, "depth": 9}},
         "center_px takes a number"),
        ({"group": "m", "field": "center_px", "value": 20.0, "evidence": ["none.png"]}, "evidence none.png"),
        ({"group": "m", "field": "center_px", "value": 20.0, "evidence": ["/etc/hostname"]},
         "evidence /etc/hostname"),
    ],
)
def test_decide_refuses(project, params, why):
    project.commit(lambda f: f.group.append(Group(name="m")))
    (project.work_dir / "e.png").write_bytes(b"")
    with pytest.raises(Refused, match=why):
        run(project, "group.decide", **{"evidence": ["e.png"], **params})
    assert project.reload().group[0].decisions == []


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
