import h5py
import pytest
from pydantic import ValidationError

from lamino_pal import Refused, _core, dispatch
from lamino_pal.ops.energy import scales
from lamino_pal.ops.registry import REGISTRY
from lamino_pal.project import Scan


def run(project, name, **params):
    return dispatch.run(name, params, project=project, caller="cli")


def _scan(project, tag, ev=None):
    """Scan `tag` whose file's /lamino_pal records energy `ev`."""
    with h5py.File(project.work_dir / f"{tag}.h5", "w") as f:
        g = f.create_group("lamino_pal")
        if ev is not None:
            g.attrs["energy_ev"] = ev
    project.commit(lambda f: f.scan.append(Scan(tag=tag, kind="fly", h5=f"{tag}.h5", bin=2)))


@pytest.fixture
def xanes(project):
    run(project, "project.workflow", kind="lamino", xanes=True)
    for tag, ev in [("a", 8333.0), ("b", 8350.05), ("c", None)]:
        _scan(project, tag, ev)
    return project


def test_the_energy_ops_are_refused_in_a_project_without_energy_series(project):
    assert {n for n, o in REGISTRY.items() if o.xanes} == {"energy.series", "energy.reference", "energy.optics"}
    with pytest.raises(Refused, match="energy.reference is for a XANES project; this one has no \\[energy\\]"):
        run(project, "energy.reference", ref_ev=None)


def test_a_series_takes_each_scan_files_energy_and_holds_each_once(xanes):
    r = run(xanes, "energy.series", tags=["a", "b"], series="s")
    assert r.energies_ev == [8333.0, 8350.05]
    assert [(s.series, s.energy_ev) for s in xanes.reload().scan] == [("s", 8333.0), ("s", 8350.05), (None, None)]
    with pytest.raises(Refused, match=r"scans \['c'\] have no energy_ev .* pass energies_ev"):
        run(xanes, "energy.series", tags=["c"], series="s")
    with pytest.raises(ValidationError, match="series s holds 8333.0 eV twice"):
        run(xanes, "energy.series", tags=["c"], series="s", energies_ev=[8333.0])
    with pytest.raises(Refused, match="energies_ev: 2 for 1 tags"):
        run(xanes, "energy.series", tags=["c"], series="s", energies_ev=[8340.0, 8341.0])
    with pytest.raises(Refused, match=r"tags: \['a'\] repeated"):
        run(xanes, "energy.series", tags=["a", "a"], series="t")
    with pytest.raises(Refused, match=r"no scan \['z'\]"):
        run(xanes, "energy.series", tags=["z"], series="s", energies_ev=[8340.0])
    with pytest.raises(Refused, match="taken out of their series have none"):
        run(xanes, "energy.series", tags=["a"], series=None, energies_ev=[8333.0])
    run(xanes, "energy.series", tags=["c"], series="s", energies_ev=[8340.0])
    assert run(xanes, "energy.series", tags=["a"], series=None).energies_ev is None
    assert [(s.series, s.energy_ev) for s in xanes.reload().scan] == [(None, None), ("s", 8350.05), ("s", 8340.0)]


def test_the_reference_is_an_energy_a_series_holds(xanes):
    run(xanes, "energy.series", tags=["a", "b"], series="s")
    assert run(xanes, "energy.reference", ref_ev=8350.05).previous_ev is None
    with pytest.raises(ValidationError, match="ref_ev 8351.0 eV: no series holds it"):
        run(xanes, "energy.reference", ref_ev=8351.0)
    # Nor can its last scan leave the series while it is the reference.
    with pytest.raises(ValidationError, match="ref_ev 8350.05 eV: no series holds it"):
        run(xanes, "energy.series", tags=["b"], series=None)
    assert xanes.reload().energy.ref_ev == 8350.05
    assert run(xanes, "energy.reference", ref_ev=None).previous_ev == 8350.05
    run(xanes, "energy.series", tags=["b"], series=None)


def test_each_energy_is_scaled_to_the_references_magnification_by_the_series_lowest(xanes):
    run(xanes, "energy.series", tags=["a", "b", "c"], series="s", energies_ev=[8350.05, 8333.0, 8340.0])
    assert scales(xanes.data, "s") == {}
    r = run(xanes, "energy.optics", magnification=25.0, optical_axis_px=(499.5, 349.5))
    assert (r.previous_magnification, r.previous_optical_axis_px) == (None, None)
    assert scales(xanes.reload(), "s") == {}  # no reference yet
    run(xanes, "energy.reference", ref_ev=8340.0)
    f = xanes.reload()
    assert (f.energy.magnification, f.energy.optical_axis_px) == (25.0, (499.5, 349.5))

    # The object distance a grows with E as the focal length does; a + b stays
    # the lowest energy's a0 (m + 1). The image is b / a times the sample.
    def a_over_b(ev):
        return ev / (8333.0 * 26 - ev)

    got = scales(f, "s")
    assert got.keys() == {"a", "b", "c"} and got["c"] == 1.0
    for t, ev in [("a", 8350.05), ("b", 8333.0)]:
        assert got[t] == pytest.approx(a_over_b(8340.0) / a_over_b(ev), rel=1e-12)
    assert got["a"] < 1 < got["b"]  # a higher energy images smaller: read nearer the axis, enlarged
    assert scales(f, "t") == {}
    with pytest.raises(Refused, match="energies_ev: not positive and ascending"):
        _core.magnification_factors([8340.0, 8333.0], 25.0)
    with pytest.raises(Refused, match="magnification 1: not above 1"):
        _core.magnification_factors([8333.0], 1.0)
    with pytest.raises(ValidationError, match="greater than 1"):
        run(xanes, "energy.optics", magnification=0.5, optical_axis_px=None)
    r = run(xanes, "energy.optics", magnification=None, optical_axis_px=None)
    assert (r.previous_magnification, r.previous_optical_axis_px) == (25.0, (499.5, 349.5))
