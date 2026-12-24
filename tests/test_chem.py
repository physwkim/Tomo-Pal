import os
from pathlib import Path

import h5py
import numpy as np
import pytest
from pydantic import ValidationError
from test_energy import _blob, _decided, _final, _foreign, _frames, _refused, run

from tomo_pal import Refused, _core, dispatch
from tomo_pal.artifacts import save_h5
from tomo_pal.ops import REGISTRY
from tomo_pal.ops.chem import (
    FitParams,
    FitResult,
    _coefficients,
    _smoothed,
    _spectra,
    _within,
    dichroic_part,
    e50,
    fit_holds,
    fit_path,
    fits,
    spectrum_path,
    took_dichroism,
    white_line_quadratic,
)
from tomo_pal.ops.texture import SpectrumResult

EV = [8300.0, 8320.0, *np.arange(8336.0, 8365.0, 2.0), 8380.0, 8420.0, 8460.0]
SHAPE = (32, 64, 64)
FIT = {"series": "s", "pre_below_ev": 8334.0, "post_above_ev": 8370.0, "wl_range_ev": (8344.0, 8356.0)}


def _mu(e, wl):
    """An edge 8 eV below a white line at `wl`, over a background of 0.3."""
    return 0.3 + 1 / (1 + np.exp(-(e - (wl - 8)) / 2.2)) + 0.5 * np.exp(-(((e - wl) / 5.5) ** 2))


def _speck():
    """The distance from the speck's middle, 18 voxels off the rotation axis
    where the slices' disks are less than 15 across."""
    z, y, x = np.indices(SHAPE)
    return np.sqrt((z - 3) ** 2 + (y - 32) ** 2 + (x - 50) ** 2)


def _model():
    """The distance from the ball's middle, about the bead apart, the
    density of the ball of radius 11 with a void of radius 3, of the bead and
    of the speck not every projection saw, and the white line:
    rising by 6 eV from the ball's middle to its rim, the bead's at 8350 eV."""
    z, y, x = np.indices(SHAPE)
    r = np.sqrt((z - 16) ** 2 + (y - 32) ** 2 + (x - 26) ** 2)
    rb = np.sqrt((z - 16) ** 2 + (y - 32) ** 2 + (x - 52) ** 2)
    density = 1 / (1 + np.exp(2 * (r - 11))) - 1 / (1 + np.exp(2 * (r - 3))) + 1 / (1 + np.exp(2 * (rb - 3)))
    density = density + 1 / (1 + np.exp(2 * (_speck() - 3)))
    return r, rb < 6, density, np.where(rb < 6, 8350.0, 8347 + 6 * np.minimum(r / 11, 1) ** 2)


@pytest.fixture
def stacked(project, run_job):
    """Series s at EV, the reference at 8350 eV, registered and stacked; the
    stack's (z, y, x) box of the volumes."""
    run(project, "project.workflow", kind="lamino", xanes=True)
    tags = [f"e{i}" for i in range(len(EV))]
    for t in tags:
        _frames(project, t, np.stack([_blob((24, 20), (30, 64))] * 4))  # 20° makes SHAPE of them
    run(project, "scan.assign_group", tags=tags, group="g")
    run(project, "energy.series", tags=tags, series="s", energies_ev=EV)
    run(project, "energy.reference", ref_ev=8350.0)
    _decided(project)
    *_, density, wl = _model()
    for i, (t, e) in enumerate(zip(tags, EV)):
        _final(project, t, (density * _mu(e, wl) + 0.01 * np.random.default_rng(i).standard_normal(SHAPE)).astype("f4"))
    run_job(project, "energy.register", {"series": "s", "residual_limit_vox": 5.0})
    return project, run_job(project, "energy.stack", {"series": "s"}).box


def _maps(path):
    with h5py.File(path, "r") as f:
        return {k: v[()] for k, v in f.items()}, dict(f.attrs)


@pytest.mark.slow
def test_the_fit_finds_each_voxels_white_line_and_e50_over_the_largest_object(stacked, run_job):
    p, box = stacked
    r = run_job(p, "chem.fit", {**FIT, "sigma_vox": 0.0})
    assert (r.energies_ev, r.objects, r.artifacts) == (EV, 2, [str(p.work_dir / "artifacts/s_chem_fit_wl_quad5.h5")])
    got, attrs = _maps(r.artifacts[0])
    assert sorted(got) == [
        "concentration", "e50", "edge_jump", "energies", "histogram", "histogram_edges", "mask", "mean_spectrum",
        "peak_energies",
    ]
    with h5py.File(r.artifacts[0], "r") as f:
        assert {f[k].chunks for k in ("edge_jump", "mask", "peak_energies")} == {(1, *f["mask"].shape[1:])}
    assert FitParams.model_validate_json(attrs["params"]) == FitParams(**FIT, sigma_vox=0.0)
    assert {k: np.asarray(v).tolist() for k, v in attrs.items() if k not in ("meta", "params")} == {
        "pre_max": 8334.0, "post_min": 8370.0, "wl_range": [8344.0, 8356.0], "sigma": 0.0, "mask_frac": 0.25,
        "wl_method": "quad5", "wl_sigma": 0.0, "input_file": "s_stack.h5",
    }
    dist, bead, _, wl = (v[tuple(slice(a, b) for a, b in box)] for v in _model())
    mask = got["mask"] > 0
    assert r.voxels == mask.sum()
    # The void is filled in; the bead is another object, the speck none: it lies off volume.valid_fov's disk.
    speck = _speck()[tuple(slice(a, b) for a, b in box)] < 2
    assert speck.sum() > 20 and not mask[speck].any()
    assert (mask[dist < 2].all(), mask[(dist > 4.5) & (dist < 9)].all(), mask[bead].any()) == (True, True, False)
    assert np.isnan(got["peak_energies"][~mask]).all() and np.isnan(got["e50"][~mask]).all()
    lo, hi = FIT["wl_range_ev"]
    np.testing.assert_array_equal(got["concentration"], np.clip((got["peak_energies"] - lo) / (hi - lo), 0, 1))
    found = got["peak_energies"][np.isfinite(got["peak_energies"])]
    assert found.size > 0.99 * r.voxels
    np.testing.assert_array_equal(got["histogram"], np.histogram(found, 400, (lo, hi))[0])
    np.testing.assert_array_equal(got["histogram_edges"], np.linspace(lo, hi, 401))
    with h5py.File(p.work_dir / "artifacts/s_stack.h5", "r") as f:
        v = np.stack([f[f"reconstructions/{e:.2f}"][()][mask] for e in EV])
    E = np.array(EV)
    pre = E < FIT["pre_below_ev"]
    jump = got["edge_jump"][mask]
    np.testing.assert_allclose(got["mean_spectrum"], ((v - v[pre].mean(0)) / jump)[:, jump > 0].mean(1, np.float64), 1e-5, 1e-7)
    # Against the noiseless spectra: the white line is their maximum, 0.3 eV above `wl` where the edge still rises.
    inner = (dist > 4.5) & (dist < 9)
    dense = np.arange(8330.0, 8370.0, 0.001)
    top = dense[np.argmax(_mu(dense, 8350.0))] - 8350.0
    error = got["peak_energies"][inner] - (wl[inner] + top)
    assert np.sqrt(np.mean(error**2)) < 0.4 < wl[inner].std()
    post = E > FIT["post_above_ev"]
    e50 = []
    for w in wl[inner]:
        m = _mu(E, w)
        n = (m - m[pre].mean()) / (m[post].mean() - m[pre].mean())
        k = next(i for i in range(len(E)) if E[i] > FIT["pre_below_ev"] and n[i] >= 0.5)
        e50.append(E[k - 1] + (0.5 - n[k - 1]) * (E[k] - E[k - 1]) / (n[k] - n[k - 1]))
    assert np.sqrt(np.mean((got["e50"][inner] - np.array(e50)) ** 2)) < 0.15
    r = run_job(p, "chem.fit", {**FIT, "wl": "kernel"})
    assert r.artifacts == [str(p.work_dir / "artifacts/s_chem_fit_wl_kernel.h5")]
    got, attrs = _maps(r.artifacts[0])
    assert (attrs["wl_method"], attrs["wl_sigma"], attrs["sigma"]) == ("kernel", 1.5, 1.0)
    assert np.sqrt(np.mean((got["peak_energies"][inner] - (wl[inner] + top)) ** 2)) < 0.3
    r = run_job(p, "chem.fit", {**FIT, "space": "median", "spectrum": "savgol", "overwrite": True})
    got, attrs = _maps(r.artifacts[0])
    assert FitParams.model_validate_json(attrs["params"]) == FitParams(**FIT, space="median", spectrum="savgol")
    assert attrs["sigma"] == 0.0 and got["mask"][inner].all()
    assert np.sqrt(np.mean((got["peak_energies"][inner] - (wl[inner] + top)) ** 2)) < 0.4
    r = run_job(p, "chem.fit", {**FIT, "largest": False, "overwrite": True})
    assert _maps(r.artifacts[0])[0]["mask"][bead].any()
    assert fits(p, "s") == [p.work_dir / f"artifacts/s_chem_fit_wl_{k}.h5" for k in ("quad5", "kernel")]


@pytest.mark.slow
def test_a_mask_voxel_without_a_positive_jump_of_its_own_is_not_fitted_and_not_in_the_mean(stacked, run_job):
    p, box = stacked
    # Two holes in the ball's shell, which the mask fills in: one with no jump, one whose spectrum falls.
    none, falls = ((16 - box[0][0], 32 - box[1][0], x - box[2][0]) for x in (19, 33))
    with h5py.File(p.work_dir / "artifacts/s_stack.h5", "r+") as f:
        v = [f[f"reconstructions/{e:.2f}"] for e in EV]
        fell = [d[falls] for d in v][::-1]
        for d, value in zip(v, fell):
            d[none], d[falls] = 0.3, value
    got, _ = _maps(run_job(p, "chem.fit", {**FIT, "sigma_vox": 0.0}).artifacts[0])
    mask = got["mask"] > 0
    assert mask[none] and mask[falls] and got["edge_jump"][none] == 0 and got["edge_jump"][falls] < -0.5
    for at in (none, falls):
        assert all(np.isnan(got[k][at]) for k in ("peak_energies", "e50", "concentration"))
    fitted = mask & (got["edge_jump"] > 0)
    assert np.isfinite(got["peak_energies"][fitted]).mean() > 0.99
    with h5py.File(p.work_dir / "artifacts/s_stack.h5", "r") as f:
        v = np.stack([f[f"reconstructions/{e:.2f}"][()][fitted] for e in EV])
    pre = np.array(EV) < FIT["pre_below_ev"]
    mean = ((v - v[pre].mean(0)) / got["edge_jump"][fitted]).mean(1, np.float64)
    np.testing.assert_allclose(got["mean_spectrum"], mean, 1e-5, 1e-7)


@pytest.mark.slow
def test_the_fit_is_refused_while_the_stack_does_not_hold_or_an_edge_side_has_no_energy(stacked, run_job):
    p, _ = stacked
    # Refused at its submit, as a job; what the stack's data shows, at its run.
    op = REGISTRY["chem.fit"]
    with pytest.raises(Refused, match="series s has no energy below pre_below_ev: its energies run 8300..8460 eV"):
        dispatch.validate(op, {**FIT, "pre_below_ev": 8300.0}, p)
    with pytest.raises(Refused, match="series s has no energy above post_above_ev"):
        dispatch.validate(op, {**FIT, "post_above_ev": 8460.0}, p)
    with pytest.raises(Refused, match=r"series s has no energy in wl_range_ev 8321\.\.8335 eV.*: its energies are 8300, 8320, 8336, "):
        dispatch.validate(op, {**FIT, "wl_range_ev": (8321.0, 8335.0)}, p)
    with pytest.raises(Refused, match="series s has 20 energies; a window of 21 needs as many"):
        dispatch.validate(op, {**FIT, "spectrum": "savgol", "width": 21}, p)
    with pytest.raises(Refused, match=r"box \(\(0, 4\), \(500, 600\), \(0, 4\)\) holds no voxel of series s's stack"):
        dispatch.validate(op, {**FIT, "box": [(0, 4), (500, 600), (0, 4)]}, p)
    with pytest.raises(Refused, match=r"box \(\(0, 2\), \(0, 2\), \(0, 2\)\) of series s's stack lies outside what every projection saw"):
        dispatch.validate(op, {**FIT, "box": [(0, 2), (0, 2), (0, 2)]}, p)
    fit = Path(run_job(p, "chem.fit", FIT).artifacts[0])
    assert fits(p, "s") == [fit] and fit_holds(p, fit)
    run_job(p, "energy.register", {"series": "s", "residual_limit_vox": 5.0, "overwrite": True})
    assert not fit_holds(p, fit)
    with pytest.raises(Refused, match="series s's stack is of an earlier registration: stack it again"):
        dispatch.validate(op, {**FIT, "overwrite": True}, p)
    _final(p, "e3", np.zeros(SHAPE, "f4"))
    with pytest.raises(Refused, match="series s's registration does not hold for e3: register it again"):
        dispatch.validate(op, {**FIT, "overwrite": True}, p)
    # Every energy alike: no edge. Two energies each side keep their means exact.
    flat = (_model()[2] + 0.01 * np.random.default_rng(0).standard_normal(SHAPE)).astype("f4")
    for i in range(len(EV)):
        _final(p, f"e{i}", flat)
    run_job(p, "energy.register", {"series": "s", "overwrite": True})
    run_job(p, "energy.stack", {"series": "s", "overwrite": True})
    with pytest.raises(Refused, match="series s shows no edge: its edge jump's 99.5th percentile is 0"):
        run_job(p, "chem.fit", {**FIT, "post_above_ev": 8400.0, "overwrite": True})
    (p.work_dir / "artifacts/s_stack.h5").unlink()
    with pytest.raises(Refused, match="series s has no stack: stack it with energy.stack"):
        dispatch.validate(op, {**FIT, "overwrite": True}, p)


def test_the_fits_ranges_are_ordered_and_its_windows_odd():
    with pytest.raises(ValidationError, match="pre_below_ev is above post_above_ev"):
        FitParams(**{**FIT, "pre_below_ev": 8380.0})
    with pytest.raises(ValidationError, match="wl_range_ev is empty"):
        FitParams(**{**FIT, "wl_range_ev": (8350.0, 8350.0)})
    for even in ("size", "width", "points"):
        with pytest.raises(ValidationError, match="size, width and points are odd"):
            FitParams(**{**FIT, even: 4})
    # A fit written when it smoothed one way.
    assert FitParams(**FIT, smooth="gaussian", sigma_vox=2.0) == FitParams(**FIT, sigma_vox=2.0)
    assert FitParams(**FIT, smooth="savgol", width=7) == FitParams(**FIT, sigma_vox=0.0, spectrum="savgol", width=7)


def test_e50_is_none_where_under_two_energies_lie_above_the_pre_edge():
    E = np.arange(8330.0, 8371.0, 5.0)
    mun = np.linspace(0.0, 1.0, len(E), dtype="f4")[:, None]
    assert e50(E, mun, 8334.0)[0] == pytest.approx(8350.0)
    # pre_below_ev between the last two energies, and above the last.
    assert np.isnan(e50(E, mun, 8367.0)).all() and np.isnan(e50(E, mun, 8380.0)).all()


def test_a_quadratic_that_opens_upward_has_no_white_line():
    E = np.arange(8330.0, 8371.0, 5.0)
    wl = (8340.0, 8356.0)
    # A valley at 8346 eV: its largest sample in `wl` is 8355, and the quadratic about it is the valley's.
    valley, peak = (E - 8346.0) ** 2 / 100, 1 - (E - 8346.0) ** 2 / 100
    got = white_line_quadratic(E, np.stack([valley, peak], 1), wl, 5)
    assert np.isnan(got[0]) and got[1] == pytest.approx(8346.0)


def test_a_window_cut_to_under_three_energies_has_no_white_line():
    E = np.arange(8330.0, 8371.0, 5.0)
    rise = np.linspace(0.0, 1.0, len(E))
    # The largest sample is the series' last, or its first: the window is one energy, or two.
    got = white_line_quadratic(E, np.stack([rise, rise[::-1]], 1), (8329.0, 8371.0), 3)
    assert np.isnan(got).all()
    # One energy in from the first, two from the last, the window holds three.
    bump = np.stack([np.exp(-(((E - at) / 6.0) ** 2)) for at in (8336.0, 8359.0)], 1)
    np.testing.assert_allclose(white_line_quadratic(E, bump, (8329.0, 8371.0), 3), [8336.0, 8359.0], atol=0.5)


@pytest.mark.slow
def test_a_box_fits_one_grain_cut_from_those_it_touches_on_the_stacks_voxels(stacked, run_job):
    p, box = stacked
    dist, bead, *_ = (v[tuple(slice(a, b) for a, b in box)] for v in _model())
    whole_fit = run_job(p, "chem.fit", {**FIT, "largest": False}).artifacts[0]
    whole = _maps(whole_fit)[0]
    # The bead's box: the ball's rim runs into its side.
    at = np.argwhere(bead)
    cut = tuple((int(a) - 3, int(b) + 4) for a, b in zip(at.min(0), at.max(0)))
    inside = tuple(slice(a, b) for a, b in cut)
    r = run_job(p, "chem.fit", {**FIT, "box": cut, "neck_vox": 1})
    name = "s_chem_fit_wl_quad5" + "".join(f"_{k}{a}-{b}" for k, (a, b) in zip("zyx", cut)) + ".h5"
    assert (r.box, r.artifacts) == (cut, [str(p.work_dir / "artifacts" / name)])
    got, _ = _maps(r.artifacts[0])
    mask = got["mask"] > 0
    assert got["mask"].shape == whole["mask"].shape and r.voxels == mask.sum() == mask[inside].sum()
    assert mask[bead & (whole["mask"] > 0)].mean() > 0.9 and not mask[dist < 11].any()
    assert np.isnan(got["edge_jump"][0, 0, 0]) and np.isfinite(got["edge_jump"][inside]).all()
    # The jump is the whole stack's: the smoothing that finds the mask reads past the box.
    np.testing.assert_allclose(got["edge_jump"][inside], whole["edge_jump"][inside], atol=1e-5)
    assert abs(np.nanmedian(got["peak_energies"]) - 8350.3) < 0.5
    # A box's fit is one of the series' fits, and not its whole stack's.
    boxed = p.work_dir / "artifacts" / name
    assert fits(p, "s") == [boxed, Path(whole_fit)] and fit_holds(p, boxed)
    assert fits(p, "s", box=None) == [Path(whole_fit)] and fits(p, "s", box=cut) == [boxed]
    with pytest.raises(Refused, match="no object of series s is 41 voxels thick: lower neck_vox"):
        run_job(p, "chem.fit", {**FIT, "box": cut, "neck_vox": 20, "overwrite": True})
    far = ((0, 4), (500, 600), (0, 4))
    with pytest.raises(Refused, match=r"box .* holds no voxel of series s's stack, \("):
        run_job(p, "chem.fit", {**FIT, "box": far})
    with pytest.raises(ValidationError, match="box is empty on an axis"):
        FitParams(**FIT, box=((3, 3), (0, 4), (0, 4)))


@pytest.mark.slow
def test_a_box_reads_past_itself_by_the_slice_median_and_the_smoothing_in_space_together(stacked, run_job):
    p, box = stacked
    both = {**FIT, "largest": False, "median_px": 5, "space": "median"}
    whole = _maps(run_job(p, "chem.fit", both).artifacts[0])[0]
    cut = ((4, 24), (10, 30), (10, 30))
    inside = tuple(slice(a, b) for a, b in cut)
    got = _maps(run_job(p, "chem.fit", {**both, "box": cut}).artifacts[0])[0]
    np.testing.assert_allclose(got["edge_jump"][inside], whole["edge_jump"][inside], atol=1e-5)


@pytest.mark.parametrize("how", [{"sigma_vox": 1.5}, {"space": "median"}, {"space": "median", "size": 5}])
def test_the_fitted_spectra_are_smoothed_among_the_masks_voxels_alone_and_then_each_in_energy(how):
    rng = np.random.default_rng(0)
    z, y, x = np.indices((14, 20, 20))
    mask = (z - 7) ** 2 + (y - 9) ** 2 + (x - 10) ** 2 < 36
    mask[:, 0, 0] = True  # a column along the volume's edge
    # In the mask each energy is level but for a little noise; off it, far away.
    level = np.linspace(1.0, 3.0, 9) ** 2
    V = [np.where(mask, e + 0.01 * rng.standard_normal(mask.shape), 50 * rng.standard_normal(mask.shape)) for e in level]
    V = [v.astype("f4") for v in V]
    p = FitParams(**FIT, **how)
    got = _within(V, (0, 14), mask, p)
    assert got.shape == (9, mask.sum()) and np.abs(got - level[:, None]).max() < 0.03
    # The mask's noise is smoothed: less than a voxel's own.
    raw = np.stack([v[mask] for v in V])
    assert np.abs(got - level[:, None]).std() < 0.6 * np.abs(raw - level[:, None]).std()
    # Among every voxel, as the mask is found, the rim takes the ground in.
    assert np.abs(_smoothed(V, (0, 14), p)[:, mask] - level[:, None]).max() > 1
    # Rows read apart come out as the whole's.
    parts = [_within(V, r, mask, p) for r in ((0, 3), (3, 4), (4, 14))]
    np.testing.assert_array_equal(np.concatenate(parts, 1), got)
    # Each spectrum after: a quadratic in energy passes Savitzky-Golay, order 2, as it is.
    both = _spectra(got, p.model_copy(update={"spectrum": "savgol"}))
    assert np.abs(both - level[:, None]).max() < 0.03 and not np.array_equal(both, got)
    assert np.abs(both - level[:, None]).std() < np.abs(got - level[:, None]).std()


@pytest.mark.gpu
@pytest.mark.parametrize("size", [3, 5])
def test_the_gpus_median_is_the_hosts(size):
    """`_smoothed` and `_within` give the same medians on a GPU and off it,
    the volume's ends included."""
    rng = np.random.default_rng(3)
    V = [rng.normal(size=(7, 12, 13)).astype(np.float32) for _ in range(2)]
    mask = rng.random((7, 12, 13)) < 0.6
    p = FitParams(series="s", pre_below_ev=1, post_above_ev=2, wl_range_ev=(1, 2), space="median", size=size)
    with _core.Devices([0]):
        got = [_smoothed(V, (0, 7), p, True), _within(V, (2, 7), mask, p, True)]
    want = [_smoothed(V, (0, 7), p), _within(V, (2, 7), mask, p)]
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)


def _dichroism(e):
    """A coefficient spectrum about the white line, 0 at the edge's two sides."""
    e = np.asarray(e)
    return np.where((e > 8334) & (e < 8370), -0.4 * np.exp(-(((e - 8354) / 5.0) ** 2)), 0.0)


def _spectrum_result(ev, coefficient):
    return SpectrumResult(series="s", energies_ev=list(ev), coefficient=list(coefficient), lines=[1.0], angles=1)


def _spectrum(project, ev, coefficient):
    """Series s' texture spectrum of `coefficient` at energies `ev`, as chem.texture_spectrum writes one."""
    meta = _spectrum_result(ev, coefficient).model_dump(mode="json", exclude={"artifacts"})
    save_h5(spectrum_path(project, "s"), meta)


def _fit_result(series):
    return FitResult(series=series, energies_ev=EV, stack=(0, 0), voxels=0, objects=0, white_line_ev=None, e50_ev=None)


def test_a_texture_spectrum_file_is_read_as_the_series_spectrum_only_when_it_is_one(project):
    path, E = spectrum_path(project, "s"), np.array(EV)
    for _ in _foreign(path, _spectrum_result(EV, _dichroism(E)), _fit_result("s")):
        with _refused(path, "chem.texture_spectrum's"):
            _coefficients(project, "s", E)
    _spectrum(project, EV, _dichroism(E))
    np.testing.assert_array_equal(_coefficients(project, "s", E), _dichroism(E))


def test_a_series_fits_are_its_chem_fit_files_alone(project):
    # The glob of their names matches more: a fit of series s_chem_fit_wl_a, and tag s_chem_fit_wl_x's curve loop.
    art = project.work_dir / "artifacts"
    art.mkdir()

    def fit(series, **asked):
        p = FitParams(**{**FIT, "series": series, **asked})
        meta = _fit_result(series).model_dump_json(exclude={"artifacts"})
        with h5py.File(fit_path(project, p), "w") as h:
            h.attrs.update(meta=meta, params=p.model_dump_json(exclude={"overwrite"}))
        return fit_path(project, p)

    quad5, kernel, a = fit("s"), fit("s", wl="kernel"), fit("s_chem_fit_wl_a")
    os.utime(quad5, ns=(0, 10**9))
    os.utime(kernel, ns=(0, 2 * 10**9))
    save_h5(art / "s_chem_fit_wl_x_rounds.h5", {"new_tag": "s_chem_fit_wl_x"}, layer=np.zeros((2, 2), "f4"))
    # Series t's fit copied to a name of s'.
    tex = art / "s_chem_fit_wl_quad5_tex.h5"
    os.replace(fit("t", dichroism=True), tex)
    assert fits(project, "s") == [kernel, quad5] and fits(project, "s_chem_fit_wl_a") == [a]
    for _ in _foreign(tex, _fit_result("s"), _spectrum_result(EV, [0.0] * len(EV))):
        assert fits(project, "s") == [kernel, quad5]


def test_a_spectrums_dichroic_part_is_what_follows_the_coefficients_and_a_moved_white_line_has_none():
    E = np.array(EV)
    mean, g = _mu(E, 8350.0) - _mu(E[0], 8350.0), _dichroism(E)
    part = dichroic_part(E, mean, g)
    assert part @ (2.5 * mean + 0.7 * g) == pytest.approx(0.7)
    moved = _mu(E, 8350.3) - _mu(E[0], 8350.3)
    assert abs(part @ moved) < 0.02 and abs(np.linalg.pinv(np.c_[mean, g])[1] @ moved) > 0.1


@pytest.mark.slow
def test_the_fit_takes_each_voxels_dichroism_out_by_the_texture_spectrum(stacked, run_job):
    p, box = stacked
    # Refused at its submit, as a job.
    op = REGISTRY["chem.fit"]
    with pytest.raises(Refused, match="series s has no texture spectrum: read it with chem.texture_spectrum"):
        dispatch.validate(op, {**FIT, "dichroism": True}, p)
    _spectrum(p, EV[:-1], [0.0] * (len(EV) - 1))
    with pytest.raises(Refused, match="series s's texture spectrum is of other energies than its stack"):
        dispatch.validate(op, {**FIT, "dichroism": True}, p)
    _spectrum(p, EV, [0.0] * len(EV))
    with pytest.raises(Refused, match="series s's texture spectrum names no dichroism to take out of 20 energies"):
        dispatch.validate(op, {**FIT, "dichroism": True}, p)
    _spectrum(p, EV, _dichroism(EV))
    # A ball of one white line, the dichroism of its upper half the reverse of its lower's: none in the mean.
    z = np.indices(SHAPE)[0]
    r, _, density, _ = _model()
    for i, e in enumerate(EV):
        noise = 0.002 * np.random.default_rng(i).standard_normal(SHAPE)
        _final(p, f"e{i}", (density * (_mu(e, 8350.0) + np.sign(16 - z) * _dichroism(e)) + noise).astype("f4"))
    run_job(p, "energy.register", {"series": "s", "residual_limit_vox": 5.0, "overwrite": True})
    run_job(p, "energy.stack", {"series": "s", "overwrite": True})
    plain = Path(run_job(p, "chem.fit", {**FIT, "sigma_vox": 0.0}).artifacts[0])
    out = Path(run_job(p, "chem.fit", {**FIT, "sigma_vox": 0.0, "dichroism": True}).artifacts[0])
    assert out.name == "s_chem_fit_wl_quad5_tex.h5" and (took_dichroism(plain), took_dichroism(out)) == (False, True)
    assert fits(p, "s") == [out, plain] and fits(p, "s", dichroism=False) == [plain] and fits(p, "s", dichroism=True) == [out]
    upper, lower = ((s * (z - 16) > 0)[tuple(slice(a, b) for a, b in box)] for s in (-1, 1))
    got = {q: _maps(q)[0] for q in (plain, out)}
    mask = got[out]["mask"] > 0
    np.testing.assert_array_equal(mask, got[plain]["mask"] > 0)
    split = {q: [float(np.nanmedian(m["peak_energies"][mask & s])) for s in (upper, lower)] for q, m in got.items()}
    assert split[plain][1] - split[plain][0] > 1.0
    E = np.array(EV)
    clean = float(white_line_quadratic(E, _mu(E, 8350.0)[:, None], FIT["wl_range_ev"], 5)[0])  # as a fit reads the ball's
    assert split[out] == pytest.approx([clean, clean], abs=0.05)
    assert np.nanstd(got[out]["peak_energies"][mask]) < 0.25 * np.nanstd(got[plain]["peak_energies"][mask])


def test_the_slice_median_cap_and_map_gaussian_are_asked_for_and_checked():
    d = FitParams(**FIT)
    assert (d.median_px, d.cap, d.voxel_um, d.map_sigma_vox) == (0, False, None, 0.0)
    with pytest.raises(ValidationError, match="median_px is odd"):
        FitParams(**FIT, median_px=4)
    with pytest.raises(ValidationError, match="cap needs voxel_um"):
        FitParams(**FIT, cap=True)


def test_each_slice_is_median_filtered_before_the_smoothing_in_space(tmp_path):
    """A hot voxel in one energy is gone with the 3 x 3 slice median and kept
    without it; the gaussian then works on the median's output."""
    from scipy import ndimage

    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 0.01, (2, 6, 16, 16)).astype("f4")
    v[1, 3, 8, 8] = 50.0
    with h5py.File(tmp_path / "s.h5", "w") as f:
        V = [f.create_dataset(f"e{i}", data=v[i]) for i in range(2)]
        off = _smoothed(V, (2, 5), FitParams(**FIT, sigma_vox=0.0))
        on = _smoothed(V, (2, 5), FitParams(**FIT, sigma_vox=0.0, median_px=3))
        assert off[1, 1, 8, 8] == 50.0 and on[1, 1, 8, 8] < 1.1
        np.testing.assert_array_equal(on[0], ndimage.median_filter(v[0], (1, 3, 3), mode="nearest")[2:5])
        both = _smoothed(V, (2, 5), FitParams(**FIT, sigma_vox=1.0, median_px=3))
        want = ndimage.gaussian_filter(ndimage.median_filter(v[1], (1, 3, 3), mode="nearest"), 1.0)[2:5]
        np.testing.assert_allclose(both[1], want, rtol=1e-6)
        mask = np.ones(v.shape[1:], bool)
        got = _within(V, (2, 5), mask, FitParams(**FIT, sigma_vox=0.0, median_px=3))
        np.testing.assert_array_equal(got, on.reshape(2, -1))


@pytest.mark.slow
def test_the_map_gaussian_comes_last_and_reads_the_masks_voxels_alone(stacked, run_job):
    """The slice median, no smoothing in space, the fit, then a gaussian of
    1 voxel on the fitted maps that reads only the mask's voxels; the
    concentration and the histogram follow the smoothed white line."""
    from scipy import ndimage

    p, _ = stacked
    plain = {**FIT, "sigma_vox": 0.0, "median_px": 3}
    raw = _maps(run_job(p, "chem.fit", plain).artifacts[0])[0]
    got, attrs = _maps(run_job(p, "chem.fit", {**plain, "map_sigma_vox": 1.0, "overwrite": True}).artifacts[0])
    assert (attrs["sigma"], attrs["median"], attrs["map_sigma"]) == (0.0, 3, 1.0)
    for k in ("e50", "peak_energies"):
        ok = np.isfinite(raw[k])
        num = ndimage.gaussian_filter(np.where(ok, raw[k], 0).astype("f4"), 1.0)
        den = ndimage.gaussian_filter(ok.astype("f4"), 1.0)
        np.testing.assert_allclose(got[k][ok], (num / den)[ok], rtol=1e-5)
        assert np.isnan(got[k][~ok]).all()
        assert np.nanstd(got[k]) < np.nanstd(raw[k])
    lo, hi = FIT["wl_range_ev"]
    np.testing.assert_array_equal(got["concentration"], np.clip((got["peak_energies"] - lo) / (hi - lo), 0, 1))
    wl = got["peak_energies"][np.isfinite(got["peak_energies"])]
    np.testing.assert_array_equal(got["histogram"], np.histogram(wl, 400, (lo, hi))[0])


@pytest.mark.slow
def test_the_cap_correction_runs_before_the_map_gaussian_and_keeps_the_maps(stacked, run_job):
    """The cap's direction term is taken out of the fitted maps; the
    particles and the term are written, the mean barely moves."""
    p, _ = stacked
    plain = {**FIT, "sigma_vox": 0.0, "median_px": 3}
    raw = _maps(run_job(p, "chem.fit", plain).artifacts[0])[0]
    r = run_job(p, "chem.fit", {**plain, "cap": True, "voxel_um": 0.5, "overwrite": True})
    got, attrs = _maps(r.artifacts[0])
    assert attrs["cap"] and r.cap_particles >= 1 and r.cap_white_line_ev is not None
    assert got["particles"].max() >= 1 and ((got["particles"] > 0) <= (got["mask"] > 0)).all()
    assert got["cap_peak_energies"].shape == got["cap_e50"].shape == (7, 10, 9)
    for k in ("e50", "peak_energies"):
        ok = np.isfinite(raw[k])
        np.testing.assert_array_equal(np.isfinite(got[k]), ok)
        assert abs(np.nanmean(got[k]) - np.nanmean(raw[k])) < 0.05
    lo, hi = FIT["wl_range_ev"]
    np.testing.assert_array_equal(got["concentration"], np.clip((got["peak_energies"] - lo) / (hi - lo), 0, 1))
    wl = got["peak_energies"][np.isfinite(got["peak_energies"])]
    np.testing.assert_array_equal(got["histogram"], np.histogram(wl, 400, (lo, hi))[0])
