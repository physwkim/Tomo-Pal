import json

import h5py
import numpy as np
import pytest

from conftest import phantom

from tomo_pal import Refused, TomoPalError, _core


@pytest.fixture
def dxchange(tmp_path):
    """4 projections of 6x8 with 2 flats and a nonzero dark."""
    rng = np.random.default_rng(1)
    path = tmp_path / "s.h5"
    with h5py.File(path, "w") as f:
        f["exchange/data"] = rng.integers(200, 800, (4, 6, 8)).astype("u2")
        f["exchange/data_white"] = rng.integers(900, 1000, (2, 6, 8)).astype("u2")
        f["exchange/data_dark"] = rng.integers(10, 20, (1, 6, 8)).astype("u2")
        f["exchange/theta"] = np.array([0, 90, 180, 270], "f4")
    return path


def test_prep_frames_are_minus_log_of_the_flat_dark_ratio(dxchange):
    with h5py.File(dxchange) as f:
        d, w, k = (f[f"exchange/{n}"][()].astype("f8") for n in ["data", "data_white", "data_dark"])
    want = -np.log((d - k.mean(0)) / (w.mean(0) - k.mean(0)))
    got = _core.prep_frames(dxchange, [2, 0])
    assert (got.shape, got.dtype) == ((2, 6, 8), np.float32)
    np.testing.assert_allclose(got, want[[2, 0]], rtol=1e-5)
    np.testing.assert_allclose(_core.mean_projection(dxchange, 2), want[[0, 2]].mean(0), rtol=1e-5)
    with pytest.raises(Refused, match="projection 4"):
        _core.prep_frames(dxchange, [4])
    with pytest.raises(TomoPalError):
        _core.prep_frames(dxchange.with_name("none.h5"), [0])


def test_flats_at_both_ends_of_the_scan_correct_each_frame_by_its_place(dxchange):
    with h5py.File(dxchange, "a") as f:
        f["exchange/theta_white"] = np.array([360, 0], "f4")
        d, w, k = (f[f"exchange/{n}"][()].astype("f8") for n in ["data", "data_white", "data_dark"])
    k = k.mean(0)
    at = np.arange(4)[:, None, None] / 4
    want = -np.log((d - k) / (w[1] * (1 - at) + w[0] * at - k))
    np.testing.assert_allclose(_core.prep_frames(dxchange, [3, 1]), want[[3, 1]], rtol=1e-5)
    np.testing.assert_allclose(_core.Stack(dxchange).frames([3, 1]), want[[3, 1]], rtol=1e-5)
    dark, flat, drift, weight = _core.flat_field(dxchange)
    np.testing.assert_allclose(dark, k)
    np.testing.assert_allclose(flat, w[1])
    np.testing.assert_allclose(drift, w[0] - w[1])
    np.testing.assert_allclose(weight, [0, 0.25, 0.5, 0.75])


def test_stack_loads_the_whole_file(dxchange):
    s = _core.Stack(dxchange)
    assert s.shape == (4, 6, 8)
    assert s.nbytes == 4 * 6 * 8 * 4


def test_stack_frames_are_the_prepped_file_frames(dxchange):
    s = _core.Stack(dxchange)
    got = s.frames([2, 0])
    assert (got.shape, got.dtype) == ((2, 6, 8), np.float32)
    np.testing.assert_array_equal(got, _core.prep_frames(dxchange, [2, 0]))
    with pytest.raises(Refused, match="out of range"):
        s.frames([4])


def test_a_binned_stack_is_the_logged_block_mean_of_the_transmission(dxchange):
    s = _core.Stack(dxchange)
    p = s.frames([0, 1, 2, 3]).astype("f8")
    b = s.binned(4)
    assert b.shape == (4, 1, 2)
    want = -np.log(np.exp(-p[:, :4, :8]).reshape(4, 1, 4, 2, 4).mean((2, 4)))
    np.testing.assert_allclose(b.frames([0, 1, 2, 3]), want, rtol=1e-5)
    with pytest.raises(Refused, match="bin 0"):
        s.binned(0)


def test_a_volume_two_slices_thick_registers():
    # sitk's B-spline taps run two samples past an edge, past both of an axis of two.
    rng = np.random.default_rng(0)
    shape = (2, 96, 96)
    _, y, x = np.indices(shape)

    def plate(dx):
        spots = sum(np.exp(-((y - cy) ** 2 + (x - cx - dx) ** 2) / 6.0) for cy in range(16, 96, 16) for cx in range(16, 96, 16))
        return (spots + 0.01 * rng.standard_normal(shape)).astype(np.float32)

    found, field = _core.register_volume(plate(0), plate(1.5), (0.3, 0.3), (6, 6, 1), (33, 33, 2))
    assert json.loads(found)["offset"][0] == pytest.approx(1.5, abs=0.05) and field.shape == (3, 2, 33, 33)


def test_register_shift_moves_moving_onto_reference():
    y, x = np.mgrid[:64, :64]
    blob = lambda cy, cx: np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 20).astype("f4")  # noqa: E731
    dy, dx = _core.register_shift(blob(30, 30), blob(27, 35), 10.0)
    assert (dy, dx) == pytest.approx((3.0, -5.0), abs=0.11)


@pytest.mark.parametrize("turn_deg", [180, 360])
def test_the_center_estimates_find_a_phantoms_axis(tmp_path, turn_deg):
    theta = np.arange(180) * turn_deg / 180
    st = _core.Stack(phantom(tmp_path / "p.h5", theta, 66.25))
    assert st.center_vo((2, 5), 20.0) == pytest.approx(66.25, abs=0.01)
    assert st.center_entropy((2, 5)) == pytest.approx(66.25, abs=0.25)
    # Phase correlation lands on a quarter pixel.
    assert st.center_pc((0, int(np.argmin(np.abs(theta - 180))))) == pytest.approx(66.25, abs=0.25)


def test_a_center_estimate_refuses_rows_off_the_detector_and_a_short_turn(tmp_path):
    st = _core.Stack(phantom(tmp_path / "p.h5", np.arange(180) * 1.0, 60.5))
    with pytest.raises(Refused, match=r"rows \(6, 8\) are not within the 8 detector rows"):
        st.center_vo((6, 8), 20.0)
    with pytest.raises(Refused, match=r"rows \(5, 4\) are not within"):
        st.center_entropy((5, 4))
    with pytest.raises(Refused, match=r"projection 180 out of range \(nproj 180\)"):
        st.center_pc((0, 180))
    short = _core.Stack(phantom(tmp_path / "q.h5", np.arange(170) * 1.0, 60.5))
    with pytest.raises(Refused, match="the scan covers 169.0°, short of the half turn Vo reads"):
        short.center_vo((2, 5), 20.0)


def test_grid_and_judge_sweep():
    c = _core.grid(10.0, 1.0, 0.5)
    assert c == [9.0, 9.5, 10.0, 10.5, 11.0]
    v = json.loads(_core.judge_sweep(c, [1.0, 2.0, 5.0, 2.0, 1.0]))
    assert (v["kind"], v["index"], v["value"], v["rivals"]) == ("resolved", 2, 10.0, [])
    assert json.loads(_core.judge_sweep(c, [5.0, 4.0, 3.0, 2.0, 1.0]))["kind"] == "railed"
    with pytest.raises(Refused, match="5 candidates and 2 scores"):
        _core.judge_sweep(c, [1.0, 2.0])


def test_recipe_config_refuses_what_a_reconstruction_would():
    c = json.loads(_core.recipe_config(json.dumps({"algorithm": "fourierrec"})))
    assert (c["algorithm"], c["filter_name"], c["dtype"]) == ("fourierrec", "parzen", "float32")
    for recipe, why in [
        ({"filter": "shepp"}, "has no field filter"),
        ({"algorithm": "fbp,sirt"}, "is a chain"),
        ({"dtype": "int8"}, "unknown dtype"),
        ({"num_iter": "x"}, "expected usize"),
        ({"remove_ring": True, "ring_rwidth": 0}, "ring_rwidth"),
        ([], "not a table"),
    ]:
        with pytest.raises(Refused, match=why):
            _core.recipe_config(json.dumps(recipe))


def test_valid_fov_spans_the_reconstruction_depth():
    depth = _core.lamino_depth(1024, 20.0)
    v = json.loads(_core.valid_fov(1024, 1024, 504.0, 20.0))
    assert (v["depth"], len(v["radius"])) == (depth, depth)
    z0, z1 = v["full_z"]
    assert 0 < z0 < z1 < depth - 1
    assert all(r >= v["r_lateral"] for r in v["radius"][z0 : z1 + 1])


def test_a_parallel_beam_valid_fov_spans_the_detector_rows():
    v = json.loads(_core.valid_fov(1024, 64, 504.0))
    assert (v["depth"], len(v["radius"])) == (64, 64)
    assert v["full_z"] == [0, 63]


def test_focus_by_z_ranks_the_sharp_slice_first():
    vol = np.zeros((3, 32, 32), "f4")
    vol[1, 8:24, 8:24] = 1.0
    f = _core.focus_by_z(vol)
    assert len(f) == 3 and f[1] > 0 and f[0] == f[2] == 0


@pytest.fixture
def turn(tmp_path):
    """16 projections of 8x32 over a full turn: big enough to reconstruct."""
    rng = np.random.default_rng(3)
    path = tmp_path / "t.h5"
    with h5py.File(path, "w") as f:
        f["exchange/data"] = rng.integers(400, 600, (16, 8, 32)).astype("u2")
        f["exchange/data_white"] = np.full((1, 8, 32), 1000, "u2")
        f["exchange/data_dark"] = np.zeros((1, 8, 32), "u2")
        f["exchange/theta"] = np.arange(16, dtype="f4") * 22.5
    return path


def test_select_keeps_the_named_projections(turn):
    s = _core.Stack(turn)
    assert s.select([1, 3, 5]).shape == (3, 8, 32)
    with pytest.raises(TomoPalError, match="out of range"):
        s.select([16])


@pytest.mark.gpu
def test_a_fired_cancel_stops_the_center_sweep(turn, on_gpu):
    s = _core.Stack(turn)
    sl = s.default_slice(20.0)
    frames, focus, scored = s.center_sweep(20.0, sl, None, [15.5, 16.0], _core.CancelToken())
    assert frames.shape[0] == len(focus) == 2 and scored == (sl, sl)
    cancel = _core.CancelToken()
    cancel.cancel()
    with pytest.raises(TomoPalError, match="cancelled"):
        s.center_sweep(20.0, sl, (sl - 1, sl + 1), [15.5, 16.0], cancel)


@pytest.mark.gpu
def test_a_band_sweep_reports_each_candidate_scored(turn, on_gpu):
    s = _core.Stack(turn)
    sl = s.default_slice(20.0)
    said = []
    s.center_sweep(20.0, sl, (sl - 1, sl + 1), [15.5, 16.0, 16.5], None, lambda done, of: said.append((done, of)))
    assert said == [(1, 3), (2, 3), (3, 3)]

    def raises(done, of):
        raise ValueError("from progress")

    with pytest.raises(ValueError, match="from progress"):
        s.center_sweep(20.0, sl, (sl - 1, sl + 1), [15.5, 16.0], None, raises)


@pytest.mark.gpu
def test_a_fired_cancel_stops_the_tilt_scan(turn, on_gpu):
    s = _core.Stack(turn)
    assert len(json.loads(s.tilt_scan(16.0, [20.0], None, _core.CancelToken()))) == 1
    cancel = _core.CancelToken()
    cancel.cancel()
    with pytest.raises(TomoPalError, match="cancelled"):
        s.tilt_scan(16.0, [20.0], None, cancel)


@pytest.mark.gpu
def test_planes_cross_at_the_voxel(turn, on_gpu):
    s = _core.Stack(turn)
    recipe = json.dumps({"algorithm": "fourierrec"})
    rh = s.depth(20.0)
    z, y, x = rh // 2, 10, 20
    rows = []
    sl, xz, yz = s.planes(recipe, 16.0, 20.0, (z, y, x), lambda done, n: rows.append((done, n)))
    assert (sl.shape, xz.shape, yz.shape) == ((32, 32), (rh, 32), (rh, 32))
    assert rows[-1] == (rh, rh)
    np.testing.assert_array_equal(xz[z], sl[y])
    np.testing.assert_array_equal(yz[z], sl[:, x])
    assert np.abs(sl).max() > 0
    with pytest.raises(Refused, match="outside"):
        s.planes(recipe, 16.0, 20.0, (rh, y, x))

    def stop(done, n):
        raise KeyError("stop")

    with pytest.raises(KeyError, match="stop"):
        s.planes(recipe, 16.0, 20.0, (z, y, x), stop)


@pytest.mark.gpu
def test_band_holds_the_rows_planes_slices(turn, on_gpu):
    s = _core.Stack(turn)
    recipe = json.dumps({"algorithm": "fourierrec"})
    rh = s.depth(20.0)
    z0, z1 = 1, rh - 2
    rows = []
    b = s.band(recipe, 16.0, 20.0, (z0, z1), lambda done, n: rows.append((done, n)))
    assert b.shape == (z1 - z0 + 1, 32, 32)
    assert rows[-1] == (rh, rh)
    for z in (z0, rh // 2, z1):
        sl = s.planes(recipe, 16.0, 20.0, (z, 0, 0))[0]
        np.testing.assert_allclose(b[z - z0], sl, rtol=1e-5, atol=1e-6 * np.abs(sl).max())
    for z in ((0, rh), (3, 2)):
        with pytest.raises(Refused, match="not within"):
            s.band(recipe, 16.0, 20.0, z)


@pytest.mark.gpu
def test_a_parallel_beam_band_holds_only_its_rows_planes_slices(turn, on_gpu):
    # fbp: fourierrec's pair packing and atomic gather tie a row to the
    # rows reconstructed with it at the 1e-4 level.
    s = _core.Stack(turn)
    recipe = json.dumps({"algorithm": "fbp"})
    assert s.depth(None) == s.depth() == 8
    rows = []
    b = s.band(recipe, 16.0, None, (2, 5), lambda done, n: rows.append((done, n)))
    assert b.shape == (4, 32, 32) and rows[-1] == (4, 4)
    for z in (2, 5):
        sl = s.planes(recipe, 16.0, None, (z, 0, 0))[0]
        np.testing.assert_allclose(b[z - 2], sl, rtol=1e-5, atol=1e-6 * np.abs(sl).max())
    assert np.abs(b).max() > 0


@pytest.mark.parametrize("tilt", [None, 20.0])
@pytest.mark.gpu
def test_focus_rows_scores_the_rows_band_reconstructs(turn, tilt, on_gpu):
    s = _core.Stack(turn)
    recipe = json.dumps({"algorithm": "fourierrec"})
    z0, z1 = 2, 5
    b = s.band(recipe, 16.0, tilt, (z0, z1))
    focus, z, layer = s.focus_rows(recipe, 16.0, tilt, (z0, z1))
    np.testing.assert_allclose(focus, _core.focus_by_z(b), rtol=1e-4)
    assert z == s.default_slice(tilt, (z0, z1))
    np.testing.assert_allclose(layer, b[z - z0], rtol=1e-5, atol=1e-5 * np.abs(b).max())
    with pytest.raises(Refused, match="not within"):
        s.focus_rows(recipe, 16.0, tilt, (z1, z0))


@pytest.mark.gpu
def test_shift_gradient_dots_the_band_frames_with_the_projection_derivatives(turn, on_gpu):
    s = _core.Stack(turn)
    rh = s.depth(20.0)
    g = np.random.default_rng(4).normal(size=(rh - 2, 32, 32)).astype("f4")
    rp = _core.LaminoReprojector(g, 1, rh, 20.0, 16.0, 8)
    # No filter: the derivatives as they are.
    q = rp.project((np.arange(16) * 22.5).tolist())
    m = s.frames(list(range(16)))
    want = np.stack([(q * np.gradient(m, axis=a)).sum((1, 2)) for a in (2, 1)], 1)
    none = json.dumps({"filter_name": "none"})
    got = rp.shift_gradient(s, none)
    assert (got.shape, got.dtype) == ((16, 2), np.float64)
    tol = 1e-5 * np.abs(want).max()
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=tol)
    np.testing.assert_allclose(rp.shift_gradient(s.select([3, 1]), none), want[[3, 1]], rtol=1e-4, atol=tol)
    assert np.abs(rp.shift_gradient(s, json.dumps({"filter_name": "parzen"})) - want).max() > 100 * tol
    with pytest.raises(Refused, match="shift gradient needs frames"):
        _core.LaminoReprojector(g, 1, rh, 20.0, 16.0, 6).shift_gradient(s, "{}")


@pytest.mark.gpu
def test_band_focus_scores_the_moved_band_as_linerec_reconstructs_it(turn, on_gpu):
    s = _core.Stack(turn)
    rh = s.depth(20.0)
    z = (1, rh - 2)
    rng = np.random.default_rng(5)
    dy, dx = (rng.normal(0, 0.5, 16).astype("f4").tolist() for _ in range(2))
    bf = s.band_focus(json.dumps({"filter_name": "shepp"}), 20.0, z, True)
    got = bf.profile(dy, dx, 16.3)
    # Frames kept in host memory score the same.
    host = s.band_focus(json.dumps({"filter_name": "shepp"}), 20.0, z, False)
    np.testing.assert_allclose(host.profile(dy, dx, 16.3), got, rtol=1e-5)
    linerec = json.dumps({"algorithm": "linerec", "filter_name": "shepp"})
    want = _core.focus_by_z(s.moved(dy, dx, 0.0).band(linerec, 16.3, 20.0, z))
    np.testing.assert_allclose(got, want, rtol=1e-4)
    profile, shift, center = bf.gradient(dy, dx, 16.3)
    np.testing.assert_allclose(profile, got, rtol=1e-6)
    assert (shift.shape, shift.dtype, type(center)) == ((16, 2), np.float64, float)
    with pytest.raises(Refused, match="not inside depth"):
        s.band_focus("{}", 20.0, (0, rh), True)
    with pytest.raises(Refused, match="stripe or phase"):
        s.band_focus(json.dumps({"remove_stripe_method": "fw"}), 20.0, z, True)
    with pytest.raises(Refused, match="dy and dx"):
        bf.profile(dy[1:], dx, 16.3)
