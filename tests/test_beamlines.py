"""scan.import_from: each beamline's layout, as dxchange's reader of that
name finds it, becomes the DXchange file the program works on."""

import h5py
import numpy as np
import pytest
import tifffile

from lamino_pal import Refused, _core, dispatch

H, W = 4, 6
PROJ, FLAT, DARK = 100, 1000, 10  # frame k of each holds its base + k throughout


def _tif(path, value, swap=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.full((H, W), value, "u2")
    tifffile.imwrite(path, a.byteswap() if swap else a)


def _stack(base, n):
    return np.stack([np.full((H, W), base + k, "u2") for k in range(n)])


def _tomoscan(d):
    with h5py.File(d / "s.h5", "w") as f:
        f["exchange/data"] = _stack(PROJ, 4)
        f["exchange/data_white"] = _stack(FLAT, 2)
        f["exchange/data_dark"] = _stack(DARK, 1)
        f["exchange/theta"] = np.array([0.0, 45.0, 90.0, 135.0])
    return "s.h5", {}


def _nexus(d):
    # dark, flat, four projections, flat
    key = [2, 1, 0, 0, 0, 0, 1]
    frames = {0: iter(_stack(PROJ, 4)), 1: iter(_stack(FLAT, 2)), 2: iter(_stack(DARK, 1))}
    with h5py.File(d / "n.nxs", "w") as f:
        f["entry1/tomo_entry/data/data"] = np.stack([next(frames[k]) for k in key])
        f["entry1/tomo_entry/data/rotation_angle"] = np.array([0.0, 0.0, 0.0, 45.0, 90.0, 135.0, 135.0])
        f["entry1/instrument/image_key/image_key"] = key
    return "n.nxs", {}


def _fxi(d):
    with h5py.File(d / "fxi.h5", "w") as f:
        f["img_tomo"], f["img_bkg"], f["img_dark"] = _stack(PROJ, 4), _stack(FLAT, 2), _stack(DARK, 1)
        f["angle"] = np.array([0.0, 45.0, 90.0, 135.0])
    return "fxi.h5", {}


def _lnls(d):
    (d / "imx").mkdir()
    for name, key, base, n in [("tomo", "images", PROJ, 4), ("tomo_flat_before", "flats", FLAT, 2), ("tomo_dark_before", "darks", DARK, 1)]:
        with h5py.File(d / "imx" / f"{name}.h5", "a") as f:
            f[key] = _stack(base, n)
    return "imx", {"first_deg": 0.0, "last_deg": 135.0}


def _als_h5(d):
    # One flat at each of projections 0, 2 and the last, numbered by them.
    with h5py.File(d / "a.h5", "w") as f:
        g = f.create_group("scan")
        g.attrs.update(nangles=b"4", i0cycle=b"2", num_dark_fields=b"1")
        for i in range(4):
            g[f"scan_0000_{i:04}.tif"] = np.full((1, H, W), PROJ + i, "u2")
        for k, at in enumerate([0, 2, 3]):
            g[f"scanbak_0000_{at:04}.tif"] = np.full((1, H, W), FLAT + k, "u2")
        g["scandrk_0000_0003.tif"] = np.full((1, H, W), DARK, "u2")
    return "a.h5", {"first_deg": 0.0, "last_deg": 135.0}


def _als(d):
    # Two flats at each end of the scan.
    (d / "als").mkdir()
    (d / "als" / "scan.sct").write_text("-nangles 4\n-num_bright_field 2\n-i0cycle 0\n-num_dark_fields 1\n")
    for i in range(4):
        _tif(d / "als" / f"scan_0000_{i:04}.tif", PROJ + i)
    for k, name in enumerate(["bak_0000_0000", "bak_0000_0003", "bak_0001_0000", "bak_0001_0003"]):
        _tif(d / "als" / f"scan{name}.tif", FLAT + k)
    _tif(d / "als" / "scandrk_0000_0003.tif", DARK)
    return "als/scan", {"first_deg": 0.0, "last_deg": 135.0}


def _tomcat(d):
    (d / "sls").mkdir()
    (d / "sls" / "scan.log").write_text(
        "Number of projections : 4\nNumber of flats : 2\nNumber of darks : 1\n"
    )
    for i, v in enumerate([DARK, FLAT, FLAT + 1, PROJ, PROJ + 1, PROJ + 2, PROJ + 3], start=1):
        _tif(d / "sls" / f"scan{i:04}.tif", v)
    return "sls/scan", {"first_deg": 0.0, "last_deg": 135.0}


def _1id(d):
    def block(first, n):
        rows = "".join(f"{k}    {first + k:06}    2026-01-01 00:00:0{k}    1.0\n" for k in range(n))
        return "New omega position: 0\nnum    nSeq    Date    exposure\n" + rows + "\n"

    (d / "1id").mkdir()
    (d / "1id" / "sTomoStillScan.dat").write_text(
        "Beginning of tomography\nPath: /x\nImage prefix: s\n"
        + block(1, 2) + block(3, 4) + block(7, 2) + block(9, 1)
        + "End of the full scan\n"
    )
    for i, v in enumerate([FLAT, FLAT + 1, PROJ, PROJ + 1, PROJ + 2, PROJ + 3, 0, 0, DARK], start=1):
        _tif(d / "1id" / f"s{i:06}.tif", v)
    return "1id/s", {"first_deg": 0.0, "last_deg": 135.0}


def _folder(proj, flat, dark, swap=False, **more):
    """Sequences named `proj`, `flat` and `dark` (number width, first number)."""

    def make(d):
        for (name, start), base, n in [(proj, PROJ, 4), (flat, FLAT, 2), (dark, DARK, 1)]:
            for k in range(n if "{" in name else 1):
                _tif(d / "f" / name.format(start + k), base + k, swap)
        return "f", {"first_deg": 0.0, "last_deg": 135.0, **more}

    return make


CASES = {
    "aps_tomoscan_hdf5": _tomoscan,
    "aps_2bm": _tomoscan,
    "aps_13bm": _tomoscan,
    "aps_32id": _tomoscan,
    "sesame_beats": _tomoscan,
    "nexus": _nexus,
    "nsls2_fxi18_h5": _fxi,
    "lnls_imx": _lnls,
    "als_832h5": _als_h5,
    "als_832": _als,
    "sls_tomcat": _tomcat,
    "aps_1id": _1id,
    "anka_topotomo": _folder(("radios/image_{:05}.tif", 0), ("flats/image_{:05}.tif", 0), ("darks/image_{:05}.tif", 0)),
    "aus_microct": _folder(("SAMPLE_T_{:04}.tif", 0), ("BG__BEFORE_{:02}.tif", 0), ("DF__BEFORE_{:02}.tif", 0)),
    "elettra_syrmep": _folder(("tomo_{:04}.tif", 1), ("flat_{}.tif", 1), ("dark_{}.tif", 1)),
    "petraIII_p05": _folder(
        ("scan_0002/ccd/pco01/ccd_{:04}.tif", 0), ("scan_0001/ccd/pco01/ccd_{:04}.tif", 0), ("scan_0000/ccd/pco01/ccd_{:04}.tif", 0)
    ),
    # Its values read with their bytes in the other order.
    "aps_5bm": _folder(("sdat{:04}.xmt", 0), ("snor{:04}.xmt", 0), ("sdarkfile.xmt", 0), swap=True),
}
# Where the flats sit, when not all at the first projection.
WHITE = {
    "nexus": [0.0, 180.0],
    "als_832h5": [0.0, 90.0, 135.0],
    "als_832": [0.0, 135.0, 0.0, 135.0],
}


@pytest.mark.parametrize("fmt", CASES)
def test_a_beamlines_layout_becomes_the_dxchange_file(project, run_job, fmt):
    path, more = CASES[fmt](project.raw_root)
    r = run_job(project, "scan.import_from", {"format": fmt, "path": path, "tag": "t", **more})
    n_flat = len(WHITE.get(fmt, [0, 0]))
    assert (r.h5, r.shape, r.n_flat, r.n_dark) == ("h5/t_bin1.h5", (4, H, W), n_flat, 1)
    with h5py.File(project.work_dir / r.h5) as f:
        ex = f["exchange"]
        assert ex["data"].dtype == np.uint16
        np.testing.assert_array_equal(ex["data"][()], _stack(PROJ, 4))
        np.testing.assert_array_equal(ex["data_white"][()], _stack(FLAT, n_flat))
        np.testing.assert_array_equal(ex["data_dark"][()], _stack(DARK, 1))
        assert ex["theta"][()].tolist() == [0.0, 45.0, 90.0, 135.0]
        assert ex["theta_white"][()].tolist() == WHITE.get(fmt, [0.0, 0.0])
        assert f["implements"][()].decode() == "exchange:measurement:process"
        assert dict(f["lamino_pal"].attrs) == {"binning": 1, "kind": "step", "source": path, "format": fmt}
    (s,) = project.reload().scan
    assert (s.tag, s.kind, s.raw, s.h5, s.bin) == ("t", "step", path, r.h5, 1)
    assert _core.Stack(str(project.work_dir / r.h5)).frames([0]).shape == (1, H, W)


def test_frames_without_flats_or_darks_are_given_the_ones_that_change_nothing(project, run_job):
    root = project.raw_root
    with h5py.File(root / "7bm.h5", "w") as f:
        f["exchange/data"] = _stack(PROJ, 4).astype("f4")
        f["exchange/theta"] = np.array([0.0, 45.0, 90.0, 135.0])
    r = run_job(project, "scan.import_from", {"format": "aps_7bm", "path": "7bm.h5", "tag": "n"})
    for i in range(4):
        _tif(root / "i12" / f"im_{1000 + i:06}.tif", PROJ + i)
    _tif(root / "i12" / "flat_000000.tif", FLAT)
    params = {"format": "diamond_l12", "path": "i12", "tag": "d", "first_deg": 0.0, "last_deg": 135.0}
    d = run_job(project, "scan.import_from", params)
    with h5py.File(project.work_dir / r.h5) as f, h5py.File(project.work_dir / d.h5) as g:
        assert (f["exchange/data_white"][()] == 1).all() and f["exchange/data_white"].shape == (1, H, W)
        assert (f["exchange/data_dark"][()] == 0).all() and f["exchange/data"].dtype == np.float32
        np.testing.assert_array_equal(g["exchange/data"][()], _stack(PROJ, 4))
        assert (g["exchange/data_white"][()] == FLAT).all() and (g["exchange/data_dark"][()] == 0).all()


def test_a_tomoscan_file_without_frames_or_angles_takes_what_it_states_instead(project, run_job):
    with h5py.File(project.raw_root / "s.h5", "w") as f:
        f["exchange3/data"] = _stack(PROJ, 4)
        f["exchange3/data_white"] = np.zeros((1, H, W), "u2")
        f["exchange3/data_white2"] = _stack(FLAT, 2)
        acq = f.create_group("process/acquisition")
        acq["flat_fields/flat_field_value"] = [2000.0]
        acq["dark_fields/dark_field_value"] = [7.0]
        acq["rotation/rotation_start"], acq["rotation/rotation_step"], acq["rotation/num_angles"] = [10.0], [0.5], [4]
    r = run_job(project, "scan.import_from", {"format": "aps_32id", "path": "s.h5", "tag": "t", "exchange_rank": 3})
    with h5py.File(project.work_dir / r.h5) as f:
        assert (f["exchange/data_white"][()] == 2000).all() and (f["exchange/data_dark"][()] == 7).all()
        assert f["exchange/theta"][()].tolist() == [10.0, 10.5, 11.0, 11.5]


def test_the_file_numbers_to_read_may_be_given(project, run_job):
    path, more = CASES["elettra_syrmep"](project.raw_root)
    params = {"format": "elettra_syrmep", "path": path, "tag": "t", **more, "ind_tomo": [2, 4], "ind_flat": [2]}
    r = run_job(project, "scan.import_from", params)
    with h5py.File(project.work_dir / r.h5) as f:
        assert f["exchange/data"][:, 0, 0].tolist() == [PROJ + 1, PROJ + 3]
        assert f["exchange/data_white"][:, 0, 0].tolist() == [FLAT + 1]
        assert f["exchange/theta"][()].tolist() == [0.0, 135.0]


def test_an_import_from_is_refused_for_what_it_cannot_read(project, run_job):
    def refused(why, **params):
        with pytest.raises(Refused, match=why):
            run_job(project, "scan.import_from", {"tag": "t", **params})
        assert not (project.work_dir / "h5").exists() or not list((project.work_dir / "h5").iterdir())

    path, more = CASES["elettra_syrmep"](project.raw_root)
    refused("states no angles: pass first_deg and last_deg", format="elettra_syrmep", path=path)
    refused("no .*tomo_0009.tif", format="elettra_syrmep", path=path, **more, ind_tomo=[9])
    refused("no radios/image_NNNNN.tif|no image_NNNNN.tif", format="anka_topotomo", path=path, **more)
    tifffile.imwrite(project.raw_root / path / "flat_3.tif", np.zeros((H, W + 1), "u2"))
    refused(r"flat_3.tif is \(4, 7\)", format="elettra_syrmep", path=path, **more)
    (project.raw_root / path / "flat_3.tif").unlink()
    h5, _ = _tomoscan(project.raw_root)
    refused("states its own angles", format="aps_2bm", path=h5, first_deg=0.0, last_deg=180.0)
    refused("has no 3-D exchange2/data|no flat field", format="aps_2bm", path=h5, exchange_rank=2)
    refused("no .*missing.h5", format="aps_2bm", path="nowhere/missing.h5")
    assert project.reload().scan == []
    run_job(project, "scan.import_from", {"format": "aps_2bm", "path": h5, "tag": "t"})
    with pytest.raises(Refused, match="exists; pass overwrite"):
        run_job(project, "scan.import_from", {"format": "aps_2bm", "path": h5, "tag": "t"})


def test_flats_along_a_nexus_scan_correct_each_frame_by_its_place(project, run_job):
    """The beam doubles between the flat before and the one after."""
    key = [1, 0, 0, 0, 0, 1]
    counts = [1000, 500, 625, 750, 875, 2000]
    with h5py.File(project.raw_root / "n.nxs", "w") as f:
        f["entry1/tomo_entry/data/data"] = np.stack([np.full((H, W), c, "u2") for c in counts])
        f["entry1/tomo_entry/data/rotation_angle"] = np.array([0.0, 0.0, 90.0, 180.0, 270.0, 270.0])
        f["entry1/instrument/image_key/image_key"] = key
    r = run_job(project, "scan.import_from", {"format": "nexus", "path": "n.nxs", "tag": "n"})
    path = str(project.work_dir / r.h5)
    np.testing.assert_allclose(_core.prep_frames(path, [0, 1, 2, 3]), np.log(2), rtol=1e-6)


def test_the_formats_offered_are_the_ones_the_core_lays_out():
    from typing import get_args

    from lamino_pal.ops.scan import Format

    assert list(get_args(Format)) == _core.beamline_formats()
