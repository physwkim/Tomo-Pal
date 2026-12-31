import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import GPU, JOB_S, band_at, shown_cards
from pydantic import ValidationError

from tomo_pal import Refused, TomoPalError, _core, dispatch, jobs, scans
from tomo_pal.artifacts import load_h5
from tomo_pal.cli import main as cli_main
from tomo_pal.ops import REGISTRY, align, recon
from tomo_pal.project import RECIPE, ZBand


def _scan(project, tag, nproj=16, shape=(8, 64)):
    path = project.work_dir / f"{tag}.h5"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f["exchange/data"] = rng.integers(400, 600, (nproj, *shape)).astype("u2")
        f["exchange/data_white"] = np.full((1, *shape), 1000, "u2")
        f["exchange/data_dark"] = np.zeros((1, *shape), "u2")
        f["exchange/theta"] = np.arange(nproj, dtype="f4") * (360 / nproj)
    run(project, "scan.adopt", tag=tag, h5=str(path), bin=2, kind="step")


def run(project, name, **params):
    return dispatch.run(name, params, project=project, caller="cli")


def validate(project, name, **params):
    return dispatch.validate(REGISTRY[name], params, project)


def _decide(project, tag, tilt_deg=None, **fields):
    run(project, "scan.assign_group", tags=[tag], group="m")

    def set_(f):
        f.geometry.tilt_deg = tilt_deg
        for k, v in fields.items():
            setattr(f.find_scan(tag), k, v)

    project.commit(set_)


def test_bind_freezes_the_decisions_and_names_the_volume_by_them(project):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5, tilt_deg=19.5)
    project.commit(lambda f: f.recon.update(filter_name="shepp"))
    p = validate(project, "recon.run", tag="s")
    assert (p.center_px, p.tilt_deg, p.recipe) == (64.5, 19.5, {**RECIPE, "filter_name": "shepp"})
    assert Path(p.out) == project.work_dir / "final_s_bin2_c64p5_t19p5_fourierrec_shepp.h5"
    p = validate(project, "recon.split", tag="s", recipe={"filter_name": "shepp"})
    assert p.recipe == {"filter_name": "shepp"}
    assert re.fullmatch(r"s_split_c64p5_t19p5_[0-9a-f]{6}\.h5", Path(p.out).name)


def test_a_run_of_fewer_slices_is_named_and_checked_by_them(project):
    _scan(project, "s")  # 8 rows: a whole volume at 20° holds 10 slices
    _decide(project, "s", center_px=64.5, tilt_deg=20.0)
    p = validate(project, "recon.run", tag="s", depth=6)
    assert Path(p.out).name == "final_s_bin2_c64p5_t20_d6_fourierrec_parzen.h5"
    for bad in (5, 12):
        with pytest.raises(Refused, match=f"depth {bad}: an even number of slices, at most the whole volume's 10"):
            validate(project, "recon.run", tag="s", depth=bad)
    # Parallel beam has no slices about a middle to keep.
    _tomo(project)
    with pytest.raises(Refused, match="depth is laminography's: a tomo project reconstructs every row"):
        validate(project, "recon.run", tag="s", depth=6)


def test_an_analysis_output_is_named_by_every_param(project):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5, tilt_deg=19.5)
    roi = {"signal": (20, 30, 20, 30), "background": (34, 44, 34, 44)}
    out = validate(project, "recon.compare", tag="s", **roi).out
    assert validate(project, "recon.compare", tag="s", **roi).out == out
    # Each pair differs in a param its name does not show.
    pairs = [
        ("recon.compare", {**roi, "background": (34, 44, 38, 48)}, roi),
        ("recon.split", {"z": 2}, {"z": 3}),
        ("align.tilt_scan", {"tilts_deg": [18.0, 22.0]}, {"tilts_deg": [18.0, 20.0, 22.0]}),
        ("align.center_compare", {"centers_px": [60.0, 68.0]}, {"centers_px": [60.0, 64.0, 68.0]}),
    ]
    for name, a, b in pairs:
        assert validate(project, name, tag="s", **a).out != validate(project, name, tag="s", **b).out, name


def test_a_recipe_may_not_set_what_tomo_pal_sets(project):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5)
    with pytest.raises(Refused, match="Tomo-Pal sets lamino_angle itself"):
        validate(project, "recon.preview", tag="s", recipe={"lamino_angle": 20})
    project.commit(lambda f: f.recon.update(save_format="h5"))
    with pytest.raises(Refused, match="Tomo-Pal sets save_format itself"):
        validate(project, "recon.preview", tag="s")
    with pytest.raises(Refused, match="tomoxide Config has no field filter"):
        validate(project, "recon.preview", tag="s", recipe={"filter": "shepp"})
    # What the previews would not do the final run's CLI would.
    for recipe, why in [
        ({"file_format": "aps"}, "Tomo-Pal sets file_format itself"),
        ({"ind_tomo": [0, 2]}, "Tomo-Pal sets ind_tomo itself"),
        ({"distortion_coeffs": [1.0, 0.0]}, "distortion_coeffs: Tomo-Pal corrects no distortion"),
        ({"ring_rwidth": None}, "ring_rwidth is null"),
        ({"remove_ring": True}, "remove_ring is not supported with a laminography tilt"),
    ]:
        with pytest.raises(Refused, match=why):
            validate(project, "recon.run", tag="s", tilt_deg=20.0, recipe=recipe)


def test_compare_checks_each_variant_over_the_recipe(project):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5)
    with pytest.raises(Refused, match="unknown filter 'nope'"):
        validate(project, "recon.compare", tag="s", variants=[{}, {"filter_name": "nope"}])
    with pytest.raises(Refused, match="Tomo-Pal sets output itself"):
        validate(project, "recon.compare", tag="s", variants=[{"output": "x"}])
    with pytest.raises(ValidationError, match="signal and background go together"):
        validate(project, "recon.compare", tag="s", signal=(0, 4, 0, 4))
    rings = [{}, {"remove_ring": True}]
    with pytest.raises(Refused, match="remove_ring is not supported with a laminography tilt"):
        validate(project, "recon.compare", tag="s", variants=rings)
    _tomo(project)
    assert validate(project, "recon.compare", tag="s", variants=rings).variants == rings


def test_reconstruction_needs_a_decided_center_and_a_final_one_a_decided_tilt(project):
    _scan(project, "s")
    with pytest.raises(Refused, match="s has no decided center"):
        validate(project, "recon.preview", tag="s")
    _decide(project, "s", center_px=64.5)
    assert validate(project, "recon.preview", tag="s").tilt_deg == 20.0
    with pytest.raises(Refused, match="the project has no decided tilt"):
        validate(project, "recon.run", tag="s")
    assert validate(project, "recon.run", tag="s", tilt_deg=20.0).tilt_deg == 20.0


def _tomo(project):
    run(project, "project.workflow", kind="tomo", xanes=False)


def test_a_tomo_project_reconstructs_in_parallel_beam_and_names_no_tilt(project):
    _scan(project, "s")
    _tomo(project)
    _decide(project, "s", center_px=64.5)
    p = validate(project, "recon.run", tag="s")
    assert p.tilt_deg is None
    assert Path(p.out) == project.work_dir / "final_s_bin2_c64p5_fourierrec_parzen.h5"
    assert re.fullmatch(r"s_split_c64p5_[0-9a-f]{6}\.h5", Path(validate(project, "recon.split", tag="s").out).name)
    with pytest.raises(Refused, match="a tomo project reconstructs in parallel beam: drop tilt_deg"):
        validate(project, "recon.preview", tag="s", tilt_deg=20.0)


@pytest.mark.gpu
def test_a_tomo_preview_is_as_deep_as_the_scan_is_tall(project):
    _scan(project, "s")
    _tomo(project)
    _decide(project, "s", center_px=64.5)
    r = run(project, "recon.preview", tag="s", recipe={"algorithm": "fourierrec"}, y=10, x=20)
    assert (r.tilt_deg, r.depth, r.at[0], r.arrays["xz"].shape) == (None, 8, 4, (8, 64))


@pytest.mark.gpu
def test_preview_crosses_its_planes_at_the_voxel(project):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5)
    seen = []
    r = dispatch.run(
        "recon.preview",
        {"tag": "s", "recipe": {"algorithm": "fourierrec"}, "y": 10, "x": 20},
        project=project,
        caller="cli",
        progress=lambda f, m: seen.append(m),
    )
    z, y, x = r.at
    sl, xz, yz = (r.arrays[k] for k in ("slice", "xz", "yz"))
    assert (y, x, r.depth) == (10, 20, xz.shape[0])
    assert sl.shape == (64, 64) and yz.shape == (r.depth, 64)
    np.testing.assert_array_equal(xz[z], sl[y])
    np.testing.assert_array_equal(yz[z], sl[:, x])
    assert seen[-1] == f"row {r.depth}/{r.depth}"


@pytest.mark.gpu
def test_an_iterative_preview_is_the_run_of_its_recipe(project, run_job):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5)
    recipe = {"algorithm": "sirt", "num_iter": 5}
    seen = []
    params = {"tag": "s", "tilt_deg": 20.0, "recipe": recipe}
    r = dispatch.run("recon.preview", params, project=project, caller="cli", progress=lambda f, m: seen.append(m))
    with h5py.File(run_job(project, "recon.run", {"tag": "s", "tilt_deg": 20.0, "recipe": recipe}).artifacts[0]) as f:
        np.testing.assert_allclose(r.arrays["slice"], f["exchange/data"][r.at[0]], rtol=1e-4, atol=1e-6)
    # Solved whole: said before the solve, the one point a caller can stop it at.
    assert seen[-2:] == [f"all {r.depth} rows at once", f"row {r.depth}/{r.depth}"]

    def stop(_, msg):
        if msg.endswith("at once"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        dispatch.run("recon.preview", params, project=project, caller="cli", progress=stop)


@pytest.mark.gpu
def test_a_ring_removing_preview_is_the_run_of_its_recipe(project, run_job):
    _scan(project, "s")
    _tomo(project)
    _decide(project, "s", center_px=64.5)
    recipe = {"algorithm": "fbp", "remove_ring": True, "ring_rwidth": 3}
    plain = dispatch.run("recon.preview", {"tag": "s", "recipe": {"algorithm": "fbp"}}, project=project, caller="cli")
    r = dispatch.run("recon.preview", {"tag": "s", "recipe": recipe}, project=project, caller="cli")
    assert np.abs(r.arrays["slice"] - plain.arrays["slice"]).max() > 0
    with h5py.File(run_job(project, "recon.run", {"tag": "s", "recipe": recipe}).artifacts[0]) as f:
        np.testing.assert_allclose(r.arrays["slice"], f["exchange/data"][r.at[0]], rtol=1e-4, atol=1e-6)


@pytest.mark.gpu
def test_ring_removal_is_refused_at_a_laminography_tilt(project):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5)
    with pytest.raises(Refused, match="remove_ring is not supported"):
        dispatch.run("recon.preview", {"tag": "s", "tilt_deg": 20.0, "recipe": {"remove_ring": True}}, project=project, caller="cli")


@pytest.mark.gpu
def test_preview_takes_the_middle_of_the_band_carried_to_its_tilt(project):
    _scan(project, "s", shape=(64, 64))
    _decide(project, "s", center_px=64.5)
    d20, d40 = _core.lamino_depth(64, 20.0), _core.lamino_depth(64, 40.0)
    band = ZBand(z=(10, 30), bin=2, tilt_deg=20.0, depth=d20)
    project.commit(lambda f: setattr(f.group[0], "z_band", band))
    lo, hi = band_at((10, 30), d20, 20.0, 40.0, d40)
    assert (lo, hi) != (10, 30)
    r = run(project, "recon.preview", tag="s", tilt_deg=40.0, recipe={"algorithm": "fourierrec"})
    assert (r.depth, r.at[0]) == (d40, (lo + hi) // 2)


@pytest.mark.gpu
def test_compare_keeps_each_variant_and_its_cnr(project, run_job):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5)
    variants = [{}, {"filter_name": "shepp"}]
    roi = {"signal": (20, 30, 20, 30), "background": (34, 44, 34, 44)}
    params = {"tag": "s", "recipe": {"algorithm": "fourierrec"}, "variants": variants, **roi}
    seen = []
    r = run_job(project, "recon.compare", params, lambda f, m: seen.append(m))
    assert [v.label for v in r.variants] == ["recipe", "filter_name=shepp"]
    assert seen[-1].startswith("filter_name=shepp: row ")
    meta, arrays = load_h5(r.artifacts[0])
    assert arrays["slice"].shape == (2, 64, 64) and arrays["xz"].shape[0] == 2
    for v, sl in zip(r.variants, arrays["slice"]):
        s, b = sl[20:30, 20:30], sl[34:44, 34:44]
        assert v.cnr == pytest.approx(abs(s.mean() - b.mean()) / b.std(), rel=1e-5)
    assert meta["variants"][1]["fields"] == {"filter_name": "shepp"}
    # One pixel does not vary: no CNR over it, and the variants are kept.
    params.update(background=(34, 35, 34, 35), overwrite=True)
    r = run_job(project, "recon.compare", params)
    assert [(v.background_std, v.cnr) for v in r.variants] == [(0.0, None)] * 2
    assert load_h5(r.artifacts[0])[1]["slice"].shape == (2, 64, 64)
    with pytest.raises(Refused, match=r"rectangle \(0, 70, 0, 4\) leaves the 64 x 64 slice"):
        params.update(signal=(0, 70, 0, 4), overwrite=True)
        dispatch.validate(REGISTRY["recon.compare"], params, project)


@pytest.mark.gpu
def test_split_reconstructs_each_half_alone(project, run_job):
    # Tall and wide enough for a disk past the FRC taper.
    _scan(project, "s", shape=(32, 160))
    _decide(project, "s", center_px=160.5)
    seen = []
    params = {"tag": "s", "recipe": {"algorithm": "fourierrec"}}
    r = run_job(project, "recon.split", params, lambda f, m: seen.append(m))
    assert r.nproj == (8, 8) and r.left_out is None and seen[-1].startswith("odd half: row ")
    assert r.radius_px >= 32
    meta, arrays = load_h5(r.artifacts[0])
    assert arrays["slice"].shape == (2, 160, 160) and arrays["frc"].shape == (80,)
    assert "frc" not in meta
    # The halves differ: neither is the whole scan reconstructed twice.
    assert not np.array_equal(arrays["slice"][0], arrays["slice"][1])
    with pytest.raises(Refused, match="outside the"):
        run_job(project, "recon.split", {"tag": "s", "z": 10_000, "overwrite": True})


@pytest.mark.gpu
def test_split_leaves_out_a_step_scans_closing_projection(project, run_job):
    # 0 to 360 deg in 16 steps: the last repeats the first's angle.
    _scan(project, "s", nproj=17, shape=(32, 160))
    with h5py.File(project.work_dir / "s.h5", "r+") as f:
        f["exchange/theta"][...] = np.arange(17, dtype="f4") * 22.5
    _decide(project, "s", center_px=160.5)
    r = run_job(project, "recon.split", {"tag": "s", "recipe": {"algorithm": "fourierrec"}})
    assert r.nproj == (8, 8) and r.left_out == 16


@pytest.mark.parametrize(
    "theta, closing, even, odd",
    [
        # A step scan closing at first + 360: with the first in the even half, or the odd half's own.
        (np.arange(17) * 22.5, 16, 8, 8),
        (np.arange(18) * 360 / 17, None, 9, 9),
        # A fly scan stops a step short of the turn.
        (np.arange(16) * 22.5, None, 8, 8),
        (np.arange(17) * 360 / 17, None, 9, 8),
    ],
)
def test_only_the_half_holding_the_first_projection_is_without_the_closing_one(tmp_path, theta, closing, even, odd):
    src = tmp_path / "s.h5"
    with h5py.File(src, "w") as f:
        f["exchange/data"] = np.zeros((theta.size, 2, 3), "u2")
        f["exchange/theta"] = theta
    assert recon.closing_projection(src) == closing
    assert recon.frame_subset(src, tmp_path / "e.h5", "even", []) == (even, theta.size)
    assert recon.frame_subset(src, tmp_path / "o.h5", "odd", []) == (odd, theta.size)
    # No angle twice in a half.
    for half in ("e", "o"):
        with h5py.File(tmp_path / f"{half}.h5", "r") as f:
            t = np.mod(f["exchange/theta"][()], 360).round(6)
        assert np.unique(t).size == t.size


def test_a_frame_subset_keeps_the_layout_of_a_file_chunked_by_more_projections_than_it_keeps(tmp_path):
    src = tmp_path / "s.h5"
    with h5py.File(src, "w") as f:
        f.create_dataset("exchange/data", data=np.arange(16 * 2 * 64, dtype="u2").reshape(16, 2, 64), chunks=(16, 1, 64), compression="gzip")
        f.create_dataset("exchange/theta", data=np.arange(16) * 22.5, chunks=(16,))
    assert recon.frame_subset(src, tmp_path / "e.h5", "even", []) == (8, 16)
    with h5py.File(src, "r") as a, h5py.File(tmp_path / "e.h5", "r") as b:
        assert (b["exchange/data"].chunks, b["exchange/data"].compression, b["exchange/theta"].chunks) == ((8, 1, 64), "gzip", (8,))
        assert np.array_equal(b["exchange/data"][()], a["exchange/data"][::2])


def test_frc_is_one_for_the_same_image_and_none_for_independent_noise():
    rng = np.random.default_rng(1)
    n = 128
    # A band-limited image: power only below 8/128 cycles per pixel.
    f = np.fft.fft2(rng.normal(size=(n, n)))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij"))
    sig = np.fft.ifft2(np.where(k < 8 / n, f, 0)).real
    sig /= sig.std()
    curve, pearson = recon.frc(sig, sig, 60)
    assert pearson == pytest.approx(1.0) and np.allclose(curve[1:], 1.0)
    a = sig + 0.3 * rng.normal(size=(n, n))
    b = sig + 0.3 * rng.normal(size=(n, n))
    curve, pearson = recon.frc(a, b, 60)
    assert 0.8 < pearson < 1.0 and curve[1:6].min() > 0.9
    # Of the values themselves: the taper is the FFT's alone.
    yy, xx = np.indices((n, n))
    inside = np.hypot(yy - n / 2, xx - n / 2) < 60
    assert pearson == pytest.approx(np.corrcoef(a[inside], b[inside])[0, 1])
    curve, pearson = recon.frc(rng.normal(size=(n, n)), rng.normal(size=(n, n)), 60)
    # Each ring is off zero by about 1/sqrt(its pixels), either way.
    assert abs(pearson) < 0.05 and abs(curve[4:].mean()) < 0.06 and np.sqrt((curve[4:] ** 2).mean()) < 0.2


def _fake_cli(tmp_path, body):
    if os.name == "nt":
        # Windows runs no script by its #! line, and a .cmd by cmd.exe, which
        # reads it in the OEM code page.
        script = tmp_path / "tomoxide.py"
        script.write_text(body, encoding="utf-8")
        exe = tmp_path / "tomoxide.cmd"
        exe.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="oem")
        return exe
    exe = tmp_path / "tomoxide"
    exe.write_text(f"#!{sys.executable}\n{body}")
    exe.chmod(0o755)
    return exe


FAKE_RECON = """
import json, sys, h5py, numpy as np
a = sys.argv
if a[1:] == ["--version"]:
    sys.exit(print("tomoxide 0.0.0 (fake)"))
out, config = a[a.index("--output") + 1], a[a.index("--config") + 1]
out = out if out.endswith(".h5") else out + ".h5"  # as tomoxide's H5Writer
print("recon: config", open(config).read().strip(), flush=True)
for end in (4, 8):
    print(json.dumps({"start": end - 4, "end": end, "total": 8, "secs": end / 2}), flush=True)
with h5py.File(out, "w") as f:
    f["exchange/data"] = np.zeros((8, 4, 4), "f4")
"""


@pytest.mark.gpu
def test_run_writes_the_volume_with_its_provenance_and_leaves_nothing_else(
    project, run_job, tmp_path, monkeypatch, capsys
):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5, tilt_deg=20.0)
    exe = _fake_cli(tmp_path, FAKE_RECON)
    busy = []
    monkeypatch.setattr(recon, "tomoxide_cli", lambda: busy.append(dispatch.gpu_busy(GPU)) or exe)
    seen = []
    params = {"tag": "s", "recipe": {"algorithm": "fourierrec"}}
    r = run_job(project, "recon.run", params, lambda f, m: seen.append((f, m)))
    # Built before the GPU is taken, found again with it held.
    assert busy == [False, True]
    out = Path(r.artifacts[0])
    assert out.name == "final_s_bin2_c64p5_t20_fourierrec_parzen.h5"
    assert (r.shape, r.secs) == ((8, 4, 4), 4.0)
    assert seen[:3] == [
        (0.0, "building the tomoxide CLI"),
        (0.0, f"on GPU {GPU}"),
        (0.05, "reconstructing"),
    ]
    assert (0.05 + 0.95 * 4 / 8, "row 4/8") in seen and (1.0, "row 8/8") in seen
    with h5py.File(out) as f:
        prov = dict(f["tomo_pal/provenance"].attrs)
    argv = json.loads(prov["argv"])
    assert argv[argv.index("--center") + 1] == "32.0"  # bin 2 column of full 64.5
    assert (prov["bin"], prov["kind"], prov["center_px"], prov["tilt_deg"]) == (2, "lamino", 64.5, 20.0)
    assert json.loads(prov["recipe"]) == {"algorithm": "fourierrec"}
    assert prov["tomoxide"] == _core.tomoxide_rev()
    with h5py.File(out) as f:
        text = lambda name: f[f"process/tomo_rec/{name}"][()].decode()  # noqa: E731
        assert f["implements"][()].decode() == "exchange:process"
        assert (text("name"), text("version"), text("output_data")) == ("tomoxide", prov["tomoxide"], "/exchange/data")
        assert text("input_data") == prov["source"]
        setup = {k: v[()] for k, v in f["process/tomo_rec/setup"].items()}
    assert setup == {"rotation_center": 32.0, "reconstruction_slice_start": 0, "reconstruction_slice_end": 7}
    assert [p.name for p in out.parent.iterdir() if p.name.startswith(f".{out.stem}")] == []
    assert capsys.readouterr().out.startswith("tomoxide 0.0.0 (fake)\n")
    assert project.reload().find_scan("s").final == out.name


@pytest.mark.gpu
def test_a_tomo_run_passes_no_lamino_angle_and_records_its_kind(project, run_job, tmp_path, monkeypatch):
    _scan(project, "s")
    _tomo(project)
    _decide(project, "s", center_px=64.5)
    exe = _fake_cli(tmp_path, FAKE_RECON)
    monkeypatch.setattr(recon, "tomoxide_cli", lambda: exe)
    r = run_job(project, "recon.run", {"tag": "s", "recipe": {"algorithm": "fourierrec"}})
    assert r.tilt_deg is None
    with h5py.File(r.artifacts[0]) as f:
        prov = dict(f["tomo_pal/provenance"].attrs)
    assert "--lamino_angle" not in json.loads(prov["argv"])
    assert prov["kind"] == "tomo" and "tilt_deg" not in prov


@pytest.mark.gpu
def test_a_run_of_fewer_slices_asks_tomoxide_for_them_and_says_where_they_sit(project, run_job, tmp_path, monkeypatch):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5, tilt_deg=20.0)
    monkeypatch.setattr(recon, "tomoxide_cli", lambda: _fake_cli(tmp_path, FAKE_RECON))
    r = run_job(project, "recon.run", {"tag": "s", "depth": 6})
    with h5py.File(r.artifacts[0]) as f:
        prov = dict(f["tomo_pal/provenance"].attrs)
    argv = json.loads(prov["argv"])
    assert argv[argv.index("--lamino_rh") + 1] == "6" and (prov["z0"], prov["whole_depth"]) == (2, 10)
    with h5py.File(r.artifacts[0]) as f:
        setup = f["process/tomo_rec/setup"]
        nz = f["exchange/data"].shape[0]
        assert (setup["reconstruction_slice_start"][()], setup["reconstruction_slice_end"][()]) == (2, 2 + nz - 1)
    r = run_job(project, "recon.run", {"tag": "s"})
    with h5py.File(r.artifacts[0]) as f:
        prov = dict(f["tomo_pal/provenance"].attrs)
    assert "--lamino_rh" not in json.loads(prov["argv"]) and "z0" not in prov


@pytest.mark.gpu
def test_a_failed_run_says_why_and_leaves_nothing(project, run_job, tmp_path, monkeypatch):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5, tilt_deg=20.0)
    body = FAKE_RECON.replace("with h5py", "sys.exit(print('Error: out of memory') or 3)\nwith h5py")
    monkeypatch.setattr(recon, "tomoxide_cli", lambda: _fake_cli(tmp_path, body))
    with pytest.raises(TomoPalError, match="(?s)exited 3:.*Error: out of memory"):
        run_job(project, "recon.run", {"tag": "s"})
    assert [p.name for p in project.work_dir.iterdir() if "final_s" in p.name] == []
    assert project.reload().find_scan("s").final is None


@pytest.mark.gpu
def test_only_a_run_of_every_slice_and_frame_is_recorded_as_the_scans_final(project, run_job, tmp_path, monkeypatch):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5, tilt_deg=20.0)
    monkeypatch.setattr(recon, "tomoxide_cli", lambda: _fake_cli(tmp_path, FAKE_RECON))
    final = lambda: project.reload().find_scan("s").final  # noqa: E731
    for part in ({"depth": 6}, {"frames": "even"}):
        run_job(project, "recon.run", {"tag": "s", **part})
        assert final() is None
    r = run_job(project, "recon.run", {"tag": "s", "exclude_deg": [(0.0, 30.0)]})
    assert final() == Path(r.artifacts[0]).name
    run_job(project, "recon.run", {"tag": "s", "out": "elsewhere/v.h5"})
    assert final() == "elsewhere/v.h5"
    run_job(project, "recon.run", {"tag": "s", "out": "elsewhere/v.h5", "exclude_deg": [(0.0, 30.0)], "overwrite": True})
    assert final() == "elsewhere/v.h5"
    with h5py.File(project.work_dir / "elsewhere/v.h5") as f:
        assert json.loads(f["tomo_pal/provenance"].attrs["exclude_deg"]) == [[0.0, 30.0]]


def _held_cli(tmp_path, monkeypatch, end=""):
    """The tomoxide CLI job processes find in their cache: FAKE_RECON, which
    waits between its last row and its file for `go`, then does `end`."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    arch = _core.cuda_arch().replace(";", "_") or "default"
    at = tmp_path / "cache/tomo-pal" / _core.tomoxide_rev() / f"sm_{arch}"
    at.mkdir(parents=True)
    go = tmp_path / "go"
    wait = f"import os, time\nwhile not os.path.exists({str(go)!r}):\n    time.sleep(0.02)\n{end}\nwith h5py"
    _fake_cli(at, FAKE_RECON.replace("with h5py", wait))
    return go


def _rows_done(project, id_):
    deadline = time.monotonic() + JOB_S
    while (st := jobs.get(project, id_)).message != "row 8/8":
        assert st.status in jobs.ACTIVE and time.monotonic() < deadline, st
        time.sleep(0.05)


@pytest.mark.gpu
@pytest.mark.skipif(os.name == "nt", reason="the job finds its fake CLI in the cache as a script")
@pytest.mark.parametrize("status", ["done", "failed", "cancelled"])
def test_a_job_told_not_to_record_a_final_never_writes_the_project(project, run_job, tmp_path, monkeypatch, status):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5, tilt_deg=20.0)
    with monkeypatch.context() as m:
        m.setattr(recon, "tomoxide_cli", lambda: _fake_cli(tmp_path, FAKE_RECON))
        first = Path(run_job(project, "recon.run", {"tag": "s"}).artifacts[0])
    before, volume = project.path.read_bytes(), first.read_bytes()
    assert project.reload().find_scan("s").final == first.name
    go = _held_cli(tmp_path, monkeypatch, "sys.exit(3)" if status == "failed" else "")
    st = jobs.submit(project, "recon.run", {"tag": "s", "record_final": False}, "mcp")
    _rows_done(project, st.id)
    assert project.path.read_bytes() == before
    if status == "cancelled":
        jobs.cancel(project, st.id)
    else:
        go.touch()
    st = jobs.wait(project, st.id, JOB_S)
    assert st.status == status, st.error
    assert project.path.read_bytes() == before and first.read_bytes() == volume
    second = Path(st.params["out"])
    assert second.name == first.name.replace("final_", "volume_") and second.exists() == (status == "done")


@pytest.mark.gpu
@pytest.mark.skipif(os.name == "nt", reason="the job finds its fake CLI in the cache as a script")
def test_the_cli_takes_record_final_and_a_run_without_it_records_its_volume(project, tmp_path, monkeypatch):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5, tilt_deg=20.0)
    _held_cli(tmp_path, monkeypatch).touch()
    params = tmp_path / "p.json"
    for given, final in (({"record_final": False}, None), ({}, "final_s_bin2_c64p5_t20_fourierrec_parzen.h5")):
        params.write_text(json.dumps({"tag": "s", "recipe": {"algorithm": "fourierrec"}, **given}))
        assert cli_main(["run", "--project", str(project.path), "recon.run", str(params)]) == 0
        assert project.reload().find_scan("s").final == final


def test_a_run_told_not_to_record_a_final_may_not_write_over_the_final(project):
    _scan(project, "s")
    _decide(project, "s", center_px=64.5, tilt_deg=20.0)
    v = _volume(project, "x.h5", tag="s", bin=2)
    run(project, "recon.adopt", tag="s", volume=str(v))
    params = {"tag": "s", "out": "x.h5", "overwrite": True}
    dispatch.validate(REGISTRY["recon.run"], params, project)
    with pytest.raises(Refused, match="is scan s's final volume"):
        dispatch.validate(REGISTRY["recon.run"], {**params, "record_final": False}, project)


def _volume(project, name, data=np.zeros((8, 4, 4), "f4"), **prov):
    path = project.work_dir / name
    with h5py.File(path, "w") as f:
        f["exchange/data"] = data
        if prov:
            f.create_group("tomo_pal/provenance").attrs.update(prov)
    return path


def test_adopt_records_a_whole_volume_of_the_scan_as_its_final_until_its_file_is_written_again(project):
    _scan(project, "s")
    whole = {"tag": "s", "bin": 2}
    with pytest.raises(Refused, match="no scan u"):
        run(project, "recon.adopt", tag="u", volume=str(_volume(project, "u.h5", tag="u", bin=2)))
    with pytest.raises(Refused, match=r"flat\.h5 holds no 3D exchange/data"):
        run(project, "recon.adopt", tag="s", volume=str(_volume(project, "flat.h5", np.zeros((4, 4), "f4"), **whole)))
    for name, prov, why in [
        ("bare.h5", {}, "is of no scan its provenance names, not scan s at bin 2"),
        ("t.h5", {"tag": "t", "bin": 2}, "is of scan t at bin 2, not scan s at bin 2"),
        ("b4.h5", {"tag": "s", "bin": 4}, "is of scan s at bin 4, not scan s at bin 2"),
        ("d.h5", {**whole, "z0": 2, "whole_depth": 12}, "holds 8 of the volume's 12 slices"),
        ("even.h5", {**whole, "frames": "even"}, "is of the even frames only"),
        ("half.h5", {**whole, "binned_from": "v.h5"}, "is a binned copy of v.h5"),
        ("old.h5", {**whole, "source": "/x/old.h5"}, f"is of /x/old.h5, not scan s's file {project.data.find_scan('s').h5}"),
    ]:
        with pytest.raises(Refused, match=re.escape(f"{name} {why}")):
            run(project, "recon.adopt", tag="s", volume=str(_volume(project, name, **prov)))
    assert project.reload().find_scan("s").final is None
    v = _volume(project, "x.h5", **whole, frames="all", exclude_deg="[[0, 30]]")
    assert run(project, "recon.adopt", tag="s", volume=str(v)).final == "x.h5"
    assert scans.final(project, "s") == v
    # The scan's file written again is a new scan, of which the volume is not.
    run(project, "scan.adopt", tag="s", h5=str(project.work_dir / "s.h5"), bin=2, kind="step", overwrite=True)
    with pytest.raises(Refused, match="scan s has no final volume: make it with recon.run, or name one with recon.adopt"):
        scans.final(project, "s")


def test_a_final_volume_changed_outside_the_app_is_none_and_says_why(project):
    _scan(project, "s")
    whole = {"tag": "s", "bin": 2}
    v = _volume(project, "x.h5", **whole)
    run(project, "recon.adopt", tag="s", volume=str(v))
    for prov, why in [
        ({"tag": "t", "bin": 2}, "is of scan t at bin 2, not scan s at bin 2"),
        ({**whole, "frames": "odd"}, "is of the odd frames only"),
    ]:
        _volume(project, "x.h5", **prov)
        with pytest.raises(Refused, match=re.escape(f"scan s's final volume {v} {why}: make it again with recon.run")):
            scans.final(project, "s")
    v.write_bytes(b"not hdf5")
    with pytest.raises(Refused, match=re.escape(f"scan s's final volume {v} does not read: ")):
        scans.final(project, "s")
    _volume(project, "x.h5", **whole)
    assert scans.final(project, "s") == v.resolve()


def test_only_the_run_making_a_scans_final_replaces_its_recorded_file(project):
    for t in ("s", "t"):
        _scan(project, t)
        _decide(project, t, center_px=32.0, tilt_deg=20.0)
    v = _volume(project, "x.h5", tag="s", bin=2)
    run(project, "recon.adopt", tag="s", volume=str(v))
    before = v.read_bytes()
    with pytest.raises(Refused, match=r"out: .*x\.h5 is scan s's final volume"):
        validate(project, "export.bin", volume="x.h5", out="x.h5", overwrite=True)
    # Neither a part of the scan's volume nor another scan's whole one.
    for params in ({"tag": "s", "frames": "even"}, {"tag": "t"}):
        with pytest.raises(Refused, match=r"out: .*x\.h5 is scan s's final volume"):
            validate(project, "recon.run", out="x.h5", overwrite=True, **params)
    assert v.read_bytes() == before
    assert validate(project, "recon.run", tag="s", out="x.h5", overwrite=True).out == str(v.resolve())


def test_a_packages_own_cli_is_taken_only_when_it_is_the_cores_build(tmp_path, monkeypatch):
    monkeypatch.setattr(recon, "BUNDLED", tmp_path)
    monkeypatch.setattr(recon, "SOURCE", tmp_path / "none")
    monkeypatch.setattr(recon._core, "tomoxide_rev", lambda: "v1.0.0")
    monkeypatch.setattr(recon._core, "cuda_arch", lambda: "86;120")
    exe = tmp_path / ("tomoxide.exe" if os.name == "nt" else "tomoxide")
    exe.write_text("")
    for rev, arch, why in [("v1.0.0", "86;120", None), ("v0.9.0", "86;120", "tomoxide v0.9.0 for arches 86;120"), ("v1.0.0", "", "for arches default")]:
        (tmp_path / "tomoxide.json").write_text(json.dumps({"rev": rev, "arch": arch}), encoding="utf-8")
        if why is None:
            assert recon.tomoxide_cli() == exe
        else:
            with pytest.raises(Refused, match=f"{why}, the core v1.0.0 for 86;120: install the package again"):
                recon.tomoxide_cli()


def test_the_cli_is_built_only_from_the_cores_own_commit_and_arches_and_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(recon, "SOURCE", tmp_path)
    monkeypatch.setattr(recon, "CLI_CACHE", tmp_path / "cache")
    with pytest.raises(Refused, match="which is missing"):
        recon.tomoxide_cli()
    tox = tmp_path / "lib" / "tomoxide"
    tox.mkdir(parents=True)
    (tox / "Cargo.toml").write_text("[workspace]\n")

    def git(*a):
        return subprocess.run(["git", "-C", str(tox), *a], check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    # tomoxide's release tags are lightweight.
    git("tag", "v1.0.0")
    rev = "v1.0.0"
    with pytest.raises(Refused, match=f"is at {rev}: rebuild the core"):
        recon.tomoxide_cli()
    (tox / "Cargo.toml").write_text("[workspace]\n# edit\n")
    with pytest.raises(Refused, match=f"uncommitted changes \\({rev}-dirty\\)"):
        recon.tomoxide_cli()
    git("checkout", "-q", "Cargo.toml")
    monkeypatch.setattr(recon._core, "tomoxide_rev", lambda: rev)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    built = tmp_path / "built"
    built.write_text("#!/bin/sh\n")
    built.chmod(0o755)
    msg = {"reason": "compiler-artifact", "target": {"name": "tomoxide"}, "executable": str(built)}
    if os.name == "nt":
        (bin_ / "cargo.bat").write_text(f"@echo {json.dumps(msg)}\n")
    else:
        (bin_ / "cargo").write_text(f"#!/bin/sh\necho '{json.dumps(msg)}'\n")
        (bin_ / "cargo").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    # The arches cargo builds with are the core's, whatever this process has.
    monkeypatch.setenv("TOMOXIDE_CUDA_ARCH", "75")
    seen = []
    run = subprocess.run

    def recording(argv, **kw):
        if argv[1:2] == ["build"]:
            seen.append(kw.get("env", os.environ).get("TOMOXIDE_CUDA_ARCH"))
        return run(argv, **kw)

    monkeypatch.setattr(subprocess, "run", recording)
    name = "tomoxide.exe" if os.name == "nt" else "tomoxide"
    monkeypatch.setattr(recon._core, "cuda_arch", lambda: "")
    exe = recon.tomoxide_cli()
    assert exe == tmp_path / "cache" / rev / "sm_default" / name and os.access(exe, os.X_OK)
    assert sorted(p.name for p in exe.parent.iterdir()) == [".build.lock", name]
    monkeypatch.setattr(recon._core, "cuda_arch", lambda: "86;120")
    exe_120 = recon.tomoxide_cli()
    assert exe_120 == tmp_path / "cache" / rev / "sm_86_120" / name
    assert seen == [None, "86;120"]
    # Kept: neither the source nor cargo is needed again.
    shutil.rmtree(bin_)
    # Moved, not removed: Windows's git leaves its objects read-only.
    tox.rename(tox.with_name("moved"))
    assert recon.tomoxide_cli() == exe_120
    monkeypatch.setattr(recon._core, "cuda_arch", lambda: "")
    assert recon.tomoxide_cli() == exe


# Measured through the CLI on RTX 5000 Adas, the pouch scan (1800 x 1024 x
# 1024): laminography fbp at 44 deg took 28.6 s on one GPU, 23.2 s on two,
# 21.4 s on three; fourierrec 20 s on one to three, 116 s on one and three
# at 2048 x 2048. Parallel-beam fbp and fourierrec took ~6.5 s and ~6.9 s
# on one to three. On two RTX 5090s, tomoxide 0.16: parallel-beam fbp with
# paganin 17.5 s and 14.1 s at 721 x 1024 x 1024.
@pytest.mark.parametrize(
    "recipe, shape, tilt, cli, depth, used",
    [
        (RECIPE, (721, 640, 2048), 20.0, True, None, 1),  # fourierrec: split, no faster
        ({"algorithm": "fbp"}, (721, 1024, 1024), 20.0, True, None, 1090),  # a device a row at most
        ({"algorithm": "linerec"}, (721, 2048, 2048), 20.0, False, None, 2180),
        ({"algorithm": "fbp"}, (721, 640, 2048), 20.0, True, 450, 450),
        ({"algorithm": "fbp"}, (2, 448, 2048), 20.0, True, None, 14),  # MIN_PART_WORK each
        ({"algorithm": "fbp"}, (16, 8, 64), 20.0, True, None, 1),
        ({"algorithm": "sirt"}, (721, 640, 2048), 20.0, False, None, 1),
        ({"algorithm": "fbp"}, (721, 1024, 1024), None, False, None, 1),
        ({"algorithm": "fbp"}, (721, 1024, 1024), None, True, None, 1),
        ({"algorithm": "fbp", "retrieve_phase_method": "paganin"}, (721, 1024, 1024), None, True, None, 1024),
        ({"algorithm": "fbp", "retrieve_phase_method": "paganin"}, (721, 1024, 1024), None, False, None, 1),
        ({"algorithm": "gridrec"}, (721, 1024, 1024), None, True, None, 1),
    ],
)
def test_a_reconstruction_uses_the_gpus_tomoxide_spreads_it_over_to_its_gain(recipe, shape, tilt, cli, depth, used):
    assert align.recon_gpus(recipe, shape, tilt, cli, depth) == used


def test_only_the_work_tomoxide_spreads_takes_several_gpus():
    assert {n for n, o in REGISTRY.items() if o.max_gpus and not n.startswith("test.")} == {
        "recon.run",
        "recon.compare",
        "recon.split",
        "align.angle_sweep",
        "align.roll_apply",
        "align.curve_climb",
        "align.curve_holdout",
        "align.geometry_loop",
    }


@pytest.mark.parametrize(
    "op, params, used",
    [
        ("recon.run", {"tag": "w", "tilt_deg": 20.0, "recipe": {"algorithm": "fbp"}}, 14),
        ("recon.run", {"tag": "w", "tilt_deg": 20.0, "recipe": RECIPE}, 1),
        ("recon.run", {"tag": "s", "tilt_deg": 20.0, "recipe": {"algorithm": "fbp"}}, 1),
        ("recon.split", {"tag": "w", "tilt_deg": 20.0, "recipe": {"algorithm": "fbp"}}, 14),
        ("recon.compare", {"tag": "w", "tilt_deg": 20.0, "recipe": RECIPE, "variants": [{}, {"algorithm": "fbp"}]}, 14),
        ("align.angle_sweep", {"tag": "w"}, 1),
        ("align.tilt_scan", {"tag": "w"}, 1),
        ("align.curve_climb", {"tag": "w", "volume": "v.h5", "new_tag": "m", "z": [0, 100]}, 2),
        ("align.curve_climb", {"tag": "s", "volume": "v.h5", "new_tag": "m"}, 1),
        ("align.curve_loop", {"tag": "w", "volume": "v.h5", "new_tag": "m"}, 1),
        ("align.geometry_loop", {"tag": "w", "volume": "v.h5", "new_tag": "m"}, 2),
        ("align.geometry_loop", {"tag": "w", "volume": "v.h5", "new_tag": "m", "method": "rounds"}, 1),
        ("align.curve_holdout", {"tag": "w", "volume": "v.h5", "new_tag": "m"}, 2),
        # Each half holds one of the two frames: half the work, one GPU's.
        ("align.curve_holdout", {"tag": "w", "volume": "v.h5", "new_tag": "m", "z": [0, 100]}, 1),
        ("align.curve_holdout", {"tag": "w", "volume": "v.h5", "new_tag": "m", "method": "loop"}, 1),
    ],
)
def test_a_job_takes_no_more_gpus_than_its_call_is_spread_over(project, op, params, used):
    _scan(project, "s")
    _scan(project, "w", nproj=2, shape=(448, 2048))  # 478 rows at 20 deg: two tiles
    st = jobs.JobState(id="j", project=str(project.path), op=op, params=params, caller="cli", created="")
    assert jobs._most(st, project) == used
    assert jobs.share(3, jobs._most(st, project), []) == min(3, used)
    if op == "align.angle_sweep":
        project.commit(lambda f: f.recon.update(algorithm="fbp"))
        assert jobs._most(st, project) == 14


@pytest.mark.gpu
@pytest.mark.gpus(2)
def test_a_split_reconstruction_runs_on_two_gpus_and_makes_the_volume_one_does(project, capsys):
    # 448 rows of 2048 columns make 478 at 20 deg: two tiles.
    path, nproj, (rows, n) = project.work_dir / "w.h5", 61, (448, 2048)
    th = np.linspace(0, 360, nproj, endpoint=False).astype("f4")
    s = np.arange(n)[None, :]
    with h5py.File(path, "w") as f:
        d = f.create_dataset("exchange/data", (nproj, rows, n), "u2")
        for i, t in enumerate(np.deg2rad(th)):
            s0 = n / 2 + n * (0.2 * np.cos(t) - 0.1 * np.sin(t))
            p = 0.05 * np.exp(-((s - s0) ** 2) / (2 * (0.03 * n) ** 2)) * (1 + 0.3 * np.sin(np.arange(rows)[:, None] / 37))
            d[i] = np.rint(10000 * np.exp(-p)).astype("u2")
        f["exchange/data_white"] = np.full((1, rows, n), 10000, "u2")
        f["exchange/data_dark"] = np.zeros((1, rows, n), "u2")
        f["exchange/theta"] = th
    run(project, "scan.adopt", tag="w", h5=str(path), bin=1, kind="step")
    params = {"tag": "w", "center_px": n / 2, "tilt_deg": 20.0, "recipe": {"algorithm": "fbp"}}
    ended = []
    cards = sorted(shown_cards()[:2])
    # Named: this process's own CUDA runs on one GPU alone, which narrows a job's pool to it.
    for out, asked in (("one.h5", cards[1:]), ("two.h5", cards)):
        st = jobs.submit(project, "recon.run", {**params, "out": out}, "cli", gpus=asked)
        ended.append(jobs.wait(project, st.id, JOB_S))
    one, two = ended
    assert [(st.status, st.gpus) for st in ended] == [("done", cards[1:]), ("done", cards)], [st.error for st in ended]
    try:
        with h5py.File(one.result["artifacts"][0]) as a, h5py.File(two.result["artifacts"][0]) as b:
            va, vb = a["exchange/data"], b["exchange/data"]
            assert va.shape == vb.shape == (_core.lamino_depth(rows, 20.0), n, n)
            for z in range(0, va.shape[0], 32):
                assert np.array_equal(va[z : z + 32], vb[z : z + 32]), z
    finally:
        for st in ended:
            Path(st.result["artifacts"][0]).unlink()
    walls = [e["elapsed_s"] for e in dispatch.log_entries(project) if e["op"] == "recon.run" and e["status"] == "ok"]
    with capsys.disabled():
        print(f"\nrecon.run 61 x 448 x 2048 lamino fbp: one GPU {one.result['secs']:.2f} s reconstructing, "
              f"{walls[0]:.2f} s in all; two GPUs {two.result['secs']:.2f} s, {walls[1]:.2f} s")
