import os
import re
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from test_chem import EV, FIT, SHAPE, _mu, _spectrum
from test_energy import _blob, _decided, _final, _foreign, _frames, _refused, run

from tomo_pal import Exists, Refused, dispatch, jobs, scans
from tomo_pal.artifacts import save_h5
from tomo_pal.ops import REGISTRY
from tomo_pal.ops import energy as E
from tomo_pal.ops import texture as T
from tomo_pal.ops.chem import FitParams, FitResult, fit_path
from tomo_pal.ops.energy import stack_path, stacked
from tomo_pal.ops.particles import TableResult
from tomo_pal.ops.registry import series_meta

MIDDLE, RADIUS = (16, 32, 32), 13


def _ball():
    z, y, x = np.indices(SHAPE)
    r = np.sqrt((z - MIDDLE[0]) ** 2 + (y - MIDDLE[1]) ** 2 + (x - MIDDLE[2]) ** 2)
    return 1 / (1 + np.exp(2 * (r - RADIUS)))


@pytest.fixture(params=["lamino", "tomo"])
def fitted(project, run_job, request):
    """Series s at EV of one ball, its white line at 8350 eV throughout,
    registered, stacked and fitted, in a project of either kind."""
    kind = request.param
    run(project, "project.workflow", kind=kind, xanes=True)
    tags = [f"e{i}" for i in range(len(EV))]
    for t in tags:
        # The frames SHAPE is made of: 20° adds 2 slices to their rows.
        _frames(project, t, np.stack([_blob((24, 20), (32 if kind == "tomo" else 30, 64))] * 4))
    run(project, "scan.assign_group", tags=tags, group="g")
    run(project, "energy.series", tags=tags, series="s", energies_ev=EV)
    run(project, "energy.reference", ref_ev=8350.0)
    if kind == "tomo":
        project.commit(lambda f: [setattr(s, "center_px", 54.5) for s in f.scan])
    else:
        _decided(project)
    for i, (t, e) in enumerate(zip(tags, EV)):
        noise = 0.01 * np.random.default_rng(i).standard_normal(SHAPE)
        out = _final(project, t, (_ball() * _mu(e, 8350.0) + noise).astype("f4"))
        if kind == "tomo":
            with h5py.File(out, "r+") as f:
                del f["tomo_pal/provenance"].attrs["tilt_deg"]
                f["tomo_pal/provenance"].attrs["kind"] = "tomo"
    run_job(project, "energy.register", {"series": "s", "residual_limit_vox": 5.0})
    run_job(project, "energy.stack", {"series": "s"})
    run_job(project, "chem.fit", FIT)
    return project


def _one(s):
    """`s`'s particles as chem.particles holds them, of no volume."""
    lab, center, radius = T.segment(s)
    meta = T.ParticlesResult(
        series="s", reference="r", volume=(0, 0), bin=2, z=(0, len(s)), floor=0.0, particles=len(radius),
        radius_vox=(0, 0, 0), artifacts=[],
    )
    return T._Parts(meta, None, lab, center, radius, len(s), None, None)


def test_touching_balls_part_at_their_neck_each_about_its_deepest_voxel():
    z, y, x = np.indices((24, 40, 64))
    d = [np.sqrt((z - 12) ** 2 + (y - 20) ** 2 + (x - c) ** 2) for c in (20, 41)]
    s = ((d[0] < 11) | (d[1] < 11)).astype("f4")
    lab, center, radius = T.segment(s)
    assert len(radius) == 2 and (lab[s == 0] == 0).all() and (lab[s > 0] > 0).all()
    order = np.argsort(center[:, 2])
    np.testing.assert_allclose(center[order], [(12, 20, 20), (12, 20, 41)], atol=1)
    np.testing.assert_allclose(radius, 11, atol=1)
    assert lab[12, 20, 12] == order[0] + 1 and lab[12, 20, 50] == order[1] + 1
    assert (lab[:, :, :29][s[:, :, :29] > 0] == order[0] + 1).all()


def test_the_components_frames_are_the_dichroism_of_the_direction_along_the_radius():
    z, y, x = np.indices((24, 40, 40))
    s = (np.sqrt((z - 12) ** 2 + (y - 20) ** 2 + (x - 20) ** 2) < 10).astype("f4") * 2
    parts = _one(s)
    (c,), (rad,) = parts.center, parts.radius
    A, B, D = T.components(s, parts, np.array([[1.0, 2.0, 3.0, 4.0]]))

    def line(at, theta):
        return A[at] - np.cos(2 * theta) * B[at] - np.sin(2 * theta) * D[at]

    def strength(q):
        # The line through the first two nodes below the first, not below 0.
        return np.interp(q, [0, *T.NODES], [max(0.0, 1 - T.NODES[0] / (T.NODES[1] - T.NODES[0])), 1, 2, 3, 4])

    for off in ((0, 0, 5), (0, 4, 0), (3, 0, 0), (2, -3, 4), (0, 6, 6)):
        at = tuple(int(c[i]) + off[i] for i in range(3))
        g = np.array(at) - c
        n = np.linalg.norm(g)
        for theta in (0.0, 0.7, 2.1):
            along = (np.cos(theta) * g[2] + np.sin(theta) * g[1]) / n
            np.testing.assert_allclose(line(at, theta), 2 * strength(n / rad) * (1 / 6 - along**2 / 2), rtol=1e-5, atol=1e-7)
    middle = tuple(int(v) for v in c)
    assert (A[middle], B[middle], D[middle]) == (0, 0, 0)  # no direction there
    assert not A[s == 0].any()


@pytest.mark.gpu
def test_in_parallel_beam_a_slices_lines_fall_on_its_own_row_at_every_angle(on_gpu):
    z, y, x = np.indices((24, 40, 40))
    s = (np.sqrt((z - 9) ** 2 + (y - 14) ** 2 + (x - 25) ** 2) < 6).astype("f4")
    parts = replace(_one(s), column=19.5)
    theta = np.array([0.0, 60.0, 135.0, 270.0])
    tomo = T._Lines(parts, 24, s[None]).frames(0, theta)
    tilted = T._Lines(replace(parts, tilt=20.0), 24, s[None]).frames(0, theta)
    for f in tomo:  # each row holds its slice, whatever the angle
        np.testing.assert_allclose(f.sum(1), s.sum((1, 2)), rtol=2e-2, atol=0.5)
    assert np.abs(tilted.sum(2) - s.sum((1, 2))).max() > 5


def test_the_contrast_is_the_white_line_at_the_equator_less_that_at_mid_latitude_per_layer(tmp_path):
    z, y, x = np.indices((40, 48, 48))
    s = (np.sqrt((z - 20) ** 2 + (y - 24) ** 2 + (x - 24) ** 2) < 18).astype("f4")
    parts = _one(s)
    code = T.zones(parts)
    g = np.stack([z, y, x]) - parts.center[0][:, None, None, None]
    n = np.maximum(np.sqrt((g**2).sum(0)), 1e-6)
    q, nz2 = n / parts.radius[0], (g[0] / n) ** 2
    np.testing.assert_array_equal(code[(q > 0.6) & (q < 0.75) & (nz2 < 0.1) & (s > 0)], 3)
    np.testing.assert_array_equal(code[(q > 0.6) & (q < 0.75) & (nz2 > 0.35) & (nz2 < 0.55)], 4)
    assert not code[(nz2 > 0.65) | (q < 0.25) | (s == 0)].any()
    # A white line 0.4 eV higher at the equator of the second layer, 0.2 lower in the third's.
    wl = 8350 + np.where(nz2 < T.EQUATOR, np.select([code == 3, code == 5], [0.4, -0.2], 0.0), 0.0)
    box = ((2, 38), (1, 47), (0, 48))
    sl = tuple(slice(a, b) for a, b in box)
    mask = (s > 0)[sl]
    with h5py.File(tmp_path / "fit.h5", "w") as f:
        f["peak_energies"] = np.where(mask, wl[sl], np.nan)
        f["mask"] = mask.astype("u1")
    con, count = T.contrast(parts, tmp_path / "fit.h5", box)
    np.testing.assert_allclose(con, [[0, 0.4, -0.2, 0]], atol=1e-9)
    assert count.shape == (1, 4, 2) and (count[0, :3] >= T.VOXELS).all()
    assert count[0, 1].tolist() == [(code[sl] == 3).sum(), (code[sl] == 4).sum()]
    with pytest.raises(Refused, match="holds slices 2-50; the particles were found in 0-40"):
        T.contrast(parts, tmp_path / "fit.h5", ((2, 50), *box[1:]))


def test_a_particle_with_a_voxel_off_what_every_projection_saw_is_left_out():
    lab = np.zeros((1, 4, 9), np.int32)
    lab[0, :, :2], lab[0, :, 3:6], lab[0, :, 7:] = 1, 2, 3
    center, radius = np.arange(9, dtype="f4").reshape(3, 3), np.array([1, 2, 3], "f4")
    within = np.ones(lab.shape, bool)
    within[0, 0, 4] = within[0, 3, 6] = False  # one of particle 2's voxels, and one of none's
    got = T.whole(lab, center, radius, within)
    np.testing.assert_array_equal(got[0], np.where(lab == 3, 2, np.where(lab == 1, 1, 0)))
    assert (got[1].tolist(), got[2].tolist()) == (center[[0, 2]].tolist(), [1, 3])


@pytest.mark.slow
def test_the_particles_are_those_of_the_references_volume_as_it_stands(fitted, run_job):
    p = fitted
    assert T.grains(p, "s") is None
    # A table particles.table left at this name by default, as it did.
    table = p.work_dir / "artifacts/s_particles.h5"
    save_h5(table, {"series": "s", "stack": [1, 2], "energies": EV}, ok=np.ones(2, bool), labels=np.zeros(SHAPE, "i4"))
    with _refused(table, "chem.particles'"):
        T.grains(p, "s")
    with _refused(table, "chem.particles'"):
        T._parts(p, "s")
    table.unlink()
    r = run_job(p, "chem.particles", {"series": "s"})
    assert (r.reference, r.bin, r.z, r.particles) == ("e9", 2, (0, SHAPE[0]), 1)
    assert r.artifacts == [str(p.work_dir / "artifacts/s_particles.h5")]
    assert r.radius_vox[1] == pytest.approx(RADIUS, abs=1.5)
    parts = T._parts(p, "s")
    np.testing.assert_allclose(parts.center, [MIDDLE], atol=1)
    np.testing.assert_array_equal(parts.labels > 0, parts.density() > 0)
    # The one grain: its box of the stack's voxels, 3 wider each side and no wider than the stack.
    stack = stacked(p, "s")[0].box
    at = np.argwhere(parts.labels > 0)
    ends = [
        (max(0, int(a) - o - 3), min(n - o, int(b) + 1 - o + 3)) for a, b, (o, n) in zip(at.min(0), at.max(0), stack)
    ]
    assert T.grains(p, "s") == [(tuple(ends), len(at), pytest.approx(float(parts.radius[0])))]
    assert T.grains(p, "s", count=0) == []
    with pytest.raises(Refused, match="z: 4-40 is not slices of the volume's 32"):
        dispatch.validate(REGISTRY["chem.particles"], {"series": "s", "z": (4, 40), "overwrite": True}, p)
    # chem.texture writes them again: refused as that is, before its job.
    with pytest.raises(Exists, match=r"chem.particles: .*s_particles.h5 exists; pass overwrite to replace it"):
        dispatch.validate(REGISTRY["chem.texture"], {"series": "s"}, p)
    dispatch.validate(REGISTRY["chem.texture"], {"series": "s", "overwrite": True}, p)
    with pytest.raises(Refused, match="no series t"):
        run_job(p, "chem.particles", {"series": "t"})
    with pytest.raises(Refused, match="names no center: its lines cannot be drawn"):
        T._Lines(replace(parts, column=None), 40, parts.density()[None])
    _final(p, "e9", _ball().astype("f4"))
    with pytest.raises(Refused, match="series s's particles are of another reference volume: find them again"):
        T._parts(p, "s")


def test_a_particles_file_is_read_as_the_series_particles_only_when_it_is_one(project, monkeypatch):
    run(project, "project.workflow", kind="lamino", xanes=True)
    for t in ("lo", "hi"):
        _frames(project, t, np.stack([_blob((24, 20), (30, 64))] * 4))
    run(project, "energy.series", tags=["lo", "hi"], series="s", energies_ev=[8300.0, 8350.0])
    run(project, "energy.reference", ref_ev=8350.0)
    _decided(project)
    vol = Path(_final(project, "hi", _ball().astype("f4")))
    path = T.particles_path(project, "s")
    mine = T.ParticlesResult(
        series="s", reference="hi", volume=T._stamp(vol), bin=2, z=(0, SHAPE[0]), floor=0.1, particles=1,
        radius_vox=(1.0, 1.0, 1.0),
    )
    table = TableResult(
        series="s", stack=(1, 2), particles=1, ncm=1, not_ncm=0, overlap=1.0, turn_deg=0.0, index_median=None,
        e05_median_ev=None,
    )
    center = np.zeros((1, 3), "f4")
    for _ in _foreign(path, mine, table, center=center):
        with _refused(path, "chem.particles'"):
            T._found(project, "s")
        with _refused(path, "chem.particles'"):
            T._parts(project, "s")
    # Its meta without the particles' middles: not to be read, nor replaced.
    save_h5(path, mine.model_dump(mode="json", exclude={"artifacts"}))
    with _refused(path, "chem.particles'"):
        T._found(project, "s")
    with _refused(path, "chem.particles'"):
        dispatch.validate(REGISTRY["chem.particles"], {"series": "s", "overwrite": True}, project)
    save_h5(path, mine.model_dump(mode="json", exclude={"artifacts"}), center=center)
    assert T._found(project, "s")[3] == mine
    path.chmod(0)
    try:
        if not os.access(path, os.R_OK):  # a mode refuses no read as root
            said = f"{path} cannot be told to be chem.particles' file of series s: it could not be read (Permission denied): make it readable, or move it away"
            with pytest.raises(Refused, match=f"^{re.escape(said)}$"):
                dispatch.validate(REGISTRY["chem.particles"], {"series": "s", "overwrite": True}, project)
    finally:
        path.chmod(0o644)

    # One whose datasets h5py cannot look up, damaged, is no file of its either.
    class Damaged:
        attrs = {"meta": mine.model_dump_json(exclude={"artifacts"})}

        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def __contains__(self, _):
            raise RuntimeError("Unable to synchronously check link existence (bad heap free list)")

    monkeypatch.setattr(h5py, "File", Damaged)
    with _refused(path, "chem.particles'"):
        series_meta(project, "s", "particles", T.ParticlesResult)


def test_a_base_fit_over_a_stack_that_is_not_the_series_says_what_the_stack_is(project, monkeypatch):
    run(project, "project.workflow", kind="lamino", xanes=True)
    for t in ("lo", "hi"):
        _frames(project, t, np.stack([_blob((24, 20), (30, 64))] * 4))
    run(project, "energy.series", tags=["lo", "hi"], series="s", energies_ev=[8300.0, 8350.0])
    (project.work_dir / "artifacts").mkdir(exist_ok=True)
    asked = FitParams(**FIT)
    meta = FitResult(series="s", energies_ev=[8300.0, 8350.0], stack=(0, 0), voxels=0, objects=0, white_line_ev=None, e50_ev=None)
    with h5py.File(fit_path(project, asked), "w") as h:
        h.attrs.update(meta=meta.model_dump_json(exclude={"artifacts"}), params=asked.model_dump_json(exclude={"overwrite"}))
    stack = stack_path(project, "s")
    stack.write_bytes(b"not an HDF5 file")
    monkeypatch.setattr(E, "_held", lambda project, series: (None, (0, 0)))  # a stack is read once its registration holds
    with _refused(stack, "energy.stack's"):
        T._base_fit(project, "s")


def test_no_out_is_named_as_a_series_file(project, run_job):
    # particles.segment of a volume named as series s wrote its default out at artifacts/s_particles.h5,
    # chem.particles' file of s, of another layout: each was refused as existing, or replaced the other.
    run(project, "project.workflow", kind="lamino", xanes=True)
    for t in ("lo", "hi"):
        _frames(project, t, np.stack([_blob((24, 20), (30, 64))] * 4))
    run(project, "scan.assign_group", tags=["lo", "hi"], group="g")
    run(project, "energy.series", tags=["lo", "hi"], series="s", energies_ev=[8300.0, 8350.0])
    run(project, "energy.reference", ref_ev=8350.0)
    _decided(project)
    _final(project, "lo", _ball().astype("f4"))
    _final(project, "hi", _ball().astype("f4"), name="s.h5")
    found = run_job(project, "chem.particles", {"series": "s"})
    seg = {"volume": "s.h5", "voxel_um": 0.5, "z": (0, SHAPE[0]), "field_frac": 1.0}
    assert run_job(project, "particles.segment", seg).artifacts != found.artifacts
    assert T._parts(project, "s").meta.model_dump(exclude={"artifacts"}) == found.model_dump(exclude={"artifacts"})
    mip = {"volume": "s.h5", "z": (0, 4)}
    # Of a series to come too, t: it reads its files by these names.
    for name in (
        "s_register", "s_stack", "s_particles", "s_texture_spectrum", "s_chem_fit_wl_kernel", "t_stack",
        "s_stack_corrected", "s_stack_repeats", "s_chem_shift", "s_chem_shift_raw", "s_chem_shift_views", "s_chem_shift_raw_views",
    ):  # fmt: skip
        for op, params in (("particles.segment", seg), ("export.mip", mip)):
            with pytest.raises(Refused, match=rf"out: .*[\\/]artifacts[\\/]{name}\.h5 is named, case aside, as .*'s? file of a series"):
                dispatch.validate(REGISTRY[op], {**params, "out": f"artifacts/{name}.h5"}, project)
    assert dispatch.validate(REGISTRY["export.mip"], {**mip, "out": "s_stack.h5"}, project).out == str(project.work_dir / "s_stack.h5")
    # Its name in any case: a file system that takes one case for another opens the stack by it. The
    # directory in another case is artifacts/ where the file system says so.
    with pytest.raises(Refused, match=r"is named, case aside, as energy\.stack's file of a series"):
        dispatch.validate(REGISTRY["export.mip"], {**mip, "out": "artifacts/s_Stack.H5"}, project)
    if (project.work_dir / "ARTIFACTS").exists():
        with pytest.raises(Refused, match=r"named, case aside, as energy\.stack's file of a series"):
            dispatch.validate(REGISTRY["export.mip"], {**mip, "out": "ARTIFACTS/s_stack.h5"}, project)
    else:
        assert dispatch.validate(REGISTRY["export.mip"], {**mip, "out": "ARTIFACTS/s_stack.h5"}, project)
    # Named so through a link, or a link so named that leads elsewhere, or the file that link opens by its
    # own name: stack_path reads it all the same.
    try:
        (project.work_dir / "arts").symlink_to(project.work_dir / "artifacts", target_is_directory=True)
        (project.work_dir / "artifacts/u_stack.h5").symlink_to(project.work_dir / "big/u_stack.h5")
        (project.work_dir / "x2.h5").symlink_to(project.work_dir / "artifacts/w_stack.h5")
        (project.work_dir / "artifacts/z_stack.h5").symlink_to(project.work_dir / "artifacts/z_stack.h5")
        (project.work_dir / "artifacts/Y_STACK.h5").symlink_to(project.work_dir / "big/y.h5")
    except OSError:
        pytest.skip("no links here")
    for out in ("arts/v_stack.h5", "arts/u_stack.h5", "artifacts/u_stack.h5", "big/u_stack.h5", "x2.h5", "big/y.h5", "BIG/y.h5"):
        with pytest.raises(Refused, match=r"named, case aside, as energy\.stack's file of a series"):
            dispatch.validate(REGISTRY["export.mip"], {**mip, "out": out}, project)
    # Said by the series' file, which the path given may not name.
    art = project.work_dir / "artifacts"
    for out, at in (("big/u_stack.h5", art / "u_stack.h5"), ("x2.h5", art / "w_stack.h5")):
        with pytest.raises(Refused) as e:
            dispatch.validate(REGISTRY["export.mip"], {**mip, "out": out}, project)
        said = "move away the link between them, or give another name"
        assert str(e.value) == f"out: {project.work_dir / out} is {at}, named, case aside, as energy.stack's file of a series: {said}"
    # Through a folder that is artifacts/, by the name it is given.
    with pytest.raises(Refused) as e:
        dispatch.validate(REGISTRY["export.mip"], {**mip, "out": "arts/v_stack.h5"}, project)
    assert str(e.value) == f"out: {project.work_dir / 'arts/v_stack.h5'} is named, case aside, as energy.stack's file of a series: give another name"
    # A link that loops, which opens no file, refuses nothing else.
    assert dispatch.validate(REGISTRY["export.mip"], {**mip, "out": "plain.h5"}, project)


@pytest.mark.slow
def test_the_texture_spectrum_is_refused_frames_not_at_the_references_magnification(fitted):
    p = fitted
    # Refused at its submit, as a job; its particles are not asked for: chem.texture makes them first.
    op = REGISTRY["chem.texture_spectrum"]
    assert not (p.work_dir / "artifacts/s_particles.h5").exists()
    dispatch.validate(op, {"series": "s"}, p)
    dispatch.validate(REGISTRY["chem.texture"], {"series": "s"}, p)
    with h5py.File(scans.find(p, "e3")[1], "r+") as f:
        f["exchange/theta"][0] += 1.0
    with pytest.raises(Refused, match="scan e3's frames or angles are not those of e0"):
        dispatch.validate(op, {"series": "s"}, p)
    run(p, "energy.optics", magnification=25.0, optical_axis_px=None)
    # Every energy but the reference's, e9: none was written by energy.apply.
    off = ", ".join(sorted(f"e{i}" for i in range(len(EV)) if i != 9))
    with pytest.raises(Refused, match=f"^{off} of series s are not at the reference's magnification: .* energy.apply"):
        dispatch.validate(op, {"series": "s"}, p)


@pytest.mark.slow
def test_the_correction_starts_from_the_newest_fit_that_left_the_dichroism_in(fitted, run_job):
    p = fitted
    plain = p.work_dir / "artifacts/s_chem_fit_wl_quad5.h5"
    assert T._base_fit(p, "s") == plain
    _spectrum(p, EV, [0.0, 0.0, *[0.1] * 15, 0.0, 0.0, 0.0])
    out = run_job(p, "chem.fit", {**FIT, "dichroism": True})
    assert out.artifacts == [str(p.work_dir / "artifacts/s_chem_fit_wl_quad5_tex.h5")]
    assert T._base_fit(p, "s") == plain
    plain.unlink()
    with pytest.raises(Refused, match="series s has no fit: fit it with chem.fit"):
        T._base_fit(p, "s")


@pytest.mark.slow
def test_a_texture_job_holds_every_file_its_parts_read_and_write(fitted, run_job):
    p = fitted
    params = dispatch.validate(REGISTRY["chem.texture"], {"series": "s"}, p).model_dump(mode="json")
    assert params["base"] == str(p.work_dir / "artifacts/s_chem_fit_wl_quad5.h5")
    d = jobs.jobs_dir(p) / "20260101-000000-chem.texture-abcd"
    d.mkdir(parents=True)
    st = jobs.JobState(
        id=d.name, project=str(p.path), op="chem.texture", params=params, caller="cli", gpu=None,
        status="running", created="2026-01-01T00:00:00", host="elsewhere",
    )
    (d / "state.json").write_text(st.model_dump_json())
    with pytest.raises(Refused, match=f"job {d.name} is reading .*s_stack.h5"):
        jobs.submit(p, "energy.stack", {"series": "s", "overwrite": True}, "cli")
    at = p.work_dir / "artifacts"
    final = scans.final(p, "e9")
    held = [
        ("s_stack.h5", "reading"),
        ("s_register.h5", "reading"),
        ("s_chem_fit_wl_quad5.h5", "reading"),
        ("s_particles.h5", "writing"),
        ("s_texture_spectrum.h5", "writing"),
        ("s_chem_fit_wl_quad5_tex.h5", "writing"),
    ]
    for name, doing in held:
        path = str((at / name).resolve())
        assert jobs.busy(p, jobs.list_(p), set(), {path}) == (st, doing, path), name
    assert jobs.busy(p, jobs.list_(p), set(), {str(final)}) == (st, "reading", str(final))
    # A newer fit of other params made while it runs is not the one it started from.
    run_job(p, "chem.fit", {**FIT, "wl": "kernel"})
    for name, doing in held:
        path = str((at / name).resolve())
        assert jobs.busy(p, jobs.list_(p), set(), {path}) == (st, doing, path), name
    # A scan taken out of the series while it runs is read all the same; these params submitted again are refused.
    spectrum = dispatch.validate(REGISTRY["chem.texture_spectrum"], {"series": "s"}, p)
    e3 = str(scans.find(p, "e3")[1].resolve())
    run(p, "energy.series", tags=["e3"], series=None)
    assert jobs.busy(p, jobs.list_(p), set(), {e3}) == (st, "reading", e3)
    assert e3 in dispatch.reads(REGISTRY["chem.texture_spectrum"], spectrum, p)
    with pytest.raises(Refused, match="^series s holds e0, e1, e2, e4, .* now, not the scans submitted: submit it again$"):
        dispatch.validate(REGISTRY["chem.texture_spectrum"], spectrum.model_dump(mode="json"), p)


@pytest.mark.slow
def test_the_texture_fits_the_stack_its_base_is_of_whatever_fit_it_is_asked(fitted):
    # Its before is the base's, a fit of energy.stack's stack: an after of chem.correct's would add the correction to it.
    p = fitted
    fit = {k: list(v) if isinstance(v, tuple) else v for k, v in FIT.items() if k != "series"}
    params = dispatch.validate(REGISTRY["chem.texture"], {"series": "s", "fit": {**fit, "corrected": True}}, p)
    outs = {Path(q).name for q in dispatch.outputs(REGISTRY["chem.texture"], params, p)}
    assert "s_chem_fit_wl_quad5_tex.h5" in outs and not any("_cor" in q for q in outs)
    assert not any("corrected" in q for q in dispatch.reads(REGISTRY["chem.texture"], params, p))


@pytest.mark.slow
def test_a_texture_job_an_earlier_version_recorded_holds_what_the_project_has_now(fitted):
    p = fitted
    # Its params name no volume, base or fit: they are read off the project.
    d = jobs.jobs_dir(p) / "20260101-000000-chem.texture-abcd"
    d.mkdir(parents=True)
    st = jobs.JobState(
        id=d.name, project=str(p.path), op="chem.texture", params={"series": "s", "overwrite": False}, caller="cli",
        gpu=None, status="running", created="2026-01-01T00:00:00", host="elsewhere",
    )
    (d / "state.json").write_text(st.model_dump_json())
    at = p.work_dir / "artifacts"
    held = [
        (at / "s_stack.h5", "reading"),
        (at / "s_register.h5", "reading"),
        (at / "s_chem_fit_wl_quad5.h5", "reading"),
        (scans.final(p, "e9"), "reading"),
        (scans.final(p, "e3"), "reading"),
        (scans.find(p, "e3")[1], "reading"),
        (at / "s_particles.h5", "writing"),
        (at / "s_texture_spectrum.h5", "writing"),
        (at / "s_chem_fit_wl_quad5_tex.h5", "writing"),
    ]
    for path, doing in held:
        path = str(path.resolve())
        assert jobs.busy(p, jobs.list_(p), set(), {path}) == (st, doing, path), path


@pytest.mark.slow
def test_a_texture_job_an_earlier_version_recorded_with_a_fit_of_its_own_holds_the_newest_fit(fitted):
    p = fitted
    # Its run started from the series' newest fit, whatever `fit` it was asked.
    d = jobs.jobs_dir(p) / "20260101-000000-chem.texture-abcd"
    d.mkdir(parents=True)
    fit = {k: list(v) if isinstance(v, tuple) else v for k, v in FIT.items() if k != "series"}
    st = jobs.JobState(
        id=d.name, project=str(p.path), op="chem.texture", params={"series": "s", "overwrite": False, "fit": fit},
        caller="cli", gpu=None, status="running", created="2026-01-01T00:00:00", host="elsewhere",
    )
    (d / "state.json").write_text(st.model_dump_json())
    base = str((p.work_dir / "artifacts/s_chem_fit_wl_quad5.h5").resolve())
    assert jobs.busy(p, jobs.list_(p), set(), {base}) == (st, "reading", base)
