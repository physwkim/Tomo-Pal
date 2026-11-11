from conftest import band_at

from lamino_pal import _core, units
from lamino_pal.project import Scan, ZBand


def test_bin2_504_is_full_1008_5():
    s = Scan(tag="s", kind="step", h5="x.h5", bin=2)
    assert units.center_for_scan(s, 1008.5) == 504.0
    assert units.center_full(s, 504.0) == 1008.5
    one = s.model_copy(update={"bin": 1})
    assert units.center_for_scan(one, 1008.5) == units.center_full(one, 1008.5) == 1008.5


def test_a_parallel_beam_band_carries_as_the_tilt_zero_one():
    zb = ZBand(z=(10, 30), bin=2, depth=64)
    assert units.band_for(zb, 2, None, 64) == (10, 30)
    d20 = _core.lamino_depth(64, 20.0)
    assert units.band_for(zb, 2, 20.0, d20) == band_at((10, 30), 64, 0.0, 20.0, d20)
    back = ZBand(z=band_at((10, 30), 64, 0.0, 20.0, d20), bin=2, tilt_deg=20.0, depth=d20)
    assert units.band_for(back, 2, None, 64) == band_at(back.z, d20, 20.0, 0.0, 64)
    assert (units.beam(None), units.beam(19.5)) == ("parallel beam", "tilt 19.5°")
