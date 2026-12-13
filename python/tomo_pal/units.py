"""The one place a decided value converts into a scan's or volume's own
units: a detector column between binnings, a z band between volumes.

A group stores its center as a full-resolution (bin 1) column; a bin-`b` file
is the `b`-pixel block mean, so full column `c` sits at `(c - (b-1)/2) / b`.
"""

from __future__ import annotations

from tomo_pal import _core
from tomo_pal.project import Scan, ZBand


def center_for_scan(scan: Scan, c_full: float) -> float:
    """The column of `scan`'s h5 that is full-resolution column `c_full`."""
    b = scan.bin
    return (c_full - (b - 1) / 2) / b


def center_full(scan: Scan, c_b: float) -> float:
    """The full-resolution column that is column `c_b` of `scan`'s h5."""
    b = scan.bin
    return c_b * b + (b - 1) / 2


def band_for(zb: ZBand, bin: int, tilt_deg: float | None, depth: int) -> tuple[int, int]:
    """The rows of z band `zb` in a `depth`-deep bin-`bin` volume at
    `tilt_deg` (None: in parallel beam), carried from the volume it was read
    from through the detector rows. Across binnings it holds every row that
    bins one of its own full-resolution rows."""
    (z0, z1), f = zb.z, zb.bin
    # The volume it was read from, as rows of `bin`: full rows z0·f .. z1·f + f - 1.
    z = (z0 * f // bin, (z1 * f + f - 1) // bin)
    return _core.band_at(z, -(-zb.depth * f // bin), zb.tilt_deg, tilt_deg, depth)


def beam(tilt_deg: float | None) -> str:
    """How a reconstruction at `tilt_deg` is named to the user."""
    return "parallel beam" if tilt_deg is None else f"tilt {tilt_deg:g}°"
