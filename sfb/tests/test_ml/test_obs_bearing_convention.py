"""Obs bearing must match the engine's hexside convention.

Regression for the 2026-06-13 finding: the obs `_bearing()` used
atan2(dy, dx) on raw axial coords (treating 60°-skewed axes as Cartesian),
producing a relative-bearing frame rotated ~120° and nonlinearly sheared
vs the engine's HexCoord.bearing_to() / _bearing_int_for_arc(). Every
positioning feature in _tactical_vec (shield_us/shield_them/FA flags) was
therefore in a corrupted frame the policy could not reconcile with the
(correct) engagement-geometry vector or the scripted expert's steering.
"""

import pytest
from sfb.api.pettingzoo_env import _bearing, _bearing_int_for_arc, _shield_facing
from sfb.hex.coordinates import HexCoord

# All 6 unit neighbors (axial flat-top) plus a few longer-range positions.
NEIGHBORS = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
FAR = [(3, 0), (0, 4), (-2, 5), (-3, 0), (2, -5), (4, -2), (5, 1), (-4, -1)]


@pytest.mark.parametrize("dq,dr", NEIGHBORS + FAR)
def test_obs_bearing_int_matches_engine(dq, dr):
    """int(_bearing) must equal the engine integer hexside bearing."""
    eng = _bearing_int_for_arc(0, 0, dq, dr)
    obs = int(_bearing(0, 0, dq, dr)) % 6
    assert obs == eng, f"({dq},{dr}): obs sector {obs} != engine {eng}"


@pytest.mark.parametrize("dq,dr", NEIGHBORS + FAR)
def test_bearing_to_consistency(dq, dr):
    """And it must match HexCoord.bearing_to (what the expert steers on)."""
    eng = HexCoord(0, 0).bearing_to(HexCoord(dq, dr))
    obs = int(_bearing(0, 0, dq, dr)) % 6
    assert obs == eng, f"({dq},{dr}): obs {obs} != bearing_to {eng}"


@pytest.mark.parametrize("facing", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("dq,dr", NEIGHBORS)
def test_shield_facing_matches_engine_delta(facing, dq, dr):
    """shield_us (relative sector) must equal (bearing - facing) % 6."""
    eng_bearing = HexCoord(0, 0).bearing_to(HexCoord(dq, dr))
    eng_delta = (eng_bearing - facing) % 6
    obs_bear = _bearing(0, 0, dq, dr)
    obs_sector = _shield_facing(facing, obs_bear)
    assert obs_sector == eng_delta, (
        f"facing={facing} dir=({dq},{dr}): obs_sector {obs_sector} != eng_delta {eng_delta}")
