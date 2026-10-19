"""Frame-invariance regression — the slot-0 == slot-1 mirror-obs guard.

Regression for the 2026-06-17 finding (the bearing-bug *class*): the obs
encoded ABSOLUTE board orientation in several dims (own absolute facing,
enemy absolute facing, enemy signed rel-position, tactical bearing, and the
edge-awareness vector). At a symmetric mirror reset (same faction + weights
both sides, mirrored facings) the two slots' observations therefore DIFFERED,
so the policy could not learn a slot-symmetric value/action mapping and the
per-faction mirror came out lopsided (fed 13/3, kzinti 1/14).

The fix made every geometry dim EGOCENTRIC (own facing = the reference frame):
  - own_vec[2] absolute facing      -> 0.0 (self is the frame)
  - enemy_vec[0] signed rel-pos     -> relative bearing (bearing_to - own.facing)/6
  - enemy_vec[2] absolute facing    -> relative facing (enemy.facing - own.facing)/6
  - tac_vec[1] absolute bearing      -> relative bearing (bearing - own.facing)%6
  - _edge_awareness [L,R,T,B]        -> facing-invariant [far,near] per axis

This test is the FAIL-CLOSED GATE preventing the bug class from recurring.

It runs on the `mirror_balanced` drill scenario — a BOARD-CENTERED,
point-symmetric laydown (both ships point-symmetric about the board centre
(21.5, 15.5), not merely about their mutual midpoint). On that laydown the
two slots' obs must be BITWISE-IDENTICAL across ALL 208 dims, including the
two edge-margin dims (the 0.0435 board-position residual seen on canonical
scenario "1" vanishes because the board edges are now equidistant for both
ships). Canonical scenario "1" is left untouched (authentic SFB laydown).
"""
import logging

import numpy as np
import pytest

logging.disable(logging.CRITICAL)

from sfb.ml.config import TrainingConfig
from sfb.ml.env_wrapper import SingleAgentWrapper

# Float epsilon for "bitwise identical" (obs are float32).
_EPS = 1e-6


def _mirror_obs(faction: str = "fed/tcc", seed: int = 0):
    cfg = TrainingConfig(
        scenario="mirror_balanced",
        max_turns=2,
        scenario_variation_enabled=False,
        randomize_facings=False,
        opponent_type="random",
        ship_distribution=[{"own": faction, "opponent": faction, "weight": 1.0}],
    )
    w = SingleAgentWrapper(cfg)
    w.reset(seed=seed)
    env = w._env
    assert env is not None, "SingleAgentWrapper failed to build its SFBEnv"
    # env.observe / env.agents are the PettingZoo AEC API (present at runtime;
    # SFBEnv lacks complete type stubs for them — narrow targeted, not file-wide).
    obss = [
        np.asarray(env.observe(a)["observation"], dtype=np.float32)  # type: ignore[attr-defined]
        for a in env.agents  # type: ignore[attr-defined]
    ]
    assert len(obss) == 2, f"expected a 1v1 mirror, got {len(obss)} agents"
    return obss[0], obss[1]


@pytest.mark.parametrize("faction", ["fed/tcc", "klingon/d7", "kzinti/cm"])
def test_all_dims_bitwise_identical_on_mirror_balanced(faction):
    """HARD GATE: on the board-centered mirror, ALL 208 obs dims must match.

    No exceptions for the edge dims — the board-centered laydown makes them
    identical too. If any dim diverges, the obs has regressed to encoding
    absolute board orientation (the bearing-bug class).
    """
    a, b = _mirror_obs(faction)
    diff = np.abs(a - b)
    leaking = np.flatnonzero(diff > _EPS).tolist()
    assert not leaking, (
        f"{faction}: obs differs between the two mirror slots at dims {leaking} "
        f"(slot0={a[leaking]} slot1={b[leaking]}) — frame leak regressed"
    )
