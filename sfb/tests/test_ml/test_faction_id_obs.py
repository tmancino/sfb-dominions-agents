"""TDD: one-hot faction-id obs slot (two-sided all-faction league prerequisite).

The obs had NO explicit race label (own identity only implicit via weapon/mech
stats). For a single policy trained two-sided across all factions, it must be
able to condition on WHICH faction it controls. Add a 9-dim one-hot faction slot.
"""
from __future__ import annotations

import numpy as np
import sfb.api.pettingzoo_env as pz


def test_faction_index_covers_9_canonical_factions():
    assert set(pz._FACTION_INDEX) == {
        "fed", "klingon", "romulan", "gorn", "hydran",
        "kzinti", "lyran", "tholian", "orion",
    }
    # stable, unique indices 0..8
    assert sorted(pz._FACTION_INDEX.values()) == list(range(9))


def test_faction_id_dim_matches():
    assert pz._FACTION_ID_DIM == 9


def test_onehot_sets_correct_slot():
    v = pz._faction_onehot("gorn")
    assert v.shape == (9,)
    assert v.sum() == 1.0
    assert v[pz._FACTION_INDEX["gorn"]] == 1.0


def test_onehot_unknown_faction_is_all_zero():
    v = pz._faction_onehot("klingon-captured-xyz")
    # unknown -> all zero (graceful; never raises in the obs hot path)
    assert v.shape == (9,) and v.sum() == 0.0


def test_onehot_each_side_distinct():
    fed = pz._faction_onehot("fed")
    gorn = pz._faction_onehot("gorn")
    assert not np.array_equal(fed, gorn)


def test_faction_slot_set_per_side_in_live_obs():
    """Integration: each side's live obs carries ITS OWN faction one-hot."""
    import numpy as np
    from sfb.ml.config import TrainingConfig
    from sfb.ml.env_wrapper import SingleAgentWrapper

    cfg = TrainingConfig(
        scenario="1", max_turns=2, opponent_type="random",
        ship_distribution=[{"own": "fed/tcc", "opponent": "gorn/tcc", "weight": 1.0}],
    )
    w = SingleAgentWrapper(cfg)
    w.reset(seed=0)
    env = w._env
    # learning side = fed; opponent = gorn. The faction slot sits at the tail,
    # just before the (disabled) brief vector: indices [obs_dim-9 : obs_dim].
    fac_start = pz._OBS_DIM_1V1 - pz._FACTION_ID_DIM
    for agent in env.agents:
        od = env.observe(agent)
        obs = np.asarray(od["observation"], dtype=np.float32)
        ship = env._state.ships.get(agent)
        if ship is None:
            continue
        expect = pz._faction_onehot(getattr(ship, "faction", None))
        got = obs[fac_start:fac_start + pz._FACTION_ID_DIM]
        assert np.array_equal(got, expect), (
            f"{agent} ({getattr(ship,'faction',None)}): faction slot {got} != {expect}"
        )
