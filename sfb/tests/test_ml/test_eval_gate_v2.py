"""TDD for the redesigned eval gate (eval_per_faction_v2).

Three pure helpers are pinned here before wiring the powered eval:
  - mix_opponent_for_seed: deterministic tournament-realistic opponent rotation
  - is_tactical_win: survived AND out-damaged the enemy
  - is_real_fight: NOT a turn-1/short self-disengage AND made contact
Plus the per-faction aggregation (kill/tac over all games AND real-fights only).
"""
from __future__ import annotations

import pytest
from sfb.ml.eval_gate_v2 import (
    MIX_ROTATION,
    GameRecord,
    aggregate_faction,
    is_real_fight,
    is_tactical_win,
    mix_opponent_for_seed,
)


# ── (a) mix rotation: deterministic, documented, covers all three styles ──
def test_mix_rotation_is_deterministic_and_covers_all_styles():
    seeds = list(range(12))
    got = [mix_opponent_for_seed(s) for s in seeds]
    # same seed -> same opponent (determinism)
    assert got == [mix_opponent_for_seed(s) for s in seeds]
    # all three tournament styles appear
    assert set(got) == {"aggressive", "kite_at_long", "passive"}


def test_mix_rotation_weights_aggressive_majority():
    # Realistic tournament play engages more than it perpetually kites:
    # aggressive should be the plurality over a full n=20 sweep.
    counts = {s: 0 for s in MIX_ROTATION}
    for seed in range(20):
        counts[mix_opponent_for_seed(seed)] += 1
    assert counts["aggressive"] >= counts["kite_at_long"]
    assert counts["aggressive"] >= counts["passive"]
    assert sum(counts.values()) == 20


# ── (b) tactical win: survived AND out-damaged ──
def test_tactical_win_requires_survival_and_damage_margin():
    # survived + out-damaged -> tactical win
    assert is_tactical_win(own_destroyed=False, own_gone=False, own_frac=0.1, enemy_frac=0.6)
    # out-damaged but we DIED -> not a tactical win
    assert not is_tactical_win(own_destroyed=True, own_gone=False, own_frac=0.6, enemy_frac=1.0)
    # survived but UNDER-damaged enemy -> not a tactical win
    assert not is_tactical_win(own_destroyed=False, own_gone=False, own_frac=0.6, enemy_frac=0.1)
    # we fled the board (gone) -> not a tactical win even if margin looks ok
    assert not is_tactical_win(own_destroyed=False, own_gone=True, own_frac=0.0, enemy_frac=0.3)
    # exact tie in damage is NOT a win (must strictly out-damage)
    assert not is_tactical_win(own_destroyed=False, own_gone=False, own_frac=0.3, enemy_frac=0.3)


# ── (c) real-fight filter: not an early self-disengage, made contact ──
def test_real_fight_filter():
    # made contact, ran past turn 3, nobody fled early -> real fight
    assert is_real_fight(min_range=2, end_turn=8, own_gone=False)
    # turn-1 self-disengage -> NOT a real fight
    assert not is_real_fight(min_range=20, end_turn=1, own_gone=True)
    # never made contact (kited the whole time) -> NOT a real fight
    assert not is_real_fight(min_range=9, end_turn=20, own_gone=False)
    # short flee (own gone, low turn) -> NOT a real fight
    assert not is_real_fight(min_range=4, end_turn=2, own_gone=True)


# ── per-faction aggregation: dual metric over all games AND real-fights ──
def _rec(outcome, tac, real):
    return GameRecord(outcome=outcome, tactical_win=tac, real_fight=real)


def test_aggregate_reports_dual_metric_over_all_and_realfights():
    games = [
        _rec("W", True, True),    # real kill
        _rec("D", True, True),    # real tac-win, no kill
        _rec("D", False, False),  # degenerate flee
        _rec("L", False, True),   # real loss
    ]
    agg = aggregate_faction("romulan", games)
    assert agg["n"] == 4
    assert agg["kills"] == 1
    assert agg["kill_rate_all"] == pytest.approx(0.25)
    # real-fights only: 3 games (excludes the degenerate flee)
    assert agg["n_real_fight"] == 3
    assert agg["kill_rate_real"] == pytest.approx(1 / 3)
    assert agg["tac_win_rate_all"] == pytest.approx(0.5)
    assert agg["pct_real_fight"] == pytest.approx(0.75)


def test_aggregate_handles_zero_real_fights_without_div0():
    games = [_rec("D", False, False), _rec("D", False, False)]
    agg = aggregate_faction("gorn", games)
    assert agg["n_real_fight"] == 0
    assert agg["kill_rate_real"] == 0.0  # no div-by-zero
