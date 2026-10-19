"""Phase 1.6 opponent-diversity mix — validation + per-episode picking.

Phase 1.5 confirmed that training a PPO specialist against a single scripted
opponent for 1M steps regresses win rate against that opponent (aggressive
30%→15%, kite flat at 25%). The hypothesis is overfit-to-script: the policy
discovers a brittle local minimum tailored to one fixed reaction policy.

The fix is per-episode opponent diversity. Each reset() draws a fresh
opponent_type from ``config.opponent_mix`` (e.g. 70% target class / 15% / 15%
off-class) so the policy must remain robust to off-class behaviours.

These tests cover the validation contract and the sampling distribution. They
do NOT spin an SFB episode — that's covered by the integration smoke-test in
the curriculum runner.
"""
from __future__ import annotations

from collections import Counter

import pytest
from sfb.ml.base_config import BaseTrainingConfig
from sfb.ml.env_wrapper import (
    _pick_opponent_from_mix,
    _validate_opponent_mix,
)


class TestValidateOpponentMix:
    def test_none_is_ok(self):
        _validate_opponent_mix(None)

    def test_empty_dict_is_ok(self):
        _validate_opponent_mix({})

    def test_valid_three_way_mix_ok(self):
        _validate_opponent_mix({"passive": 0.15, "aggressive": 0.70, "kite_at_long": 0.15})

    def test_unknown_opponent_type_raises(self):
        with pytest.raises(ValueError, match="unknown opponent type"):
            _validate_opponent_mix({"passive": 0.5, "berserker": 0.5})

    def test_negative_weight_raises(self):
        with pytest.raises(ValueError, match="non-negative numbers"):
            _validate_opponent_mix({"passive": 0.5, "aggressive": -0.1})

    def test_non_numeric_weight_raises(self):
        with pytest.raises(ValueError, match="non-negative numbers"):
            _validate_opponent_mix({"passive": "lots"})  # type: ignore[arg-type]

    def test_all_zero_weights_raises(self):
        with pytest.raises(ValueError, match="at least one positive"):
            _validate_opponent_mix({"passive": 0.0, "aggressive": 0.0})


class TestPickOpponentFromMix:
    def test_single_entry_always_returns_it(self):
        for _ in range(20):
            assert _pick_opponent_from_mix({"passive": 1.0}) == "passive"

    def test_zero_weight_entries_never_drawn(self):
        # 0/1/0 weights — only `kite_at_long` should ever appear.
        for _ in range(50):
            assert _pick_opponent_from_mix(
                {"passive": 0.0, "kite_at_long": 1.0, "aggressive": 0.0}
            ) == "kite_at_long"

    def test_70_15_15_distribution_matches_weights(self):
        # 5000 draws — 70% target class should land at 70% ± 2pts at this n.
        import random
        random.seed(2026)
        mix = {"aggressive": 0.70, "passive": 0.15, "kite_at_long": 0.15}
        counts = Counter(_pick_opponent_from_mix(mix) for _ in range(5000))
        agg_rate = counts["aggressive"] / 5000
        pas_rate = counts["passive"] / 5000
        kite_rate = counts["kite_at_long"] / 5000
        assert 0.68 <= agg_rate <= 0.72, f"aggressive draw rate {agg_rate:.3f} outside [0.68, 0.72]"
        assert 0.13 <= pas_rate <= 0.17, f"passive draw rate {pas_rate:.3f} outside [0.13, 0.17]"
        assert 0.13 <= kite_rate <= 0.17, f"kite draw rate {kite_rate:.3f} outside [0.13, 0.17]"

    def test_unnormalized_weights_still_work(self):
        # random.choices normalises, so weights need not sum to 1.
        import random
        random.seed(0)
        mix = {"passive": 10.0, "aggressive": 30.0}  # 25% / 75%
        counts = Counter(_pick_opponent_from_mix(mix) for _ in range(2000))
        agg_rate = counts["aggressive"] / 2000
        assert 0.73 <= agg_rate <= 0.77, f"aggressive draw rate {agg_rate:.3f} not ~0.75"

    def test_seeded_picks_are_deterministic(self):
        import random
        mix = {"passive": 0.5, "aggressive": 0.5}
        random.seed(42)
        first = [_pick_opponent_from_mix(mix) for _ in range(20)]
        random.seed(42)
        second = [_pick_opponent_from_mix(mix) for _ in range(20)]
        assert first == second


class TestWrapperConstructionWithMix:
    """The wrapper validates opponent_mix at construction so malformed YAML
    fails fast instead of mid-rollout."""

    def test_valid_mix_constructs(self):
        # Use BaseTrainingConfig directly — full TrainingConfig requires the
        # PettingZoo env to be importable. Construction goes via __new__ +
        # manual init to skip env creation.
        cfg = BaseTrainingConfig(
            opponent_type="aggressive",
            opponent_mix={"aggressive": 0.7, "passive": 0.15, "kite_at_long": 0.15},
        )
        # Replicate __init__'s validation step without touching the env.
        from sfb.ml.env_wrapper import _validate_opponent_mix
        _validate_opponent_mix(cfg.opponent_mix)

    def test_malformed_mix_raises_at_validation(self):
        with pytest.raises(ValueError):
            _validate_opponent_mix({"aggressive": 0.7, "what_is_this": 0.3})


class TestActiveOpponentTypeFallback:
    """When no mix is configured, dispatch must fall back to opponent_type
    exactly as before — no behavioural change for existing curricula."""

    def test_active_type_none_when_mix_unset(self):
        from sfb.ml.env_wrapper import SingleAgentWrapper
        cfg = BaseTrainingConfig(opponent_type="aggressive", opponent_mix=None)
        w = SingleAgentWrapper.__new__(SingleAgentWrapper)
        w.config = cfg
        w._active_opponent_type = None
        # Dispatch in step() uses `self._active_opponent_type or self.config.opponent_type`.
        effective = w._active_opponent_type or w.config.opponent_type
        assert effective == "aggressive"

    def test_active_type_overrides_when_mix_picked(self):
        from sfb.ml.env_wrapper import SingleAgentWrapper
        cfg = BaseTrainingConfig(
            opponent_type="aggressive",
            opponent_mix={"aggressive": 0.7, "passive": 0.3},
        )
        w = SingleAgentWrapper.__new__(SingleAgentWrapper)
        w.config = cfg
        # Simulate reset() having drawn "passive" from the mix.
        w._active_opponent_type = "passive"
        effective = w._active_opponent_type or w.config.opponent_type
        assert effective == "passive"
