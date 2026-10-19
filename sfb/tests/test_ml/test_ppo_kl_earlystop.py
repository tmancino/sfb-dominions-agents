"""TDD: PPO KL early-stop config + helper (self-play value-head stability).

Genuine self-play diverged (value_loss 24->15000) because a strong frozen-self
opponent produces large policy updates -> KL blowup -> value-head/entropy
collapse. Standard fix: stop the epoch loop early when the per-epoch approx KL
exceeds target_kl. Pin the config field + the pure decision helper.
"""
from __future__ import annotations

from sfb.ml.base_config import BaseTrainingConfig
from sfb.ml.ppo import should_kl_early_stop


def test_target_kl_field_defaults_off():
    # None = no early stop (legacy behavior unchanged).
    assert BaseTrainingConfig().target_kl is None


def test_should_kl_early_stop_off_when_target_none():
    assert should_kl_early_stop(epoch_kl=0.5, target_kl=None) is False


def test_should_kl_early_stop_triggers_above_target():
    # Common PPO rule: stop when KL > 1.5 * target.
    assert should_kl_early_stop(epoch_kl=0.05, target_kl=0.03) is True
    assert should_kl_early_stop(epoch_kl=0.02, target_kl=0.03) is False


def test_should_kl_early_stop_boundary():
    # exactly 1.5x target -> not yet (strictly greater)
    assert should_kl_early_stop(epoch_kl=0.045, target_kl=0.03) is False
    assert should_kl_early_stop(epoch_kl=0.0451, target_kl=0.03) is True
