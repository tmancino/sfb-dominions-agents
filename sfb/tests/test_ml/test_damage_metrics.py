"""Tests for the dense damage-vs-kill eval signal (sfb.ml.damage_metrics).

Kill-rate is a sparse binary outcome; these cover the continuous damage
fraction, the damage margin, and end-reason classification that give the
per-faction sweep its gradient. Pure functions — no torch/engine imports.
"""
from types import SimpleNamespace

import pytest
from sfb.ml.damage_metrics import (
    classify_end_reason,
    damage_margin,
    snapshot_damage_fraction,
)


def _snap(destroyed: int = 0, is_destroyed: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        destroyed_boxes=list(range(destroyed)), is_destroyed=is_destroyed
    )


def test_undamaged_ship_is_zero() -> None:
    assert snapshot_damage_fraction(_snap(0), total_boxes=100) == 0.0


def test_half_destroyed_is_half() -> None:
    assert snapshot_damage_fraction(_snap(50), total_boxes=100) == pytest.approx(0.5)


def test_killed_ship_short_circuits_to_one() -> None:
    # Catastrophic loss does not flag every SSD box; is_destroyed wins.
    assert snapshot_damage_fraction(_snap(12, is_destroyed=True), total_boxes=100) == 1.0


def test_fraction_clamped_to_one() -> None:
    assert snapshot_damage_fraction(_snap(150), total_boxes=100) == 1.0


def test_zero_total_boxes_is_safe() -> None:
    assert snapshot_damage_fraction(_snap(5), total_boxes=0) == 0.0


def test_damage_margin_positive_when_outdamaging() -> None:
    assert damage_margin(own_frac=0.1, enemy_frac=0.4) == pytest.approx(0.3)


def test_damage_margin_negative_when_losing() -> None:
    assert damage_margin(own_frac=0.6, enemy_frac=0.2) == pytest.approx(-0.4)


def test_end_reason_kill() -> None:
    assert classify_end_reason("W", any_disengaged=False, hit_max_steps=False) == "kill"
    assert classify_end_reason("L", any_disengaged=True, hit_max_steps=True) == "kill"


def test_end_reason_disengage_beats_timeout() -> None:
    assert classify_end_reason("D", any_disengaged=True, hit_max_steps=True) == "disengage"


def test_end_reason_timeout() -> None:
    assert classify_end_reason("D", any_disengaged=False, hit_max_steps=True) == "timeout"


def test_end_reason_other() -> None:
    assert classify_end_reason("D", any_disengaged=False, hit_max_steps=False) == "other"
