"""Tests for curriculum learning — phase-gated reward activation."""
from __future__ import annotations

import pytest
from sfb.feedback.shaping_config import SHAPINGConfig
from sfb.ml.curriculum import (
    REWARD_CATEGORY_FIELDS,
    CurriculumPhase,
    CurriculumScheduler,
)

# ---------------------------------------------------------------------------
# CurriculumPhase construction
# ---------------------------------------------------------------------------


class TestCurriculumPhase:
    def test_valid_phase(self) -> None:
        p = CurriculumPhase(name="test", step_range=(0, 100), active_rewards=["outcome"])
        assert p.name == "test"
        assert p.step_range == (0, 100)

    def test_unbounded_phase(self) -> None:
        p = CurriculumPhase(name="full", step_range=(500, None), active_rewards=["all"])
        assert p.step_range[1] is None

    def test_negative_start_raises(self) -> None:
        with pytest.raises(ValueError, match="step_range start"):
            CurriculumPhase(name="bad", step_range=(-1, 100), active_rewards=["all"])

    def test_end_before_start_raises(self) -> None:
        with pytest.raises(ValueError, match="step_range end"):
            CurriculumPhase(name="bad", step_range=(100, 50), active_rewards=["all"])


# ---------------------------------------------------------------------------
# Phase lookup at step boundaries
# ---------------------------------------------------------------------------


class TestCurriculumSchedulerPhaseLookup:
    def _make_scheduler(self) -> CurriculumScheduler:
        return CurriculumScheduler([
            CurriculumPhase("phase_a", step_range=(0, 100), active_rewards=["outcome"]),
            CurriculumPhase("phase_b", step_range=(100, 500), active_rewards=["outcome", "position"]),
            CurriculumPhase("phase_c", step_range=(500, None), active_rewards=["all"]),
        ])

    def test_step_0_is_phase_a(self) -> None:
        s = self._make_scheduler()
        assert s.current_phase_name(0) == "phase_a"

    def test_step_99_is_phase_a(self) -> None:
        s = self._make_scheduler()
        assert s.current_phase_name(99) == "phase_a"

    def test_step_100_is_phase_b(self) -> None:
        # step_range end is exclusive: [start, end)
        s = self._make_scheduler()
        assert s.current_phase_name(100) == "phase_b"

    def test_step_499_is_phase_b(self) -> None:
        s = self._make_scheduler()
        assert s.current_phase_name(499) == "phase_b"

    def test_step_500_is_phase_c(self) -> None:
        s = self._make_scheduler()
        assert s.current_phase_name(500) == "phase_c"

    def test_step_1_million_is_phase_c(self) -> None:
        s = self._make_scheduler()
        assert s.current_phase_name(1_000_000) == "phase_c"

    def test_no_phase_returns_none_name(self) -> None:
        # Gap between phases
        s = CurriculumScheduler([
            CurriculumPhase("only", step_range=(200, 300), active_rewards=["all"]),
        ])
        assert s.current_phase(0) is None
        assert s.current_phase_name(0) == "<none>"


# ---------------------------------------------------------------------------
# get_active_rewards
# ---------------------------------------------------------------------------


class TestGetActiveRewards:
    def test_outcome_only_phase(self) -> None:
        s = CurriculumScheduler([
            CurriculumPhase("start", step_range=(0, None), active_rewards=["outcome"]),
        ])
        active = s.get_active_rewards(0)
        assert active == frozenset({"outcome"})

    def test_multi_category_phase(self) -> None:
        s = CurriculumScheduler([
            CurriculumPhase("mid", step_range=(0, None),
                            active_rewards=["outcome", "position", "combat"]),
        ])
        active = s.get_active_rewards(50)
        assert "outcome" in active
        assert "position" in active
        assert "combat" in active
        assert "eaf" not in active

    def test_all_phase(self) -> None:
        s = CurriculumScheduler.default()
        active = s.get_active_rewards(0)
        assert "all" in active

    def test_no_matching_phase_defaults_to_all(self) -> None:
        s = CurriculumScheduler([
            CurriculumPhase("late", step_range=(1000, None), active_rewards=["outcome"]),
        ])
        # step 0 has no phase — should fall back to "all"
        active = s.get_active_rewards(0)
        assert "all" in active


# ---------------------------------------------------------------------------
# is_active
# ---------------------------------------------------------------------------


class TestIsActive:
    def _make_partial(self) -> CurriculumScheduler:
        return CurriculumScheduler([
            CurriculumPhase("p", step_range=(0, None),
                            active_rewards=["outcome", "position"]),
        ])

    def test_outcome_always_active(self) -> None:
        s = self._make_partial()
        assert s.is_active(0, "outcome") is True

    def test_active_category(self) -> None:
        s = self._make_partial()
        assert s.is_active(0, "position") is True

    def test_inactive_category(self) -> None:
        s = self._make_partial()
        assert s.is_active(0, "combat") is False
        assert s.is_active(0, "eaf") is False
        assert s.is_active(0, "movement") is False
        assert s.is_active(0, "safety") is False

    def test_all_phase_activates_everything(self) -> None:
        s = CurriculumScheduler.default()
        for cat in ("outcome", "position", "eaf", "movement", "combat", "safety"):
            assert s.is_active(0, cat) is True


# ---------------------------------------------------------------------------
# default()
# ---------------------------------------------------------------------------


class TestDefault:
    def test_default_has_all(self) -> None:
        s = CurriculumScheduler.default()
        assert "all" in s.get_active_rewards(0)

    def test_default_phase_name(self) -> None:
        s = CurriculumScheduler.default()
        assert s.current_phase_name(0) == "all"

    def test_default_covers_large_steps(self) -> None:
        s = CurriculumScheduler.default()
        assert "all" in s.get_active_rewards(10_000_000)


# ---------------------------------------------------------------------------
# from_dicts round-trip
# ---------------------------------------------------------------------------


class TestFromDicts:
    def test_roundtrip_basic(self) -> None:
        dicts = [
            {"name": "alpha", "step_start": 0, "step_end": 100,
             "active_rewards": ["outcome"]},
            {"name": "beta", "step_start": 100, "step_end": None,
             "active_rewards": ["outcome", "combat"]},
        ]
        s = CurriculumScheduler.from_dicts(dicts)
        assert s.current_phase_name(0) == "alpha"
        assert s.current_phase_name(100) == "beta"

    def test_roundtrip_unbounded(self) -> None:
        dicts = [
            {"name": "only", "step_start": 0, "active_rewards": ["all"]},
        ]
        s = CurriculumScheduler.from_dicts(dicts)
        assert "all" in s.get_active_rewards(999_999)

    def test_from_phases_constructor(self) -> None:
        phases = [CurriculumPhase("x", (0, None), ["outcome", "position"])]
        s = CurriculumScheduler.from_phases(phases)
        assert s.current_phase_name(0) == "x"


# ---------------------------------------------------------------------------
# apply_curriculum on SHAPINGConfig
# ---------------------------------------------------------------------------


class TestApplyCurriculum:
    def test_all_returns_self_values(self) -> None:
        cfg = SHAPINGConfig()
        result = cfg.apply_curriculum(frozenset({"all"}))
        # With "all" active, values should be unchanged
        assert result.medium_range_bonus == cfg.medium_range_bonus
        assert result.hw_fire_optimal == cfg.hw_fire_optimal

    def test_position_only_zeros_combat(self) -> None:
        cfg = SHAPINGConfig()
        result = cfg.apply_curriculum(frozenset({"outcome", "position"}))
        # Combat fields should be zeroed
        assert result.hw_fire_optimal == 0.0
        assert result.damage_dealt_per_pt == 0.0
        assert result.shield_break_bonus == 0.0
        assert result.fire_out_of_range == 0.0

    def test_position_only_zeros_eaf(self) -> None:
        cfg = SHAPINGConfig()
        result = cfg.apply_curriculum(frozenset({"outcome", "position"}))
        assert result.hw_armed_bonus == 0.0
        assert result.weapon_in_arc_bonus == 0.0

    def test_position_only_zeros_movement(self) -> None:
        cfg = SHAPINGConfig()
        result = cfg.apply_curriculum(frozenset({"outcome", "position"}))
        assert result.edge_proximity_coeff == 0.0
        assert result.edge_escape_bonus == 0.0

    def test_position_only_zeros_safety(self) -> None:
        cfg = SHAPINGConfig()
        result = cfg.apply_curriculum(frozenset({"outcome", "position"}))
        assert result.shield_facing_front == 0.0
        assert result.time_penalty_base == 0.0

    def test_position_only_preserves_position(self) -> None:
        cfg = SHAPINGConfig()
        result = cfg.apply_curriculum(frozenset({"outcome", "position"}))
        assert result.medium_range_bonus == cfg.medium_range_bonus
        assert result.long_range_penalty_base == cfg.long_range_penalty_base

    def test_outcome_always_preserved(self) -> None:
        cfg = SHAPINGConfig()
        # Even with no active categories besides nothing, outcome is preserved
        result = cfg.apply_curriculum(frozenset())
        assert result.victory_bonus == cfg.victory_bonus
        assert result.defeat_penalty == cfg.defeat_penalty
        assert result.draw_penalty == cfg.draw_penalty
        assert result.truncation_penalty == cfg.truncation_penalty

    def test_original_unchanged(self) -> None:
        cfg = SHAPINGConfig()
        original_combat = cfg.hw_fire_optimal
        cfg.apply_curriculum(frozenset({"outcome", "position"}))
        # Original must not be mutated
        assert cfg.hw_fire_optimal == original_combat

    def test_all_categories_active_no_zeroing(self) -> None:
        cfg = SHAPINGConfig()
        all_cats = frozenset({"outcome", "position", "eaf", "movement", "combat", "safety"})
        result = cfg.apply_curriculum(all_cats)
        assert result.hw_fire_optimal == cfg.hw_fire_optimal
        assert result.medium_range_bonus == cfg.medium_range_bonus

    def test_reward_category_fields_coverage(self) -> None:
        """Every category in REWARD_CATEGORY_FIELDS maps to real SHAPINGConfig fields."""
        cfg = SHAPINGConfig()
        for category, fields in REWARD_CATEGORY_FIELDS.items():
            for f in fields:
                assert hasattr(cfg, f), (
                    f"REWARD_CATEGORY_FIELDS['{category}'] references unknown field '{f}'"
                )
