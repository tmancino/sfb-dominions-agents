"""Tests for the composable agent spec parser (AgentSpec, ComponentSpec).

Covers:
- AgentSpec.from_dict: correct parsing of components, curriculum, and rubric
- ComponentSpec filtering helpers
- CurriculumScheduler and CompositeRubric integration
- AgentSpec.from_toml with the canonical kirk-v2-experimental.toml
- Clear error messages for missing required sections/fields
"""
from __future__ import annotations

from pathlib import Path

import pytest
from sfb.agents.composite.spec import AgentSpec, ComponentSpec

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Minimal valid spec dict (mirrors the TOML structure)
MINIMAL_SPEC: dict = {
    "agent": {
        "id": "test-agent-v1",
        "components": [
            {"role": "movement", "type": "rl_head", "model": "te-kirk-movement-head-v1"},
            {"role": "firing", "type": "rl_head", "model": "te-kirk-fire-head-v1"},
            {"role": "strategy", "type": "llm_skill", "skill": "tactical_review"},
            {"role": "special_tactics", "type": "rule", "rule": "disengagement_protocol"},
        ],
    },
}

FULL_SPEC: dict = {
    "agent": {
        "id": "kirk-v2-full",
        "components": [
            {"role": "strategy", "type": "llm_skill", "skill": "tactical_review"},
            {"role": "energy_allocation", "type": "rl_head", "model": "te-kirk-eaf-head-v1"},
            {"role": "movement", "type": "rl_head", "model": "te-kirk-movement-head-v1"},
            {"role": "firing", "type": "rl_head", "model": "te-kirk-fire-head-v1"},
            {"role": "special_tactics", "type": "rule", "rule": "disengagement_protocol"},
        ],
    },
    "curriculum": {
        "phases": [
            {
                "name": "outcome_only",
                "step_start": 0,
                "step_end": 25000,
                "active_rewards": ["outcome", "position"],
            },
            {
                "name": "full",
                "step_start": 25000,
                # no step_end = unbounded
                "active_rewards": ["all"],
            },
        ],
    },
    "rubric": {
        "dimensions": [
            {"metric": "win_rate", "weight": 0.40},
            {"metric": "draw_rate", "weight": -0.30},
            {"metric": "loss_rate", "weight": -0.20},
            {"metric": "truncation_rate", "weight": -0.10},
        ],
    },
}


# ---------------------------------------------------------------------------
# Basic parsing
# ---------------------------------------------------------------------------

class TestAgentSpecFromDict:
    def test_agent_id_parsed(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        assert spec.agent_id == "test-agent-v1"

    def test_component_count(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        assert len(spec.components) == 4

    def test_no_components_section_allowed(self):
        """Spec with no components list should parse cleanly."""
        d = {"agent": {"id": "empty-agent"}}
        spec = AgentSpec.from_dict(d)
        assert spec.agent_id == "empty-agent"
        assert spec.components == []

    def test_curriculum_phases_absent_gives_empty_list(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        assert spec.curriculum_phases == []

    def test_rubric_dimensions_absent_gives_empty_list(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        assert spec.rubric_dimensions == []

    def test_full_spec_curriculum_parsed(self):
        spec = AgentSpec.from_dict(FULL_SPEC)
        assert len(spec.curriculum_phases) == 2
        assert spec.curriculum_phases[0]["name"] == "outcome_only"

    def test_full_spec_rubric_parsed(self):
        spec = AgentSpec.from_dict(FULL_SPEC)
        assert len(spec.rubric_dimensions) == 4

    def test_rubric_weights(self):
        spec = AgentSpec.from_dict(FULL_SPEC)
        weights = {d["metric"]: d["weight"] for d in spec.rubric_dimensions}
        assert weights["win_rate"] == pytest.approx(0.40)
        assert weights["draw_rate"] == pytest.approx(-0.30)


# ---------------------------------------------------------------------------
# ComponentSpec parsing
# ---------------------------------------------------------------------------

class TestComponentSpecParsing:
    def test_rl_head_role_and_type(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        comp = spec.get_component("movement")
        assert comp is not None
        assert comp.role == "movement"
        assert comp.type == "rl_head"
        assert comp.model == "te-kirk-movement-head-v1"

    def test_llm_skill_component(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        comp = spec.get_component("strategy")
        assert comp is not None
        assert comp.type == "llm_skill"
        assert comp.skill == "tactical_review"
        assert comp.model is None

    def test_rule_component(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        comp = spec.get_component("special_tactics")
        assert comp is not None
        assert comp.type == "rule"
        assert comp.rule == "disengagement_protocol"

    def test_get_component_missing_role_returns_none(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        assert spec.get_component("energy_allocation") is None

    def test_get_component_movement(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        comp = spec.get_component("movement")
        assert comp is not None
        assert comp.role == "movement"

    def test_rl_head_filter(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        heads = spec.rl_head_components()
        assert len(heads) == 2
        roles = {c.role for c in heads}
        assert roles == {"movement", "firing"}

    def test_rl_head_filter_full_spec(self):
        spec = AgentSpec.from_dict(FULL_SPEC)
        heads = spec.rl_head_components()
        roles = {c.role for c in heads}
        assert roles == {"energy_allocation", "movement", "firing"}

    def test_component_from_dict_invalid_type_raises(self):
        with pytest.raises(ValueError, match="unsupported type"):
            ComponentSpec.from_dict({"role": "movement", "type": "unknown_type"})

    def test_component_from_dict_missing_role_raises(self):
        with pytest.raises(ValueError, match="missing required 'role'"):
            ComponentSpec.from_dict({"type": "rl_head"})

    def test_component_from_dict_missing_type_raises(self):
        with pytest.raises(ValueError, match="missing required 'type'"):
            ComponentSpec.from_dict({"role": "movement"})


# ---------------------------------------------------------------------------
# Error cases for AgentSpec.from_dict
# ---------------------------------------------------------------------------

class TestAgentSpecErrors:
    def test_missing_agent_section_raises(self):
        with pytest.raises(ValueError, match="missing required '\\[agent\\]' section"):
            AgentSpec.from_dict({})

    def test_missing_agent_id_raises(self):
        with pytest.raises(ValueError, match="missing required 'id' field"):
            AgentSpec.from_dict({"agent": {"components": []}})

    def test_invalid_curriculum_type_raises(self):
        d = {"agent": {"id": "x"}, "curriculum": "bad"}
        with pytest.raises(ValueError, match="unexpected type"):
            AgentSpec.from_dict(d)

    def test_invalid_rubric_type_raises(self):
        d = {"agent": {"id": "x"}, "rubric": 42}
        with pytest.raises(ValueError, match="unexpected type"):
            AgentSpec.from_dict(d)


# ---------------------------------------------------------------------------
# CurriculumScheduler integration
# ---------------------------------------------------------------------------

class TestToCurriculumScheduler:
    def test_default_scheduler_when_no_phases(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)
        scheduler = spec.to_curriculum_scheduler()
        # Default scheduler has "all" phase from step 0
        assert scheduler.current_phase_name(0) == "all"
        assert scheduler.current_phase_name(999999) == "all"

    def test_scheduler_phase_names(self):
        spec = AgentSpec.from_dict(FULL_SPEC)
        scheduler = spec.to_curriculum_scheduler()
        assert scheduler.current_phase_name(0) == "outcome_only"
        assert scheduler.current_phase_name(25000) == "full"
        assert scheduler.current_phase_name(100000) == "full"

    def test_scheduler_active_rewards_phase1(self):
        spec = AgentSpec.from_dict(FULL_SPEC)
        scheduler = spec.to_curriculum_scheduler()
        active = scheduler.get_active_rewards(0)
        assert "outcome" in active
        assert "position" in active
        assert "combat" not in active

    def test_scheduler_active_rewards_phase2_all(self):
        spec = AgentSpec.from_dict(FULL_SPEC)
        scheduler = spec.to_curriculum_scheduler()
        active = scheduler.get_active_rewards(50000)
        assert "all" in active

    def test_scheduler_is_active_outcome_always_true(self):
        """Outcome reward is always active regardless of phase."""
        spec = AgentSpec.from_dict(FULL_SPEC)
        scheduler = spec.to_curriculum_scheduler()
        # Even in phase 1 that only has "outcome" and "position", outcome is active
        assert scheduler.is_active(0, "outcome") is True


# ---------------------------------------------------------------------------
# CompositeRubric integration
# ---------------------------------------------------------------------------

class TestToRubric:
    def test_rubric_score(self):
        spec = AgentSpec.from_dict(FULL_SPEC)
        rubric = spec.to_rubric()
        # 100% win rate, 0 else → score = 0.40
        score = rubric.score({"win_rate": 1.0, "draw_rate": 0.0, "loss_rate": 0.0, "truncation_rate": 0.0})
        assert score == pytest.approx(0.40)

    def test_rubric_no_dimensions_raises(self):
        spec = AgentSpec.from_dict(MINIMAL_SPEC)  # no rubric section
        with pytest.raises(ValueError, match="no rubric dimensions"):
            spec.to_rubric()

    def test_rubric_weights_sum_sign(self):
        """Net score for perfect outcome should be positive."""
        spec = AgentSpec.from_dict(FULL_SPEC)
        rubric = spec.to_rubric()
        score = rubric.score({"win_rate": 1.0, "draw_rate": 0.0, "loss_rate": 0.0, "truncation_rate": 0.0})
        assert score > 0


# ---------------------------------------------------------------------------
# AgentSpec.from_toml with canonical TOML file
# ---------------------------------------------------------------------------

class TestFromToml:
    @pytest.fixture
    def toml_path(self) -> Path:
        """Path to the canonical kirk-v2-experimental.toml spec."""
        # Walk up from this test file to the sfb-arena package root
        here = Path(__file__).resolve()
        # tests/test_agents/ → tests/ → sfb-arena/
        package_root = here.parent.parent.parent
        return package_root / "agents" / "kirk-v2-experimental.toml"

    def test_from_toml_loads_without_error(self, toml_path: Path):
        assert toml_path.exists(), f"TOML spec not found at {toml_path}"
        spec = AgentSpec.from_toml(toml_path)
        assert spec.agent_id == "kirk-v2-experimental"

    def test_from_toml_component_count(self, toml_path: Path):
        spec = AgentSpec.from_toml(toml_path)
        assert len(spec.components) == 5

    def test_from_toml_rl_heads(self, toml_path: Path):
        spec = AgentSpec.from_toml(toml_path)
        heads = spec.rl_head_components()
        roles = {c.role for c in heads}
        assert roles == {"energy_allocation", "movement", "firing"}

    def test_from_toml_curriculum_phases(self, toml_path: Path):
        spec = AgentSpec.from_toml(toml_path)
        assert len(spec.curriculum_phases) == 5

    def test_from_toml_rubric_dimensions(self, toml_path: Path):
        spec = AgentSpec.from_toml(toml_path)
        assert len(spec.rubric_dimensions) == 4

    def test_from_toml_curriculum_scheduler(self, toml_path: Path):
        spec = AgentSpec.from_toml(toml_path)
        scheduler = spec.to_curriculum_scheduler()
        assert scheduler.current_phase_name(0) == "strategic_situation"
        assert scheduler.current_phase_name(25000) == "energy_allocation"
        assert scheduler.current_phase_name(100000) == "special_tactics"

    def test_from_toml_rubric_score(self, toml_path: Path):
        spec = AgentSpec.from_toml(toml_path)
        rubric = spec.to_rubric()
        score = rubric.score({"win_rate": 1.0, "draw_rate": 0.0, "loss_rate": 0.0, "truncation_rate": 0.0})
        assert score == pytest.approx(0.40)

    def test_from_toml_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            AgentSpec.from_toml("/nonexistent/path/does-not-exist.toml")

    def test_from_toml_llm_skill_component(self, toml_path: Path):
        spec = AgentSpec.from_toml(toml_path)
        comp = spec.get_component("strategy")
        assert comp is not None
        assert comp.type == "llm_skill"
        assert comp.skill == "tactical_review"

    def test_from_toml_rule_component(self, toml_path: Path):
        spec = AgentSpec.from_toml(toml_path)
        comp = spec.get_component("special_tactics")
        assert comp is not None
        assert comp.type == "rule"
        assert comp.rule == "disengagement_protocol"
