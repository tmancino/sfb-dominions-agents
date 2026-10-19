"""Tests for the Prometheus agent: spec, ONNX export, composite fallback, evaluator.

Test classes:
- TestPrometheusSpec            — pure TOML/spec parsing, no torch, no game engine
- TestPrometheusOnnxExport      — requires torch; skipped if unavailable
- TestCompositeAgentNoOnnx      — CompositeAgent fallback path with no real ONNX files
- TestPrometheusEvaluator       — full game engine; marked @pytest.mark.slow

Observation vector constants used here match the canonical sfb-arena values:
  obs_dim = 187  (_OBS_DIM_1V1, see sfb.api.pettingzoo_env — 182 base + 2 force-re-engage + 3 COA evaluator slots)
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _sfb_arena_root() -> Path:
    """Return sfb-arena package root (parent of tests/)."""
    return Path(__file__).resolve().parent.parent.parent


def _spec_path() -> Path:
    return _sfb_arena_root() / "agents" / "prometheus-v1.toml"


# ---------------------------------------------------------------------------
# TestPrometheusSpec — no torch, no game engine
# ---------------------------------------------------------------------------


class TestPrometheusSpec:
    """Parse prometheus-v1.toml and verify its structure via AgentSpec."""

    def test_spec_loads(self):
        """AgentSpec.from_toml should load without error and return correct id."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        assert spec.agent_id == "prometheus-v1"

    def test_spec_has_4_components(self):
        """Spec declares exactly 4 components (all rl_head)."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        assert len(spec.components) == 4

    def test_spec_all_components_are_rl_heads(self):
        """Every component in prometheus-v1 must have type='rl_head'."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        for comp in spec.components:
            assert comp.type == "rl_head", (
                f"Component role='{comp.role}' has unexpected type '{comp.type}'"
            )

    def test_spec_component_roles(self):
        """The four expected roles are declared."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        roles = {c.role for c in spec.components}
        assert roles == {"energy_allocation", "movement", "firing", "aux"}

    def test_curriculum_5_phases(self):
        """Curriculum scheduler has exactly 5 phases."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        scheduler = spec.to_curriculum_scheduler()
        # Verify 5 phases by checking that all expected phase names appear
        phase_names = [
            scheduler.current_phase_name(0),
            scheduler.current_phase_name(15000),
            scheduler.current_phase_name(40000),
            scheduler.current_phase_name(75000),
            scheduler.current_phase_name(120000),
        ]
        assert len(set(phase_names)) == 5

    def test_rubric_4_dimensions(self):
        """Rubric has exactly 4 dimensions."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        rubric = spec.to_rubric()
        assert len(rubric.dimension_names()) == 4

    def test_rubric_win_dominates(self):
        """Perfect win record should yield a positive rubric score."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        rubric = spec.to_rubric()
        score = rubric.score({
            "win_rate": 1.0,
            "loss_rate": 0.0,
            "draw_rate": 0.0,
            "truncation_rate": 0.0,
        })
        assert score > 0, f"Expected positive score, got {score}"

    def test_rubric_all_losses(self):
        """All-loss record should yield a negative rubric score."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        rubric = spec.to_rubric()
        score = rubric.score({
            "win_rate": 0.0,
            "loss_rate": 1.0,
            "draw_rate": 0.0,
            "truncation_rate": 0.0,
        })
        assert score < 0, f"Expected negative score for all-loss, got {score}"

    def test_curriculum_phase_transitions(self):
        """Phase names at key step boundaries match the spec."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        scheduler = spec.to_curriculum_scheduler()

        # Map (step, expected_phase_name) per prometheus-v1.toml
        expected = [
            (0,      "outcome_only"),
            (15000,  "positioning"),
            (40000,  "energy_management"),
            (75000,  "combat"),
            (120000, "full"),
        ]
        for step, phase_name in expected:
            actual = scheduler.current_phase_name(step)
            assert actual == phase_name, (
                f"At step {step}: expected phase '{phase_name}', got '{actual}'"
            )

    def test_curriculum_outcome_always_active(self):
        """'outcome' reward category is active in every phase."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        scheduler = spec.to_curriculum_scheduler()

        # CurriculumScheduler.is_active() treats "outcome" as always-active
        probe_steps = [0, 15000, 40000, 75000, 120000, 200000]
        for step in probe_steps:
            assert scheduler.is_active(step, "outcome"), (
                f"'outcome' should be active at step {step}, but is not"
            )

    def test_curriculum_combat_not_active_in_phase1(self):
        """'combat' reward should NOT be active in the first phase (outcome_only)."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        scheduler = spec.to_curriculum_scheduler()
        active = scheduler.get_active_rewards(0)
        assert "combat" not in active, (
            f"'combat' should not be active at step 0; active set: {active}"
        )

    def test_rubric_metric_names(self):
        """Rubric dimensions cover the four expected metric names."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        rubric = spec.to_rubric()
        names = set(rubric.dimension_names())
        assert names == {"win_rate", "loss_rate", "draw_rate", "truncation_rate"}

    def test_rubric_win_rate_weight_is_largest_positive(self):
        """win_rate weight should be positive and larger than any penalty magnitude."""
        from sfb.agents.composite.spec import AgentSpec

        spec = AgentSpec.from_toml(_spec_path())
        # win_rate weight = 0.50; penalties sum to 0.50
        # Score(win=1) = 0.50 > max individual penalty (0.30)
        rubric = spec.to_rubric()
        score_all_win = rubric.score({"win_rate": 1.0, "loss_rate": 0.0, "draw_rate": 0.0, "truncation_rate": 0.0})
        score_all_loss = rubric.score({"win_rate": 0.0, "loss_rate": 1.0, "draw_rate": 0.0, "truncation_rate": 0.0})
        assert score_all_win > abs(score_all_loss), (
            f"win_rate signal ({score_all_win}) should dominate max penalty ({score_all_loss})"
        )


# ---------------------------------------------------------------------------
# TestPrometheusOnnxExport — requires torch
# ---------------------------------------------------------------------------


class TestPrometheusOnnxExport:
    """Export TiberiusPolicyAdapter heads to ONNX and verify the artifacts."""

    @pytest.fixture
    def policy(self):
        """Build a fresh TiberiusPolicyAdapter with standard Prometheus dimensions."""
        pytest.importorskip("torch")
        from sfb.agents.tiberius.policy import TiberiusPolicyAdapter
        from sfb.ml.base_config import _RL_ACTION_COUNT, BaseTrainingConfig
        return TiberiusPolicyAdapter(
            obs_dim=BaseTrainingConfig().obs_dim,
            n_actions=_RL_ACTION_COUNT,
        )

    def test_export_all_heads_to_tmpdir(self, tmp_path, policy):
        """export_all_heads() produces 4 .onnx files in the output dir."""
        pytest.importorskip("torch")
        from sfb.ml.onnx_export import export_all_heads

        exported = export_all_heads(
            policy=policy,
            obs_dim=policy.obs_dim,
            output_dir=tmp_path,
            experiment_name="prometheus_test",
        )

        assert len(exported) == 4, (
            f"Expected 4 exported heads, got {len(exported)}: {list(exported.keys())}"
        )
        for head_name, onnx_path in exported.items():
            assert onnx_path.exists(), f"ONNX file for head '{head_name}' not found: {onnx_path}"
            assert onnx_path.suffix == ".onnx", f"Expected .onnx suffix for '{head_name}'"

    def test_export_creates_expected_head_names(self, tmp_path, policy):
        """The exported heads are named 'movement', 'eaf', 'fire', 'aux'."""
        pytest.importorskip("torch")
        from sfb.ml.onnx_export import export_all_heads

        exported = export_all_heads(
            policy=policy,
            obs_dim=policy.obs_dim,
            output_dir=tmp_path,
            experiment_name="prometheus_test",
        )

        assert set(exported.keys()) == {"movement", "eaf", "fire", "aux"}

    def test_onnx_inference_runs(self, tmp_path, policy):
        """load_onnx_head + run_onnx_inference should return a valid action index."""
        pytest.importorskip("torch")
        pytest.importorskip("onnxruntime")
        import numpy as np
        from sfb.ml.onnx_export import export_all_heads, load_onnx_head, run_onnx_inference

        exported = export_all_heads(
            policy=policy,
            obs_dim=policy.obs_dim,
            output_dir=tmp_path,
            experiment_name="prometheus_test",
        )

        # Test each exported head
        for head_name, onnx_path in exported.items():
            session = load_onnx_head(onnx_path)
            assert session is not None, f"Failed to load ONNX session for head '{head_name}'"

            # Read each head's actual action count from the policy (don't hardcode)
            n_actions = policy.heads[head_name].n_actions
            obs = np.zeros((1, policy.obs_dim), dtype=np.float32)
            mask = np.ones((1, n_actions), dtype=bool)

            logits, action_idx = run_onnx_inference(session, obs, mask)

            assert logits.shape == (1, n_actions), (
                f"Head '{head_name}': expected logits shape (1, {n_actions}), got {logits.shape}"
            )
            assert 0 <= action_idx < n_actions, (
                f"Head '{head_name}': action_idx {action_idx} out of range [0, {n_actions})"
            )

    def test_onnx_inference_respects_mask(self, tmp_path, policy):
        """When only action 0 is legal, run_onnx_inference always returns 0."""
        pytest.importorskip("torch")
        pytest.importorskip("onnxruntime")
        import numpy as np
        from sfb.ml.onnx_export import export_all_heads, load_onnx_head, run_onnx_inference

        exported = export_all_heads(
            policy=policy,
            obs_dim=policy.obs_dim,
            output_dir=tmp_path,
            experiment_name="prometheus_test",
        )

        # Use the movement head, restrict to only action 0
        n_movement = policy.heads["movement"].n_actions
        session = load_onnx_head(exported["movement"])
        obs = np.random.randn(1, policy.obs_dim).astype(np.float32)
        mask = np.zeros((1, n_movement), dtype=bool)
        mask[0, 0] = True  # Only action 0 legal

        _logits, action_idx = run_onnx_inference(session, obs, mask)
        assert action_idx == 0, f"Expected action 0 (only legal), got {action_idx}"


# ---------------------------------------------------------------------------
# TestCompositeAgentNoOnnx — no real ONNX files; tests random fallback
# ---------------------------------------------------------------------------


def _make_minimal_obs():
    """Construct a minimal Observation with one legal action."""
    from sfb.protocol.game_protocol import (
        ActionType,
        GameClock,
        GameStateSnapshot,
        HexMapSnapshot,
        Observation,
        ScenarioSnapshot,
    )

    return Observation(
        player_id="player_1",
        visible_state=GameStateSnapshot(
            clock=GameClock(turn=1),
            ships={},
            hex_map=HexMapSnapshot(width=40, height=30),
            scenario=ScenarioSnapshot(scenario_id="1", name="Test"),
        ),
        legal_actions=[ActionType.MOVE_FORWARD],
    )


class TestCompositeAgentNoOnnx:
    """CompositeAgent tests that work without any ONNX files (random fallback path)."""

    # Uses nonexistent model IDs so registry lookup returns None, exercising the
    # zero-heads / random-fallback code path regardless of what's trained on disk.
    _SPEC_DICT: dict[str, Any] = {
        "agent": {
            "id": "prometheus-v1",
            "components": [
                {"role": "energy_allocation", "type": "rl_head", "model": "te-kirk-prometheus-eaf-v999-test-only"},
                {"role": "movement", "type": "rl_head", "model": "te-kirk-prometheus-movement-v999-test-only"},
                {"role": "firing", "type": "rl_head", "model": "te-kirk-prometheus-fire-v999-test-only"},
                {"role": "aux", "type": "rl_head", "model": "te-kirk-prometheus-aux-v999-test-only"},
            ],
        },
    }

    def test_composite_agent_from_spec_dict_no_heads(self):
        """CompositeAgent.from_spec_dict() should load without error even with no ONNX artifacts.

        Uses -v999-test-only model IDs that have no registry TOML, so
        ComponentSpec.onnx_path is None for every component. The agent should
        initialise cleanly and report 0 loaded heads.
        """
        from sfb.agents.composite.agent import CompositeAgent

        agent = CompositeAgent.from_spec_dict(self._SPEC_DICT, player_id="player_1")

        assert agent is not None
        assert len(agent.loaded_heads()) == 0, (
            f"Expected 0 loaded ONNX heads; got: {agent.loaded_heads()}"
        )

    def test_composite_agent_get_metrics(self):
        """get_metrics() should include composite-specific keys."""
        from sfb.agents.composite.agent import CompositeAgent

        agent = CompositeAgent.from_spec_dict(self._SPEC_DICT, player_id="player_1")
        metrics = agent.get_metrics()

        assert "composite_agent_id" in metrics
        assert metrics["composite_agent_id"] == "prometheus-v1"
        assert "loaded_head_count" in metrics
        assert metrics["loaded_head_count"] == 0

    def test_composite_agent_decide_random_fallback(self):
        """decide() should return a PlayerAction via random fallback when no ONNX heads loaded."""
        from sfb.agents.composite.agent import CompositeAgent
        from sfb.protocol.game_protocol import PlayerAction

        agent = CompositeAgent.from_spec_dict(self._SPEC_DICT, player_id="player_1")
        obs = _make_minimal_obs()

        # decide() is a coroutine — run it synchronously
        result = asyncio.run(agent.decide(obs))

        assert isinstance(result, PlayerAction), (
            f"Expected PlayerAction, got {type(result)}"
        )
        assert result.player_id == "player_1"

    def test_composite_agent_decide_returns_legal_action(self):
        """The action returned by decide() must be in the observation's legal_actions."""
        from sfb.agents.composite.agent import CompositeAgent

        agent = CompositeAgent.from_spec_dict(self._SPEC_DICT, player_id="player_1")
        obs = _make_minimal_obs()

        result = asyncio.run(agent.decide(obs))
        assert result.action_type in obs.legal_actions, (
            f"Returned action '{result.action_type}' not in legal_actions: {obs.legal_actions}"
        )

    def test_composite_agent_from_toml_loads(self):
        """CompositeAgent.from_spec() loads prometheus-v1.toml without error."""
        from sfb.agents.composite.agent import CompositeAgent

        agent = CompositeAgent.from_spec(_spec_path(), player_id="player_1")
        assert agent is not None
        assert agent.get_agent_type() == "composite:prometheus-v1"

    def test_composite_agent_no_onnx_stub_count(self):
        """With no ONNX paths, _stub_components should be empty (all are rl_head, not stubs)."""
        from sfb.agents.composite.agent import CompositeAgent

        agent = CompositeAgent.from_spec_dict(self._SPEC_DICT, player_id="player_1")
        metrics = agent.get_metrics()
        # All 4 components are rl_head type; llm_skill / rule components go to stubs
        assert metrics["stub_count"] == 0


# ---------------------------------------------------------------------------
# TestPrometheusEvaluator — full game engine (marked slow)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestPrometheusEvaluator:
    """Full game engine tests for PrometheusEvaluator + rubric scoring.

    These require the game engine to be importable and able to run in-process
    (no external server needed — Evaluator uses Game directly).
    """

    def test_evaluator_vs_random_3_games(self):
        """PrometheusEvaluator.evaluate() with 3 games returns a complete result dict."""
        from sfb.agents.composite.agent import CompositeAgent
        from sfb.agents.prometheus.eval import PrometheusEvaluator

        _SPEC_DICT: dict[str, Any] = {
            "agent": {
                "id": "prometheus-v1",
                "components": [
                    {"role": "energy_allocation", "type": "rl_head", "model": "te-kirk-prometheus-eaf-v1"},
                    {"role": "movement", "type": "rl_head", "model": "te-kirk-prometheus-movement-v1"},
                    {"role": "firing", "type": "rl_head", "model": "te-kirk-prometheus-fire-v1"},
                    {"role": "aux", "type": "rl_head", "model": "te-kirk-prometheus-aux-v1"},
                ],
            },
        }

        agent = CompositeAgent.from_spec_dict(_SPEC_DICT, player_id="player_1")
        evaluator = PrometheusEvaluator(scenario="1", max_turns=10, n_games=3, seed=123)

        result = evaluator.evaluate(agent, opponent_type="random")

        required_keys = {
            "win_rate",
            "draw_rate",
            "loss_rate",
            "truncation_rate",
            "avg_game_length",
            "n_games",
        }
        assert required_keys.issubset(result.keys()), (
            f"EvalResult missing keys: {required_keys - set(result.keys())}"
        )
        assert result["n_games"] == 3

    def test_evaluator_rates_sum_to_one(self):
        """win_rate + draw_rate + loss_rate + truncation_rate should sum to ~1.0."""
        from sfb.agents.composite.agent import CompositeAgent
        from sfb.agents.prometheus.eval import PrometheusEvaluator

        _SPEC_DICT: dict[str, Any] = {
            "agent": {
                "id": "prometheus-v1",
                "components": [],
            },
        }

        agent = CompositeAgent.from_spec_dict(_SPEC_DICT, player_id="player_1")
        evaluator = PrometheusEvaluator(scenario="1", max_turns=10, n_games=3, seed=999)
        result = evaluator.evaluate(agent, opponent_type="random")

        total = (
            result["win_rate"]
            + result["draw_rate"]
            + result["loss_rate"]
            + result["truncation_rate"]
        )
        assert abs(total - 1.0) < 1e-6, f"Rates sum to {total}, expected 1.0"

    def test_rubric_scores_eval_result(self):
        """CompositeRubric from prometheus-v1.toml can score an EvalResult dict."""
        from sfb.agents.composite.agent import CompositeAgent
        from sfb.agents.composite.spec import AgentSpec
        from sfb.agents.prometheus.eval import PrometheusEvaluator

        _SPEC_DICT: dict[str, Any] = {
            "agent": {
                "id": "prometheus-v1",
                "components": [],
            },
        }

        spec = AgentSpec.from_toml(_spec_path())
        rubric = spec.to_rubric()

        agent = CompositeAgent.from_spec_dict(_SPEC_DICT, player_id="player_1")
        evaluator = PrometheusEvaluator(scenario="1", max_turns=10, n_games=3, seed=456)
        result = evaluator.evaluate(agent, opponent_type="random")

        score = rubric.score(result)
        # Score is a finite float; exact sign depends on game outcomes
        assert isinstance(score, float)
        assert -10.0 < score < 10.0, f"Rubric score out of expected range: {score}"
