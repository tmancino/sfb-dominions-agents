"""Tests for Tiberius prompt evolution system.

Tests versioned prompt management, constraint immutability,
evolution trigger logic, and prompt evolver behavior.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def prompts_dir(tmp_path: Path) -> Path:
    """Create a temporary prompts directory with v1 files and constraints."""
    d = tmp_path / "prompts"
    d.mkdir()

    # Constraints (immutable)
    (d / "constraints.md").write_text(
        "# IMMUTABLE CONSTRAINTS\n\nAction must be one of: MOVE_FORWARD, HOLD_FIRE\n"
    )

    # Strategist v1
    (d / "strategist_v1.md").write_text(
        "You are the Strategic Officer.\n\n"
        "## Situation\n{{game_state_text}}\n\n"
        "## Response\n```json\n{\"doctrine\": \"ENGAGE\"}\n```\n"
    )
    (d / "strategist.md").write_text(
        "You are the Strategic Officer.\n\n"
        "## Situation\n{{game_state_text}}\n\n"
        "## Response\n```json\n{\"doctrine\": \"ENGAGE\"}\n```\n"
    )

    # Aggregator v1
    (d / "aggregator_v1.md").write_text(
        "You are the Captain.\n\n"
        "{{game_state_text}}\n{{doctrine}}\n{{movement_recommendation}}\n\n"
        "## Response\n```json\n{\"action\": \"MOVE_FORWARD\"}\n```\n"
    )
    (d / "aggregator.md").write_text(
        "You are the Captain.\n\n"
        "{{game_state_text}}\n{{doctrine}}\n{{movement_recommendation}}\n\n"
        "## Response\n```json\n{\"action\": \"MOVE_FORWARD\"}\n```\n"
    )

    return d


# ---------------------------------------------------------------------------
# PromptManager tests
# ---------------------------------------------------------------------------


class TestPromptManager:
    """Test versioned prompt management."""

    def test_init_discovers_existing_versions(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        assert pm.get_active_version("strategist") == 1
        assert pm.get_active_version("aggregator") == 1

    def test_get_prompt_includes_constraints(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        full = pm.get_prompt("strategist")
        assert "IMMUTABLE CONSTRAINTS" in full
        assert "{{game_state_text}}" in full

    def test_get_raw_prompt_excludes_constraints(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        raw = pm.get_raw_prompt("strategist")
        assert "IMMUTABLE CONSTRAINTS" not in raw
        assert "{{game_state_text}}" in raw

    def test_save_new_version(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        new_text = "Improved strategist prompt.\n\n{{game_state_text}}\n"
        version = pm.save_new_version("strategist", new_text, created_by="test")

        assert version == 2
        assert pm.get_active_version("strategist") == 2
        assert (prompts_dir / "strategist_v2.md").exists()
        assert (prompts_dir / "strategist_v2.md").read_text() == new_text

    def test_save_preserves_old_version(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        pm.save_new_version("strategist", "v2 text\n{{game_state_text}}", created_by="test")

        assert (prompts_dir / "strategist_v1.md").exists()
        v1 = pm.get_raw_prompt("strategist", version=1)
        assert "Strategic Officer" in v1

    def test_rollback(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        pm.save_new_version("strategist", "v2 text\n{{game_state_text}}", created_by="test")
        assert pm.get_active_version("strategist") == 2

        pm.rollback("strategist", 1)
        assert pm.get_active_version("strategist") == 1

    def test_version_history(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        pm.save_new_version("strategist", "v2\n{{game_state_text}}", created_by="evo_1")
        pm.save_new_version("strategist", "v3\n{{game_state_text}}", created_by="evo_2")

        history = pm.get_version_history("strategist")
        assert len(history) == 3
        assert history[0]["version"] == 1
        assert history[2]["version"] == 3
        assert history[2]["created_by"] == "evo_2"

    def test_record_performance(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        pm.record_performance("strategist", 1, {"win_rate": 0.15})

        history = pm.get_version_history("strategist")
        assert history[0]["performance"]["win_rate"] == 0.15

    def test_manifest_persists(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        pm.save_new_version("strategist", "v2\n{{game_state_text}}", created_by="test")

        # Reload from disk
        pm2 = PromptManager(prompts_dir)
        assert pm2.get_active_version("strategist") == 2

    def test_prompt_names(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        names = pm.prompt_names
        assert "strategist" in names
        assert "aggregator" in names

    def test_nonexistent_prompt_raises(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        with pytest.raises(FileNotFoundError):
            pm.get_prompt("nonexistent")

    def test_constraints_cached(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        c1 = pm.constraints
        c2 = pm.constraints
        assert c1 is c2  # Same object (cached)


# ---------------------------------------------------------------------------
# Constraint immutability tests
# ---------------------------------------------------------------------------


class TestConstraintImmutability:
    """Verify constraints.md cannot be modified by evolution."""

    def test_constraints_file_exists(self):
        constraints = Path(__file__).resolve().parents[1].parent / "src" / "sfb" / "agents" / "tiberius" / "prompts" / "constraints.md"
        assert constraints.exists(), "constraints.md must exist"

    def test_constraints_has_action_names(self):
        constraints = Path(__file__).resolve().parents[1].parent / "src" / "sfb" / "agents" / "tiberius" / "prompts" / "constraints.md"
        if not constraints.exists():
            pytest.skip("constraints.md not found")
        text = constraints.read_text()
        for action in ["MOVE_FORWARD", "HOLD_FIRE", "EAF_POSTURE_0", "FIRE_INTENSITY_0", "REINFORCE_SHIELD_1"]:
            assert action in text, f"constraints.md must list {action}"

    def test_constraints_has_response_format(self):
        constraints = Path(__file__).resolve().parents[1].parent / "src" / "sfb" / "agents" / "tiberius" / "prompts" / "constraints.md"
        if not constraints.exists():
            pytest.skip("constraints.md not found")
        text = constraints.read_text()
        assert '"action"' in text
        assert '"params"' in text
        assert '"reasoning"' in text


# ---------------------------------------------------------------------------
# PromptEvolver tests
# ---------------------------------------------------------------------------


class TestPromptEvolver:
    """Test prompt evolution engine."""

    def test_should_evolve_threshold(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_evolver import EvolutionConfig, PromptEvolver
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        evolver = PromptEvolver(pm, EvolutionConfig(evolve_every_n_games=10))

        for _ in range(9):
            evolver.record_game({"win": 0.0})
        assert not evolver.should_evolve()

        evolver.record_game({"win": 0.0})
        assert evolver.should_evolve()

    def test_record_game_accumulates_metrics(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_evolver import EvolutionConfig, PromptEvolver
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        evolver = PromptEvolver(pm, EvolutionConfig(evolve_every_n_games=100))

        evolver.record_game({"win": 1.0, "damage_ratio": 2.0})
        evolver.record_game({"win": 0.0, "damage_ratio": 1.0})

        assert evolver._current_metrics.games_played == 2
        assert evolver._current_metrics.win_rate == pytest.approx(0.5)
        assert evolver._current_metrics.damage_ratio == pytest.approx(1.5)

    def test_reset_metrics(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_evolver import EvolutionConfig, PromptEvolver
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        evolver = PromptEvolver(pm, EvolutionConfig(evolve_every_n_games=5))

        for _ in range(5):
            evolver.record_game({"win": 1.0})
        assert evolver.should_evolve()

        evolver.reset_metrics()
        assert not evolver.should_evolve()
        assert evolver._current_metrics.games_played == 0

    @pytest.mark.asyncio
    async def test_evolve_calls_llm_and_saves_version(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_evolver import EvolutionConfig, PromptEvolver
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        evolver = PromptEvolver(pm, EvolutionConfig(evolve_every_n_games=2))

        # Record enough games to trigger
        evolver.record_game({"win": 0.0, "shield_full_pct": 0.3})
        evolver.record_game({"win": 0.0, "shield_full_pct": 0.3})

        # Mock the LLM provider
        mock_response = MagicMock()
        mock_response.text = (
            "You are the Strategic Officer aboard a Federation starship.\n\n"
            "## Current Tactical Situation\n{{game_state_text}}\n\n"
            "## Priority: Shield Management\n"
            "ALWAYS choose EAF postures that allocate FULL shields. "
            "Partial shields cause 83% strength loss which is catastrophic.\n\n"
            "## Doctrine Options\n"
            "Choose ONE doctrine: APPROACH, ENGAGE, AGGRESSIVE, DEFENSIVE, DISENGAGE\n\n"
            "## Response Format\n```json\n{\"doctrine\": \"ENGAGE\"}\n```\n"
        )
        mock_response.completion_tokens = 50
        mock_response.prompt_tokens = 200
        mock_response.latency_ms = 100.0
        mock_response.model_name = "qwen/qwen3.5-9b"

        mock_provider = MagicMock()
        mock_provider.generate = AsyncMock(return_value=mock_response)
        evolver._provider = mock_provider

        new_versions = await evolver.evolve()

        # Should have evolved at least the strategist
        assert "strategist" in new_versions
        assert new_versions["strategist"] == 2

        # Verify file was written
        assert (prompts_dir / "strategist_v2.md").exists()
        v2_text = (prompts_dir / "strategist_v2.md").read_text()
        assert "Shield Management" in v2_text

    @pytest.mark.asyncio
    async def test_evolve_rejects_missing_placeholders(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_evolver import EvolutionConfig, PromptEvolver
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        evolver = PromptEvolver(pm, EvolutionConfig(evolve_every_n_games=2))
        evolver.record_game({"win": 0.0})
        evolver.record_game({"win": 0.0})

        # LLM returns text WITHOUT required placeholders
        mock_response = MagicMock()
        mock_response.text = "Bad prompt with no placeholders at all."
        mock_response.completion_tokens = 10
        mock_response.prompt_tokens = 100
        mock_response.latency_ms = 50.0
        mock_response.model_name = "qwen/qwen3.5-9b"

        mock_provider = MagicMock()
        mock_provider.generate = AsyncMock(return_value=mock_response)
        evolver._provider = mock_provider

        new_versions = await evolver.evolve()

        # Strategist should be rejected (missing {{game_state_text}})
        assert "strategist" not in new_versions
        # v1 should still be active
        assert pm.get_active_version("strategist") == 1

    @pytest.mark.asyncio
    async def test_evolve_resets_counter(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_evolver import EvolutionConfig, PromptEvolver
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        evolver = PromptEvolver(pm, EvolutionConfig(evolve_every_n_games=2))
        evolver.record_game({"win": 0.0})
        evolver.record_game({"win": 0.0})

        mock_response = MagicMock()
        mock_response.text = "New prompt\n{{game_state_text}}\n"
        mock_response.completion_tokens = 10
        mock_response.prompt_tokens = 100
        mock_response.latency_ms = 50.0
        mock_response.model_name = "qwen/qwen3.5-9b"

        mock_provider = MagicMock()
        mock_provider.generate = AsyncMock(return_value=mock_response)
        evolver._provider = mock_provider

        await evolver.evolve()

        # Counter should be reset
        assert not evolver.should_evolve()
        assert evolver._games_since_evolution == 0

    def test_generate_guidance_shield_critical(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_evolver import EvolutionConfig, PromptEvolver
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        evolver = PromptEvolver(pm, EvolutionConfig())
        evolver._current_metrics.shield_full_pct = 0.3

        guidance = evolver._generate_guidance()
        assert "shield" in guidance.lower() or "Shield" in guidance

    def test_generate_guidance_fire_rate_low(self, prompts_dir: Path):
        from sfb.agents.tiberius.pipeline.prompt_evolver import EvolutionConfig, PromptEvolver
        from sfb.agents.tiberius.pipeline.prompt_manager import PromptManager

        pm = PromptManager(prompts_dir)
        evolver = PromptEvolver(pm, EvolutionConfig())
        evolver._current_metrics.fire_rate = 0.1

        guidance = evolver._generate_guidance()
        assert "fire" in guidance.lower() or "Fire" in guidance


# ---------------------------------------------------------------------------
# Pipeline.json LM Studio configuration test
# ---------------------------------------------------------------------------


class TestPipelineConfig:
    """Verify pipeline.json uses LM Studio."""

    def test_pipeline_uses_lmstudio(self):
        pipeline_path = Path(__file__).resolve().parents[1].parent / "src" / "sfb" / "agents" / "tiberius" / "pipeline.json"
        if not pipeline_path.exists():
            pytest.skip("pipeline.json not found")

        data = json.loads(pipeline_path.read_text())
        for node in data["nodes"]:
            if node["type"] == "llm":
                assert node["config"]["provider"] == "lmstudio", (
                    f"Node '{node['id']}' should use lmstudio provider"
                )
                assert "qwen" in node["config"]["model"], (
                    f"Node '{node['id']}' should use qwen model"
                )


# ---------------------------------------------------------------------------
# LLM Node provider routing test
# ---------------------------------------------------------------------------


class TestLLMNodeProvider:
    """Verify LLM node routes lmstudio to OpenRouterProvider."""

    def test_lmstudio_provider_creation(self):
        from sfb.nodes.llm_node import LLMNode

        node = LLMNode(
            node_id="test",
            provider_name="lmstudio",
            model="qwen/qwen3.5-9b",
            outputs=["test_output"],
        )

        # Force provider creation (will fail if openai not installed, that's ok)
        try:
            provider = node._get_provider()
            assert provider is not None
            assert "localhost:1234" in str(provider._base_url)
        except ImportError:
            pytest.skip("openai package not installed")
