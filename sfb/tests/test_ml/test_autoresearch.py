"""Tests for the autoresearch LLM-guided experiment loop.

Tests the replay analyzer, LLM advisor journal, pipeline config,
and orchestrator components.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sfb.ml.autoresearch.config import AutoresearchConfig
from sfb.ml.autoresearch.llm_advisor import (
    ExperimentJournal,
    JournalEntry,
    LLMAdvisor,
)
from sfb.ml.autoresearch.pipeline import (
    PipelineConfig,
    find_latest_checkpoint,
)
from sfb.ml.autoresearch.replay_analyzer import (
    ReplayMetrics,
    analyze_all_replays,
    analyze_replay,
    summarize_metrics,
)
from sfb.ml.config import TrainingConfig

# ---- Replay Analyzer Tests ----


class TestReplayAnalyzer:
    """Test behavioral metric extraction from replay JSONL files."""

    def _write_replay(self, events: list[dict], path: Path) -> Path:
        """Write a list of event dicts as JSONL."""
        with open(path, "w") as f:
            for event in events:
                f.write(json.dumps(event) + "\n")
        return path

    def test_empty_replay(self, tmp_path):
        """Empty file produces default metrics."""
        path = tmp_path / "empty.jsonl"
        path.write_text("")
        m = analyze_replay(path)
        assert m.total_turns == 0
        assert m.total_eaf_submissions == 0

    def test_eaf_shield_tracking(self, tmp_path):
        """Track full vs partial shield activations."""
        events = [
            {"event_type": "eaf_submitted", "data": {
                "player_id": "fed",
                "allocations": {"ActivateShields": 2, "Movement": 5},
            }, "clock": {"turn": 1}},
            {"event_type": "eaf_submitted", "data": {
                "player_id": "fed",
                "allocations": {"ActivateShields": 1, "Movement": 3},
            }, "clock": {"turn": 2}},
            {"event_type": "eaf_submitted", "data": {
                "player_id": "fed",
                "allocations": {"Movement": 4},
            }, "clock": {"turn": 3}},
        ]
        path = self._write_replay(events, tmp_path / "test.jsonl")
        m = analyze_replay(path)

        assert m.total_eaf_submissions == 3
        assert m.shield_full_activations == 1
        assert m.shield_partial_activations == 1
        assert m.shield_none_activations == 1

    def test_hw_arming_detection(self, tmp_path):
        """Detect heavy weapon arming in EAF allocations."""
        events = [
            {"event_type": "eaf_submitted", "data": {
                "player_id": "fed",
                "allocations": {"HW_Photon1": 2, "ActivateShields": 2},
            }, "clock": {"turn": 1}},
            {"event_type": "eaf_submitted", "data": {
                "player_id": "fed",
                "allocations": {"ActivateShields": 2, "PhaserCap": 2},
            }, "clock": {"turn": 2}},
        ]
        path = self._write_replay(events, tmp_path / "test.jsonl")
        m = analyze_replay(path)

        assert m.hw_armed_count == 1
        assert m.hw_not_armed_count == 1

    def test_posture_distribution(self, tmp_path):
        """Track posture selection distribution."""
        events = [
            {"event_type": "eaf_submitted", "data": {
                "player_id": "fed",
                "allocations": {"ActivateShields": 2},
                "template_idx": 2,
            }, "clock": {"turn": 1}},
            {"event_type": "eaf_submitted", "data": {
                "player_id": "fed",
                "allocations": {"ActivateShields": 2},
                "template_idx": 2,
            }, "clock": {"turn": 2}},
            {"event_type": "eaf_submitted", "data": {
                "player_id": "fed",
                "allocations": {"ActivateShields": 2},
                "template_idx": 4,
            }, "clock": {"turn": 3}},
        ]
        path = self._write_replay(events, tmp_path / "test.jsonl")
        m = analyze_replay(path)

        assert m.posture_distribution == {2: 2, 4: 1}

    def test_ship_destroyed_tracking(self, tmp_path):
        """Track ship kills and own destruction."""
        events = [
            {"event_type": "ship_destroyed", "target_ship_id": "enemy_ship",
             "source_ship_id": "player_ship", "clock": {"turn": 5},
             "data": {}},
        ]
        self._write_replay(events, tmp_path / "test.jsonl")
        # Identify player ship via game_start
        events_with_start = [
            {"event_type": "game_start", "data": {
                "ships": {"player_ship": {"owner_id": "fed"}},
            }, "clock": {"turn": 0}},
        ] + events
        path2 = self._write_replay(events_with_start, tmp_path / "test2.jsonl")
        m = analyze_replay(path2)

        assert m.ship_kills == 1
        assert not m.own_ship_destroyed

    def test_analyze_all_replays_with_delete(self, tmp_path):
        """Analyze multiple replays and delete them after."""
        for i in range(3):
            events = [
                {"event_type": "eaf_submitted", "data": {
                    "player_id": "fed",
                    "allocations": {"ActivateShields": 2},
                }, "clock": {"turn": 1}},
            ]
            self._write_replay(events, tmp_path / f"game_{i}.jsonl")

        results = analyze_all_replays(tmp_path, delete_after=True)
        assert len(results) == 3
        # All files should be deleted
        assert len(list(tmp_path.glob("*.jsonl"))) == 0

    def test_analyze_all_replays_no_delete(self, tmp_path):
        """Analyze replays without deleting."""
        events = [{"event_type": "turn_start", "clock": {"turn": 1}, "data": {}}]
        self._write_replay(events, tmp_path / "game.jsonl")

        results = analyze_all_replays(tmp_path, delete_after=False)
        assert len(results) == 1
        assert (tmp_path / "game.jsonl").exists()

    def test_summarize_empty(self):
        """Summarize with no metrics returns zeroed summary."""
        summary = summarize_metrics([])
        assert summary["n_games"] == 0
        assert summary["win_rate"] == 0.0

    def test_summarize_metrics(self):
        """Summarize aggregates across multiple games."""
        metrics = [
            ReplayMetrics(
                total_turns=10, shield_full_activations=5,
                total_eaf_submissions=5, hw_armed_count=3, hw_not_armed_count=2,
                weapons_fired_count=8, ship_kills=1, total_damage_dealt=50.0,
                total_damage_taken=30.0, game_outcome="win",
                posture_distribution={2: 3, 1: 2},
            ),
            ReplayMetrics(
                total_turns=8, shield_full_activations=3, shield_partial_activations=1,
                total_eaf_submissions=4, hw_armed_count=1, hw_not_armed_count=3,
                weapons_fired_count=4, total_damage_dealt=20.0,
                total_damage_taken=40.0, game_outcome="loss",
                posture_distribution={2: 2, 4: 2},
            ),
        ]
        summary = summarize_metrics(metrics)

        assert summary["n_games"] == 2
        assert summary["n_wins"] == 1
        assert summary["n_losses"] == 1
        assert summary["win_rate"] == 50.0
        assert summary["shield_full_pct"] > 0
        assert summary["hw_arm_rate"] > 0
        assert summary["kill_rate"] == 50.0


# ---- Journal Tests ----


class TestExperimentJournal:
    """Test experiment journal persistence and formatting."""

    def test_journal_save_load_roundtrip(self, tmp_path):
        """Journal survives save/load roundtrip."""
        journal = ExperimentJournal()
        journal.add_entry(JournalEntry(
            iteration=1,
            experiment_name="test_lr",
            description="Test learning rate",
            config_changes={"learning_rate": 1e-4},
            training_metrics={"policy_loss": 0.05},
            behavioral_metrics={"shield_full_pct": 85.0},
            win_rate=0.25,
            status="keep",
            reasoning="Lower LR for stability",
        ))

        path = tmp_path / "journal.json"
        journal.save(path)

        loaded = ExperimentJournal.load(path)
        assert len(loaded.entries) == 1
        assert loaded.entries[0].experiment_name == "test_lr"
        assert loaded.entries[0].config_changes == {"learning_rate": 1e-4}

    def test_journal_prompt_context(self):
        """Journal formats as readable prompt context."""
        journal = ExperimentJournal()
        for i in range(3):
            journal.add_entry(JournalEntry(
                iteration=i + 1,
                experiment_name=f"exp_{i}",
                description=f"Experiment {i}",
                config_changes={"learning_rate": (i + 1) * 1e-4},
                training_metrics={"policy_loss": 0.1 - i * 0.02},
                behavioral_metrics={"shield_full_pct": 50 + i * 10},
                win_rate=10 + i * 5,
                status="keep" if i > 0 else "discard",
                reasoning=f"Reason {i}",
            ))

        text = journal.to_prompt_context()
        assert "exp_0" in text
        assert "exp_2" in text
        assert "KEPT" in text or "DISCARDED" in text

    def test_empty_journal_prompt(self):
        """Empty journal returns informative message."""
        journal = ExperimentJournal()
        text = journal.to_prompt_context()
        assert "no previous" in text.lower() or "No previous" in text


# ---- LLM Advisor Tests ----


class TestLLMAdvisor:
    """Test LLM advisor proposal parsing."""

    def test_parse_valid_json_response(self):
        """Parse a valid JSON response from the LLM."""
        advisor = LLMAdvisor.__new__(LLMAdvisor)
        advisor._model = "test"
        advisor.journal = ExperimentJournal()
        advisor._fallback_generator = MagicMock()

        response_text = json.dumps({
            "name": "increase_lr",
            "description": "Increase learning rate for faster convergence",
            "reasoning": "Policy loss is still high after 5 iterations",
            "config_changes": {"learning_rate": 1e-3},
        })

        base_config = TrainingConfig().to_dict()
        proposal = advisor._parse_response(response_text, base_config)

        assert proposal is not None
        assert proposal.name == "increase_lr"
        assert proposal.config.learning_rate == 1e-3

    def test_parse_json_in_markdown_fences(self):
        """Parse JSON wrapped in markdown code fences."""
        advisor = LLMAdvisor.__new__(LLMAdvisor)
        advisor._model = "test"
        advisor.journal = ExperimentJournal()
        advisor._fallback_generator = MagicMock()

        response_text = """Here's my analysis:

```json
{
    "name": "bigger_network",
    "description": "Try larger hidden sizes",
    "reasoning": "Current network may be too small",
    "config_changes": {"hidden_sizes": [256, 256]}
}
```
"""
        base_config = TrainingConfig().to_dict()
        proposal = advisor._parse_response(response_text, base_config)

        assert proposal is not None
        assert proposal.name == "bigger_network"

    def test_parse_invalid_json_raises(self):
        """Invalid JSON raises ValueError."""
        advisor = LLMAdvisor.__new__(LLMAdvisor)
        advisor._model = "test"
        advisor.journal = ExperimentJournal()

        with pytest.raises((ValueError, json.JSONDecodeError)):
            advisor._parse_response("not json at all", {})

    def test_token_usage_tracking(self):
        """Token usage method returns dict."""
        advisor = LLMAdvisor()
        usage = advisor.get_token_usage()
        assert isinstance(usage, dict)


# ---- Pipeline Config Tests ----


class TestPipelineConfig:
    """Test pipeline configuration."""

    def test_default_config(self):
        """Default pipeline config has sane values."""
        pc = PipelineConfig()
        assert pc.ppo_timesteps == 25_000  # Default optimized for speed; __main__ overrides to 50K
        assert pc.save_replays is False  # Default off for speed; __main__ enables
        assert pc.replay_interval == 1

    def test_find_latest_checkpoint_empty(self, tmp_path):
        """No checkpoints returns None."""
        assert find_latest_checkpoint(str(tmp_path)) is None

    def test_find_latest_checkpoint(self, tmp_path):
        """Finds most recent .pt file."""
        import time
        (tmp_path / "old.pt").write_bytes(b"old")
        time.sleep(0.01)
        (tmp_path / "new.pt").write_bytes(b"new")

        result = find_latest_checkpoint(str(tmp_path))
        assert result is not None
        assert "new.pt" in result


# ---- Autoresearch Config Tests ----


class TestAutoresearchConfig:
    """Test autoresearch configuration."""

    def test_default_config(self):
        """Default config has expected values."""
        config = AutoresearchConfig()
        assert config.time_budget_minutes == 60
        assert config.max_iterations == 50
        assert config.use_llm_advisor is True
        assert config.ppo_timesteps_per_iteration == 50_000

    def test_config_roundtrip(self):
        """Config serialization roundtrip."""
        config = AutoresearchConfig(
            time_budget_minutes=480,
            max_iterations=100,
            use_llm_advisor=True,
            ppo_timesteps_per_iteration=100_000,
        )
        d = config.to_dict()
        restored = AutoresearchConfig.from_dict(d)
        assert restored.time_budget_minutes == 480
        assert restored.max_iterations == 100
        assert restored.ppo_timesteps_per_iteration == 100_000

    def test_cli_parse(self):
        """CLI argument parsing works."""
        from sfb.ml.autoresearch.__main__ import parse_args

        args = parse_args(["run", "--time-budget", "120", "--max-iterations", "30", "--no-llm"])
        assert args.command == "run"
        assert args.time_budget == 120
        assert args.max_iterations == 30
        assert args.no_llm is True
