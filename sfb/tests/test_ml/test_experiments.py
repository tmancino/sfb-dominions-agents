"""Tests for prompt experiment tracking system."""
import json

import pytest
from sfb.ml.experiments.config import (
    GameResult,
    PromptExperimentConfig,
)
from sfb.ml.experiments.tracker import (
    PromptExperimentTracker,
    _cohens_h,
    _wilson_ci,
)


class TestPromptExperimentConfig:
    def test_auto_generates_id(self):
        config = PromptExperimentConfig(name="test")
        assert config.experiment_id.startswith("exp_")

    def test_auto_generates_timestamp(self):
        config = PromptExperimentConfig(name="test")
        assert config.created_at != ""

    def test_explicit_id_preserved(self):
        config = PromptExperimentConfig(experiment_id="my_exp", name="test")
        assert config.experiment_id == "my_exp"

    def test_to_dict_roundtrip(self):
        config = PromptExperimentConfig(
            experiment_id="test_exp",
            name="Test Experiment",
            doctrine_variant="viper_v2",
            bridge_report_variant="tactical",
        )
        d = config.to_dict()
        config2 = PromptExperimentConfig.from_dict(d)
        assert config2.experiment_id == "test_exp"
        assert config2.doctrine_variant == "viper_v2"

    def test_defaults(self):
        config = PromptExperimentConfig()
        assert config.doctrine_variant == "viper_v1"
        assert config.bridge_report_variant == "default"
        assert config.skill_bundle == "tactical"
        assert config.n_games == 50


class TestGameResult:
    def test_to_dict(self):
        result = GameResult(game_id="g1", winner="own", damage_dealt=50.0)
        d = result.to_dict()
        assert d["game_id"] == "g1"
        assert d["winner"] == "own"


class TestPromptExperimentTracker:
    def test_register_experiment(self, tmp_path):
        tracker = PromptExperimentTracker(base_dir=str(tmp_path))
        config = PromptExperimentConfig(name="test_exp")
        exp_id = tracker.register_experiment(config)

        assert (tmp_path / exp_id / "config.json").exists()

    def test_record_game(self, tmp_path):
        tracker = PromptExperimentTracker(base_dir=str(tmp_path))
        config = PromptExperimentConfig(experiment_id="exp1", name="test")
        tracker.register_experiment(config)

        result = GameResult(game_id="g1", winner="own", damage_dealt=50.0)
        tracker.record_game("exp1", result)

        results_path = tmp_path / "exp1" / "results.jsonl"
        assert results_path.exists()
        data = json.loads(results_path.read_text().strip())
        assert data["winner"] == "own"

    def test_get_results_aggregation(self, tmp_path):
        tracker = PromptExperimentTracker(base_dir=str(tmp_path))
        config = PromptExperimentConfig(experiment_id="exp1", name="test")
        tracker.register_experiment(config)

        for i in range(10):
            result = GameResult(
                game_id=f"g{i}",
                winner="own" if i < 7 else "enemy",
                damage_dealt=float(i * 10),
            )
            tracker.record_game("exp1", result)

        results = tracker.get_results("exp1")
        assert results.total_games == 10
        assert results.wins == 7
        assert results.losses == 3
        assert results.win_rate == 0.7

    def test_compare_experiments(self, tmp_path):
        tracker = PromptExperimentTracker(base_dir=str(tmp_path))

        # Experiment A: 70% win rate
        config_a = PromptExperimentConfig(experiment_id="exp_a", name="A")
        tracker.register_experiment(config_a)
        for i in range(20):
            tracker.record_game("exp_a", GameResult(
                game_id=f"a{i}", winner="own" if i < 14 else "enemy"
            ))

        # Experiment B: 30% win rate
        config_b = PromptExperimentConfig(experiment_id="exp_b", name="B")
        tracker.register_experiment(config_b)
        for i in range(20):
            tracker.record_game("exp_b", GameResult(
                game_id=f"b{i}", winner="own" if i < 6 else "enemy"
            ))

        report = tracker.compare("exp_a", "exp_b")
        assert report.exp_a_win_rate == 0.7
        assert report.exp_b_win_rate == 0.3
        assert report.win_rate_diff == pytest.approx(0.4)

    def test_list_experiments(self, tmp_path):
        tracker = PromptExperimentTracker(base_dir=str(tmp_path))

        config1 = PromptExperimentConfig(experiment_id="exp1", name="First")
        config2 = PromptExperimentConfig(experiment_id="exp2", name="Second")
        tracker.register_experiment(config1)
        tracker.register_experiment(config2)

        exps = tracker.list_experiments()
        assert len(exps) == 2
        names = {e["name"] for e in exps}
        assert "First" in names
        assert "Second" in names

    def test_empty_results(self, tmp_path):
        tracker = PromptExperimentTracker(base_dir=str(tmp_path))
        results = tracker.get_results("nonexistent")
        assert results.total_games == 0
        assert results.win_rate == 0.0


class TestStatisticalFunctions:
    def test_wilson_ci_50_percent(self):
        low, high = _wilson_ci(50, 100)
        assert 0.39 < low < 0.42
        assert 0.58 < high < 0.61

    def test_wilson_ci_zero_games(self):
        low, high = _wilson_ci(0, 0)
        assert low == 0.0
        assert high == 0.0

    def test_cohens_h_identical(self):
        h = _cohens_h(0.5, 0.5)
        assert h == pytest.approx(0.0)

    def test_cohens_h_different(self):
        h = _cohens_h(0.8, 0.2)
        assert h > 0.5  # Large effect
