"""Tests for evaluation framework — wilson_score, EvalResult, EloTracker."""
from __future__ import annotations

import json

import pytest
from sfb.ml.elo import EloMatch, EloTracker
from sfb.ml.evaluation import EvalResult, GameResult, wilson_score_interval


class TestWilsonScoreInterval:
    """wilson_score_interval returns valid bounds."""

    def test_zero_games_returns_full_range(self):
        lo, hi = wilson_score_interval(0, 0)
        assert lo == 0.0
        assert hi == 1.0

    def test_all_wins(self):
        lo, hi = wilson_score_interval(100, 100)
        assert lo > 0.9
        assert hi == pytest.approx(1.0, abs=1e-9)

    def test_no_wins(self):
        lo, hi = wilson_score_interval(0, 100)
        assert lo == 0.0
        assert hi < 0.1

    def test_half_wins(self):
        lo, hi = wilson_score_interval(50, 100)
        assert 0.3 < lo < 0.5
        assert 0.5 < hi < 0.7

    def test_bounds_are_ordered(self):
        lo, hi = wilson_score_interval(30, 100)
        assert lo < hi

    def test_bounds_in_zero_one(self):
        for s in range(0, 51, 10):
            lo, hi = wilson_score_interval(s, 50)
            assert 0.0 <= lo <= 1.0
            assert 0.0 <= hi <= 1.0

    def test_small_sample(self):
        lo, hi = wilson_score_interval(1, 3)
        assert 0.0 < lo
        assert hi < 1.0


class TestEvalResult:
    """EvalResult summary and serialization."""

    def _make_result(self) -> EvalResult:
        return EvalResult(
            win_rate=0.65,
            draw_rate=0.10,
            loss_rate=0.20,
            truncation_rate=0.05,
            avg_game_length=12.5,
            confidence_interval_95=(0.55, 0.74),
            divergence_rate=0.02,
            n_games=100,
            total_wall_time_s=45.0,
            per_game=[
                GameResult(winner="agent_1", game_length=10, wall_time_s=0.4),
                GameResult(winner="agent_2", game_length=15, wall_time_s=0.5),
            ],
        )

    def test_summary_format(self):
        result = self._make_result()
        summary = result.summary()
        assert summary["win_rate"] == "65.0%"
        assert summary["draw_rate"] == "10.0%"
        assert summary["n_games"] == 100
        assert "ci_95" in summary

    def test_to_dict_keys(self):
        result = self._make_result()
        d = result.to_dict()
        assert d["win_rate"] == 0.65
        assert d["n_games"] == 100
        assert len(d["per_game"]) == 2
        assert d["per_game"][0]["winner"] == "agent_1"

    def test_to_dict_is_json_serializable(self):
        result = self._make_result()
        d = result.to_dict()
        # Should not raise
        text = json.dumps(d)
        assert isinstance(text, str)


class TestEloTracker:
    """EloTracker match recording and rating updates."""

    def test_initial_rating(self):
        tracker = EloTracker(initial_rating=1200.0)
        assert tracker.get_rating("unknown_agent") == 1200.0

    def test_record_match_creates_agents(self):
        tracker = EloTracker()
        tracker.record_match("agent_a", "agent_b", winner="agent_a")
        assert "agent_a" in tracker.ratings
        assert "agent_b" in tracker.ratings

    def test_winner_gains_rating(self):
        tracker = EloTracker()
        tracker.record_match("a", "b", winner="a")
        assert tracker.ratings["a"] > 1000.0
        assert tracker.ratings["b"] < 1000.0

    def test_draw_keeps_equal_ratings(self):
        tracker = EloTracker()
        tracker.record_match("a", "b", winner="draw")
        # Both start at 1000, draw with equal ratings -> no change
        assert tracker.ratings["a"] == pytest.approx(1000.0, abs=0.01)
        assert tracker.ratings["b"] == pytest.approx(1000.0, abs=0.01)

    def test_history_recorded(self):
        tracker = EloTracker()
        match = tracker.record_match("a", "b", winner="a")
        assert isinstance(match, EloMatch)
        assert match.agent_a == "a"
        assert match.rating_a_before == 1000.0
        assert match.rating_a_after > 1000.0
        assert len(tracker.history) == 1

    def test_match_counts(self):
        tracker = EloTracker()
        tracker.record_match("a", "b", winner="a")
        tracker.record_match("a", "b", winner="b")
        assert tracker.match_counts["a"] == 2
        assert tracker.match_counts["b"] == 2

    def test_expected_score_equal_ratings(self):
        tracker = EloTracker()
        assert tracker.expected_score(1000.0, 1000.0) == pytest.approx(0.5)

    def test_expected_score_higher_wins(self):
        tracker = EloTracker()
        e = tracker.expected_score(1400.0, 1000.0)
        assert e > 0.5
        assert e < 1.0

    def test_k_override(self):
        tracker = EloTracker(k_factor=32.0)
        tracker.record_match("a", "b", winner="a", k_override=64.0)
        # With higher K, the rating change should be larger
        assert tracker.ratings["a"] > 1000.0 + 15  # K=64 with equal starting

    def test_leaderboard_sorted(self):
        tracker = EloTracker()
        tracker.record_match("weak", "strong", winner="strong")
        tracker.record_match("weak", "strong", winner="strong")
        lb = tracker.get_leaderboard()
        assert lb[0]["agent_id"] == "strong"
        assert lb[1]["agent_id"] == "weak"
        assert lb[0]["rating"] > lb[1]["rating"]

    def test_multiple_agents(self):
        tracker = EloTracker()
        tracker.record_match("a", "b", winner="a")
        tracker.record_match("b", "c", winner="b")
        tracker.record_match("a", "c", winner="a")
        lb = tracker.get_leaderboard()
        assert len(lb) == 3


class TestEloSerialization:
    """EloTracker save/load round-trip."""

    def test_to_dict_from_dict_roundtrip(self):
        tracker = EloTracker(initial_rating=1200.0, k_factor=16.0)
        tracker.record_match("a", "b", winner="a")
        tracker.record_match("b", "c", winner="draw")

        d = tracker.to_dict()
        restored = EloTracker.from_dict(d)
        assert restored.initial_rating == 1200.0
        assert restored.k_factor == 16.0
        assert len(restored.history) == 2
        assert restored.ratings["a"] == pytest.approx(tracker.ratings["a"])

    def test_save_load_file(self, tmp_path):
        tracker = EloTracker()
        tracker.record_match("x", "y", winner="x")
        path = tracker.save(tmp_path / "elo.json")
        assert path.exists()

        loaded = EloTracker.load(path)
        assert loaded.ratings["x"] == pytest.approx(tracker.ratings["x"])
        assert len(loaded.history) == 1

    def test_to_dict_json_serializable(self):
        tracker = EloTracker()
        tracker.record_match("a", "b", winner="a")
        text = json.dumps(tracker.to_dict())
        assert isinstance(text, str)
