"""Tests for the shared benchmark harness."""
from __future__ import annotations

import pytest
from sfb.ml.eval.benchmark import (
    BenchmarkConfig,
    BenchmarkResult,
    EvalSnapshot,
    compare_results,
)

# ─────────────────────────────────────────────────────────────────────────────
# BenchmarkResult / EvalSnapshot
# ─────────────────────────────────────────────────────────────────────────────


def _make_snapshot(win=0.3, draw=0.4, loss=0.3, step=10_000) -> EvalSnapshot:
    return EvalSnapshot(
        step=step,
        win_rate=win,
        draw_rate=draw,
        loss_rate=loss,
        mean_episode_reward=10.0,
        mean_episode_length=50.0,
        wall_time_seconds=5.0,
    )


class TestBenchmarkResult:
    def test_final_win_rate_from_last_snapshot(self):
        result = BenchmarkResult(algorithm_name="test_algo", total_train_steps=50_000)
        result.snapshots.append(_make_snapshot(win=0.1, step=10_000))
        result.snapshots.append(_make_snapshot(win=0.4, step=50_000))
        assert result.final_win_rate == pytest.approx(0.4)

    def test_empty_result_returns_zero_rates(self):
        result = BenchmarkResult(algorithm_name="empty", total_train_steps=0)
        assert result.final_win_rate == 0.0
        assert result.final_draw_rate == 0.0
        assert result.final_loss_rate == 0.0

    def test_summary_contains_algorithm_name(self):
        result = BenchmarkResult(algorithm_name="sac_discrete", total_train_steps=100_000)
        result.snapshots.append(_make_snapshot())
        summary = result.summary()
        assert "sac_discrete" in summary

    def test_summary_contains_win_rate(self):
        result = BenchmarkResult(algorithm_name="ppo", total_train_steps=50_000)
        result.snapshots.append(_make_snapshot(win=0.35))
        summary = result.summary()
        assert "35" in summary  # 35%

    def test_sample_efficiency_none_when_not_reached(self):
        result = BenchmarkResult(
            algorithm_name="ppo",
            total_train_steps=50_000,
            sample_efficiency={0.50: None},
        )
        assert result.sample_efficiency[0.50] is None

    def test_sample_efficiency_step_recorded(self):
        result = BenchmarkResult(
            algorithm_name="ppo",
            total_train_steps=100_000,
            sample_efficiency={0.20: 40_000},
        )
        summary = result.summary()
        assert "40k" in summary


class TestCompareResults:
    def test_empty_list_returns_string(self):
        out = compare_results([])
        assert isinstance(out, str)

    def test_sorted_by_win_rate_descending(self):
        r1 = BenchmarkResult("algo_low", 50_000)
        r1.snapshots.append(_make_snapshot(win=0.1))
        r2 = BenchmarkResult("algo_high", 50_000)
        r2.snapshots.append(_make_snapshot(win=0.5))

        table = compare_results([r1, r2])
        lines = table.splitlines()
        # algo_high should appear before algo_low in the table
        idx_high = next(i for i, l in enumerate(lines) if "algo_high" in l)  # noqa: E741
        idx_low = next(i for i, l in enumerate(lines) if "algo_low" in l)  # noqa: E741
        assert idx_high < idx_low

    def test_table_contains_all_algorithms(self):
        results = [
            BenchmarkResult("ppo", 50_000),
            BenchmarkResult("sac_discrete", 50_000),
        ]
        for r in results:
            r.snapshots.append(_make_snapshot())
        table = compare_results(results)
        assert "ppo" in table
        assert "sac_discrete" in table


class TestBenchmarkConfig:
    def test_default_targets_are_reasonable(self):
        cfg = BenchmarkConfig()
        assert 0.10 in cfg.sample_efficiency_targets
        assert 0.20 in cfg.sample_efficiency_targets

    def test_n_eval_games_positive(self):
        cfg = BenchmarkConfig()
        assert cfg.n_eval_games > 0

    def test_custom_config(self):
        cfg = BenchmarkConfig(n_eval_games=5, eval_interval=5_000)
        assert cfg.n_eval_games == 5
        assert cfg.eval_interval == 5_000
