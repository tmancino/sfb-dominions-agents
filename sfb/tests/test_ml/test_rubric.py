"""Tests for composable rubric scoring."""
from __future__ import annotations

import logging

import pytest
from sfb.ml.rubric import CompositeRubric, RubricDimension

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_metrics(
    win_rate: float = 0.0,
    draw_rate: float = 0.0,
    loss_rate: float = 0.0,
    truncation_rate: float = 0.0,
    avg_game_length: float = 10.0,
) -> dict[str, float]:
    return {
        "win_rate": win_rate,
        "draw_rate": draw_rate,
        "loss_rate": loss_rate,
        "truncation_rate": truncation_rate,
        "avg_game_length": avg_game_length,
    }


# ---------------------------------------------------------------------------
# score() — weighted sum correctness
# ---------------------------------------------------------------------------


class TestCompositeRubricScore:
    def test_single_positive_dimension(self) -> None:
        rubric = CompositeRubric([RubricDimension("win_rate", 1.0)])
        assert rubric.score(_make_metrics(win_rate=0.6)) == pytest.approx(0.6)

    def test_single_negative_dimension(self) -> None:
        rubric = CompositeRubric([RubricDimension("loss_rate", -1.0)])
        assert rubric.score(_make_metrics(loss_rate=0.4)) == pytest.approx(-0.4)

    def test_multi_dimension_sum(self) -> None:
        rubric = CompositeRubric([
            RubricDimension("win_rate", 2.0),
            RubricDimension("loss_rate", -1.0),
        ])
        # 2.0*0.5 + -1.0*0.2 = 1.0 - 0.2 = 0.8
        metrics = _make_metrics(win_rate=0.5, loss_rate=0.2)
        assert rubric.score(metrics) == pytest.approx(0.8)

    def test_zero_weight_dimension(self) -> None:
        rubric = CompositeRubric([
            RubricDimension("win_rate", 0.0),
            RubricDimension("loss_rate", -1.0),
        ])
        metrics = _make_metrics(win_rate=1.0, loss_rate=0.3)
        assert rubric.score(metrics) == pytest.approx(-0.3)

    def test_fractional_weights(self) -> None:
        rubric = CompositeRubric([
            RubricDimension("win_rate", 0.4),
            RubricDimension("draw_rate", -0.3),
        ])
        # 0.4*0.8 + (-0.3)*0.1 = 0.32 - 0.03 = 0.29
        metrics = _make_metrics(win_rate=0.8, draw_rate=0.1)
        assert rubric.score(metrics) == pytest.approx(0.29)

    def test_negative_weights_penalize_correctly(self) -> None:
        """Negative weights reduce the score when the metric is non-zero."""
        rubric = CompositeRubric([
            RubricDimension("win_rate", 1.0),
            RubricDimension("truncation_rate", -5.0),
        ])
        # High wins but lots of truncations
        metrics = _make_metrics(win_rate=0.5, truncation_rate=0.5)
        score = rubric.score(metrics)
        assert score < 0.0, "Large truncation penalty should drag score negative"

    def test_all_zero_metrics_scores_zero(self) -> None:
        rubric = CompositeRubric.default()
        metrics = _make_metrics(win_rate=0.0, draw_rate=0.0, loss_rate=0.0, truncation_rate=0.0)
        assert rubric.score(metrics) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Unknown metric handling
# ---------------------------------------------------------------------------


class TestUnknownMetric:
    def test_unknown_metric_skipped_with_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        rubric = CompositeRubric([
            RubricDimension("win_rate", 1.0),
            RubricDimension("nonexistent_metric", 99.0),
        ])
        with caplog.at_level(logging.WARNING, logger="sfb.ml.rubric"):
            score = rubric.score(_make_metrics(win_rate=0.5))
        assert "nonexistent_metric" in caplog.text
        # Only win_rate contributed
        assert score == pytest.approx(0.5)

    def test_all_unknown_returns_zero(self, caplog: pytest.LogCaptureFixture) -> None:
        rubric = CompositeRubric([RubricDimension("ghost_metric", 10.0)])
        with caplog.at_level(logging.WARNING, logger="sfb.ml.rubric"):
            score = rubric.score(_make_metrics())
        assert score == pytest.approx(0.0)
        assert "ghost_metric" in caplog.text


# ---------------------------------------------------------------------------
# default() behaviour
# ---------------------------------------------------------------------------


class TestDefaultRubric:
    def test_zero_win_all_draw_is_negative(self) -> None:
        """0% win / 100% draw → negative score (draws ≈ losing)."""
        rubric = CompositeRubric.default()
        metrics = _make_metrics(win_rate=0.0, draw_rate=1.0, loss_rate=0.0, truncation_rate=0.0)
        score = rubric.score(metrics)
        # 0.4*0 + (-0.3)*1 + (-0.2)*0 + (-0.1)*0 = -0.3
        assert score == pytest.approx(-0.3)
        assert score < 0.0

    def test_full_win_is_positive(self) -> None:
        """100% win / 0% draw → high positive score."""
        rubric = CompositeRubric.default()
        metrics = _make_metrics(win_rate=1.0, draw_rate=0.0, loss_rate=0.0, truncation_rate=0.0)
        score = rubric.score(metrics)
        # 0.4*1 + 0 + 0 + 0 = 0.4
        assert score == pytest.approx(0.4)
        assert score > 0.0

    def test_full_win_beats_all_draw(self) -> None:
        rubric = CompositeRubric.default()
        win_score = rubric.score(_make_metrics(win_rate=1.0))
        draw_score = rubric.score(_make_metrics(draw_rate=1.0))
        assert win_score > draw_score

    def test_full_loss_is_most_negative(self) -> None:
        rubric = CompositeRubric.default()
        loss_score = rubric.score(_make_metrics(loss_rate=1.0))
        draw_score = rubric.score(_make_metrics(draw_rate=1.0))
        # loss_rate has weight -0.2, draw_rate has weight -0.3 → draw is more negative
        assert loss_score == pytest.approx(-0.2)
        assert draw_score == pytest.approx(-0.3)

    def test_default_dimension_names(self) -> None:
        rubric = CompositeRubric.default()
        names = rubric.dimension_names()
        assert "win_rate" in names
        assert "draw_rate" in names
        assert "loss_rate" in names
        assert "truncation_rate" in names


# ---------------------------------------------------------------------------
# from_dicts round-trip
# ---------------------------------------------------------------------------


class TestFromDicts:
    def test_basic_roundtrip(self) -> None:
        dicts = [
            {"metric": "win_rate", "weight": 0.5},
            {"metric": "loss_rate", "weight": -0.5},
        ]
        rubric = CompositeRubric.from_dicts(dicts)
        metrics = _make_metrics(win_rate=0.6, loss_rate=0.4)
        # 0.5*0.6 + -0.5*0.4 = 0.30 - 0.20 = 0.10
        assert rubric.score(metrics) == pytest.approx(0.10)

    def test_from_dicts_dimension_names(self) -> None:
        dicts = [
            {"metric": "avg_game_length", "weight": -0.01},
        ]
        rubric = CompositeRubric.from_dicts(dicts)
        assert rubric.dimension_names() == ["avg_game_length"]

    def test_from_dimensions_constructor(self) -> None:
        dims = [
            RubricDimension("win_rate", 1.0),
            RubricDimension("draw_rate", -0.5),
        ]
        rubric = CompositeRubric.from_dimensions(dims)
        assert set(rubric.dimension_names()) == {"win_rate", "draw_rate"}

    def test_negative_weight_in_dict(self) -> None:
        dicts = [{"metric": "truncation_rate", "weight": -2.0}]
        rubric = CompositeRubric.from_dicts(dicts)
        score = rubric.score(_make_metrics(truncation_rate=0.5))
        assert score == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# Construction edge cases
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_empty_dimensions_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one dimension"):
            CompositeRubric([])

    def test_single_dimension_ok(self) -> None:
        rubric = CompositeRubric([RubricDimension("win_rate", 1.0)])
        assert rubric.dimension_names() == ["win_rate"]
