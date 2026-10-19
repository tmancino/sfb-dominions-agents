"""Tests for sfb.ml.director_advisor.

The advisor bridges metric-driven curriculum loops to the complaint-
driven Director API. These tests cover:
  - complaint synthesis from iteration metrics
  - HeuristicDirector advisor produces actions when win-rate is low
  - LLMDirector advisor falls back gracefully without LM Studio
  - Persistence to director_advisor.jsonl
"""
from __future__ import annotations

import json

from sfb.director import HeuristicDirector
from sfb.ml.director_advisor import (
    make_director_advisor,
    synthesize_complaints_from_iteration,
)


class TestComplaintSynthesis:
    def test_low_win_rate_mints_prediction_mismatch(self):
        complaints = synthesize_complaints_from_iteration(
            stage_id="2Q_self_play", iteration=3,
            win_rate=0.30, prev_win_rate=None,
        )
        assert len(complaints) == 1
        c = complaints[0]
        assert c.complaint_type == "prediction_mismatch"
        assert "30%" in c.summary
        assert c.severity == "major"

    def test_high_win_rate_no_complaint(self):
        complaints = synthesize_complaints_from_iteration(
            stage_id="2Q_self_play", iteration=3,
            win_rate=0.65, prev_win_rate=0.60,
        )
        assert complaints == []

    def test_regression_mints_critical_complaint(self):
        complaints = synthesize_complaints_from_iteration(
            stage_id="2Q", iteration=4,
            win_rate=0.45, prev_win_rate=0.62,  # -17%
        )
        # 0.45 is above the low threshold (0.40), so only the regression
        # complaint fires.
        assert len(complaints) == 1
        c = complaints[0]
        assert c.complaint_type == "outcome_worse_than_expected"
        assert c.severity == "critical"

    def test_both_low_and_regression_both_complaints(self):
        complaints = synthesize_complaints_from_iteration(
            stage_id="2Q", iteration=4,
            win_rate=0.20, prev_win_rate=0.55,  # below 0.40 AND big regression
        )
        kinds = {c.complaint_type for c in complaints}
        assert kinds == {"prediction_mismatch", "outcome_worse_than_expected"}

    def test_small_ab_delta_mints_conflict_complaint(self):
        complaints = synthesize_complaints_from_iteration(
            stage_id="2N2", iteration=2,
            win_rate=0.55, prev_win_rate=0.54,
            ab_tests=[("force_re_engage", 102.0, 101.8)],  # delta 0.2 < 1.0
        )
        kinds = {c.complaint_type for c in complaints}
        assert "conflict_with_doctrine" in kinds

    def test_large_ab_delta_no_complaint(self):
        complaints = synthesize_complaints_from_iteration(
            stage_id="2N2", iteration=2,
            win_rate=0.55, prev_win_rate=0.54,
            ab_tests=[("force_re_engage", 110.0, 95.0)],  # delta 15.0
        )
        assert complaints == []


class TestHeuristicAdvisor:
    def test_no_complaints_returns_none(self):
        advisor = make_director_advisor(backend="heuristic")
        result = advisor(
            stage_id="2Q", iteration=1,
            win_rate=0.60, prev_win_rate=0.58,
        )
        assert result is None

    def test_low_win_rate_produces_actions(self, tmp_path):
        advisor = make_director_advisor(
            backend="heuristic", output_root=tmp_path,
        )
        result = advisor(
            stage_id="2Q", iteration=3,
            win_rate=0.30, prev_win_rate=0.32,
        )
        assert result is not None
        # The advisor's permissive (min_occ=1) pass should produce at
        # least one action — even from a single complaint.
        assert len(result.actions) >= 1

    def test_persists_to_jsonl(self, tmp_path):
        advisor = make_director_advisor(
            backend="heuristic", output_root=tmp_path,
        )
        advisor(
            stage_id="2Q", iteration=3,
            win_rate=0.30, prev_win_rate=0.32,
        )
        out_path = tmp_path / "director_advisor.jsonl"
        assert out_path.exists()
        lines = out_path.read_text().strip().splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["backend"] == "heuristic"
        assert rec["stage_id"] == "2Q"
        assert rec["iteration"] == 3
        assert len(rec["complaints"]) >= 1
        assert "summary" in rec

    def test_multiple_iterations_append(self, tmp_path):
        advisor = make_director_advisor(
            backend="heuristic", output_root=tmp_path,
        )
        for it in (1, 2, 3):
            advisor(
                stage_id="2Q", iteration=it,
                win_rate=0.25 + 0.02 * it, prev_win_rate=0.20,
            )
        lines = (tmp_path / "director_advisor.jsonl").read_text().strip().splitlines()
        assert len(lines) == 3


class TestLLMAdvisorFallback:
    def test_explicit_llm_director_with_dead_client(self, tmp_path):
        # Skip the live LM Studio probe; supply an LLMDirector wrapping
        # a dead client. The factory accepts an explicit director so the
        # full backend="llm" code path isn't exercised here; instead we
        # validate the LLM Director's own fallback-to-heuristic path
        # produces a response when wrapped in the advisor.
        from sfb.director import LLMDirector

        class _DeadClient:
            def chat(self, **_kw):
                raise RuntimeError("LM Studio not reachable in test")

        director = LLMDirector(client=_DeadClient())
        advisor = make_director_advisor(
            director=director, backend="llm", output_root=tmp_path,
        )
        result = advisor(
            stage_id="2Q", iteration=3,
            win_rate=0.30, prev_win_rate=0.32,
        )
        # LLMDirector falls back to HeuristicDirector internally → response
        # is returned (may have no actions if heuristic threshold blocks).
        assert result is not None
        # JSONL persisted regardless
        assert (tmp_path / "director_advisor.jsonl").exists()


class TestExplicitDirector:
    def test_explicit_director_overrides_backend(self, tmp_path):
        explicit = HeuristicDirector()
        advisor = make_director_advisor(
            director=explicit, output_root=tmp_path,
        )
        result = advisor(
            stage_id="2Q", iteration=3,
            win_rate=0.25, prev_win_rate=0.30,
        )
        assert result is not None


class TestAdvisorRobustness:
    def test_no_prev_win_rate(self):
        advisor = make_director_advisor(backend="heuristic")
        result = advisor(
            stage_id="2Q", iteration=0,
            win_rate=0.25, prev_win_rate=None,
        )
        # Single iteration, low win-rate → one complaint → at least an action
        assert result is not None

    def test_null_win_rate(self):
        advisor = make_director_advisor(backend="heuristic")
        result = advisor(
            stage_id="2Q", iteration=0,
            win_rate=None, prev_win_rate=None,
        )
        # No metrics → no complaints → None
        assert result is None
