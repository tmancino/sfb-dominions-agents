"""Tests for sfb.ml.director_auto_apply.

Validates the safe MVP of Director auto-apply:

  - scenario_weight_increase on the CURRENT stage → applied in-process,
    grants extra iters (bounded per-iter + per-stage).
  - scenario_weight_increase on a DIFFERENT stage → queued for review.
  - All other supported kinds → queued for review.
  - noop / unknown → blocked.
  - Caps are honored (per-iter + per-stage).
  - dry_run=True does NOT write to disk.
  - dry_run=False writes both director_auto_apply.jsonl AND
    pending_curriculum_overrides.json (atomic).
"""
from __future__ import annotations

import json
import uuid

import pytest
from sfb.director import DirectorAction, DirectorResponse
from sfb.ml.director_auto_apply import (
    DirectorAutoApplier,
)

# ----- fixtures --------------------------------------------------------

def _action(kind: str, target: str, **params) -> DirectorAction:
    return DirectorAction(
        action_id=str(uuid.uuid4()),
        kind=kind,
        summary=f"test {kind} on {target}",
        target=target,
        rationale="test",
        parameters=params,
        priority="medium",
    )


def _response(*actions: DirectorAction) -> DirectorResponse:
    return DirectorResponse(
        iteration=1,
        actions=actions,
        patterns_analyzed=tuple(),
        elapsed_ms=1.0,
        summary="test response",
    )


# ----- classification --------------------------------------------------

class TestClassification:
    def test_scenario_weight_increase_on_current_stage_applies(self):
        applier = DirectorAutoApplier(dry_run=True)
        rep = applier.apply(
            _response(_action("scenario_weight_increase", "stage_X")),
            current_stage_id="stage_X", iteration=0,
        )
        assert len(rep.applied) == 1
        assert rep.delta.extra_iterations_for_current_stage == 1

    def test_target_prefix_normalization(self):
        """Advisor emits target='curriculum:stage_X'; runner passes
        current_stage_id='stage_X'. The applier must match these
        despite the synthetic 'curriculum:' prefix."""
        applier = DirectorAutoApplier(dry_run=True)
        rep = applier.apply(
            _response(_action("scenario_weight_increase", "curriculum:stage_X")),
            current_stage_id="stage_X", iteration=0,
        )
        assert len(rep.applied) == 1

    def test_scenario_weight_increase_on_other_stage_queued(self):
        applier = DirectorAutoApplier(dry_run=True)
        rep = applier.apply(
            _response(_action("scenario_weight_increase", "different_stage")),
            current_stage_id="stage_X", iteration=0,
        )
        assert rep.applied == ()
        assert len(rep.queued_for_review) == 1
        assert rep.delta.extra_iterations_for_current_stage == 0

    def test_scenario_weight_decrease_queued_always(self):
        applier = DirectorAutoApplier(dry_run=True)
        rep = applier.apply(
            _response(_action("scenario_weight_decrease", "stage_X")),
            current_stage_id="stage_X", iteration=0,
        )
        assert rep.applied == ()
        assert len(rep.queued_for_review) == 1

    @pytest.mark.parametrize("kind", [
        "brief_amendment_propose",
        "skill_create_request",
        "lora_train_request",
        "prompt_revision_request",
    ])
    def test_review_only_kinds_queued(self, kind):
        applier = DirectorAutoApplier(dry_run=True)
        rep = applier.apply(
            _response(_action(kind, "stage_X")),
            current_stage_id="stage_X", iteration=0,
        )
        assert rep.applied == ()
        assert len(rep.queued_for_review) == 1
        assert rep.delta.extra_iterations_for_current_stage == 0

    def test_noop_blocked(self):
        applier = DirectorAutoApplier(dry_run=True)
        rep = applier.apply(
            _response(_action("noop", "stage_X")),
            current_stage_id="stage_X", iteration=0,
        )
        assert rep.applied == ()
        assert rep.queued_for_review == ()
        assert len(rep.blocked) == 1
        assert rep.blocked[0][1] == "noop"

    def test_unknown_kind_blocked(self):
        applier = DirectorAutoApplier(dry_run=True)
        # Construct an action with a non-canonical kind directly.
        rogue = DirectorAction(
            action_id="rogue",
            kind="totally_made_up",  # type: ignore[arg-type]
            summary="?",
            target="stage_X",
            rationale="test",
        )
        rep = applier.apply(
            _response(rogue),
            current_stage_id="stage_X", iteration=0,
        )
        assert len(rep.blocked) == 1
        assert "unknown_kind" in rep.blocked[0][1]


# ----- caps ------------------------------------------------------------

class TestCaps:
    def test_per_iter_cap_one_grants_only_one(self):
        applier = DirectorAutoApplier(dry_run=True, max_extra_iters_per_iter=1)
        rep = applier.apply(
            _response(
                _action("scenario_weight_increase", "stage_X"),
                _action("scenario_weight_increase", "stage_X"),
                _action("scenario_weight_increase", "stage_X"),
            ),
            current_stage_id="stage_X", iteration=0,
        )
        assert len(rep.applied) == 1
        assert rep.delta.extra_iterations_for_current_stage == 1
        # Subsequent ones get blocked with the per-iter cap reason.
        assert len(rep.blocked) == 2
        for _action_, reason in rep.blocked:
            assert "per_iter_cap_reached" in reason

    def test_per_stage_cap_blocks_after_threshold(self):
        # max_extra_iters_per_stage=1: after first iter grants one, the
        # second iter cannot grant more.
        applier = DirectorAutoApplier(
            dry_run=False,  # need state mutation for tracker
            max_extra_iters_per_iter=1,
            max_extra_iters_per_stage=1,
            output_root=None,
        )
        # First iter — granted.
        rep1 = applier.apply(
            _response(_action("scenario_weight_increase", "stage_X")),
            current_stage_id="stage_X", iteration=0,
        )
        assert len(rep1.applied) == 1
        # Second iter — same kind, but the stage cap is full.
        rep2 = applier.apply(
            _response(_action("scenario_weight_increase", "stage_X")),
            current_stage_id="stage_X", iteration=1,
        )
        assert len(rep2.applied) == 0
        assert len(rep2.blocked) == 1
        assert "per_stage_cap_reached" in rep2.blocked[0][1]

    def test_per_stage_cap_independent_across_stages(self):
        applier = DirectorAutoApplier(
            dry_run=False,
            max_extra_iters_per_iter=1,
            max_extra_iters_per_stage=1,
            output_root=None,
        )
        # Stage A is exhausted.
        applier.apply(
            _response(_action("scenario_weight_increase", "stage_A")),
            current_stage_id="stage_A", iteration=0,
        )
        # Stage B should still be eligible.
        rep_b = applier.apply(
            _response(_action("scenario_weight_increase", "stage_B")),
            current_stage_id="stage_B", iteration=1,
        )
        assert len(rep_b.applied) == 1


# ----- edge cases ------------------------------------------------------

class TestEdgeCases:
    def test_none_response_yields_empty_report(self):
        applier = DirectorAutoApplier(dry_run=True)
        rep = applier.apply(None, current_stage_id="stage_X", iteration=0)
        assert rep.applied == ()
        assert rep.queued_for_review == ()
        assert rep.blocked == ()
        assert rep.delta.extra_iterations_for_current_stage == 0

    def test_empty_actions_yields_empty_report(self):
        applier = DirectorAutoApplier(dry_run=True)
        rep = applier.apply(
            _response(), current_stage_id="stage_X", iteration=0,
        )
        assert rep.delta.extra_iterations_for_current_stage == 0

    def test_negative_per_iter_cap_rejected(self):
        with pytest.raises(ValueError):
            DirectorAutoApplier(max_extra_iters_per_iter=-1)

    def test_negative_per_stage_cap_rejected(self):
        with pytest.raises(ValueError):
            DirectorAutoApplier(max_extra_iters_per_stage=-1)


# ----- persistence -----------------------------------------------------

class TestPersistence:
    def test_dry_run_writes_nothing(self, tmp_path):
        applier = DirectorAutoApplier(dry_run=True, output_root=tmp_path)
        applier.apply(
            _response(
                _action("scenario_weight_increase", "stage_X"),
                _action("brief_amendment_propose", "stage_X"),
            ),
            current_stage_id="stage_X", iteration=0,
        )
        # No artifacts created.
        assert not (tmp_path / "director_auto_apply.jsonl").exists()
        assert not (tmp_path / "pending_curriculum_overrides.json").exists()

    def test_live_writes_auto_apply_log(self, tmp_path):
        applier = DirectorAutoApplier(dry_run=False, output_root=tmp_path)
        applier.apply(
            _response(_action("scenario_weight_increase", "stage_X")),
            current_stage_id="stage_X", iteration=0,
        )
        log = tmp_path / "director_auto_apply.jsonl"
        assert log.exists()
        rec = json.loads(log.read_text().strip())
        assert rec["stage_id"] == "stage_X"
        assert rec["iteration"] == 0
        assert rec["extra_iterations_granted"] == 1
        assert len(rec["applied"]) == 1

    def test_live_writes_pending_overrides_for_review(self, tmp_path):
        applier = DirectorAutoApplier(dry_run=False, output_root=tmp_path)
        applier.apply(
            _response(
                _action("brief_amendment_propose", "stage_X"),
                _action("lora_train_request", "stage_X"),
            ),
            current_stage_id="stage_X", iteration=0,
        )
        pending = tmp_path / "pending_curriculum_overrides.json"
        assert pending.exists()
        data = json.loads(pending.read_text())
        assert len(data["actions"]) == 2
        kinds = {entry["action"]["kind"] for entry in data["actions"]}
        assert kinds == {"brief_amendment_propose", "lora_train_request"}

    def test_pending_overrides_accumulates_across_iterations(self, tmp_path):
        applier = DirectorAutoApplier(dry_run=False, output_root=tmp_path)
        applier.apply(
            _response(_action("brief_amendment_propose", "stage_X")),
            current_stage_id="stage_X", iteration=0,
        )
        applier.apply(
            _response(_action("skill_create_request", "stage_Y")),
            current_stage_id="stage_Y", iteration=1,
        )
        data = json.loads(
            (tmp_path / "pending_curriculum_overrides.json").read_text()
        )
        assert len(data["actions"]) == 2
        assert data["actions"][0]["stage_id"] == "stage_X"
        assert data["actions"][1]["stage_id"] == "stage_Y"

    def test_corrupt_pending_overrides_is_rewritten(self, tmp_path):
        # Pre-poison the file with non-JSON garbage.
        pending = tmp_path / "pending_curriculum_overrides.json"
        pending.write_text("not json at all")

        applier = DirectorAutoApplier(dry_run=False, output_root=tmp_path)
        applier.apply(
            _response(_action("brief_amendment_propose", "stage_X")),
            current_stage_id="stage_X", iteration=0,
        )
        # File should now be valid JSON with one action.
        data = json.loads(pending.read_text())
        assert len(data["actions"]) == 1


# ----- advisor → auto-applier end-to-end ------------------------------

class TestAdvisorIntegration:
    """Wire the advisor's HeuristicDirector path through the auto-applier
    to prove the architecture: a low-win-rate iteration produces a
    scenario_weight_increase on the affected stage, and the auto-applier
    grants extra iters under the default caps.
    """

    def test_advisor_low_win_rate_triggers_extra_iter(self, tmp_path):
        from sfb.ml.director_advisor import make_director_advisor

        advisor = make_director_advisor(
            backend="heuristic", output_root=tmp_path,
        )
        applier = DirectorAutoApplier(dry_run=True)

        # Win rate below the 0.40 threshold → heuristic emits a
        # scenario_weight_increase on matchup `curriculum:stage_X`
        # (the advisor synthesizes matchup_id = f"curriculum:{stage_id}").
        response = advisor(
            stage_id="stage_X", iteration=0,
            win_rate=0.25, prev_win_rate=None, ab_tests=[],
        )
        assert response is not None and response.has_actions
        # The advisor's target uses the matchup-id form.
        targets = {a.target for a in response.actions
                   if a.kind == "scenario_weight_increase"}
        assert "curriculum:stage_X" in targets

        # Auto-apply: pass the BARE stage id (matches what
        # curriculum_runner does). The applier normalizes the
        # 'curriculum:' prefix on the advisor's targets.
        report = applier.apply(
            response,
            current_stage_id="stage_X",
            iteration=0,
        )
        assert report.delta.extra_iterations_for_current_stage >= 1
        assert any(a.kind == "scenario_weight_increase" for a in report.applied)
