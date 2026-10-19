"""Director-driven flywheel loop closure tests.

The flywheel chain:
  iter N → metrics → Director → DirectorAction
       → DirectorAutoApplier → override JSON file
       → iter N+1 train.py reads override → behavior actually shifts.

These tests cover the load-bearing pieces:
  1. Prompt-revision action with a valid payload → auto-applied →
     override JSON gets written.
  2. Prompt-revision action with an INVALID payload → falls through
     to review (no override file).
  3. train.py's --override-json CLI flag parses the override file
     and applies the named fields to TrainingConfig.
  4. Round-trip: applier writes JSON → build_config reads it → the
     resulting TrainingConfig has the expected mutations.
"""
from __future__ import annotations

import json
import uuid

import pytest
from sfb.director import DirectorAction, DirectorResponse
from sfb.ml.director_auto_apply import (
    DirectorAutoApplier,
    _validate_prompt_revision_parameters,
)


def _prompt_revision(
    *,
    target: str = "stage_X",
    prompt_id: str = "captain",
    prompt_variant: str = "v2_range_control",
) -> DirectorAction:
    return DirectorAction(
        action_id=str(uuid.uuid4()),
        kind="prompt_revision_request",
        summary=f"swap {prompt_id} to {prompt_variant}",
        target=target,
        rationale="test",
        parameters={
            "prompt_id": prompt_id,
            "prompt_variant": prompt_variant,
        },
        priority="medium",
    )


def _response(*actions: DirectorAction) -> DirectorResponse:
    return DirectorResponse(
        iteration=1,
        actions=actions,
        patterns_analyzed=tuple(),
        elapsed_ms=1.0,
        summary="test",
    )


class TestPromptRevisionSchemaValidation:
    def test_valid_payload_passes(self):
        assert _validate_prompt_revision_parameters(
            {"prompt_id": "captain", "prompt_variant": "v2"}
        ) is True

    def test_missing_prompt_id_fails(self):
        assert _validate_prompt_revision_parameters(
            {"prompt_variant": "v2"}
        ) is False

    def test_missing_prompt_variant_fails(self):
        assert _validate_prompt_revision_parameters(
            {"prompt_id": "captain"}
        ) is False

    def test_empty_string_value_fails(self):
        assert _validate_prompt_revision_parameters(
            {"prompt_id": "", "prompt_variant": "v2"}
        ) is False

    def test_non_dict_fails(self):
        assert _validate_prompt_revision_parameters(None) is False  # type: ignore[arg-type]
        assert _validate_prompt_revision_parameters("v2") is False  # type: ignore[arg-type]


class TestAutoApplyPromptRevision:
    def test_valid_prompt_revision_auto_applies(self, tmp_path):
        applier = DirectorAutoApplier(
            output_root=tmp_path,
            dry_run=False,
        )
        rep = applier.apply(
            _response(_prompt_revision()),
            current_stage_id="stage_X",
            iteration=2,
        )
        assert len(rep.applied) == 1
        assert rep.queued_for_review == ()
        # Override JSON was written.
        assert rep.delta.next_iter_override_path is not None
        assert rep.delta.next_iter_override_path.exists()

    def test_invalid_prompt_revision_queued(self, tmp_path):
        # parameters dict is missing — falls to review per _classify().
        action = DirectorAction(
            action_id=str(uuid.uuid4()),
            kind="prompt_revision_request",
            summary="incomplete",
            target="stage_X",
            rationale="test",
            parameters={},  # no prompt_id / prompt_variant
            priority="medium",
        )
        applier = DirectorAutoApplier(
            output_root=tmp_path, dry_run=False,
        )
        rep = applier.apply(
            _response(action),
            current_stage_id="stage_X", iteration=2,
        )
        assert rep.applied == ()
        assert len(rep.queued_for_review) == 1
        assert rep.delta.next_iter_override_path is None

    def test_override_json_schema_versioned(self, tmp_path):
        applier = DirectorAutoApplier(output_root=tmp_path, dry_run=False)
        applier.apply(
            _response(_prompt_revision(
                prompt_id="tactical", prompt_variant="v3",
            )),
            current_stage_id="stage_X", iteration=4,
        )
        # Override directory exists.
        override_dir = tmp_path / "director_overrides"
        files = list(override_dir.glob("*.json"))
        assert len(files) == 1
        record = json.loads(files[0].read_text())
        # Schema includes _meta with versioning.
        assert record["_meta"]["schema_version"] == 1
        assert record["_meta"]["authored_by"] == "DirectorAutoApplier"
        assert record["_meta"]["stage_id"] == "stage_X"
        assert record["_meta"]["applied_after_iter"] == 4
        # Honored fields are present.
        assert record["prompt_id"] == "tactical"
        assert record["prompt_variant"] == "v3"
        # Reserved fields are explicitly null (visible in human-review diff).
        assert record["lr_multiplier"] is None
        assert record["shaping_overrides"] is None

    def test_prompt_revision_per_stage_cap(self, tmp_path):
        applier = DirectorAutoApplier(
            output_root=tmp_path,
            dry_run=False,
            max_prompt_revisions_per_stage=1,
        )
        # First revision applies.
        rep1 = applier.apply(
            _response(_prompt_revision(prompt_variant="v1")),
            current_stage_id="stage_X", iteration=0,
        )
        assert len(rep1.applied) == 1
        # Second revision on the same stage is capped → blocked.
        rep2 = applier.apply(
            _response(_prompt_revision(prompt_variant="v2")),
            current_stage_id="stage_X", iteration=1,
        )
        assert rep2.applied == ()
        # The blocked-reason names the cap.
        assert any("prompt_revision_per_stage_cap_reached" in reason
                   for _, reason in rep2.blocked)

    def test_dry_run_does_not_write_override(self, tmp_path):
        applier = DirectorAutoApplier(output_root=tmp_path, dry_run=True)
        rep = applier.apply(
            _response(_prompt_revision()),
            current_stage_id="stage_X", iteration=0,
        )
        # Dry run still classifies, but does NOT write to disk.
        assert rep.delta.next_iter_override_path is None
        # No override files written.
        override_dir = tmp_path / "director_overrides"
        assert (not override_dir.exists()) or not any(override_dir.iterdir())


class TestTrainOverrideJsonRoundTrip:
    """End-to-end: Director writes override → train.py reads → config mutates."""

    def test_train_build_config_reads_override(self, tmp_path):
        # Build an override JSON in the shape DirectorAutoApplier emits.
        override = {
            "_meta": {
                "schema_version": 1,
                "authored_by": "DirectorAutoApplier",
                "applied_after_iter": 2,
                "stage_id": "stage_X",
                "timestamp": 1710234780.0,
            },
            "prompt_id": "captain",
            "prompt_variant": "v2_emphasize_range",
            "lr_multiplier": 0.5,
            "shaping_overrides": {"hold_fire_close": -1.0},
        }
        override_path = tmp_path / "override.json"
        override_path.write_text(json.dumps(override), encoding="utf-8")

        # Parse a minimal arg set that includes --override-json.
        from sfb.agents.tiberius.train import build_config, parse_args

        args = parse_args([
            "--override-json", str(override_path),
            "--lr", "3e-4",
            "--checkpoint-dir", str(tmp_path / "ckpts"),
        ])
        cfg = build_config(args)

        # lr_multiplier was applied (3e-4 * 0.5 = 1.5e-4).
        assert cfg.learning_rate == pytest.approx(1.5e-4)
        # shaping_overrides merged.
        assert cfg.shaping_overrides is not None
        assert cfg.shaping_overrides.get("hold_fire_close") == -1.0
        # prompt fields propagated.
        assert cfg.prompt_id == "captain"
        assert cfg.prompt_variant == "v2_emphasize_range"

    def test_train_handles_missing_override_file_gracefully(self, tmp_path):
        # Pointing at a nonexistent file logs a warning but doesn't crash.
        from sfb.agents.tiberius.train import build_config, parse_args

        args = parse_args([
            "--override-json", str(tmp_path / "missing.json"),
            "--lr", "1e-4",
            "--checkpoint-dir", str(tmp_path / "ckpts"),
        ])
        cfg = build_config(args)
        # lr unchanged because override file couldn't be read.
        assert cfg.learning_rate == pytest.approx(1e-4)
        assert cfg.prompt_variant is None

    def test_full_flywheel_round_trip(self, tmp_path):
        """Director emits action → AutoApplier writes JSON → train build_config
        reads JSON → resulting TrainingConfig has expected mutations."""
        # Step 1: Director-style action.
        applier = DirectorAutoApplier(output_root=tmp_path, dry_run=False)
        rep = applier.apply(
            _response(_prompt_revision(
                prompt_id="tactical",
                prompt_variant="v4_close_range_doctrine",
            )),
            current_stage_id="stage_X", iteration=3,
        )
        override_path = rep.delta.next_iter_override_path
        assert override_path is not None and override_path.exists()

        # Step 2: train.py reads it through its CLI.
        from sfb.agents.tiberius.train import build_config, parse_args

        args = parse_args([
            "--override-json", str(override_path),
            "--lr", "3e-4",
            "--checkpoint-dir", str(tmp_path / "ckpts"),
        ])
        cfg = build_config(args)

        # Step 3: behavior shifts as expected.
        assert cfg.prompt_id == "tactical"
        assert cfg.prompt_variant == "v4_close_range_doctrine"
        # lr_multiplier was null in this override → lr unchanged.
        assert cfg.learning_rate == pytest.approx(3e-4)


class TestEnrichedComplaintSynthesis:
    """Task 2 — synthesize_complaints_from_iteration enrichment."""

    def test_zero_brief_refresh_in_log_mints_brief_inadequate(self, tmp_path):
        from sfb.ml.director_advisor import synthesize_complaints_from_iteration

        log = tmp_path / "training_log.txt"
        # A training log with NO "Brief refreshed" lines — read-side wire is dead.
        log.write_text("PPO update step 100\nEvaluation at step 200: ...\n")

        complaints = synthesize_complaints_from_iteration(
            stage_id="2Q",
            iteration=2,
            win_rate=0.55,
            prev_win_rate=0.54,
            training_log_path=log,
        )
        kinds = {c.complaint_type for c in complaints}
        assert "brief_inadequate" in kinds

    def test_brief_refresh_present_no_specialist_dead_complaint(self, tmp_path):
        from sfb.ml.director_advisor import synthesize_complaints_from_iteration

        log = tmp_path / "training_log.txt"
        log.write_text(
            "Brief refreshed for agent_0 turn=1\n"
            "Brief refreshed for agent_1 turn=1\n"
        )

        complaints = synthesize_complaints_from_iteration(
            stage_id="2Q",
            iteration=2,
            win_rate=0.55,
            prev_win_rate=0.54,
            training_log_path=log,
        )
        kinds = {c.complaint_type for c in complaints}
        assert "brief_inadequate" not in kinds

    def test_missing_training_log_is_silent(self, tmp_path):
        from sfb.ml.director_advisor import synthesize_complaints_from_iteration

        # Pointing at a nonexistent log: scan skipped, no complaint minted.
        complaints = synthesize_complaints_from_iteration(
            stage_id="2Q",
            iteration=2,
            win_rate=0.55,
            prev_win_rate=0.54,
            training_log_path=tmp_path / "does_not_exist.txt",
        )
        kinds = {c.complaint_type for c in complaints}
        assert "brief_inadequate" not in kinds

    def test_dossier_dir_shift_mints_pattern_shift_complaint(self, tmp_path):
        from sfb.ml.director_advisor import synthesize_complaints_from_iteration

        # A dossier with a non-zero het_aggression number.
        dossier_dir = tmp_path / "dossiers" / "self_play_pool_v23"
        dossier_dir.mkdir(parents=True)
        stats = dossier_dir / "stats.json"
        stats.write_text(json.dumps({"het_aggression": 0.75}))

        complaints = synthesize_complaints_from_iteration(
            stage_id="2Q",
            iteration=2,
            win_rate=0.55,
            prev_win_rate=0.54,
            dossier_dir=tmp_path / "dossiers",
        )
        # The dossier scan emits a 'prediction_mismatch' complaint with
        # "opponent_pattern_shift" in the summary text.
        matching = [c for c in complaints
                    if "opponent_pattern_shift" in c.summary]
        assert len(matching) == 1
