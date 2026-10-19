"""Tests for scripts/director_review.py — the pending-overrides reviewer.

Operator-facing CLI; covers load/save round-trips, filtering, dismiss
semantics (one + all), and rendering (text + json). The CLI shells
out via main() — invoked here directly with argv lists.
"""
from __future__ import annotations

import importlib.util
import json
import uuid
from pathlib import Path

# The script isn't a regular package module — load it directly so we
# don't have to make scripts/ importable globally.
_SCRIPT = (
    Path(__file__).resolve().parent.parent.parent
    / "scripts" / "director_review.py"
)
_spec = importlib.util.spec_from_file_location("director_review", _SCRIPT)
assert _spec and _spec.loader
director_review = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(director_review)


def _action_entry(*, stage="stage_X", kind="brief_amendment_propose",
                  priority="medium", action_id=None, **extra) -> dict:
    """Build a queue entry matching the applier's persistence schema."""
    return {
        "applied_at_iter": extra.get("applied_at_iter", 0),
        "stage_id": stage,
        "action": {
            "action_id": action_id or str(uuid.uuid4()),
            "kind": kind,
            "summary": extra.get("summary", f"test {kind}"),
            "target": extra.get("target", stage),
            "rationale": extra.get("rationale", "test rationale"),
            "parameters": extra.get("parameters", {}),
            "priority": priority,
            "related_pattern_keys": [],
        },
    }


def _write_queue(tmp_path: Path, entries: list[dict]) -> Path:
    path = tmp_path / "pending_curriculum_overrides.json"
    path.write_text(json.dumps({"actions": entries}, indent=2),
                    encoding="utf-8")
    return path


class TestLoadSave:
    def test_load_missing_file_returns_empty(self, tmp_path):
        assert director_review.load_queue(tmp_path) == []

    def test_load_existing_returns_entries(self, tmp_path):
        _write_queue(tmp_path, [_action_entry()])
        actions = director_review.load_queue(tmp_path)
        assert len(actions) == 1

    def test_save_roundtrip_via_atomic_rename(self, tmp_path):
        entries = [_action_entry(), _action_entry(stage="stage_Y")]
        director_review.save_queue(tmp_path, entries)
        path = tmp_path / "pending_curriculum_overrides.json"
        assert path.exists()
        # Re-load → same content.
        loaded = director_review.load_queue(tmp_path)
        assert len(loaded) == 2


class TestFilter:
    def test_filter_by_stage(self, tmp_path):
        entries = [
            _action_entry(stage="A"),
            _action_entry(stage="B"),
            _action_entry(stage="A"),
        ]
        out = director_review.filter_actions(entries, stage="A")
        assert len(out) == 2
        assert all(e["stage_id"] == "A" for e in out)

    def test_filter_by_kind(self, tmp_path):
        entries = [
            _action_entry(kind="brief_amendment_propose"),
            _action_entry(kind="lora_train_request"),
            _action_entry(kind="brief_amendment_propose"),
        ]
        out = director_review.filter_actions(entries, kind="lora_train_request")
        assert len(out) == 1
        assert out[0]["action"]["kind"] == "lora_train_request"

    def test_filter_by_priority(self):
        entries = [
            _action_entry(priority="high"),
            _action_entry(priority="medium"),
            _action_entry(priority="high"),
        ]
        out = director_review.filter_actions(entries, priority="high")
        assert len(out) == 2


class TestDismiss:
    def test_dismiss_by_id_removes_matching(self):
        target = _action_entry(action_id="abc-123")
        other = _action_entry(action_id="other-456")
        new, found = director_review.dismiss_by_id([target, other], "abc-123")
        assert found is True
        assert len(new) == 1
        assert new[0]["action"]["action_id"] == "other-456"

    def test_dismiss_by_id_missing_returns_false(self):
        e = _action_entry(action_id="abc-123")
        new, found = director_review.dismiss_by_id([e], "ghost")
        assert found is False
        assert len(new) == 1


class TestRendering:
    def test_render_text_empty_says_empty(self):
        out = director_review.render_text([])
        assert "empty" in out.lower()

    def test_render_text_groups_by_stage(self):
        out = director_review.render_text([
            _action_entry(stage="stage_A"),
            _action_entry(stage="stage_B"),
            _action_entry(stage="stage_A"),
        ])
        assert "stage_A" in out
        assert "stage_B" in out
        # Two A entries → "(2 action(s))" appears
        assert "(2 action(s))" in out

    def test_render_text_orders_priority_high_first_within_stage(self):
        # Two entries on the same stage — high should appear before low.
        out = director_review.render_text([
            _action_entry(stage="A", priority="low",
                          summary="LOW-PRI ITEM",
                          kind="brief_amendment_propose"),
            _action_entry(stage="A", priority="high",
                          summary="HIGH-PRI ITEM",
                          kind="brief_amendment_propose"),
        ])
        # In the rendered string, HIGH-PRI should appear before LOW-PRI.
        idx_high = out.index("HIGH-PRI ITEM")
        idx_low = out.index("LOW-PRI ITEM")
        assert idx_high < idx_low

    def test_render_json_round_trip(self):
        entries = [_action_entry(), _action_entry()]
        out = director_review.render_json(entries)
        parsed = json.loads(out)
        assert "actions" in parsed
        assert len(parsed["actions"]) == 2


class TestCLI:
    def test_default_renders_text(self, tmp_path, capsys):
        _write_queue(tmp_path, [_action_entry()])
        rc = director_review.main([
            "--output-root", str(tmp_path),
        ])
        assert rc == 0
        captured = capsys.readouterr()
        assert "PENDING DIRECTOR OVERRIDES" in captured.out

    def test_json_format(self, tmp_path, capsys):
        _write_queue(tmp_path, [_action_entry()])
        rc = director_review.main([
            "--output-root", str(tmp_path), "--format", "json",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert len(parsed["actions"]) == 1

    def test_dismiss_one(self, tmp_path, capsys):
        _write_queue(tmp_path, [
            _action_entry(action_id="a-1"),
            _action_entry(action_id="a-2"),
        ])
        rc = director_review.main([
            "--output-root", str(tmp_path),
            "--dismiss", "a-1",
        ])
        assert rc == 0
        # Queue now has only a-2.
        remaining = director_review.load_queue(tmp_path)
        assert len(remaining) == 1
        assert remaining[0]["action"]["action_id"] == "a-2"

    def test_dismiss_missing_returns_nonzero(self, tmp_path, capsys):
        _write_queue(tmp_path, [_action_entry(action_id="a-1")])
        rc = director_review.main([
            "--output-root", str(tmp_path),
            "--dismiss", "does-not-exist",
        ])
        assert rc == 1

    def test_dismiss_all_clears_queue(self, tmp_path, capsys):
        _write_queue(tmp_path, [_action_entry(), _action_entry()])
        rc = director_review.main([
            "--output-root", str(tmp_path),
            "--dismiss-all",
        ])
        assert rc == 0
        assert director_review.load_queue(tmp_path) == []

    def test_stage_filter_applied(self, tmp_path, capsys):
        _write_queue(tmp_path, [
            _action_entry(stage="A", summary="A_ENTRY_TEXT"),
            _action_entry(stage="B", summary="B_ENTRY_TEXT"),
        ])
        rc = director_review.main([
            "--output-root", str(tmp_path),
            "--stage", "A",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "A_ENTRY_TEXT" in out
        assert "B_ENTRY_TEXT" not in out
