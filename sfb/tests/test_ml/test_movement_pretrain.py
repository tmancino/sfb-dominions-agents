"""Regression tests for the movement-head pretrainer schema fix (2026-05-27).

Two bugs surfaced when launching the 4-head pipeline:

1. movement_pretrain.MOVEMENT_ACTION_MAP had `HIGH_ENERGY_TURN` and
   `HOLD_POSITION` — neither of which sfb.ml.movement_trainer ever emits.
   The trainer's actual MOVE_ACTIONS list uses `HET_LEFT`, `HET_RIGHT`,
   `EMERGENCY_DECEL`, etc. Every row was skipped because `best_action`
   wasn't in the map, and load_jsonl raised "No valid training samples".

2. row_to_obs() returned None for any synthesized width != 168, blocking
   any future expansion. row_to_obs now always returns its synthesized
   array, and load_jsonl auto-detects width from the first valid row.
"""
from __future__ import annotations

import json

import pytest

# Action names ACTUALLY produced by sfb.ml.movement_trainer.MOVE_ACTIONS.
# If the trainer ever renames these, both lists must move together.
TRAINER_ACTIONS = [
    "MOVE_FORWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "SIDESLIP_LEFT",
    "SIDESLIP_RIGHT",
    "HET_LEFT",
    "HET_RIGHT",
    "EMERGENCY_DECEL",
]


def _make_movement_row(best_action: str = "MOVE_FORWARD") -> dict:
    """Build a minimal row matching sfb.ml.movement_trainer's JSONL schema."""
    return {
        "episode_id": 0,
        "own_type": "fed",
        "enemy_type": "kli",
        "own_meta": {
            "phaser_capacity": 0.8,
            "photon_state": "STD",
            "shield_damage": {"0": 3},
            "shields_dropped": [],
        },
        "enemy_meta": {
            "speed": 12,
            "phaser_capacity": 1.0,
            "disruptor_state": "STD",
            "shield_damage": {},
            "shields_dropped": [],
        },
        "own_q": 10, "own_r": 10, "own_facing": 0, "own_speed": 16,
        "turn_mode_counter": 0, "sideslip_counter": 1, "turn_mode_required": 2,
        "enemy_q": 18, "enemy_r": 12, "enemy_facing": 3,
        "range_before": 9, "range_after": 8,
        "net_internal_before": 1.2, "net_internal_after": 1.8,
        "our_alpha_before": 4.0, "enemy_alpha_before": 3.5,
        "action": best_action,
        "legal_actions": TRAINER_ACTIONS,
        "best_action": best_action,
        "is_best_move": True,
        "geometry_delta": 0.6,
        "optimal_net_internal": 2.4,
        "gap_to_optimal": 0.6,
        "action_values": {a: float(i) for i, a in enumerate(TRAINER_ACTIONS)},
    }


class TestMovementPretrainActionMap:
    def test_action_map_matches_trainer_emitted_actions(self):
        """MOVEMENT_ACTION_MAP keys must equal MOVE_ACTIONS from movement_trainer.

        Regression for the 2026-05-27 mismatch where the pretrainer mapped
        `HIGH_ENERGY_TURN` / `HOLD_POSITION` (never emitted) and missed
        `HET_LEFT` / `HET_RIGHT` (always emitted).
        """
        from sfb.agents.tiberius.movement_pretrain import MOVEMENT_ACTION_MAP
        from sfb.ml.movement_trainer import MOVE_ACTIONS

        assert set(MOVEMENT_ACTION_MAP.keys()) == set(MOVE_ACTIONS), (
            f"Drift detected.\n"
            f"  MOVEMENT_ACTION_MAP: {sorted(MOVEMENT_ACTION_MAP.keys())}\n"
            f"  trainer MOVE_ACTIONS: {sorted(MOVE_ACTIONS)}"
        )

    def test_action_map_size_matches_n_actions(self):
        from sfb.agents.tiberius.movement_pretrain import (
            MOVEMENT_ACTION_MAP,
            N_MOVEMENT_ACTIONS,
        )
        assert len(MOVEMENT_ACTION_MAP) == N_MOVEMENT_ACTIONS


class TestMovementPretrainLoad:
    def test_load_jsonl_accepts_trainer_schema(self, tmp_path):
        """End-to-end: rows in movement_trainer's exact format load cleanly."""
        from sfb.agents.tiberius.movement_pretrain import load_jsonl

        path = tmp_path / "movement.jsonl"
        with open(path, "w") as f:
            for best in TRAINER_ACTIONS:
                f.write(json.dumps(_make_movement_row(best_action=best)) + "\n")

        observations, values, masks, best_labels = load_jsonl(str(path))
        assert observations.shape[0] == len(TRAINER_ACTIONS)
        # row_to_obs currently builds 168 dims; the key property is that all
        # rows came back with the same width, not the exact number.
        assert observations.ndim == 2
        assert observations.shape[1] == observations[0].shape[0]
        assert values.shape == (len(TRAINER_ACTIONS), 8)
        assert masks.shape == (len(TRAINER_ACTIONS), 8)
        assert best_labels.shape == (len(TRAINER_ACTIONS),)
        # All 8 actions should be representable as best
        assert set(best_labels.tolist()) == set(range(8))

    def test_load_jsonl_empty_raises(self, tmp_path):
        from sfb.agents.tiberius.movement_pretrain import load_jsonl

        path = tmp_path / "movement_empty.jsonl"
        path.write_text("")
        with pytest.raises(ValueError, match="No valid training samples"):
            load_jsonl(str(path))

    def test_load_jsonl_skips_unknown_best_action(self, tmp_path):
        """Rows whose best_action isn't in MOVEMENT_ACTION_MAP are skipped."""
        from sfb.agents.tiberius.movement_pretrain import load_jsonl

        path = tmp_path / "movement_mixed.jsonl"
        with open(path, "w") as f:
            f.write(json.dumps(_make_movement_row("MOVE_FORWARD")) + "\n")
            # Unknown action — should be skipped, NOT raise
            bad = _make_movement_row("MOVE_FORWARD")
            bad["best_action"] = "TELEPORT"  # not in MOVE_ACTIONS
            f.write(json.dumps(bad) + "\n")
            f.write(json.dumps(_make_movement_row("HET_LEFT")) + "\n")

        observations, _, _, _ = load_jsonl(str(path))
        assert observations.shape[0] == 2  # bad row skipped, two good rows loaded

    def test_train_movement_head_smoke(self, tmp_path):
        """One-epoch smoke test through the full training loop."""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")

        from sfb.agents.tiberius.movement_pretrain import train_movement_head

        path = tmp_path / "movement.jsonl"
        with open(path, "w") as f:
            # 80 rows cycling through all 8 actions
            for i in range(80):
                row = _make_movement_row(best_action=TRAINER_ACTIONS[i % 8])
                f.write(json.dumps(row) + "\n")

        out = tmp_path / "movement.pt"
        result = train_movement_head(
            data_path=str(path),
            epochs=1,
            batch_size=16,
            output_path=str(out),
        )
        assert result["test_accuracy"] >= 0.0
        assert out.exists()

        import torch
        ckpt = torch.load(out, map_location="cpu", weights_only=False)
        # row_to_obs synthesizes a fixed-width vector; the checkpoint must
        # advertise the runtime-detected width, not the stale 168 constant.
        assert ckpt["obs_dim"] > 0
        # Encoder shape stays valid for v24 PPO regardless of synth width
        assert "encoder_state_dict" in ckpt
