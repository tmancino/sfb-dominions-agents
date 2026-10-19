"""Tests for EAF posture oracle, training data generation, and pre-training."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from sfb.ml.eaf_templates import (
    EAF_TEMPLATES,
    N_POSTURES,
    Posture,
    resolve_posture,
)
from sfb.ml.eaf_trainer import (
    AGGRESSIVE,
    ALPHA_STRIKE,
    BALANCED,
    DEFENSIVE,
    EVASIVE,
    add_posture_noise,
    compute_oracle_posture,
)


def _make_snapshot(**overrides):
    """Create a mock ShipSnapshot with typical values."""
    defaults = {
        'warp_power': 20,
        'impulse_power': 4,
        'apr_power': 4,
        'battery': 4,
        'warp_power_max': 20,
        'impulse_power_max': 4,
        'apr_power_max': 4,
        'size_class': 3,
        'movement_cost': 1.0,
        'shield_cost_full': 2.0,
        'shield_cost_min': 1.0,
        'hull_remaining': 100,
        'hull_max': 100,
        'q': 10,
        'r': 10,
        'shield_1': 30, 'shield_1_max': 30,
        'shield_2': 30, 'shield_2_max': 30,
        'shield_3': 24, 'shield_3_max': 24,
        'shield_4': 24, 'shield_4_max': 24,
        'shield_5': 24, 'shield_5_max': 24,
        'shield_6': 30, 'shield_6_max': 30,
        'weapons_detail': [
            {'weapon_id': 'Phaser1-1', 'name': 'Phaser-1', 'operational': True, 'arc': 255, 'armed_mode': ''},
            {'weapon_id': 'Phaser1-2', 'name': 'Phaser-1', 'operational': True, 'arc': 255, 'armed_mode': ''},
            {'weapon_id': 'PhotonTorpedo-1', 'name': 'Photon Torpedo', 'operational': True, 'arc': 33, 'armed_mode': '', 'arming_turn': 2},
            {'weapon_id': 'PhotonTorpedo-2', 'name': 'Photon Torpedo', 'operational': True, 'arc': 33, 'armed_mode': '', 'arming_turn': 2},
        ],
    }
    defaults.update(overrides)
    ship = MagicMock()
    for k, v in defaults.items():
        setattr(ship, k, v)
    return ship


class TestOraclePostureSelection:
    """Test the oracle decision tree."""

    def test_crippled_returns_evasive(self):
        """Crippled ship (low hull) should always select EVASIVE."""
        own = _make_snapshot(hull_remaining=20, hull_max=100)
        enemy = _make_snapshot(q=15, r=10)
        assert compute_oracle_posture(np.zeros(164), own, enemy) == EVASIVE

    def test_crippled_low_power_returns_evasive(self):
        """Crippled ship (low power) should select EVASIVE."""
        own = _make_snapshot(warp_power=3, impulse_power=1, apr_power=0,
                             warp_power_max=20, impulse_power_max=4, apr_power_max=4)
        enemy = _make_snapshot(q=15, r=10)
        assert compute_oracle_posture(np.zeros(164), own, enemy) == EVASIVE

    def test_internal_damage_over_40pct_returns_defensive(self):
        """>40% internal damage (hull_pct < 0.60) -> DEFENSIVE.

        Threshold raised 25% -> 40% (task #93). 50% damage (hull 50/100)
        clears the new bar; 25-40% now falls through to range-based postures.
        """
        own = _make_snapshot(hull_remaining=50, hull_max=100)
        enemy = _make_snapshot(q=15, r=10)  # range ~5
        result = compute_oracle_posture(np.zeros(164), own, enemy)
        assert result == DEFENSIVE

    def test_close_range_armed_hw_returns_alpha_strike(self):
        """Close range with armed heavy weapons -> ALPHA_STRIKE."""
        own = _make_snapshot(q=12, r=10)  # range ~3 to enemy at 15,10
        enemy = _make_snapshot(q=15, r=10)
        result = compute_oracle_posture(np.zeros(164), own, enemy)
        assert result == ALPHA_STRIKE

    def test_medium_range_momentum_returns_aggressive(self):
        """Medium range with momentum -> AGGRESSIVE."""
        own = _make_snapshot(q=8, r=10)  # range ~7 to enemy at 15,10
        enemy = _make_snapshot(q=15, r=10)
        result = compute_oracle_posture(
            np.zeros(164), own, enemy,
            last_dmg_dealt=10.0, last_dmg_taken=5.0,
        )
        assert result == AGGRESSIVE

    def test_long_range_no_hw_returns_evasive(self):
        """Long range with no heavy weapons armed -> EVASIVE."""
        own = _make_snapshot(
            q=10, r=10,
            weapons_detail=[
                {'weapon_id': 'P1', 'name': 'Phaser-1', 'operational': True, 'arming_turn': 0},
            ],
        )
        enemy = _make_snapshot(q=35, r=10)  # range ~25
        result = compute_oracle_posture(np.zeros(164), own, enemy)
        assert result == EVASIVE

    def test_default_returns_balanced(self):
        """Default case (no special conditions, mid-game) -> BALANCED."""
        own = _make_snapshot(
            q=5, r=10,
            weapons_detail=[
                {'weapon_id': 'P1', 'name': 'Phaser-1', 'operational': True, 'arming_turn': 0},
            ],
        )
        enemy = _make_snapshot(q=20, r=10)  # range ~15, no HW
        result = compute_oracle_posture(np.zeros(164), own, enemy, turn=5)
        assert result == BALANCED

    def test_moderate_internal_damage_returns_defensive(self):
        """50% internal damage (> 40% threshold) -> DEFENSIVE.

        DEFENSIVE threshold was raised 25% -> 40% (task #93, 2026-05-27):
        ships with only 25-40% internal damage are still combat-effective and
        fall through to range-based postures. 50% damage clears the new bar.
        """
        own = _make_snapshot(
            q=5, r=10,
            hull_remaining=50, hull_max=100,  # 50% internal damage
            weapons_detail=[
                {'weapon_id': 'P1', 'name': 'Phaser-1', 'operational': True, 'arming_turn': 0},
            ],
        )
        enemy = _make_snapshot(q=20, r=10)
        result = compute_oracle_posture(np.zeros(164), own, enemy, turn=5)
        assert result == DEFENSIVE


class TestPostureNoise:
    """Test noise injection."""

    def test_noise_rate_zero_returns_same(self):
        """With 0% noise rate, posture is unchanged."""
        for p in range(N_POSTURES):
            assert add_posture_noise(p, noise_rate=0.0) == p

    def test_noise_stays_in_range(self):
        """With any noise, result stays in valid posture range."""
        for _ in range(100):
            for p in range(N_POSTURES):
                result = add_posture_noise(p, noise_rate=1.0)
                assert 0 <= result < N_POSTURES


class TestPostureResolveValidation:
    """Test each posture produces valid allocations with correct characteristics."""

    def test_alpha_strike_high_weapon_cost(self):
        """Alpha strike should have highest weapon allocation."""
        ship = _make_snapshot()
        alpha = resolve_posture(EAF_TEMPLATES[Posture.ALPHA_STRIKE], ship)
        balanced = resolve_posture(EAF_TEMPLATES[Posture.BALANCED], ship)

        alpha_hw = sum(v for k, v in alpha["allocations"].items()
                       if k.startswith("HW_") and isinstance(v, (int, float)))
        balanced_hw = sum(v for k, v in balanced["allocations"].items()
                         if k.startswith("HW_") and isinstance(v, (int, float)))
        assert alpha_hw >= balanced_hw, "Alpha strike should arm HW at overload cost"

    def test_evasive_highest_movement(self):
        """Evasive should allocate the most to movement."""
        ship = _make_snapshot()
        results = {}
        for i, template in enumerate(EAF_TEMPLATES):
            result = resolve_posture(template, ship)
            results[i] = result["allocations"].get("Movement", 0)

        assert results[Posture.EVASIVE] == max(results.values()), (
            f"Evasive movement ({results[Posture.EVASIVE]}) should be highest: {results}"
        )

    def test_defensive_has_ecm(self):
        """Defensive should have ECM allocated."""
        ship = _make_snapshot()
        result = resolve_posture(EAF_TEMPLATES[Posture.DEFENSIVE], ship)
        assert result["allocations"].get("ECM", 0) > 0, "Defensive should have ECM"

    def test_all_postures_within_budget(self):
        """Every posture must stay within power budget."""
        ship = _make_snapshot()
        base_power = 20 + 4 + 4  # warp + impulse + apr = 28
        for template in EAF_TEMPLATES:
            result = resolve_posture(template, ship)
            alloc = result["allocations"]
            btty_disch = alloc.get("BttyDisch", 0)
            total_spend = sum(
                v for k, v in alloc.items()
                if isinstance(v, (int, float)) and k != "BttyDisch"
            )
            total_power = base_power + btty_disch
            assert total_spend <= total_power, (
                f"{template.name}: spent {total_spend} > {total_power}"
            )


class TestTrainingDataFormat:
    """Test JSONL output format validation."""

    def test_jsonl_row_structure(self):
        """Verify expected keys in a training sample."""
        sample = {
            "obs": [0.0] * 164,
            "posture_label": 2,
            "power_util": 0.85,
            "hw_armed": True,
            "range": 12,
            "turn": 3,
            "ship": "fed",
        }
        # Verify all required keys present
        assert len(sample["obs"]) == 164
        assert 0 <= sample["posture_label"] < 5
        assert 0.0 <= sample["power_util"] <= 1.0
        assert isinstance(sample["hw_armed"], bool)
        assert sample["range"] > 0
        assert sample["turn"] >= 1
        assert sample["ship"] in ("fed", "kli")

    def test_jsonl_roundtrip(self):
        """JSONL row survives JSON serialization."""
        sample = {
            "obs": list(np.random.randn(164).astype(float)),
            "posture_label": 1,
            "power_util": 0.72,
            "hw_armed": False,
            "range": 8,
            "turn": 2,
            "ship": "kli",
        }
        line = json.dumps(sample)
        recovered = json.loads(line)
        assert recovered["posture_label"] == 1
        assert len(recovered["obs"]) == 164


class TestEAFPretrainDataLoading:
    """Test the pre-training data loader."""

    def test_load_valid_jsonl(self):
        """Load a valid JSONL file."""
        from sfb.agents.tiberius.eaf_pretrain import OBS_DIM, load_jsonl

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            for i in range(20):
                row = {
                    "obs": [float(x) for x in np.random.randn(OBS_DIM)],
                    "posture_label": i % 5,
                    "power_util": 0.5 + 0.1 * (i % 5),
                }
                f.write(json.dumps(row) + "\n")
            path = f.name

        obs, labels, power = load_jsonl(path)
        assert obs.shape == (20, OBS_DIM)
        assert labels.shape == (20,)
        assert power.shape == (20,)
        assert set(labels.tolist()) == {0, 1, 2, 3, 4}
        Path(path).unlink()

    def test_load_skips_invalid_rows(self):
        """Invalid rows are skipped gracefully."""
        from sfb.agents.tiberius.eaf_pretrain import OBS_DIM, load_jsonl

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            # Valid row
            f.write(json.dumps({
                "obs": [0.0] * OBS_DIM,
                "posture_label": 2,
            }) + "\n")
            # Invalid: wrong obs length
            f.write(json.dumps({
                "obs": [0.0] * 100,
                "posture_label": 1,
            }) + "\n")
            # Invalid: missing label
            f.write(json.dumps({
                "obs": [0.0] * OBS_DIM,
            }) + "\n")
            # Invalid: bad JSON
            f.write("not json\n")
            path = f.name

        obs, labels, _ = load_jsonl(path)
        assert len(obs) == 1  # only 1 valid row
        Path(path).unlink()

    def test_load_empty_raises(self):
        """Empty file raises ValueError."""
        from sfb.ml.eaf_pretrain import load_jsonl

        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write("")
            path = f.name

        with pytest.raises(ValueError, match="No valid training samples"):
            load_jsonl(path)
        Path(path).unlink()


class TestEAFPretrainLoop:
    """Test pre-training loop runs without errors."""

    @pytest.fixture
    def training_data(self, tmp_path):
        """Generate minimal training data JSONL."""
        from sfb.agents.tiberius.eaf_pretrain import OBS_DIM
        path = tmp_path / "eaf_test.jsonl"
        with open(path, 'w') as f:
            for i in range(100):
                obs = np.random.randn(OBS_DIM).tolist()
                label = i % 5
                power_util = 0.5 + 0.1 * label
                f.write(json.dumps({
                    "obs": obs,
                    "posture_label": label,
                    "power_util": power_util,
                }) + "\n")
        return str(path)

    def test_training_runs_1_epoch(self, training_data, tmp_path):
        """Pre-training loop completes 1 epoch without error."""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")

        from sfb.ml.eaf_pretrain import train_eaf_head

        output = str(tmp_path / "test_eaf.pt")
        result = train_eaf_head(
            data_path=training_data,
            epochs=1,
            lr=1e-3,
            batch_size=32,
            output_path=output,
        )

        assert result["test_accuracy"] >= 0.0
        assert result["best_epoch"] >= 1
        assert Path(output).exists()

    def test_checkpoint_has_required_keys(self, training_data, tmp_path):
        """Saved checkpoint has all required keys."""
        try:
            import torch
        except ImportError:
            pytest.skip("PyTorch not installed")

        from sfb.ml.eaf_pretrain import train_eaf_head

        output = str(tmp_path / "test_eaf.pt")
        train_eaf_head(
            data_path=training_data,
            epochs=2,
            batch_size=32,
            output_path=output,
        )

        checkpoint = torch.load(output, map_location="cpu", weights_only=False)
        assert "eaf_head_state_dict" in checkpoint
        assert "encoder_state_dict" in checkpoint
        assert "policy_state_dict" in checkpoint
        assert "best_test_accuracy" in checkpoint
        assert "class_distribution" in checkpoint
        assert "training_samples" in checkpoint
        assert checkpoint["head_name"] == "eaf"
        assert checkpoint["n_posture_classes"] == 5


class TestEAFPretrainObsDimFlexibility:
    """Regression tests for the 2026-05-27 obs_dim schema fix.

    Pretrainers used to hard-code obs_dim=168 (v17 era) and reject every
    row produced by the current env (_OBS_DIM_1V1=187). The new loader
    accepts any obs width, locks it from the first valid row, and
    propagates that width into the TiberiusAgent it instantiates.
    """

    @pytest.mark.parametrize("obs_dim", [168, 184, 187, 190, 199])
    def test_load_jsonl_accepts_any_obs_dim(self, obs_dim, tmp_path):
        """load_jsonl auto-detects obs_dim from the first row."""
        from sfb.agents.tiberius.eaf_pretrain import load_jsonl

        path = tmp_path / f"eaf_obsdim_{obs_dim}.jsonl"
        with open(path, "w") as f:
            for i in range(20):
                row = {
                    "obs": list(np.random.randn(obs_dim).astype(float)),
                    "posture_label": i % 5,
                    "power_util": 0.5,
                }
                f.write(json.dumps(row) + "\n")

        observations, labels, _ = load_jsonl(str(path))
        assert observations.shape == (20, obs_dim), (
            f"Expected obs width {obs_dim}, got {observations.shape}"
        )
        assert labels.shape == (20,)

    def test_load_jsonl_rejects_inconsistent_widths(self, tmp_path):
        """Rows whose obs width differs from the first valid row are skipped."""
        from sfb.agents.tiberius.eaf_pretrain import load_jsonl

        path = tmp_path / "eaf_mixed.jsonl"
        with open(path, "w") as f:
            # First row locks obs_dim = 187
            for _ in range(5):
                f.write(json.dumps({
                    "obs": [0.0] * 187,
                    "posture_label": 0,
                }) + "\n")
            # These rows have 168-wide obs and should be skipped
            for _ in range(10):
                f.write(json.dumps({
                    "obs": [0.0] * 168,
                    "posture_label": 1,
                }) + "\n")

        observations, labels, _ = load_jsonl(str(path))
        assert observations.shape == (5, 187)
        assert (labels == 0).all()

    def test_train_eaf_head_runs_at_runtime_obs_dim(self, tmp_path):
        """Pretraining loop accepts data at the current env's obs_dim (187)."""
        try:
            import torch  # noqa: F401
        except ImportError:
            pytest.skip("PyTorch not installed")

        from sfb.agents.tiberius.eaf_pretrain import train_eaf_head

        # Build synthetic data at 187 dims (current _OBS_DIM_1V1).
        data_path = tmp_path / "eaf_187.jsonl"
        with open(data_path, "w") as f:
            for i in range(80):
                row = {
                    "obs": list(np.random.randn(187).astype(float)),
                    "posture_label": i % 5,
                    "power_util": 0.4 + 0.1 * (i % 5),
                }
                f.write(json.dumps(row) + "\n")

        out = tmp_path / "eaf_187.pt"
        result = train_eaf_head(
            data_path=str(data_path),
            epochs=1,
            batch_size=16,
            output_path=str(out),
        )
        assert result["test_accuracy"] >= 0.0
        assert out.exists()

        import torch
        ckpt = torch.load(out, map_location="cpu", weights_only=False)
        assert ckpt["obs_dim"] == 187, (
            f"Checkpoint obs_dim should reflect data width, got {ckpt['obs_dim']}"
        )
