"""Tests for trajectory predictor model and input builder."""
from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sfb.ml.engagement_solver import make_fed_ca, make_klingon_d7
from sfb.ml.trajectory_predictor import (
    INPUT_DIM,
    PREDICTION_HORIZONS,
    HorizonPrediction,
    TrajectoryInput,
    TrajectoryPrediction,
    TrajectoryPredictor,
    build_trajectory_input,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def model():
    """Fresh TrajectoryPredictor with default params."""
    return TrajectoryPredictor()


@pytest.fixture
def sample_input():
    """A TrajectoryInput with non-trivial values."""
    return TrajectoryInput(
        own_pos_q=0.3, own_pos_r=0.4, own_facing=0.2,
        own_speed=0.5, own_turn_mode_hexes=0.25, own_turn_mode_counter=0.125,
        own_impulse=0.15, own_is_fed=1.0, own_is_d7=0.0,
        own_shield_facing_enemy_ratio=0.8, own_shield_weakest_ratio=0.6,
        own_enemy_bearing=0.4, own_sideslip_counter=0.0, own_hexes_moved=0.1,
        enemy_pos_q=0.5, enemy_pos_r=0.5, enemy_facing=0.6,
        enemy_speed=0.375, enemy_turn_mode_hexes=0.25, enemy_turn_mode_counter=0.0,
        enemy_impulse=0.15, enemy_is_fed=0.0, enemy_is_d7=1.0,
        enemy_shield_facing_enemy_ratio=0.7, enemy_shield_weakest_ratio=0.5,
        enemy_enemy_bearing=0.8, enemy_sideslip_counter=0.0, enemy_hexes_moved=0.2,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestModelShape:
    """Test forward pass output shapes."""

    def test_model_shape(self, model):
        """Batch of 4 through forward — verify position, facing_logits, confidence shapes."""
        x = torch.randn(4, INPUT_DIM)
        out = model(x)

        assert out["position"].shape == (4, 4, 2), (
            f"Expected position (4, 4, 2), got {out['position'].shape}"
        )
        # facing_logits: (batch, n_horizons, n_facings) = (4, 4, 6)
        assert out["facing_logits"].shape == (4, 4, 6), (
            f"Expected facing_logits (4, 4, 6), got {out['facing_logits'].shape}"
        )
        assert out["confidence"].shape == (4, 4), (
            f"Expected confidence (4, 4), got {out['confidence'].shape}"
        )


class TestSinglePredict:
    """Test the convenience predict() method."""

    def test_single_predict(self, model, sample_input):
        """predict() should return TrajectoryPrediction with 4 HorizonPredictions."""
        pred = model.predict(sample_input)

        assert isinstance(pred, TrajectoryPrediction)
        assert pred.n_horizons == 4
        assert len(pred.horizons) == 4

        for hp in pred.horizons:
            assert isinstance(hp, HorizonPrediction)
            assert isinstance(hp.delta_q, float)
            assert isinstance(hp.delta_r, float)
            assert len(hp.facing_probs) == 6
            assert 0 <= hp.predicted_facing <= 5

    def test_facing_softmax(self, model, sample_input):
        """Facing probabilities in each horizon should sum to ~1.0."""
        pred = model.predict(sample_input)

        for hp in pred.horizons:
            prob_sum = sum(hp.facing_probs)
            assert abs(prob_sum - 1.0) < 1e-5, (
                f"Facing probs sum to {prob_sum}, expected ~1.0"
            )
            for p in hp.facing_probs:
                assert p >= 0.0, f"Negative facing probability: {p}"

    def test_confidence_range(self, model, sample_input):
        """Confidence values should be finite and positive (exp of log-variance)."""
        pred = model.predict(sample_input)

        for hp in pred.horizons:
            assert not math.isnan(hp.confidence), "Confidence is NaN"
            assert not math.isinf(hp.confidence), "Confidence is inf"
            assert hp.confidence > 0.0, f"Confidence must be positive, got {hp.confidence}"


class TestKnownStationary:
    """Ships at speed 0 should predict near-zero deltas."""

    def test_known_stationary(self):
        """Two ships at speed 0 — all horizons should predict delta near 0."""
        own = make_fed_ca(q=15, r=15, facing=0)
        own.speed = 0
        enemy = make_klingon_d7(q=20, r=15, facing=3)
        enemy.speed = 0

        inp = build_trajectory_input(own, enemy, impulse=1)
        model = TrajectoryPredictor()
        pred = model.predict(inp)

        # With an untrained model the deltas won't be exactly 0, but they
        # should be small since the initial weights are near-zero for position head.
        for hp in pred.horizons:
            assert abs(hp.delta_q) < 5.0, f"Stationary delta_q too large: {hp.delta_q}"
            assert abs(hp.delta_r) < 5.0, f"Stationary delta_r too large: {hp.delta_r}"


class TestBuildTrajectoryInput:
    """Test build_trajectory_input from ShipState objects."""

    def test_build_trajectory_input(self):
        """Build from ShipState objects — verify 28 dims, reasonable range."""
        own = make_fed_ca(q=10, r=10, facing=0)
        enemy = make_klingon_d7(q=15, r=15, facing=3)

        inp = build_trajectory_input(own, enemy, impulse=5)
        arr = inp.to_numpy()

        assert arr.shape == (28,), f"Expected 28 dims, got {arr.shape}"
        assert np.all(np.isfinite(arr)), "Input contains non-finite values"
        # Normalized values should be in a reasonable range
        assert np.all(np.abs(arr) <= 2.0), (
            f"Values outside expected range: max abs = {np.abs(arr).max()}"
        )

    def test_build_trajectory_input_type_encoding(self):
        """fed_ca should get [1,0] and d7 should get [0,1] for ship type."""
        own = make_fed_ca(q=10, r=10, facing=0)
        enemy = make_klingon_d7(q=15, r=15, facing=3)

        inp = build_trajectory_input(
            own, enemy, impulse=5, ship_type="fed_ca", enemy_ship_type="d7"
        )

        # own_is_fed (dim 7), own_is_d7 (dim 8)
        assert inp.own_is_fed == 1.0
        assert inp.own_is_d7 == 0.0
        # enemy_is_fed (dim 21), enemy_is_d7 (dim 22)
        assert inp.enemy_is_fed == 0.0
        assert inp.enemy_is_d7 == 1.0


class TestComputeLoss:
    """Test the multi-task loss computation."""

    def test_compute_loss(self, model):
        """Forward pass + compute_loss — verify loss dict keys and positive values."""
        batch = 8
        x = torch.randn(batch, INPUT_DIM)
        predictions = model(x)

        targets = {
            "position": torch.randn(batch, 4, 2),
            "facing": torch.randint(0, 6, (batch, 4)),
        }

        loss_dict = model.compute_loss(predictions, targets)

        assert "total" in loss_dict
        assert "position" in loss_dict
        assert "facing" in loss_dict
        assert "confidence" in loss_dict

        for key, val in loss_dict.items():
            assert val.item() > 0.0, f"Loss '{key}' should be > 0, got {val.item()}"
            assert not math.isnan(val.item()), f"Loss '{key}' is NaN"
            assert not math.isinf(val.item()), f"Loss '{key}' is inf"


class TestConstants:
    """Test module-level constants."""

    def test_prediction_horizons_constant(self):
        """PREDICTION_HORIZONS should be [4, 8, 12, 16]."""
        assert PREDICTION_HORIZONS == [4, 8, 12, 16]

    def test_input_dim_constant(self):
        """INPUT_DIM should be 28."""
        assert INPUT_DIM == 28


class TestDeterministicOutput:
    """Test that the same input produces the same output."""

    def test_deterministic_output(self, model, sample_input):
        """Same input twice should yield identical outputs (within float tolerance)."""
        model.eval()

        pred1 = model.predict(sample_input)
        pred2 = model.predict(sample_input)

        for h1, h2 in zip(pred1.horizons, pred2.horizons):
            assert abs(h1.delta_q - h2.delta_q) < 1e-6, (
                f"delta_q mismatch: {h1.delta_q} vs {h2.delta_q}"
            )
            assert abs(h1.delta_r - h2.delta_r) < 1e-6, (
                f"delta_r mismatch: {h1.delta_r} vs {h2.delta_r}"
            )
            assert h1.predicted_facing == h2.predicted_facing
            assert abs(h1.confidence - h2.confidence) < 1e-6
            for p1, p2 in zip(h1.facing_probs, h2.facing_probs):
                assert abs(p1 - p2) < 1e-6
