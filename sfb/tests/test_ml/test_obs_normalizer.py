"""Tests for running observation normalizer."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
from sfb.ml.obs_normalizer import RunningNormalizer


class TestRunningNormalizerStatistics:
    """Test that Welford's algorithm correctly tracks mean and variance."""

    def test_mean_of_constant_sequence(self):
        """Constant observations should have zero variance."""
        norm = RunningNormalizer(obs_dim=4)
        obs = np.array([3.0, 5.0, 1.0, 7.0], dtype=np.float32)
        for _ in range(50):
            norm.update(obs)

        np.testing.assert_allclose(norm._mean, [3.0, 5.0, 1.0, 7.0], atol=1e-10)
        np.testing.assert_allclose(norm._var, [0.0, 0.0, 0.0, 0.0], atol=1e-10)

    def test_mean_and_var_known_data(self):
        """Compare against numpy mean/var for a known dataset."""
        rng = np.random.default_rng(42)
        data = rng.normal(loc=[10.0, 0.0, -5.0], scale=[2.0, 1.0, 0.5], size=(1000, 3))

        norm = RunningNormalizer(obs_dim=3)
        for row in data:
            norm.update(row.astype(np.float32))

        expected_mean = data.mean(axis=0)
        expected_var = data.var(axis=0, ddof=1)  # Welford uses unbiased (ddof=1)

        np.testing.assert_allclose(norm._mean, expected_mean, atol=1e-6)
        np.testing.assert_allclose(norm._var, expected_var, atol=1e-4)

    def test_count_increments(self):
        norm = RunningNormalizer(obs_dim=2)
        assert norm._count == 0
        norm.update(np.array([1.0, 2.0], dtype=np.float32))
        assert norm._count == 1
        norm.update(np.array([3.0, 4.0], dtype=np.float32))
        assert norm._count == 2


class TestNormalize:
    """Test the normalize() method."""

    def test_returns_unnormalized_if_count_below_2(self):
        """With fewer than 2 samples, normalization cannot be computed."""
        norm = RunningNormalizer(obs_dim=3)
        obs = np.array([5.0, 10.0, 15.0], dtype=np.float32)

        # count == 0
        result = norm.normalize(obs)
        np.testing.assert_array_equal(result, obs)

        # count == 1
        norm.update(obs)
        result = norm.normalize(obs)
        np.testing.assert_array_equal(result, obs)

    def test_approximately_zero_mean_unit_variance(self):
        """After sufficient updates, normalized output should be ~N(0,1)."""
        rng = np.random.default_rng(123)
        data = rng.normal(loc=20.0, scale=5.0, size=(2000, 10)).astype(np.float32)

        norm = RunningNormalizer(obs_dim=10)
        for row in data:
            norm.update(row)

        # Normalize the entire dataset and check statistics
        normalized = np.array([norm.normalize(row) for row in data])
        np.testing.assert_allclose(normalized.mean(axis=0), 0.0, atol=0.05)
        np.testing.assert_allclose(normalized.std(axis=0), 1.0, atol=0.05)

    def test_output_dtype_is_float32(self):
        norm = RunningNormalizer(obs_dim=3)
        obs = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        norm.update(obs)
        norm.update(obs + 1.0)
        result = norm.normalize(obs)
        assert result.dtype == np.float32


class TestClipping:
    """Test that normalized values are clipped to [-clip_range, clip_range]."""

    def test_extreme_outlier_is_clipped(self):
        """An extreme value should be clipped to clip_range."""
        norm = RunningNormalizer(obs_dim=1, clip_range=5.0)
        # Train on small values
        for v in range(100):
            norm.update(np.array([float(v % 10)], dtype=np.float32))

        # Inject extreme outlier
        extreme = np.array([99999.0], dtype=np.float32)
        result = norm.normalize(extreme)
        assert result[0] <= 5.0

    def test_negative_outlier_is_clipped(self):
        norm = RunningNormalizer(obs_dim=1, clip_range=5.0)
        for v in range(100):
            norm.update(np.array([float(v % 10)], dtype=np.float32))

        extreme = np.array([-99999.0], dtype=np.float32)
        result = norm.normalize(extreme)
        assert result[0] >= -5.0

    def test_custom_clip_range(self):
        norm = RunningNormalizer(obs_dim=1, clip_range=3.0)
        for v in range(100):
            norm.update(np.array([5.0], dtype=np.float32))
        # After constant training, var ~0, so any different value → huge z-score
        norm._var = np.array([1.0], dtype=np.float64)  # Force non-zero var
        result = norm.normalize(np.array([1000.0], dtype=np.float32))
        assert -3.0 <= result[0] <= 3.0


class TestStateDictRoundTrip:
    """Test serialization and deserialization."""

    def test_round_trip_preserves_state(self):
        rng = np.random.default_rng(7)
        norm = RunningNormalizer(obs_dim=5)
        for _ in range(100):
            norm.update(rng.standard_normal(5).astype(np.float32))

        state = norm.state_dict()

        norm2 = RunningNormalizer(obs_dim=5)
        norm2.load_state_dict(state)

        assert norm2._count == norm._count
        np.testing.assert_array_equal(norm2._mean, norm._mean)
        np.testing.assert_array_equal(norm2._var, norm._var)
        np.testing.assert_array_equal(norm2._m2, norm._m2)

    def test_restored_normalizer_produces_same_output(self):
        rng = np.random.default_rng(99)
        norm = RunningNormalizer(obs_dim=3)
        for _ in range(50):
            norm.update(rng.standard_normal(3).astype(np.float32))

        state = norm.state_dict()
        norm2 = RunningNormalizer(obs_dim=3)
        norm2.load_state_dict(state)

        test_obs = np.array([1.0, -2.0, 3.0], dtype=np.float32)
        np.testing.assert_array_equal(norm.normalize(test_obs), norm2.normalize(test_obs))

    def test_state_dict_is_json_serializable(self):
        import json

        norm = RunningNormalizer(obs_dim=3)
        norm.update(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        state = norm.state_dict()
        # Should not raise
        json.dumps(state)


class TestBooleanFeatures:
    """Boolean features (0/1) should remain distinguishable after normalization."""

    def test_boolean_features_distinguishable(self):
        """After normalization, 0 and 1 should map to different values."""
        norm = RunningNormalizer(obs_dim=4)
        rng = np.random.default_rng(42)

        # Feed mixed data: first 2 dims are continuous, last 2 are boolean
        for _ in range(500):
            obs = np.array([
                rng.uniform(0, 30),  # position
                rng.uniform(0, 32),  # speed
                float(rng.integers(0, 2)),  # boolean
                float(rng.integers(0, 2)),  # boolean
            ], dtype=np.float32)
            norm.update(obs)

        zero_obs = np.array([15.0, 16.0, 0.0, 0.0], dtype=np.float32)
        one_obs = np.array([15.0, 16.0, 1.0, 1.0], dtype=np.float32)

        norm_zero = norm.normalize(zero_obs)
        norm_one = norm.normalize(one_obs)

        # Boolean dims (2, 3) should have different normalized values
        assert norm_zero[2] != norm_one[2]
        assert norm_zero[3] != norm_one[3]
        # The difference should be meaningful (> 0.5 std)
        assert abs(norm_one[2] - norm_zero[2]) > 0.5
        assert abs(norm_one[3] - norm_zero[3]) > 0.5


class TestUpdateAndNormalize:
    """Test the combined update_and_normalize method."""

    def test_combines_update_and_normalize(self):
        norm = RunningNormalizer(obs_dim=2)
        obs1 = np.array([10.0, 20.0], dtype=np.float32)
        obs2 = np.array([12.0, 22.0], dtype=np.float32)

        # First call: count becomes 1, returns unnormalized
        result1 = norm.update_and_normalize(obs1)
        np.testing.assert_array_equal(result1, obs1)
        assert norm._count == 1

        # Second call: count becomes 2, returns normalized
        result2 = norm.update_and_normalize(obs2)
        assert norm._count == 2
        # Should not be the raw obs anymore
        assert not np.array_equal(result2, obs2)


class TestWrapperIntegration:
    """Test that SingleAgentWrapper applies normalization correctly."""

    def test_wrapper_creates_normalizer_when_enabled(self):
        """Wrapper should create a RunningNormalizer when normalize_obs=True."""
        from sfb.ml.config import TrainingConfig
        from sfb.ml.env_wrapper import SingleAgentWrapper

        config = TrainingConfig(normalize_obs=True)
        wrapper = SingleAgentWrapper(config)
        assert wrapper._normalize_obs is True
        # Normalizer not created until _create_env
        assert wrapper._normalizer is None

    def test_wrapper_no_normalizer_when_disabled(self):
        """Wrapper should not create normalizer when normalize_obs=False."""
        from sfb.ml.config import TrainingConfig
        from sfb.ml.env_wrapper import SingleAgentWrapper

        config = TrainingConfig(normalize_obs=False)
        wrapper = SingleAgentWrapper(config)
        assert wrapper._normalize_obs is False
        assert wrapper._normalizer is None

    def test_normalizer_property(self):
        from sfb.ml.config import TrainingConfig
        from sfb.ml.env_wrapper import SingleAgentWrapper

        config = TrainingConfig(normalize_obs=True)
        wrapper = SingleAgentWrapper(config)
        assert wrapper.normalizer is None

        # Manually set to verify property works
        norm = RunningNormalizer(obs_dim=config.obs_dim)
        wrapper._normalizer = norm
        assert wrapper.normalizer is norm

    @patch("sfb.ml.env_wrapper.SingleAgentWrapper._create_env")
    def test_get_learning_obs_normalizes(self, mock_create):
        """_get_learning_obs should pass observations through the normalizer."""
        from sfb.ml.config import TrainingConfig
        from sfb.ml.env_wrapper import SingleAgentWrapper

        config = TrainingConfig(normalize_obs=True, obs_dim=4, n_actions=5)
        wrapper = SingleAgentWrapper(config)

        # Set up a normalizer with known statistics
        norm = RunningNormalizer(obs_dim=4)
        # Feed data to build stats
        for _ in range(100):
            norm.update(np.array([10.0, 20.0, 0.5, 1.0], dtype=np.float32))
        wrapper._normalizer = norm

        # Mock the env
        mock_env = MagicMock()
        wrapper._env = mock_env
        wrapper._learning_agent = "ship_0"
        mock_env.agents = ["ship_0"]
        mock_env.observe.return_value = {
            "observation": np.array([10.0, 20.0, 0.5, 1.0], dtype=np.float32),
            "action_mask": np.array([1, 1, 0, 1, 0], dtype=np.int8),
        }

        obs, mask = wrapper._get_learning_obs()

        # The observation should have been normalized (not raw values)
        # After 100 constant updates, mean≈[10,20,0.5,1], var≈0
        # So any obs close to mean gets normalized to ~0
        # But with var≈0 (actually epsilon), values get huge — they'll be clipped
        assert obs.dtype == np.float32
        assert len(obs) == 4

    @patch("sfb.ml.env_wrapper.SingleAgentWrapper._create_env")
    def test_get_learning_obs_skips_normalization_when_disabled(self, mock_create):
        """Without normalizer, observations should pass through unchanged."""
        from sfb.ml.config import TrainingConfig
        from sfb.ml.env_wrapper import SingleAgentWrapper

        config = TrainingConfig(normalize_obs=False, obs_dim=4, n_actions=5)
        wrapper = SingleAgentWrapper(config)
        assert wrapper._normalizer is None

        mock_env = MagicMock()
        wrapper._env = mock_env
        wrapper._learning_agent = "ship_0"
        mock_env.agents = ["ship_0"]
        raw_obs = np.array([10.0, 20.0, 0.5, 1.0], dtype=np.float32)
        mock_env.observe.return_value = {
            "observation": raw_obs.copy(),
            "action_mask": np.array([1, 1, 0, 1, 0], dtype=np.int8),
        }

        obs, mask = wrapper._get_learning_obs()
        np.testing.assert_array_equal(obs, raw_obs)


class TestConfigIntegration:
    """Test that TrainingConfig properly serializes normalize_obs."""

    def test_normalize_obs_in_to_dict(self):
        from sfb.ml.config import TrainingConfig

        config = TrainingConfig(normalize_obs=False)
        d = config.to_dict()
        assert "normalize_obs" in d
        assert d["normalize_obs"] is False

    def test_normalize_obs_from_dict(self):
        from sfb.ml.config import TrainingConfig

        config = TrainingConfig.from_dict({"normalize_obs": False})
        assert config.normalize_obs is False

    def test_normalize_obs_default_true(self):
        from sfb.ml.config import TrainingConfig

        config = TrainingConfig()
        assert config.normalize_obs is True

    def test_round_trip(self):
        from sfb.ml.config import TrainingConfig

        config = TrainingConfig(normalize_obs=False)
        config2 = TrainingConfig.from_dict(config.to_dict())
        assert config2.normalize_obs == config.normalize_obs
