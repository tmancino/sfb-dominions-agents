"""Tests for BaseAlgorithm interface and algorithm registry."""
from __future__ import annotations

import numpy as np
import pytest
from sfb.ml.algorithms import get_algorithm, list_algorithms, register
from sfb.ml.algorithms.base import BaseAlgorithm

# ─────────────────────────────────────────────────────────────────────────────
# Minimal concrete implementation for testing the abstract interface
# ─────────────────────────────────────────────────────────────────────────────


class _DummyAlgorithm(BaseAlgorithm):
    """Trivial implementation: always picks action 0."""

    name = "_dummy"

    def __init__(self):
        self._steps = 0
        self._updates = 0

    def select_action(self, obs, mask):
        legal = np.where(mask.astype(bool))[0]
        return int(legal[0]) if len(legal) > 0 else 0

    def store_transition(self, obs, action, reward, next_obs, done, mask, next_mask):
        self._steps += 1

    def update(self):
        self._updates += 1
        return {"dummy_loss": 0.0}

    def save(self, path):
        pass

    def load(self, path):
        pass

    @property
    def total_steps(self):
        return self._steps

    @property
    def total_updates(self):
        return self._updates


class TestBaseAlgorithmInterface:
    def test_select_action_returns_legal(self):
        algo = _DummyAlgorithm()
        mask = np.zeros(10, dtype=bool)
        mask[3] = True
        mask[7] = True
        action = algo.select_action(np.zeros(8), mask)
        assert mask[action]

    def test_store_transition_increments_steps(self):
        algo = _DummyAlgorithm()
        obs = np.zeros(8, dtype=np.float32)
        mask = np.ones(4, dtype=bool)
        algo.store_transition(obs, 0, 1.0, obs, False, mask, mask)
        assert algo.total_steps == 1

    def test_update_returns_dict(self):
        algo = _DummyAlgorithm()
        metrics = algo.update()
        assert isinstance(metrics, dict)

    def test_repr_includes_class_name(self):
        algo = _DummyAlgorithm()
        assert "_DummyAlgorithm" in repr(algo)

    def test_optional_hooks_callable(self):
        algo = _DummyAlgorithm()
        algo.on_episode_start()
        algo.on_episode_end(10.0, 50)
        algo.set_eval_mode()
        algo.set_train_mode()


class TestAlgorithmRegistry:
    def test_register_decorator(self):
        @register
        class _TestAlgo(_DummyAlgorithm):
            name = "_test_registered"

        assert get_algorithm("_test_registered") is _TestAlgo

    def test_get_algorithm_unknown_raises(self):
        with pytest.raises(KeyError, match="Unknown algorithm"):
            get_algorithm("__nonexistent__")

    def test_list_algorithms_returns_list(self):
        # After import, at least ppo and sac_discrete should be registered

        algos = list_algorithms()
        assert isinstance(algos, list)
        assert "ppo" in algos
        assert "sac_discrete" in algos

    def test_get_algorithm_ppo(self):
        from sfb.ml.algorithms.ppo import PPOAlgorithm

        cls = get_algorithm("ppo")
        assert cls is PPOAlgorithm

    def test_get_algorithm_sac_discrete(self):
        from sfb.ml.algorithms.sac_discrete import SACDiscreteAlgorithm

        cls = get_algorithm("sac_discrete")
        assert cls is SACDiscreteAlgorithm
