"""Tests that SingleAgentWrapper / DualSidedWrapper plumb the
`game_end_callback` argument all the way through to SFBEnv.

This is the load-bearing wire: training loops attach a callback at
the wrapper level, and the env must fire it when the episode ends.
If this binding is broken, dossiers stay empty during training.
"""
from __future__ import annotations

import pytest

try:
    from sfb.ml.config import TrainingConfig
    from sfb.ml.env_wrapper import DualSidedWrapper, SingleAgentWrapper

    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False

pytestmark = pytest.mark.skipif(
    not HAS_DEPS, reason="pettingzoo/gymnasium not installed"
)


def _noop_callback(_ctx) -> None:  # pragma: no cover - used only for identity
    pass


class TestSingleAgentWrapperBinding:
    def test_callback_propagated_to_underlying_env(self):
        config = TrainingConfig(scenario="1", opponent_type="random", max_turns=3)
        wrapper = SingleAgentWrapper(config, game_end_callback=_noop_callback)
        # Underlying SFBEnv is lazily created in reset().
        wrapper.reset()
        try:
            assert wrapper._env is not None
            assert wrapper._env._game_end_callback is _noop_callback
        finally:
            wrapper.close()

    def test_no_callback_default_is_none(self):
        config = TrainingConfig(scenario="1", opponent_type="random", max_turns=3)
        wrapper = SingleAgentWrapper(config)
        wrapper.reset()
        try:
            assert wrapper._env._game_end_callback is None
        finally:
            wrapper.close()


class TestDualSidedWrapperBinding:
    def test_callback_propagated_to_underlying_env(self):
        config = TrainingConfig(scenario="1", opponent_type="random", max_turns=3)

        class _StubPolicy:
            def __init__(self):
                pass

        wrapper = DualSidedWrapper(
            config, _StubPolicy(), game_end_callback=_noop_callback,
        )
        # Touch _create_env directly (DualSided lazily creates too).
        wrapper._create_env()
        try:
            assert wrapper._env is not None
            assert wrapper._env._game_end_callback is _noop_callback
        finally:
            if wrapper._env is not None:
                wrapper._env.close()
