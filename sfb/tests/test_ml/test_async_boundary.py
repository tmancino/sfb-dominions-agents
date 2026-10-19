"""Tests for async/sync boundary hardening in SFBEnv.

Validates that _get_or_create_loop(), _advance_to_decision_point(),
and close() handle edge cases robustly — closed loops, finished tasks,
and cleanup without crashing.
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock, patch

import pytest

# We need pettingzoo to be available for SFBEnv
pytest.importorskip("pettingzoo")
pytest.importorskip("gymnasium")

from sfb.api.pettingzoo_env import SFBEnv


def _make_env_uninitialised() -> SFBEnv:
    """Create an SFBEnv instance without calling reset().

    We use __new__ to bypass __init__ which requires a full scenario.
    Then we manually set the minimal attributes needed for the methods
    under test.
    """
    env = object.__new__(SFBEnv)
    env._bridge_players = {}
    env._engine_task = None
    env._state = None
    env._turn_manager = None
    env._loop = None
    return env


class TestGetOrCreateLoop:
    """Tests for _get_or_create_loop()."""

    def test_returns_valid_event_loop(self):
        env = _make_env_uninitialised()
        loop = env._get_or_create_loop()
        assert isinstance(loop, asyncio.AbstractEventLoop)
        assert not loop.is_closed()

    def test_handles_closed_loop(self):
        """If the current event loop is closed, a new one should be created."""
        env = _make_env_uninitialised()

        # Close the current loop to force recreation
        old_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(old_loop)
        old_loop.close()

        loop = env._get_or_create_loop()
        assert isinstance(loop, asyncio.AbstractEventLoop)
        assert not loop.is_closed()
        assert loop is not old_loop

    def test_handles_no_current_loop(self):
        """If there is no current event loop, one should be created."""
        env = _make_env_uninitialised()

        # Remove event loop (simulate thread without one)
        with patch("asyncio.get_event_loop", side_effect=RuntimeError("no loop")):
            loop = env._get_or_create_loop()
            assert isinstance(loop, asyncio.AbstractEventLoop)
            assert not loop.is_closed()

    def test_running_loop_with_nest_asyncio(self):
        """If the loop is already running, nest_asyncio.apply should be called."""
        env = _make_env_uninitialised()

        mock_loop = MagicMock(spec=asyncio.AbstractEventLoop)
        mock_loop.is_closed.return_value = False
        mock_loop.is_running.return_value = True

        with patch("asyncio.get_event_loop", return_value=mock_loop):
            mock_nest = MagicMock()
            with patch.dict("sys.modules", {"nest_asyncio": mock_nest}):
                loop = env._get_or_create_loop()
                assert loop is mock_loop
                mock_nest.apply.assert_called_once_with(mock_loop)

    def test_running_loop_without_nest_asyncio_warns(self):
        """If the loop is running and nest_asyncio missing, should log warning."""
        env = _make_env_uninitialised()

        mock_loop = MagicMock(spec=asyncio.AbstractEventLoop)
        mock_loop.is_closed.return_value = False
        mock_loop.is_running.return_value = True

        with patch("asyncio.get_event_loop", return_value=mock_loop):
            # Make nest_asyncio import fail
            import builtins
            original_import = builtins.__import__

            def mock_import(name, *args, **kwargs):
                if name == "nest_asyncio":
                    raise ImportError("no nest_asyncio")
                return original_import(name, *args, **kwargs)

            with patch.object(builtins, "__import__", side_effect=mock_import):
                with patch("sfb.api.pettingzoo_env.logger") as mock_logger:
                    loop = env._get_or_create_loop()
                    assert loop is mock_loop
                    mock_logger.warning.assert_called_once()
                    assert "nest_asyncio" in mock_logger.warning.call_args[0][0]


class TestAdvanceToDecisionPoint:
    """Tests for _advance_to_decision_point()."""

    def test_returns_immediately_when_no_engine_task(self):
        """Should be a no-op when engine_task is None."""
        env = _make_env_uninitialised()
        env._engine_task = None
        # Should not raise
        env._advance_to_decision_point()

    def test_returns_immediately_when_task_done(self):
        """Should be a no-op when engine_task is already done."""
        env = _make_env_uninitialised()
        loop = asyncio.new_event_loop()
        env._loop = loop

        # Create a completed task
        async def noop():
            pass

        task = loop.create_task(noop())
        loop.run_until_complete(task)
        assert task.done()

        env._engine_task = task
        # Should not raise
        env._advance_to_decision_point()
        loop.close()

    def test_runtime_error_without_nest_asyncio_raises(self):
        """RuntimeError about running loop without nest_asyncio should raise clearly."""
        env = _make_env_uninitialised()

        mock_loop = MagicMock()
        mock_loop.run_until_complete.side_effect = RuntimeError(
            "This event loop is already running"
        )
        env._loop = mock_loop

        mock_task = MagicMock()
        mock_task.done.return_value = False
        env._engine_task = mock_task

        import builtins
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "nest_asyncio":
                raise ImportError("no nest_asyncio")
            return original_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=mock_import):
            with pytest.raises(RuntimeError, match="Cannot advance SFBEnv"):
                env._advance_to_decision_point()

    def test_non_loop_runtime_error_reraised(self):
        """RuntimeError not about running loop should be re-raised as-is."""
        env = _make_env_uninitialised()

        mock_loop = MagicMock()
        mock_loop.run_until_complete.side_effect = RuntimeError("something else")
        env._loop = mock_loop

        mock_task = MagicMock()
        mock_task.done.return_value = False
        env._engine_task = mock_task

        with pytest.raises(RuntimeError, match="something else"):
            env._advance_to_decision_point()


class TestClose:
    """Tests for close() cleanup."""

    def test_close_with_no_task(self):
        """close() should handle None engine_task gracefully."""
        env = _make_env_uninitialised()
        env._engine_task = None
        env._state = MagicMock()
        env._turn_manager = MagicMock()
        env._loop = MagicMock()

        env.close()

        assert env._engine_task is None
        assert env._state is None
        assert env._turn_manager is None

    def test_close_with_done_task(self):
        """close() should handle already-done task without calling cancel."""
        env = _make_env_uninitialised()
        mock_task = MagicMock()
        mock_task.done.return_value = True
        env._engine_task = mock_task
        env._state = MagicMock()
        env._turn_manager = MagicMock()
        env._loop = MagicMock()

        env.close()

        mock_task.cancel.assert_not_called()
        assert env._engine_task is None
        assert env._state is None
        assert env._turn_manager is None

    def test_close_cancels_running_task(self):
        """close() should cancel a running task and tick the loop."""
        env = _make_env_uninitialised()
        mock_task = MagicMock()
        mock_task.done.return_value = False
        env._engine_task = mock_task
        env._state = MagicMock()
        env._turn_manager = MagicMock()

        mock_loop = MagicMock()
        env._loop = mock_loop

        env.close()

        mock_task.cancel.assert_called_once()
        mock_loop.run_until_complete.assert_called_once()
        assert env._engine_task is None

    def test_close_survives_loop_exception(self):
        """close() should not raise even if the loop tick fails."""
        env = _make_env_uninitialised()
        mock_task = MagicMock()
        mock_task.done.return_value = False
        env._engine_task = mock_task
        env._state = MagicMock()
        env._turn_manager = MagicMock()

        mock_loop = MagicMock()
        mock_loop.run_until_complete.side_effect = RuntimeError("loop exploded")
        env._loop = mock_loop

        # Should not raise
        env.close()
        assert env._engine_task is None
        assert env._state is None
