"""Tests for IntrospectionHook — capture_before, capture_after, get_all, clear."""
from __future__ import annotations

from dataclasses import dataclass, field
from unittest.mock import MagicMock

from sfb.ml.watch.introspection import DecisionSnapshot, IntrospectionHook

# Minimal stubs for types needed by IntrospectionHook
# These avoid importing the full game engine.


@dataclass
class _StubClock:
    turn: int = 1
    impulse: int = 1
    phase: int = 0
    sub_phase: int | None = None


@dataclass
class _StubPosition:
    q: int = 0
    r: int = 0


@dataclass
class _StubShip:
    ship_id: str = "ship_1"
    owner_id: str = "player_1"
    ship_class: str = "CA"
    speed: int = 10
    shields: list = field(default_factory=lambda: [10, 10, 10, 10, 10, 10])
    is_destroyed: bool = False
    position: _StubPosition = field(default_factory=_StubPosition)
    facing: int = 0


@dataclass
class _StubVisibleState:
    ships: list = field(default_factory=list)
    clock: _StubClock = field(default_factory=_StubClock)


class _StubActionType:
    name: str = "HOLD_FIRE"

    def __init__(self, name: str = "HOLD_FIRE"):
        self.name = name


@dataclass
class _StubObservation:
    player_id: str = "player_1"
    segment_code: str = "6D2.04"
    legal_actions: list = field(default_factory=lambda: [_StubActionType("HOLD_FIRE"), _StubActionType("FIRE_WEAPON")])
    phase_context: dict = field(default_factory=dict)
    visible_state: _StubVisibleState = field(default_factory=_StubVisibleState)


@dataclass
class _StubPlayerAction:
    player_id: str = "player_1"
    ship_id: str = "ship_1"
    action_type: _StubActionType = field(default_factory=_StubActionType)
    params: dict = field(default_factory=dict)


def _make_observation() -> _StubObservation:
    ship = _StubShip()
    vs = _StubVisibleState(ships=[ship])
    return _StubObservation(visible_state=vs)


def _make_action() -> _StubPlayerAction:
    return _StubPlayerAction()


class TestIntrospectionHookBasics:
    """Basic lifecycle: capture_before, capture_after, clear."""

    def test_initial_state(self):
        hook = IntrospectionHook()
        assert hook.snapshots == []
        assert hook._decision_counter == 0

    def test_capture_before_returns_incrementing_ids(self):
        hook = IntrospectionHook()
        harness = MagicMock()
        obs = _make_observation()

        id1 = hook.capture_before(harness, obs)
        id2 = hook.capture_before(harness, obs)
        id3 = hook.capture_before(harness, obs)

        assert id1 == 1
        assert id2 == 2
        assert id3 == 3

    def test_capture_after_stores_snapshot(self):
        hook = IntrospectionHook()
        harness = MagicMock()
        obs = _make_observation()
        action = _make_action()

        did = hook.capture_before(harness, obs)
        snapshot = hook.capture_after(
            decision_id=did,
            harness=harness,
            observation=obs,
            action=action,
            wall_time_ms=5.0,
        )

        assert isinstance(snapshot, DecisionSnapshot)
        assert snapshot.decision_id == 1
        assert len(hook.snapshots) == 1
        assert hook.snapshots[0] is snapshot

    def test_capture_after_populates_fields(self):
        hook = IntrospectionHook()
        harness = MagicMock()
        obs = _make_observation()
        action = _make_action()

        did = hook.capture_before(harness, obs)
        snapshot = hook.capture_after(
            decision_id=did,
            harness=harness,
            observation=obs,
            action=action,
            wall_time_ms=12.3,
            action_probs={"HOLD_FIRE": 0.6, "FIRE_WEAPON": 0.4},
            value_estimate=2.5,
            reward_breakdown={"tactical": 0.5},
        )

        assert snapshot.wall_time_ms == 12.3
        assert snapshot.action_probabilities == {"HOLD_FIRE": 0.6, "FIRE_WEAPON": 0.4}
        assert snapshot.value_estimate == 2.5
        assert snapshot.reward_breakdown == {"tactical": 0.5}
        assert snapshot.chosen_action == "HOLD_FIRE"
        assert "HOLD_FIRE" in snapshot.legal_actions
        assert "FIRE_WEAPON" in snapshot.legal_actions

    def test_clear_resets_state(self):
        hook = IntrospectionHook()
        harness = MagicMock()
        obs = _make_observation()
        action = _make_action()

        did = hook.capture_before(harness, obs)
        hook.capture_after(did, harness, obs, action, 1.0)
        assert len(hook.snapshots) == 1

        hook.clear()
        assert hook.snapshots == []
        assert hook._decision_counter == 0


class TestGetAllAndGetSince:
    """get_all returns list of dicts, get_since filters by ID."""

    def _build_hook_with_n(self, n: int) -> IntrospectionHook:
        hook = IntrospectionHook()
        harness = MagicMock()
        obs = _make_observation()
        action = _make_action()
        for _ in range(n):
            did = hook.capture_before(harness, obs)
            hook.capture_after(did, harness, obs, action, 1.0)
        return hook

    def test_get_all_returns_list_of_dicts(self):
        hook = self._build_hook_with_n(3)
        result = hook.get_all()
        assert isinstance(result, list)
        assert len(result) == 3
        for d in result:
            assert isinstance(d, dict)
            assert "decision_id" in d

    def test_get_all_ordered(self):
        hook = self._build_hook_with_n(5)
        result = hook.get_all()
        ids = [d["decision_id"] for d in result]
        assert ids == [1, 2, 3, 4, 5]

    def test_get_since_filters(self):
        hook = self._build_hook_with_n(5)
        result = hook.get_since(3)
        ids = [d["decision_id"] for d in result]
        assert ids == [4, 5]

    def test_get_since_zero_returns_all(self):
        hook = self._build_hook_with_n(3)
        result = hook.get_since(0)
        assert len(result) == 3

    def test_get_since_beyond_max_returns_empty(self):
        hook = self._build_hook_with_n(3)
        result = hook.get_since(10)
        assert result == []


class TestGetLatest:
    """get_latest returns most recent snapshot or None."""

    def test_get_latest_empty(self):
        hook = IntrospectionHook()
        assert hook.get_latest() is None

    def test_get_latest_returns_last(self):
        hook = IntrospectionHook()
        harness = MagicMock()
        obs = _make_observation()
        action = _make_action()

        for _ in range(3):
            did = hook.capture_before(harness, obs)
            hook.capture_after(did, harness, obs, action, 1.0)

        latest = hook.get_latest()
        assert latest is not None
        assert latest.decision_id == 3


class TestAttachDivergence:
    """attach_divergence and attach_reasoning find the correct snapshot."""

    def test_attach_reasoning(self):
        hook = IntrospectionHook()
        harness = MagicMock()
        obs = _make_observation()
        action = _make_action()

        did = hook.capture_before(harness, obs)
        hook.capture_after(did, harness, obs, action, 1.0)

        hook.attach_reasoning(did, "I chose HOLD_FIRE because...", [{"tool": "query_rules"}])
        snap = hook.get_latest()
        assert snap.reasoning_trace == "I chose HOLD_FIRE because..."
        assert snap.tool_calls == [{"tool": "query_rules"}]

    def test_attach_reasoning_to_specific_id(self):
        hook = IntrospectionHook()
        harness = MagicMock()
        obs = _make_observation()
        action = _make_action()

        did1 = hook.capture_before(harness, obs)
        hook.capture_after(did1, harness, obs, action, 1.0)
        did2 = hook.capture_before(harness, obs)
        hook.capture_after(did2, harness, obs, action, 1.0)

        hook.attach_reasoning(did1, "reasoning for decision 1")
        assert hook.snapshots[0].reasoning_trace == "reasoning for decision 1"
        assert hook.snapshots[1].reasoning_trace is None


class TestDecisionSnapshotSerialization:
    """DecisionSnapshot.to_dict produces complete dict."""

    def test_to_dict_all_fields(self):
        snap = DecisionSnapshot(
            decision_id=1,
            observation_summary={"player_id": "p1"},
            legal_actions=["HOLD_FIRE"],
            chosen_action="HOLD_FIRE",
            chosen_action_params={},
            action_probabilities={"HOLD_FIRE": 1.0},
            value_estimate=3.0,
            wall_time_ms=5.0,
        )
        d = snap.to_dict()
        assert d["decision_id"] == 1
        assert d["action_probabilities"] == {"HOLD_FIRE": 1.0}
        assert d["value_estimate"] == 3.0
        assert d["wall_time_ms"] == 5.0
        assert d["reasoning_trace"] is None
        assert d["divergence"] is None

    def test_to_dict_has_all_keys(self):
        snap = DecisionSnapshot(decision_id=42)
        d = snap.to_dict()
        expected_keys = {
            "decision_id", "timestamp", "observation_summary",
            "ground_truth_summary", "legal_actions", "chosen_action",
            "chosen_action_params", "action_probabilities", "value_estimate",
            "reasoning_trace", "tool_calls", "reward_breakdown",
            "prediction", "divergence", "wall_time_ms",
        }
        assert set(d.keys()) == expected_keys
