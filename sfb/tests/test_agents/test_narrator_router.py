"""Tests for GameStateNarrator and LLMStrategyRouter."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from sfb.agents.composite.narrator import GameStateNarrator
from sfb.agents.composite.router import LLMStrategyRouter
from sfb.protocol.game_protocol import (
    ActionType,
    Facing,
    GameClock,
    GameStateSnapshot,
    HexCoordSnapshot,
    HexMapSnapshot,
    Observation,
    ScenarioSnapshot,
    ShipSnapshot,
    TurnPhase,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ship(
    ship_id: str,
    owner_id: str,
    ship_class: str = "Federation CA",
    q: int = 10,
    r: int = 10,
    facing: Facing = Facing.A,
    shields: list[int] | None = None,
    shields_max: list[int] | None = None,
    warp_power: int | None = 12,
    impulse_power: int | None = 8,
    apr_power: int | None = 8,
    battery: int | None = 4,
    ecm: int = 2,
    eccm: int = 1,
    weapons_detail: list[dict] | None = None,
) -> ShipSnapshot:
    return ShipSnapshot(
        ship_id=ship_id,
        owner_id=owner_id,
        ship_class=ship_class,
        position=HexCoordSnapshot(q=q, r=r),
        facing=facing,
        speed=10,
        shields=shields if shields is not None else [25, 18, 30, 28, 20, 20],
        shields_max=shields_max if shields_max is not None else [30, 25, 30, 30, 25, 25],
        warp_power=warp_power,
        impulse_power=impulse_power,
        apr_power=apr_power,
        battery=battery,
        ecm=ecm,
        eccm=eccm,
        weapons_detail=weapons_detail if weapons_detail is not None else [
            {"weapon_id": "p1", "name": "Phaser-1", "designation": "Phaser-1",
             "arc": 33, "operational": True, "armed_mode": "ready", "arming_turn": None, "fuse_type": None},
            {"weapon_id": "p2", "name": "Phaser-2", "designation": "Phaser-2",
             "arc": 33, "operational": True, "armed_mode": "ready", "arming_turn": None, "fuse_type": None},
            {"weapon_id": "pa", "name": "Photon-A", "designation": "Photon-A",
             "arc": 33, "operational": True, "armed_mode": "arming", "arming_turn": 2, "fuse_type": None},
        ],
    )


def _make_observation(
    player_id: str = "player_1",
    own_ship: ShipSnapshot | None = None,
    enemy_ship: ShipSnapshot | None = None,
) -> Observation:
    ships: dict[str, ShipSnapshot] = {}
    if own_ship is not None:
        ships[own_ship.ship_id] = own_ship
    if enemy_ship is not None:
        ships[enemy_ship.ship_id] = enemy_ship

    clock = GameClock(turn=4, impulse=12, phase=TurnPhase.IMPULSE_PROCEDURE)
    hex_map = HexMapSnapshot(width=30, height=30)
    scenario = ScenarioSnapshot(scenario_id="test", name="Test", max_turns=20)
    state = GameStateSnapshot(clock=clock, ships=ships, hex_map=hex_map, scenario=scenario)

    return Observation(
        player_id=player_id,
        visible_state=state,
        legal_actions=[ActionType.MOVE_FORWARD, ActionType.HOLD_POSITION],
    )


# ---------------------------------------------------------------------------
# Narrator tests
# ---------------------------------------------------------------------------

class TestGameStateNarrator:
    def test_narrate_returns_string(self):
        own = _make_ship("s1", "player_1", q=12, r=5)
        enemy = _make_ship("s2", "player_2", ship_class="Klingon D7", q=14, r=15)
        obs = _make_observation(own_ship=own, enemy_ship=enemy)
        narrator = GameStateNarrator(player_id="player_1")
        result = narrator.narrate(obs, stance_history=[])
        assert isinstance(result, str)
        assert len(result) > 0
        assert "OWN" in result
        assert "ENEMY" in result

    def test_narrate_stance_history_included(self):
        own = _make_ship("s1", "player_1")
        obs = _make_observation(own_ship=own)
        narrator = GameStateNarrator(player_id="player_1")
        result = narrator.narrate(obs, stance_history=["aggressive", "defensive"])
        assert "aggressive" in result
        assert "defensive" in result

    def test_narrate_empty_ships(self):
        obs = _make_observation(player_id="player_1", own_ship=None, enemy_ship=None)
        narrator = GameStateNarrator(player_id="player_1")
        result = narrator.narrate(obs, stance_history=[])
        assert isinstance(result, str)
        assert len(result) > 0

    def test_narrate_critical_shield(self):
        own = _make_ship(
            "s1", "player_1",
            shields=[3, 18, 30, 28, 20, 20],
            shields_max=[30, 25, 30, 30, 25, 25],
        )
        obs = _make_observation(own_ship=own)
        narrator = GameStateNarrator(player_id="player_1")
        result = narrator.narrate(obs, stance_history=[])
        assert "!!" in result

    def test_narrate_no_crash_with_none_fields(self):
        ship = ShipSnapshot(
            ship_id="s1",
            owner_id="player_1",
            ship_class="Federation CA",
            position=HexCoordSnapshot(q=10, r=10),
            facing=Facing.A,
            speed=0,
            shields=[0] * 6,
            shields_max=[0] * 6,
            warp_power=None,
            impulse_power=None,
            apr_power=None,
            battery=None,
            ecm=0,
            eccm=0,
            weapons_detail=[],
        )
        obs = _make_observation(own_ship=ship)
        narrator = GameStateNarrator(player_id="player_1")
        result = narrator.narrate(obs, stance_history=[])
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Router tests
# ---------------------------------------------------------------------------

def _make_mock_llm_response(text: str) -> MagicMock:
    response = MagicMock()
    response.text = text
    return response


def _make_async_provider(text: str) -> MagicMock:
    provider = MagicMock()
    provider.generate = AsyncMock(return_value=_make_mock_llm_response(text))
    return provider


class TestLLMStrategyRouter:
    def test_router_parse_clean_response(self):
        stances = ["aggressive", "balanced", "evasive"]
        router = LLMStrategyRouter(stance_names=stances)
        router._provider = _make_async_provider("aggressive — enemy shields critical")

        decision = asyncio.run(router.route("Turn 4 / Impulse 12\nOWN: ..."))
        assert decision.stance == "aggressive"
        assert "enemy shields" in decision.rationale

    def test_router_fallback_on_bad_parse(self):
        stances = ["aggressive", "balanced", "evasive"]
        router = LLMStrategyRouter(stance_names=stances, default_stance="balanced")
        router._provider = _make_async_provider("INVALID_STANCE_XYZ — whatever")

        decision = asyncio.run(router.route("narrative"))
        assert decision.stance == "balanced"

    def test_router_fallback_on_exception(self):
        stances = ["aggressive", "balanced", "evasive"]
        router = LLMStrategyRouter(stance_names=stances, default_stance="balanced")

        mock_provider = MagicMock()
        mock_provider.generate = AsyncMock(side_effect=Exception("network error"))
        router._provider = mock_provider

        decision = asyncio.run(router.route("narrative"))
        assert decision.stance == "balanced"
        assert decision.rationale == "fallback"

    def test_router_no_api_key(self):
        """When provider is None (no API key), route() returns fallback."""
        stances = ["aggressive", "balanced", "evasive"]
        router = LLMStrategyRouter(stance_names=stances, default_stance="balanced")
        router._provider = None  # simulate missing API key

        decision = asyncio.run(router.route("narrative"))
        assert decision.stance == "balanced"
        assert decision.rationale == "fallback"

    def test_router_persists_last_stance(self):
        stances = ["aggressive", "balanced", "evasive", "defensive"]
        router = LLMStrategyRouter(stance_names=stances)

        call_count = 0

        async def _fake_generate(prompt, system_prompt=""):
            nonlocal call_count
            call_count += 1
            text = "aggressive — press now" if call_count == 1 else "defensive — retreat"
            return _make_mock_llm_response(text)

        mock_provider = MagicMock()
        mock_provider.generate = _fake_generate
        router._provider = mock_provider

        async def _run():
            await router.route("narrative 1")
            await router.route("narrative 2")

        asyncio.run(_run())
        assert router.last_stance == "defensive"


# ---------------------------------------------------------------------------
# Narrator schema contract tests (Fix 5)
# ---------------------------------------------------------------------------

class TestNarratorSchema:
    """Fix 5: Verify narrator output has the expected structure LLMs depend on."""

    def _make_full_obs(self):
        """Build an Observation with two ships — own and enemy."""
        from sfb.protocol.game_protocol import (
            ActionType,
            Facing,
            GameClock,
            GameStateSnapshot,
            HexCoordSnapshot,
            HexMapSnapshot,
            ScenarioSnapshot,
            ShipSnapshot,
            TurnPhase,
        )
        own = ShipSnapshot(
            ship_id="own-1", owner_id="player_1", ship_class="Federation CA",
            position=HexCoordSnapshot(q=12, r=5), facing=Facing.A,
            speed=16, shields=[25, 18, 30, 28, 20, 20],
            shields_max=[30, 25, 30, 30, 25, 25],
            warp_power=12, warp_power_max=16,
            impulse_power=8, impulse_power_max=8,
            apr_power=8, apr_power_max=8,
            battery=4, battery_max=4,
            ecm=2, eccm=1,
            weapons_detail=[
                {"weapon_id": "p1", "name": "Phaser-1", "designation": "P1",
                 "arc": "F", "operational": True, "armed_mode": "ready",
                 "arming_turn": None, "fuse_type": None},
                {"weapon_id": "ph-a", "name": "Photon-A", "designation": "PA",
                 "arc": "F", "operational": True, "armed_mode": "arming",
                 "arming_turn": 2, "fuse_type": None},
            ],
        )
        enemy = ShipSnapshot(
            ship_id="enemy-1", owner_id="player_2", ship_class="Klingon D7",
            position=HexCoordSnapshot(q=20, r=5), facing=Facing.D,
            speed=12, shields=[8, 22, 25, 25, 20, 20],
            shields_max=[30, 25, 30, 30, 25, 25],
        )
        state = GameStateSnapshot(
            clock=GameClock(turn=4, impulse=12, phase=TurnPhase.ENERGY_ALLOCATION),
            ships={"own-1": own, "enemy-1": enemy},
            hex_map=HexMapSnapshot(width=40, height=30, ships={"own-1": HexCoordSnapshot(q=12, r=5), "enemy-1": HexCoordSnapshot(q=20, r=5)}),
            scenario=ScenarioSnapshot(scenario_id="1", name="Test"),
        )
        try:
            from sfb.protocol.game_protocol import Observation
        except ImportError:
            from sfb.harness.agent_harness import Observation
        return Observation(
            player_id="player_1",
            visible_state=state,
            legal_actions=[ActionType.MOVE_FORWARD],
        )

    def test_narrative_contains_own_section(self):
        from sfb.agents.composite.narrator import GameStateNarrator
        narrator = GameStateNarrator(player_id="player_1")
        text = narrator.narrate(self._make_full_obs(), stance_history=[])
        assert "OWN" in text or "own" in text.lower()

    def test_narrative_contains_enemy_section(self):
        from sfb.agents.composite.narrator import GameStateNarrator
        narrator = GameStateNarrator(player_id="player_1")
        text = narrator.narrate(self._make_full_obs(), stance_history=[])
        assert "ENEMY" in text or "enemy" in text.lower()

    def test_narrative_contains_turn_and_impulse(self):
        from sfb.agents.composite.narrator import GameStateNarrator
        narrator = GameStateNarrator(player_id="player_1")
        text = narrator.narrate(self._make_full_obs(), stance_history=[])
        assert "4" in text   # turn number
        assert "12" in text  # impulse number

    def test_narrative_flags_critical_shield(self):
        from sfb.agents.composite.narrator import GameStateNarrator
        narrator = GameStateNarrator(player_id="player_1")
        text = narrator.narrate(self._make_full_obs(), stance_history=[])
        # Enemy forward shield is 8/30 — should be flagged
        assert "!!" in text or "CRITICAL" in text or "critical" in text

    def test_narrative_shows_weapon_status(self):
        from sfb.agents.composite.narrator import GameStateNarrator
        narrator = GameStateNarrator(player_id="player_1")
        text = narrator.narrate(self._make_full_obs(), stance_history=[])
        assert "READY" in text or "ready" in text.lower()
        assert "ARMING" in text or "arming" in text.lower()

    def test_narrative_shows_stance_history(self):
        from sfb.agents.composite.narrator import GameStateNarrator
        narrator = GameStateNarrator(player_id="player_1")
        text = narrator.narrate(self._make_full_obs(), stance_history=["aggressive", "defensive"])
        assert "aggressive" in text
        assert "defensive" in text

    def test_narrative_is_stable_across_calls(self):
        """Same obs + history produces identical output (no randomness in narrator)."""
        from sfb.agents.composite.narrator import GameStateNarrator
        narrator = GameStateNarrator(player_id="player_1")
        obs = self._make_full_obs()
        t1 = narrator.narrate(obs, stance_history=["balanced"])
        t2 = narrator.narrate(obs, stance_history=["balanced"])
        assert t1 == t2
