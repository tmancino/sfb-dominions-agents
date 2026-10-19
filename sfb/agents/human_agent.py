"""Human agent placeholder -- blocks until replaced by WebSocketPlayer."""
from __future__ import annotations

import asyncio

from sfb.protocol.game_protocol import ActionType, Observation, PlayerAction

from .base_agent import BaseAgent


class HumanAgent(BaseAgent):
    """Placeholder for human players via web UI.

    When the game engine calls request_action(), this agent blocks
    until either:
    1. It's replaced by a WebSocketPlayer (normal flow), or
    2. The game is cancelled.

    This prevents the game from crashing if it starts before
    the human has connected.
    """

    def __init__(self, player_id: str, game_id: str = "") -> None:
        super().__init__(player_id=player_id, game_id=game_id)
        self._replaced = asyncio.Event()
        self._replacement: object | None = None

    def get_player_type(self) -> str:
        return "human"

    async def decide(self, observation: Observation) -> PlayerAction:
        """Block until replaced. Return HOLD_FIRE as fallback."""
        # Wait up to 5 minutes for a human to connect
        try:
            await asyncio.wait_for(self._replaced.wait(), timeout=300)
        except asyncio.TimeoutError:
            pass

        # If we get here without replacement, return a safe default
        ship_id = "unknown"
        for sid, ship in observation.visible_state.ships.items():
            if ship.owner_id == self._player_id and not ship.is_destroyed:
                ship_id = sid
                break

        return PlayerAction(
            player_id=self._player_id,
            ship_id=ship_id,
            action_type=ActionType.HOLD_FIRE,
        )

    def mark_replaced(self) -> None:
        """Signal that this placeholder has been replaced by a real player."""
        self._replaced.set()
