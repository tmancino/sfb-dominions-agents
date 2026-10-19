"""Random agent -- picks uniformly from legal actions."""
from __future__ import annotations

import numpy as np
from sfb.protocol.game_protocol import ActionType, Observation, PlayerAction

from .base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """Picks a random legal action each decision point. Seeded for reproducibility."""

    def __init__(self, player_id: str, game_id: str = "", seed: int | None = None) -> None:
        super().__init__(player_id, game_id)
        self._rng = np.random.default_rng(seed)

    def get_player_type(self) -> str:
        return "random"

    async def decide(self, observation: Observation) -> PlayerAction:
        legal = observation.legal_actions
        if not legal:
            raise ValueError("No legal actions available")

        action_type: ActionType = legal[self._rng.integers(len(legal))]
        params = self._generate_params(action_type, observation)

        # Use first owned ship
        ship_id = self._find_own_ship(observation)

        return PlayerAction(
            player_id=self._player_id,
            ship_id=ship_id,
            action_type=action_type,
            params=params,
        )

    def _find_own_ship(self, observation: Observation) -> str:
        """Find the first ship owned by this player."""
        for ship_id, snap in observation.visible_state.ships.items():
            if snap.owner_id == self._player_id:
                return ship_id
        # Fallback: return first ship id
        if observation.visible_state.ships:
            return next(iter(observation.visible_state.ships))
        return "unknown"

    def _generate_params(self, action_type: ActionType, observation: Observation) -> dict:
        """Generate random valid params for actions that need them."""
        if action_type == ActionType.FIRE_WEAPON:
            # Pick a random enemy target
            enemies = [
                sid for sid, snap in observation.visible_state.ships.items()
                if snap.owner_id != self._player_id and not snap.is_destroyed
            ]
            target = enemies[self._rng.integers(len(enemies))] if enemies else "unknown"
            return {"target_id": target, "weapon_index": 0}

        if action_type == ActionType.REINFORCE_SHIELD:
            shield = int(self._rng.integers(1, 7))  # shields 1-6
            return {"shield_number": shield}

        if action_type == ActionType.SUBMIT_EAF:
            return {"movement": 10, "weapons": 5, "shields": 5}

        return {}
