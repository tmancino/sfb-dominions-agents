"""Passive agent — does absolutely nothing.

Holds position, holds fire, submits minimal valid EAF (life support only).
Use for testing: validates the full game loop without active decision-making.
Also useful as a stationary target for weapon testing.
"""
from __future__ import annotations

from sfb.protocol.game_protocol import ActionType, Observation, PlayerAction

from .base_agent import BaseAgent


class PassiveAgent(BaseAgent):
    """Does absolutely nothing — holds position, holds fire, minimal energy."""

    def get_player_type(self) -> str:
        return "passive"

    async def decide(self, observation: Observation) -> PlayerAction:
        legal = observation.legal_actions
        if not legal:
            raise ValueError("No legal actions available")

        ship_id = self._find_own_ship(observation)

        # Priority: do the least possible (most specific pass first)
        for preferred in [
            ActionType.PASS_SHIELD_OPS,
            ActionType.PASS_FIRE_CONTROL,
            ActionType.PASS_EMERGENCY_DECEL,
            ActionType.HOLD_FIRE,
            ActionType.HOLD_ANTIDRONE,
            ActionType.HOLD_POSITION,
            ActionType.PASS,
        ]:
            if preferred in legal:
                return PlayerAction(
                    player_id=self._player_id,
                    ship_id=ship_id,
                    action_type=preferred,
                )

        if ActionType.SUBMIT_EAF in legal:
            return PlayerAction(
                player_id=self._player_id,
                ship_id=ship_id,
                action_type=ActionType.SUBMIT_EAF,
                params=self._minimal_eaf(observation),
            )

        # Fire decisions: submit empty (hold all fire)
        if ActionType.SUBMIT_FIRE_DECISIONS in legal:
            return PlayerAction(
                player_id=self._player_id,
                ship_id=ship_id,
                action_type=ActionType.SUBMIT_FIRE_DECISIONS,
                params={"fire_orders": []},
            )

        # Fallback: first legal action
        return PlayerAction(
            player_id=self._player_id,
            ship_id=ship_id,
            action_type=legal[0],
        )

    def _find_own_ship(self, observation: Observation) -> str:
        """Find the first ship owned by this player."""
        for ship_id, snap in observation.visible_state.ships.items():
            if snap.owner_id == self._player_id:
                return ship_id
        if observation.visible_state.ships:
            return next(iter(observation.visible_state.ships))
        return "unknown"

    def _minimal_eaf(self, observation: Observation) -> dict:
        """Build a minimal valid EAF: life support only, speed 0."""
        ship_id = self._find_own_ship(observation)
        ship = observation.visible_state.ships.get(ship_id)

        # Default life support cost
        life_support = 1
        if ship is not None:
            size_class = getattr(ship, "size_class", 3) or 3
            try:
                from sfb.rules_g.power_systems import get_life_support_cost
                life_support = int(get_life_support_cost(size_class))
            except (ImportError, Exception):
                life_support = 1

        return {
            "allocations": {
                "Movement": 0,
                "LifeSup": life_support,
            },
        }
