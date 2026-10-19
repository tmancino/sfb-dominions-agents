"""Rule-based heuristic agent -- simple tactical priorities."""
from __future__ import annotations

from sfb.protocol.game_protocol import ActionType, Observation, PlayerAction, ShipSnapshot

from .base_agent import BaseAgent

# Priority order for movement actions
_MOVEMENT_PRIORITY = [
    ActionType.MOVE_FORWARD,
    ActionType.TURN_LEFT,
    ActionType.TURN_RIGHT,
    ActionType.SIDESLIP_LEFT,
    ActionType.SIDESLIP_RIGHT,
    ActionType.HIGH_ENERGY_TURN,
    ActionType.EMERGENCY_DECEL,
]

# Combat actions
_COMBAT_ACTIONS = {
    ActionType.FIRE_WEAPON,
    ActionType.LAUNCH_DRONE,
    ActionType.LAUNCH_PLASMA,
}


class RuleBasedAgent(BaseAgent):
    """Heuristic agent with simple tactical priorities.

    Movement: prefer forward, then turns toward nearest enemy.
    Combat: fire all available weapons at closest enemy.
    EAF: balanced allocation.
    Default: first legal action.
    """

    def get_player_type(self) -> str:
        return "rule_based"

    async def decide(self, observation: Observation) -> PlayerAction:
        legal = observation.legal_actions
        if not legal:
            raise ValueError("No legal actions available")

        ship_id = self._find_own_ship(observation)
        nearest_enemy = self._find_nearest_enemy(observation)

        # Priority 1: Fire weapons if available
        for action_type in legal:
            if action_type in _COMBAT_ACTIONS:
                params = self._combat_params(action_type, nearest_enemy)
                return PlayerAction(
                    player_id=self._player_id,
                    ship_id=ship_id,
                    action_type=action_type,
                    params=params,
                )

        # Priority 2: Movement by preference order
        for preferred in _MOVEMENT_PRIORITY:
            if preferred in legal:
                return PlayerAction(
                    player_id=self._player_id,
                    ship_id=ship_id,
                    action_type=preferred,
                    params={},
                )

        # Priority 3: EAF with balanced allocation
        if ActionType.SUBMIT_EAF in legal:
            return PlayerAction(
                player_id=self._player_id,
                ship_id=ship_id,
                action_type=ActionType.SUBMIT_EAF,
                params={"movement": 10, "weapons": 8, "shields": 6},
            )

        # Priority 4: Shield management
        for action_type in [ActionType.REINFORCE_SHIELD, ActionType.RAISE_SHIELD]:
            if action_type in legal:
                return PlayerAction(
                    player_id=self._player_id,
                    ship_id=ship_id,
                    action_type=action_type,
                    params={"shield_number": 1},
                )

        # Fallback: first legal action
        return PlayerAction(
            player_id=self._player_id,
            ship_id=ship_id,
            action_type=legal[0],
            params={},
        )

    def _find_own_ship(self, observation: Observation) -> str:
        for ship_id, snap in observation.visible_state.ships.items():
            if snap.owner_id == self._player_id:
                return ship_id
        if observation.visible_state.ships:
            return next(iter(observation.visible_state.ships))
        return "unknown"

    def _find_nearest_enemy(self, observation: Observation) -> ShipSnapshot | None:
        own_ship = None
        for snap in observation.visible_state.ships.values():
            if snap.owner_id == self._player_id:
                own_ship = snap
                break

        if own_ship is None:
            return None

        nearest = None
        best_dist = float("inf")
        for snap in observation.visible_state.ships.values():
            if snap.owner_id == self._player_id or snap.is_destroyed:
                continue
            dist = abs(snap.position.q - own_ship.position.q) + abs(snap.position.r - own_ship.position.r)
            if dist < best_dist:
                best_dist = dist
                nearest = snap
        return nearest

    def _combat_params(self, action_type: ActionType, target: ShipSnapshot | None) -> dict:
        target_id = target.ship_id if target else "unknown"
        if action_type == ActionType.FIRE_WEAPON:
            return {"target_id": target_id, "weapon_index": 0}
        if action_type in (ActionType.LAUNCH_DRONE, ActionType.LAUNCH_PLASMA):
            return {"target_id": target_id}
        return {}
