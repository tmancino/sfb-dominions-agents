"""Player Agent Manager -- unified interface for all player types.

Manages human, LLM, and RL agents through PlayerInterface,
collecting actions concurrently when possible.
"""
from __future__ import annotations

import asyncio

from sfb.protocol.game_protocol import Observation, PlayerAction
from sfb.protocol.player_protocol import PlayerInterface


class PlayerManager:
    """Manages player agents and coordinates action collection.

    Provides a unified interface for the GM to interact with all
    player types (human, LLM, RL) through PlayerInterface.
    """

    def __init__(self) -> None:
        self._players: dict[str, PlayerInterface] = {}

    def add_player(self, player_id: str, agent: PlayerInterface) -> None:
        """Register a player agent.

        Args:
            player_id: Unique player identifier.
            agent: PlayerInterface implementation.
        """
        self._players[player_id] = agent

    def get_player(self, player_id: str) -> PlayerInterface:
        """Get a player agent by ID.

        Args:
            player_id: Player identifier.

        Returns:
            The PlayerInterface for this player.

        Raises:
            KeyError: If player_id not found.
        """
        if player_id not in self._players:
            raise KeyError(f"Player not found: {player_id}")
        return self._players[player_id]

    async def request_all_actions(
        self, observations: dict[str, Observation]
    ) -> dict[str, PlayerAction]:
        """Collect actions from all players concurrently.

        Args:
            observations: Map of player_id -> Observation for each player.

        Returns:
            Map of player_id -> PlayerAction.

        Raises:
            KeyError: If an observation references an unknown player.
        """
        tasks: dict[str, asyncio.Task] = {}
        for player_id, observation in observations.items():
            if player_id not in self._players:
                raise KeyError(f"Player not found: {player_id}")
            agent = self._players[player_id]
            tasks[player_id] = asyncio.create_task(
                agent.request_action(observation)
            )

        results: dict[str, PlayerAction] = {}
        for player_id, task in tasks.items():
            results[player_id] = await task

        return results

    def get_player_types(self) -> dict[str, str]:
        """Get the type of each registered player.

        Returns:
            Map of player_id -> player type string.
        """
        return {
            pid: agent.get_player_type()
            for pid, agent in self._players.items()
        }

    @property
    def player_ids(self) -> list[str]:
        """List all registered player IDs."""
        return list(self._players.keys())

    def __len__(self) -> int:
        return len(self._players)
