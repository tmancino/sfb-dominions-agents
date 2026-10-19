"""Abstract base agent implementing PlayerInterface with decision telemetry."""
from __future__ import annotations

import hashlib
import time
from abc import abstractmethod

from sfb.protocol.game_protocol import Observation, PlayerAction
from sfb.protocol.player_protocol import PlayerInterface
from sfb.protocol.telemetry_protocol import DecisionRecord


class BaseAgent(PlayerInterface):
    """Base class for all AI agents. Wraps decide() with timing telemetry."""

    def __init__(self, player_id: str, game_id: str = "") -> None:
        self._player_id = player_id
        self._game_id = game_id
        self._decision_records: list[DecisionRecord] = []

    def get_player_id(self) -> str:
        return self._player_id

    @abstractmethod
    def get_player_type(self) -> str: ...

    @abstractmethod
    async def decide(self, observation: Observation) -> PlayerAction:
        """Subclasses implement their decision logic here."""
        ...

    async def request_action(self, observation: Observation) -> PlayerAction:
        """Wrap decide() with timing and telemetry recording."""
        start = time.perf_counter()
        action = await self.decide(observation)
        wall_time_ms = (time.perf_counter() - start) * 1000.0

        try:
            obs_bytes = observation.model_dump_json().encode()
        except Exception:
            obs_bytes = str(observation.model_dump(mode="python")).encode()
        obs_hash = hashlib.sha256(obs_bytes).hexdigest()[:16]

        record = DecisionRecord(
            game_id=self._game_id,
            player_id=self._player_id,
            player_type=self.get_player_type(),
            decision_point=observation.visible_state.clock,
            observation_hash=obs_hash,
            action_chosen=action,
            legal_actions=observation.legal_actions,
            wall_time_ms=wall_time_ms,
            metadata={},
        )
        self._decision_records.append(record)
        return action

    async def request_acknowledgment(
        self, _phase_name: str, _phase_data: dict
    ) -> None:
        """Acknowledge a phase notification. AI agents do nothing (no-op)."""
        pass

    async def send_event(self, _event_type: str, _data: dict) -> None:
        """Receive a game event. AI agents ignore (no-op)."""
        pass

    def get_decision_records(self) -> list[DecisionRecord]:
        return list(self._decision_records)
