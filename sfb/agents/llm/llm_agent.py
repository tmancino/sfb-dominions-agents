"""LLM Agent adapter -- implements PlayerInterface for API-based LLM captains.

Routes observations through bridge reports and structured prompts to an LLM
provider, then parses responses into validated PlayerActions.
"""
from __future__ import annotations

import hashlib
import pathlib
import time
from typing import Optional

from sfb.protocol.game_protocol import Observation, PlayerAction
from sfb.protocol.player_protocol import PlayerInterface
from sfb.protocol.telemetry_protocol import DecisionRecord

from agents.llm.prompt_builder import build_action_prompt, load_system_prompt
from agents.llm.providers.base_provider import LLMProvider
from agents.llm.response_parser import parse_llm_response


class LLMAgent(PlayerInterface):
    """LLM-powered captain that uses API providers for decision-making.

    Implements PlayerInterface directly. Builds bridge reports from observations,
    constructs structured prompts, calls LLM providers, and parses responses
    into validated PlayerActions.
    """

    def __init__(
        self,
        player_id: str,
        provider: LLMProvider,
        game_id: str = "",
        system_prompt_dir: Optional[str | pathlib.Path] = None,
    ) -> None:
        self._player_id = player_id
        self._provider = provider
        self._game_id = game_id
        self._system_prompt_dir = (
            pathlib.Path(system_prompt_dir) if system_prompt_dir else None
        )
        self._decision_records: list[DecisionRecord] = []

    async def request_action(self, observation: Observation) -> PlayerAction:
        """Generate an action by consulting the LLM provider.

        1. Builds bridge report from observation
        2. Loads phase-appropriate system prompt
        3. Constructs structured action prompt
        4. Calls LLM provider
        5. Parses response into PlayerAction
        6. Records decision telemetry
        """
        start_ms = time.monotonic() * 1000

        # Build bridge report from visible state
        # The bridge report generator needs ShipState + GameStateSnapshot.
        # We construct a lightweight report from the observation snapshot.
        bridge_report = self._build_bridge_report_from_observation(observation)

        # Load system prompt for current phase
        system_prompt = load_system_prompt(
            observation.visible_state.clock.phase,
            self._system_prompt_dir,
        )

        # Build the action prompt
        prompt = build_action_prompt(observation, bridge_report, system_prompt)

        # Call LLM provider
        llm_response = await self._provider.generate(prompt, system_prompt)

        # Parse response into action
        ship_id = self._get_own_ship_id(observation)
        player_action, reasoning = parse_llm_response(
            llm_response.text,
            observation.legal_actions,
            self._player_id,
            ship_id,
        )

        elapsed_ms = time.monotonic() * 1000 - start_ms

        # Record decision telemetry
        obs_hash = hashlib.sha256(
            observation.model_dump_json().encode()
        ).hexdigest()[:16]

        record = DecisionRecord(
            game_id=self._game_id,
            player_id=self._player_id,
            player_type=self.get_player_type(),
            decision_point=observation.visible_state.clock,
            observation_hash=obs_hash,
            action_chosen=player_action,
            legal_actions=observation.legal_actions,
            wall_time_ms=elapsed_ms,
            metadata={
                "reasoning_trace": reasoning,
                "prompt_tokens": llm_response.prompt_tokens,
                "completion_tokens": llm_response.completion_tokens,
                "model_name": llm_response.model_name,
                "latency_ms": llm_response.latency_ms,
                "raw_response": llm_response.text,
            },
        )
        self._decision_records.append(record)

        return player_action

    def get_player_type(self) -> str:
        return "api_llm"

    def get_player_id(self) -> str:
        return self._player_id

    def get_decision_records(self) -> list[DecisionRecord]:
        return list(self._decision_records)

    def _get_own_ship_id(self, observation: Observation) -> str:
        """Find the ship owned by this player in the observation."""
        for ship_id, ship in observation.visible_state.ships.items():
            if ship.owner_id == self._player_id:
                return ship_id
        # Fallback: return first ship or player_id
        ships = list(observation.visible_state.ships.keys())
        return ships[0] if ships else self._player_id

    def _build_bridge_report_from_observation(
        self, observation: Observation
    ) -> str:
        """Build a bridge report directly from observation data.

        Since the bridge report generator requires ShipState (engine-internal),
        we construct a text report from the protocol-level snapshot data.
        """
        clock = observation.visible_state.clock
        ships = observation.visible_state.ships

        lines: list[str] = []
        lines.append(
            f"Captain, it is Turn {clock.turn}, "
            f"Impulse {clock.impulse}, Phase {clock.phase.name}."
        )
        lines.append("")

        # Own ship status
        own_ship = None
        for sid, snap in ships.items():
            if snap.owner_id == self._player_id:
                own_ship = snap
                break

        if own_ship:
            shield_strs = [f"#{i+1}:{s}" for i, s in enumerate(own_ship.shields)]
            lines.append(
                f"SHIP STATUS: {own_ship.ship_id} ({own_ship.ship_class}), "
                f"Speed {own_ship.speed}, Facing {own_ship.facing.name}."
            )
            lines.append(f"  Shields: {' | '.join(shield_strs)}")
            lines.append(
                f"  Position: ({own_ship.position.q}, {own_ship.position.r})"
            )
            lines.append("")

        # Enemy contacts
        enemies: list[str] = []
        for sid, snap in ships.items():
            if snap.owner_id != self._player_id and not snap.is_destroyed:
                enemies.append(
                    f"  {sid} ({snap.ship_class}) at "
                    f"({snap.position.q}, {snap.position.r}), "
                    f"Speed {snap.speed}, Facing {snap.facing.name}"
                )

        if enemies:
            lines.append("TACTICAL PLOT:")
            lines.extend(enemies)
        else:
            lines.append("TACTICAL PLOT:\n  No contacts.")

        return "\n".join(lines)
