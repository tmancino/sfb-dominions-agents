"""Claude Game Master -- orchestrates interactive SFB games.

Uses Claude Agent SDK (when available) to provide narrative game mastering
with tool-use for engine function calls. Falls back to direct engine
orchestration when SDK is not installed.
"""
from __future__ import annotations

from sfb.engine.action_system import ActionResolver, ActionValidator
from sfb.engine.game_state import GameState
from sfb.engine.turn_manager import TurnManager
from sfb.protocol.game_protocol import (
    GameEvent,
    TurnPhase,
)
from sfb.protocol.player_protocol import PlayerInterface

from agents.claude_gm.gm_memory import GMMemory
from agents.claude_gm.gm_tools import execute_tool, get_gm_tools
from agents.claude_gm.player_manager import PlayerManager

# Try to import Claude Agent SDK -- not required for core functionality
try:
    import anthropic  # noqa: F401 (availability probe / optional-dep guard)
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False


class ClaudeGM:
    """Claude-powered Game Master for interactive SFB games.

    Orchestrates game flow using the engine's TurnManager while adding:
    - Narrative descriptions of game events
    - Rule interpretation via tool calls
    - Player pattern tracking via GMMemory
    - Unified player management across agent types

    The GM does not resolve rules itself -- it calls engine functions
    as tools to ensure rule consistency.
    """

    def __init__(
        self,
        game_state: GameState,
        player_agents: dict[str, PlayerInterface],
        model: str = "claude-sonnet-4-20250514",
        validator: ActionValidator | None = None,
        resolver: ActionResolver | None = None,
    ) -> None:
        """Initialize the Claude GM.

        Args:
            game_state: Initial game state.
            player_agents: Map of player_id -> PlayerInterface.
            model: Claude model to use for narration.
            validator: ActionValidator (created if None).
            resolver: ActionResolver (created if None).
        """
        self.state = game_state
        self.model = model
        self._validator = validator or ActionValidator()
        self._resolver = resolver or ActionResolver()
        self.memory = GMMemory()
        self.player_manager = PlayerManager()
        self._narrative_log: list[str] = []
        self._tools = get_gm_tools()

        # Register player agents
        for pid, agent in player_agents.items():
            self.player_manager.add_player(pid, agent)

        # Build TurnManager with player interfaces
        self._turn_manager = TurnManager(
            state=self.state,
            players={pid: agent for pid, agent in player_agents.items()},
            validator=self._validator,
            resolver=self._resolver,
        )

    @property
    def turn_manager(self) -> TurnManager:
        """Access the underlying TurnManager."""
        return self._turn_manager

    async def run_game(self, max_turns: int = 20) -> list[GameEvent]:
        """Run a full game with GM narration.

        Orchestrates the game loop, collecting player actions,
        resolving them through the engine, and generating narrative.

        Args:
            max_turns: Maximum turns before forced end.

        Returns:
            All GameEvents generated during the game.
        """
        all_events: list[GameEvent] = []

        # Game start narrative
        start_narrative = self._narrate_game_start()
        self.memory.add_event(start_narrative)

        start_event = GameEvent(
            event_id=0,
            clock=self.state.clock,
            event_type="game_start",
            data={
                "players": self.player_manager.player_ids,
                "ships": list(self.state.ships.keys()),
                "max_turns": max_turns,
                "gm_model": self.model,
            },
        )
        self.state.event_log.append(start_event)
        all_events.append(start_event)

        for turn_num in range(1, max_turns + 1):
            turn_narrative = f"Turn {turn_num} begins."
            self.memory.add_event(turn_narrative)
            self._narrative_log.append(turn_narrative)

            events = await self._turn_manager.run_turn()
            all_events.extend(events)

            # Narrate significant events
            for event in events:
                narrative = self._narrate_event(event)
                if narrative:
                    self.memory.add_event(narrative)
                    self._narrative_log.append(narrative)

            # Check victory
            winner = self._turn_manager.check_victory()
            if winner is not None:
                end_narrative = self._narrate_game_end(winner, turn_num)
                self.memory.add_event(end_narrative)
                self._narrative_log.append(end_narrative)

                end_event = GameEvent(
                    event_id=0,
                    clock=self.state.clock,
                    event_type="game_end",
                    data={"winner": winner, "turns": turn_num},
                )
                self.state.event_log.append(end_event)
                all_events.append(end_event)
                break

        return all_events

    async def run_phase(self) -> list[GameEvent]:
        """Run a single phase for interactive mode.

        Advances one phase of the Sequence of Play with GM narration.

        Returns:
            Events generated during this phase.
        """
        phase = self.state.clock.phase
        phase_narrative = f"Entering {phase.name} phase."
        self.memory.add_event(phase_narrative)
        self._narrative_log.append(phase_narrative)

        if phase == TurnPhase.ENERGY_ALLOCATION:
            events = await self._turn_manager.run_energy_allocation()
            self.state.advance_clock()
        elif phase == TurnPhase.SPEED_DETERMINATION:
            events = await self._turn_manager.run_speed_determination()
            self.state.advance_clock()
        elif phase == TurnPhase.SELF_DESTRUCTION:
            events = await self._turn_manager.run_self_destruction()
            self.state.advance_clock()
        elif phase == TurnPhase.SENSOR_LOCKON:
            events = await self._turn_manager.run_sensor_lockon()
            self.state.advance_clock()
        elif phase == TurnPhase.INITIAL_ACTIVITY:
            events = await self._turn_manager.run_initial_activity()
            self.state.advance_clock()
        elif phase == TurnPhase.IMPULSE_PROCEDURE:
            if self.state.clock.sub_phase is None:
                self.state.advance_clock()
                events = []
            else:
                events = await self._turn_manager.run_impulse_sub_phase()
                self.state.advance_clock()
        elif phase == TurnPhase.FINAL_ACTIVITY:
            events = await self._turn_manager.run_final_activity()
            self.state.advance_clock()
        elif phase == TurnPhase.RECORD_KEEPING:
            events = await self._turn_manager.run_record_keeping()
            self.state.advance_clock()
        else:
            events = []

        # Narrate events
        for event in events:
            narrative = self._narrate_event(event)
            if narrative:
                self.memory.add_event(narrative)
                self._narrative_log.append(narrative)

        return events

    def execute_gm_tool(self, tool_name: str, args: dict) -> dict:
        """Execute a GM tool call against the current game state.

        Args:
            tool_name: Tool to execute.
            args: Tool arguments.

        Returns:
            Tool execution result.
        """
        return execute_tool(
            tool_name, args, self.state, self._validator, self._resolver
        )

    def get_narrative_log(self) -> list[str]:
        """Get the full narrative log."""
        return list(self._narrative_log)

    def get_gm_context(self, max_tokens: int = 4000) -> str:
        """Get the GM's current context (memory + state summary).

        Args:
            max_tokens: Token budget for context.

        Returns:
            Formatted context string.
        """
        return self.memory.get_context(max_tokens)

    def _narrate_game_start(self) -> str:
        """Generate narrative for game start."""
        ships = list(self.state.ships.keys())
        self.player_manager.get_player_types()

        ship_descriptions = []
        for sid, snap in self.state.ships.items():
            ship_descriptions.append(
                f"{sid} ({snap.ship_class}), commanded by {snap.owner_id}"
            )

        return (
            f"Battle stations! {len(ships)} ships enter the engagement zone. "
            + ". ".join(ship_descriptions)
            + "."
        )

    def _narrate_event(self, event: GameEvent) -> str:
        """Generate narrative description of a game event.

        Args:
            event: The event to narrate.

        Returns:
            Narrative string, or empty string for routine events.
        """
        etype = event.event_type

        if etype == "weapon_fired":
            source = event.source_ship_id or "unknown"
            target = event.target_ship_id or "unknown"
            weapon = event.data.get("weapon_id", "weapons")
            return (
                f"{source} fires {weapon} at {target} "
                f"at Turn {event.clock.turn}, Impulse {event.clock.impulse}."
            )

        if etype == "ship_moved":
            source = event.source_ship_id or "unknown"
            direction = event.data.get("direction", "")
            return f"{source} moves {direction}."

        if etype == "eaf_submitted":
            source = event.source_ship_id or "unknown"
            return f"{source} submits energy allocation."

        if etype == "speed_determined":
            parts = []
            for sid, info in event.data.items():
                if isinstance(info, dict):
                    parts.append(f"{sid} at speed {info.get('speed', '?')}")
            if parts:
                return "Speeds determined: " + ", ".join(parts) + "."
            return ""

        if etype == "eaf_revealed":
            return "All energy allocation forms revealed."

        if etype in ("hold_fire", "sensor_lockon", "initial_activity",
                      "final_activity", "record_keeping"):
            return ""

        return ""

    def _narrate_game_end(self, winner: str, turns: int) -> str:
        """Generate narrative for game end."""
        return (
            f"Victory! {winner} wins the engagement after {turns} turns. "
            f"All opposing vessels have been neutralized."
        )
