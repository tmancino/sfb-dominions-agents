"""Hybrid memory system for Claude GM.

Maintains two memory tiers:
- Thread memory: Recent events for immediate context (sliding window).
- Strategy bank: Long-term structured observations about player patterns.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class GMMemory:
    """GM memory management with thread + strategy bank architecture.

    Thread memory holds recent events in chronological order.
    Strategy bank stores structured observations keyed by player_id.
    """

    thread_memory: list[dict] = field(default_factory=list)
    strategy_bank: dict[str, list[dict]] = field(default_factory=dict)
    max_thread_size: int = 50

    def add_event(self, event_description: str) -> None:
        """Add an event to the thread memory.

        Args:
            event_description: Human-readable description of the event.
        """
        self.thread_memory.append({
            "type": "event",
            "description": event_description,
            "timestamp": time.time(),
        })
        if len(self.thread_memory) > self.max_thread_size:
            self.thread_memory = self.thread_memory[-self.max_thread_size:]

    def add_observation(
        self, player_id: str, observation_type: str, data: dict
    ) -> None:
        """Add a structured observation to the strategy bank.

        Args:
            player_id: Player this observation is about.
            observation_type: Category (e.g. 'aggression', 'shield_management', 'firing_pattern').
            data: Observation details.
        """
        if player_id not in self.strategy_bank:
            self.strategy_bank[player_id] = []

        self.strategy_bank[player_id].append({
            "type": observation_type,
            "data": data,
            "timestamp": time.time(),
        })

    def get_context(self, max_tokens: int = 4000) -> str:
        """Build a context string for the GM prompt.

        Combines recent thread events and player profile summaries.
        Approximate token budget by character count (4 chars ~ 1 token).

        Args:
            max_tokens: Approximate token budget for context.

        Returns:
            Formatted context string.
        """
        max_chars = max_tokens * 4
        sections: list[str] = []

        # Recent events
        if self.thread_memory:
            event_lines = ["RECENT EVENTS:"]
            for entry in self.thread_memory[-10:]:
                event_lines.append(f"  - {entry['description']}")
            sections.append("\n".join(event_lines))

        # Player profiles
        for player_id in self.strategy_bank:
            profile = self.get_player_profile(player_id)
            if profile["observations"]:
                profile_lines = [f"PLAYER PROFILE: {player_id}"]
                for obs_type, entries in profile["observations"].items():
                    profile_lines.append(f"  {obs_type}: {len(entries)} observations")
                    if entries:
                        latest = entries[-1]
                        profile_lines.append(f"    Latest: {latest.get('data', {})}")
                sections.append("\n".join(profile_lines))

        context = "\n\n".join(sections)
        if len(context) > max_chars:
            context = context[:max_chars]
        return context

    def get_player_profile(self, player_id: str) -> dict:
        """Summarize observed patterns for a player.

        Args:
            player_id: Player to get profile for.

        Returns:
            Dict with player_id and observations grouped by type.
        """
        observations = self.strategy_bank.get(player_id, [])
        grouped: dict[str, list[dict]] = {}
        for obs in observations:
            obs_type = obs["type"]
            grouped.setdefault(obs_type, []).append(obs)

        return {
            "player_id": player_id,
            "observations": grouped,
            "total_observations": len(observations),
        }

    def prune_thread(self, keep_last_n: int = 5) -> None:
        """Prune thread memory to keep only the most recent entries.

        Args:
            keep_last_n: Number of recent entries to keep.
        """
        if len(self.thread_memory) > keep_last_n:
            self.thread_memory = self.thread_memory[-keep_last_n:]
