#!/usr/bin/env python3
"""`ResearchTracker`: what our nation KNOWS, written down every turn.

Plain English. Magic research is the one stat the belief store never kept. Every other
number a status report quotes -- gold, gems, provinces, candles, mages -- had its own
per-turn table; research had none, so after a game finished nobody could say what the
nation had learned at turn 40, only what it knew right now inside a running turn. This
tracker closes that: one row per turn with the SEVEN school levels (0-9 each) and the
single total research-points figure.

| field | source | status |
|---|---|---|
| `conjuration` .. `blood_magic` | `formats/research_levels.read` on our own `.trn` | DECODED, validated against two UI witnesses |
| `total_points` | the nation record (`trn_nation.OFF_RESEARCH`, points x10) | decoded; NULL once the stored field has wrapped |
| `wrapped_at_turn` | this table's own history | the turn the uint16 fell, i.e. wrapped |
| `priority_school` | -- | UNKNOWN here: the current research order lives in `order_audit` |

Two honest-failure rules, both the conventions this codebase already uses elsewhere:

* A turn whose research block does not decode still gets a ROW -- levels NULL,
  `confidence` 0.0, `basis` naming the decode error -- exactly as `belief_gem_stock`
  writes an unknown stock rather than going silent. A reader must never mistake an
  absent row for "no research".
* Research NEVER falls in Dominions, so a fall in the stored total means the uint16
  holding points x10 wrapped past 6,553 (`agent/research_state.RESEARCH_FIELD_MAX`).
  From that turn on `total_points` is NULL and `wrapped_at_turn` names the turn --
  the same refusal `arena/ai_baseline.research_wrap` makes for an AI seat, sharing
  the one helper rather than re-deriving the arithmetic.

Only OUR nation is written. The per-school levels exist only in our own player file,
and a rival's research total, while visible in the score rows, is a different fact
with a different freshness problem (see `belief_dominion`'s note) -- it is not folded
in here under the same basis.
"""
from __future__ import annotations

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.research_state import RESEARCH_FIELD_MAX, observed_levels, wrapped
from dominions.agent.types import Observation

#: School id -> column name. The ids are the engine's own
#: (`DominionsEnv.set_research_priority`, dom6manual.pdf p.73).
SCHOOLS = {0: "conjuration", 1: "alteration", 2: "evocation", 3: "construction",
           4: "enchantment", 5: "thaumaturgy", 6: "blood_magic"}


class ResearchTracker:
    """Tracker: the seven school levels and the research total, per turn."""

    name = "research"
    version = 1
    needs = ("nation.research_total", "nation.research_per_school")

    tables = (
        TableSpec("belief_research",
                  {"nation": "INTEGER",
                   **{col: "INTEGER" for col in SCHOOLS.values()},
                   "total_points": "INTEGER", "wrapped_at_turn": "INTEGER", "unknown": "TEXT"},
                  key=("nation",),
                  volatility={col: Volatility.SLOW.value for col in SCHOOLS.values()}
                  | {"total_points": Volatility.SLOW.value}),)

    def update(self, obs: Observation, store: BeliefStore) -> None:
        state = obs.nation_state or {}
        levels = observed_levels(obs)          # {} when absent, stale or malformed
        unknown: list[str] = []
        if levels:
            basis = "own research block"
            confidence = 1.0
        else:
            confidence = 0.0
            error = state.get("research_levels_decode_error")
            basis = f"school levels unreadable: {error}" if error else "school levels not observed this turn"
            unknown.append("school_levels")

        history = sorted((r for r in store.read("belief_research", nation=obs.nation_id)
                          if r["turn"] < obs.turn), key=lambda r: r["turn"])
        # The comparison is against the last total we could actually READ: a turn whose
        # nation record was unreadable leaves a NULL, and a NULL is not evidence of a fall.
        last_total = next((r["total_points"] for r in reversed(history) if r["total_points"] is not None), None)
        wrapped_at = next((r["wrapped_at_turn"] for r in reversed(history) if r["wrapped_at_turn"] is not None), None)
        already_wrapped = wrapped_at is not None
        reading = state.get("research")
        total = None
        if type(reading) is not int or reading < 0:
            unknown.append("total_points")
        elif already_wrapped:
            unknown.append("total_points")     # the field wrapped earlier; no reading past it is a total
        elif wrapped(last_total, reading):
            wrapped_at = obs.turn
            unknown.append("total_points")
            basis = (f"{basis}; the stored total fell, so the uint16 wrapped above "
                     f"{RESEARCH_FIELD_MAX} points and no total is recoverable from here")
        else:
            total = reading

        unknown.append("priority_school")      # the current research order is in order_audit, not here
        store.write("belief_research", [{
            "turn": obs.turn, "turn_seen": obs.turn, "confidence": confidence, "basis": basis,
            "nation": obs.nation_id,
            **{col: levels.get(school) for school, col in SCHOOLS.items()},
            "total_points": total, "wrapped_at_turn": wrapped_at, "unknown": ",".join(unknown)}])
