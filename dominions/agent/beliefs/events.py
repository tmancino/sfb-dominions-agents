"""`EventTracker`: the engine's province EVENT MESSAGES as beliefs the staff can plan on
(user 2026-09-05: "mine the corpus for events that occur and what they mean; these are
special event messages that turn into attacks, etc.").

Plain English. Every turn the engine writes, inside each province's record, the messages a
player reads on the turn screen: "Some barbarian scouts have been caught ... preparing for a
large-scale attack!", "A handful of gems have been found", "Famine has struck", "<province>
was conquered by <nation>". `formats/trn_events.read_events` decodes them; this tracker
classifies each by KIND from `gamedata/event_messages.json` (a catalogue of the 818 distinct
texts seen in 10,048 messages across our games, with the keyword families that name a kind)
and writes one `belief_event` row per province per message per turn:

  kind        attack | threat | conquest | gems | gold | faith_up | faith_down | unrest |
              population | trade | omen | other
  message     the text
  actor       for a conquest, who took it (a nation name), else ''

and publishes `ctx.features["events"]` (this turn's rows) and `ctx.features["threats"]`
(provinces of ours with a `threat` or `attack` this turn) for the lanes: the military keeps a
threatened province's stack home (see `ExpansionDecider`), the church reads faith events,
the miner will read gem finds. What each kind DOES to the province next turn (unrest, gold,
gems, losses) is the next thing to learn from the ledger: the rows are the material.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.perception import Observation

CATALOGUE = Path(__file__).resolve().parents[2] / "gamedata" / "event_messages.json"
_KINDS: dict[str, list[str]] | None = None
_CONQUEST = re.compile(r"^(.*) was conquered by (.*)$")


def kinds() -> dict[str, list[str]]:
    global _KINDS
    if _KINDS is None:
        _KINDS = json.loads(CATALOGUE.read_text())["kinds"] if CATALOGUE.exists() else {}
    return _KINDS


def kind_of(message: str) -> str:
    low = message.lower()
    for kind, words in kinds().items():
        if any(w.lower() in low for w in words):
            return kind
    return "other"


class EventTracker:
    needs = ("province.events",)
    name = "events"
    version = 1
    tables = (TableSpec("belief_event",
                        {"province": "INTEGER", "kind": "TEXT", "message": "TEXT", "actor": "TEXT", "season": "TEXT", "event_year": "INTEGER"},
                        key=("province", "message")),)

    def update(self, obs: Observation, store: BeliefStore) -> None:
        rows = observed_events(obs)
        if rows:
            store.write("belief_event", rows)


def observed_events(obs):
    """Classify this player's current event messages without requiring a tracker."""
    rows = []
    for e in getattr(obs, "events", None) or []:
        kind = kind_of(e["message"])
        m = _CONQUEST.match(e["message"])
        rows.append({"turn": obs.turn, "turn_seen": obs.turn, "confidence": 1.0, "basis": "trn:province record",
                     "province": int(e["province"]), "kind": kind, "message": e["message"][:300],
                     "actor": (m.group(2).strip() if m else ""), "season": e.get("season", ""), "event_year": e.get("year")})
    return rows


_SEASONS = tuple(f"{prefix}{season}" for season in ("Spring", "Summer", "Fall", "Winter")
                 for prefix in ("Early ", "", "Late "))


def event_turn(season, year):
    """Engine calendar: year 0 Early Spring is turn 1; year 1 begins turn 13."""
    if season not in _SEASONS or not isinstance(year, int) or year < 0:
        return None
    return year * 12 + _SEASONS.index(season) + 1


def fresh_threats(obs, rows, *, warning_horizon=1):
    """Current owned unresolved warning provinces; horizon is a policy, not a probability.

    Default remains one turn until a longer response policy is evaluated.
    A matching barbarian attack resolves that warning; unrelated attacks do not.
    """
    if type(warning_horizon) is not int or warning_horizon < 1:
        raise ValueError("warning_horizon must be a positive integer")
    own = {p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id}
    threats = set()
    for row in rows:
        start = event_turn(row.get('season'), row.get('event_year'))
        if row['province'] not in own or row['kind'] != 'threat' or start is None:
            continue
        if not 0 <= obs.turn - start < warning_horizon:
            continue
        barbarian = 'barbarian' in row.get('message', '').lower()
        resolved = any(a['province'] == row['province'] and a['kind'] == 'attack'
                       and barbarian and 'barbarian' in a.get('message', '').lower()
                       and (event_turn(a.get('season'), a.get('event_year')) is not None)
                       and start <= event_turn(a.get('season'), a.get('event_year')) <= obs.turn
                       for a in rows)
        if not resolved:
            threats.add(row['province'])
    return sorted(threats)
