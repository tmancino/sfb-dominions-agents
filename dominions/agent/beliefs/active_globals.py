#!/usr/bin/env python3
"""`ActiveGlobals`: the client's F6 screen, written down every turn.

Plain English. A global enchantment is world state, not nation state -- the engine keeps
one short list for the whole world, only a handful fit, the same enchantment can never be
up twice, and one costs 50-150 gems. `formats/trn_globals.py` decodes that list out of our
own turn file and `agent/perception.py` publishes it every turn as
`nation_state["active_globals"]`. Until now NOTHING wrote it down. The only reader was
`agent/global_rituals.py`, at the moment a new cast was being considered, and the list was
thrown away the instant that decision was made.

The cost of that was paid on 2026-09-18: asked "did the Riches from Beneath we cast on turn
67 actually take?", the only way to answer was to re-host an archived turn of a finished
game in an isolated copy and read the list by hand. This tracker makes that a `SELECT`.

## The table

One row per record the decode returns, per turn, in `belief_active_globals`:

| column | where it comes from |
|---|---|
| `slot` | the record's own index in the list (0, 1, 2 ...). `formats.trn_globals.read_globals` refuses a record whose index is not its position, so list order IS the index |
| `spell_id` | `spells.id` of the spell that is up |
| `enchantment` | `effects_spells.raw_argument` -- the engine's own enchantment number |
| `caster_id` | the casting commander's instance id |
| `nation` | the owning nation id |
| `ours` | 1 when `nation` is our own `obs.nation_id`, else 0. Not decoded -- it is the comparison of two facts we already hold |
| `duration_counter` | the record's +18 uint16, verbatim. **Its meaning is NOT established** -- see below |
| `first_seen_turn` | the earliest turn of the UNBROKEN run of turns on which we have seen this same (spell, nation, caster) up. Our first sighting, never a claim about the cast turn |
| `readable` | 1 for a decoded record; 0 for the one sentinel row described below |

## "Nothing is up" and "we cannot see" are different, and both are written

`formats/trn_globals.py` is explicit that an empty list ("we read the array, it holds
nothing") and a `NoGlobalArray` ("we could not find or trust the array") buy very different
decisions, and perception keeps them apart by leaving the key ABSENT on a failure. A table
that wrote zero rows for both would destroy that distinction the moment it was queried.

So: a turn whose array could not be read gets ONE row, `slot = -1`, `readable = 0`,
`confidence = 0.0`, every decoded column NULL, and the decoder's own error text in `basis`.
A turn that really has no globals up gets NO rows and is readable by its absence from the
unreadable set. A caller must check for `readable = 0` before reading an empty result as
"the world is clear".

## The countdown field, stated as honestly as its source states it

`formats/trn_globals.py` says of the +18 uint16: it "starts at 999 on the turn of the cast
and drops by exactly one per hosted turn; whether it is a lifetime or an ordering key is NOT
established here". Reading the archived turn files of a real finished campaign
(v12-round17, 2026-09-18) does not settle it either -- the value is 1 on most live records
and 999 / 974 / 952 / 26 on others. This tracker therefore stores the number and names the
column `duration_counter` because that is the name its decoder gives it; it does NOT convert
it to turns remaining, and no consumer should, until somebody proves what it counts.
"""
from __future__ import annotations

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

#: The one row that says "this turn's global array could not be read".
UNREADABLE_SLOT = -1


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class ActiveGlobals:
    """Tracker: the global enchantments actually up in the world, one row per turn per slot."""

    name = "active_globals"
    version = 1
    needs = ("nation.active_globals",)

    tables = (
        TableSpec(
            "belief_active_globals",
            {
                "slot": "INTEGER",
                "spell_id": "INTEGER",
                "enchantment": "INTEGER",
                "caster_id": "INTEGER",
                "nation": "INTEGER",
                "ours": "INTEGER",
                "duration_counter": "INTEGER",
                "first_seen_turn": "INTEGER",
                "readable": "INTEGER",
            },
            key=("slot",),
            volatility={
                "spell_id": Volatility.FAST.value,
                "nation": Volatility.FAST.value,
                "duration_counter": Volatility.FAST.value,
                "first_seen_turn": Volatility.FIXED.value,
            },
        ),
    )

    def update(self, obs: Observation, store: BeliefStore) -> None:
        turn = obs.turn
        state = getattr(obs, "nation_state", None) or {}
        # Perception leaves the key ABSENT (not empty) when the decode failed, and records
        # why alongside it. Reading a missing key as "none up" is the exact mistake
        # formats/trn_globals.py exists to prevent.
        if "active_globals" not in state:
            error = state.get("active_globals_decode_error") or "no active-global reading published this turn"
            store.write("belief_active_globals", [{
                "turn": turn, "turn_seen": turn, "confidence": 0.0,
                "basis": f"global array unreadable: {error}",
                "slot": UNREADABLE_SLOT, "spell_id": None, "enchantment": None,
                "caster_id": None, "nation": None, "ours": None,
                "duration_counter": None, "first_seen_turn": None, "readable": 0,
            }])
            return

        us = _int(getattr(obs, "nation_id", None))
        # Last turn's rows, keyed by the identity of the enchantment itself, so a global
        # that merely MOVED slot keeps its first-sighting turn while a lapsed-and-recast
        # one (a gap in the run) starts a new one.
        previous = {}
        for row in store.read("belief_active_globals", turn=turn - 1):
            if row.get("readable"):
                previous[(row.get("spell_id"), row.get("nation"), row.get("caster_id"))] = row

        rows = []
        for slot, record in enumerate(state["active_globals"] or ()):
            spell_id = _int(record.get("spell_id"))
            nation = _int(record.get("nation"))
            caster = _int(record.get("caster_id"))
            prior = previous.get((spell_id, nation, caster))
            first_seen = _int(prior.get("first_seen_turn")) if prior else None
            rows.append({
                "turn": turn, "turn_seen": turn, "confidence": 1.0,
                "basis": "formats/trn_globals: active-global record decoded from this turn's .trn",
                "slot": slot,
                "spell_id": spell_id,
                "enchantment": _int(record.get("enchantment")),
                "caster_id": caster,
                "nation": nation,
                "ours": None if (us is None or nation is None) else int(nation == us),
                "duration_counter": _int(record.get("duration_counter")),
                "first_seen_turn": turn if first_seen is None else first_seen,
                "readable": 1,
            })
        store.write("belief_active_globals", rows)
