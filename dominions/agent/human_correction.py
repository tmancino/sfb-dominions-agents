#!/usr/bin/env python3
"""The CAPTURE half of a DAgger signal: what a PERSON changed about the harness's orders.

Plain English. In LIVE play (`arena/live_play.py`) the harness writes and seals Ulm's
orders, the person opens that same turn in the real client, edits whatever they disagree
with and ends the turn. The client's upload then overwrites the harness's sealed `.2h`.
Until now the only thing kept from that exchange was "the bytes changed" -- a single
boolean printed to the console and thrown away. The most valuable training example this
project can get (a correction by a real player, on a real position, exactly where the
policy was wrong) was being discarded at the instant it was produced.

This module decodes BOTH files -- the harness's proposal and the person's submission --
with `formats/decode_2h.py` and writes one row per decision the person could have touched.

## What a row is

One row per commander (`squad_slot = COMMANDER_SLOT`, the strategic-map order plus his own
battle setup) and one row per squad under him (`squad_slot` = the squad's slot, battle
setup only; a squad has no map order). `changed` says whether the person moved that one
decision, and `changed_fields` names which fields moved.

## Every row is written, including "the person agreed"

DAgger wants both halves. A decision the person LEFT ALONE is a labelled positive: the
policy was already right there, and a corrections-only table would silently turn the
dataset into "everything the harness does is wrong". So a row is written whether or not
the two files differ, and `changed` is the label.

The same discipline applies one level up, exactly as `beliefs/active_globals.py` does it:
"nothing was changed" and "we could not read the pair" are different facts and BOTH are
recorded. A pair that cannot be trusted -- either file undecodable, or the two files
holding DIFFERENT turns (the game hosted in between, so the person's file is the answer to
a later position and is not a correction of this proposal at all) -- gets one sentinel row,
`commander_id = UNREADABLE`, `confidence = 0.0`, and the reason in `basis`. It is never
written as agreement.

## Why this is NOT the deliberate-mode distillation record

`agent/coordinator.py::_log_deliberation` writes one JSON line per DELIBERATE turn: every
lane's ranked `Proposal`, the deliberator's choice index per lane, and what Synthesis
applied. That shape exists because an LLM was handed a ranked menu and picked from it, so
the label is "which alternative", scoped to a lane.

A person in the client gets no menu, no lanes and no alternatives. They overwrite bytes.
The only ground truth available at this seam is (commander, what was proposed, what was
submitted) -- there is no choice index to record and no lane to attribute the change to.
Forcing that into the deliberation record's shape would mean inventing a Proposal list the
person never saw. The two are therefore kept apart on purpose; they are joinable after the
fact on `turn`, which is what a later aggregation step would use.
"""
from __future__ import annotations

from pathlib import Path

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.formats import decode_2h as d2h

#: `squad_slot` of the row that carries a commander's OWN decisions (his map order and his
#: own battle setup). Real squad slots are >= 0.
COMMANDER_SLOT = -1

#: `commander_id` of the one row that says "this pair could not be read as a correction".
UNREADABLE = -1

#: Present in the proposal only, in the submission only, or in both. A commander the person
#: never saw (the harness proposed for a unit the client dropped) is not a correction, and a
#: commander only the person's file holds is not one either -- but both are recorded.
IN_BOTH, PROPOSED_ONLY, HUMAN_ONLY = "both", "proposed_only", "human_only"

TABLE = TableSpec(
    "human_correction",
    {
        "commander_id": "INTEGER",
        "squad_slot": "INTEGER",
        "squad_id": "INTEGER",
        "presence": "TEXT",
        "proposed_move": "INTEGER",
        "proposed_destination": "INTEGER",
        "proposed_battle_order": "INTEGER",
        "proposed_target": "INTEGER",
        "proposed_formation": "INTEGER",
        "human_move": "INTEGER",
        "human_destination": "INTEGER",
        "human_battle_order": "INTEGER",
        "human_target": "INTEGER",
        "human_formation": "INTEGER",
        "changed": "INTEGER",
        "changed_fields": "TEXT",
    },
    key=("commander_id", "squad_slot"),
)

#: The fields compared, per row kind. A squad has no strategic-map order and a commander has
#: no formation -- comparing a field that does not exist on that row would invent changes.
COMMANDER_FIELDS = ("move", "destination", "battle_order", "target")
SQUAD_FIELDS = ("battle_order", "target", "formation")


class Unreadable(Exception):
    """This pair of files cannot be read as one turn's proposal and its correction."""


def _decisions(data: bytes, hp_by_type: dict[int, int]) -> dict[tuple[int, int], dict]:
    """Every decision in one `.2h`, keyed by (commander instance id, squad slot)."""
    records = d2h.unit_records(data, hp_by_type)
    out: dict[tuple[int, int], dict] = {}
    for commander in d2h.find_commanders(data, records):
        move = d2h.read_move_order(data, commander)
        out[(commander.instance_id, COMMANDER_SLOT)] = {
            "squad_id": None,
            "move": move.order,
            "destination": move.destination,
            "battle_order": commander.order,
            "target": commander.target,
            "formation": None,
        }
        for squad in commander.squads:
            out[(commander.instance_id, squad.slot)] = {
                "squad_id": squad.squad_id,
                "move": None,
                "destination": None,
                "battle_order": squad.order,
                "target": squad.target,
                "formation": squad.formation,
            }
    return out


def _sentinel(turn: int, why: str) -> list[dict]:
    return [{
        "turn": turn, "turn_seen": turn, "confidence": 0.0, "basis": why,
        "commander_id": UNREADABLE, "squad_slot": COMMANDER_SLOT, "squad_id": None,
        "presence": None,
        "proposed_move": None, "proposed_destination": None, "proposed_battle_order": None,
        "proposed_target": None, "proposed_formation": None,
        "human_move": None, "human_destination": None, "human_battle_order": None,
        "human_target": None, "human_formation": None,
        "changed": None, "changed_fields": None,
    }]


def diff(proposed: bytes, human: bytes, hp_by_type: dict[int, int]) -> tuple[int, list[dict]]:
    """`(turn, rows)` for one proposal/submission pair. Raises `Unreadable` when the pair
    is not one turn's proposal and its correction -- the caller writes the sentinel row."""
    try:
        proposed_turn = d2h.read_header(proposed).turn
        human_turn = d2h.read_header(human).turn
    except d2h.NotA2hFile as exc:
        raise Unreadable(f"not a .2h file: {exc}") from exc
    if proposed_turn != human_turn:
        raise Unreadable(
            f"the harness proposed turn {proposed_turn} and the submitted file holds turn "
            f"{human_turn}: the game hosted in between, so this is not a correction of that proposal")

    before, after = _decisions(proposed, hp_by_type), _decisions(human, hp_by_type)
    rows = []
    for key in sorted(set(before) | set(after)):
        commander_id, squad_slot = key
        p, h = before.get(key), after.get(key)
        presence = IN_BOTH if (p and h) else (PROPOSED_ONLY if p else HUMAN_ONLY)
        fields = COMMANDER_FIELDS if squad_slot == COMMANDER_SLOT else SQUAD_FIELDS
        if presence == IN_BOTH:
            moved = [f for f in fields if p[f] != h[f]]
            basis = "decode_2h: the harness's sealed .2h against the file the person submitted"
        else:
            moved = []
            basis = (f"decode_2h: this commander/squad is in the {presence.split('_')[0]} file only, "
                     "so no decision of the person's can be read from it")
        rows.append({
            "turn": human_turn, "turn_seen": human_turn, "confidence": 1.0, "basis": basis,
            "commander_id": commander_id, "squad_slot": squad_slot,
            "squad_id": (p or h)["squad_id"], "presence": presence,
            "proposed_move": p and p["move"],
            "proposed_destination": p and p["destination"],
            "proposed_battle_order": p and p["battle_order"],
            "proposed_target": p and p["target"],
            "proposed_formation": p and p["formation"],
            "human_move": h and h["move"],
            "human_destination": h and h["destination"],
            "human_battle_order": h and h["battle_order"],
            "human_target": h and h["target"],
            "human_formation": h and h["formation"],
            "changed": int(bool(moved)) if presence == IN_BOTH else None,
            "changed_fields": ",".join(moved) if moved else None,
        })
    return human_turn, rows


def capture(store: BeliefStore, proposed: bytes, human: bytes, *, gamedata_db: Path,
            turn: int | None = None) -> int:
    """Decode the pair, write one row per decision, and return the number of rows written.

    An unreadable pair writes the ONE sentinel row instead, so a turn is never silently
    absent from the table -- silence there would read as "the person changed nothing".
    """
    store.register(TABLE)
    hp_by_type = d2h.hp_by_type_from_db(Path(gamedata_db))
    try:
        turn, rows = diff(proposed, human, hp_by_type)
    except Unreadable as exc:
        turn = _turn_of(proposed, _turn_of(human, turn))
        if turn is None:
            raise                       # no turn to file the sentinel under: fail loud
        rows = _sentinel(turn, str(exc))
    return store.write("human_correction", rows)


def _turn_of(data: bytes, default: int | None) -> int | None:
    try:
        return d2h.read_header(data).turn
    except Exception:
        return default
