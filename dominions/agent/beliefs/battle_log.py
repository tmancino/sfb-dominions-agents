#!/usr/bin/env python3
"""`BattleLog`: one row per FOUGHT BATTLE -- who attacked, who defended, who won, and
what each side spent.

Plain English. Until now the harness could only see a war where GROUND MOVED. If another
nation marched on us and we threw them back without losing the province, nothing in the
belief store said a battle had happened at all: `war_timeline()` (PR #1494) infers wars
from our own marches and from provinces changing hands, so a successful defence is
invisible to it, and `belief_play_outcome` -- the one table that grades a fight -- holds
zero rows in every finished v12-round18 game.

That zero is not a wiring fault. `PlayOutcomes` IS composed into the intel staff, and
`obs.battles` really is populated. It fails on evidence: `formats/trn_battles.casualties()`
decides a unit died only if it is still in the live unit array with zero hit points. A
unit that falls is simply GONE from that array, so it lands in the `unknown` bucket
instead, and `PlayOutcomes` (rightly) refuses any side with a non-empty `unknown` map.
Measured over the 48 real turn files of the four finished v12-round18 games: 71 battle
blocks, 25 excluded as non-binary or not ours, and all 46 remaining excluded because
every one of them has a non-empty `unknown` map and an EMPTY `died` map. Nothing survives.

This table therefore reads a DIFFERENT and stronger witness, one the engine writes about
itself and which does not depend on inferring death from a survivor list.

## What it reads -- already decoded, nothing new invented

| source | what it contributes |
|---|---|
| the native battle message (`obs.messages`, `type_code` 4) | that a battle was reported to us at all -- including a defence where no ground changed hands |
| its `battle_outcome` (`formats/message_outcomes.battle_outcome`) | `winner_side`, our own `observer_side`, and the opponent's REPORTED NAME, from explicit native English result text |
| its `battle_summary.replay` (`formats/message_battles.summaries`) | the `_VCR` replay header the native reader itself selects by seed: `province_id`, `attacker_nation`, `defender_nation`, `mode`. This is the ENGINE's own record of which side marched in |
| its `battle_summary.counts` / `counts_by_type` (`formats/trn_battle_summary`) | per side, before-and-after soldier and commander counts -- committed, survived, killed -- with province defence kept as its own group |
| `attack_mission` of the previous turn | our own orders: did WE march on this province. A corroborating witness, never the primary one |
| `obs.provinces` | who owns the province in THIS turn's file, i.e. after the battle |

## Initiative -- who struck first

`initiative` is `us` / `them` / `unknown`, and it is taken from the replay header's
`attacker_nation`, because that is the engine stating which side was the attacking force.
Our own `attack_mission` for the previous turn is written to `we_ordered_attack` beside
it as a separate, checkable column; the two are never merged into one number. When no
replay header matched the message's seed, the header fields are `NULL`, `initiative` is
`unknown`, and `confidence` is 0.0 -- not a guess from the result text.

## What is deliberately left unknown

* A battle whose summary table did not decode (an ambiguous seed, or a replay layout
  `formats/message_battles` has no evidence for) keeps its row -- a battle WAS fought and
  that is the fact this table exists to record -- but every count column is `NULL`.
* `killed` is `NULL` for a side whose post-battle type counts INCREASED
  (`trn_battle_summary.counts` refuses to call that a casualty count). It is carried
  through as `NULL`, never as zero.
* Province defence is the DEFENDER's, and is kept in its own `pd_*` columns rather than
  folded into the defender's soldiers.
* A battle between two OTHER nations is recorded with `our_side` = `not_involved` and no
  opponent: we are not in it.
"""
from __future__ import annotations

import json
import struct

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation
from dominions.formats import message_battles

#: The native replay layouts `formats/message_battles.summaries` is willing to decode.
#: Listed here for the row label only; that module owns detection.
_SCOPES = message_battles.DECODED_SCOPES


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _message_header(message: dict) -> tuple[int | None, int | None]:
    """`(seed, province)` from the message's own header, read exactly as
    `formats/message_battles.summaries` reads it to select the replay."""
    try:
        seed, province = struct.unpack_from("<2i", bytes.fromhex(message["header_hex"]))
    except (KeyError, TypeError, ValueError, struct.error):
        return None, None
    return seed, province


def _side_counts(counts: dict | None, side: str) -> dict[str, int | None]:
    """`total`/`killed` for soldiers and commanders of one summary group, or all `None`.

    An absent group is not evidence of an empty army, and an unresolved death count stays
    `None` (see `trn_battle_summary.counts`)."""
    block = (counts or {}).get(side) or {}
    out: dict[str, int | None] = {}
    for kind in ("soldiers", "commanders"):
        record = block.get(kind) or {}
        out[kind] = _int(record.get("total"))
        out[f"{kind}_killed"] = _int(record.get("killed"))
    return out


def ordered_attacks(store: BeliefStore, turn: int) -> set[int]:
    """Provinces our commanders really marched on, on `turn` -- `attack_mission` is
    written only after a successful host, so it is an order that happened."""
    out = set()
    for mission in store.read("attack_mission", turn=turn):
        target = _int(mission.get("target"))
        if target is not None:
            out.add(target)
    return out


class BattleLog:
    """Tracker: every battle reported in this turn's file, with sides, initiative and cost."""

    name = "battle_log"
    version = 1
    needs = ("message.battle", "province.owner")

    tables = (
        TableSpec(
            "belief_battle",
            {
                "province": "INTEGER",
                "battle_ref": "TEXT",
                "our_side": "TEXT",
                "initiative": "TEXT",
                "initiative_basis": "TEXT",
                "we_ordered_attack": "INTEGER",
                "attacker_nation": "INTEGER",
                "defender_nation": "INTEGER",
                "opponent_nation": "INTEGER",
                "opponent_name": "TEXT",
                "winner_side": "TEXT",
                "we_won": "INTEGER",
                "battle_kind": "TEXT",
                "our_soldiers": "INTEGER",
                "our_soldiers_killed": "INTEGER",
                "our_commanders": "INTEGER",
                "our_commanders_killed": "INTEGER",
                "their_soldiers": "INTEGER",
                "their_soldiers_killed": "INTEGER",
                "their_commanders": "INTEGER",
                "their_commanders_killed": "INTEGER",
                "pd_soldiers": "INTEGER",
                "pd_soldiers_killed": "INTEGER",
                "province_owner_after": "INTEGER",
                "province_held": "INTEGER",
                "losses_by_type": "TEXT",
                "result_text": "TEXT",
            },
            key=("province", "battle_ref"),
            volatility={
                "initiative": Volatility.FIXED.value,
                "attacker_nation": Volatility.FIXED.value,
                "defender_nation": Volatility.FIXED.value,
                "winner_side": Volatility.FIXED.value,
            },
        ),
    )

    def update(self, obs: Observation, store: BeliefStore) -> None:
        us = _int(obs.nation_id)
        if us is None:
            return
        messages = [m for m in (getattr(obs, "messages", None) or [])
                    if m.get("type_code") == 4]
        if not messages:
            return
        marched = ordered_attacks(store, obs.turn - 1)
        owner_now = {p["province_id"]: _int(p.get("owner"))
                     for p in (getattr(obs, "provinces", None) or [])
                     if not p.get("untagged")}
        rows = []
        for message in messages:
            row = self._row(message, us, marched, owner_now, obs.turn)
            if row is not None:
                rows.append(row)
        if rows:
            store.write("belief_battle", rows)

    def _row(self, message, us, marched, owner_now, turn) -> dict | None:
        seed, header_province = _message_header(message)
        summary = message.get("battle_summary") or {}
        replay = summary.get("replay") or {}
        outcome = message.get("battle_outcome") or {}

        province = _int(replay.get("province_id"))
        if (summary.get("context") or {}).get("scope") == "assassination":
            # A night attack's replay header carries no province (it is 0); the
            # message that reports it names the real one. Without this the whole
            # class of them piles onto province 0.
            province = header_province
        if province is None:
            province = header_province
        if province is None:
            # Without the message's own header there is nothing to key the row on, and a
            # row with no province would be a battle we cannot place. Refuse it.
            return None
        battle_ref = f"seed:{seed}" if seed is not None else f"msg:{message.get('index')}"

        attacker = _int(replay.get("attacker_nation"))
        defender = _int(replay.get("defender_nation"))
        # The engine's own attacker/defender stamp. `observer_side` from the result text
        # agrees with it wherever both exist, but it is the header that is authoritative:
        # the text is fog-limited English, the header is the replay the engine selected.
        if attacker is None or defender is None:
            our_side, initiative, opponent = "unknown", "unknown", None
            basis = ("a battle was reported to us, but no unique native replay header "
                     f"matched its seed ({summary.get('reason', 'no replay')}); sides and "
                     "counts are unknown, not assumed")
            confidence = 0.0
        elif us == attacker:
            our_side, initiative, opponent = "attacker", "us", defender
            basis = "the native replay header names us as the attacking force"
            confidence = 1.0
        elif us == defender:
            our_side, initiative, opponent = "defender", "them", attacker
            basis = "the native replay header names us as the defending force"
            confidence = 1.0
        else:
            our_side, initiative, opponent = "not_involved", "not_ours", None
            basis = ("a battle between two other nations, witnessed in our inbox; we took "
                     "no side in it, so no initiative is ours -- `attacker_nation` and "
                     "`defender_nation` still carry who struck whom")
            confidence = 1.0

        counts = summary.get("counts")
        attacker_counts = _side_counts(counts, "attacker")
        defender_counts = _side_counts(counts, "defender")
        pd_counts = _side_counts(counts, "province_defence")
        if our_side == "attacker":
            ours, theirs = attacker_counts, defender_counts
        elif our_side == "defender":
            ours, theirs = defender_counts, attacker_counts
        else:
            ours = theirs = {k: None for k in attacker_counts}

        winner = outcome.get("winner_side")
        we_won = None
        if winner in ("attacker", "defender") and our_side in ("attacker", "defender"):
            we_won = int(winner == our_side)

        owner_after = owner_now.get(province)
        held = None
        if owner_after is not None and owner_after >= 0 and our_side in ("attacker", "defender"):
            held = int(owner_after == us)

        scope = ((summary.get("context") or {}).get("scope")
                 or ("province_battle" if counts else "unknown"))
        # The REAL name, preferred from the native result text, which names the nation as
        # the game itself reports it ("Vanheim"). The game-data lookup is the fallback
        # for a battle whose text named nobody.
        # A battle we are not in has no opponent OF OURS to name.
        observer = our_side if our_side in ("attacker", "defender") else outcome.get("observer_side")
        opponent_name = None
        if our_side != "not_involved" and observer in ("attacker", "defender"):
            other = "defender" if observer == "attacker" else "attacker"
            opponent_name = (outcome.get(other) or {}).get("reported_name")
        if opponent_name is None and opponent is not None:
            from dominions.agent.briefing import nation_name

            opponent_name = nation_name(opponent)

        if counts is None and confidence > 0.0:
            basis += ("; the battle is real but its summary table did not decode "
                      f"({summary.get('reason', 'no summary')}), so every count is unknown")

        return {
            "turn": turn,
            # The fight happened while the previous turn's orders were hosted; this file
            # is the first report of it.
            "turn_seen": turn - 1,
            "confidence": confidence,
            "basis": basis,
            "province": province,
            "battle_ref": battle_ref,
            "our_side": our_side,
            "initiative": initiative,
            "initiative_basis": basis,
            "we_ordered_attack": int(province in marched) if province else None,
            "attacker_nation": attacker,
            "defender_nation": defender,
            "opponent_nation": opponent,
            "opponent_name": opponent_name,
            "winner_side": winner,
            "we_won": we_won,
            "battle_kind": outcome.get("battle_kind") or scope,
            "our_soldiers": ours["soldiers"],
            "our_soldiers_killed": ours["soldiers_killed"],
            "our_commanders": ours["commanders"],
            "our_commanders_killed": ours["commanders_killed"],
            "their_soldiers": theirs["soldiers"],
            "their_soldiers_killed": theirs["soldiers_killed"],
            "their_commanders": theirs["commanders"],
            "their_commanders_killed": theirs["commanders_killed"],
            "pd_soldiers": pd_counts["soldiers"],
            "pd_soldiers_killed": pd_counts["soldiers_killed"],
            "province_owner_after": owner_after,
            "province_held": held,
            "losses_by_type": (json.dumps(summary.get("counts_by_type"), sort_keys=True)
                               if summary.get("counts_by_type") else None),
            "result_text": outcome.get("result_text"),
        }
