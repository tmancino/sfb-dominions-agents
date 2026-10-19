#!/usr/bin/env python3
"""`PeaceOffers`: what happened to the peace we asked for.

Plain English. The harness can now really ask a nation that is fighting us for a
non-aggression pact -- `formats/diplomatic_missive.py` writes the client's own
"Send diplomatic missive" order, and `DiplomacyDecider` offers it while overextended.
Asking is not the same as getting. Until this tracker, nothing in the harness ever
learned the ANSWER: the order was written, `order_audit` recorded it as applied, and
the empire went on treating the nation as an enemy forever, whether it had accepted or
spat on the offer.

That is the gap this closes. The engine does report the answer, in the player's own
turn inbox, and these are its own strings (read out of the shipped binary
`dom6_amd64`, offsets as `strings -a` numbers them):

| string | what it is |
|---|---|
| 81409 `Let it be known that %s proposes peace and a non-aggression pact between our nations...` | the proposal, as the RECIPIENT sees it |
| 81411 `The proposed peace and non-aggression pact between %s and %s has been accepted.` | **accepted** |
| 81414 `This is clearly a sign of disrespect towards %s and there shall be no non-aggression pacts between %s and %s.` | **declined** |
| 82092 `A diplomatic emissary was sent last month, we are currently waiting for him to return.` | one outstanding missive at a time |

Only the fixed parts of those sentences are matched -- never a `%s`, never a guess at
the message's type code, which no capture has pinned. The nations are read back out of
the text by NAME, which is how the inbox names them everywhere else ("Eriu attacked
Vanheim and won."), resolved against `gamedata.nations` and restricted to the nations
actually in this game.

## What it writes

* `belief_peace_offer` -- one row per nation we have asked: the turn we asked, the
  status (`offered` / `accepted` / `declined`), the turn it resolved, and the engine
  sentence that resolved it. A status is only ever moved by a sentence the engine
  wrote; nothing here ages an unanswered offer into a refusal.
* `belief_relation` -- on an ACCEPTED pact only. This is the first writer of that
  table in the project: `agent/decider.py`, `agent/lanes/military.py`,
  `agent/briefing.py` and `agent/campaign_focus.py` have all READ it since it was
  designed, and every one of them fell through to "no political tracker" because no
  tracker ever wrote a row (`documents/diplomacy-and-treaties.md`, 2026-09-16 audit).
  A pact the engine confirms is exactly the fact those four readers want, so it is
  written as `kind="nap"`, `source="engine"`, and nothing else is.

## What it deliberately does NOT do

* **It never attributes a reply it cannot name.** If the sentence carries no nation
  name this game knows, or more than one, the reply is left unattributed and every
  outstanding offer stays `offered`. Handing it to "the only offer outstanding" would
  be a guess, and a wrong pact belief is worse than no pact belief.
* **It does not read incoming proposals.** The engine's 81409 sentence means another
  nation has asked US for a pact, and accepting one is a real client verb
  ("Accept non-aggression pact with %s", string 76466) whose order bytes have never
  been captured. Recording an offer we cannot answer would invite exactly the kind of
  order the harness must refuse to invent. Scoped as follow-up in
  `documents/diplomacy-and-treaties.md`.
* **It does not infer a pact from quiet.** A nation that has simply stopped attacking
  us is not a nation that signed anything.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.beliefs.war_status import lane_features
from dominions.agent.types import Observation

#: The fixed halves of the engine's own accept / decline sentences. No `%s` is inside
#: any of these fragments, so nothing here depends on a name or a number.
ACCEPTED_MARKERS = ("non-aggression pact between", "has been accepted")
DECLINED_MARKER = "there shall be no non-aggression pacts between"

#: Statuses, in the order they can only ever move.
OFFERED, ACCEPTED, DECLINED = "offered", "accepted", "declined"
_RESOLVED = (ACCEPTED, DECLINED)


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def nation_names(gamedata_db: Path | str | None, nations) -> dict[int, str]:
    """`{nation id -> its game-data name}` for the nations in THIS game.

    Restricted to the ids given: a reply may only ever be attributed to a nation that
    is actually playing, so "Ulm" in a sentence can never resolve to some era's Ulm
    that is not in this game. An unreadable database yields an empty map, and with an
    empty map nothing is ever attributed -- unknown stays unknown.
    """
    ids = {n for n in (_int(n) for n in nations) if n is not None}
    if not ids or gamedata_db is None:
        return {}
    try:
        uri = Path(gamedata_db).resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as con:
            rows = con.execute("SELECT id, name FROM nations").fetchall()
    except (sqlite3.Error, OSError):
        return {}
    out = {}
    for raw_id, name in rows:
        nation = _int(raw_id)
        if nation in ids and name:
            out[nation] = str(name)
    return out


def reply_in(text: str) -> str | None:
    """`accepted`, `declined`, or None -- by the engine's own fixed wording only."""
    if not text:
        return None
    if all(marker in text for marker in ACCEPTED_MARKERS):
        return ACCEPTED
    if DECLINED_MARKER in text:
        return DECLINED
    return None


def named_nation(text: str, names: dict[int, str], us: int | None) -> int | None:
    """The ONE other nation this sentence names, or None.

    Our own name is expected in both sentences (we are one of the two parties), so it
    is excluded. Zero matches or more than one means the reply cannot be attributed,
    and None says so -- it is never resolved to a best guess.
    """
    hits = {n for n, name in names.items() if n != us and name and name in text}
    return next(iter(hits)) if len(hits) == 1 else None


class PeaceOffers:
    """Tracker: every non-aggression pact we proposed, and the engine's answer to it."""

    name = "peace_offers"
    version = 1
    needs = ("message.diplomacy",)

    tables = (
        TableSpec(
            "belief_peace_offer",
            {
                "nation": "INTEGER",
                "offered_turn": "INTEGER",
                "status": "TEXT",
                "resolved_turn": "INTEGER",
                "reply_text": "TEXT",
            },
            key=("nation",),
            volatility={
                "offered_turn": Volatility.FIXED.value,
                "status": Volatility.SLOW.value,
                "resolved_turn": Volatility.FIXED.value,
            },
        ),
        TableSpec(
            "belief_relation",
            {
                "nation_a": "INTEGER",
                "nation_b": "INTEGER",
                "kind": "TEXT",
                "since_turn": "INTEGER",
                "source": "TEXT",
            },
            key=("nation_a", "nation_b"),
            volatility={"kind": Volatility.SLOW.value, "since_turn": Volatility.FIXED.value},
        ),
    )

    def __init__(self, gamedata_db: Path | str | None = None):
        self.gamedata_db = gamedata_db

    def update(self, obs: Observation, store: BeliefStore) -> None:
        us = _int(obs.nation_id)
        if us is None:
            return

        # 1. What we ASKED. The diplomacy lane records the nations it offered a pact to
        #    in the alternative it chose; a lane runs after this tracker, so the
        #    freshest complete record is last turn's -- the same one-turn-behind rule
        #    `WarStatus` documents.
        offers = {n: row for n, row in self._carried(store).items()}
        asked = lane_features(store, obs.turn - 1, "diplomacy").get("peace_offered") or ()
        for raw in asked:
            nation = _int(raw)
            if nation is None or nation == us:
                continue
            previous = offers.get(nation)
            if previous is not None and previous["status"] in _RESOLVED:
                continue           # answered already; a later ask does not un-answer it
            offers[nation] = {
                "nation": nation, "offered_turn": obs.turn - 1, "status": OFFERED,
                "resolved_turn": None, "reply_text": None,
                "turn_seen": obs.turn - 1, "confidence": 1.0,
                "basis": ("the diplomacy lane's own record of the pact it proposed on "
                          f"turn {obs.turn - 1} (decision.features.peace_offered)"),
            }

        # 2. What the engine ANSWERED, in its own words.
        names = nation_names(self._gamedata(store),
                             {int(n) for n in (getattr(obs, "gods", None) or {})}
                             | {int(n) for n in (getattr(obs, "nation_scores", None) or {})}
                             | {us} | set(offers))
        relations = []
        for message in (getattr(obs, "messages", None) or []):
            text = str(message.get("text") or "")
            status = reply_in(text)
            if status is None:
                continue
            nation = named_nation(text, names, us)
            if nation is None:
                # Unattributable: no offer is touched. See the module docstring.
                continue
            row = offers.get(nation)
            offered_turn = row["offered_turn"] if row else None
            offers[nation] = {
                "nation": nation, "offered_turn": offered_turn, "status": status,
                "resolved_turn": obs.turn, "reply_text": text.strip()[:500],
                "turn_seen": obs.turn, "confidence": 1.0,
                "basis": f"the engine's own turn message: {status} by {names.get(nation, nation)}",
            }
            if status == ACCEPTED:
                a, b = min(us, nation), max(us, nation)
                relations.append({
                    "nation_a": a, "nation_b": b, "kind": "nap",
                    "since_turn": obs.turn, "source": "engine",
                    "turn": obs.turn, "turn_seen": obs.turn, "confidence": 1.0,
                    "basis": "the engine reported the non-aggression pact as accepted",
                })

        # 3. Carry every known offer forward, stamped with this turn.
        rows = []
        for nation in sorted(offers):
            row = dict(offers[nation])
            row["turn"] = obs.turn
            rows.append(row)
        if rows:
            store.write("belief_peace_offer", rows)
        if relations:
            store.write("belief_relation", relations)

    def _carried(self, store: BeliefStore) -> dict[int, dict]:
        """Every offer already known, newest row per nation."""
        out: dict[int, dict] = {}
        for row in store.read("belief_peace_offer"):
            nation = _int(row.get("nation"))
            if nation is None:
                continue
            if nation not in out or row["turn"] > out[nation]["turn"]:
                out[nation] = dict(row)
        return out

    def _gamedata(self, store: BeliefStore) -> Path | str | None:
        if self.gamedata_db is not None:
            return self.gamedata_db
        from dominions.formats.province_orders import _default_gamedata_db

        try:
            return _default_gamedata_db()
        except Exception:                       # noqa: BLE001 -- labels never stop a turn
            return None
