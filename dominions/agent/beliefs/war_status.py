#!/usr/bin/env python3
"""`WarStatus`: WHO is at war with WHOM, and since when -- as a real table, not a story
you have to reassemble from free text.

Plain English. The harness has always known its wars. The diplomacy lane counts the
nations fighting us, `agent/war_focus.py` remembers the wars between two OTHER nations,
the strategy lane picks a route named after a nation (`conquer:80`, `defend:80`), and
`attack_mission` records the provinces we actually marched on. All real. None of it was
ever WRITTEN DOWN as "nation 60 and nation 80 are at war, since turn 201, and here is
what we saw".

Reading a finished game proved the cost. Asked "when did the war with nation 80 turn
around?", the only way to answer was to open the `decision` table, find the strategy
lane's row, read the free-text `stance` field ("defend:80"), and cross-reference it by
eye against `attack_mission.parent_route`. Real evidence, scattered across two loosely
related tables, in strings. This tracker writes the same facts as one row per turn per
NATION PAIR, so the question is a `SELECT`.

## What it reads -- every source already decoded, nothing new invented

| source | what it contributes |
|---|---|
| the diplomacy lane's own record (`decision`, lane `diplomacy`, the chosen alternative's `features`) | `hostilities` -- nations observed taking a province from us or standing against our forces in a decoded battle, each with its own `first_seen`/`last_seen`/`province`/`basis`; `declared_wars` -- the wars we ourselves declared; `war_focus` -- the ONE war our elective aggression points at |
| the same record's `third_party_wars` | `agent/war_focus.observe_third_party_wars`'s own output: wars between two nations that are NOT us, witnessed by a province changing hands between them or a battle block with two foreign sides. Read, never re-derived -- that module owns the detection |
| the strategy lane's record (`decision`, lane `strategy`, `route`) | parsed with `agent/route_contract.route_kind`, so `conquer:80` / `deny:80` read as us attacking and `defend:80` as us being attacked. The lane already decides this every turn; this table records it instead of re-deciding it |
| `attack_mission` (`target_owner`, `parent_route`) | commanders we really marched onto a province a given nation owned -- written only after a successful host, so it is an order that happened |

## Why every row is one turn behind, and says so

A tracker runs when the turn's `.trn` is read, BEFORE this turn's lanes decide. So the
freshest complete war reading available is the one the lanes recorded last turn. The row
is stamped `turn` = this turn (the turn the belief is held) and `turn_seen` = the turn
the evidence is from -- which is exactly what those two store columns are for. No row
claims to know this turn's fighting before this turn has been played.

## The three statuses, and the honest one

* `fighting` -- a fight between this pair was observed on the last played turn.
* `open` -- no fresh fight, but the war STANDS by our own record: we declared it, our
  route names that nation, or we marched on their province last turn.
* `quiet` -- there was evidence once, there is none fresh, and nothing stands. Whether
  the war continues is genuinely unknown, so `confidence` is 0.0 and `basis` says which
  turn the last evidence is from. It is not a guess dressed as a fact.

## `status` IS A PER-TURN COMBAT PULSE. IT IS NOT "ARE WE AT WAR"

Read the three definitions again and the distinction is plain, but the word `fighting`
invites the wrong reading, so it is written down here with the measurement behind it.
`status` answers **"was there combat between this pair on the last played turn"**. It
says nothing about whether the diplomatic war is over -- wars in this game end by
elimination, by a pact, or by a territorial settlement, never by a quiet turn.

Measured across the 40 recorded games of v12 rounds 24-33 (`belief_war_status`, 142
nation pairs): a `fighting` RUN has a median length of **1 turn**, while the pair's own
row-span -- first row to last row for that pair -- has a median of **38 turns**, and the
SAME pair resumed `fighting` after a non-`fighting` gap **595 times** (median gap 2
turns, longest 35). No `belief_relation` row of kind `peace` or `alliance` was written in
any of those games -- the only relation rows at all were 44 `nap` pacts -- so not one of
those gaps was a war that actually ended. v12-round32 g001 is the plain example: our pair
with nation 59 holds `since_turn = 21` unbroken from turn 18 to the end of the game while
`status` reads fighting @26, open @27-28, fighting @29, open @30-32, fighting @33, open
for the next eight turns, fighting again @46.

**The real "are we still at war" signals, all of which already exist:**

* THE ROW ITSELF, plus `since_turn` -- a pair with a row this turn has a war on record;
  `since_turn` is when the first witness was seen. That is the ongoing relationship.
* `agent/lanes/military.at_war_with` -- the political gate every attack passes. It reads
  a standing `belief_relation` war and the diplomacy lane's `features["war"]`, and
  `features["war"]` is `hostilities` + `declared_wars` out of the lane's own MEMORY,
  which is only ever added to (`agent/decider.py`), MINUS the nations a live pact vetoes
  (`agent/pact_review.pact_vetoes_war`). It therefore persists across quiet turns, and is
  the correct signal. Nothing in the harness gates an attack on
  `status == "fighting"` alone: `agent/tactics/probe_attack.war_nations` ORs the pulse
  onto `at_war_with`, so the pulse can only ever widen a permit `at_war_with` already
  grants for the same nation, never stand in for it.
* `agent/war_focus.py`'s remembered `third_party_wars` -- likewise cumulative, never
  pruned, so the "is that nation busy elsewhere" question is not answered from the pulse.

A consumer that wants "at war" must use one of those. A consumer that wants "was there a
battle last turn" -- and only that -- may use `status`.

CAVEAT, MEASURED: `since_turn` is declared `Volatility.FIXED`, but that declaration is
documentation (`agent/beliefs/store.py`: "declared, not enforced") and this tracker
recomputes `since` every turn as the minimum over the evidence still present in the last
turn's lane record. Across the same 40 games it moved LATER -- a reset -- 38 times, and
never earlier. So `since_turn` is the earliest witness STILL ON RECORD, not an immutable
war-start stamp. Treat it as a lower bound on how long the war has run.

`posture` (`attacking` / `defending` / `both`) is written only for pairs that include
us, and only from the two witnesses above; a pair with neither witness gets `NULL`, not
a default. Wars between two other nations never get a posture: we are not in them.
"""
from __future__ import annotations

import json

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.route_contract import route_kind
from dominions.agent.types import Observation

#: Route kinds that name a nation we are moving AGAINST, and the one that names a nation
#: we are holding a line against. Owned by `agent/route_contract.py`; listed, not parsed.
ATTACK_ROUTES = ("conquer", "deny")
DEFEND_ROUTES = ("defend",)


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _pair(a: int, b: int) -> tuple[int, int]:
    """A war between two nations has no direction (the same convention as
    `agent/war_focus._pair`): one key per unordered pair."""
    return (min(a, b), max(a, b))


def lane_features(store: BeliefStore, turn: int, lane: str) -> dict:
    """The `features` of the alternative a lane actually CHOSE on `turn`.

    The coordinator records every alternative a lane ranked plus the index it chose
    (`agent/coordinator._record_decisions`). Reading any other alternative would report a
    plan that was never adopted, so an out-of-range index yields nothing rather than the
    first alternative."""
    for row in store.read("decision", turn=turn):
        if row.get("lane") != lane:
            continue
        try:
            alternatives = json.loads(row.get("alternatives") or "[]")
        except (TypeError, ValueError):
            return {}
        chosen = _int(row.get("chosen")) or 0
        if 0 <= chosen < len(alternatives):
            return alternatives[chosen].get("features") or {}
        return {}
    return {}


def lane_route(store: BeliefStore, turn: int, lane: str = "strategy") -> str | None:
    for row in store.read("decision", turn=turn):
        if row.get("lane") == lane:
            return row.get("route")
    return None


def attacked_nations(store: BeliefStore, turn: int) -> dict[int, str]:
    """`{nation -> the route the mission was flown under}` for every province we really
    marched on that turn whose owner was that nation."""
    out: dict[int, str] = {}
    for mission in store.read("attack_mission", turn=turn):
        owner = _int(mission.get("target_owner"))
        if owner is not None and owner >= 0:
            out.setdefault(owner, mission.get("parent_route") or "")
    return out


class WarStatus:
    """Tracker: per turn, per nation pair -- at war or not, since when, on what evidence."""

    name = "war_status"
    version = 1
    needs = ()

    tables = (
        TableSpec(
            "belief_war_status",
            {
                "nation_a": "INTEGER",
                "nation_b": "INTEGER",
                "involves_us": "INTEGER",
                "status": "TEXT",
                "posture": "TEXT",
                "since_turn": "INTEGER",
                "last_evidence_turn": "INTEGER",
                "province": "INTEGER",
                "route": "TEXT",
                "objective": "TEXT",
                "is_focus": "INTEGER",
                "evidence": "TEXT",
            },
            key=("nation_a", "nation_b"),
            volatility={
                "status": Volatility.FAST.value,
                "posture": Volatility.FAST.value,
                "is_focus": Volatility.FAST.value,
                "since_turn": Volatility.FIXED.value,
            },
        ),
    )

    def update(self, obs: Observation, store: BeliefStore) -> None:
        us = _int(obs.nation_id)
        if us is None:
            return
        # The lanes' record of the LAST played turn: the freshest complete war reading
        # that exists when this turn's file is read.
        source_turn = obs.turn - 1
        diplomacy = lane_features(store, source_turn, "diplomacy")
        hostilities = diplomacy.get("hostilities") or {}
        declared = diplomacy.get("declared_wars") or {}
        third_party = diplomacy.get("third_party_wars") or {}
        focus = _int(diplomacy.get("war_focus"))
        route = lane_route(store, source_turn)
        route_prefix, route_nation = route_kind(route)
        marched = attacked_nations(store, source_turn)
        # WHO IS A NATION. `attack_mission.target_owner` is a province owner, and owner 0
        # is the independents -- marching on a bandit province is not a war. The set of
        # real nations is the diplomacy lane's own (`agent/decider.py`): the gods we have
        # seen plus the nations with a score row. The two record-backed paths below
        # (hostilities, declared wars, third-party wars) were already filtered against it
        # by the lane that wrote them and are taken as given.
        known = ({_int(n) for n in (getattr(obs, "gods", None) or {})}
                 | {_int(n) for n in (getattr(obs, "nation_scores", None) or {})}) - {None}

        #: pair -> the accumulating row. Every branch below only ADDS evidence; nothing
        #: overwrites a witness with a later one.
        pairs: dict[tuple[int, int], dict] = {}

        def entry(a: int, b: int) -> dict:
            key = _pair(a, b)
            return pairs.setdefault(key, {
                "nation_a": key[0], "nation_b": key[1],
                "involves_us": int(us in key),
                "since": None, "last": None, "province": None,
                "attacking": False, "defending": False,
                "objective": None, "evidence": [],
            })

        def witness(row: dict, kind: str, turn, basis: str, province=None) -> None:
            turn = _int(turn)
            row["evidence"].append({
                "kind": kind, "turn": turn, "basis": basis, "province": _int(province),
            })
            if turn is not None:
                row["since"] = turn if row["since"] is None else min(row["since"], turn)
                row["last"] = turn if row["last"] is None else max(row["last"], turn)
            if province is not None and (row["last"] is None or turn == row["last"]):
                row["province"] = _int(province)

        # 1. Nations the diplomacy lane observed fighting US.
        for nation, record in hostilities.items():
            nation = _int(nation)
            if nation is None or nation == us:
                continue
            row = entry(us, nation)
            witness(row, "hostility", record.get("last_seen"),
                    record.get("basis") or "observed hostility",
                    record.get("province"))
            first = _int(record.get("first_seen"))
            if first is not None:
                row["since"] = first if row["since"] is None else min(row["since"], first)
            if _int(record.get("last_seen")) == source_turn:
                row["defending"] = True

        # 2. Wars WE declared. A declaration is our own act, so it is a fact about the
        #    war's existence even on a turn with no fighting.
        for nation, record in declared.items():
            nation = _int(nation)
            if nation is None or nation == us:
                continue
            row = entry(us, nation)
            witness(row, "declared_war", record.get("turn"),
                    "our own declaration of war recorded by the diplomacy lane")
            row["objective"] = record.get("objective")

        # 3. Wars between two nations that are NOT us -- `war_focus.observe_third_party_wars`'s
        #    own output, read as it was written.
        for record in third_party.values():
            nations = [n for n in (_int(x) for x in (record.get("nations") or ())) if n is not None]
            if len(nations) != 2 or us in nations:
                continue
            row = entry(*nations)
            witness(row, "third_party_war", record.get("last_seen"),
                    record.get("basis") or "observed war between two other nations",
                    record.get("province"))
            first = _int(record.get("first_seen"))
            if first is not None:
                row["since"] = first if row["since"] is None else min(row["since"], first)

        # 4. The strategy lane's own route. `conquer:80` is the lane saying, in its own
        #    contract, that nation 80 is what this turn is pointed at.
        if route_nation is not None and route_nation != us and route_nation in known:
            row = entry(us, route_nation)
            witness(row, "strategy_route", source_turn,
                    f"the strategy lane's route {route!r} names this nation")
            row["attacking"] = row["attacking"] or route_prefix in ATTACK_ROUTES
            row["defending"] = row["defending"] or route_prefix in DEFEND_ROUTES

        # 5. Provinces we really marched on, and whose they were.
        for nation, parent in marched.items():
            if nation == us or nation not in known:
                continue
            row = entry(us, nation)
            witness(row, "attack_mission", source_turn,
                    f"commanders marched onto a province this nation owned (route {parent!r})")
            row["attacking"] = True

        # A PACT IS NOT A WAR. Every witness above comes out of lane memory that is only
        # ever added to, so a nation that fought us once kept a war row of ours for the rest
        # of the game -- even after the engine ACCEPTED a non-aggression pact with it, and
        # even while `belief_relation` recorded that pact on the very same turns. Measured:
        # `v12-round35/g002` (nation 80, fought turn 38, pact accepted turn 41) and, across
        # 25 recorded V12 games, 28 pairs carrying 416 such turn-rows. `pact_review` owns
        # the reading -- the same `pact_binds` the elective-war paths trust, notice period
        # included -- so a pact we have declared war on still vetoes only while its
        # countdown runs. A partner fighting us on the turn being read (`fresh`) has broken
        # the pact in fact and keeps its row.
        from dominions.agent import pact_review

        cancellations = diplomacy.get("pact_cancellations")
        rows = []
        for (a, b), row in sorted(pairs.items()):
            fresh = row["last"] == source_turn and any(
                e["kind"] in ("hostility", "third_party_war") and e["turn"] == source_turn
                for e in row["evidence"])
            if row["involves_us"] and pact_review.pact_vetoes_war(
                    store, us, b if a == us else a, cancellations=cancellations,
                    turn=obs.turn, fresh_hostility=fresh):
                continue
            standing = any(e["kind"] in ("declared_war", "strategy_route", "attack_mission")
                           for e in row["evidence"])
            if fresh:
                status, confidence = "fighting", 1.0
            elif standing:
                status, confidence = "open", 1.0
            else:
                status, confidence = "quiet", 0.0
            posture = None
            if row["involves_us"]:
                if row["attacking"] and row["defending"]:
                    posture = "both"
                elif row["attacking"]:
                    posture = "attacking"
                elif row["defending"]:
                    posture = "defending"
            witnesses = "; ".join(
                f"{e['kind']}@{e['turn']}: {e['basis']}" for e in row["evidence"])
            basis = f"lane records of turn {source_turn} -- {witnesses}"
            if status == "quiet":
                basis = (f"last evidence at turn {row['last']}; nothing fresh on turn "
                         f"{source_turn} and no war standing in our own record -- whether "
                         f"this war continues is unknown. {basis}")
            rows.append({
                "turn": obs.turn,
                "turn_seen": row["last"] if row["last"] is not None else source_turn,
                "confidence": confidence,
                "basis": basis,
                "nation_a": a,
                "nation_b": b,
                "involves_us": row["involves_us"],
                "status": status,
                "posture": posture,
                "since_turn": row["since"],
                "last_evidence_turn": row["last"],
                "province": row["province"],
                "route": route if row["involves_us"] and route_nation in (a, b) else None,
                "objective": row["objective"],
                "is_focus": (int(focus in (a, b)) if row["involves_us"] and focus is not None
                             else None),
                "evidence": json.dumps(row["evidence"], sort_keys=True),
            })
        store.write("belief_war_status", rows)
