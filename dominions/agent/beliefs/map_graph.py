#!/usr/bin/env python3
"""The map as ONE graph, with an age on every fact -- and the nations on it, by distance.

Plain English. Ask the harness "what do we know about province 47, and how old is it?" and
until now there was no place to ask. The facts all existed, in four different tables, with no
view that put them on the same node:

| the fact | where it already lived | what carried its age |
|---|---|---|
| who its neighbours are | `sighting`, kind `province`, the payload's `neighbours` | the sighting's own turn |
| who owns it | `belief_province_owner.owner_est` | `turn_seen` (and `known`, 1 only on the turn we looked) |
| what it is worth | `belief_province_value.value_gold` | one row per turn -- a whole revision history nobody read |
| what stands in it | `sighting`, kinds `garrison` / `no_garrison` / `army` / `own` | the sighting's own turn |

So **the real gap was never "nothing is tracked". It was "nothing reads these together."**
That is what this module is, and the honest first step it takes is deliberately small: it adds
**no new per-province storage**. `graph()` assembles the tables that already exist into one
graph-shaped read, node by node, each fact carrying its own last-observed turn. A province we
looked at two turns ago and one we last looked at forty turns ago are different nodes here,
field by field, which is exactly what "evaluate the accuracy of information by time since last
viewed" needs.

## What a node carries, and where every field comes from

`Node.owner_seen_turn` is `belief_province_owner.turn_seen` -- the turn the OWNER was last
really observed, not the turn the row was carried forward. `owner_age` is `turn -
owner_seen_turn`: the staleness, in turns, of that one fact. The same pair exists for the value
estimate, for the garrison, and for units seen standing there. A node whose owner we have never
seen has `owner_est = None` and no age at all -- absent, never "independent", never "safe".

`value_history` is the real revision series: `(turn, value_gold)` for every turn the estimate
CHANGED, oldest first. `value_drift_since(turn)` answers the question the user actually asked --
"how much has our estimate of this province's worth moved since we last acted on it" -- rather
than only "how old is our last look". The history is read straight out of
`belief_province_value`, which has written a row per province per turn since it was wired; no
new table is needed to have it, only a reader that looks.

## The one new belief this writes: `belief_nation_contact`

The graph is a read. The tracker on top of it is the fact that genuinely did NOT exist
anywhere: **when we first saw each nation, and how far away it is now.**

`agent/beliefs/ledger.py` records sightings per PROVINCE and per UNIT and stamps the nation on
them, but no roll-up ever asked "when did we first see THIS NATION at all", and nothing
anywhere measured distance in province hops. `agent/beliefs/diplo_value.py`'s `border_pressure`
is the closest thing, and it is a different question: it is a 0-or-1 adjacency share over our
own frontier, so every nation that does not touch us scores exactly the same -- a neighbour two
hops away and one across the map are indistinguishable to it. They are not the same risk.

One row per turn per nation we have ever seen hold ground:

* `first_seen_turn` -- the earliest turn any sighting carried that nation. FIXED once known.
* `provinces_seen` -- how many provinces we currently believe they hold.
* `distance_hops` -- the shortest path, over the real map neighbour graph, from the nearest
  province WE own now to the nearest province we believe THEY hold. Recomputed every turn,
  because our own territory moves.
* `from_province` / `to_province` -- the two ends of that path, so the number can be checked.
* `to_province_age` -- how many turns old the OWNER belief at the far end is. A distance of 2
  to a province we last looked at thirty turns ago is not the same fact as a distance of 2 to
  one we are looking at now, and the row says which it is.
* `confidence` -- the belief confidence of that far-end owner row, carried straight through.
  The distance is exactly as trustworthy as the sighting it is anchored to, and no more.

## What it deliberately does NOT do

* **It does not store the graph.** Every node fact is already in the store; a second copy would
  be a second thing to keep in step. If a future reader needs the assembly to be fast, that is
  a measured reason to cache it, and none exists yet.
* **It does not guess an owner.** A province with no `belief_province_owner` row is not in
  anybody's territory here -- not ours, not theirs, not independent.
* **It does not walk through fog.** The hop count uses the real map edges, which the `.trn`
  province records give us for the whole map, so the path is a real path. What is uncertain is
  the far END -- who holds it -- and that uncertainty is carried as `to_province_age` and
  `confidence` rather than hidden inside a single number.
* **It does not model travel.** A hop is a map edge, not a march: terrain, water, sieges and
  movement refusals are `agent/movement.py`'s job and are not folded in. This is "how far away
  is that nation", not "how long until they arrive".
* **No decision reads it yet.** It is written so that the diplomacy queue can be ordered by
  distance instead of by nation id, and so a first sighting next door can be told from a first
  sighting across the map. Wiring it into a decision is the next, separate change.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

#: The sighting kinds that witness the board, and the node field each one ages.
_PRESENCE_KINDS = {"garrison": "garrison", "no_garrison": "garrison",
                   "army": "units", "own": "units", "army_battle_survivors": "units"}


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _number(value):
    if type(value) not in (int, float) or value != value or value in (float("inf"), float("-inf")):
        return None
    return float(value)


@dataclass
class Node:
    """One province, with every fact we hold about it and the age of each fact separately."""

    province: int
    #: Map edges, from the `.trn`'s own province record. A fixed fact; the turn is when we last
    #: read the record, never a claim that the edges changed.
    neighbours: tuple[int, ...] = ()
    neighbours_seen_turn: int | None = None
    owner_est: int | None = None
    owner_seen_turn: int | None = None
    owner_known_this_turn: bool = False
    owner_confidence: float | None = None
    value_gold: float | None = None
    value_seen_turn: int | None = None
    #: `(turn, value_gold)` for every turn the estimate CHANGED, oldest first.
    value_history: tuple[tuple[int, float], ...] = ()
    garrison_seen_turn: int | None = None
    units_seen_turn: int | None = None
    #: The turn this node is being read AS OF -- every `*_age` below is measured from it.
    as_of: int | None = None

    def _age(self, seen: int | None) -> int | None:
        if seen is None or self.as_of is None:
            return None
        return self.as_of - seen

    @property
    def owner_age(self) -> int | None:
        """Turns since we last really observed who owns this province. None = never seen."""
        return self._age(self.owner_seen_turn)

    @property
    def value_age(self) -> int | None:
        return self._age(self.value_seen_turn)

    @property
    def garrison_age(self) -> int | None:
        return self._age(self.garrison_seen_turn)

    @property
    def units_age(self) -> int | None:
        return self._age(self.units_seen_turn)

    def value_drift_since(self, turn: int) -> float | None:
        """How much our gold estimate has MOVED since `turn` -- not how old the look is.

        The estimate as of `turn` is the last revision at or before it. None when we held no
        estimate then, or hold none now: a drift from nothing is not zero.
        """
        now = self.value_gold
        then = None
        for t, gold in self.value_history:
            if t <= turn:
                then = gold
        return None if now is None or then is None else now - then


@dataclass
class Graph:
    """The whole board as nodes plus edges, assembled from the store, as of one turn."""

    turn: int
    nodes: dict[int, Node] = field(default_factory=dict)

    @property
    def neighbours(self) -> dict[int, tuple[int, ...]]:
        return {pid: node.neighbours for pid, node in self.nodes.items()}

    def owned_by(self, nation: int) -> list[int]:
        """Provinces we currently BELIEVE `nation` holds, in province order."""
        return sorted(pid for pid, n in self.nodes.items() if n.owner_est == nation)

    def hops(self, sources, targets) -> tuple[int, int, int] | None:
        """`(hops, from_province, to_province)` for the shortest path, or None if unreachable.

        A breadth-first walk over the real map edges from ALL sources at once, which is the
        shortest distance from the nearest source to the nearest target. Zero when a source is
        itself a target. Ties break on the lower province id, so the answer is deterministic.
        """
        starts = sorted({p for p in (_int(s) for s in sources) if p in self.nodes})
        goals = {p for p in (_int(t) for t in targets) if p in self.nodes}
        if not starts or not goals:
            return None
        origin = {p: p for p in starts}
        seen = dict.fromkeys(starts, 0)
        queue = deque(starts)
        best = None
        for p in starts:
            if p in goals:
                best = (0, p, p)
                break
        while queue and best is None:
            pid = queue.popleft()
            for nb in sorted(self.nodes[pid].neighbours):
                if nb in seen or nb not in self.nodes:
                    continue
                seen[nb], origin[nb] = seen[pid] + 1, origin[pid]
                if nb in goals:
                    best = (seen[nb], origin[nb], nb)
                    break
                queue.append(nb)
        return best


def graph(store: BeliefStore, turn: int) -> Graph:
    """Assemble every province fact the store already holds into one graph, as of `turn`.

    A pure read: nothing is written, nothing is inferred. Facts observed AFTER `turn` are not
    used, so a replay of turn 30 sees turn 30's knowledge and not the rest of the game's.
    """
    out = Graph(turn=turn)

    def node(pid):
        """The node for `pid`, or None when nothing has ever put `pid` on the map.

        A province record is what makes a province REAL here. Sightings carry ids that are not
        map provinces -- `v12-round22/g000` stamps an `army` sighting on province 65529 for
        every nation on turn 1, a sentinel -- and a node conjured from one would be a province
        with no edges and a fictitious history.
        """
        return out.nodes.get(pid)

    for row in store.sightings(kind="province", until=turn):
        pid = _int(row.get("province"))
        if pid is None:
            continue
        n = out.nodes.setdefault(pid, Node(province=pid, as_of=turn))
        neighbours = (row.get("payload") or {}).get("neighbours") or ()
        n.neighbours = tuple(sorted({p for p in (_int(x) for x in neighbours) if p is not None}))
        n.neighbours_seen_turn = row["turn"]
    for kind, attribute in _PRESENCE_KINDS.items():
        for row in store.sightings(kind=kind, until=turn):
            n = node(_int(row.get("province")))
            if n is None:
                continue
            field_name = f"{attribute}_seen_turn"
            if (getattr(n, field_name) or -1) < row["turn"]:
                setattr(n, field_name, row["turn"])
    # The freshest row at or BEFORE `turn` is the owner belief we held then. One row per
    # province per turn is written, so this is a max over `turn`, never over `turn_seen`.
    owners: dict[int, dict] = {}
    for row in store.read("belief_province_owner"):
        pid, row_turn = _int(row.get("province")), _int(row.get("turn"))
        if pid is None or row_turn is None or row_turn > turn:
            continue
        if pid not in owners or row_turn > owners[pid]["turn"]:
            owners[pid] = row
    for pid, row in owners.items():
        n = node(pid)
        if n is None:
            continue
        n.owner_est = _int(row.get("owner_est"))
        n.owner_seen_turn = _int(row.get("turn_seen"))
        n.owner_known_this_turn = bool(row.get("known")) and _int(row.get("turn")) == turn
        n.owner_confidence = _number(row.get("confidence"))
    history: dict[int, list[tuple[int, float]]] = {}
    for row in sorted(store.read("belief_province_value"), key=lambda r: r.get("turn") or 0):
        pid, row_turn = _int(row.get("province")), _int(row.get("turn"))
        gold = _number(row.get("value_gold"))
        if pid is None or row_turn is None or row_turn > turn or gold is None:
            continue
        n = node(pid)
        if n is None:
            continue
        series = history.setdefault(pid, [])
        if not series or series[-1][1] != gold:
            series.append((row_turn, gold))
        n.value_gold, n.value_seen_turn = gold, _int(row.get("turn_seen"))
    for pid, series in history.items():
        node(pid).value_history = tuple(series)
    return out


class NationContact:
    """Tracker: when we first saw each nation, and how many hops away it is now.

    Runs after `ProvinceTracker` (whose `belief_province_owner` rows it reads) and after
    `SightingLedger` (whose nation-stamped sightings give the first-seen turn). Writes one row
    per turn per nation we have ever seen hold ground; a nation we have never seen gets no row,
    which reads downstream as "no belief", never as "far away".
    """

    name = "nation_contact"
    version = 1
    needs = ("province.owner", "game.map.adjacency")

    tables = (
        TableSpec(
            "belief_nation_contact",
            {
                "nation": "INTEGER",
                "first_seen_turn": "INTEGER",
                "provinces_seen": "INTEGER",
                "distance_hops": "INTEGER",
                "from_province": "INTEGER",
                "to_province": "INTEGER",
                "to_province_age": "INTEGER",
            },
            key=("nation",),
            volatility={
                "first_seen_turn": Volatility.FIXED.value,
                "distance_hops": Volatility.SLOW.value,
                "provinces_seen": Volatility.SLOW.value,
            },
        ),
    )

    def update(self, obs: Observation, store: BeliefStore) -> None:
        us = _int(obs.nation_id)
        if us is None:
            return
        board = graph(store, obs.turn)
        ours = board.owned_by(us)
        # `first_seen_turn` is FIXED, so it is carried forward from our own rows and only ever
        # LEARNED for a nation we had none for -- a full scan of the sighting table every turn
        # would re-derive a number that cannot change.
        first: dict[int, int] = {}
        for row in store.read("belief_nation_contact"):
            nation, seen = _int(row.get("nation")), _int(row.get("first_seen_turn"))
            if nation is None or seen is None:
                continue
            if nation not in first or seen < first[nation]:
                first[nation] = seen
        for row in store.sightings(since=obs.turn, until=obs.turn):
            nation, province = _int(row.get("nation")), _int(row.get("province"))
            if nation is None or nation <= 0 or nation == us or nation in first:
                continue
            if province not in board.nodes:
                # A sighting we cannot place ON THE BOARD is not a sighting of a nation.
                # Real reading, `v12-round22/g000`: every nation carries an `army` sighting on
                # turn 1 in province 65529 -- a sentinel, not a map province. Counting it made
                # "first seen" turn 1 for all three nations and the fact worthless.
                continue
            first[nation] = row["turn"]
        rows = []
        for nation in sorted(first):
            theirs = board.owned_by(nation)
            reach = board.hops(ours, theirs) if (ours and theirs) else None
            far = board.nodes.get(reach[2]) if reach else None
            if reach is None:
                basis = ("we hold no province, or none of theirs is believed held"
                         if not theirs else
                         f"no path over the map from any province we hold to the {len(theirs)} "
                         "we believe theirs")
                confidence = 0.0
            else:
                age = far.owner_age
                basis = (f"{reach[0]} hop(s) from our province {reach[1]} to province {reach[2]}, "
                         f"which we believe {nation} holds -- that owner belief is "
                         + ("from this turn" if not age else f"{age} turn(s) old"))
                confidence = far.owner_confidence if far.owner_confidence is not None else 0.0
            rows.append({
                "nation": nation,
                "first_seen_turn": first[nation],
                "provinces_seen": len(theirs),
                "distance_hops": reach[0] if reach else None,
                "from_province": reach[1] if reach else None,
                "to_province": reach[2] if reach else None,
                "to_province_age": (far.owner_age if far else None),
                "turn": obs.turn,
                "turn_seen": (far.owner_seen_turn if far else first[nation]),
                "confidence": confidence,
                "basis": f"first seen on turn {first[nation]}; " + basis,
            })
        if rows:
            store.write("belief_nation_contact", rows)
