#!/usr/bin/env python3
"""`ThroneModel`: the ascension board (documents/agent-harness-loops.md section 4 and 5).
Thrones are visible to every player from turn 1 (`Observation.thrones`, decoded 2026-09-03),
and the score rows carry every nation's victory points = throne points held. So this
tracker writes exact facts, not estimates, and a wrong holder is a defect:

- `belief_throne(province, site_id, level, holder)` per visible throne, holder = the
  province's owner as SEEN this turn (0 = independent), else the ProvinceTracker's
  latest belief for it, else -1 (unknown, never "independent")
- `belief_ascension(nation, points_held, points_needed, thrones_held, reachable_points)`
  per nation in the score rows plus ourselves: points_held from the score row,
  NULL when unavailable (province ownership does not prove claiming), points_needed NULL until
  `game.settings.thrones_required` comes from immutable game setup provenance, thrones_held from the board,
  reachable_points = levels of thrones adjacent to that nation's known provinces
"""
from __future__ import annotations

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation


class ThroneModel:
    name = "thrones"
    version = 2
    needs = ("province.throne", "province.owner", "game.map.adjacency", "nation.other.scoregraphs")
    tables = (
        TableSpec("belief_throne", {"province": "INTEGER", "site_id": "INTEGER", "level": "INTEGER", "holder": "INTEGER"},
                  key=("province",), volatility={"holder": Volatility.SLOW.value, "level": Volatility.FIXED.value}),
        TableSpec("belief_ascension", {"nation": "INTEGER", "points_held": "INTEGER", "points_needed": "INTEGER",
                                       "thrones_held": "INTEGER", "reachable_points": "INTEGER"},
                  key=("nation",), volatility={"points_held": Volatility.SLOW.value}),
    )

    def update(self, obs: Observation, store: BeliefStore) -> None:
        turn = obs.turn
        seen = {p["province_id"]: p["owner"] for p in obs.provinces}
        neighbours = {p["province_id"]: p["neighbours"] for p in obs.provinces}
        believed = {b["province"]: b for b in store.read("belief_province_owner", turn=turn)}
        rows = []
        holders: dict[int, int] = {}
        for pid, t in obs.thrones.items():
            if seen.get(pid, 0):
                holder, seen_turn, conf, basis = seen[pid], turn, 1.0, "owner seen"
            elif pid in believed:
                b = believed[pid]
                holder, seen_turn, conf, basis = b["owner_est"], b["turn_seen"], b["confidence"], "belief_province_owner"
            else:
                holder, seen_turn, conf, basis = -1, turn, 0.0, "never seen who holds it"
            holders[pid] = holder
            rows.append({"turn": turn, "turn_seen": seen_turn, "confidence": conf, "basis": basis, "province": pid,
                         "site_id": t["site_id"], "level": t["level"], "holder": holder})
        store.write("belief_throne", rows)
        scores = {int(n): row for n, row in obs.nation_scores.items()}
        nations = set(scores) | ({obs.nation_id} if obs.nation_id is not None else set())
        owned_by: dict[int, set[int]] = {}
        for pid, o in seen.items():
            if o:
                owned_by.setdefault(o, set()).add(pid)
        for b in believed.values():
            if b["owner_est"] > 0:
                owned_by.setdefault(b["owner_est"], set()).add(b["province"])
        asc = []
        required = (obs.game_settings or {}).get("thrones_required")
        if required is None:
            required = (obs.nation_state or {}).get("thrones_required")
        if type(required) is not int or required < 1:
            required = None
        for n in sorted(nations):
            held = [pid for pid, h in holders.items() if h == n]
            row = scores.get(n) or {}
            points = row.get("victory_points")
            if type(points) is not int or points < 0:
                points = None
            reach = sum(obs.thrones[pid]["level"] for pid in obs.thrones
                        if holders.get(pid) != n and any(pid in neighbours.get(o, []) for o in owned_by.get(n, ())))
            asc.append({"turn": turn, "turn_seen": turn, "confidence": 1.0 if points is not None else 0.0,
                        "basis": "score row" if points is not None else "claimed points unknown; ownership is not a claim", "nation": n, "points_held": points,
                        "points_needed": required, "thrones_held": len(held), "reachable_points": reach})
        store.write("belief_ascension", asc)
