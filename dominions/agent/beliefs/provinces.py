#!/usr/bin/env python3
"""`ProvinceTracker`: who holds each province, and how many each nation holds
(documents/agent-harness-loops.md section 4, the conquest board and the progress signal
of section 5.1). Reads the ledger's `owner`, `province` and `no_garrison` sightings;
writes two tables every turn:

- `belief_province_owner`  one row per province we have EVER seen: `owner_est` (nation id,
  0 = independent), `known` (1 when seen this very turn), SLOW-class confidence decaying
  from the last sighting; a province never seen has no row (no belief, never "safe")
- `belief_provinces`       one row per nation seen to own anything: `count_known` (owned and
  seen this turn), `count_est` (sum of owner beliefs weighted by confidence), `trend`
  (count_est now minus TREND_TURNS ago), and the seat's own exact count when the
  nation is us

Independence is a sighting too: a frontier province whose record shows owner 0, or a
`no_garrison` sighting, is "seen independent" this turn.
"""
from __future__ import annotations

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

DECAY_PER_TURN = 0.03
CONFIDENCE_FLOOR = 0.2
TREND_TURNS = 5


class ProvinceTracker:
    needs = ("province.owner", "game.map.adjacency")
    name = "provinces"
    version = 1
    tables = (
        TableSpec("belief_province_owner", {"province": "INTEGER", "owner_est": "INTEGER", "known": "INTEGER"},
                  key=("province",), volatility={"owner_est": Volatility.SLOW.value}),
        TableSpec("belief_provinces", {"nation": "INTEGER", "count_known": "INTEGER", "count_est": "REAL", "trend": "REAL"},
                  key=("nation",), volatility={"count_est": Volatility.SLOW.value}),
    )

    def __init__(self, decay: float = DECAY_PER_TURN):
        self.decay = decay

    def update(self, obs: Observation, store: BeliefStore) -> None:
        turn = obs.turn
        own = {p["province_id"] for p in obs.provinces if p["owner"] == obs.nation_id}
        seen_now: dict[int, int] = {}
        for p in obs.provinces:
            if p["owner"]:
                seen_now[p["province_id"]] = p["owner"]
            elif p.get("owner_observed") is True:
                seen_now[p["province_id"]] = 0
        # last sighting per province from the ledger (owner and no_garrison rows), then this turn's view on top
        last: dict[int, tuple[int, int]] = {}
        for s in store.sightings(kind="owner", until=turn):
            last[s["province"]] = (s["turn"], s["payload"]["owner"])
        for s in store.sightings(kind="no_garrison", until=turn):
            if s["province"] not in last or last[s["province"]][0] <= s["turn"]:
                last[s["province"]] = (s["turn"], 0)
        for pid, owner in seen_now.items():
            last[pid] = (turn, owner)
        rows = []
        for pid, (seen, owner) in last.items():
            conf = 1.0 if seen == turn else max(CONFIDENCE_FLOOR, 1.0 - self.decay * (turn - seen))
            rows.append({"turn": turn, "turn_seen": seen, "confidence": conf, "basis": f"owner@{seen}",
                         "province": pid, "owner_est": owner, "known": int(seen == turn)})
        store.write("belief_province_owner", rows)
        # roll-up per nation
        est: dict[int, float] = {}
        known: dict[int, int] = {}
        for r in rows:
            n = r["owner_est"]
            est[n] = est.get(n, 0.0) + r["confidence"]
            known[n] = known.get(n, 0) + r["known"]
        if obs.nation_id is not None and own:
            est[obs.nation_id] = float(len(own))
            known[obs.nation_id] = len(own)
        prev = {r["nation"]: r["count_est"] for r in store.read("belief_provinces", turn=turn - TREND_TURNS)}
        store.write("belief_provinces", [
            {"turn": turn, "turn_seen": turn, "confidence": 1.0 if n == obs.nation_id else min(1.0, known.get(n, 0) / max(1.0, est[n])),
             "basis": "roll-up:belief_province_owner", "nation": n, "count_known": known.get(n, 0), "count_est": est[n],
             "trend": est[n] - prev[n] if n in prev else 0.0} for n in est])
