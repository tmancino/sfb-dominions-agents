#!/usr/bin/env python3
"""Observed nation-level dominion and explicitly uncalibrated trend projections.

Per-province pressure remains undecoded. The legacy death-probability column
is NULL: a linear decline is not a probability of elimination.
"""
from __future__ import annotations

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

TREND_TURNS = 5

#: Turns-to-zero at or below which `linear_turns_to_zero` below is treated as a live alarm.
#: MEASURED, not chosen for roundness: in the two training games that died of dominion
#: (v12-round8/g000, eliminated turn 101; v12-round7/g001, eliminated turn 121) this
#: tracker's own `linear_turns_to_zero` first crossed 25 at turn 81 and turn 106
#: respectively -- 20 and 15 turns of warning -- and never rose back above it. A third
#: reading, `dominions_ulm_ma.199` (eliminated engine turn 141, the game the user watched
#: live on 2026-09-18), crossed it at turn 128: 12 turns of warning, and the projection
#: read "zero in 11 turns" at turn 130. The projection is an uncalibrated linear
#: extrapolation, so this is a declared alarm threshold, NOT a survival model.
#:
#: IT LIVES HERE, beside the projection it reads, and not in the church lane that first
#: consumed it: `arena/campaign_autopsy.py` needs the same number, and importing a lane
#: into the autopsy pulls in `agent/decider.py`'s lane table and closes an import cycle.
DOMINION_DEATH_HORIZON = 25.0


class DominionTracker:
    name = "dominion"
    version = 3
    needs = ("nation.other.scoregraphs",)
    tables = (TableSpec("belief_dominion", {"nation": "INTEGER", "candles_total": "INTEGER", "trend": "REAL", "p_dominion_death_10": "REAL"},
                        key=("nation",), volatility={"candles_total": Volatility.SLOW.value}),
              TableSpec("belief_dominion_projection",
                        {"nation": "INTEGER", "role": "TEXT", "decline_fraction_10": "REAL",
                         "linear_turns_to_zero": "REAL"}, key=("nation",)))

    def update(self, obs: Observation, store: BeliefStore) -> None:
        turn = obs.turn
        prev = {r["nation"]: r["candles_total"] for r in store.read("belief_dominion", turn=turn - TREND_TURNS)}
        rows = []
        sources = dict(obs.nation_scores)
        own_total = (obs.nation_state or {}).get("dominion")
        if own_total is not None:
            sources[obs.nation_id] = {"dominion": own_total, "turn_index": turn - 2,
                                      "own_state": True}
        for n, row in sources.items():
            # A SCORE ROW IS A SNAPSHOT, NOT A SENSOR. Measured 2026-09-04 (training batch, turn 8):
            # the .trn's rows still carried turn_index 0-1, Ulm's dominion read 6 while the god
            # view said 0, and Marignon's read 11 against 60. This tracker had reported "17
            # candles, flat" for thirty turns while the nation was being extinguished. A row
            # whose turn_index is not this turn is NOT a belief about this turn: it is skipped,
            # the table stays empty, and the briefing says dominion is unknown -- which is true.
            # `turn_index` is the row's position in the .trn's score-HISTORY block: 0 is the
            # oldest turn recorded, and when score graphs are ON the newest row is the turn
            # before this one, i.e. index turn-2. A newest row older than that means the block
            # stopped growing -- graphs are OFF, and the numbers are the opening turns' --
            # so it is refused. A row without an index cannot be judged and is taken as given.
            stamp = row.get("turn_index")
            if stamp is not None and int(stamp) < turn - 2:
                continue
            total = int(row["dominion"])
            trend = float(total - prev[n]) if n in prev else None
            rows.append({"turn": turn, "turn_seen": turn, "confidence": 1.0, "basis": "own nation-state report; terminal freshness unverified" if row.get("own_state") else "score row", "nation": n,
                         "candles_total": total, "trend": trend, "p_dominion_death_10": None})
        store.write("belief_dominion", rows)

        projections = []
        for row in rows:
            total, trend = row["candles_total"], row["trend"]
            falling = trend is not None and trend < 0 and total > 0
            projections.append({"turn": turn, "turn_seen": turn, "confidence": 0.0,
                "basis": "linear trend extrapolation; uncalibrated, not a probability or causal effect",
                "nation": row["nation"],
                "role": "defensive" if row["nation"] == obs.nation_id else "offensive_assessment",
                "decline_fraction_10": (-trend * 10 / TREND_TURNS / total) if falling else None,
                "linear_turns_to_zero": (total * TREND_TURNS / -trend) if falling else None})
        store.write("belief_dominion_projection", projections)
