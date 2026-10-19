#!/usr/bin/env python3
"""`DominionFootprint`: WHOSE dominion sits on each province we can see -- the board the
nation-level `DominionTracker` cannot draw.

Why this exists. The `.trn` does not store a per-province candle count. The field was
hunted for and NOT found (documents/trn-interior.md, "Fields that RESISTED proof"), and
again on 2026-09-18 against the god-view master `ftherlnd` of v12-round22/g001: a
two-dimensional sweep of every byte pair in the province record, at turns 20 and 100,
produced NO offset pair whose per-nation totals reproduce the scoreboard Dominion score.
So `belief_dominion` can say our candles fell 149 -> 74 and cannot say in WHICH
provinces, which is the only form in which that number is actionable.

What CAN be read is the shadow the candles cast. The Dominions 6 game manual, p.85
("Dominion scales"): "the dominion scales you choose will spread with your dominion ...
Each turn a province has your dominion in it there will be a small chance for each scale
to tip one step towards your chosen dominion." A province's six scales are therefore a
slow, per-province record of whose dominion has been sitting on it. Both halves are
already decoded and, until now, thrown away every turn:

* the province's current scales -- `formats/trn_provinces.FIELD_SCALES`, exposed as
  `provinces[].scales`;
* every nation's DESIGNED scales -- `formats/trn_nation.read_god_titles`' `scales6`,
  in our own fog-limited `.trn` from turn 1, exposed as `gods[n]["scales6"]` (stored
  with the sign reversed, the same convention the province field uses).

So a province is attributed to the nation whose design its scales are closest to.

Measured on v12-round22/g001, read-only, from our OWN `mid_ulm.trn` (2026-09-18):

    turn                    20   40   60   80  100
    provinces attributed us 17   24   21   16    8
    ... to nation 79         2   11   13    5   18
    our candles (score row) 162  192  169  137   71

Our attributed count rises and falls with our candle total, no province was ambiguous at
any of the five turns, and the count taken from the fog-limited `.trn` matched the count
taken from the god-view master exactly -- this is fair information, not a god view.

What this is NOT. A scale match is evidence of dominion, not a candle count: it cannot
say whether a province holds 1 candle or 6, it lags the candles by the per-turn tipping
chance, and two nations with similar designs are not told apart (that case is written as
no holder, never as a guess). Nothing here claims a per-province candle number.
"""
from __future__ import annotations

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

#: Scale axes, in the order `trn_provinces.SCALE_AXES` stores them.
AXES = ("order", "productivity", "heat", "growth", "luck", "magic")

#: L1 distance, over the six axes, at or beyond which no nation is named. 2 allows one
#: axis two steps out, or two axes one step: the tipping rule moves one step at a time
#: (manual p.85), so a province still held can sit a step or two short of the design.
MATCH_DISTANCE = 2


def _distance(a, b) -> int:
    return sum(abs(int(x) - int(y)) for x, y in zip(a, b))


class DominionFootprint:
    name = "dominion_footprint"
    version = 1
    needs = ("province.scales", "province.owner", "nation.other.god_scales")
    tables = (
        TableSpec("belief_dominion_footprint",
                  {"province": "INTEGER", "owner": "INTEGER", "holder": "INTEGER",
                   "holder_distance": "INTEGER", "ours": "INTEGER",
                   **{f"scale_{a}": "INTEGER" for a in AXES}},
                  key=("province",),
                  volatility={"holder": Volatility.SLOW.value, "ours": Volatility.SLOW.value,
                              **{f"scale_{a}": Volatility.SLOW.value for a in AXES}}),
    )

    def update(self, obs: Observation, store: BeliefStore) -> None:
        turn = obs.turn
        designs = {}
        for nation, god in (obs.gods or {}).items():
            six = god.get("scales6")
            if isinstance(six, (list, tuple)) and len(six) == len(AXES):
                # scales6 is stored sign-reversed, exactly like the province field
                designs[int(nation)] = tuple(-int(x) for x in six)
        rows = []
        for p in obs.provinces:
            scales = p.get("scales")
            if not isinstance(scales, dict):
                continue
            vec = tuple(int(scales.get(a, 0)) for a in AXES)
            ranked = sorted((_distance(vec, d), n) for n, d in designs.items())
            holder, distance, basis = None, None, "no nation's design is within reach of these scales"
            if ranked and ranked[0][0] <= MATCH_DISTANCE:
                if len(ranked) > 1 and ranked[1][0] == ranked[0][0]:
                    basis = "two or more gods' designs fit these scales equally; no holder named"
                else:
                    distance, holder = ranked[0]
                    basis = ("province scales vs every god's designed scales (manual p.85: scales "
                             "tip towards the dominion holder's design); evidence of dominion, "
                             "NOT a candle count")
            rows.append({"turn": turn, "turn_seen": turn,
                         "confidence": 1.0 if holder is not None else 0.0, "basis": basis,
                         "province": p["province_id"], "owner": p.get("owner", 0),
                         "holder": holder, "holder_distance": distance,
                         "ours": int(holder is not None and holder == obs.nation_id),
                         **{f"scale_{a}": s for a, s in zip(AXES, vec)}})
        store.write("belief_dominion_footprint", rows)
