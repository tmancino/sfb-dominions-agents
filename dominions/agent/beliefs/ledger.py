#!/usr/bin/env python3
"""`SightingLedger`: the shared input tracker. It writes what THIS turn's Observation
showed, as sightings, and nothing else -- no estimate, no decay. Every other tracker
reads these rows (section 4).

Kinds written per turn:
- `owner`      province seen with a nonzero owner (payload {"owner": id})
- `garrison`   a neighbouring independent's two exact lines (payload {"lines": {type: count}})
- `no_garrison` a frontier province with no garrison record: seeing nothing is a sighting (4.1)
- `army`       another nation's visible units in a province (payload {"units": {type: count}}, complete=False: a lower bound)
- `army_battle_survivors` current winning enemy survivors, separately sourced;
  excludes PD and does not establish persistent location or post-retreat strength
- `own`        our own units per province (payload {"units": {type: count}}, complete=True)
- `province`   the fixed facts of a province record: position, neighbours, fort, lab, defence, gem income
"""
from __future__ import annotations

from collections import defaultdict

from dominions.agent.beliefs.store import BeliefStore
from dominions.agent.types import Observation


class SightingLedger:
    needs = ("province.owner", "province.fort", "province.lab", "province.defense", "province.gem_income", "game.map.adjacency",
             "game.map.coordinates", "garrison.two_lines", "army.foreign_units_partial", "unit.own")
    name = "sighting_ledger"
    version = 1
    tables = ()   # writes only the store's own `sighting` table

    def update(self, obs: Observation, store: BeliefStore) -> None:
        t = obs.turn
        own = {p["province_id"] for p in obs.provinces if p["owner"] == obs.nation_id}
        neighbours = {p["province_id"]: p["neighbours"] for p in obs.provinces}
        frontier = set().union(*(set(neighbours.get(o, [])) for o in own)) - own if own else set()
        for p in obs.provinces:
            pid = p["province_id"]
            store.sight(t, "province", {k: p[k] for k in ("x", "y", "neighbours", "has_fort", "has_lab", "defense", "gem_income", "name", "original_name")},
                        province=pid, complete=True)
            if p["owner"]:
                store.sight(t, "owner", {"owner": p["owner"]}, province=pid, nation=p["owner"], complete=True)
        for pid, lines in obs.garrisons.items():
            store.sight(t, "garrison", {"lines": {str(k): v for k, v in lines.items()}}, province=pid, nation=0, complete=False)
        owner_of = {p["province_id"]: p["owner"] for p in obs.provinces}
        # "SEEING NOTHING" ONLY COUNTS WHERE WE CAN SEE. Being NEXT to a province does not
        # reveal its garrison: measured 2026-09-04 on te_referee_20, where province 6 sat
        # beside our capital from turn 1 with no garrison lines and held 116 independents when
        # we finally fought there. Recording adjacency as "no garrison" made the odds model
        # price an unscouted province as empty (p_win 0.91 against an estimated 0) and the
        # campaign call it "ready". A province we have not looked into gets NO belief at all,
        # which reads as "nothing prices this" downstream -- the honest state, and the one that
        # makes a scout worth paying for.
        where_we_are = {u["province"] for u in obs.units if u.get("nation") == obs.nation_id}
        can_see = where_we_are | own
        for pid in (frontier & can_see) - set(obs.garrisons):
            if owner_of.get(pid, 0) == 0:          # an INDEPENDENT province we STAND IN with no lines
                store.sight(t, "no_garrison", {}, province=pid, nation=0, complete=True)
        armies: dict[tuple[int, int], dict[str, int]] = defaultdict(dict)
        for s in obs.sightings:
            armies[(s["nation"], s["province"])][str(s["type_id"])] = armies[(s["nation"], s["province"])].get(str(s["type_id"]), 0) + s["count"]
        for (nation, pid), units in armies.items():
            store.sight(t, "army", {"units": units}, province=pid, nation=nation, complete=False)
        from dominions.agent.beliefs.national_hypothesis import (
            current_battle_pd,
            current_battle_survivors,
        )

        for p in obs.provinces:
            pid, nation = p['province_id'], p['owner']
            if nation in (None, 0, obs.nation_id):
                continue
            survivors, commanders = current_battle_survivors(obs, pid, nation)
            units = {str(tid): count for tid, count in survivors.items() if count > 0}
            messages = [m for m in getattr(obs, 'messages', ())
                        if (m.get('battle_summary') or {}).get('replay', {}).get('province_id') == pid
                        and (m.get('battle_outcome') or {}).get('report_turn') == t
                        and (m.get('battle_summary') or {}).get('decoded')]
            if units:
                store.sight(t, 'army_battle_survivors', dict(
                    units=units,
                    commanders={str(tid): n for tid, n in commanders.items() if n > 0},
                    message_indices=[m.get('index') for m in messages],
                    basis='unique current winning battle report; PD excluded',
                    scope='combat survivors; subsequent movement and post-retreat losses unknown'),
                    province=pid, nation=nation, complete=False)
            pd = current_battle_pd(obs, pid, nation)
            if pd is not None:
                store.sight(t, 'province_battle_pd', dict(
                    type_counts=pd['type_counts'],
                    commander_counts=pd['commander_counts'],
                    rows={str(type_id): row for type_id, row in pd['rows'].items()},
                    total=sum(pd['type_counts'].values()),
                    message_indices=pd['message_indices'],
                    basis=pd['basis'],
                    scope=pd['scope']), province=pid, nation=nation, complete=True)
        mine: dict[int, dict[str, int]] = defaultdict(dict)
        for u in obs.units:
            mine[u["province"]][str(u["type_id"])] = mine[u["province"]].get(str(u["type_id"]), 0) + 1
        for pid, units in mine.items():
            store.sight(t, "own", {"units": units}, province=pid, nation=obs.nation_id, complete=True)
