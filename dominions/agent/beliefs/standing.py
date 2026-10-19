"""`StandingModel`: every nation's chance of WINNING, as a belief the intel staff plans on
(user 2026-09-05: "we need the intel submodule to consider these in its planning").

Plain English. The score page in our turn file lists every nation's provinces, forts,
income, gem income, research and dominion. `gamedata/winmodel.json` (fitted on 1,428
decided corpus games) turns a nation's SHARE of those lines at this stage of the game into
P(win). One `belief_standing` row per nation per turn: its lines, its share of the living
total, its P(win), and its rank. The strategy lane can read who is ahead and by how much;
the military lane can weigh a war by the opponent's standing; the value contract's second
axis (`Valuation.win`) speaks the same model.
"""
from __future__ import annotations

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.perception import Observation

LINES = ("provinces", "forts", "income", "gem_income", "research", "dominion")


class StandingModel:
    needs = ("score.page",)
    name = "standing"
    version = 1
    tables = (TableSpec("belief_standing",
                        {"nation": "INTEGER", "provinces": "REAL", "forts": "REAL", "income": "REAL", "gem_income": "REAL",
                         "research": "REAL", "dominion": "REAL", "p_win": "REAL", "rank": "INTEGER", "alive": "INTEGER"},
                        key=("nation",)),)

    def update(self, obs: Observation, store: BeliefStore) -> None:
        from dominions.agent import value as V
        scores = getattr(obs, "nation_scores", None) or {}
        if not scores:
            return
        rows = []
        parsed = {}
        for nid, lines in scores.items():
            try:
                parsed[int(nid)] = {k: float(lines.get(k) or 0) for k in LINES}
            except (TypeError, ValueError):
                continue
        alive_ids = [n for n, v in parsed.items() if v["provinces"] > 0]
        totals = {k: sum(parsed[n][k] for n in alive_ids) for k in LINES}
        for nid, vals in parsed.items():
            alive = vals["provinces"] > 0
            shares = {k: (vals[k] / totals[k]) if totals[k] else (1.0 / max(1, len(alive_ids))) for k in LINES}
            rows.append({"turn": obs.turn, "turn_seen": obs.turn, "confidence": 0.8, "basis": "trn score rows (stale by turn_index); shares of the living total",
                         "nation": nid, **vals, "p_win": V.p_win(obs.turn, shares) if alive else 0.0, "rank": 0, "alive": int(alive)})
        rows.sort(key=lambda r: -(r["p_win"] or 0.0))
        for i, r in enumerate(rows):
            r["rank"] = i + 1
        store.write("belief_standing", rows)
