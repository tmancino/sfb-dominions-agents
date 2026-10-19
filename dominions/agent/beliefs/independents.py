#!/usr/bin/env python3
"""`IndependentsModel`: what is in each independent province we have seen (documents/
agent-harness-loops.md section 4). Reads the ledger's `garrison` and `no_garrison`
sightings; writes `belief_indep`, one row per known province per turn:

- `est_total`      estimated garrison size, from the two visible lines and a PRIOR keyed
                   by the visible pair (median true/visible ratio learned from the god view
                   on the training side; a pair the prior has not seen falls back to the
                   global ratio); the two lines themselves are exact and are kept verbatim
- `est_types`      the full type set we believe is there: the modal set for that pair when
                   the prior knows it (with its hit rate as `types_p`), else the two lines
- `confidence`     1.0 on the turn of the sighting, decaying per the SLOW class (section
                   4.1): an unfought independent garrison changes rarely, so the default
                   is a stated linear decay of DECAY_PER_TURN to a floor, until fitted
- `basis`          "garrison@<turn>" or "no_garrison@<turn>"; a `battle` sighting there
                   after the garrison sighting marks the belief `stale` (confidence
                   floor): what we saw has fought. An `owner` sighting RETIRES the belief:
                   the province is a nation's now and the NationModel owns it

The prior is a dot component (data), not code: `prior` is a dict with `global` and
`by_visible` (see `arena/indep_prior.py`). Without one the model still runs on the
global ratio it is given, and says so in `basis`.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

DECAY_PER_TURN = 0.02
CONFIDENCE_FLOOR = 0.3
DEFAULT_RATIO = 1.25          # global median true/visible from the lake prior (80,475 samples, 2026-09-03)


class IndependentsModel:
    needs = ("garrison.two_lines",)
    name = "independents"
    tables = (TableSpec(
        "belief_indep",
        {"province": "INTEGER", "lines": "TEXT", "visible_n": "INTEGER", "est_total": "REAL", "est_types": "TEXT",
         "types_p": "REAL", "prior_n": "INTEGER", "stale": "INTEGER"},
        key=("province",),
        volatility={"lines": Volatility.SLOW.value, "est_total": Volatility.SLOW.value, "est_types": Volatility.SLOW.value}),)

    def __init__(self, prior: dict | Path | str | None = None, gamedata_db: Path | None = None, decay: float = DECAY_PER_TURN):
        if isinstance(prior, (str, Path)):
            prior = json.loads(Path(prior).read_text())
        self.prior = prior or {"global": {"ratio_median": DEFAULT_RATIO}, "by_visible": {}}
        self.decay = decay
        self.names: dict[int, str] = {}
        if gamedata_db:
            self.names = {int(i): n for i, n in sqlite3.connect(str(gamedata_db)).execute("select id,name from BaseU")}

    @classmethod
    def from_files(cls, prior_path: Path, gamedata_db: Path) -> "IndependentsModel":
        return cls(json.loads(Path(prior_path).read_text()), gamedata_db)

    # -- the visible pair, exactly as the prior keys it ------------------------------
    def visible_key(self, lines: dict[int, int]) -> str:
        by = Counter()
        for tid, n in lines.items():
            by[self.names.get(int(tid), str(tid))] += int(n)
        return json.dumps(sorted(by.most_common(2)))

    def estimate(self, lines: dict[int, int]) -> dict:
        key = self.visible_key(lines)
        visible_n = sum(int(v) for v in lines.values())
        p = self.prior["by_visible"].get(key)
        if p:
            return {"est_total": visible_n * p["ratio_median"], "est_types": p["full_modal"], "types_p": p["full_modal_p"],
                    "prior_n": p["n"], "how": "prior"}
        names = sorted({self.names.get(int(t), str(t)) for t in lines})
        return {"est_total": visible_n * self.prior["global"]["ratio_median"], "est_types": json.dumps(names),
                "types_p": None, "prior_n": 0, "how": "global"}

    # -- the tracker contract -------------------------------------------------------
    def update(self, obs: Observation, store: BeliefStore) -> None:
        turn = obs.turn
        latest: dict[int, dict] = {}
        for s in store.sightings(kind="garrison", until=turn):
            latest[s["province"]] = s
        for s in store.sightings(kind="no_garrison", until=turn):
            if s["province"] not in latest or latest[s["province"]]["turn"] <= s["turn"]:
                latest[s["province"]] = s
        rows = []
        for pid, s in latest.items():
            seen = s["turn"]
            later = store.sightings(province=pid, since=seen + 1, until=turn)
            if any(x["kind"] == "owner" for x in later):
                continue        # seen to be a nation's province now: retired here, the NationModel's business
            stale = any(x["kind"] == "battle" for x in later)   # fought since we looked: what we saw is gone
            conf = max(CONFIDENCE_FLOOR, 1.0 - self.decay * (turn - seen))
            if stale:
                conf = CONFIDENCE_FLOOR
            if s["kind"] == "no_garrison":
                rows.append({"turn": turn, "turn_seen": seen, "confidence": conf, "basis": f"no_garrison@{seen}",
                             "province": pid, "lines": "{}", "visible_n": 0, "est_total": 0.0, "est_types": "[]",
                             "types_p": 1.0, "prior_n": 0, "stale": int(stale)})
                continue
            lines = {int(k): int(v) for k, v in s["payload"]["lines"].items()}
            e = self.estimate(lines)
            rows.append({"turn": turn, "turn_seen": seen, "confidence": conf, "basis": f"garrison@{seen}:{e['how']}",
                         "province": pid, "lines": json.dumps(lines, sort_keys=True), "visible_n": sum(lines.values()),
                         "est_total": e["est_total"], "est_types": e["est_types"], "types_p": e["types_p"],
                         "prior_n": e["prior_n"], "stale": int(stale)})
        store.write("belief_indep", rows)
