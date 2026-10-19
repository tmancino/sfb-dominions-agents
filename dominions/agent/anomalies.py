"""Statistical anomaly mining over a batch of game ledgers -- the "stats analyst" of the
autoresearch loop (documents/autoresearch-loop.md).

Pure and headless: it reads each game's `beliefs.sqlite3` and `summary.json` and returns
anomalies -- turns where the agent's own beliefs and the outcome disagree, or where a lane
sat idle while the objective (Ulm wins) went unserved. No model is consulted here; ranking
by a local model happens in `arena/autoresearch.py`, and only outside training mode.

Every detector is one small function returning `Anomaly` rows, so a new kind of anomaly is
one function added to `DETECTORS`. `commonality` folds the rows of many games into ranked
findings: what happens in MANY games outranks what happened once.
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

#: A game that stops growing for this many turns while its route is `expand` is stalled.
STALL_TURNS = 4
#: An attack the calibrated model priced at or above this and that then lost is an anomaly.
CONFIDENT = 0.8
#: Gold rising for this many consecutive turns with nothing bought is idle treasure.
IDLE_GOLD_TURNS = 4
#: Dominion trend below this for `DOMINION_TURNS` consecutive turns.
DOMINION_TURNS = 3


@dataclass
class Anomaly:
    game: str
    turn: int
    lane: str
    kind: str
    detail: dict = field(default_factory=dict)
    impact: float = 1.0          #: turns lost, gold idle, provinces lost -- the detector's own unit

    def row(self) -> dict:
        return asdict(self)


@dataclass
class Finding:
    """Anomalies of one kind (and one reason) across the batch."""
    kind: str
    lane: str
    key: str
    games: int
    occurrences: int
    impact: float
    examples: list[dict]

    @property
    def rank_score(self) -> float:
        return self.games * 10.0 + self.impact

    def row(self) -> dict:
        return {**asdict(self), "rank_score": self.rank_score}


# -- one game's ledger -----------------------------------------------------------------------
class GameLedger:
    def __init__(self, work: Path):
        self.work = Path(work)
        self.name = self.work.name
        self.summary = json.loads((self.work / "summary.json").read_text()) if (self.work / "summary.json").exists() else {}
        db = self.work / "beliefs.sqlite3"
        self.db = sqlite3.connect(f"file:{db}?mode=ro", uri=True) if db.exists() else None
        if self.db is not None:
            self.db.row_factory = sqlite3.Row

    def rows(self, table: str, where: str = "", args: tuple = ()) -> list[sqlite3.Row]:
        if self.db is None or not self.db.execute("SELECT name FROM sqlite_master WHERE name = ?", (table,)).fetchone():
            return []
        return self.db.execute(f"SELECT * FROM {table} {('WHERE ' + where) if where else ''} ORDER BY turn", args).fetchall()

    @property
    def provinces_by_turn(self) -> list[int]:
        return list(self.summary.get("provinces_by_turn") or [])

    @property
    def routes_by_turn(self) -> list[str | None]:
        return [o.get("route") for o in self.summary.get("orders") or []]


# -- detectors -------------------------------------------------------------------------------
def expansion_stall(g: GameLedger) -> list[Anomaly]:
    """`expand` is the route, yet the province count has not grown for STALL_TURNS turns."""
    out, pb, routes = [], g.provinces_by_turn, g.routes_by_turn
    run, last = 0, None
    for i, n in enumerate(pb):
        route = routes[i] if i < len(routes) else None
        run = run + 1 if (last is not None and n <= last and route == "expand") else 0
        last = n
        if run == STALL_TURNS:
            military = next((r for r in g.rows("decision", "turn = ? AND lane = 'military'", (i + 1,))), None)
            out.append(Anomaly(g.name, i + 1, "military", "expansion_stall",
                               {"provinces": n, "summary": military["summary"] if military else None,
                                "stance": military["stance"] if military else None}, impact=float(STALL_TURNS)))
            run = 0
    return out


def refused_orders(g: GameLedger) -> list[Anomaly]:
    """An order the gate refused: the lane wanted something the harness could not write."""
    return [Anomaly(g.name, r["turn"], r["lane"] or "", "order_refused",
                    {"method": r["method"], "reason": (r["reason"] or "")[:160]})
            for r in g.rows("order_audit", "applied = 0")]


def confident_attack_lost(g: GameLedger) -> list[Anomaly]:
    """The calibrated model priced an attack at >= CONFIDENT and the province count fell or
    stayed flat the next turn -- the model or the fight is wrong, and both are worth a look."""
    out, pb = [], g.provinces_by_turn
    for r in g.rows("belief_attack_option", "p_win >= ?", (CONFIDENT,)):
        t = r["turn"]
        chosen = g.rows("decision", "turn = ? AND lane = 'military' AND stance = 'expanding'", (t,))
        if not chosen or t >= len(pb):
            continue
        if pb[t] <= pb[t - 1]:
            out.append(Anomaly(g.name, t, "military", "confident_attack_no_gain",
                               {"to": r["to_province"], "p_win": round(r["p_win"], 2), "ratio": r["ratio"],
                                "model": r["model"]}, impact=1.0))
    return out


def dominion_falling(g: GameLedger) -> list[Anomaly]:
    out, runs, last_turns = [], {}, {}
    # Each nation's consecutive observations form their own series. Interleaved
    # rivals must neither create nor reset another nation's warning.
    for r in sorted(g.rows("belief_dominion"), key=lambda row: (row["turn"], row["nation"])):
        nation, turn = r["nation"], r["turn"]
        if turn != last_turns.get(nation, turn - 1) + 1:
            runs[nation] = 0
        runs[nation] = runs.get(nation, 0) + 1 if r["trend"] is not None and r["trend"] < 0 else 0
        last_turns[nation] = turn
        if runs[nation] == DOMINION_TURNS:
            out.append(Anomaly(g.name, turn, "church", "dominion_falling",
                               {"nation": nation, "candles": r["candles_total"], "trend": r["trend"],
                                "basis": "consecutive observed decline; no calibrated death probability"},
                               impact=float(DOMINION_TURNS)))
            runs[nation] = 0
    return out


def province_lost(g: GameLedger) -> list[Anomaly]:
    out, pb = [], g.provinces_by_turn
    for i in range(1, len(pb)):
        if pb[i] < pb[i - 1]:
            fought = g.rows("belief_play_outcome", "turn = ?", (i + 1,))
            out.append(Anomaly(g.name, i + 1, "military", "province_lost",
                               {"from": pb[i - 1], "to": pb[i], "fight_recorded": bool(fought)},
                               impact=float(pb[i - 1] - pb[i])))
    return out


def idle_gold(g: GameLedger) -> list[Anomaly]:
    out, run, prev = [], 0, None
    for r in g.rows("belief_treasury"):
        gold = r["gold"] or 0
        run = run + 1 if (prev is not None and gold > prev) else 0
        prev = gold
        if run == IDLE_GOLD_TURNS:
            out.append(Anomaly(g.name, r["turn"], "economy", "idle_gold", {"gold": gold, "income": r["income"]},
                               impact=float(gold)))
            run = 0
    return out


def game_lost(g: GameLedger) -> list[Anomaly]:
    """The outcome itself, so a batch that loses every game says so at the top of the list."""
    s = g.summary
    if not s or s.get("won"):
        return []
    why = str(s.get("why", ""))
    kind = "eliminated" if "eliminated" in why else "truncated" if "truncated" in why else "lost"
    return [Anomaly(g.name, int(s.get("turns") or 0), "strategy", f"game_{kind}",
                    {"why": why[:160], "final": s.get("final_scores")}, impact=1.0)]


def harness_failed(g: GameLedger, failed: str | None) -> list[Anomaly]:
    if not failed:
        return []
    head = failed.split("(", 1)[0]
    return [Anomaly(g.name, 0, "harness", "harness_failure", {"error": head, "text": failed[-200:]}, impact=1.0)]


#: THE GOAL (user 2026-09-04): 12 provinces and a fort started/built by turn 12.
MILESTONE_TURN, MILESTONE_PROVINCES = 12, 12


def milestone_missed(g: GameLedger) -> list[Anomaly]:
    """The turn-12 goal, missed: how far short on provinces, and no fort by then."""
    pb = g.provinces_by_turn
    if len(pb) < MILESTONE_TURN:
        return []
    prov = pb[MILESTONE_TURN - 1] or 0
    forts = list(g.summary.get("forts_by_turn") or [])
    fort = any((f or 0) >= 1 for f in forts[:MILESTONE_TURN])
    if prov >= MILESTONE_PROVINCES and fort:
        return []
    return [Anomaly(g.name, MILESTONE_TURN, "strategy", "milestone_missed",
                    {"provinces_at_12": prov, "goal": MILESTONE_PROVINCES, "fort_by_12": fort},
                    impact=float(MILESTONE_PROVINCES - min(prov, MILESTONE_PROVINCES)) + (0.0 if fort else 3.0))]


DETECTORS = (expansion_stall, refused_orders, confident_attack_lost, dominion_falling,
             province_lost, idle_gold, game_lost, milestone_missed)


# -- the batch --------------------------------------------------------------------------------
def mine(batch: Path) -> list[Anomaly]:
    """Every anomaly in every game folder `g*/` under `batch` (a harness_play work dir)."""
    batch = Path(batch)
    failures: dict[str, str] = {}
    results = batch / "results.json"
    if results.exists():
        for r in json.loads(results.read_text()):
            if r.get("failed"):
                failures[Path(r.get("work", "")).name] = r["failed"]
    out: list[Anomaly] = []
    seen: set[str] = set()
    for work in sorted(p for p in batch.glob("g*") if p.is_dir()):
        g = GameLedger(work)
        seen.add(g.name)
        out += harness_failed(g, failures.get(g.name))
        if g.db is None and not g.summary:
            continue
        for detect in DETECTORS:
            out += detect(g)
    # a game that failed before its folder existed is still a failure, at the top of the list
    for name, failed in failures.items():
        if name not in seen:
            out += harness_failed(GameLedger(batch / name), failed)
    return out


def _key(a: Anomaly) -> str:
    if a.kind == "order_refused":
        return f"{a.detail.get('method')}: {a.detail.get('reason', '')[:60]}"
    if a.kind == "harness_failure":
        return str(a.detail.get("error", ""))[:60]
    if a.kind == "expansion_stall":
        return str(a.detail.get("stance") or "")
    return ""


def commonality(anomalies: list[Anomaly]) -> list[Finding]:
    """Fold anomalies into findings ranked by how many GAMES show them, then by impact."""
    groups: dict[tuple[str, str, str], list[Anomaly]] = defaultdict(list)
    for a in anomalies:
        groups[(a.kind, a.lane, _key(a))].append(a)
    out = []
    for (kind, lane, key), rows in groups.items():
        out.append(Finding(kind, lane, key, games=len({r.game for r in rows}), occurrences=len(rows),
                           impact=round(sum(r.impact for r in rows), 2),
                           examples=[r.row() for r in rows[:3]]))
    out.sort(key=lambda f: -f.rank_score)
    return out


def report(findings: list[Finding], games: int) -> str:
    lines = [f"# Findings over {games} game(s)", "",
             "| rank | kind | lane | key | games | occurrences | impact |", "|---|---|---|---|---|---|---|"]
    for i, f in enumerate(findings, 1):
        lines.append(f"| {i} | {f.kind} | {f.lane} | {f.key} | {f.games} | {f.occurrences} | {f.impact} |")
    return "\n".join(lines) + "\n"
