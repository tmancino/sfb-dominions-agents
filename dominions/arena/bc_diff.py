"""The DECISION diff: our harness's choices against the engine AI's on the same board, turn
by turn -- the DAgger-style ruler (user 2026-09-05: "we decide our moves independently, then
look at the game AI's and adjust our mechanisms, weights, processes to match").

The AI's decisions come from the god-view capture (`arena/teacher --capture` -> observe_ai
events: recruits by type, research gained, provinces gained/lost, moves, battles; provinces
table: forts/labs). Ours come from the game ledger (order_audit) and the per-turn scores.
Per board and turn the diff reports, in plain counts:

  recruit_mix   L1 distance between the two recruit-by-type vectors (0 = same mix)
  commanders    recruited commanders, AI minus us
  research      research points gained, AI minus us
  provinces     provinces held, AI minus us
  forts         forts held, AI minus us
  moves         units moved, AI minus us

and, over a batch, the types the AI recruits that we never do (and the reverse). Lower gaps
are closer play; the loop mines the gap table like any finding.

    python -m dominions.arena.bc_diff --batch <harness work dir> --capture <teacher_work dir> --out report.json
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

NATION = 60


def _board(name: str) -> str:
    return re.sub(r"\D", "", name) or name


def ai_decisions(capture_root: Path, board: str) -> dict:
    """{turn: {recruits: {type: n}, research: int, provinces: int, forts: int, moves: int}} for nation 60."""
    d = Path(capture_root) / f"teacher_h{board}" / "games"
    ev = d / "game0000.events.jsonl"
    if not ev.exists():
        return {}
    out: dict[int, dict] = defaultdict(lambda: {"recruits": Counter(), "unverified_arrivals": Counter(), "research": 0, "moves": 0, "gains": 0})
    for line in ev.read_text().splitlines():
        r = json.loads(line)
        if r.get("nation") != NATION:
            continue
        t = int(r["turn"])
        if r["event"] in {"recruit", "unit_appeared"}:
            verified = r["event"] == "recruit" and r.get("action_label_verified") is True
            field = "recruits" if verified else "unverified_arrivals"
            out[t][field][int(r["detail"])] += int(r.get("count") or 1)
        elif r["event"] == "research":
            out[t]["research"] += int(r.get("count") or 0)
        elif r["event"] == "move":
            out[t]["moves"] += int(r.get("count") or 1)
        elif r["event"] == "gain_province":
            out[t]["gains"] += 1
    try:
        import pyarrow.parquet as pq
        prov = pq.read_table(d / "game0000.provinces.parquet").to_pylist()
        nat = pq.read_table(d / "game0000.nations.parquet").to_pylist()
        for row in prov:
            if row.get("owner") == NATION:
                out[int(row["turn"])].setdefault("forts_seen", 0)
                out[int(row["turn"])]["forts_seen"] += 1 if row.get("has_fort") else 0
        for row in nat:
            if row.get("nation") == NATION:
                out[int(row["turn"])]["provinces"] = int(row.get("provinces") or 0)
    except Exception:  # noqa: BLE001 -- tables are optional; events carry the decisions
        pass
    return dict(out)


def our_decisions(game_dir: Path) -> dict:
    """The same shape from a harness game folder (ledger + summary)."""
    out: dict[int, dict] = defaultdict(lambda: {"recruits": Counter(), "research": 0, "moves": 0, "builds": 0})
    db = game_dir / "beliefs.sqlite3"
    if db.exists():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            for turn, method, args in con.execute("SELECT turn, method, args FROM order_audit WHERE applied = 1"):
                try:
                    a = json.loads(args) if args else {}
                except json.JSONDecodeError:
                    a = {}                      # a long muster list is stored truncated

                if method == "recruit":
                    out[int(turn)]["recruits"][int(a.get("unit_id", 0))] += int(a.get("quantity") or 1)
                elif method == "move":
                    out[int(turn)]["moves"] += 1
                elif method == "build":
                    out[int(turn)]["builds"] += 1
        except sqlite3.OperationalError:
            pass
        finally:
            con.close()
    summ = game_dir / "summary.json"
    if summ.exists():
        s = json.loads(summ.read_text())
        prev = None
        for i, sc in enumerate(s.get("scores_by_turn") or []):
            from dominions.arena.teacher import our_scores
            flat = our_scores(sc or {})
            t = i + 1
            out[t]["provinces"] = flat.get("provinces")
            out[t]["forts_seen"] = flat.get("forts")
            r = flat.get("research")
            out[t]["research"] = (r - prev) if (r is not None and prev is not None) else 0
            prev = r if r is not None else prev
    return dict(out)


def diff_board(ai: dict, ours: dict, commander_types: set[int], turns: int = 30, costs: dict | None = None) -> list[dict]:
    rows = []
    ai_value = our_value = 0.0
    cumulative_recruitment_known = True
    for t in range(1, turns + 1):
        a, o = ai.get(t, {}), ours.get(t, {})
        ar, orr = Counter(a.get("recruits", {})), Counter(o.get("recruits", {}))
        recruitment_known = t in ai and t in ours and not bool(a.get("unverified_arrivals"))
        cumulative_recruitment_known &= recruitment_known
        total = sum(ar.values()) + sum(orr.values())
        mix = sum(abs(ar[k] - orr[k]) for k in set(ar) | set(orr)) / total if total else 0.0
        if costs:
            from dominions.agent.recruit_mix import army_value
            ai_value += army_value(ar, costs)
            our_value += army_value(orr, costs)
        rows.append({"turn": t, "recruit_mix": round(mix, 3) if recruitment_known else None,
                     "recruitment_comparable": recruitment_known,
                     "unverified_arrivals": sum(a.get("unverified_arrivals", {}).values()),
                     # troop strength as a COST view (gold + resources + recruit points + gems, one
                     # gold-equivalent): what each side has bought so far, AI minus us
                     "strength": round(ai_value - our_value, 1) if costs and cumulative_recruitment_known else None,
                     "commanders": (sum(n for k, n in ar.items() if k in commander_types) - sum(n for k, n in orr.items() if k in commander_types)) if recruitment_known else None,
                     "research": int(a.get("research", 0)) - int(o.get("research", 0)),
                     "provinces": (a.get("provinces") or 0) - (o.get("provinces") or 0) if a.get("provinces") is not None and o.get("provinces") is not None else None,
                     "forts": (a.get("forts_seen") or 0) - (o.get("forts_seen") or 0),
                     "moves": int(a.get("moves", 0)) - int(o.get("moves", 0))})
    return rows


def report(batch: Path, capture_root: Path, gamedata_db: Path, turns: int = 30) -> dict:
    from dominions.formats import decode_2h
    commander_types = decode_2h.leader_types_from_db(gamedata_db)
    names = {}
    try:
        con = sqlite3.connect(str(gamedata_db))
        names = {int(i): n for i, n in con.execute("SELECT id, name FROM BaseU")}
        con.close()
    except Exception:  # noqa: BLE001
        pass
    from dominions.agent.recruit_mix import army_value, unit_costs
    costs = unit_costs(gamedata_db)
    per_board, ai_types, our_types = {}, Counter(), Counter()
    for g in sorted(p for p in Path(batch).glob("g*") if p.is_dir()):
        summ = g / "summary.json"
        if not summ.exists():
            continue
        s = json.loads(summ.read_text())
        board = _board(Path(s.get("game_dir") or g.name).name)
        ai, ours = ai_decisions(capture_root, board), our_decisions(g)
        if not ai:
            continue
        rows = diff_board(ai, ours, commander_types, turns, costs)
        per_board[board] = rows
        for turn in set(ai) & set(ours):
            if ai[turn].get("unverified_arrivals"):
                continue
            ai_types.update(ai[turn].get("recruits", {}))
            our_types.update(ours[turn].get("recruits", {}))
    keys = ("recruit_mix", "strength", "commanders", "research", "provinces", "forts", "moves")
    means = {}
    metric_counts = {}
    for k in keys:
        vals = [r[k] for rows in per_board.values() for r in rows if r.get(k) is not None]
        means[k] = round(sum(vals) / len(vals), 3) if vals else None
        metric_counts[k] = len(vals)
    only_ai = {names.get(k, k): n for k, n in ai_types.items() if k not in our_types}
    only_us = {names.get(k, k): n for k, n in our_types.items() if k not in ai_types}
    return {"boards": len(per_board), "mean_gap_per_turn": means,
            "metric_observation_counts": metric_counts,
            "recruitment_scope": "Matched observed turns excluding unverified arrivals; incomplete purchase evidence, not whole-game totals",
            "unverified_arrivals": sum(r["unverified_arrivals"] for rows in per_board.values() for r in rows),
            "ai_recruits_we_never_do": dict(sorted(only_ai.items(), key=lambda kv: -kv[1])),
            "our_recruits_the_ai_never_does": dict(sorted(only_us.items(), key=lambda kv: -kv[1])),
            "ai_recruit_mix": {names.get(k, k): n for k, n in ai_types.most_common(12)},
            "our_recruit_mix": {names.get(k, k): n for k, n in our_types.most_common(12)},
            "ai_recruited_value": round(army_value(ai_types, costs) / max(1, len(per_board)), 1),
            "our_recruited_value": round(army_value(our_types, costs) / max(1, len(per_board)), 1),
            "per_board": per_board}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=Path, required=True)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--turns", type=int, default=30)
    a = ap.parse_args(argv)
    from dominions.arena.harness_play import GAMEDATA
    r = report(a.batch, a.capture, GAMEDATA, a.turns)
    if a.out:
        a.out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in r if k != "per_board"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
