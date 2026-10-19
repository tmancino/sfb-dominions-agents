"""Turn a finished game's belief store into a TRANSCRIPT another model can read.

Plain English. The store holds everything -- what was seen, what each lane proposed and why,
what the gate applied or refused, what the fight cost -- but as eleven tables nobody reads for
pleasure. This writes the same game as one ordered document: turn by turn, in the order the
harness actually decided, with the reasons attached.

The test that matters is the one the user set: **a language model reading this file alone
should be able to say what the agent did each turn and why, and what it would have done
differently.** So every turn carries, in this order:

1. `state` -- what the agent could see: turn, provinces held, treasury, army, research;
2. `beliefs` -- what it thought about the world it could not see (independents, attack odds,
   province values, the campaign sequence);
3. `lanes` -- each lane's chosen plan, its ranked alternatives, and its full reason trace;
4. `orders` -- every order proposed, whether it landed, and the writer's refusal text;
5. `outcome` -- what changed by the next turn, and any battle that was graded.

Two formats, same content: JSON Lines (`--format jsonl`, one object per turn -- what a training
run or an evaluator reads) and Markdown (`--format md` -- what a person or a language model
reads in a prompt). Neither invents anything: a field the store does not hold is absent, not
filled in.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

#: Tables read per turn, and the key each is sorted by.
BELIEF_TABLES = (("belief_campaign", "seq"), ("belief_attack_option", "to_province"),
                 ("belief_province_value", "province"), ("belief_indep", "province"),
                 ("belief_treasury", "turn"), ("belief_mage", "instance_id"))
LANE_ORDER = ("perception", "strategy", "diplomacy", "economy", "military", "magic", "battle", "synthesis")


def _rows(con: sqlite3.Connection, table: str, turn: int) -> list[dict]:
    try:
        cur = con.execute(f"SELECT * FROM {table} WHERE turn = ?", (turn,))
    except sqlite3.OperationalError:
        return []
    names = [c[0] for c in cur.description]
    return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]


def _json(value):
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def turns(db: Path) -> list[dict]:
    """One object per turn, in play order."""
    con = sqlite3.connect(str(db))
    try:
        try:
            played = [r[0] for r in con.execute("SELECT DISTINCT turn FROM decision ORDER BY turn")]
        except sqlite3.OperationalError:
            return []
        out = []
        for turn in played:
            treasury = _rows(con, "belief_treasury", turn)
            lanes = {}
            for row in _rows(con, "decision", turn):
                lanes[row["lane"]] = {
                    "decider": row.get("decider"), "plan": row.get("plan"), "stance": row.get("stance"),
                    "summary": row.get("summary"), "chosen": row.get("chosen"),
                    "alternatives": _json(row.get("alternatives")), "reasons": _json(row.get("trace")),
                    "orders": _json(row.get("orders")),
                }
            audit = [{"lane": r["lane"], "method": r["method"], "commander": r["commander"],
                      "args": _json(r["args"]), "applied": bool(r["applied"]), "refused_because": r["reason"]}
                     for r in _rows(con, "order_audit", turn)]
            beliefs = {}
            for table, key in BELIEF_TABLES:
                rows = _rows(con, table, turn)
                if rows:
                    beliefs[table.replace("belief_", "")] = sorted(rows, key=lambda r: r.get(key) or 0)
            briefing_rows = _rows(con, "briefing", turn)
            situation = {"nations": [{"nation": r["nation"], "sentence": r["sentence"]}
                                     for r in briefing_rows if r["nation"] != -1 and r["sentence"]],
                         "lanes": next((_json(r["lanes"]) for r in briefing_rows if r["nation"] == -1), {})}
            out.append({
                "turn": turn,
                "situation": situation,
                "state": {"gold": treasury[0]["gold"] if treasury else None,
                          "income": treasury[0]["income"] if treasury else None,
                          "route": next((v.get("plan") for k, v in lanes.items() if k == "strategy"), None)},
                "beliefs": beliefs,
                "lanes": {name: lanes[name] for name in LANE_ORDER if name in lanes},
                "orders": audit,
                "battles": _rows(con, "belief_play_outcome", turn),
            })
        return out
    finally:
        con.close()


def to_markdown(game: list[dict], title: str = "game") -> str:
    """The same transcript as prose a language model can read in a prompt."""
    lines = [f"# {title}", "",
             "Every turn below is what the agent SAW, what it BELIEVED, what each lane DECIDED "
             "and why, which orders reached the engine, and what happened.", ""]
    for entry in game:
        state = entry["state"]
        lines += [f"## Turn {entry['turn']}", ""]
        situation = entry.get("situation") or {}
        if situation.get("nations"):
            lines.append("**Situation**")
            for nation in situation["nations"]:
                lines.append(f"- Nation {nation['nation']}: {nation['sentence']}")
            lines.append("")
        if situation.get("lanes"):
            lines.append("**Sub-agents**")
            for lane, text in situation["lanes"].items():
                lines.append(f"- {lane}: {text}")
            lines.append("")
        if state.get("gold") is not None:
            lines.append(f"- Treasury: {state['gold']} gold, income {state['income']}.")
        if state.get("route"):
            lines.append(f"- Trajectory: {state['route']}")
        campaign = entry["beliefs"].get("campaign") or []
        if campaign:
            lines.append("- Campaign, easiest target first:")
            for row in campaign[:4]:
                lines.append(f"  {row['seq']}. province {row['province']} -- {row['status']}, "
                             f"odds {row['p_win_now']}, have {row['troops_now']} of {row['troops_needed']} troops, "
                             f"needs {row['commanders_needed']} more commander(s) and {row['gold_needed']} gold")
        lines.append("")
        for lane, body in entry["lanes"].items():
            if lane == "synthesis":
                continue
            lines.append(f"### {lane} ({body.get('decider')})")
            if body.get("summary"):
                lines.append(f"{body['summary']}")
            for reason in (body.get("reasons") or [])[:12]:
                saw = reason.get("saw")
                got = reason.get("concluded")
                lines.append(f"- **{reason.get('step')}**: saw {saw} -> {got}")
            lines.append("")
        if entry["orders"]:
            lines.append("### orders")
            for order in entry["orders"]:
                mark = "applied" if order["applied"] else f"REFUSED ({order['refused_because']})"
                lines.append(f"- `{order['method']}` commander {order['commander']} {order['args']} -- {mark}")
            lines.append("")
        for battle in entry["battles"]:
            lines.append(f"### battle at province {battle['province']} ({battle.get('play_name')})")
            lines.append(f"- we fought {battle['our_fought']} and lost {battle['our_died']}; "
                         f"they fought {battle['their_fought']} and lost {battle['their_died']}; "
                         f"exchange {battle['exchange']} gold; province taken: {'unknown' if battle['taken'] is None else bool(battle['taken'])}")
            lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("beliefs", type=Path, help="a game's beliefs.sqlite3")
    ap.add_argument("--format", choices=("jsonl", "md"), default="md")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    game = turns(a.beliefs)
    if a.format == "jsonl":
        text = "\n".join(json.dumps(t, default=str) for t in game)
    else:
        text = to_markdown(game, title=str(a.beliefs.parent.name))
    if a.out:
        a.out.write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
