#!/usr/bin/env python3
"""Game memory: querying and searching ONE game's ledger.

TWO RETRIEVAL PROBLEMS, AND CONFLATING THEM IS THE MISTAKE
    * **World knowledge** -- what the manuals and the community know. Millions of characters,
      static, shared by every game, and the question is fuzzy ("how should I plan expansion").
      That is `documents/retrieval.py`: chunked, embedded, reranked. It has to be.
    * **Game memory** -- what happened in THIS game. Measured on a 16-turn game: 19 tables,
      about 2,300 rows, of which ~240 are prose. The question is precise ("what did we promise
      Marignon, and on which turn"). Embedding that would be slower, lossier and less exact
      than a WHERE clause.

    So this module is SQL first and full-text second, and it does not import a model.

WHAT MAKES IT ITERABLE
    A game's ledger is a FILE. That means a question asked of turn 12 is replayable forever:
    the same store, the same question, the same answer. Prompts are usually impossible to
    regression-test because the world moves; here it does not. That is what the golden-question
    harness in `documents/skills.md` is built on.

FAIL LOUD, NOT EMPTY
    A table that does not exist yet (the agreement register, the message log) is reported as
    MISSING, never as "no rows". "Nobody has promised anything" and "we do not record promises"
    are different answers, and only one of them is safe to act on.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

#: Columns that hold prose worth searching. Everything else is numbers and ids, which a WHERE
#: clause finds better than any search does.
PROSE = {
    "briefing": ("sentence", "lanes"),
    "decision": ("plan", "summary", "trace", "alternatives"),
    "order_audit": ("reason", "method", "args"),
    "trajectory": ("basis", "trigger", "goals"),
    "belief_campaign": ("status",),
}

#: The diplomacy tables the design calls for. Absent until built -- and their absence is
#: REPORTED, because a diplomat that reads "no agreements" from a store that cannot hold
#: agreements would believe it had promised nothing.
DIPLOMATIC = ("belief_agreement", "message_log", "belief_relation")


class TableMissing(KeyError):
    """The ledger has no such table. Not the same as an empty one."""


@dataclass(frozen=True)
class Hit:
    """One row a search matched, with the turn and the column that matched it."""

    table: str
    turn: int
    column: str
    text: str
    row: dict

    def cite(self) -> str:
        return f"[{self.table}@t{self.turn}.{self.column}]"


class Ledger:
    """One game's belief store, read-only, as a question-answering surface."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"no game ledger at {self.path}")
        self.db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        self.db.row_factory = sqlite3.Row

    # -- what is in here at all ----------------------------------------------------------
    def tables(self) -> dict[str, int]:
        out = {}
        for (name,) in self.db.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
            try:
                out[name] = self.db.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
            except sqlite3.DatabaseError:
                continue
        return out

    def turns(self) -> list[int]:
        try:
            return [r[0] for r in self.db.execute("SELECT DISTINCT turn FROM decision ORDER BY turn")]
        except sqlite3.OperationalError:
            return []

    def missing_diplomacy(self) -> list[str]:
        """Which diplomacy tables this ledger cannot hold. Named, never silently empty."""
        have = set(self.tables())
        return [t for t in DIPLOMATIC if t not in have]

    # -- precise questions ---------------------------------------------------------------
    def query(self, table: str, *, turn: int | None = None, limit: int = 200, **where) -> list[dict]:
        have = self.tables()
        if table not in have:
            raise TableMissing(
                f"{table!r} is not in this ledger ({self.path.name}). It holds: {sorted(have)}. "
                "An absent table is not an empty one -- do not read this as 'nothing happened'.")
        cols = {r[1] for r in self.db.execute(f'PRAGMA table_info("{table}")')}
        sql, args = f'SELECT * FROM "{table}" WHERE 1=1', []
        if turn is not None and "turn" in cols:
            sql, args = sql + " AND turn = ?", [*args, turn]
        for key, value in where.items():
            if key not in cols:
                raise TableMissing(f"{table!r} has no column {key!r}; it has {sorted(cols)}")
            sql, args = sql + f' AND "{key}" = ?', [*args, value]
        order = " ORDER BY turn" if "turn" in cols else ""
        return [dict(r) for r in self.db.execute(f"{sql}{order} LIMIT ?", [*args, limit])]

    def latest(self, table: str, **where) -> dict | None:
        rows = self.query(table, **where)
        return max(rows, key=lambda r: r.get("turn", 0)) if rows else None

    # -- fuzzy questions, over the prose only ---------------------------------------------
    def search(self, text: str, *, tables: tuple[str, ...] = (), since: int | None = None,
               limit: int = 20) -> list[Hit]:
        """Find `text` in the ledger's prose. Case-insensitive substring, on purpose.

        The corpus needed embeddings because it is huge and the question is fuzzy. This is a
        few hundred sentences the harness wrote itself, in its own vocabulary, so a literal
        match is both exact and explainable -- and an explainable miss is better than a
        plausible wrong hit.
        """
        want = re.compile(re.escape(text), re.I)
        have = self.tables()
        hits: list[Hit] = []
        for table, columns in PROSE.items():
            if table not in have or (tables and table not in tables):
                continue
            for row in self.db.execute(f'SELECT * FROM "{table}"'):
                row = dict(row)
                if since is not None and (row.get("turn") or 0) < since:
                    continue
                for col in columns:
                    value = row.get(col)
                    if isinstance(value, str) and want.search(value):
                        hits.append(Hit(table, int(row.get("turn") or 0), col, value, row))
                        break
        return sorted(hits, key=lambda h: -h.turn)[:limit]

    # -- the shapes a skill actually asks for ---------------------------------------------
    def timeline(self, first: int | None = None, last: int | None = None) -> list[dict]:
        """Turn by turn: the route we held, what we proposed, and what the gate refused. The
        spine every "why did we do that" question hangs off."""
        have = self.tables()
        out = []
        for turn in self.turns():
            if first is not None and turn < first or last is not None and turn > last:
                continue
            audit = self.query("order_audit", turn=turn) if "order_audit" in have else []
            # SAME RULE AS EVERYWHERE ELSE, applied consistently: a ledger without a trajectory
            # table reports the route as None rather than raising. The rule is that an absent
            # table is NAMED, not that every caller must know which tables exist.
            route = (self.latest("trajectory") or {}).get("route") if "trajectory" in have else None
            row = {"turn": turn,
                   "route": route,
                   "lanes": {d["lane"]: d.get("plan") for d in self.query("decision", turn=turn)},
                   "applied": sum(1 for a in audit if a["applied"]),
                   "refused": [(a["lane"], a["reason"]) for a in audit if not a["applied"]]}
            out.append(row)
        return out

    def about_nation(self, nation: int) -> dict:
        """Everything this ledger knows about one nation, for a diplomat's opening question."""
        have = self.tables()
        out = {"nation": nation, "missing": self.missing_diplomacy(), "briefings": [], "sightings": 0}
        if "briefing" in have:
            out["briefings"] = [{"turn": r["turn"], "sentence": r["sentence"]}
                                for r in self.query("briefing", nation=nation) if r.get("sentence")]
        if "sighting" in have:
            out["sightings"] = self.db.execute(
                "SELECT count(*) FROM sighting WHERE nation = ?", (nation,)).fetchone()[0]
        for table in DIPLOMATIC:
            if table in have:
                out[table] = self.query(table, nation=nation) if "nation" in {
                    r[1] for r in self.db.execute(f'PRAGMA table_info("{table}")')} else []
        return out

    def close(self) -> None:
        self.db.close()


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ledger", type=Path)
    ap.add_argument("--search", default=None)
    ap.add_argument("--nation", type=int, default=None)
    ap.add_argument("--timeline", action="store_true")
    a = ap.parse_args(argv)
    led = Ledger(a.ledger)
    if a.search:
        for h in led.search(a.search):
            print(f"{h.cite():34s} {' '.join(h.text.split())[:130]}")
    elif a.nation is not None:
        print(json.dumps(led.about_nation(a.nation), indent=1, default=str))
    elif a.timeline:
        for row in led.timeline():
            print(json.dumps(row, default=str))
    else:
        print(json.dumps({"tables": led.tables(), "turns": led.turns(),
                          "missing_diplomacy": led.missing_diplomacy()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
