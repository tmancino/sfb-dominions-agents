#!/usr/bin/env python3
"""One SQLite database per game holding everything the agent BELIEVES (never what is
true): sightings, each tracker's belief tables, the trajectory, and a per-turn snapshot.

The store knows no belief by name. A tracker DECLARES its tables (`TableSpec`) and the
store creates them
that is what lets sub-agents be added, swapped or dropped without
touching this file. Only three tables are the store's own: `meta` (schema_version and
the game's identity), `sighting` (the shared raw record every tracker reads) and
`snapshot` (a turn's rows, frozen, so the post-game grader scores beliefs exactly as
they stood). WAL mode and `schema_version` per the edge-product convention.

Every belief row carries `turn_seen`, `confidence` and `basis` (section 4.1): the store
enforces the three columns on every declared table so no tracker can write a belief
without its age and provenance.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1

#: Columns the store adds to every declared belief table (section 4.1: a belief always
#: carries its age and its provenance).
BELIEF_COLUMNS = {"turn": "INTEGER NOT NULL", "turn_seen": "INTEGER NOT NULL",
                  "confidence": "REAL NOT NULL", "basis": "TEXT NOT NULL"}

_TYPES = {"INTEGER", "REAL", "TEXT", "BLOB"}


@dataclass(frozen=True)
class TableSpec:
    """A tracker's declaration of one belief table: its own columns (name -> SQL type)
    and the columns that identify a row within a turn (`key`). The store adds
    BELIEF_COLUMNS and a primary key of (turn, *key)."""
    name: str
    columns: dict[str, str]
    key: tuple[str, ...]
    volatility: dict[str, str] = field(default_factory=dict)   # column -> Volatility value, declared, not enforced

    def __post_init__(self):
        if not self.name.isidentifier() or self.name in ("meta", "sighting", "snapshot"):
            raise ValueError(f"bad belief table name {self.name!r}")
        for c, t in self.columns.items():
            if not c.isidentifier() or c in BELIEF_COLUMNS:
                raise ValueError(f"bad column {c!r} in {self.name}")
            if t.split()[0].upper() not in _TYPES:
                raise ValueError(f"column {c!r}: type must be one of {sorted(_TYPES)}")
        for k in self.key:
            if k not in self.columns:
                raise ValueError(f"key column {k!r} not declared in {self.name}")


class BeliefStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.db = sqlite3.connect(str(self.path), isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self._tables: dict[str, TableSpec] = {}
        self._init()

    # -- schema -----------------------------------------------------------------------
    def _init(self) -> None:
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sighting (
            id INTEGER PRIMARY KEY, turn INTEGER NOT NULL, province INTEGER,
            nation INTEGER, kind TEXT NOT NULL, payload TEXT NOT NULL, complete INTEGER NOT NULL DEFAULT 0);
        CREATE INDEX IF NOT EXISTS sighting_turn ON sighting(turn);
        CREATE INDEX IF NOT EXISTS sighting_prov ON sighting(province, kind);
        CREATE TABLE IF NOT EXISTS snapshot (
            turn INTEGER NOT NULL, tbl TEXT NOT NULL, rows TEXT NOT NULL, PRIMARY KEY (turn, tbl));
        """)
        cur = self.db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if cur is None:
            self.db.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        elif int(cur[0]) != SCHEMA_VERSION:
            raise RuntimeError(f"belief store {self.path} is schema {cur[0]}, this code is {SCHEMA_VERSION}")
        # a REOPENED store knows its tables again (the specs were recorded at registration);
        # without this a grader or a second process read every belief table as absent
        for key, value in self.db.execute("SELECT key, value FROM meta WHERE key LIKE 'table:%'"):
            d = json.loads(value)
            name = key.split(":", 1)[1]
            self._tables[name] = TableSpec(name, d["columns"], tuple(d["key"]), d.get("volatility", {}))

    def register(self, spec: TableSpec) -> None:
        """Create a tracker's table if absent. Registering the same spec twice is a no-op;
        a DIFFERENT spec under an existing name fails loud (a tracker changed its shape:
        bump the store's schema or rename the table)."""
        cols = {**BELIEF_COLUMNS, **spec.columns}
        if spec.name in self._tables:
            if self._tables[spec.name] != spec:
                raise RuntimeError(f"table {spec.name} already registered with a different spec")
            return
        existing = [r[1] for r in self.db.execute(f"PRAGMA table_info({spec.name})")]
        if existing and existing != list(cols):
            raise RuntimeError(f"table {spec.name} exists with columns {existing}, spec has {list(cols)}")
        if not existing:
            defs = ", ".join(f"{c} {t}" for c, t in cols.items())
            pk = ", ".join(("turn",) + spec.key)
            self.db.execute(f"CREATE TABLE {spec.name} ({defs}, PRIMARY KEY ({pk}))")
        self._tables[spec.name] = spec
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)",
                        (f"table:{spec.name}", json.dumps({"columns": spec.columns, "key": spec.key, "volatility": spec.volatility})))

    @property
    def tables(self) -> dict[str, TableSpec]:
        return dict(self._tables)

    # -- meta -------------------------------------------------------------------------
    def set_meta(self, key: str, value: Any) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, json.dumps(value)))

    def meta(self, key: str, default=None):
        r = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return default if r is None else (json.loads(r[0]) if key != "schema_version" else int(r[0]))

    # -- sightings ---------------------------------------------------------------------
    def sight(self, turn: int, kind: str, payload: dict, *, province: int | None = None,
              nation: int | None = None, complete: bool = False) -> None:
        self.db.execute("INSERT INTO sighting (turn, province, nation, kind, payload, complete) VALUES (?,?,?,?,?,?)",
                        (turn, province, nation, kind, json.dumps(payload, sort_keys=True), int(complete)))

    def sightings(self, *, kind: str | None = None, province: int | None = None, nation: int | None = None,
                  since: int | None = None, until: int | None = None) -> list[dict]:
        q, args = "SELECT * FROM sighting WHERE 1=1", []
        for col, val in (("kind", kind), ("province", province), ("nation", nation)):
            if val is not None:
                q += f" AND {col}=?"
                args.append(val)
        if since is not None:
            q += " AND turn>=?"
            args.append(since)
        if until is not None:
            q += " AND turn<=?"
            args.append(until)
        return [dict(r) | {"payload": json.loads(r["payload"])} for r in self.db.execute(q + " ORDER BY turn, id", args)]

    # -- beliefs -----------------------------------------------------------------------
    def write(self, table: str, rows: Iterable[dict]) -> int:
        """Upsert belief rows for one turn. Each row must carry every BELIEF_COLUMN and the key."""
        spec = self._tables[table]
        cols = list(BELIEF_COLUMNS) + list(spec.columns)
        n = 0
        with self.db:
            for row in rows:
                missing = [c for c in ("turn", "turn_seen", "confidence", "basis", *spec.key) if c not in row]
                if missing:
                    raise ValueError(f"{table}: row missing {missing}")
                vals = [row.get(c) for c in cols]
                self.db.execute(f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals)
                n += 1
        return n

    def read(self, table: str, turn: int | None = None, **where) -> list[dict]:
        if table not in self._tables:
            return []   # a missing tracker is "no belief", never "safe" (section 4)
        q, args = f"SELECT * FROM {table} WHERE 1=1", []
        if turn is not None:
            q += " AND turn=?"
            args.append(turn)
        for k, v in where.items():
            if k not in self._tables[table].columns:
                raise ValueError(f"{table} has no column {k}")
            q += f" AND {k}=?"
            args.append(v)
        return [dict(r) for r in self.db.execute(q, args)]

    def latest(self, table: str, **key) -> dict | None:
        """The most recent row for a key (any turn)."""
        rows = self.read(table, **key)
        return max(rows, key=lambda r: r["turn"]) if rows else None

    # -- snapshots ---------------------------------------------------------------------
    def snapshot(self, turn: int) -> dict[str, int]:
        """Freeze every registered table's rows for `turn` (B7). Returns row counts."""
        counts = {}
        with self.db:
            for name in self._tables:
                rows = self.read(name, turn=turn)
                self.db.execute("INSERT OR REPLACE INTO snapshot VALUES (?,?,?)", (turn, name, json.dumps(rows, sort_keys=True)))
                counts[name] = len(rows)
        return counts

    def snapshots(self, turn: int) -> dict[str, list[dict]]:
        return {r["tbl"]: json.loads(r["rows"]) for r in self.db.execute("SELECT tbl, rows FROM snapshot WHERE turn=?", (turn,))}

    def close(self) -> None:
        self.db.close()
