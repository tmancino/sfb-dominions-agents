#!/usr/bin/env python3
"""Capture the engine's own play, turn by turn, as compact tables -- the data a
behaviour-cloning warm start learns from (`documents/ml-architecture-plan.md`
R2: "AI-play observation pipeline").

Plain-English intent: the engine only writes a player's fog-limited turn file
for HUMAN seats, so a nation the engine's AI plays leaves no turn file at all.
What it does leave after every host is the master file `ftherlnd` (god-view,
no seal) plus the score and status dumps. This module reads those, once per
hosted turn, into four small row sets -- provinces, nations, units, scores --
and appends them to per-game parquet files. A 126-turn game is a few MB of
tables. Captured runner jobs also retain compressed native masters with hashes
outside the working game directory, so parser corrections can reconstruct the
tables after that directory is deleted. Older table-only captures cannot promise
complete reconstruction.

Isolation (plan section 1): this is god-view and it is allowed here because it
is used to LABEL what the AI did, never as a policy input. The trainer pairs
each labelled action with the fog-limited view reconstructed for that seat.

Every unit row carries its OWNING nation (`decode_2h.RECORD_NATION`, the
byte the engine itself stores), so "Ulm's units" means exactly that -- never
the province a unit stands in, never what a scout would report.

Labellers, from consecutive snapshots:
- `label_transitions`: per nation and turn, province gains/losses, research
  progress, newly observed units by type (arrival cause unverified).
- `label_owner_changes`: units whose OWNER field changed between turns,
  aggregated per (turn, from nation, to nation) -- measured: a mercenary
  company (gamedata `Mercenary` "The Black Fists": a Captain and 30 Macemen)
  was Arcoscephale's at turn 3, Ulm's at turn 4 and the mercenary pool's
  (nation 2, province 1989 = off-map) at turn 10. A hire, a release, a
  capture. These units are excluded from `label_moves` for that turn: their
  province change is the hire, not a march.
- `label_moves`: a unit whose province changed (owner unchanged), aggregated
  per (turn, nation, from, to) with unit and commander counts -- squads move
  as one block (measured: 1,210 of 1,210 squad moves), so a row is an army's
  march.
- `label_battles`: per (turn, province) where units of one or more nations
  were lost (present before, absent now; a dead unit is placed by its
  surviving squad-mates, else by its last province) or wounded, with the
  nations present, losses per nation, and the owner before/after. The
  engine writes no battle report, so this is the honest reconstruction;
  which side attacked is not known from state alone.
Orders proper (what each commander was TOLD to do) are the next campaign.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from dominions.formats import decode_2h, trn_commanders, trn_nation, trn_provinces
from dominions.formats.state_reader import read_scores

PROVINCE_SCHEMA = pa.schema([
    ("turn", pa.int32()), ("province_id", pa.int32()), ("owner", pa.int32()),
    ("has_fort", pa.bool_()), ("has_lab", pa.bool_()), ("defense", pa.int32()),
    ("gem_income", pa.int32()),
])
#: `gold` is the TREASURY (gold in hand), not income -- `trn_nation.OFF_GOLD`, decoded
#: since 2026-09-03 but never captured here. Without it an AI-play capture cannot answer
#: the one question a spending baseline is for ("did the engine's AI sit on a pile of gold
#: or spend it down every turn?"), because income alone says what came IN, never what was
#: kept. Added 2026-09-16 for the AI-baseline report; a capture written before that date
#: has no `gold` column and `ai_baseline` says so rather than inventing a zero.
NATION_SCHEMA = pa.schema([
    ("turn", pa.int32()), ("nation", pa.int32()), ("status", pa.int32()),
    ("provinces", pa.int32()), ("dominion", pa.int32()), ("research", pa.int32()),
    ("gem_income", pa.int32()), ("income", pa.int32()), ("gold", pa.int32()),
])
UNIT_SCHEMA = pa.schema([
    ("turn", pa.int32()), ("instance_id", pa.int64()), ("type_id", pa.int32()),
    ("current_hp", pa.int32()), ("full_hp", pa.int32()), ("squad_id", pa.int64()),
    ("province", pa.int32()), ("is_commander", pa.bool_()), ("nation", pa.int32()),
], metadata={b"commander_identity": b"detail_block_v1",
             b"legacy_incompatible": b"old captures inferred commander from absent squad"})
SCORE_SCHEMA = pa.schema([
    ("turn", pa.int32()), ("nation_name", pa.string()), ("section", pa.string()),
    ("value", pa.int32()),
])
TABLES = {"provinces": PROVINCE_SCHEMA, "nations": NATION_SCHEMA,
          "units": UNIT_SCHEMA, "scores": SCORE_SCHEMA}


@dataclass
class Snapshot:
    turn: int
    provinces: list[dict] = field(default_factory=list)
    nations: list[dict] = field(default_factory=list)
    units: list[dict] = field(default_factory=list)
    scores: list[dict] = field(default_factory=list)


def _statuses(game_dir: Path) -> dict[int, int]:
    """nation id -> statusdump control column (1 human, 2 AI, negative = out)."""
    path = game_dir / "statusdump.txt"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("Nation"):
            parts = line.split("\t")
            try:
                out[int(parts[1])] = int(parts[3])
            except (IndexError, ValueError):
                continue
    return out


def snapshot(game_dir: Path, turn: int, nation_ids: list[int], hp_by_type: dict[int, int]) -> Snapshot:
    """Read one hosted turn's master file + dumps into row sets."""
    game_dir = Path(game_dir)
    data = (game_dir / "ftherlnd").read_bytes()
    snap = Snapshot(turn=turn)
    for p in trn_provinces.read_provinces(data):
        snap.provinces.append({"turn": turn, "province_id": p.province_id, "owner": p.owner,
                               "has_fort": p.has_fort, "has_lab": p.has_lab,
                               "defense": p.defense, "gem_income": p.gem_income})
    statuses = _statuses(game_dir)
    for nid in nation_ids:
        try:
            st = trn_nation.read_nation_state(data, nid)
        except trn_nation.NotANationRecord:
            continue   # a nation not in this game (or already gone from the record)
        snap.nations.append({"turn": turn, "nation": nid, "status": statuses.get(nid, 0),
                             "provinces": st.provinces, "dominion": st.dominion,
                             "research": st.research, "gem_income": st.gem_income,
                             "income": st.income, "gold": st.gold})
    records = decode_2h.unit_records(data, hp_by_type)
    commander_ids = trn_commanders.commander_numbers(data, hp_by_type, records=records)
    for r in records:
        snap.units.append({"turn": turn, "instance_id": r.instance_id, "type_id": r.type_id,
                           "current_hp": r.current_hp, "full_hp": r.full_hp,
                           "squad_id": -1 if r.squad_id is None else r.squad_id,
                           "province": r.province, "is_commander": r.instance_id in commander_ids,
                           "nation": r.nation})
    scores_file = game_dir / "scores.html"
    if scores_file.exists():
        for section, per_nation in read_scores(scores_file).items():
            for name, value in per_nation.items():
                snap.scores.append({"turn": turn, "nation_name": name, "section": section,
                                    "value": int(value)})
    return snap


class CaptureWriter:
    """Append snapshots to four parquet files under `out_dir` named
    `<prefix>.<table>.parquet`; `close()` finalises them. Rows are buffered per
    turn and written immediately, so a crash keeps every completed turn."""

    def __init__(self, out_dir: Path, prefix: str):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self._writers: dict[str, pq.ParquetWriter] = {}
        self.turns = 0

    def path(self, table: str) -> Path:
        return self.out_dir / f"{self.prefix}.{table}.parquet"

    def add(self, snap: Snapshot) -> None:
        for table, schema in TABLES.items():
            rows = getattr(snap, table)
            if not rows:
                continue
            if table not in self._writers:
                self._writers[table] = pq.ParquetWriter(str(self.path(table)), schema)
            self._writers[table].write_table(pa.Table.from_pylist(rows, schema=schema))
        self.turns += 1

    def close(self) -> None:
        for w in self._writers.values():
            w.close()
        self._writers.clear()


def read_capture(out_dir: Path, prefix: str) -> dict[str, list[dict]]:
    out = {}
    for table in TABLES:
        p = Path(out_dir) / f"{prefix}.{table}.parquet"
        out[table] = pq.read_table(str(p)).to_pylist() if p.exists() else []
    return out


def _consecutive_pairs(snapshots):
    """A sparse interval cannot establish a one-turn action or battle label."""
    pairs = list(zip(snapshots, snapshots[1:]))
    for prev, cur in pairs:
        if cur.turn != prev.turn + 1:
            raise ValueError(
                f"labels require consecutive ordered turns; observed {prev.turn} -> {cur.turn}"
            )
    return pairs


def label_transitions(snapshots: list[Snapshot]) -> list[dict]:
    """Infer per-nation, per-turn events from consecutive snapshots:
    `gain_province` / `lose_province` (by owner change), `research` (points
    gained), `unit_appeared` (a newly observed identity, grouped by owning nation and
    type). Appearance alone cannot establish paid recruitment or summoning."""
    events: list[dict] = []
    for prev, cur in _consecutive_pairs(snapshots):
        owner_prev = {p["province_id"]: p["owner"] for p in prev.provinces}
        owner_cur = {p["province_id"]: p["owner"] for p in cur.provinces}
        for pid, owner in owner_cur.items():
            before = owner_prev.get(pid)
            if before is None or owner is None:
                continue
            if before != owner:
                if owner:
                    events.append({"turn": cur.turn, "nation": owner, "event": "gain_province",
                                   "detail": pid, "count": 1})
                if before:
                    events.append({"turn": cur.turn, "nation": before, "event": "lose_province",
                                   "detail": pid, "count": 1})
        research_prev = {n["nation"]: n["research"] for n in prev.nations}
        for n in cur.nations:
            delta = n["research"] - research_prev.get(n["nation"], n["research"])
            if delta > 0:
                events.append({"turn": cur.turn, "nation": n["nation"], "event": "research",
                               "detail": 0, "count": delta})
        current_ids = {u["instance_id"] for u in cur.units}
        disappeared: dict[tuple[int, int], int] = {}
        for u in prev.units:
            if u["instance_id"] not in current_ids:
                key = (u["nation"], u["type_id"])
                disappeared[key] = disappeared.get(key, 0) + 1
        for (nation, type_id), count in sorted(disappeared.items()):
            events.append({"turn": cur.turn, "nation": nation, "event": "unit_disappeared",
                           "detail": type_id, "count": count, "cause": "unknown",
                           "action_label_verified": False})
        seen = {u["instance_id"] for u in prev.units}
        recruits: dict[tuple[int, int], int] = {}
        for u in cur.units:
            if u["instance_id"] in seen or not u["nation"]:
                continue
            recruits[(u["nation"], u["type_id"])] = recruits.get((u["nation"], u["type_id"]), 0) + 1
        for (nation, type_id), count in sorted(recruits.items()):
            events.append({"turn": cur.turn, "nation": nation, "event": "unit_appeared",
                           "detail": type_id, "count": count,
                           "cause": "unknown", "action_label_verified": False})
    return events


def _by_id(snap: Snapshot) -> dict[int, dict]:
    return {u["instance_id"]: u for u in snap.units}


def label_owner_changes(snapshots: list[Snapshot]) -> list[dict]:
    """Units whose owner field changed between consecutive turns (hire,
    release, capture), aggregated per (turn, from nation, to nation)."""
    events: list[dict] = []
    for prev, cur in _consecutive_pairs(snapshots):
        before = _by_id(prev)
        agg: dict[tuple[int, int], list[int]] = {}
        for u in cur.units:
            p = before.get(u["instance_id"])
            if p is None or p["nation"] == u["nation"]:
                continue
            key = (p["nation"], u["nation"])
            agg.setdefault(key, [0, 0])
            agg[key][0] += 1
            agg[key][1] += int(u["is_commander"])
        for (src, dst), (units, commanders) in sorted(agg.items()):
            events.append({"turn": cur.turn, "event": "owner_change", "from_nation": src,
                           "to_nation": dst, "units": units, "commanders": commanders})
    return events


def label_moves(snapshots: list[Snapshot]) -> list[dict]:
    """Movement: units whose province changed between consecutive turns with
    the same owner, aggregated per (turn, nation, from, to)."""
    events: list[dict] = []
    for prev, cur in _consecutive_pairs(snapshots):
        before = _by_id(prev)
        agg: dict[tuple[int, int, int], list[int]] = {}
        for u in cur.units:
            p = before.get(u["instance_id"])
            if (p is None or p["province"] == u["province"] or u["province"] > 1500
                    or p["province"] > 1500 or p["nation"] != u["nation"]):
                continue
            key = (u["nation"], p["province"], u["province"])
            agg.setdefault(key, [0, 0])
            agg[key][0] += 1
            agg[key][1] += int(u["is_commander"])
        for (nation, src, dst), (units, commanders) in sorted(agg.items()):
            events.append({"turn": cur.turn, "nation": nation, "event": "move", "from": src,
                           "to": dst, "units": units, "commanders": commanders})
    return events


def label_battles(snapshots: list[Snapshot]) -> list[dict]:
    """Battles reconstructed from losses, wounds and ownership changes per
    province and turn (see the module docstring for what is and is not known)."""
    events: list[dict] = []
    for prev, cur in _consecutive_pairs(snapshots):
        before, after = _by_id(prev), _by_id(cur)
        owner_prev = {p["province_id"]: p["owner"] for p in prev.provinces}
        owner_cur = {p["province_id"]: p["owner"] for p in cur.provinces}
        squad_now: dict[int, int] = {}
        for u in cur.units:
            if u["squad_id"] != -1 and u["province"] <= 1500:
                squad_now.setdefault(u["squad_id"], u["province"])
        losses: dict[int, dict[int, int]] = {}
        wounded: dict[int, dict[int, int]] = {}
        present: dict[int, set[int]] = {}
        for iid, u in before.items():
            if iid in after:
                continue
            where = squad_now.get(u["squad_id"], u["province"]) if u["squad_id"] != -1 else u["province"]
            if where > 1500:
                continue
            losses.setdefault(where, {}).setdefault(u["nation"], 0)
            losses[where][u["nation"]] += 1
        for iid, u in after.items():
            p = before.get(iid)
            if u["province"] <= 1500:
                present.setdefault(u["province"], set()).add(u["nation"])
            if p is not None and u["current_hp"] < p["current_hp"] and u["province"] <= 1500:
                wounded.setdefault(u["province"], {}).setdefault(u["nation"], 0)
                wounded[u["province"]][u["nation"]] += 1
        for province in sorted(set(losses) | set(wounded)):
            lost = losses.get(province, {})
            hurt = wounded.get(province, {})
            nations = sorted(set(lost) | set(hurt) | present.get(province, set()))
            if len([n for n in nations if n != 0]) + (1 if 0 in nations else 0) < 2 and owner_prev.get(province) == owner_cur.get(province):
                continue   # one side only and no change of hands: attrition, not a battle
            events.append({"turn": cur.turn, "event": "possible_battle", "province": province,
                           "action_label_verified": False,
                           "nations": nations, "missing_units": {str(k): v for k, v in sorted(lost.items())},
                           "hp_decreases": {str(k): v for k, v in sorted(hurt.items())},
                           "owner_before": owner_prev.get(province), "owner_after": owner_cur.get(province)})
    return events
