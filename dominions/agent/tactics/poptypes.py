"""A conquered province's OWN PEOPLE -- what it can recruit, troops AND commanders -- from the
two garrison lines the turn file shows while it is still independent.

Plain English. Every independent province belongs to a population type that fixes both its
defenders and what its new owner may recruit there. The engine keeps the type number to
itself: it is in neither the province record nor any map-indexed array of the turn file
(hunted 2026-09-05 with three provinces of known type). What the turn file does show is the
garrison's two biggest lines with exact counts. The god-view corpus (96 boards, 1,760
independent provinces at turn one, `teacher_capture`) shows the WHOLE garrison including its
commanders, so the two lines index a table: lines -> full troop set + commander types.

Checked against the docker client (2026-09-05): Wold's recruit screen offered Militia,
Archer, Light Infantry and Commander, Priest, Scout; the table's row for its lines gives
Militia, Archer, Light Infantry and Commander, Priest (a Scout never stands in a garrison).
Ryd (Wolf tribe) offered Wolf Tribe Archer/Warrior; the table adds Barbarian Chief and Wolf
Tribe Shaman as its commanders. A type the province cannot really recruit is IGNORED by the
engine (measured), never a failure, so a wrong row costs a wasted queue entry, not a game.

`gamedata/poptype_rosters.json`: {"t1,t2": {"troops": [...], "commanders": [...], "n": rows,
"agree": share of rows with this exact troop set}} -- built by the corpus script in the
capture notes; rebuild it when more boards are captured.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

TABLE = Path(__file__).resolve().parents[2] / "gamedata" / "poptype_rosters.json"


@lru_cache(maxsize=1)
def table() -> dict[str, dict]:
    if not TABLE.exists():
        return {}
    return json.loads(TABLE.read_text())


def roster_for(lines: dict[int, int] | None) -> dict | None:
    """The roster row for a garrison's visible lines `{type_id: count}`, or None."""
    if not lines:
        return None
    top = sorted(int(t) for t, _ in sorted(lines.items(), key=lambda kv: -int(kv[1]))[:2])
    return table().get(",".join(map(str, top)))


def commanders_of(row: dict | None) -> list[int]:
    """The commander types a conquered province of this kind RECRUITS: the client-verified list
    when the family was captured (Wold takes Commander 34 and Priest 240; the garrison's
    Commander 35 is ignored by the engine -- measured 2026-09-05), else the garrison's own
    commanders, UNVERIFIED: an id the province cannot recruit is ignored, never a failure."""
    if not row:
        return []
    # VERIFIED ONLY. An unverified garrison commander id recruited at a province is not
    # ignored like a wrong troop: the host died on it ("get_com cnr 127", smoke 2026-09-05).
    return list(row.get("commanders_verified") or [])


def verified(row: dict | None) -> bool:
    return bool(row and row.get("commanders_verified"))


def troops_of(row: dict | None) -> list[int]:
    if not row:
        return []
    return sorted(set(row.get("troops") or []) | set(row.get("troops_verified") or []))


@lru_cache(maxsize=1)
def all_commanders() -> frozenset[int]:
    """Every commander type any province of the table fields or recruits -- so perception
    counts an indep Priest or Barbarian Chief as a commander (it is not a fort leader). The
    table's garrison commanders exclude any type that ever fights as a troop (a Lion Tribe
    Warrior leads a squad in some garrisons; counting it made 80 "commanders" in one game)."""
    out: set[int] = set()
    for row in table().values():
        out |= set(row.get("commanders") or []) | set(row.get("commanders_verified") or [])
    return frozenset(out)
