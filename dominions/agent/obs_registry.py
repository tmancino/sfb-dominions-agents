#!/usr/bin/env python3
"""The observation registry: every observable a player can read from a game, in one list
(`agent/obs_registry.toml`), and the per-game CATALOGUE written from it.

Why (user direction 2026-09-03): every sub-agent reads what exists from ONE place instead
of guessing; what is not decoded is a named open item, not a surprise. Rules:
- an entry with status `decoded`/`partial` names its reader; `open` names why it is open;
- an entry marked `wired` names the Observation field it sits on, and `check_observation`
  verifies that field is really there -- the registry cannot claim more than perception
  delivers;
- `source = "ftherlnd"` is god view: labels, critic and grader only, never a policy input
  (the registry carries the tag so a consumer list can be audited).

`catalogue(obs, extra)` writes the per-game catalogue: the game constants the lobby knows,
plus for every registry entry its status and, when wired, how much of it this game's turn
file showed (counts), so a specialist can read at any time what this game exposes.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from dominions.agent.types import Observation

REGISTRY_PATH = Path(__file__).with_name("obs_registry.toml")
STATUSES = ("decoded", "partial", "open")
SOURCES = ("trn", "ftherlnd", "gamedata", "setup")
VOLATILITY = ("fixed", "slow", "fast")


class RegistryError(ValueError):
    pass


@dataclass(frozen=True)
class Entry:
    name: str
    entity: str
    scope: str
    source: str
    status: str
    reader: str
    wired: bool
    field: str
    volatility: str
    consumers: tuple[str, ...]
    evidence: str


def load(path: Path = REGISTRY_PATH) -> list[Entry]:
    doc = tomllib.loads(Path(path).read_text())
    if doc.get("schema") != 1:
        raise RegistryError(f"registry schema {doc.get('schema')!r}, expected 1")
    out, seen = [], set()
    for e in doc["obs"]:
        name = e["name"]
        if name in seen:
            raise RegistryError(f"duplicate entry {name}")
        seen.add(name)
        st, src, vol = e["status"], e["source"], e["volatility"]
        if st not in STATUSES or src not in SOURCES or vol not in VOLATILITY:
            raise RegistryError(f"{name}: bad status/source/volatility {st!r}/{src!r}/{vol!r}")
        reader = e.get("reader", "")
        if st in ("decoded", "partial") and not reader and e.get("wired"):
            raise RegistryError(f"{name}: wired but names no reader")
        if st == "open" and (reader or e.get("wired")):
            raise RegistryError(f"{name}: open entries have no reader and are not wired")
        if not e.get("evidence"):
            raise RegistryError(f"{name}: every entry states its evidence")
        wired = bool(e.get("wired", False))
        if wired and not e.get("field"):
            raise RegistryError(f"{name}: wired entries name their Observation field")
        out.append(Entry(name, e["entity"], e["scope"], src, st, reader, wired, e.get("field", ""), vol,
                         tuple(e.get("consumers", [])), e["evidence"]))
    return out


def _present(obs: Observation, field: str) -> tuple[bool, int | None]:
    """(the field exists on the Observation, how many items it showed this turn)."""
    head = field.split("[")[0].split(".")[0].split(",")[0]
    if not hasattr(obs, head):
        return False, None
    value = getattr(obs, head)
    if "[]" in field:                       # a per-item field: count the items that carry it
        sub = field.split("[].")[1].split(",")[0]
        return all(sub in item for item in value), len(value)
    if "." in field and "[" not in field:   # a nested key, e.g. nation_state.income
        sub = field.split(".", 1)[1]
        return isinstance(value, dict) and sub in value, 1 if value else 0
    if isinstance(value, (list, dict)):
        return True, len(value)
    return True, 1


def check_observation(obs: Observation, entries: list[Entry] | None = None) -> None:
    """Fail loud if a wired entry names a field the Observation does not carry."""
    for e in entries or load():
        if e.wired:
            ok, _ = _present(obs, e.field)
            if not ok:
                raise RegistryError(f"registry says {e.name} is wired at Observation.{e.field}, but it is not there")


def catalogue(obs: Observation, *, game: dict | None = None, entries: list[Entry] | None = None) -> dict:
    """The per-game catalogue: game constants + every observable's status and what this turn showed."""
    entries = entries or load()
    check_observation(obs, entries)
    rows = []
    for e in entries:
        row = {"name": e.name, "entity": e.entity, "scope": e.scope, "source": e.source, "status": e.status,
               "wired": e.wired, "volatility": e.volatility, "consumers": list(e.consumers)}
        if e.wired:
            _, n = _present(obs, e.field)
            row["shown"] = n
        else:
            row["why"] = e.evidence
        rows.append(row)
    counts = {s: sum(1 for e in entries if e.status == s) for s in STATUSES}
    return {"schema": 1, "game": dict(game or {}), "turn_catalogued": obs.turn, "seat": obs.nation_id,
            "counts": counts | {"wired": sum(1 for e in entries if e.wired)}, "observables": rows}


def open_items(entries: list[Entry] | None = None) -> list[tuple[str, str]]:
    """The named decode work: (name, why) for every open entry."""
    return [(e.name, e.evidence) for e in (entries or load()) if e.status == "open"]


def check_needs(who: str, needs: tuple[str, ...] | list[str], entries: list[Entry] | None = None) -> None:
    """A specialist's declared needs against the registry (user ruling 2026-09-03: the list
    is complete, wiring is pulled by declared need, an unmet need REFUSES composition).
    A need must name a registry entry that is wired; anything else is an error naming
    the gap, never a silent zero."""
    by_name = {e.name: e for e in (entries or load())}
    unknown = [n for n in needs if n not in by_name]
    if unknown:
        raise RegistryError(f"{who} needs observables the registry does not list: {unknown}")
    unwired = [n for n in needs if not by_name[n].wired]
    if unwired:
        detail = "; ".join(f"{n} ({by_name[n].status}: {by_name[n].evidence})" for n in unwired)
        raise RegistryError(f"{who} needs observables that are not wired yet -- decode and wire them first: {detail}")


def backlog(entries: list[Entry] | None = None, declared: dict[str, tuple[str, ...]] | None = None) -> list[dict]:
    """The decode backlog: every not-wired entry, ranked by how many specialists wait on it
    (the registry's consumers plus any `declared` needs: name -> needs), then by name."""
    entries = entries or load()
    waiting: dict[str, set[str]] = {e.name: set(e.consumers) for e in entries}
    for who, needs in (declared or {}).items():
        for n in needs:
            waiting.setdefault(n, set()).add(who)
    rows = [{"name": e.name, "status": e.status, "waiting": sorted(waiting[e.name]), "why": e.evidence}
            for e in entries if not e.wired]
    rows.sort(key=lambda r: (-len(r["waiting"]), r["name"]))
    return rows
