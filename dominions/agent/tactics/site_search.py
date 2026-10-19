"""SITE SEARCH as a priced playbook under the scoring contract (user 2026-09-05: "identify
the most effective way to search and find magic sites as Ulm ... this can be determined
mathematically from the data in the god view ... then value it for our strategy").

Plain English. A magic site is a permanent gem mine sitting in a province, invisible until a
mage stands there and looks for it. Looking costs that mage its whole turn -- the turn it
would otherwise spend researching -- and what it finds is decided by three things and nothing
else:

  * the province's TERRAIN. A forest or a waste holds about one site; a farm about two thirds
    of one. Roughly a third of every province's sites are level 0, which means they are on
    the map from the start and no search ever finds them -- only levels 1 and up are a prize.
  * the mage's PATH and its LEVEL in it. A search finds every site of the paths the mage has,
    up to the level the mage has in that path, and nothing else. Ulm's Master Smith (Earth 2,
    Fire 1) finds Earth sites of level 1-2 and Fire sites of level 1.
  * what is ALREADY known there. A site we can already see pays us nothing for finding it
    again, so its gems come off the expectation.

`gamedata/site_search_prior.json` holds the first two as a measured table: 272 god-view
boards, 4,346 province observations, the true site list of every province joined to the
gamedata `MagicSites` rows (`gamedata/build_site_prior.py`). So the price of a search is not a
guess any more:

    value = (expected gems per turn found) x GOLD_PER["gem_income"]
          + (expected gold per turn found) x GOLD_PER["income"]
          - (the research points the mage gives up) x GOLD_PER["research"]

with `kind` "knowledge" and `turns` 1 (the search resolves on the next host), which is the
same shape and the same currency the magic lane already uses for research. Every option is in
the trace, including the ones that lost.

What this does NOT do. It does not move a mage: it prices the search where the mage stands,
and `province_ranking` says which of our provinces would pay best so another lane can route a
searcher there. It does not model remote site-searching rituals, nor the non-gem worth of a
site (a recruitable unit, a scale, a resource bonus) -- those are upside it never claims.

The one PROVEN order it writes is `decode_2h.MOVE_ORDERS[7]`, "search for magic sites", the
client's own manual menu item, effect-verified by the engine's turn report ("Dementius the
Battle Deacon has searched Forbidden Forest", `documents/commander-orders-complete.md`). It
takes no argument.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from dominions.agent import value as V
from dominions.agent.types import ProposedOrder, Reason

#: `decode_2h.MOVE_ORDERS[7]`, the manual "Search for Magic Sites" menu item. No argument.
SITE_SEARCH_ORDER = 7
#: The measured table (`gamedata/build_site_prior.py`).
PRIOR_PATH = Path(__file__).resolve().parents[2] / "gamedata" / "site_search_prior.json"
#: Research points a mage in a laboratory makes in a turn -- the magic lane's own number
#: (`lanes/magic.MageDecider._value`), the thing a searching mage gives up.
RESEARCH_POINTS = 2.0
#: A search worth less than this in gold-equivalents is not proposed (the mage researches).
MIN_VALUE = 1.0

_PRIOR: dict | None = None
_SITES: dict[str, dict[int, dict]] = {}


def prior(path: Path | str | None = None) -> dict:
    """The fitted table, read once."""
    global _PRIOR
    if path is not None:
        return json.loads(Path(path).read_text())
    if _PRIOR is None:
        _PRIOR = json.loads(PRIOR_PATH.read_text()) if PRIOR_PATH.exists() else {"measured": {"terrain": {}}}
    return _PRIOR


#: `MagicSites.path` name -> the gamedata path letter. The same crosswalk the fitter uses
#: (`gamedata/build_site_prior.PATH_LETTER`); `gamedata/` is deliberately not an importable
#: package (pyproject), so the ten names are restated rather than imported.
PATH_LETTER = {"Fire": "F", "Air": "A", "Water": "W", "Earth": "E", "Astral": "S",
               "Death": "D", "Nature": "N", "Glamour": "G", "Blood": "B", "Holy": "H"}


def site_facts(gamedata_db) -> dict[int, dict]:
    """`{site id: {"path": letter, "level": n, "gems": n, "gold": n}}` -- what a site we can
    already SEE is worth, so its gems come off the expectation instead of being claimed twice."""
    key = str(gamedata_db)
    if key in _SITES:
        return _SITES[key]

    def _int(v) -> int:
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0

    con = sqlite3.connect(key)
    con.row_factory = sqlite3.Row
    try:
        out = {}
        for row in con.execute("SELECT * FROM MagicSites"):
            d = dict(row)
            out[_int(d["id"])] = {"path": PATH_LETTER.get(d["path"], "?"), "level": _int(d["level"]),
                                  "gems": sum(_int(d[k]) for k in "FAWESDNGB"), "gold": _int(d["gold"])}
    finally:
        con.close()
    _SITES[key] = out
    return out


def terrain_of(province: dict) -> str | None:
    """The terrain word for a province record, or None when the map declared none."""
    name = province.get("terrain_name")
    if name:
        return str(name)
    mask = province.get("terrain")
    if not mask:
        return None                     # 0 is "plains" on a declaring map and "unknown" on any other
    from dominions.formats import map_file
    return map_file.terrain_name(int(mask))


def expected_find(terrain: str | None, path_levels: dict[str, int], *,
                  seen: dict[str, float] | None = None, table: dict | None = None,
                  attempted: dict[str, int] | None = None) -> dict:
    """What one search is expected to FIND: `{"gems", "gold", "res", "sites", "basis"}`.

    `path_levels` is the mage's paths (`{"E": 2, "F": 1}`); a path with level 0 finds nothing.
    `seen` is the gems per path we can already see in that province, which are subtracted --
    a site found is a site that pays only once. An unmeasured terrain falls back to the mean
    over the measured ones and says so in the basis. ``attempted`` records completed
    searches: only levels above that coverage can produce incremental discoveries.
    Visible gem income and covered-band expectations overlap, so use their maximum
    rather than subtracting both from the cumulative expectation."""
    doc = table or prior()
    measured = (doc.get("measured") or {}).get("terrain") or {}
    cell = measured.get(terrain or "")
    if cell is None and measured:
        cell = _pooled(measured)
        basis = f"terrain {terrain or 'unknown'} not in the table: the mean over {len(measured)} measured terrains"
    elif cell is None:
        return {"gems": 0.0, "gold": 0.0, "res": 0.0, "sites": 0.0, "basis": "no site prior on disk"}
    else:
        basis = f"{terrain}, fitted on {cell['n_provinces']} god-view provinces"
    out = {"gems": 0.0, "gold": 0.0, "res": 0.0, "sites": 0.0}
    parts = []
    for path, level in sorted(path_levels.items()):
        lvl = min(int(level or 0), 4)
        if lvl < 1:
            continue
        band = (cell.get("paths") or {}).get(path, {}).get(str(lvl))
        if not band:
            continue
        covered = min(max(int((attempted or {}).get(path, 0)), 0), 4)
        if covered >= lvl:
            continue
        previous = (cell.get("paths") or {}).get(path, {}).get(str(covered), {})
        gems = max(0.0, float(band["gems"]) - max(
            float(previous.get("gems", 0)), float((seen or {}).get(path, 0.0))))
        out["gems"] += gems
        out["gold"] += max(0.0, float(band["gold"]) - float(previous.get("gold", 0)))
        out["res"] += max(0.0, float(band["res"]) - float(previous.get("res", 0)))
        out["sites"] += max(0.0, float(band["sites"]) - float(previous.get("sites", 0)))
        parts.append(f"{path}{lvl} {gems:.3f}")
    out["basis"] = f"{basis}; " + (", ".join(parts) if parts else "no path finds anything here") + " gem/turn"
    return out


def _pooled(measured: dict) -> dict:
    """The measured terrains averaged, weighted by how many provinces each was fitted on."""
    total = sum(t["n_provinces"] for t in measured.values()) or 1
    paths: dict[str, dict[str, dict]] = {}
    for t in measured.values():
        w = t["n_provinces"] / total
        for path, levels in (t.get("paths") or {}).items():
            for lvl, band in levels.items():
                cell = paths.setdefault(path, {}).setdefault(lvl, {"gems": 0.0, "gold": 0.0, "res": 0.0, "sites": 0.0})
                for k in cell:
                    cell[k] += w * float(band[k])
    return {"n_provinces": total, "paths": paths}


def seen_gems(province: dict, facts: dict[int, dict], path_levels: dict[str, int]) -> dict[str, float]:
    """Gems per path from the sites already VISIBLE in this province that this mage's levels
    would have found -- what a search here can no longer win."""
    out: dict[str, float] = {}
    for sid in province.get("sites") or []:
        s = facts.get(int(sid))
        if not s or s["level"] < 1:
            continue                       # level 0 is on the map from the start: no search found it
        lvl = int(path_levels.get(s["path"], 0) or 0)
        if s["level"] <= lvl:
            out[s["path"]] = out.get(s["path"], 0.0) + float(s["gems"])
    return out


def _paths_of(mage: dict) -> dict[str, int]:
    raw = mage.get("paths")
    if isinstance(raw, str):
        raw = json.loads(raw or "{}")
    return {str(k): int(v) for k, v in (raw or {}).items() if int(v or 0) > 0}


def province_ranking(obs, ctx, path_levels: dict[str, int], *, table: dict | None = None,
                     gamedata_db=None) -> list[tuple[int, float, str]]:
    """`[(province, expected gems/turn, terrain)]` over the provinces WE OWN, best first, for a
    mage with `path_levels`. What the military lane needs to route a searcher; not an order."""
    facts = site_facts(gamedata_db) if gamedata_db else {}
    out = []
    for p in obs.provinces:
        if p.get("owner") != obs.nation_id:
            continue
        terrain = terrain_of(p)
        coverage = (ctx.features.get("site_search_attempts") or {}).get(p["province_id"], {})
        find = expected_find(terrain, path_levels, seen=seen_gems(p, facts, path_levels),
                             table=table, attempted=coverage)
        out.append((int(p["province_id"]), round(find["gems"], 4), terrain or "unknown"))
    return sorted(out, key=lambda t: -t[1])


def search_options(obs, ctx, store=None, *, mages: list[dict] | None = None, gamedata_db=None,
                   research_points: float = RESEARCH_POINTS, table: dict | None = None,
                   skip: set | None = None) -> tuple[list[ProposedOrder], list[Reason]]:
    """Ranked `set_map_order` site-search orders (best first) with a `Valuation` each, plus the
    trace. `mages` defaults to this turn's `belief_mage` rows; `skip` names commanders another
    lane has already ordered."""
    if mages is None:
        mages = list(store.read("belief_mage", turn=obs.turn)) if store is not None else []
    gamedata_db = gamedata_db or (ctx.features.get("gamedata_db") if ctx is not None else None)
    facts = site_facts(gamedata_db) if gamedata_db else {}
    by_province = {int(p["province_id"]): p for p in obs.provinces}
    skip = set(skip or ())
    #: two mages in one province must not both claim the same path-and-level band
    claimed: dict[tuple[int, str], float] = {}
    scored: list[tuple[float, ProposedOrder]] = []
    trace: list[Reason] = []
    for mage in sorted(mages, key=lambda m: int(m.get("instance_id") or 0)):
        iid = int(mage.get("instance_id") or 0)
        if iid in skip:
            trace.append(Reason("skipped", {"mage": iid}, "another lane already ordered this commander"))
            continue
        paths = _paths_of(mage)
        pid = int(mage.get("province") or 0)
        province = by_province.get(pid)
        if not paths or province is None:
            trace.append(Reason("cannot search", {"mage": iid, "province": pid, "paths": paths},
                                "no magic path" if not paths else "province not in this turn's view"))
            continue
        terrain = terrain_of(province)
        seen = seen_gems(province, facts, paths)
        for path in paths:
            seen[path] = seen.get(path, 0.0) + claimed.get((pid, path), 0.0)
        coverage = ((ctx.features.get("site_search_attempts") or {}).get(pid, {})
                    if ctx is not None else {})
        find = expected_find(terrain, paths, seen=seen, table=table, attempted=coverage)
        gain = find["gems"] * V.GOLD_PER["gem_income"] + find["gold"] * V.GOLD_PER["income"]
        cost = float(research_points) * V.GOLD_PER["research"] if mage.get("has_lab") else 0.0
        changes = {"gem_income": find["gems"], "income": find["gold"]}
        if cost:
            changes["research"] = -float(research_points)
        basis = (f"site search in {pid} by {mage.get('name') or iid} ({find['basis']}): "
                 f"{find['gems']:.3f} gem/turn at {V.GOLD_PER['gem_income']:.0f} gold each"
                 + (f", minus {research_points:.0f} research point(s) forgone" if cost else ", no laboratory to give up"))
        tag = V.value(ctx, gain - cost, "knowledge", basis, turns=1, changes=changes)
        trace.append(Reason("site search", {"mage": iid, "province": pid, "terrain": terrain or "unknown",
                                            "paths": paths}, tag.as_dict(), tag.value))
        if tag.value < MIN_VALUE:
            continue
        for path, level in paths.items():
            band = expected_find(terrain, {path: level}, table=table)
            claimed[(pid, path)] = claimed.get((pid, path), 0.0) + band["gems"]
        scored.append((tag.value, ProposedOrder(method="set_map_order", commander_iid=iid,
                                                args={"order_code": SITE_SEARCH_ORDER, "arg": 0}, valuation=tag)))
    scored.sort(key=lambda t: -t[0])
    return [o for _, o in scored], trace
