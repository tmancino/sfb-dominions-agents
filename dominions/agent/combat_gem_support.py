"""Evidence-gated gem carrying for observed combat casters.

This producer prepares only path-specific transfers.  Spell ids are supplied by
the combat agenda; this module does not invent a spell or claim that a transfer
causes a cast.  The next observation remains the authority for carried gems.
"""
import sqlite3
from pathlib import Path

from dominions.agent.booster_pipeline import effective_magic_paths
from dominions.agent.types import ProposedOrder

_PATHS = "FAWESDNGB"
_NAMES = dict(zip(_PATHS, ("fire", "air", "water", "earth", "astral",
                           "death", "nature", "glamour", "blood")))


def gem_support_orders(obs, mage_ids, spell_ids, *, gamedata_db,
                       troops_per_cast=20, reserve=1, max_mages=None):
    """Return current-turn gem transfers for local observed army demand.

    ``spell_ids`` must come from the current combat agenda.  A mage receives
    enough gems for ``ceil(local living troops / troops_per_cast)`` proposed
    casts of the first legal gem spell, bounded by available stock after the
    per-path reserve.  Existing carried gems are included, so repeated calls
    cannot request the same stock twice when the caller updates its ledger.
    """
    if type(troops_per_cast) is not int or troops_per_cast <= 0:
        raise ValueError("troops_per_cast must be positive")
    if type(reserve) is not int or reserve < 0:
        raise ValueError("reserve must be nonnegative")
    state = obs.nation_state or {}
    levels = state.get("research_levels") or {}
    stock = state.get("gem_stock_by_path") or {}
    if levels.get("turn") != obs.turn:
        return []
    if levels.get("nation_id") is not None and levels.get("nation_id") != obs.nation_id:
        return []
    if not isinstance(stock, dict):
        return []
    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        spells = {}
        for spell_id in spell_ids:
            if type(spell_id) is not int or spell_id in spells:
                continue
            row = db.execute(
                "SELECT s.id,s.name,s.researchlevel,s.school,s.path1,s.pathlevel1,"
                "s.path2,s.pathlevel2,s.gemcost,"
                "(SELECT max(CAST(e.ritual AS INTEGER)) FROM effects_spells e "
                " WHERE e.record_id=s.effect_record_id) AS ritual "
                "FROM spells s WHERE s.id=?", (spell_id,)).fetchone()
            if row is not None:
                spells[spell_id] = dict(row)
    units = {u.get("instance_id"): u for u in obs.units
             if u.get("nation") == obs.nation_id}
    remaining = {path: int(stock.get(name, 0)) - reserve
                 for path, name in _NAMES.items()}
    labs = {p.get("province_id") for p in obs.provinces
            if p.get("owner") == obs.nation_id and p.get("has_lab") is True
            and not p.get("under_siege")}
    result = []
    for mage_id in mage_ids:
        if max_mages is not None and len(result) >= max_mages:
            break
        mage = units.get(mage_id)
        if (not mage or mage.get("is_commander") is not True
                or mage.get("current_hp", 0) <= 0
                or mage.get("province") not in labs):
            continue
        inv = mage.get("combat_inventory") or {}
        if inv.get("known") is not True or inv.get("turn") != obs.turn:
            continue
        troops = sum(1 for unit in obs.units
                     if unit.get("nation") == obs.nation_id
                     and unit.get("province") == mage.get("province")
                     and unit.get("current_hp", 0) > 0
                     and unit.get("is_commander", False) is False
                     and unit.get("is_mount", False) is False)
        if troops <= 0:
            continue
        effective = effective_magic_paths(gamedata_db, inv,
                                          inv.get("stored_magic_paths") or {})
        if effective is None:
            continue
        chosen = None
        for spell in spells.values():
            research = int(spell["researchlevel"] or 0)
            school = str(spell["school"])
            current_research = levels.get("levels", {}).get(school,
                levels.get("levels", {}).get(int(spell["school"]), 0))
            if (str(spell.get("ritual") or "").strip()
                    or int(current_research or 0) < research
                    or int(spell["gemcost"] or 0) <= 0):
                continue
            legal = True
            for suffix in (1, 2):
                raw_path = spell[f"path{suffix}"]
                path = -1 if raw_path is None or str(raw_path).strip() in ("", "-1") else int(raw_path)
                raw_level = spell[f"pathlevel{suffix}"]
                level = 0 if raw_level is None or str(raw_level).strip() == "" else int(raw_level)
                if path < 0 or level <= 0:
                    continue
                letter = _PATHS[path]
                if effective["paths"].get(letter, 0) < level:
                    legal = False
                    break
            if not legal:
                continue
            raw_path = spell["path1"]
            path = _PATHS[int(raw_path)]
            casts = (troops + troops_per_cast - 1) // troops_per_cast
            amount = int(spell["gemcost"]) * casts
            # Missing paths are treated as zero; only the selected spell's
            # currency needs a current stock observation.
            carried = inv.get('carried_resources') or {}
            deficit = max(0, amount - int(carried.get(_NAMES[path], 0)))
            if remaining.get(path, 0) < deficit:
                continue
            chosen = (path, amount, spell)
            break
        if chosen is None:
            continue
        path, amount, spell = chosen
        carried = inv.get("carried_resources") or {}
        desired = {name: int(carried.get(name, 0)) for name in _NAMES.values()}
        already_carried = int(carried.get(_NAMES[path], 0))
        desired[_NAMES[path]] += max(0, amount - already_carried)
        deficit = max(0, amount - already_carried)
        if not deficit:
            continue
        remaining[path] -= deficit
        result.append(ProposedOrder(
            "transfer_gems", mage_id, {"desired": desired},
            valuation={"reservation": {"turn": obs.turn,
                                        "spell_id": int(spell["id"]),
                                        "costs_by_path": {_NAMES[path]: deficit},
                                        "casts": casts},
                        "basis": "current legal agenda spell and local living army"}))
    return result
