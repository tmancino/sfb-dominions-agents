"""Acashic Record / Acashic Knowledge: remote province site-search rituals.

STANDS DOWN TODAY, AND SAYS SO.  Both spells are native-verified against
gamedata (school/research/path/gemcost below), but the native UI TARGET
argument a remote site search takes is NOT witnessed -- unlike
astral_scouting.py's Astral Projection wiring, which has a native-witnessed
range/target model. `gym/env.cast_ritual` is the boundary that knows this, and
it refuses a targeted ritual for any spell outside its
`TARGETED_RITUAL_SPELL_IDS`. This module now consults that same set, so it
proposes nothing rather than proposing something the writer will reject: across
V12 rounds 24-34 it proposed 278 casts, all 278 were refused, and each one also
cost the mage the research order it had replaced. Witness the target byte on a
real hosted turn, add the spell id to `TARGETED_RITUAL_SPELL_IDS`, and this
stage comes back on with no other change.

Favors these rituals over plain research whenever legal and affordable: they
grow the SAME gem income that gates every other ritual in this codebase, and
early-game, unsearched-province backlog is at its largest, so the compounding
benefit is highest early. Reuses astral_scouting.py's decoded-map distance
helper rather than duplicating it.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from dominions.agent.astral_scouting import _verified_distance
from dominions.agent.research_state import observed_levels
from dominions.agent.types import ProposedOrder

# (spell_id, school, researchlevel, path index 4=Astral, pathlevel, gemcost);
# weaker-but-cheaper first is tried second, so list strongest first.
_CANDIDATES = (
    {"spell_id": 1034, "school": 0, "researchlevel": 6, "path_level": 3, "gemcost": 25},
    {"spell_id": 1012, "school": 0, "researchlevel": 5, "path_level": 2, "gemcost": 10},
)


def _verified_spells(gamedata_db):
    """Only spells whose installed row matches the declared requirements exactly.

    AND whose TARGET argument the `.2h` writer can actually write.  A remote
    site search is meaningless without a target province, and
    `gym/env.cast_ritual` refuses a targeted ritual for any spell outside
    `TARGETED_RITUAL_SPELL_IDS` -- the proof set this module used to ignore.
    MEASURED across V12 rounds 24-34: 278 Acashic Record/Knowledge orders were
    proposed and 278 were refused at the writer, and because `candidate` below
    hands back a `replaces` that the magic lane removes from the order list, the
    mage lost his research order too and did NOTHING on each of those turns.
    Refusing here costs nothing that was ever cast and buys back the research.
    """
    from dominions.gym.env import TARGETED_RITUAL_SPELL_IDS

    verified = []
    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as con:
        for spec in _CANDIDATES:
            if spec["spell_id"] not in TARGETED_RITUAL_SPELL_IDS:
                continue
            row = con.execute(
                "SELECT school,researchlevel,path1,pathlevel1,gemcost FROM spells WHERE id=?",
                (str(spec["spell_id"]),)).fetchone()
            if row is None:
                continue
            school, researchlevel, path1, pathlevel1, gemcost = (int(v) for v in row)
            if (school, researchlevel, path1, pathlevel1, gemcost) != (
                    spec["school"], spec["researchlevel"], 4, spec["path_level"], spec["gemcost"]):
                continue
            verified.append(spec)
    return verified


def candidate(obs, ctx, orders, *, gamedata_db, excluded_targets=(),
              excluded_casters=()):
    """Return one research-order replacement casting the strongest affordable
    site-search ritual at the nearest currently-owned, not-recently-scouted
    province -- or None when nothing is legal, affordable, or needed.

    ``excluded_casters`` are commanders another stage has a standing first
    claim on -- in practice the one commander a castable global enchantment
    needs this turn.  A site search is re-orderable next turn; a global is a
    once-per-world purchase, and taking its caster's research order here
    refused it outright on 72 measured turns."""
    if not gamedata_db:
        return None
    reserved = {int(iid) for iid in excluded_casters}
    verified = _verified_spells(gamedata_db)
    if not verified:
        return None
    levels = observed_levels(obs)
    stock = ((obs.nation_state or {}).get("gem_stock_by_path") or {}).get("astral", 0)
    provinces = {int(p["province_id"]): p for p in obs.provinces}
    owned = {pid: p for pid, p in provinces.items() if p.get("owner") == obs.nation_id}
    excluded = {int(pid) for pid in excluded_targets}
    unscouted = [pid for pid, p in sorted(owned.items())
                 if pid not in excluded and not any(
                     r.get("turn") == obs.turn for r in p.get("scout_message_reports", []))]
    if not unscouted:
        return None
    units = {int(u["instance_id"]): u for u in obs.units}
    for spec in verified:
        if levels.get(spec["school"], -1) < spec["researchlevel"] or stock < spec["gemcost"]:
            continue
        for prior in orders:
            if (prior.method != "set_map_order" or prior.args.get("order_code") != 4
                    or prior.commander_iid in reserved):
                continue
            mage = units.get(prior.commander_iid, {})
            inv = mage.get("combat_inventory") or {}
            paths = inv.get("stored_magic_paths") or {}
            source = provinces.get(int(mage.get("province") or 0), {})
            if (mage.get("nation") != obs.nation_id or not mage.get("is_commander")
                    or (mage.get("current_hp") or 0) <= 0 or inv.get("known") is not True
                    or inv.get("turn") != obs.turn or paths.get("S", 0) < spec["path_level"]
                    or source.get("owner") != obs.nation_id or not source.get("has_lab")
                    or source.get("under_siege")):
                continue
            for target in unscouted:
                distance = _verified_distance(provinces, source["province_id"], target)
                if distance is not None:
                    return {
                        "replaces": prior,
                        "order": ProposedOrder("cast_ritual", prior.commander_iid,
                                               {"spell_id": spec["spell_id"], "target_province": target}),
                        "gem_path": "astral", "gem_cost": spec["gemcost"], "target": target,
                        "spell_id": spec["spell_id"],
                        "scope": "requirements native-verified; target-selection heuristic, "
                                 "native search-effect execution pending verification",
                    }
    return None
