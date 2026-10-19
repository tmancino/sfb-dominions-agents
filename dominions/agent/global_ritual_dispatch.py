"""Walk a qualified global-ritual caster to a laboratory he can cast from.

A global enchantment needs TWO things of one commander at once: the magic path
level the spell asks for, and a laboratory (a fortified one, per the valuation
contract) to stand in while he casts it.  `agent/global_rituals.py` only ever
looked at commanders who HAPPENED to be standing in such a lab already, so an
empire whose only path-5 caster was anywhere else cast nothing and said only
"no living observed caster reaches E5 in a protected lab".

That is not a magic problem, it is a ROUTING problem, and it is the mirror image
of `agent/fort_lab_builders.py`: that module walks a BUILDER to a labless fort so
a lab can be raised; this one walks a CASTER to an existing lab so a ritual can
be cast.

Measured on the 36 stored v12 campaigns (read-only, 2026-09-17): the Earth-4+
caster -- the only commander who reaches the Earth 5 these globals need, once he
wears the forged Earth Boots -- stood OUTSIDE every laboratory on 1,261 of 3,274
observed turns (39%), in 31 of 36 games.  On 201 of those turns his province
decoded to owned ground and a laboratory stood elsewhere, so an ordinary legal
move order was available and nothing issued one.  `v12-round12/g002` is the
clean witness: Construction 9 researched, 136-166 Earth gems banked, Earth Boots
forged and worn since turn 47, and at turn 105 still zero globals -- because the
Earth-5 caster (the pretender) and the only fortified labs were never in the
same province.

Nothing here invents a caster, a lab or a spell.  It consumes the selector's own
refusal record -- which is raised only after demand, research, price and net
value have all cleared -- re-checks that the gems are genuinely in the pile, and
then proposes one ordinary legal move per global, priced against the research
turns the walk costs.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from dominions.agent.global_rituals import qualified_labs
from dominions.agent.types import ProposedOrder

#: A commander's research output per turn, the same lower-bound formula
#: `fort_lab_builders` prices a builder's travel with.
_RESEARCH_BASE = 5
_RESEARCH_PER_PATH = 2


def _is_pretender(gamedata_db, type_id) -> bool:
    """True when this unit TYPE is a pretender chassis, read from gamedata.

    `BaseU.pathcost` is the design-point price of a chassis' magic; only the 284
    pretender chassis carry one (and every one of them also carries a `startdom`).
    This is a read of the native database, not a guess from a name.
    """
    if type_id is None or not gamedata_db:
        return False
    try:
        with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as con:
            row = con.execute("SELECT pathcost FROM BaseU WHERE id=?", (str(int(type_id)),)).fetchone()
    except (OSError, sqlite3.Error, TypeError, ValueError):
        return False
    if row is None:
        return False
    raw = str(row[0] or "").strip()
    try:
        return float(raw) > 0
    except ValueError:
        return False


def _research_rate(paths, research_bonus=0) -> int:
    total = sum(int(v) for k, v in (paths or {}).items() if k != "H" and isinstance(v, (int, float)))
    return max(1, _RESEARCH_BASE + _RESEARCH_PER_PATH * total + int(research_bonus or 0))


def proposals(obs, ctx, orders=(), *, refusals, gamedata_db=None, research_gold=8.0,
              committed=(), config_path=None, report=None):
    """One march order per worth-casting global whose only blocker is WHERE its caster stands.

    `refusals` is the list `global_rituals.choices` filled this turn.  Only the
    `caster_location` gate is consumed: by construction that refusal means the
    global is researched, wanted, priced above its cast price, and not already up
    -- everything except a caster standing in a lab.

    `report`, when a dict is passed, is filled with the per-global decision and
    its refusals, so a turn that marches nobody still says why.
    """
    from dominions.agent.booster_pipeline import _support_routes, effective_magic_paths
    from dominions.agent.movement import load_traits

    gamedata_db = gamedata_db or (getattr(ctx, "features", {}) or {}).get("gamedata_db")
    census = report if report is not None else {}
    census.update({"turn": getattr(obs, "turn", None), "marched": [], "refusals": []})

    def refuse(spell_id, why, **detail):
        census["refusals"].append({"spell_id": spell_id, "reason": why, **detail})
        return None

    wanted = [r for r in (refusals or ())
              if isinstance(r, dict) and r.get("gate") == "caster_location"]
    if not wanted or not gamedata_db:
        return []
    labs = qualified_labs(obs, config_path=config_path)
    if not labs:
        for row in wanted:
            refuse(row.get("spell_id"), "no fortified laboratory stands anywhere to walk to")
        return []
    stock = (getattr(obs, "nation_state", None) or {}).get("gem_stock_by_path") or {}
    own = {p.get("province_id") for p in getattr(obs, "provinces", []) or []
           if p.get("owner") == getattr(obs, "nation_id", None)}
    threats = set((getattr(ctx, "features", {}) or {}).get("threats") or ())
    orderable = (getattr(ctx, "features", {}) or {}).get("orderable")
    # A commander another lane has already spent this turn is not available, and
    # neither is one this lane has already given a non-research order to.
    busy = set(committed)
    for result in (getattr(ctx, "lane_results", {}) or {}).values():
        busy.update(o.commander_iid for o in result.chosen_orders() if o.commander_iid is not None)
    research_orders = {}
    for order in orders or ():
        iid = getattr(order, "commander_iid", None)
        if iid is None:
            continue
        if (getattr(order, "method", None) == "set_map_order"
                and (getattr(order, "args", None) or {}).get("order_code") == 4):
            research_orders[iid] = order
        else:
            busy.add(iid)

    try:
        with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as db:
            traits = load_traits(db, turn=getattr(obs, "turn", None))   # loaded once, not once per candidate
    except (OSError, sqlite3.Error):
        return []

    plans, taken = [], set()
    for row in sorted(wanted, key=lambda r: -float(r.get("net_gain") or 0.0)):
        sid = row.get("spell_id")
        need, path = row.get("need"), row.get("path")
        net = row.get("net_gain")
        gem_path, gem_cost = row.get("gem_path"), row.get("gem_cost")
        if not isinstance(need, int) or not isinstance(path, str) or not isinstance(net, (int, float)):
            refuse(sid, "the selector's refusal carries no usable path requirement")
            continue
        # The march is only honest when the cast at the end of it is affordable
        # TODAY: the selector checks the pile after this gate, so a global whose
        # gems are still short must not pull a caster off his research.
        have = stock.get(gem_path)
        if (not isinstance(gem_cost, int) or isinstance(have, bool)
                or not isinstance(have, (int, float)) or have < gem_cost):
            refuse(sid, f"the {gem_path} pile does not yet cover the cast",
                   have=have, need=gem_cost)
            continue
        candidates = []
        for unit in getattr(obs, "units", []) or []:
            iid = unit.get("instance_id")
            if (unit.get("nation") != getattr(obs, "nation_id", None)
                    or not unit.get("is_commander") or unit.get("current_hp", 0) <= 0
                    or unit.get("province") in labs or unit.get("province") not in own
                    or iid in busy or iid in taken
                    or (orderable is not None and iid not in orderable)):
                continue
            inv = unit.get("combat_inventory") or {}
            if inv.get("turn") != getattr(obs, "turn", None) or inv.get("known") is not True:
                continue
            try:
                effective = effective_magic_paths(gamedata_db, inv, inv.get("stored_magic_paths") or {})
            except (OSError, sqlite3.Error, TypeError, ValueError):
                effective = None
            if effective is None or int(effective["paths"].get(path, 0)) < need:
                continue
            candidates.append((unit, effective["paths"]))
        if not candidates:
            refuse(sid, f"no orderable commander outside a lab reaches {path}{need} either",
                   path=path, need=need)
            continue
        best, per_caster = None, []
        for unit, paths in candidates:
            # The same owned-and-passable routing every other walking commander
            # uses.  It already refuses to detach a commander from the soldiers
            # standing with him, which is how a general keeps his army.
            routes = _support_routes(obs, unit["instance_id"], gamedata_db, traits)
            reachable = [(len(route), pid, route) for pid, route in routes.items()
                         if pid in labs and len(route) > 1
                         and not (set(route[1:]) & threats)]
            if not reachable:
                per_caster.append({"caster": unit["instance_id"],
                                   "province": unit.get("province"),
                                   "reason": "no owned, unthreatened route to a fortified lab "
                                             "(a caster whose province did not decode has no "
                                             "route at all)"})
                continue
            length, pid, route = min(reachable)
            travel = length - 1
            rate = _research_rate(paths, unit.get("research_bonus"))
            opportunity = travel * rate * float(research_gold)
            if float(net) <= opportunity:
                per_caster.append({"caster": unit["instance_id"], "travel_turns": travel,
                                   "reason": "the walk costs more research than the cast is worth",
                                   "travel_opportunity_gold": opportunity,
                                   "cast_net_gain_gold": float(net)})
                continue
            pretender = _is_pretender(gamedata_db, unit.get("type_id"))
            key = (1 if pretender else 0, travel, unit["instance_id"])
            if best is None or key < best[0]:
                best = (key, unit, pid, route, travel, opportunity, pretender)
        if best is None:
            refuse(sid, "no qualified caster can reach a fortified lab for less than "
                        "the cast is worth", path=path, need=need, net_gain=float(net),
                   per_caster=per_caster)
            continue
        _key, unit, pid, route, travel, opportunity, pretender = best
        iid = unit["instance_id"]
        basis = {
            "spell_id": sid, "native_name": row.get("native_name"),
            "caster": iid, "from_province": route[0], "lab_province": pid,
            "route": list(route), "travel_turns": travel,
            "path": path, "path_level": need,
            "cast_net_gain_gold": float(net),
            "travel_opportunity_gold": opportunity,
            "gem_path": gem_path, "gem_cost": gem_cost, "gems_held": have,
            "is_pretender": pretender,
            "basis": ("a global this empire wants, can afford and has researched was "
                      "blocked only by WHERE its caster stands; he walks to the nearest "
                      "fortified laboratory by owned, passable provinces"),
        }
        if pretender:
            # Say it out loud: no escort mechanism exists for the pretender yet,
            # so this march spends the god's safety as well as his research.
            # The ranking key puts every other qualified caster ahead of him, so
            # he walks only when nobody else can make the trip pay -- and then
            # only along owned, unthreatened ground.
            basis["pretender_exposure"] = (
                "the only qualified caster is the pretender; there is no escort "
                "mechanism, so this march moves the god alone through owned ground")
        plans.append({
            "replaces": research_orders.get(iid),
            "order": ProposedOrder("move", iid, {"destination": route[1]}),
            "net_gain": float(net) - opportunity,
            "basis": basis,
        })
        taken.add(iid)
        census["marched"].append(basis)
    return plans
