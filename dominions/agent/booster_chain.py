"""Data-driven forge/equip path chains from current native item rules."""

from __future__ import annotations

from collections import deque

_PATHS = "FAWESDNGB"
_PATH_NAMES = dict(zip(_PATHS, ("fire", "air", "water", "earth", "astral",
                                "death", "nature", "glamour", "blood")))
_MILESTONES = {
    # These IDs and requirements are read again from the installed spells row;
    # the table only provides the supported public names/default item catalog.
    "golem": {"spell_id": 1097, "item_ids": (295, 207, 409)},
    "iron_angel": {"spell_id": 455, "item_ids": (295, 207, 409)},
}
_CATALOG_CONFIG = __import__("pathlib").Path(__file__).resolve().parents[1] / "configs/booster_chain.yaml"


def _milestone_catalog():
    """Load names/default item candidates; installed spell rows stay authoritative."""
    try:
        from omegaconf import OmegaConf
        data = OmegaConf.to_container(OmegaConf.load(_CATALOG_CONFIG), resolve=True)
        return {str(name): {"spell_id": int(value["spell_id"]),
                            "item_ids": tuple(int(item) for item in value.get("item_ids", ())) }
                for name, value in (data.get("milestones") or {}).items()}
    except (OSError, TypeError, ValueError, KeyError):
        return _MILESTONES


def native_item_rules(
    gamedata_db,
    item_ids,
    *,
    nation,
    research_levels,
    caster_paths,
    gem_stock,
    recipient_type_id,
    equipped=None,
    forge_bonus=0,
):
    """Build chain inputs directly from current BaseI and native forge/slot adapters."""
    from dominions.formats.equipment_slots import slots
    from dominions.formats.generic_forge_quote import item_rule, quote

    equipped = dict(equipped or {})
    result = []
    for raw_id in item_ids:
        rule = item_rule(gamedata_db, int(raw_id), nation=nation)
        record = rule.get("native_record") or {}
        bonuses = {
            path: int(record.get(path) or 0)
            for path in "FAWESDNGB"
            if str(record.get(path) or "").strip() not in ("", "0")
        }
        try:
            available_slots = slots(gamedata_db, int(raw_id), int(recipient_type_id), equipped)
        except (OSError, ValueError) as exc:
            available_slots = []
            rule.setdefault("blockers", []).append(str(exc))
        payment = quote(
            rule,
            research_levels=research_levels,
            caster_paths=caster_paths,
            gem_stock=gem_stock,
            forge_bonus=forge_bonus,
        )
        result.append(
            {
                **rule,
                "bonuses": bonuses,
                "gem_costs": payment.get("costs_by_path"),
                "slot": available_slots[0] if available_slots else None,
                "native_slots": available_slots,
                "native_payment": payment,
            }
        )
    return result


def plan_booster_chain(
    current_paths,
    target_paths,
    items,
    *,
    casters,
    construction=None,
    gem_stock=None,
    owned_items=(),
    equipped_items=(),
    occupied_slots=(),
    recipient_id=None,
    forge_bonus_by_caster=None,
    forge_costs_by_item_caster=None,
):
    """Return the shortest chain using BaseI path/cost rules and current casters."""
    paths = {str(k): int(v) for k, v in (current_paths or {}).items()}
    target = {str(k): int(v) for k, v in (target_paths or {}).items()}
    stock = {str(k): int(v) for k, v in (gem_stock or {}).items()}
    owned, worn = {int(x) for x in owned_items}, {int(x) for x in equipped_items}
    caster_paths = {
        c["id"]: {str(k): int(v) for k, v in (c.get("paths") or {}).items()}
        for c in (casters or ())
        if isinstance(c, dict) and c.get("id") is not None
    }
    if recipient_id is None and caster_paths:
        recipient_id = next(iter(caster_paths))
    if recipient_id not in caster_paths:
        return {
            "status": "blocked",
            "stages": [],
            "blockers": ["recipient caster evidence unavailable"],
        }
    if isinstance(occupied_slots, dict):
        slots_by_recipient = {int(k): set(v) for k, v in occupied_slots.items()}
    else:
        slots_by_recipient = {recipient_id: set(occupied_slots)}
    if not target or not caster_paths:
        return {
            "status": "blocked",
            "stages": [],
            "blockers": ["current caster evidence unavailable"],
        }
    if all(paths.get(p, 0) >= level for p, level in target.items()):
        return {"status": "ready", "stages": [], "paths": paths}
    rules, blockers = [], []
    for raw in items or ():
        try:
            iid = int(raw["item_id"])
            if "native_slots" in raw and not raw["native_slots"]:
                blockers.append(f"item {iid} has no compatible recipient slot")
                continue
            rule_paths = {str(k): int(v) for k, v in (raw.get("paths") or {}).items()}
            if not rule_paths:
                rule_paths = {str(raw["path"]): int(raw["path_level"])}
        except (KeyError, TypeError, ValueError):
            blockers.append("item rule incomplete")
            continue
        bonuses = raw.get("bonuses")
        if bonuses is None and "bonus" in raw and "path" in raw:
            bonuses = {str(raw["path"]): int(raw["bonus"])}
        if not isinstance(bonuses, dict) or not bonuses:
            blockers.append(f"item {iid} has no native path bonuses")
            continue
        costs = raw.get("gem_costs")
        if costs is None and raw.get("gem_cost") is not None:
            costs = {str(raw.get("gem_path", next(iter(rule_paths)))): int(raw["gem_cost"])}
        if not isinstance(costs, dict):
            blockers.append(f"item {iid} has no native path costs")
            continue
        if iid in worn or raw.get("standard") is False:
            continue
        if construction is None or int(raw.get("construction", construction)) > construction:
            blockers.append(f"item {iid} construction unavailable")
            continue
        rules.append(
            {
                **raw,
                "item_id": iid,
                "paths": rule_paths,
                "bonuses": {str(k): int(v) for k, v in bonuses.items()},
                "gem_costs": {str(k): int(v) for k, v in costs.items()},
                "slot": raw.get("slot", raw.get("type")),
            }
        )
    queue = deque([(paths, caster_paths, stock, slots_by_recipient, [], set())])
    seen = set()
    while queue:
        effective, cp, used_gems, used_slots, stages, made = queue.popleft()
        if all(effective.get(p, 0) >= level for p, level in target.items()):
            return {
                "status": "planned",
                "stages": stages,
                "paths": effective,
                "gem_stock": used_gems,
                "basis": "current BaseI paths/costs and acquired caster evidence",
            }
        state = (
            tuple(sorted(effective.items())),
            tuple(sorted((k, tuple(sorted(v.items()))) for k, v in cp.items())),
            tuple(sorted(used_gems.items())),
            tuple(sorted((k, tuple(sorted(v))) for k, v in used_slots.items())),
            tuple(sorted(made)),
        )
        if state in seen:
            continue
        seen.add(state)
        for rule in rules:
            iid, slot = rule["item_id"], rule["slot"]
            if iid in made or (slot is not None and slot in used_slots.get(recipient_id, set())):
                continue
            legal_forgers = [
                cid for cid, p in cp.items()
                if all(p.get(path, 0) >= level for path, level in rule["paths"].items())
            ]
            # Choose the least capable legal caster.  Excess path levels are
            # the primary ordering; a verified fixed forge discount breaks
            # ties.  This keeps high-path casters available for later work.
            def forger_key(cid):
                p = cp[cid]
                excess = sum(max(0, p.get(path, 0) - level)
                             for path, level in rule["paths"].items())
                total = sum(p.values())
                return (excess, total, -int((forge_bonus_by_caster or {}).get(cid, 0)), cid)
            legal_forgers.sort(key=forger_key)
            forge_caster = legal_forgers[0] if legal_forgers else None
            action = "equip" if iid in owned else "forge"
            if action == "forge" and forge_caster is None:
                blockers.append(f"item {iid} requires caster paths {rule['paths']}")
                continue
            newgems = dict(used_gems)
            if action == "forge":
                costs = ((forge_costs_by_item_caster or {}).get(iid, {}).get(forge_caster)
                         or rule["gem_costs"])
                if any(newgems.get(path, 0) < cost for path, cost in costs.items()):
                    blockers.append(f"item {iid} path-specific gems unavailable")
                    continue
                for path, cost in costs.items():
                    newgems[path] -= cost
            # A booster works only on a path the WEARER already has at least
            # one level in (dom6manual, "Empowerment"). Without this the search
            # happily handed a zero-Astral Master Smith an S1 from a Starshine
            # Skullcap and called Iron Angel reachable; the engine would have
            # cast nothing. Empowerment, not equipment, opens a missing path.
            credited = {path: level for path, level in rule["bonuses"].items()
                        if effective.get(path, 0) >= 1}
            if not credited:
                blockers.append(
                    f"item {iid} boosts {sorted(rule['bonuses'])} the recipient has no level in")
                continue
            new_effective = dict(effective)
            for path, level in credited.items():
                new_effective[path] = new_effective.get(path, 0) + level
            new_cp = {cid: dict(p) for cid, p in cp.items()}
            for path, level in credited.items():
                new_cp[recipient_id][path] = new_cp[recipient_id].get(path, 0) + level
            new_slots = {cid: set(value) for cid, value in used_slots.items()}
            if slot is not None:
                new_slots.setdefault(recipient_id, set()).add(slot)
            queue.append(
                (
                    new_effective,
                    new_cp,
                    newgems,
                    new_slots,
                    stages
                    + [
                        {
                            "kind": action,
                            "item_id": iid,
                            "forge_caster_id": forge_caster,
                            "recipient_id": recipient_id,
                            "paths": dict(rule["paths"]),
                            "gem_costs": dict(costs if action == "forge" else {}),
                            "forge_bonus": int((forge_bonus_by_caster or {}).get(forge_caster, 0))
                            if action == "forge" else 0,
                            "slot": slot,
                        }
                    ],
                    made | {iid},
                )
            )
    return {
        "status": "blocked",
        "stages": [],
        "blockers": sorted(set(blockers)),
        "basis": "no affordable native-supported path chain; acquisition may be required",
    }


def _spell_rule(gamedata_db, spell_id):
    """Read one installed spell and turn its path columns into requirements."""
    import sqlite3
    from pathlib import Path

    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT id,name,school,researchlevel,path1,pathlevel1,path2,pathlevel2,gemcost "
            "FROM spells WHERE id=?", (str(int(spell_id)),)).fetchone()
    if row is None:
        return None
    result = dict(row)
    requirements = {}
    for slot in (1, 2):
        raw_path = result[f"path{slot}"]
        path_id = -1 if raw_path is None or raw_path == "" else int(raw_path)
        level = int(result[f"pathlevel{slot}"] or 0)
        if path_id >= 0 and level:
            requirements[_PATHS[path_id]] = level
    result["requirements"] = requirements
    return result


def _current_casters(obs, gamedata_db):
    """Return living own laboratory casters with current effective paths."""
    from dominions.agent.booster_pipeline import effective_magic_paths

    labs = {p.get("province_id") for p in obs.provinces
            if p.get("owner") == obs.nation_id and p.get("has_lab") is True
            and not p.get("under_siege")}
    result = []
    for unit in obs.units:
        if (unit.get("nation") != obs.nation_id or not unit.get("is_commander")
                or unit.get("is_mount") or unit.get("current_hp", 0) <= 0
                or unit.get("province") not in labs):
            continue
        inventory = unit.get("combat_inventory") or {}
        if inventory.get("known") is not True or inventory.get("turn") != obs.turn:
            continue
        innate = inventory.get("stored_magic_paths")
        effective = effective_magic_paths(gamedata_db, inventory, innate or {})
        if effective is None:
            continue
        from dominions.agent.research_equipment import _equipped_fixed_bonus, _fixed_bonus
        equipped_bonus, sources = _equipped_fixed_bonus(gamedata_db, inventory)
        innate_bonus = _fixed_bonus(gamedata_db, unit.get("type_id"))
        if equipped_bonus is None or innate_bonus is None:
            continue
        result.append({"id": int(unit["instance_id"]), "type_id": unit.get("type_id"),
                       "province": unit.get("province"), "paths": effective["paths"],
                       "inventory": inventory, "forge_bonus": int(innate_bonus + equipped_bonus),
                       "forge_sources": sources})
    return result


def plan_current_booster_chain(obs, *, gamedata_db, target_spell_id=None,
                               milestone=None, item_ids=None, recipient_id=None,
                               allowed_caster_ids=None):
    """Plan the next native forge/equip stage from one current Observation.

    All caster, equipment, research, lab, treasury and gem inputs are required
    to be current and known.  The returned plan is still staged: callers emit
    ``native_orders(plan)`` and re-observe before advancing.  No empowerment or
    inferred path is inserted.  ``milestone`` accepts names from the installed
    catalog; spell and native effect rows remain authoritative.
    """
    import os
    if obs is None or not isinstance(gamedata_db, (str, bytes, os.PathLike)):
        return {"status": "blocked", "stages": [], "blockers": ["current observation/database unavailable"]}
    if milestone is not None:
        entry = _milestone_catalog().get(str(milestone).lower())
        if entry is None:
            return {"status": "blocked", "stages": [], "blockers": ["unknown booster milestone"]}
        target_spell_id = entry["spell_id"] if target_spell_id is None else target_spell_id
        if item_ids is None:
            item_ids = entry["item_ids"]
    if target_spell_id is None:
        return {"status": "blocked", "stages": [], "blockers": ["target spell is required"]}
    spell = _spell_rule(gamedata_db, target_spell_id)
    if spell is None or not spell["requirements"]:
        return {"status": "blocked", "stages": [], "blockers": ["target spell unavailable in current gamedata"]}
    levels = (obs.nation_state or {}).get("research_levels") or {}
    if levels.get("turn") != obs.turn:
        return {"status": "blocked", "stages": [], "blockers": ["current research evidence unavailable"]}
    school_levels = levels.get("levels") or {}
    if int(school_levels.get(int(spell["school"]), school_levels.get(str(spell["school"]), -1))) < int(spell["researchlevel"]):
        return {"status": "blocked", "stages": [], "blockers": [
            f"research unavailable for {spell['name']} (school {spell['school']} {spell['researchlevel']})"]}
    casters = _current_casters(obs, gamedata_db)
    if allowed_caster_ids is not None:
        allowed = {int(i) for i in allowed_caster_ids}
        casters = [caster for caster in casters if caster["id"] in allowed]
    if not casters:
        return {"status": "blocked", "stages": [], "blockers": ["no living own current laboratory caster"]}
    eligible_recipients = [c for c in casters if recipient_id is None or c["id"] == recipient_id]
    if not eligible_recipients:
        return {"status": "blocked", "stages": [], "blockers": ["recipient caster evidence unavailable"]}
    requirements = spell["requirements"]
    ready = [c for c in eligible_recipients
             if all(c["paths"].get(path, 0) >= level for path, level in requirements.items())]
    if ready:
        return {"status": "ready", "stages": [], "recipient_id": ready[0]["id"],
                "target_spell_id": int(target_spell_id), "paths": dict(ready[0]["paths"]),
                "basis": "current native spell requirements and observed effective caster paths"}
    recipient = min(eligible_recipients,
                    key=lambda c: (sum(max(0, requirements.get(path, 0) - c["paths"].get(path, 0))
                                      for path in requirements), c["id"]))
    treasury = (obs.nation_state or {}).get("item_treasury") or {}
    if treasury.get("turn") != obs.turn or not isinstance(treasury.get("items"), list):
        return {"status": "blocked", "stages": [], "blockers": ["current item treasury unavailable"]}
    stock = (obs.nation_state or {}).get("gem_stock_by_path") or {}
    # Use native item rules for the recipient's real type/slots, then replace
    # each forge cost with the selected current caster's verified quote.
    from dominions.formats.generic_forge_quote import quote
    items = []
    costs_by_item_caster = {}
    for raw_id in item_ids or ():
        try:
            rule = native_item_rules(gamedata_db, [int(raw_id)], nation=obs.nation_id,
                                     research_levels=levels.get("levels") or {},
                                     caster_paths=recipient["paths"], gem_stock=stock,
                                     recipient_type_id=recipient.get("type_id"),
                                     equipped=(recipient.get("inventory") or {}).get("items_by_slot"),
                                     forge_bonus=0)[0]
            if not rule.get("standard") or not rule.get("native_slots"):
                continue
            if int(raw_id) in treasury["items"]:
                rule["owned"] = True
            costs_by_item_caster[int(raw_id)] = {}
            for caster in casters:
                payment = quote(rule, research_levels=levels.get("levels") or {},
                                caster_paths=caster["paths"], gem_stock=stock,
                                forge_bonus=caster["forge_bonus"])
                if payment.get("eligible"):
                    costs_by_item_caster[int(raw_id)][caster["id"]] = payment["costs_by_path"]
            items.append(rule)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    if not items:
        return {"status": "blocked", "stages": [], "target_spell_id": int(target_spell_id),
                "blockers": ["no current database-supported compatible booster item"]}
    result = plan_booster_chain(
        recipient["paths"], requirements, items, casters=casters,
        construction=levels.get("levels", {}).get(3, levels.get("levels", {}).get("3", -1)),
        gem_stock=stock, owned_items=treasury["items"],
        equipped_items=(recipient.get("inventory") or {}).get("items_by_slot", {}).values(),
        recipient_id=recipient["id"],
        forge_bonus_by_caster={c["id"]: c["forge_bonus"] for c in casters},
        forge_costs_by_item_caster=costs_by_item_caster)
    result.update({"target_spell_id": int(target_spell_id), "recipient_id": recipient["id"],
                   "spell": {k: spell[k] for k in ("id", "name", "school", "researchlevel", "requirements")},
                   "basis": "current Observation, installed spell/BaseI rows, current path-specific gems, and observed caster forge modifiers"})
    if result.get("status") == "blocked":
        result["blockers"] = list(result.get("blockers") or []) + [
            "no single current own caster satisfies all target paths after available booster items"]
    return result


def booster_portfolio(obs, orders, *, gamedata_db, requests=None):
    """Select immediately executable booster investments from current orders.

    ``requests`` is a caller-owned list of priced objectives.  Each request
    contains ``target_spell_id`` or ``milestone``, ``item_ids`` (optional),
    and a positive ``gross_value``.  ``net_gain`` remains a compatibility name
    for callers whose value has not yet deducted booster acquisition.  A
    request may also specify ``recipient_id``.
    The function replaces only a current research order (map order code 4),
    emits one forge/equip or native S1→S2 empowerment stage, and returns later stages after a new
    observation.  It never treats a just-forged item as treasury stock.
    """
    from collections import Counter
    from copy import deepcopy
    from pathlib import Path

    result = {"investments": [], "blockers": [], "basis": {
        "selection": "gross objective value less one-time current acquisition cost",
        "shared_ledger": True,
        "future_forge_outputs_reserved": False,
    }}
    if obs is None or not isinstance(orders, (list, tuple)):
        result["blockers"].append("current observation/orders unavailable")
        return result
    requests = list(requests or ())
    if not requests:
        result["blockers"].append("no priced booster objectives")
        return result
    state = obs.nation_state or {}
    treasury = state.get("item_treasury") or {}
    research = state.get("research_levels") or {}
    if treasury.get("turn") != obs.turn or not isinstance(treasury.get("items"), list):
        result["blockers"].append("current item treasury unavailable")
        return result
    if research.get("turn") != obs.turn:
        result["blockers"].append("current research evidence unavailable")
        return result
    stock = dict(state.get("gem_stock_by_path") or {})
    reserved_items = Counter(treasury.get("items") or [])
    reserved_gems = Counter()
    remaining_orders = list(orders)
    research_orders = {}
    duplicate_research = set()
    for order in remaining_orders:
        iid = order.commander_iid
        if iid is None:
            continue
        if order.method == "set_map_order" and order.args.get("order_code") == 4:
            if iid in research_orders:
                duplicate_research.add(iid)
            research_orders[iid] = order
        elif order.method in {"equip_commander_item", "equip_research_item"}:
            item = order.args.get("item_id")
            if item is not None:
                reserved_items[int(item)] -= 1
        elif order.method == "forge_item":
            costs = order.args.get("costs_by_path")
            if not isinstance(costs, dict):
                result["blockers"].append(
                    f"existing forge order for commander {iid} has no current quote")
            else:
                for path, amount in costs.items():
                    try:
                        reserved_gems[str(path)] += int(amount)
                    except (TypeError, ValueError):
                        result["blockers"].append(
                            f"existing forge order for commander {iid} has malformed quote")
    if duplicate_research:
        result["blockers"].append(
            f"duplicate current research orders: {sorted(duplicate_research)}")
    for path, amount in reserved_gems.items():
        stock[path] = stock.get(path, 0) - amount
    if any(amount < 0 for amount in stock.values()):
        result["blockers"].append("existing forge orders exceed current gem stock")
        return result
    result["diagnostics"] = {
        "turn": obs.turn,
        "research_order_ids": sorted(research_orders),
        "reserved_gems_by_path": dict(reserved_gems),
        "available_gems_by_path": dict(stock),
        "reserved_treasury_items": {str(k): int(v) for k, v in reserved_items.items()
                                     if v > 0},
    }
    working = deepcopy(obs)
    available_treasury = []
    for item in treasury["items"]:
        if reserved_items[item] > 0:
            available_treasury.append(item)
    working.nation_state = dict(state, gem_stock_by_path=dict(stock),
                                 item_treasury={"turn": obs.turn,
                                                "items": available_treasury})
    used_casters = set()
    empowerment_reserved = any(o.method == "set_map_order" and o.args.get("order_code") == 5
                               for o in orders)
    from dominions.agent.gem_investment import current_path_price
    from omegaconf import OmegaConf
    policy = OmegaConf.to_container(OmegaConf.load(
        Path(__file__).resolve().parents[1] / "configs/ritual_investments.yaml"), resolve=True)
    baseline_gem_gold = float(policy["earth_gem_gold"])
    booster_policy = OmegaConf.to_container(OmegaConf.load(
        Path(__file__).resolve().parents[1] / "configs/booster_pipeline.yaml"), resolve=True)
    research_gold = float(booster_policy["earth_boots"]["research_gold"])
    current_casters = _current_casters(obs, gamedata_db)
    caster_paths = {row["id"]: row["paths"] for row in current_casters}
    units_by_id = {int(unit["instance_id"]): unit for unit in obs.units
                   if unit.get("instance_id") is not None}

    def current_research_points(caster_id, paths):
        unit = units_by_id.get(int(caster_id), {})
        inventory = unit.get("combat_inventory") or {}
        items = (inventory.get("items_by_slot") or {}).values()
        # Match the magic lane's observed innate bonus and the native-verified
        # Owl Quill bonus used by mage support. Unknown item bonuses stay out.
        innate_bonus = unit.get("research_bonus") or 0
        equipment_bonus = 6 if 322 in items else 0
        return max(1, 5 + 2 * sum(
            int(level) for path, level in paths.items() if path != "H"
        ) + innate_bonus + equipment_bonus)

    def acquisition_cost(candidate):
        stage = candidate["stages"][0]
        if stage["kind"] not in {"forge", "empower"}:
            return 0.0, 0.0, 0.0
        gem_cost = sum(int(amount) * current_path_price(
            state, str(path), baseline_gem_gold, policy)
            for path, amount in (stage.get("gem_costs") or {}).items())
        payer = stage.get("forge_caster_id", stage.get("recipient_id"))
        paths = caster_paths.get(int(payer), {})
        opportunity = current_research_points(payer, paths) * research_gold
        if stage["kind"] == "empower":
            gem_cost += sum(int(amount) * current_path_price(
                state, str(path), baseline_gem_gold, policy)
                for path, amount in stage.get("downstream_costs", {}).items())
            opportunity *= 1 + stage.get("future_mage_orders", 0)
        return gem_cost + opportunity, gem_cost, opportunity

    def plan_candidate(working, **kwargs):
        ordinary = plan_current_booster_chain(working, **kwargs)
        if ordinary.get("status") in {"planned", "ready"} or empowerment_reserved:
            return ordinary
        from dominions.agent.empowerment_bootstrap import plan
        bootstrap = plan(working, **kwargs)
        return bootstrap if bootstrap.get("status") == "planned" else ordinary

    def request_gross_value(request):
        try:
            return float(request.get(
                "gross_value", request.get("net_gain", request.get("value", 0))) or 0)
        except (TypeError, ValueError):
            return 0.0

    # Rank on value after the immediately executable acquisition, rather than
    # allowing equal-benefit expensive forges to win by request order.
    indexed = []
    for index, request in enumerate(requests):
        gross = request_gross_value(request)
        preview = plan_candidate(
            working, gamedata_db=gamedata_db,
            target_spell_id=request.get("target_spell_id"), milestone=request.get("milestone"),
            item_ids=request.get("item_ids"), recipient_id=request.get("recipient_id"),
            allowed_caster_ids=set(research_orders))
        cost = (
            acquisition_cost(preview)
            if preview.get("status") == "planned" and preview.get("stages")
            else (float("inf"), 0.0, 0.0)
        )
        indexed.append((index, request, gross - cost[0]))
    indexed.sort(key=lambda row: (-row[2], row[0]))
    for _, request, _ in indexed:
        gain = request_gross_value(request)
        if gain <= 0:
            result["blockers"].append("booster objective has no positive priced benefit")
            continue
        available_researchers = set(research_orders) - used_casters
        if request.get("recipient_id") is not None:
            # The recipient is fixed separately; every other uncommitted
            # research mage remains eligible to perform its forge.
            if int(request["recipient_id"]) not in available_researchers:
                available_researchers = set()
        if not available_researchers:
            result["blockers"].append("no uncommitted current research mage for booster objective")
            continue
        candidate = plan_candidate(
            working, gamedata_db=gamedata_db,
            target_spell_id=request.get("target_spell_id"),
            milestone=request.get("milestone"),
            item_ids=request.get("item_ids"),
            recipient_id=request.get("recipient_id"),
            allowed_caster_ids=available_researchers)
        if candidate.get("status") != "planned" or not candidate.get("stages"):
            result["blockers"].extend(candidate.get("blockers") or [
                f"objective {request.get('milestone', request.get('target_spell_id'))} is not immediately executable"])
            continue
        stage = candidate["stages"][0]
        recipient = int(candidate["recipient_id"])
        forger = (int(stage.get("forge_caster_id", recipient))
                  if stage["kind"] == "forge" else recipient)
        if recipient in used_casters or forger in used_casters:
            result["blockers"].append("booster recipient/forger already reserved in this portfolio")
            continue
        item_id = int(stage["item_id"]) if stage.get("item_id") is not None else None
        costs = {str(path): int(amount) for path, amount in (stage.get("gem_costs") or {}).items()}
        acquisition, gem_acquisition, research_opportunity = acquisition_cost(candidate)
        net_gain = gain - acquisition
        if net_gain <= 0:
            result["blockers"].append("booster acquisition cost exceeds priced objective benefit")
            continue
        if any(stock.get(path, 0) < amount for path, amount in costs.items()):
            result["blockers"].append(f"insufficient remaining path-specific gems for item {item_id}")
            continue
        # A forge is performed by the selected forger; the recipient's
        # research order remains intact when those are different commanders.
        replacement_iid = forger if stage["kind"] == "forge" else recipient
        prior = research_orders.get(replacement_iid)
        if prior is None:
            result["blockers"].append(
                f"investment commander {replacement_iid} has no current research order to replace")
            continue
        # Only the observed treasury may be assigned now. A forge result stays
        # in the output treasury and cannot be equipped in this same portfolio.
        if stage["kind"] == "equip":
            if reserved_items[item_id] <= 0:
                result["blockers"].append(f"treasury item {item_id} already reserved")
                continue
            reserved_items[item_id] -= 1
        for path, amount in costs.items():
            stock[path] -= amount
        used_casters.update({recipient, forger})
        remaining_orders = [order for order in remaining_orders if order is not prior]
        working.nation_state = dict(working.nation_state,
                                    gem_stock_by_path=dict(stock),
                                    item_treasury={"turn": obs.turn,
                                                   "items": [item for item in working.nation_state["item_treasury"]["items"]
                                                             if reserved_items[item] > 0]})
        args = ({"order_code": 5, "arg": 4} if stage["kind"] == "empower" else dict(stage.get("kind") == "forge" and {
            "item_id": item_id,
        } or {"item_id": item_id, "slot": stage.get("slot")}))
        if stage["kind"] == "empower":
            empowerment_reserved = True
        order = __import__("dominions.agent.types", fromlist=["ProposedOrder"]).ProposedOrder(
            "set_map_order" if stage["kind"] == "empower" else
            "forge_item" if stage["kind"] == "forge" else "equip_commander_item",
            forger if stage["kind"] == "forge" else recipient, args)
        result["investments"].append({
            "replaces": prior, "order": order, "net_gain": net_gain,
            "basis": {"stage": stage["kind"], "item_id": item_id,
                      "gross_value": gain, "acquisition_cost_gold": acquisition,
                      "gem_acquisition_cost_gold": gem_acquisition,
                      "forger_research_opportunity_cost": research_opportunity,
                      "recipient_iid": recipient, "forge_caster_id": forger,
                      "costs_by_path": costs, "reserved_casters": sorted(used_casters),
                      "treasury_observed_turn": obs.turn,
                      "target_spell_id": candidate.get("target_spell_id"),
                      "selection": "gross objective less exact native quote and one turn of current forger research",
                      "future_equip_blocked": stage["kind"] in {"forge", "empower"},
                      "downstream_costs_by_path": stage.get("downstream_costs", {}),
                      "future_mage_orders": stage.get("future_mage_orders", 0)}})
        research_orders.pop(replacement_iid, None)
    result["remaining_gem_stock"] = dict(stock)
    result["reserved_treasury"] = {str(k): int(v) for k, v in reserved_items.items() if v > 0}
    result["diagnostics"].update({
        "used_casters": sorted(used_casters),
        "investments": len(result["investments"]),
        "blocker_count": len(result["blockers"]),
    })
    return result


# Descriptive alias for callers that name all investment selectors portfolios.
portfolio = booster_portfolio


def native_orders(result):
    """Emit only the next stage; future forged items must first be observed."""
    from dominions.agent.types import ProposedOrder

    stages = result.get("stages") or []
    if not stages:
        return []
    stage = stages[0]
    if stage["kind"] == "forge":
        args = {"item_id": stage["item_id"]}
        # Native boundary recomputes a snapshot-bound paid quote. Planner
        # estimates remain in the investment basis, never partial quote args.
        return [
            ProposedOrder("forge_item", stage["forge_caster_id"], args)
        ]
    if stage["kind"] == "equip" and type(stage.get("slot")) is int:
        return [
            ProposedOrder(
                "equip_commander_item",
                stage["recipient_id"],
                {"item_id": stage["item_id"], "slot": stage["slot"]},
            )
        ]
    return []
