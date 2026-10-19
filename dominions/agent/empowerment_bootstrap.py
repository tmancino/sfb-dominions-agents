"""Open MA Ulm's missing Astral path, and decide WHICH caster gets it.

MA Ulm's mages are Master Smiths: F1/E2 with a 20% chance of one extra level in
Fire/Air/Earth/Astral, so the ordinary Smith has NO Astral at all. Iron Angel
needs S2 and Golem needs S3, and the rulebook is explicit that a path-boosting
item "only work[s] if the user's skill in that path is at least 1" -- so no
Starshine Skullcap or Coin of Meteoritic Iron can open the path either. Only
empowerment can, and its first level in a path costs 50 pearls (later levels
15 x the target level). All three steps are natively hosted; see
`formats/empowerment.py` and experiments/2026-09-15-astral-access/.

EQUIPMENT FIRST, EMPOWERMENT FOR THE REMAINDER. A booster is far cheaper per
level than the empowerment curve -- the Coin of Meteoritic Iron carries S2 to
S3 for 9 astral gems where empowerment charges 45 -- so the ordinary booster
chain is always tried before this planner runs at all, and when it does run it
buys the FEWEST levels from which that chain can finish, priced stop by stop
(`priced_stop_levels` records the comparison). What equipment cannot do is
OPEN the path: every installed item that grants Astral is itself forged at
Astral 2 or more, except the Robe of the Magi at Air 5 / Blood 5, which MA Ulm
cannot hold either (`booster_forge_floor`). Between that and the skill-1 rule
above, levels 1 and 2 have no equipment route at any price, and only a looted
booster already in the treasury -- which costs no gems and is preferred
automatically -- can skip them.

Who to empower is a real comparison, not a fixed default: the pretender or an
already-owned foreign mage may sit at S1 or S2 and reach the same level far
cheaper than a bare Smith. Candidates are read LIVE from the observation --
never from an assumed pretender design -- and ranked by the Astral level each
could reach with the pearls actually in the pool. Only a bare Master Smith has
a native empowerment witness today, so a cheaper candidate we cannot yet order
is reported in ``superior_unsupported`` instead of being silently ignored.
"""

from copy import deepcopy

#: The bootstrap buys Astral up to Iron Angel's requirement; the booster chain
#: carries a caster with a path from there (Coin of Meteoritic Iron -> S3).
BOOTSTRAP_TARGET = 2
#: Only this recipe has a native empowerment witness.
SUPPORTED_CASTER_TYPE = 325


def ladder_cost(current_level, target_level):
    """Pearls to empower one caster from `current_level` up to `target_level`."""
    from dominions.formats.empowerment import empowerment_cost

    return sum(empowerment_cost(level) for level in range(int(current_level), int(target_level)))


def reachable_level(current_level, pearls):
    """Highest Astral level this caster could be empowered to with `pearls`."""
    from dominions.formats.empowerment import MAX_VERIFIED_LEVEL

    level, spent = int(current_level), 0
    while level < MAX_VERIFIED_LEVEL:
        step = ladder_cost(level, level + 1)
        if spent + step > int(pearls):
            break
        spent += step
        level += 1
    return level


def booster_forge_floor(gamedata_db, path="S"):
    """Lowest own level in `path` that can forge an item granting `path`.

    This is why equipment cannot be the FIRST choice for a path a nation does
    not have. Ranking the installed BaseI rows for Astral: every item that
    grants Astral needs Astral 2 or more to forge, except the Robe of the Magi,
    which needs Air 5 and Blood 5 -- paths MA Ulm's Master Smith cannot hold at
    all. So a booster can shorten the TOP of the ladder and can never open it.

    Returns ``{"level": int|None, "item_id": int, "name": str,
    "requirements": {...}}`` for the cheapest entry point, or ``None`` when no
    installed item grants the path.
    """
    import sqlite3
    from pathlib import Path

    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT id,name,mainpath,mainlevel,secondarypath,secondarylevel "
            'FROM BaseI WHERE "%s" NOT IN (\'\',\'0\')' % path).fetchall()
    best = None
    for row in rows:
        requirements = {}
        for raw_path, raw_level in ((row["mainpath"], row["mainlevel"]),
                                    (row["secondarypath"], row["secondarylevel"])):
            if raw_path and str(raw_level).strip().isdigit():
                requirements[str(raw_path)] = int(raw_level)
        entry = {"level": requirements.get(path), "item_id": int(row["id"]),
                 "name": str(row["name"]), "requirements": requirements}
        rank = (entry["level"] is None, entry["level"] or 0)
        if best is None or rank < (best["level"] is None, best["level"] or 0):
            best = entry
    return best


def _fixed_astral(gamedata_db, type_ids):
    """Fixed BaseU Astral level per unit type; random paths are a chance, not a level."""
    import sqlite3
    from pathlib import Path

    wanted = {int(t) for t in type_ids}
    if not wanted:
        return {}
    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT id,name,S FROM BaseU WHERE id IN (%s)" % ",".join("?" * len(wanted)),
            [str(t) for t in sorted(wanted)]).fetchall()
    out = {}
    for row in rows:
        raw = str(row["S"] or "").strip()
        out[int(row["id"])] = (str(row["name"]), int(raw) if raw.isdigit() else 0)
    return out


def astral_candidates(obs, gamedata_db, *, target_level=BOOTSTRAP_TARGET,
                      allowed_caster_ids=None, recipient_id=None,
                      province_commanders=None):
    """Rank every observed way to own a caster with Astral, cheapest access first.

    Living casters (the pretender and any captured foreign mage included) are
    read from the current observation, so an evolving pretender design is never
    assumed. Recruit offers come from the current per-province commander menu
    and are reported only: recruitment belongs to its own lane, and the orders
    writer refuses province recruits today.
    """
    from dominions.agent.booster_chain import _current_casters

    stock = dict((obs.nation_state or {}).get("gem_stock_by_path") or {})
    pearls = int(stock.get("astral", 0) or 0)
    allowed = None if allowed_caster_ids is None else {int(i) for i in allowed_caster_ids}
    candidates = []
    for caster in _current_casters(obs, gamedata_db):
        innate = int((caster["inventory"].get("stored_magic_paths") or {}).get("S", 0) or 0)
        refusal = None
        if caster["type_id"] != SUPPORTED_CASTER_TYPE:
            refusal = "native empowerment recipe covers only a Master Smith"
        elif caster["inventory"].get("items_by_slot"):
            refusal = "native empowerment recipe requires a bare caster"
        elif allowed is not None and caster["id"] not in allowed:
            refusal = "caster holds no current research order to replace"
        elif recipient_id is not None and caster["id"] != int(recipient_id):
            refusal = "another recipient was requested"
        candidates.append({
            "kind": "living",
            "id": caster["id"],
            "type_id": caster["type_id"],
            "province": caster["province"],
            "innate_astral": innate,
            "effective_astral": int(caster["paths"].get("S", 0) or 0),
            "target_level": int(target_level),
            "pearl_cost": ladder_cost(innate, target_level) if innate < target_level else 0,
            "gold_cost": 0,
            "reachable_now": reachable_level(innate, pearls),
            "orderable": refusal is None and innate < int(target_level),
            "refusal": refusal,
        })
    offers = {}
    for province, menu in (province_commanders or {}).items():
        for entry in menu or ():
            try:
                unit_id, cost = int(entry[0]), int(entry[1])
            except (TypeError, ValueError, IndexError):
                continue
            if unit_id not in offers or cost < offers[unit_id][1]:
                offers[unit_id] = (int(province), cost)
    fixed = _fixed_astral(gamedata_db, offers)
    for unit_id, (province, cost) in sorted(offers.items()):
        name, innate = fixed.get(unit_id, (str(unit_id), 0))
        if innate < 1:
            continue  # a random path is a chance, never a level we may plan on
        candidates.append({
            "kind": "recruit",
            "id": None,
            "type_id": unit_id,
            "name": name,
            "province": province,
            "innate_astral": innate,
            "effective_astral": innate,
            "target_level": int(target_level),
            "pearl_cost": ladder_cost(innate, target_level) if innate < target_level else 0,
            "gold_cost": cost,
            "reachable_now": reachable_level(innate, pearls),
            "orderable": False,
            "refusal": "recruitment is the recruit lane's order, not an empowerment stage",
        })
    candidates.sort(key=lambda c: (-c["reachable_now"], c["pearl_cost"], c["gold_cost"],
                                   c["id"] if c["id"] is not None else 1 << 30))
    return {
        "turn": obs.turn,
        "astral_pearls": pearls,
        "candidates": candidates,
        "unavailable_sources": (
            [] if province_commanders is not None else
            ["current per-province independent commander offers were not supplied"]),
        "basis": "live observed caster paths and current recruit offers; "
                 "native empowerment prices (50 first level, 15 x target after)",
    }


def plan(
    obs,
    *,
    gamedata_db,
    target_spell_id=None,
    milestone=None,
    item_ids=None,
    recipient_id=None,
    allowed_caster_ids=None,
):
    """Buy the next Astral level for the best orderable caster, if it is funded.

    The whole ladder (one empowerment per turn), every downstream forge and the
    milestone ritual itself must be affordable before the first pearl is spent.
    Only the first stage is emitted; the caller re-observes and replans.
    """
    from dominions.agent.booster_chain import (
        _PATH_NAMES,
        _PATHS,
        _current_casters,
        _milestone_catalog,
        _spell_rule,
        plan_current_booster_chain,
    )

    blocked = {
        "status": "blocked",
        "stages": [],
        "blockers": ["no funded native Astral bootstrap to a researched ritual"],
    }
    if obs.nation_id != 60:
        return blocked
    entry = _milestone_catalog().get(str(milestone), {})
    target_spell_id = target_spell_id or entry.get("spell_id")
    if not target_spell_id:
        return blocked
    item_ids = entry.get("item_ids", ()) if item_ids is None else item_ids
    spell = _spell_rule(gamedata_db, target_spell_id)
    if spell is None or spell["requirements"].get("S", 0) < BOOTSTRAP_TARGET:
        return blocked
    levels = (obs.nation_state or {}).get("research_levels") or {}
    school = int(spell["school"])
    if levels.get("turn") != obs.turn or int(
        (levels.get("levels") or {}).get(school, (levels.get("levels") or {}).get(str(school), -1))
    ) < int(spell["researchlevel"]):
        return blocked
    all_casters = _current_casters(obs, gamedata_db)
    # Bootstrap is reusable national capacity. Existing S2 capacity must be used
    # before another caster is purchased; parallel demand is not inferred.
    if any(c["paths"].get("S", 0) >= BOOTSTRAP_TARGET for c in all_casters):
        return blocked
    stock = dict((obs.nation_state or {}).get("gem_stock_by_path") or {})
    ritual_path = _PATH_NAMES[_PATHS[int(spell["path1"])]]
    ritual_cost = int(spell["gemcost"])

    ranking = astral_candidates(
        obs, gamedata_db, target_level=BOOTSTRAP_TARGET,
        allowed_caster_ids=allowed_caster_ids, recipient_id=recipient_id,
        province_commanders=(obs.nation_state or {}).get("province_commanders"))
    orderable = [c for c in ranking["candidates"] if c["orderable"]]
    if not orderable:
        floor = booster_forge_floor(gamedata_db, "S")
        return dict(blocked, candidates=ranking, blockers=[
            "no orderable Astral empowerment candidate",
            f"equipment cannot substitute: the cheapest Astral booster "
            f"({(floor or {}).get('name')}) is forged at {(floor or {}).get('requirements')}"])
    best_cost = min(c["pearl_cost"] for c in orderable)
    # A cheaper caster we cannot order yet is a real finding, not a silent drop.
    superior = [c for c in ranking["candidates"]
                if not c["orderable"] and c["pearl_cost"] < best_cost]

    from dominions.formats.empowerment import MAX_VERIFIED_LEVEL

    candidates = []
    for caster in orderable:
        innate = caster["innate_astral"]
        # EQUIPMENT FIRST, EMPOWERMENT FOR THE REMAINDER. Boosters are far more
        # gem-efficient than the 50 / 15-x-level empowerment curve, so buy the
        # FEWEST levels that let the booster chain finish the job rather than a
        # fixed target. Every stop level is priced and the cheapest wins; the
        # zero-empowerment case never reaches here, because the ordinary chain
        # is tried before this planner is called at all.
        priced = []
        for stop in range(innate + 1, MAX_VERIFIED_LEVEL + 1):
            ladder = ladder_cost(innate, stop)
            reserved = {"astral": ladder}
            reserved[ritual_path] = reserved.get(ritual_path, 0) + ritual_cost
            if any(stock.get(path, 0) < cost for path, cost in reserved.items()):
                continue
            future = deepcopy(obs)
            future.nation_state = dict(
                future.nation_state,
                gem_stock_by_path={
                    path: count - reserved.get(path, 0) for path, count in stock.items()
                },
            )
            unit = next(u for u in future.units if u["instance_id"] == caster["id"])
            unit["combat_inventory"]["stored_magic_paths"]["S"] = stop
            continuation = plan_current_booster_chain(
                future,
                gamedata_db=gamedata_db,
                target_spell_id=target_spell_id,
                item_ids=item_ids,
                recipient_id=caster["id"],
                allowed_caster_ids=allowed_caster_ids,
            )
            if continuation.get("status") not in {"planned", "ready"}:
                continue
            forge_gems = sum(
                int(amount)
                for stage in continuation.get("stages", [])
                if stage["kind"] == "forge"
                for amount in (stage.get("gem_costs") or {}).values()
            )
            # Preferring a booster over more empowerment trusts the installed
            # BaseI path-bonus rows. That the ENGINE credits a worn booster has
            # no native witness yet (experiments/2026-09-15-astral-access/
            # booster_credit_probe.py records why), so say so rather than let a
            # cheaper number quietly carry an unproven assumption.
            needs_booster = any(stage["kind"] in {"forge", "equip"}
                                for stage in continuation.get("stages", []))
            priced.append({"stop_level": stop, "empowerment_gems": ladder,
                           "booster_gems": forge_gems, "total_gems": ladder + forge_gems,
                           "unverified_dependency": (
                               "engine credit for a worn path booster is unwitnessed"
                               if needs_booster else None),
                           "continuation": continuation, "reserved": reserved})
        if not priced:
            continue
        chosen = min(priced, key=lambda option: (option["total_gems"], option["stop_level"]))
        continuation, reserved = chosen["continuation"], chosen["reserved"]
        downstream = dict(reserved)
        # This stage pays only the NEXT level; the rest of the ladder is a
        # committed future cost, exactly like a downstream forge.
        step = ladder_cost(innate, innate + 1)
        downstream["astral"] -= step
        future_orders = 1  # milestone ritual's caster turn
        future_orders += chosen["stop_level"] - innate - 1  # later empowerments
        for stage in continuation.get("stages", []):
            if stage["kind"] == "forge":
                future_orders += 1
                for path, amount in stage.get("gem_costs", {}).items():
                    downstream[path] = downstream.get(path, 0) + amount
        candidates.append(
            {
                "status": "planned",
                "recipient_id": caster["id"],
                "target_spell_id": int(target_spell_id),
                "stop_level": chosen["stop_level"],
                "priced_stop_levels": [
                    {k: v for k, v in option.items() if k not in ("continuation", "reserved")}
                    for option in priced
                ],
                "stages": [
                    {
                        "kind": "empower",
                        "recipient_id": caster["id"],
                        "gem_costs": {"astral": step},
                        "downstream_costs": downstream,
                        "future_mage_orders": future_orders,
                        "from_level": innate,
                        "to_level": innate + 1,
                    }
                ],
                "continuation": continuation,
                "candidates": ranking,
                "superior_unsupported": superior,
                "basis": (
                    f"native Astral empowerment S{innate}->S{innate + 1} toward the cheapest "
                    f"funded stop S{chosen['stop_level']} "
                    f"({chosen['empowerment_gems']} empowerment + {chosen['booster_gems']} "
                    f"booster gems); boosters carry the rest"
                ),
            }
        )
    return (
        min(
            candidates,
            key=lambda c: (sum(c["stages"][0]["downstream_costs"].values()), c["recipient_id"]),
        )
        if candidates
        else dict(blocked, candidates=ranking, superior_unsupported=superior)
    )
