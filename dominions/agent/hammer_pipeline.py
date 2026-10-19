"""Native-gated Dwarven Hammer acquisition and delivery."""
from pathlib import Path

from dominions.agent.gem_investment import current_path_price
from dominions.agent.research_equipment import _fixed_bonus, _unit_type_name, recipes
from dominions.agent.types import ProposedOrder
from dominions.formats.equipment_slots import slots
from dominions.formats.generic_forge_quote import item_rule, quote

DWARVEN_HAMMER = 29
_PATHS = "fire air water earth astral death nature glamour blood".split()


def _levels(state):
    r = state.get("research_levels") or {}
    return r, {int(k): v for k, v in (r.get("levels") or {}).items() if str(k).isdigit()}


def _unit(obs, iid):
    return next((u for u in (obs.units or []) if u.get("instance_id") == iid), None)


def _lab_ids(obs):
    return {p.get("province_id") for p in (obs.provinces or [])
            if p.get("owner") == obs.nation_id and p.get("has_lab") is True
            and not p.get("under_siege")}


def _smith_orders(obs, orders, db, *, minimum_earth=3):
    labs = _lab_ids(obs)
    out = []
    for order in orders:
        if order.method != "set_map_order" or order.args.get("order_code") != 4:
            continue
        unit = _unit(obs, order.commander_iid)
        if not unit or unit.get("nation") != obs.nation_id or unit.get("province") not in labs:
            continue
        inv = unit.get("combat_inventory") or {}
        paths = inv.get("stored_magic_paths") or {}
        # The native writer currently accepts stored paths only; effective
        # paths supplied by boots are not silently treated as forge ability.
        if (inv.get("known") is not True or inv.get("turn") != obs.turn
                or not isinstance(paths, dict) or int(paths.get("E", 0)) < minimum_earth
                or _unit_type_name(db, unit).casefold() != "master smith"):
            continue
        worn = inv.get("items_by_slot") or {}
        if any(int(v) == DWARVEN_HAMMER for v in worn.values()):
            continue
        out.append((order, unit, inv))
    return out


def _hammer_rule(db, nation):
    rule = item_rule(db, DWARVEN_HAMMER, nation=nation)
    if not rule["standard"] or rule["paths"] != {"E": 3} or rule["construction"] != 3:
        return None
    return rule


_PRICE_CONFIG_CACHE: dict[tuple, dict] = {}


def _price_config():
    """The ritual investment prices, re-parsed only when the file changes.

    Each call still gets its own container, since callers are free to write into
    it; the parse it replaces was 1.4% of all harness worker stack samples
    (v12-round38), and the copy costs a hundredth of it.
    """
    import copy

    from omegaconf import OmegaConf
    path = Path(__file__).resolve().parents[1] / "configs/ritual_investments.yaml"
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    loaded = _PRICE_CONFIG_CACHE.get(key)
    if loaded is None:
        _PRICE_CONFIG_CACHE.clear()
        loaded = _PRICE_CONFIG_CACHE[key] = OmegaConf.to_container(
            OmegaConf.load(path), resolve=True)
    return copy.deepcopy(loaded)


def _can_equip(db, item, unit, worn):
    try:
        return bool(slots(db, item, unit['type_id'], worn))
    except ValueError:
        return False  # Conditional equipment needs separate current eligibility.


def _future_value(obs, db, levels, stock, caster_paths, recipient_orders,
                  productive_turns, hammer_payment, *, gem_gold, innate_bonus,
                  bonus_levels=2, pending_orders=()):
    """Price the future forging a forge bonus would cheapen.

    ``bonus_levels`` is the forge-bonus magnitude being priced: the Dwarven
    Hammer's two levels by default, or whatever a global enchantment supplies
    when the global selector reuses this quote machinery.
    """
    existing_capacity = productive_turns * sum(
        29 in ((u.get('combat_inventory') or {}).get('items_by_slot') or {}).values()
        for u in obs.units if u.get('nation') == obs.nation_id
        and (u.get('combat_inventory') or {}).get('known') is True
        and (u.get('combat_inventory') or {}).get('turn') == obs.turn
        and u.get('current_hp', 0) > 0)
    post = dict(stock)
    for path, amount in hammer_payment.items():
        post[path] = post.get(path, 0) - amount
    if any(value < 0 for value in post.values()):
        return None
    prices = {path: current_path_price(obs.nation_state or {}, path, gem_gold, _price_config())
              for path in _PATHS}
    best = None
    for recipe in recipes(db):
        rule = recipe.get("rule") or item_rule(db, recipe["item_id"], nation=obs.nation_id)
        if not rule.get("standard"):
            continue
        recipients = []
        for order in recipient_orders:
            unit = _unit(obs, order.commander_iid)
            inv = (unit or {}).get('combat_inventory') or {}
            worn = inv.get('items_by_slot') or {}
            if (unit and unit.get('nation') == obs.nation_id
                    and unit.get('current_hp', 0) > 0 and unit.get('province') in _lab_ids(obs)
                    and inv.get('known') is True and inv.get('turn') == obs.turn
                    and recipe['item_id'] not in worn.values()
                    and _can_equip(db, recipe['item_id'], unit, worn)):
                recipients.append(unit['instance_id'])
        treasury_count = (obs.nation_state.get('item_treasury') or {}).get('items', []).count(recipe['item_id'])
        pending_count = sum(order.method == 'forge_item'
                            and order.args.get('item_id') == recipe['item_id']
                            for order in pending_orders)
        recipient_slots = max(0, len(recipients) - treasury_count - existing_capacity - pending_count)
        base = quote(rule, research_levels=levels, caster_paths=caster_paths,
                     gem_stock=post, forge_bonus=innate_bonus)
        reduced = quote(rule, research_levels=levels, caster_paths=caster_paths,
                        gem_stock=post, forge_bonus=innate_bonus + bonus_levels)
        if not base["eligible"] or not reduced["eligible"]:
            continue
        per_forge = sum((base["costs_by_path"].get(path, 0)
                         - reduced["costs_by_path"].get(path, 0)) * prices[path]
                        for path in base["costs_by_path"])
        if per_forge <= 0:
            continue
        remaining = dict(post)
        count = 0
        # Each observed recipient contributes one uncovered forge slot.  The
        # horizon limits how many turns those slots can be filled, but cannot
        # multiply a single current slot into a fabricated queue.
        max_forges = min(recipient_slots, productive_turns)
        while count < max_forges and all(remaining.get(path, 0) >= amount
                                         for path, amount in base["costs_by_path"].items()):
            for path, amount in base["costs_by_path"].items():
                remaining[path] -= amount
            count += 1
        if count:
            candidate = (count * per_forge, count, prices, rule, recipient_slots)
            if best is None or candidate[0] > best[0]:
                best = candidate
    return best


def choice(obs, orders, *, gamedata_db, productive_turns=10, research_gold=8.0,
           gem_gold=40, allow_forge=True):
    if (obs is None or obs.nation_id != 60 or gamedata_db is None
            or not isinstance(productive_turns, int) or productive_turns <= 0):
        return None
    state = obs.nation_state or {}
    research, levels = _levels(state)
    if research.get("turn") != obs.turn:
        return None
    treasury = state.get("item_treasury") or {}
    if treasury.get("turn") != obs.turn or not isinstance(treasury.get("items"), list):
        return None
    rule = _hammer_rule(gamedata_db, obs.nation_id)
    if rule is None:
        return None
    smiths = _smith_orders(obs, orders, gamedata_db)
    if DWARVEN_HAMMER in treasury["items"]:
        for prior, unit, inv in _smith_orders(obs, orders, gamedata_db, minimum_earth=2):
            try:
                free = slots(gamedata_db, DWARVEN_HAMMER, unit["type_id"],
                             inv.get("items_by_slot") or {})
            except (ValueError, KeyError, TypeError):
                free = []
            if free:
                return {"replaces": prior,
                        "order": ProposedOrder("equip_commander_item", prior.commander_iid,
                                                {"item_id": DWARVEN_HAMMER, "slot": free[0]}),
                        "net_gain": 0.0,
                        "basis": {"stage": "equip", "item_id": DWARVEN_HAMMER,
                                  "slot_candidates": free}}
        return None
    if not allow_forge:
        return None
    stock = state.get("gem_stock_by_path") or {}
    candidates = []
    for prior, unit, inv in smiths:
        paths = inv.get("stored_magic_paths") or {}
        bonus = _fixed_bonus(gamedata_db, unit.get("type_id"))
        if bonus is None:
            continue
        payment = quote(rule, research_levels=levels, caster_paths=paths,
                        gem_stock=stock, forge_bonus=bonus)
        if not payment["eligible"]:
            continue
        future = _future_value(obs, gamedata_db, levels, stock, paths,
                               [o for o in orders if o.method == 'set_map_order'
                                and o.args.get('order_code') == 4 and o != prior], productive_turns,
                               payment["costs_by_path"], gem_gold=gem_gold, innate_bonus=bonus, pending_orders=orders)
        if future is None:
            continue
        savings, count, prices, recipe_rule, recipient_slots = future
        points = 5 + 2 * sum(value for path, value in paths.items() if path != "H")
        opportunity = points * research_gold
        cost_gold = sum(amount * prices[path]
                        for path, amount in payment["costs_by_path"].items())
        net = savings - cost_gold - opportunity
        if net > 0:
            candidates.append((net, prior.commander_iid, prior, payment, savings,
                               count, prices, opportunity, recipe_rule, recipient_slots))
    if not candidates:
        return None
    net, _iid, prior, payment, savings, count, prices, opportunity, recipe_rule, recipient_slots = max(candidates)
    return {"replaces": prior,
            "order": ProposedOrder("forge_item", prior.commander_iid,
                                    {"item_id": DWARVEN_HAMMER}),
            "net_gain": net,
            "basis": {"stage": "forge", "costs_by_path": payment["costs_by_path"],
                      "future_forge_savings": savings, "future_forges": count,
                      "gem_prices_by_path": prices,
                      "research_opportunity_cost": opportunity,
                      "recipient_slots": recipient_slots,
                      "recipe_rule": recipe_rule}}
