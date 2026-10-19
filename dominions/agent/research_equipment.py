"""Price research equipment against the current research duty and actual demand."""
from functools import lru_cache
from pathlib import Path

from dominions.agent.types import ProposedOrder
from dominions.formats.generic_forge_quote import effective_fixed_modifier, item_rule
from dominions.formats.generic_forge_quote import quote as forge_quote
from omegaconf import OmegaConf


@lru_cache(maxsize=4)
def recipes(gamedata_db=None):
    # Only static recipe definitions are cached. Active demand is recomputed.
    config = Path(__file__).resolve().parents[1] / 'configs/research_items.yaml'
    if gamedata_db is None:
        return OmegaConf.to_container(OmegaConf.load(config), resolve=True)['items']
    import sqlite3
    with sqlite3.connect(Path(gamedata_db)) as conn:
        conn.row_factory = sqlite3.Row
        # Every BaseI column is declared TEXT, so a bare ``researchbonus > 0``
        # compares strings, not numbers: SQLite gives the untyped literal the
        # column's TEXT affinity and asks whether '14' sorts after '0'.  It
        # agrees with arithmetic at this one threshold by luck of the digits --
        # at any other it does not ("> 9" returns nothing at all, dropping the
        # +14 Skull Mentor) -- and it admits any string that merely sorts after
        # '0' rather than any number that exceeds it.  Cast, so the filter that
        # feeds ``int(row['researchbonus'])`` below is the arithmetic it reads as.
        rows = conn.execute(
            "SELECT * FROM BaseI WHERE CAST(researchbonus AS INTEGER) > 0").fetchall()
    result = []
    for row in rows:
        rule = item_rule(gamedata_db, int(row['id']))
        if not rule['standard'] or len(rule['paths']) != 1:
            continue
        path, level = next(iter(rule['paths'].items()))
        result.append({'item_id': rule['item_id'], 'recipe': f"db_{rule['item_id']}",
                       'path': path, 'path_level': level,
                       'gem': {'F':'fire','A':'air','W':'water','E':'earth','S':'astral',
                               'D':'death','N':'nature','G':'glamour','B':'blood'}[path],
                       'cost': 5 * level, 'construction': rule['construction'],
                       'bonus': int(row['researchbonus']),
                       'native_supported': True, 'rule': rule})
    return result


def path_ready(recipe, paths):
    """Require the recipe's actual main-path level; random paths do not pool."""
    return (isinstance(paths, dict)
            and paths.get(recipe['path'], 0) >= recipe.get('path_level', 1))


def _fixed_bonus(db, type_id):
    if not db:
        return 0
    import sqlite3
    with sqlite3.connect(Path(db)) as conn:
        row = conn.execute('SELECT fixforgebonus, forgebonus FROM BaseU WHERE id=?',
                           (str(type_id),)).fetchone()
    if row is None or row[1] not in (None, '', '0'):
        return None
    return int(row[0] or 0)


def _unit_type_name(gamedata_db, unit):
    """Resolve the native unit type name, never a personal commander name."""
    if not gamedata_db:
        return str(unit.get('name') or '')
    import sqlite3
    try:
        with sqlite3.connect(Path(gamedata_db)) as conn:
            row = conn.execute('SELECT name FROM BaseU WHERE id=?',
                               (str(unit.get('type_id')),)).fetchone()
    except (OSError, sqlite3.Error):
        return ''
    return str(row[0] or '') if row else ''


def _equipped_fixed_bonus(db, inventory):
    """Read fixed forge bonuses from *currently equipped* item records.

    The treasury is deliberately not consulted here: an item in the treasury
    has no bearer and therefore cannot modify the current caster's quote.  The
    inventory must be a current, known observation; callers enforce that gate.
    Percentage modifiers and malformed records are refused rather than
    converted into an estimated discount.
    """
    if not db or not isinstance(inventory, dict):
        return 0, []
    worn = inventory.get('items_by_slot')
    if not isinstance(worn, dict):
        return 0, []
    import sqlite3
    total, sources = 0, []
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        for raw_item in worn.values():
            try:
                item_id = int(raw_item)
            except (TypeError, ValueError):
                return None, []
            row = conn.execute(
                'SELECT name, fixforge FROM BaseI WHERE id=?',
                (str(item_id),)).fetchone()
            if row is None:
                return None, []
            try:
                bonus = int(row['fixforge'] or 0)
            except (TypeError, ValueError):
                return None, []
            if bonus:
                total += bonus
                sources.append({'item_id': item_id, 'name': row['name'],
                                'fixed_bonus': bonus})
    if len(sources) > 1:
        # No native witness in the current corpus establishes stacking of two
        # worn forge modifiers. One hammer plus an innate modifier is witnessed.
        return None, []
    return total, sources


def allocations(obs, orders, *, gamedata_db=None):
    stock = (obs.nation_state or {}).get('item_treasury') or {}
    if stock.get('turn') != obs.turn or not isinstance(stock.get('items'), list):
        return []
    units = {u['instance_id']: u for u in obs.units if u.get('nation') == obs.nation_id}
    labs = {p['province_id'] for p in obs.provinces
            if p.get('owner') == obs.nation_id and p.get('has_lab') is True
            and not p.get('under_siege')}
    selected, result = set(), []
    for recipe in sorted(recipes(gamedata_db), key=lambda r: -r['bonus']):
        if not recipe.get('native_supported', True):
            continue
        item = recipe['item_id']
        count = stock['items'].count(item)
        for order in orders:
            iid = order.commander_iid
            if count <= 0:
                break
            if order.method != 'set_map_order' or order.args.get('order_code') != 4 or iid in selected:
                continue
            unit = units.get(iid, {})
            inventory = unit.get('combat_inventory') or {}
            items = inventory.get('items_by_slot')
            if gamedata_db:
                from dominions.formats.equipment_slots import slots
                try:
                    compatible = slots(gamedata_db, item, unit.get('type_id'), items or {})
                except ValueError:
                    compatible = []
            else:
                compatible = [slot for slot in (17, 18)
                              if slot not in (items or {}) and str(slot) not in (items or {})]
            if (unit.get('province') not in labs or not unit.get('is_commander')
                    or unit.get('current_hp', 1) <= 0
                    or inventory.get('known') is not True or inventory.get('turn') != obs.turn
                    or not isinstance(items, dict) or item in items.values()
                    or not compatible):
                continue
            result.append(ProposedOrder('equip_research_item', iid, {'item_id': item}))
            selected.add(iid)
            count -= 1
    return result


def forge_choice(obs, orders, *, research_gold, gem_gold=40, productive_turns=10,
                 gamedata_db=None, site_db=None, research_points_by_mage=None):
    """One purchase per turn; explicit uncalibrated research-return hypothesis.

    Use existing compatible gear first. Bonus values do not model Lantern taint,
    recipient death, lost laboratory access or delayed transfer. The caller's
    horizon must represent productive future research turns, not campaign age.
    """
    import math
    from copy import copy

    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
           for v in (research_gold, gem_gold, productive_turns)):
        return None
    from dominions.agent.gem_investment import current_path_price

    investment_config = OmegaConf.to_container(OmegaConf.load(
        Path(__file__).resolve().parents[1] / 'configs/ritual_investments.yaml'), resolve=True)
    state = obs.nation_state or {}
    levels = state.get('research_levels') or {}
    if levels.get('turn') != obs.turn or (gamedata_db is None and obs.nation_id != 60):
        return None
    stock = state.get('gem_stock_by_path') or {}
    items = state.get('item_treasury') or {}
    if items.get('turn') != obs.turn or not isinstance(items.get('items'), list):
        return None
    # "Use existing compatible gear first" is a per-item and per-mage rule, not a
    # nation-wide halt.  A single spare treasury item used to suppress forging by
    # every other smith in the empire for that turn.  What is actually withheld
    # is the demand the treasury already covers: the mages collecting an item
    # this turn, and any copy that would have no uncovered recipient.
    existing = allocations(obs, orders, gamedata_db=gamedata_db or site_db)
    allocated_recipients = {order.commander_iid for order in existing}
    units = {u['instance_id']: u for u in obs.units if u.get('nation') == obs.nation_id}
    labs = {p['province_id'] for p in obs.provinces
            if p.get('owner') == obs.nation_id and p.get('has_lab') is True
            and not p.get('under_siege')}
    candidates = []
    for recipe in recipes(gamedata_db or site_db):
        # A database-confirmed item is still planning-only until the native
        # payment and equip adapters prove its exact current-file mutation.
        if not recipe.get('native_supported', True):
            continue
        item = recipe['item_id']
        if (levels.get('levels', {}).get(3, levels.get('levels', {}).get('3', 0)) < recipe['construction']
                or (gamedata_db is None and stock.get(recipe['gem'], 0) < recipe['cost'])):
            continue
        # One more copy on top of what the treasury already holds must reach a
        # recipient the treasury does not already cover.  Quoting against a
        # treasury of exactly one copy would forge duplicates for a mage who is
        # already collecting one this turn.
        hypothetical = copy(obs)
        hypothetical.nation_state = dict(
            state, item_treasury={'turn': obs.turn, 'items': [*items['items'], item]})
        if (len(allocations(hypothetical, orders, gamedata_db=gamedata_db or site_db))
                <= len(existing)):
            continue
        for order in orders:
            if order.method != 'set_map_order' or order.args.get('order_code') != 4:
                continue
            if order.commander_iid in allocated_recipients:
                continue  # This mage is already collecting a treasury item.
            unit = units.get(order.commander_iid, {})
            inventory = unit.get('combat_inventory') or {}
            paths = inventory.get('stored_magic_paths') or {}
            equipped = _equipped_fixed_bonus(gamedata_db, inventory) if gamedata_db else (0, [])
            if (unit.get('province') not in labs
                    or inventory.get('known') is not True
                    or inventory.get('turn') != obs.turn
                    or not isinstance(inventory.get('items_by_slot'), dict)
                    or not path_ready(recipe, paths)
                    or unit.get('current_hp', 1) <= 0
                    or (gamedata_db is None and unit.get('type_id') != 325)):
                continue
            innate_bonus = _fixed_bonus(gamedata_db, unit.get('type_id')) if gamedata_db else 0
            if innate_bonus is None or equipped[0] is None:
                continue
            # Worn gear with no fixed forge modifier leaves the quote at the
            # caster's innate modifier -- arithmetically the bare-caster case,
            # which is quoted and forged.  ``_equipped_fixed_bonus`` resolves
            # every worn item against BaseI and returns None (refused above)
            # when any of them is unknown, malformed, or a second modifier
            # source, so nothing unverified reaches the quote.  This used to
            # refuse outright, which retired each Master Smith from forging
            # permanently the turn ``allocations`` handed him a research item.
            # Native 6.37 UI evidence establishes additive stacking for one
            # equipped Dwarven Hammer with a Master Smith's innate modifier.
            # Multiple equipped forge modifiers remain rejected above.
            bonus = effective_fixed_modifier(innate_bonus, equipped[0])
            if not path_ready(recipe, paths):
                continue
            if gamedata_db:
                rule = recipe.get('rule') or item_rule(gamedata_db, item)
                costs = forge_quote(rule, research_levels=levels.get('levels', {}),
                                    caster_paths=paths, gem_stock=stock,
                                    forge_bonus=bonus)
                if not costs['eligible']:
                    continue
                cost = sum(costs['costs_by_path'].values())
            else:
                cost = recipe['cost']
            payment = costs['costs_by_path'] if gamedata_db else {recipe['gem']: cost}
            points = (research_points_by_mage or {}).get(order.commander_iid,
                5 + 2 * sum(v for k, v in paths.items() if k != 'H'))
            if type(points) not in (int, float) or not math.isfinite(points) or points < 0:
                continue
            foregone = points * research_gold
            gem_prices = {path: current_path_price(state, path, gem_gold, investment_config)
                          for path in payment}
            gem_opportunity = sum(amount * gem_prices[path] for path, amount in payment.items())
            benefit = recipe['bonus'] * research_gold * productive_turns - gem_opportunity - foregone
            if benefit > 0:
                # Prefer proven Ulm forge specialists and observed hammers when
                # the quote is otherwise eligible. Names come from the unit
                # observation (or the DB row), and hammer identity comes from
                # the observed item record; no numeric identity is guessed.
                unit_name = _unit_type_name(gamedata_db, unit)
                master_smith = unit_name.casefold() == 'master smith'
                hammer = any('hammer' in str(source.get('name', '')).casefold()
                             for source in equipped[1])
                specialist_rank = 2 if master_smith and hammer else int(master_smith or hammer)
                # Value leads.  Sorting the specialist first made a hammer-bearing
                # smith's cheap low-bonus item outrank a bare smith's far more
                # valuable one, contradicting this function's own stated
                # selection rule.  The specialist stays as the first tie-break,
                # and his discount already shows up inside ``benefit``.
                candidates.append((benefit, specialist_rank, -sum(payment.values()), -points,
                                   -order.commander_iid, order, recipe, payment,
                                   gem_prices, foregone, bonus, equipped[1]))
    if not candidates:
        return None
    ranked = sorted(candidates, key=lambda row: row[:5], reverse=True)
    priority = [{'item_id': row[6]['item_id'], 'research_bonus': row[6]['bonus'],
                 'net_gain': row[0], 'costs_by_path': row[7], 'forge_bonus': row[10],
                 'forger_iid': -row[4]} for row in ranked]
    benefit, _specialist_rank, _neg_cost, _neg_points, neg_iid, prior, recipe, payment, gem_prices, foregone, bonus, equipped_sources = ranked[0]
    iid = -neg_iid
    args = {'item_id': recipe['item_id']}
    if gamedata_db is None:
        args['recipe'] = recipe['recipe']
    return {'replaces': prior, 'order': ProposedOrder('forge_item', iid, args), 'net_gain': benefit,
            'basis': {'productive_turns': productive_turns, 'research_gold': research_gold,
                      'gem_gold': gem_gold, 'gem_prices_by_path': gem_prices,
                      'research_opportunity_cost': foregone, 'costs_by_path': payment,
                      'forge_bonus': bonus, 'equipped_forge_bonus_sources': equipped_sources,
                      'selection': 'benefit descending; forge specialist, actual gem cost then '
                                   'research opportunity cost as tie-breaks',
                      'priority': priority,
                      'research_bonus': recipe['bonus'],
                      'recipient_iid': iid,
                      'recipient_slot': 'forge_output_treasury',
            'scope': 'uncalibrated research return; excludes death, Lantern taint and transfer-delay risk'}}


def forge_portfolio(obs, orders, *, research_gold, gem_gold=40, productive_turns=10,
                    gamedata_db=None, site_db=None, max_items=None,
                    research_points_by_mage=None):
    """Select sequential independently funded forge stages from one observation.

    Each selected mage is removed from the next round, and the next round sees
    the previous quote deducted from a private path-specific ledger.  This is
    planning state only; callers still submit each returned order through the
    normal native writer and reobserve treasury/equipment before the next turn.
    """
    if max_items is not None and (type(max_items) is not int or max_items <= 0):
        return []
    from copy import deepcopy
    working = deepcopy(obs)
    state = working.nation_state or {}
    stock = dict(state.get('gem_stock_by_path') or {})
    working.nation_state = dict(state, gem_stock_by_path=stock)
    remaining = list(orders)
    used = set()
    result = []
    while remaining and (max_items is None or len(result) < max_items):
        candidate = forge_choice(
            working, remaining, research_gold=research_gold,
            gem_gold=gem_gold, productive_turns=productive_turns,
            gamedata_db=gamedata_db, site_db=site_db,
            research_points_by_mage=research_points_by_mage)
        if candidate is None:
            break
        iid = candidate['order'].commander_iid
        if iid in used:
            break
        payment = candidate['basis'].get('costs_by_path') or {}
        if any(stock.get(path, 0) < amount for path, amount in payment.items()):
            break
        for path, amount in payment.items():
            stock[path] = stock.get(path, 0) - amount
        used.add(iid)
        result.append(candidate)
        remaining = [o for o in remaining if o.commander_iid != iid]
    return result
