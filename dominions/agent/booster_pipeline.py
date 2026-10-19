"""Evidence-gated Earth Boots -> higher Earth spell planning.

Each call describes one executable stage.  The planner uses the caster's
current observed worn inventory to derive effective paths; the stored path
vector remains the innate path evidence and is not expected to increase when
an item is worn.
"""
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from dominions.agent.research_equipment import _fixed_bonus
from dominions.agent.types import ProposedOrder
from dominions.formats.equipment_slots import slots
from dominions.formats.generic_forge_quote import item_rule, quote

EARTH_BOOTS = 295
SUMMON_EARTHPOWER = 948
SOLDIERS_OF_STEEL = 1090
CONTACT_IRON_ANGEL = 455
_POLICY_CONFIG = Path(__file__).resolve().parents[1] / 'configs/booster_pipeline.yaml'


def _booster_policy():
    from omegaconf import OmegaConf
    return OmegaConf.to_container(OmegaConf.load(_POLICY_CONFIG), resolve=True)['earth_boots']


def bootstrap_target_spell(obs, gamedata_db):
    """Select Iron Angel only for a current, observed E3 army milestone.

    This is the live caller's bridge between the ordinary Boots investment and
    the ritual graph.  It requires current research, Earth gems, a lab, a
    known E3/S2 caster, and living local troops; otherwise the established
    Soldiers of Steel path remains the target.
    """
    spell = _spell(gamedata_db, CONTACT_IRON_ANGEL)
    if spell is None:
        return None
    levels = (obs.nation_state or {}).get('research_levels') or {}
    school_levels = levels.get('levels') or {}
    if (levels.get('turn') != obs.turn
            or int(school_levels.get(int(spell['school']), school_levels.get(str(spell['school']), 0)))
            < int(spell['researchlevel'])):
        return None
    stock = (obs.nation_state or {}).get('gem_stock_by_path') or {}
    if int(stock.get('earth', 0)) < int(spell['gemcost']):
        return None
    requirements = {}
    for slot in (1, 2):
        raw_path = int(spell[f'path{slot}'] or -1)
        level = int(spell[f'pathlevel{slot}'] or 0)
        if raw_path >= 0 and level:
            requirements['FAWESDNGB'[raw_path]] = level
    boots = item_rule(gamedata_db, EARTH_BOOTS, nation=obs.nation_id)
    native = boots.get('native_record') or {}
    item_bonus = {path: int(native.get(path) or 0) for path in 'FAWESDNGB'}
    labs = {p.get('province_id') for p in obs.provinces
            if p.get('owner') == obs.nation_id and p.get('has_lab') is True
            and not p.get('under_siege')}
    for mage in obs.units:
        if (mage.get('nation') != obs.nation_id or not mage.get('is_commander')
                or mage.get('current_hp', 0) <= 0 or mage.get('province') not in labs):
            continue
        inv = mage.get('combat_inventory') or {}
        if inv.get('known') is not True or inv.get('turn') != obs.turn:
            continue
        effective = effective_magic_paths(
            gamedata_db, inv, inv.get('stored_magic_paths') or {})
        if effective is None or all(effective['paths'].get(path, 0) >= level
                                    for path, level in requirements.items()):
            continue
        after_boots = dict(effective['paths'])
        for path, bonus in item_bonus.items():
            after_boots[path] = after_boots.get(path, 0) + bonus
        if not all(after_boots.get(path, 0) >= level
                   for path, level in requirements.items()):
            continue
        if not any(u.get('nation') == obs.nation_id
                   and u.get('province') == mage.get('province')
                   and not u.get('is_commander') and not u.get('is_mount')
                   and u.get('current_hp', 0) > 0 for u in obs.units):
            continue
        return CONTACT_IRON_ANGEL
    return None


def _capable_casters(obs, gamedata_db, required_paths):
    """Own living commanders whose current effective paths already meet the need.

    Effective paths include worn boosters, so a caster this pipeline already
    paid for is counted here wherever he happens to stand.
    """
    result = []
    for unit in obs.units:
        if (unit.get('nation') != obs.nation_id or not unit.get('is_commander')
                or unit.get('current_hp', 0) <= 0):
            continue
        inventory = unit.get('combat_inventory') or {}
        if inventory.get('known') is not True or inventory.get('turn') != obs.turn:
            continue
        effective = effective_magic_paths(
            gamedata_db, inventory, inventory.get('stored_magic_paths') or {})
        if effective is not None and all(
                effective['paths'].get(path, 0) >= level
                for path, level in (required_paths or {'E': 3}).items()):
            result.append(unit)
    return result


def _delivery_range(obs, caster_id, gamedata_db, cache):
    """Owned provinces this caster could carry a worn booster to, memoised.

    ``_support_routes`` already collapses to the caster's own province when he
    is leading assigned soldiers, so a committed commander never reads as
    available to serve somewhere else.
    """
    if cache is None:
        cache = {}
    if '__traits__' not in cache:
        import sqlite3

        from dominions.agent.movement import load_traits
        with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + '?mode=ro',
                             uri=True) as db:
            cache['__traits__'] = load_traits(db, turn=obs.turn)
    if caster_id not in cache:
        cache[caster_id] = set(_support_routes(
            obs, caster_id, gamedata_db, cache['__traits__']))
    return cache[caster_id]


def _support_demand(obs, mage_id, gamedata_db, province=None, required_paths=None,
                    route_cache=None):
    """Return observed local troops still lacking an effective E3 caster.

    This deliberately prices only an observed battlefield demand.  It does
    not infer a win chance or count troops in another province.  A known
    effective E3 commander already covers the local demand, so a second
    booster is not proposed.

    A booster does not stop covering the empire because its wearer is standing
    somewhere else.  A caster whose own province is already covered -- it holds
    no living troops of ours, or another capable caster is there with them -- is
    free to walk, so he counts against any owned province he can still reach.
    Counting supply only where the demand stands let one unfilled army justify
    a fresh pair of boots every other turn: 13 Earth Boots forged in one real
    game (v12-round7/g000), each worn by a capital researcher who never left.

    ``mage_id`` is the caster being priced and never counts as covering the
    demand himself; that is precisely the trip this valuation is paying for.
    """
    mage = next((u for u in obs.units if u.get('instance_id') == mage_id), None)
    if mage is None:
        return None
    province = mage.get('province') if province is None else province
    troops = [u for u in obs.units
              if u.get('nation') == obs.nation_id and u.get('province') == province
              and not u.get('is_commander') and not u.get('is_mount')
              and u.get('current_hp', 0) > 0]
    if not troops:
        return {'province': province, 'troops': 0, 'capable_casters': []}
    casters = [u for u in _capable_casters(obs, gamedata_db, required_paths)
               if u.get('instance_id') != mage_id]
    capable = [u.get('instance_id') for u in casters if u.get('province') == province]
    if not capable:
        by_province = {}
        for unit in casters:
            by_province.setdefault(unit.get('province'), []).append(unit)
        for unit in casters:
            home = unit.get('province')
            held = any(u.get('nation') == obs.nation_id and u.get('province') == home
                       and not u.get('is_commander') and not u.get('is_mount')
                       and u.get('current_hp', 0) > 0 for u in obs.units)
            if held and len(by_province.get(home, ())) < 2:
                continue  # He is the only effective caster his own army has.
            if province in _delivery_range(obs, unit.get('instance_id'),
                                           gamedata_db, route_cache):
                capable.append(unit.get('instance_id'))
    return {'province': province, 'troops': len(troops),
            'capable_casters': sorted(capable)}


def _unit_gold_values(gamedata_db, units, cache=None):
    """Use the existing BaseU recruitment-price implementation for demand."""
    import sqlite3

    from dominions.agent.tactics.pricing import gold_cost
    if any(type(u.get('type_id')) is not int for u in units):
        return None
    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        result = []
        for unit in units:
            if unit['type_id'] in cache:
                result.append(cache[unit['type_id']])
                continue
            row = conn.execute('SELECT * FROM BaseU WHERE id=?',
                               (str(unit['type_id']),)).fetchone()
            if row is None:
                return None
            cost = float(gold_cost(dict(row), False))
            cache[unit['type_id']] = cost
            result.append(cost)
    return result


def _support_routes(obs, mage_id, gamedata_db, traits=None):
    """Owned, currently traversable routes for a mage carrying army support."""
    import sqlite3
    from collections import deque

    from dominions.agent.movement import load_traits, refusal
    unit = next((u for u in obs.units if u.get('instance_id') == mage_id), None)
    own = {p['province_id']: p for p in obs.provinces
           if p.get('owner') == obs.nation_id and not p.get('under_siege')}
    if unit is None or unit.get('province') not in own:
        return {}
    # Do not detach a commander from assigned soldiers to deliver an item.
    squads = set(unit.get('squads') or ())
    if any(u.get('nation') == obs.nation_id and u.get('province') == unit['province']
           and u.get('squad_id') in squads and u.get('current_hp', 0) > 0
           and not u.get('is_commander') for u in obs.units):
        return {unit['province']: [unit['province']]}
    if traits is None:
        with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + '?mode=ro', uri=True) as db:
            traits = load_traits(db, turn=obs.turn)
    routes = {unit['province']: [unit['province']]}
    pending = deque(routes)
    while pending:
        here = pending.popleft()
        for target in sorted(own[here].get('neighbours') or ()):
            if target in own and target not in routes and not refusal([unit], own[here], own[target], traits):
                routes[target] = routes[here] + [target]
                pending.append(target)
    return routes


def _booster_value(obs, mage_id, stage, *, gamedata_db, research_gold=8.0,
                   gem_gold=20.0, productive_turns=1, required_paths=None,
                   protected_fraction=0.5, target_province=None, route=None, price_cache=None,
                   costs_by_path=None, route_cache=None):
    """Price one booster against observed troops and one research turn.

    ``protected_fraction`` and ``productive_turns`` are explicit policy inputs:
    they describe how much of the observed army's replacement value is
    protected, and for how many turns the missing access is reusable.  They are
    not a combat outcome estimate.
    """
    import math
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in (research_gold, gem_gold, productive_turns,
                         protected_fraction)):
        return None
    demand = _support_demand(obs, mage_id, gamedata_db, target_province,
                             required_paths=required_paths, route_cache=route_cache)
    if demand is None or demand['troops'] <= 0 or demand['capable_casters']:
        return None
    local_troops = [u for u in obs.units
                    if u.get('nation') == obs.nation_id
                    and u.get('province') == demand['province']
                    and not u.get('is_commander') and not u.get('is_mount')
                    and u.get('current_hp', 0) > 0]
    replacement_values = _unit_gold_values(gamedata_db, local_troops, price_cache)
    if replacement_values is None:
        return None
    unit = next(u for u in obs.units if u.get('instance_id') == mage_id)
    paths = (unit.get('combat_inventory') or {}).get('stored_magic_paths') or {}
    research_points = 5 + 2 * sum(v for p, v in paths.items() if p != 'H')
    travel_turns = max(0, len(route or []) - 1)
    foregone_research = research_points * research_gold * (travel_turns + int(stage.method == 'forge_item'))
    raw_costs = stage.args.get('costs_by_path') if costs_by_path is None else costs_by_path
    costs = dict(raw_costs or {})
    from dominions.agent.gem_investment import current_path_price
    from omegaconf import OmegaConf
    config = OmegaConf.to_container(OmegaConf.load(
        Path(__file__).resolve().parents[1] / 'configs/ritual_investments.yaml'), resolve=True)
    state = obs.nation_state or {}
    gem_opportunity = sum(amount * current_path_price(
        state, path, gem_gold, config) for path, amount in costs.items())
    gross = sum(replacement_values) * min(1.0, protected_fraction * productive_turns)
    net = gross - gem_opportunity - foregone_research
    return {'net_gain': net, 'gross_demand_value': gross,
            'replacement_gold': sum(replacement_values),
            'delivery_route': list(route or []), 'travel_turns': travel_turns,
            'gem_opportunity': gem_opportunity,
            'foregone_research': foregone_research,
            'demand': demand, 'costs_by_path': costs,
            'basis': 'observed local living troops; no effective E3 caster; configurable per-troop demand heuristic'}


@lru_cache(maxsize=512)
def _cached_item_path_bonus(db_path, item_id):
    """Read one immutable BaseI path row, reusing it across caster scans."""
    import sqlite3
    with closing(sqlite3.connect(Path(db_path).as_uri() + '?mode=ro', uri=True)) as c:
        c.row_factory = sqlite3.Row
        row = c.execute(
            'SELECT name, F,A,W,E,S,D,N,G,B FROM BaseI WHERE id=?',
            (str(item_id),)).fetchone()
    if row is None:
        return None
    return row['name'], {p: int(row[p] or 0) for p in 'FAWESDNGB'}


def effective_magic_paths(gamedata_db, inventory, innate_paths):
    """Derive effective paths from current worn item path bonuses.

    Innate/random paths remain separately attributable; only current known worn
    items are added, using the installed BaseI path bonus columns. Unknown item
    records or malformed path values return ``None`` rather than a guess.

    A booster only counts where the wearer already HAS the path. The rulebook
    (dom6manual, "Empowerment") is explicit: "Magic items which increase magic
    skill only work if the user's skill in that path is at least 1." Crediting
    them on a zero path invented Astral access MA Ulm does not have -- a
    Starshine Skullcap on a plain Master Smith reads S1 here and casts nothing
    in the engine. Bonuses refused this way are reported in `refused_bonuses`
    rather than dropped silently.
    """
    if not isinstance(inventory, dict) or inventory.get('known') is not True:
        return None
    if not isinstance(innate_paths, dict) or any(type(v) is not int or v < 0 for v in innate_paths.values()):
        return None
    # Holy is an innate path but is not an item path column in BaseI. Preserve
    # it while deriving elemental/item bonuses below.
    result = {p: int(innate_paths.get(p, 0)) for p in 'FAWESDNGB'}
    if type(innate_paths.get('H', 0)) is int and innate_paths.get('H', 0) > 0:
        result['H'] = int(innate_paths['H'])
    sources, refused = [], []
    db_path = str(Path(gamedata_db).resolve())
    for raw in (inventory.get('items_by_slot') or {}).values():
        try:
            item_id = int(raw)
        except (TypeError, ValueError):
            return None
        try:
            item = _cached_item_path_bonus(db_path, item_id)
        except (OSError, sqlite3.Error):
            # A worker may lose access to its read-only asset while tuning.
            # Unknown native data must refuse the proposal, not kill the turn.
            return None
        if item is None:
            return None
        name, added = item
        credited = {}
        for path, level in added.items():
            if int(innate_paths.get(path, 0)) < 1:
                if level:
                    refused.append({'item_id': item_id, 'name': name, 'path': path,
                                    'bonus': level, 'reason': 'wearer has no level in the path'})
                continue
            result[path] += level
            credited[path] = level
        if any(credited.values()):
            sources.append({'item_id': item_id, 'name': name, 'paths': credited})
    return {'paths': {p: v for p, v in result.items() if v}, 'innate_paths': dict(innate_paths),
            'item_sources': sources, 'refused_bonuses': refused,
            'basis': 'current known worn BaseI path bonuses on paths the wearer already has'}


def _spell(db, spell_id):
    import sqlite3
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as c:
        c.row_factory = sqlite3.Row
        row = c.execute(
            'SELECT id, name, school, researchlevel, path1, pathlevel1, '
            'path2, pathlevel2, gemcost '
            'FROM spells WHERE id=?', (str(spell_id),)).fetchone()
    return dict(row) if row else None


def earth_boots_plan(obs, orders, *, mage_id, gamedata_db, target_spell=SOLDIERS_OF_STEEL):
    """Return exactly one forge/equip/cast stage from current observations."""
    if obs is None or obs.nation_id != 60 or type(mage_id) is not int:
        return None
    unit = next((u for u in obs.units if u.get('instance_id') == mage_id), None)
    if not unit or unit.get('nation') != obs.nation_id or not unit.get('is_commander'):
        return None
    labs = {p.get('province_id') for p in obs.provinces
            if p.get('owner') == obs.nation_id and p.get('has_lab') is True
            and not p.get('under_siege')}
    if unit.get('province') not in labs:
        return None
    inv = unit.get('combat_inventory') or {}
    if inv.get('known') is not True or inv.get('turn') != obs.turn:
        return None
    paths = inv.get('stored_magic_paths') or {}
    levels = (obs.nation_state or {}).get('research_levels') or {}
    if levels.get('turn') != obs.turn:
        return None
    spell = _spell(gamedata_db, target_spell)
    if not spell:
        return None
    school_levels = levels.get('levels', {})
    research_level = int(school_levels.get(
        int(spell['school']), school_levels.get(str(spell['school']), -1)))
    # Do not spend gems on a research item whose only purpose is a spell that
    # is still unavailable.  The same gate applies before forging and after
    # the item is worn.
    if research_level < int(spell['researchlevel']):
        return None
    effective = effective_magic_paths(gamedata_db, inv, paths)
    if effective is None:
        return None
    effective_paths = effective['paths']
    requirements = {}
    for slot in (1, 2):
        raw_path = int(spell[f'path{slot}'] or -1)
        level = int(spell[f'pathlevel{slot}'] or 0)
        if raw_path >= 0 and level:
            requirements['FAWESDNGB'[raw_path]] = level
    if target_spell != SOLDIERS_OF_STEEL and all(
            effective_paths.get(path, 0) >= level
            for path, level in requirements.items()):
        # Rituals are emitted by ritual_profile_pipeline, never as battle
        # scripts from this equipment planner.
        return None
    if target_spell == SOLDIERS_OF_STEEL and all(
            effective_paths.get(path, 0) >= level
            for path, level in requirements.items()):
        return [
            ProposedOrder('script_commander', mage_id, {'order': 'spells'}),
            ProposedOrder('script_spell', mage_id, {'slot': 0, 'spell_id': target_spell}),
        ]
    # Forge legality is a minimum path requirement.  The resulting effective
    # path is checked against the native item bonus below.
    if paths.get('E', 0) < 2:
        return None
    worn = inv.get('items_by_slot') or {}
    if EARTH_BOOTS in worn.values():
        return None
    stock = (obs.nation_state or {}).get('gem_stock_by_path') or {}
    treasury = (obs.nation_state or {}).get('item_treasury') or {}
    if treasury.get('turn') != obs.turn or not isinstance(treasury.get('items'), list):
        return None
    if EARTH_BOOTS in treasury['items']:
        free = slots(gamedata_db, EARTH_BOOTS, unit.get('type_id'), worn)
        if len(free) != 1:
            return None
        return [ProposedOrder('equip_commander_item', mage_id,
                              {'item_id': EARTH_BOOTS, 'slot': free[0]})]
    rule = item_rule(gamedata_db, EARTH_BOOTS)
    if not rule['standard'] or rule['paths'] != {'E': 2}:
        return None
    native = rule.get('native_record') or {}
    boots_paths = dict(effective_paths)
    for path in 'FAWESDNGB':
        boots_paths[path] = boots_paths.get(path, 0) + int(native.get(path) or 0)
    if not all(boots_paths.get(path, 0) >= level
               for path, level in requirements.items()):
        return None
    bonus = _fixed_bonus(gamedata_db, unit.get('type_id'))
    if bonus is None:
        return None
    payment = quote(rule, research_levels=levels.get('levels', {}),
                    caster_paths=paths, gem_stock=stock, forge_bonus=bonus)
    if not payment['eligible']:
        return None
    return [ProposedOrder('forge_item', mage_id, {'item_id': EARTH_BOOTS})]


def choice(obs, orders, *, gamedata_db, target_spell=SOLDIERS_OF_STEEL,
           research_gold=None, gem_gold=None, productive_turns=None,
           protected_fraction=None):
    """Return one lane-compatible stage for the least costly eligible mage."""
    def available(order):
        return ((order.method == 'set_map_order' and order.args.get('order_code') == 4)
                or (order.method == 'move' and order.valuation is not None
                    and order.valuation.basis.startswith('return to lab ')))
    eligible = [o.commander_iid for o in orders if available(o)]
    if len(eligible) != len(set(eligible)):
        return None
    policy = _booster_policy()
    research_gold = policy['research_gold'] if research_gold is None else research_gold
    gem_gold = policy['gem_gold'] if gem_gold is None else gem_gold
    productive_turns = policy['productive_turns'] if productive_turns is None else productive_turns
    protected_fraction = policy['protected_fraction'] if protected_fraction is None else protected_fraction
    import sqlite3

    from dominions.agent.movement import load_traits
    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + '?mode=ro', uri=True) as db:
        traits = load_traits(db, turn=obs.turn)
    price_cache = {}
    route_cache = {'__traits__': traits}
    candidates = []
    target_row = _spell(gamedata_db, target_spell)
    required_paths = {}
    target_school = None
    if target_row is not None:
        target_school = int(target_row['school'])
        for slot in (1, 2):
            raw_path = int(target_row[f'path{slot}'] or -1)
            level = int(target_row[f'pathlevel{slot}'] or 0)
            if raw_path >= 0 and level:
                required_paths['FAWESDNGB'[raw_path]] = level
    for mage_id in sorted(eligible):
        unit = next((u for u in obs.units if u.get('instance_id') == mage_id), None)
        inv = (unit or {}).get('combat_inventory') or {}
        effective = (effective_magic_paths(gamedata_db, inv, inv.get('stored_magic_paths') or {})
                     if inv.get('turn') == obs.turn else None)
        routes = _support_routes(obs, mage_id, gamedata_db, traits)
        # A worn booster is delivered by its mage, using ordinary legal moves.
        target_ready = effective and all(
            effective['paths'].get(path, 0) >= level
            for path, level in required_paths.items())
        if target_ready and target_spell == SOLDIERS_OF_STEEL:
            rule = _spell(gamedata_db, target_spell)
            levels = (obs.nation_state or {}).get('research_levels') or {}
            school_levels = levels.get('levels') or {}
            if (levels.get('turn') == obs.turn and rule
                    and int(school_levels.get(target_school, school_levels.get(str(target_school), 0))) >= int(rule['researchlevel'])):
                for target, route in routes.items():
                    if len(route) < 2:
                        continue
                    movement = ProposedOrder('move', mage_id, {'destination': route[1]})
                    value = _booster_value(obs, mage_id, movement, gamedata_db=gamedata_db,
                        research_gold=research_gold, gem_gold=gem_gold,
                        productive_turns=productive_turns, protected_fraction=protected_fraction,
                        target_province=target, route=route, price_cache=price_cache,
                        required_paths=required_paths, route_cache=route_cache)
                    if value and value['net_gain'] > 0:
                        candidates.append({'replaces': next(o for o in orders if o.commander_iid == mage_id and available(o)),
                            'order': movement, 'net_gain': value['net_gain'],
                            'basis': dict(value, pipeline='earth_boots', stage='move', target_spell=target_spell)})
            continue
        stage = earth_boots_plan(obs, orders, mage_id=mage_id,
                                 gamedata_db=gamedata_db, target_spell=target_spell)
        # The magic map lane can replace one map order only.  Battle scripts
        # need an assembled army and belong to the combat lane; never drop the
        # second script order or replace research with a partial script.
        if stage and len(stage) == 1:
            prior = next(o for o in orders if o.commander_iid == mage_id
                         and available(o))
            # Preserve estimated payment in allocation evidence; the native
            # boundary recomputes the snapshot-bound execution quote.
            quote_costs = {}
            if stage[0].method == 'forge_item':
                unit = next((u for u in obs.units if u.get('instance_id') == mage_id), None)
                inv = (unit or {}).get('combat_inventory') or {}
                levels = (obs.nation_state or {}).get('research_levels') or {}
                stock = (obs.nation_state or {}).get('gem_stock_by_path') or {}
                bonus = _fixed_bonus(gamedata_db, (unit or {}).get('type_id'))
                payment = {}
                rule = item_rule(gamedata_db, EARTH_BOOTS)
                if bonus is not None:
                    payment = quote(rule, research_levels=levels.get('levels') or {},
                                    caster_paths=inv.get('stored_magic_paths') or {},
                                    gem_stock=stock, forge_bonus=bonus)
                    if payment.get('eligible'):
                        quote_costs = dict(payment.get('costs_by_path') or {})
                if not payment.get('eligible'):
                    continue
            values = [_booster_value(
                obs, mage_id, stage[0], gamedata_db=gamedata_db,
                research_gold=research_gold, gem_gold=gem_gold,
                productive_turns=productive_turns,
                protected_fraction=protected_fraction, target_province=target, route=route,
                price_cache=price_cache, required_paths=required_paths,
                costs_by_path=quote_costs, route_cache=route_cache)
                for target, route in routes.items()]
            valuation = max((v for v in values if v is not None),
                            key=lambda v: v['net_gain'], default=None)
            if valuation is None or valuation['net_gain'] <= 0:
                continue
            candidates.append({'replaces': prior, 'order': stage[0],
                    'net_gain': valuation['net_gain'],
                    'basis': {'pipeline': 'earth_boots', 'stage': stage[0].method,
                              'target_spell': target_spell,
                              'effective_paths_required': {'E': 3},
                              'costs_by_path': quote_costs,
                              'demand': valuation['demand'],
                              'delivery_route': valuation['delivery_route'],
                              'travel_turns': valuation['travel_turns'],
                              'replacement_gold': valuation['replacement_gold'],
                              'gross_demand_value': valuation['gross_demand_value'],
                              'gem_opportunity': valuation['gem_opportunity'],
                              'foregone_research': valuation['foregone_research'],
                              'valuation_basis': valuation['basis']}})
    return max(candidates, key=lambda candidate: (candidate['net_gain'],
                                                   -candidate['replaces'].commander_iid),
               default=None)


def battle_spell_orders(obs, *, mage_id, gamedata_db, army, target_spell=SOLDIERS_OF_STEEL):
    """Return executable battle orders for a useful departing mage-supported army.

    This is intentionally separate from ``choice``: map-lane selection has no
    departing army or battle demand and must not spend a researcher on a
    partial combat script. The returned ``ProposedOrder`` values are consumed
    directly by ``candidate_combat_setup.resolve`` when a caller assembles the
    departing army.
    Current worn equipment, innate paths, and research are revalidated by
    ``earth_boots_plan`` on every call.
    """
    stage = earth_boots_plan(obs, [], mage_id=mage_id, gamedata_db=gamedata_db,
                             target_spell=target_spell)
    if not stage or len(stage) != 2 or not isinstance(army, (list, tuple)):
        return []
    own_army = [u for u in army if u.get('nation') == obs.nation_id
                and u.get('current_hp', 0) > 0]
    if not any(u.get('instance_id') == mage_id and u.get('is_commander') for u in own_army):
        return []
    # A caster alone is not a supported departing army. Require at least one
    # living, non-mount troop so the script is attached to an actual battle
    # demand rather than emitted as a free-standing mage order.
    if not any(not u.get('is_commander') and not u.get('is_mount') for u in own_army):
        return []
    return stage
