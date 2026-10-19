"""Database-driven, snapshot-bound forge eligibility and payment quotes.

BaseI supplies the item paths and construction tier.  The fixed reduction
shown by the native forge witnesses is applied across required paths in stable
path order.  Percentage and item-specific overrides remain explicit blockers.
"""

import hashlib
import sqlite3
from pathlib import Path

from dominions.formats import decode_2h as D
from dominions.formats import gem_treasury, research_levels, stored_magic_paths, trn_commanders
from dominions.formats.trn_provinces import read_provinces

PATHS = dict(zip('FAWESDNGB', ('fire', 'air', 'water', 'earth', 'astral',
                               'death', 'nature', 'glamour', 'blood')))
_AVAILABILITY_FIELDS = ('restrictions', 'restricted1', 'restricted2',
                        'restricted3', 'restricted4', 'restricted5',
                        'restricted6', 'startitem', 'special')


def _text(value):
    return '' if value in (None, '') else str(value)


def item_rule(db, item_id, *, nation=None):
    """Return one standard BaseI rule or an explicit unsupported reason."""
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute('SELECT * FROM BaseI WHERE id = ?', (str(item_id),)).fetchall()
    if len(rows) != 1:
        raise ValueError('unknown or ambiguous forge item')
    row = dict(rows[0])
    reasons = []
    rebate_nations = {
        int(row[field]) for field in ('nationrebate1', 'nationrebate2')
        if _text(row.get(field)) not in ('', '0')
    }
    if rebate_nations:
        if nation is None:
            reasons.append('nation-specific rebate requires current nation quote')
        elif int(nation) in rebate_nations:
            reasons.append('affected nation rebate percentage requires native payment evidence')
    if not row.get('mainpath') or row.get('mainpath') not in PATHS:
        reasons.append('missing primary forge path')
    if row.get('secondarypath') and row['secondarypath'] not in PATHS:
        reasons.append('unsupported secondary forge path')
    if row.get('secondarypath') == row.get('mainpath'):
        reasons.append('duplicate forge path')
    availability = {field: row.get(field) for field in _AVAILABILITY_FIELDS
                    if _text(row.get(field)) not in ('', '0')}
    if availability:
        reasons.append('item availability requires a native nation/unique check')
    if _text(row.get('itemcost1')) or _text(row.get('itemcost2')):
        reasons.append('item-specific cost override requires native payment evidence')
    no_forge_bonus = any(_text(row.get(k)) not in ('', '0')
                        for k in ('noforgebouus', 'noforgebonus'))
    construction = int(row['constlevel'])
    if construction >= 9:
        reasons.append('artifact or special construction tier requires current native availability')
    try:
        main_level = int(row['mainlevel'])
        secondary_level = int(row['secondarylevel'] or 0)
    except (TypeError, ValueError):
        reasons.append('invalid database path level')
        main_level = secondary_level = 0
    if main_level < 1 or secondary_level < 0:
        reasons.append('invalid database path level')
    paths = {}
    if row.get('mainpath') in PATHS:
        paths[row['mainpath']] = main_level
    if row.get('secondarypath') in PATHS:
        paths[row['secondarypath']] = secondary_level
    return {
        'item_id': int(item_id), 'name': row.get('name'), 'type': row.get('type'),
        'native_record': row,
        'paths': paths, 'construction': construction,
        'standard': not reasons, 'blockers': reasons,
        'no_forge_bonus': no_forge_bonus,
        'availability_fields': availability,
        'basis': 'current BaseI rule data and native fixed forge reduction witnesses',
    }


def apply_fixed_reduction(costs, bonus):
    """Apply only the witnessed single-path/even multi-path reduction."""
    result = dict(costs)
    remaining = max(0, int(bonus or 0))
    if remaining and len(result) > 1 and remaining % len(result):
        raise ValueError('uneven fixed forge reduction lacks a native witness')
    if remaining and len(result) > 1:
        per_path = remaining // len(result)
        if any(cost <= per_path for cost in result.values()):
            raise ValueError('fixed forge reduction would exhaust a path cost')
        result = {path: cost - per_path for path, cost in result.items()}
    elif remaining:
        path = next(iter(result))
        if result[path] <= remaining:
            raise ValueError('fixed forge reduction would exhaust a path cost')
        result[path] -= remaining
    return result


def quote(rule, *, research_levels, caster_paths, gem_stock, forge_bonus=0):
    """Return a current quote from observed paths and path-specific treasury."""
    blockers = list(rule.get('blockers') or [])
    levels = {int(k): v for k, v in (research_levels or {}).items()
              if str(k).isdigit()}
    if levels.get(3, -1) < rule['construction']:
        blockers.append('insufficient Construction research')
    if any((caster_paths or {}).get(path, 0) < level
           for path, level in rule['paths'].items()):
        blockers.append('caster lacks required current paths')
    base_costs = {PATHS[path]: 5 * level for path, level in rule['paths'].items()
                  if path in PATHS}
    if len(base_costs) != len(rule['paths']):
        blockers.append('unsupported forge path in item rule')
    effective_bonus = 0 if rule.get('no_forge_bonus') else forge_bonus
    try:
        costs = apply_fixed_reduction(base_costs, effective_bonus)
    except ValueError as error:
        blockers.append(str(error))
        costs = None
    if costs is not None and any((gem_stock or {}).get(path, 0) < cost for path, cost in costs.items()):
        blockers.append('path-specific gem stock unavailable after forge reduction')
    return {
        **rule, 'base_costs_by_path': base_costs,
        'costs_by_path': costs,
        'forge_bonus': effective_bonus, 'native_payment_verified': False,
        'quote_basis': '5 gems per path level; fixed reduction only where native witnesses cover single/even paths',
        'eligible': not blockers,
        'blockers': blockers,
    }


def _caster_modifier(db, type_id):
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute('SELECT fixforgebonus, forgebonus FROM BaseU WHERE id = ?',
                           (str(type_id),)).fetchone()
    if row is None:
        raise ValueError('caster type missing from current gamedata')
    if _text(row['forgebonus']) not in ('', '0'):
        raise ValueError('unsupported percentage forge modifier')
    try:
        return int(row['fixforgebonus'] or 0)
    except (TypeError, ValueError) as error:
        raise ValueError('invalid fixed forge modifier') from error


def equipped_fixed_modifier(db, items):
    """Return the fixed forge modifier from a current worn-item map.

    ``items`` is the slot-to-item mapping decoded from the same current
    commander snapshot used for the quote.  Treasury items are deliberately
    excluded by the caller.  The database tells us which worn item has a
    fixed forge modifier.  Multiple worn modifiers remain blocked because the
    native witness covers one equipped hammer only.
    """
    if not isinstance(items, dict):
        raise ValueError('current commander equipment is unavailable')
    if not items:
        return 0, []
    try:
        with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
            conn.row_factory = sqlite3.Row
            sources = []
            for raw_item in items.values():
                try:
                    item_id = int(raw_item)
                except (TypeError, ValueError) as error:
                    raise ValueError('malformed current commander equipment') from error
                row = conn.execute(
                    'SELECT name, fixforge FROM BaseI WHERE id = ?', (str(item_id),)
                ).fetchone()
                if row is None:
                    raise ValueError('current commander equipment is not in gamedata')
                try:
                    fixed = int(row['fixforge'] or 0)
                except (TypeError, ValueError) as error:
                    raise ValueError('invalid fixed forge modifier on equipped item') from error
                if fixed:
                    sources.append({'item_id': item_id, 'name': row['name'],
                                    'fixed_bonus': fixed})
    except sqlite3.OperationalError as error:
        raise ValueError('current gamedata lacks equipped-item forge fields') from error
    if len(sources) > 1:
        raise ValueError('multiple equipped forge modifiers lack a native stacking witness')
    return (sources[0]['fixed_bonus'] if sources else 0), sources


def effective_fixed_modifier(innate_bonus, equipped_bonus):
    """Combine the witnessed innate-plus-single-hammer fixed reduction.

    A matched 6.37 native UI witness selected Fire Sword (base 5 fire gems)
    at 3 gems for a bare Master Smith and 1 gem with Dwarven Hammer equipped.
    That establishes additive stacking for one equipped fixed modifier. The
    existing per-path reduction checks still reject an unverified exhaustion
    case rather than inventing a floor rule.
    """
    innate = int(innate_bonus or 0)
    equipped = int(equipped_bonus or 0)
    return innate + equipped


def current_quote(orders, turn_file, db, *, nation, commander_id, item_id):
    """Validate current files and return a payment quote for ``write_paid_forge``.

    The quote is tied to the exact orders snapshot.  It reads ownership, living
    commander, current lab, stored caster paths, research, treasury, and the
    caster's native forge modifier from the supplied files/database.
    """
    a, b = D.read_header(orders), D.read_header(turn_file)
    if (a.game_id, a.turn) != (b.game_id, b.turn):
        raise ValueError('orders and current turn have different game or turn')
    records = D.unit_records(orders, D.hp_by_type_from_db(Path(db)))
    owned = [u for u in records if u.instance_id == commander_id]
    if len(owned) != 1 or owned[0].nation != nation or owned[0].current_hp <= 0:
        raise ValueError('requires one living owned commander')
    commanders = [c for c in trn_commanders.read_commanders(orders, db, records=records)
                  if c.instance_id == commander_id and c.detail_offset is not None]
    if len(commanders) != 1:
        raise ValueError('requires uniquely observed commander equipment')
    native = [c for c in trn_commanders.read_commanders(turn_file, db)
              if c.instance_id == commander_id and c.detail_offset is not None]
    if len(native) != 1:
        raise ValueError('current native caster paths unavailable')
    if commanders[0].items != native[0].items:
        raise ValueError('orders and current native commander equipment differ')
    caster_paths = stored_magic_paths.read(turn_file, native[0].detail_offset, commander_id)
    sites = [p for p in read_provinces(turn_file) if p.province_id == owned[0].province]
    if len(sites) != 1 or sites[0].owner != nation or not sites[0].has_lab:
        raise ValueError('current owned laboratory required')
    rule = item_rule(db, item_id, nation=nation)
    levels = research_levels.read(turn_file, nation=nation)['levels']
    stock = gem_treasury.read(orders, nation)
    innate_bonus = _caster_modifier(db, owned[0].type_id)
    equipped_bonus, equipped_sources = equipped_fixed_modifier(db, native[0].items)
    forge_bonus = effective_fixed_modifier(innate_bonus, equipped_bonus)
    result = quote(rule, research_levels=levels, caster_paths=caster_paths,
                   gem_stock=stock, forge_bonus=forge_bonus)
    if not result['eligible']:
        raise ValueError('; '.join(result['blockers']))
    return {'item_id': int(item_id), 'costs_by_path': result['costs_by_path'],
            'snapshot_sha256': hashlib.sha256(orders).hexdigest(),
            'native_payment_verified': result['native_payment_verified'],
            'forge_sources': equipped_sources,
            'innate_forge_bonus': innate_bonus,
            'quote_basis': result['quote_basis'], 'quote': result}
