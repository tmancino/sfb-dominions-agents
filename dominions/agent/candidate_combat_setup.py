"""Resolve explicit candidate orders for combat pricing without mutating observations.

This handles membership and tactical descriptors, not leadership capacity, native
slot allocation, movement legality, or whether a candidate should be selected.
Callers must supply those independently validated constraints.
"""
from copy import deepcopy


def restrict(units, included_ids):
    """Project a resolved force onto its retained participants.

    A pricing candidate is filtered after resolution.  That filter must not
    retain a soldier while dropping the commander that owned its squad: the
    candidate is structurally incomplete and must be rejected before graph
    inference. Relationship fields are never allowed to refer outside it.
    """
    included = set(included_ids)
    rows = deepcopy([u for u in units if u.get('instance_id') in included])
    present = {u['instance_id'] for u in rows}
    commanders = {u['instance_id'] for u in rows if u.get('is_commander')}
    for unit in rows:
        rider = unit.get('rider_iid')
        if unit.get('is_mount') and rider not in present:
            raise ValueError('retained mount lacks its rider identity')
        if unit.get('is_commander'):
            unit['leader_id'] = None
            continue
        leader = unit.get('leader_id')
        if leader is not None and leader not in commanders:
            raise ValueError(
                f"retained soldier {unit['instance_id']} lacks commander {leader}"
            )
    return rows


def resolve(units, orders, *, turn, led_squads, native_setup=None):
    if type(turn) is not int or turn < 0:
        raise ValueError('current turn required')
    rows = deepcopy(list(units))
    by_id = {u['instance_id']: u for u in rows}
    if len(by_id) != len(rows):
        raise ValueError('duplicate candidate combatant')
    leaders = {}
    for cid, squads in led_squads.items():
        for sid in squads:
            if sid in leaders and leaders[sid] != cid:
                raise ValueError('ambiguous squad leader')
            leaders[sid] = cid
    commander_setup, squad_setup = {}, {}
    if native_setup is not None:
        if native_setup.get('turn') != turn:
            raise ValueError('stale native combat setup')
        commander_setup = {int(k): deepcopy(v) for k, v in native_setup['commanders'].items()}
        squad_setup = {int(k): deepcopy(v) for k, v in native_setup['squads'].items()}

    for unit in rows:
        prior = unit.get('combat_setup')
        if prior is not None:
            if prior.get('turn') != turn:
                raise ValueError('stale candidate setup')
            if unit.get('is_commander'):
                if prior.get('commander') is not None:
                    commander_setup[unit['instance_id']] = prior['commander']
            elif prior.get('squad') is not None:
                sid = unit.get('squad_id')
                if sid in squad_setup and squad_setup[sid] != prior['squad']:
                    raise ValueError('conflicting squad setup')
                squad_setup[sid] = prior['squad']
    for order in orders:
        if order.method == 'release_troops':
            for iid in order.args['unit_ids']:
                by_id[iid]['squad_id'] = None
            continue
        if order.method not in ('muster', 'script_squad', 'script_commander', 'script_spell', 'equip_commander_item'):
            continue
        cid = order.commander_iid
        commander = by_id.get(cid)
        if commander is None or not commander.get('is_commander'):
            raise ValueError('candidate commander unavailable')
        args = order.args
        if order.method == 'equip_commander_item':
            inventory = commander.get('combat_inventory') or {}
            if inventory.get('known') is not True or inventory.get('turn') != turn:
                raise ValueError('current equipment evidence required')
            slot, item = args.get('slot'), args.get('item_id')
            if type(slot) is not int or slot < 0 or type(item) is not int or not 0 < item < 65535:
                raise ValueError('invalid proposed equipment slot or item')
            worn = {int(k): v for k, v in (inventory.get('items_by_slot') or {}).items()}
            if slot in worn:
                raise ValueError('proposed equipment slot already occupied')
            worn[slot] = item
            commander['combat_inventory'] = {**inventory, 'items_by_slot': worn}
        elif order.method == 'muster':
            sid = args['squad_id']
            if sid in leaders and leaders[sid] != cid:
                raise ValueError('destination squad led by another commander')
            for iid in args['unit_ids']:
                unit = by_id[iid]
                if unit.get('is_commander') or unit.get('province') != commander.get('province'):
                    raise ValueError('transfer requires soldiers in commander province')
                unit['squad_id'] = sid
            leaders[sid] = cid
        elif order.method == 'script_spell':
            slot, spell_id = args.get('slot'), args.get('spell_id')
            if type(slot) is not int or not 0 <= slot < 5:
                raise ValueError('specific spell slot must be in 0..4')
            if type(spell_id) is not int or not 1 <= spell_id <= 65535:
                raise ValueError('specific spell requires a positive 16-bit ID')
            setup = deepcopy(commander_setup.get(cid) or {})
            spells = dict(setup.get('specific_spell_slots') or {})
            spells[slot] = spell_id
            if 'specific_spell_slot_words' in setup:
                words = list(setup['specific_spell_slot_words'])
                if len(words) != 5:
                    raise ValueError('five native specific-spell words required')
                words[slot] = spell_id
                setup['specific_spell_slot_words'] = words
            setup['specific_spell_slots'] = spells
            commander_setup[cid] = setup
        elif order.method == 'script_commander':
            commander_setup[cid] = {**(commander_setup.get(cid) or {}),
                                    **{k: v for k, v in args.items() if k in ('order', 'target', 'x', 'y')}}
        else:
            sid = by_id[args['unit_id']].get('squad_id')
            if sid is None or leaders.get(sid) != cid:
                raise ValueError('script commander does not lead target squad')
            squad_setup[sid] = {**(squad_setup.get(sid) or {}),
                                **{k: v for k, v in args.items() if k in ('order', 'target', 'formation', 'x', 'y')}}
    for unit in rows:
        is_commander = unit.get('is_commander')
        sid = unit.get('squad_id')
        cid = unit['instance_id'] if is_commander else leaders.get(sid)
        unit['leader_id'] = None if is_commander else cid
        unit['combat_setup'] = dict(turn=turn, commander=commander_setup.get(cid),
                                    squad=None if is_commander else squad_setup.get(sid))
    return rows


def snapshot(commanders, *, turn, orders_bytes=None):
    """Current player orders, never opponent replay data or guessed defaults."""
    from dominions.formats import decode_2h as D

    if type(turn) is not int or turn < 0:
        raise ValueError('current turn required')
    result = dict(turn=turn, commanders={}, squads={})
    def descriptor(record, squad=False):
        values = {}
        placement = getattr(record, 'placement', None)
        if placement is not None and len(placement) == 2:
            values.update(x=placement[0], y=placement[1])
        tables = [('order', D.BATTLE_ORDERS), ('target', D.TARGETS)]
        if squad:
            tables.append(('formation', D.FORMATIONS))
        for name, table in tables:
            code = getattr(record, name, None)
            if code in table:
                values[name] = table[code]
        return values or None
    for commander in commanders:
        cid = commander.instance_id
        if cid in result['commanders']:
            raise ValueError('duplicate native commander')
        result['commanders'][cid] = descriptor(commander)
        if orders_bytes is not None:
            from dominions.formats.battle_spell_slots import read_slots

            words = read_slots(orders_bytes, commander)
            setup = result['commanders'][cid] or {}
            setup['specific_spell_slot_words'] = words
            setup['specific_spell_slots'] = {i: spell for i, spell in enumerate(words) if 0 < spell < 65535}
            result['commanders'][cid] = setup
        for squad in commander.squads:
            sid = squad.squad_id
            if sid in result['squads']:
                # A squad is led by exactly one commander (Dom6 manual, Army Setup: "the
                # maximum number of squads in an army is five times the number of
                # commanders"), so a second claim is a decode fault, never a game state.
                raise ValueError(
                    f'duplicate native squad {sid:#010x}: commander {cid} also claims it')
            result['squads'][sid] = descriptor(squad, True)
    return result
