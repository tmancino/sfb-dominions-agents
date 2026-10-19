"""Current-turn public auction metadata; not a promise of bid eligibility."""
from dominions.formats.mercenary_records import read_companies


def observe(data: bytes, turn: int) -> dict:
    try:
        companies = read_companies(data)
    except ValueError as exc:
        return {'turn': turn, 'status': 'unsupported', 'companies': None,
                'error': str(exc)}
    return {'turn': turn, 'status': 'decoded', 'companies': [
        {'slot': c.slot, 'name': c.name, 'commander_number': c.commander_number,
         'employer': c.employer, 'listed_price': c.listed_price,
         'contract_turns': c.contract_turns}
        for c in companies]}


def attach_rosters(auction: dict, commanders, records, mount_types) -> dict:
    """Attach current linked counts, keeping mounts separate from soldiers.

    Unknown commander linkage remains unknown. Company template quantities are
    not current troop counts: casualties can reduce the actual linked squad.
    """
    from collections import Counter
    from copy import deepcopy

    result = deepcopy(auction)
    for company in result.get('companies') or []:
        matches = [c for c in commanders if c.number == company['commander_number']]
        if len(matches) != 1:
            company['roster'] = {'status': 'unknown', 'reason': 'commander linkage not unique'}
            continue
        commander = matches[0]
        troops, mounts = Counter(), Counter()
        seen = set()
        combatants = []
        for unit in records:
            if (unit.instance_id in seen or unit.instance_id == commander.instance_id
                    or unit.squad_id not in commander.led_squads
                    or not 0 < unit.current_hp < 2000):
                continue
            seen.add(unit.instance_id)
            combatants.append({'instance_id': unit.instance_id, 'type_id': unit.type_id,
                               'current_hp': unit.current_hp,
                               'full_hp': getattr(unit, 'full_hp', None),
                               'is_commander': False, 'is_mount': unit.type_id in mount_types})
            (mounts if unit.type_id in mount_types else troops)[unit.type_id] += 1
        leader_records = [r for r in records if r.instance_id == commander.instance_id]
        if len(leader_records) == 1:
            leader = leader_records[0]
            combatants.append({'instance_id': leader.instance_id, 'type_id': leader.type_id,
                               'current_hp': leader.current_hp,
                               'full_hp': getattr(leader, 'full_hp', None),
                               'is_commander': True, 'is_mount': False,
                               'combat_inventory': {'turn': auction.get('turn'), 'known': False,
                                                    'reason': 'public inventory not verified'}})
        company['roster'] = {'status': 'linked', 'commander_type': commander.type_id,
                             'combatants': combatants,
                             'troops_by_type': dict(troops), 'mounts_by_type': dict(mounts)}
    return result


def expiring_offers(observation) -> list[dict]:
    """Current offers eligible for a new bid; cancellation is a separate action.

    Never reuse previous-turn auction data or infer availability from a missing
    contract field. Final destination and treasury checks belong to the env.
    """
    auction = (observation.nation_state or {}).get('mercenary_auction') or {}
    if auction.get('turn') != observation.turn or auction.get('status') != 'decoded':
        return []
    return [c for c in auction.get('companies') or []
            if type(c.get('contract_turns')) is int and 0 <= c['contract_turns'] <= 1
            and type(c.get('slot')) is int and 0 <= c['slot'] < 10
            and type(c.get('listed_price')) is int and c['listed_price'] >= 0]
