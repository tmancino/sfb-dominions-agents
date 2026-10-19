"""Missing-commander completion candidates, not funded recruitment orders."""
from copy import deepcopy

from dominions.agent.commander_completion import completion_turns


def missing_leaders(obs, profiles, *, menus, points):
    """Use current local menus or observed queues to complete existing-troop recipes.

    Menus: {turn, sites: {province: {commander_type: gold}}}. Queued or
    uncertain work is deferred, never ignored. Matching queued leaders are not
    purchased again. Troops are not newly purchased.
    Alternatives can overlap and require objective utility and shared allocation.
    """
    if points.get('turn') != obs.turn:
        return []
    result = []
    for province in obs.provinces:
        pid = province['province_id']
        if (province.get('owner') != obs.nation_id or province.get('has_fort') is not True
                or type(province.get('unrest')) is not int or province['unrest'] >= 100
                or province.get('under_siege') or province.get('recruitment_blocked')):
            continue
        menu = menus.get('sites', {}).get(pid, {}) if menus.get('turn') == obs.turn else {}
        site = points.get('sites', {}).get(pid, {})
        work = site.get('queued_remaining_points')
        if not isinstance(work, list):
            continue
        units = [u for u in obs.units if u.get('nation') == obs.nation_id
                 and u.get('province') == pid and u.get('current_hp', 0) > 0
                 and not u.get('is_mount')]
        for profile in profiles:
            if profile.get('acquisition') != 'recruit' or not profile.get('escort_type'):
                continue
            if profile['nation_ids'] and obs.nation_id not in profile['nation_ids']:
                continue
            leader, count = profile['chassis_type'], profile['escort_min']
            if any(u.get('is_commander') and u.get('type_id') == leader for u in units):
                continue
            troops = sorted((u for u in units if not u.get('is_commander')
                             and u.get('type_id') == profile['escort_type']),
                            key=lambda u: (-u['current_hp'], u['instance_id']))
            if len(troops) < count:
                continue
            rule = points.get('types', {}).get(leader, {})
            position = None
            if work:
                queued = site.get('queued_commander_types', [])
                if (len(queued) != len(work) or leader not in queued
                        or any(points.get('types', {}).get(t, {}).get('points') != cost
                               for t, cost in zip(queued, work))):
                    continue
                position = queued.index(leader)
                price, source = 0, 'existing_queue'
                ready = completion_turns(obs.turn, site.get('points_per_turn'), work,
                                        carried_points=site.get('carried_points', 0))
            else:
                price, source = menu.get(leader), 'new_purchase'
                if type(price) is not int or price <= 0:
                    continue
                ready = completion_turns(obs.turn, site.get('points_per_turn'),
                                         [rule.get('points')], carried_points=site.get('carried_points', 0))
            if ready is None:
                continue
            ids = [u['instance_id'] for u in troops[:count]]
            if len(set(ids)) != len(ids):
                continue
            result.append({'profile': profile['id'], 'turn': obs.turn, 'province': pid,
                           'commander_type': leader, 'gold': price, 'ready_turn': ready[position if position is not None else 0],
                           'leader_source': source, 'queue_position': position,
                           'existing_troop_ids': ids,
                           'party_state': party_state(obs, ids),
                           'scope': 'completion candidate; utility, funds, commitments and typed assignment unverified'})
    return result


def party_state(obs, troop_ids):
    """Freeze current rider and linked mount condition for valuation matching.

    Missing affliction evidence stays None; it is not a healthy-unit claim.
    This snapshot neither predicts movement survival nor reserves the party.
    """
    selected = [u for u in obs.units if u.get('nation') == obs.nation_id
                and (u.get('instance_id') in troop_ids
                     or u.get('is_mount') and u.get('rider_iid') in troop_ids)]
    keys = ('instance_id', 'type_id', 'province', 'current_hp', 'full_hp',
            'is_mount', 'rider_iid', 'afflictions')
    return [deepcopy({key: u.get(key) for key in keys})
            for u in sorted(selected, key=lambda u: u['instance_id'])]


def planning_menus(obs, ctx):
    """Adapt existing turn-context offers; no new recruitment access is inferred.

    Local offers retain the harness's poptype-derived provenance. National fort
    offers are used at the capital only, matching existing recruitment behavior.
    These are planning menus, not native menu verification or spending authority.
    Conflicting prices for a type are omitted rather than selecting a cheap one.
    """
    capital = (getattr(obs, 'nation_state', None) or {}).get('capital_id')
    commanders = set(ctx.features.get('commander_types') or [])
    local = ctx.features.get('province_commanders') or {}
    sites = {}
    for province in getattr(obs, 'provinces', []):
        pid = province.get('province_id')
        if (type(pid) is not int or province.get('owner') != obs.nation_id
                or province.get('has_fort') is not True or province.get('untagged')
                or province.get('under_siege') or province.get('recruitment_blocked')):
            continue
        offers = list(local.get(pid, local.get(str(pid), [])))
        if pid == capital:
            offers += [(uid, cost) for uid, cost in ctx.features.get('recruitable', [])
                       if uid in commanders]
        prices = {}
        for uid, cost in offers:
            if type(uid) is int and type(cost) is int and uid > 0 and cost > 0:
                prices.setdefault(uid, set()).add(cost)
        sites[pid] = {uid: next(iter(values)) for uid, values in prices.items() if len(values) == 1}
    return {'turn': obs.turn, 'sites': sites,
            'scope': 'existing harness offers; candidate planning only, native access checks required'}
