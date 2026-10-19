"""Current mage support alternatives; combat pricing decides their value."""



def _agenda_metadata(obs, member_ids, *, plan=None, rows=None):
    """Return current nation-branch readiness without claiming a spell effect."""
    from dominions.agent.magic_research_agenda import evaluate, nation_plan

    plan = plan if plan is not None else nation_plan(obs.nation_id)
    if plan is None:
        return {'nation_plan': None, 'combat_branches': []}
    if rows is None:
        try:
            rows = {row['id']: row for row in evaluate(obs)}
        except (AttributeError, KeyError, TypeError):
            # Incomplete observation cannot establish readiness; keep the package
            # usable for combat pricing while reporting no ready branch.
            rows = {}
    branches = []
    for branch in plan['branches']:
        if branch.get('kind') != 'combat' or branch.get('objective') not in rows:
            continue
        row = rows[branch['objective']]
        eligible = set(row.get('eligible_casters') or ())
        branches.append({
            'id': branch['id'], 'objective': branch['objective'],
            'member_ids': sorted(set(member_ids) & eligible),
            'ready': bool(set(member_ids) & eligible) and bool(row.get('researched')) and not row.get('blockers'),
            'researched': bool(row.get('researched')),
            'choose_research': bool(row.get('choose_research')),
            'blockers': list(row.get('blockers') or []),
        })
    return {'nation_plan': plan['id'], 'combat_branches': branches}


def _undead_target(obs, target_province, gamedata_db):
    """Require current visible undead evidence before offering holy support."""
    if target_province is None:
        return False
    province = next((p for p in obs.provinces if p.get('province_id') == target_province), None)
    if province is None:
        return False
    reports = province.get('scout_message_reports') or []
    def explicit_undead_text(text):
        text = (text or '').lower().replace('almost undead', '')
        return any(word in text for word in ('undead', 'soulless', 'longdead', 'ghoul'))
    if any(explicit_undead_text(r.get('text')) and r.get('turn') == obs.turn for r in reports):
        return True
    visible = [u for u in obs.units if u.get('province') == target_province
               and u.get('nation') not in (None, obs.nation_id)]
    if not visible or not gamedata_db:
        return False
    import sqlite3
    try:
        with sqlite3.connect(gamedata_db) as db:
            rows = db.execute('SELECT id,undead FROM BaseU WHERE id IN (%s)' %
                              ','.join('?' for _ in visible),
                              [u.get('type_id') for u in visible]).fetchall()
    except (OSError, sqlite3.Error):
        return False
    return any(str(r[1] or '0') not in ('0', '') for r in rows)


def alternatives(obs, eligible, preferred, *, research_gold=8.0, absent_turns=3,
                 research_bonuses=None, max_packages=2, target_province=None,
                 gamedata_db=None, blocked_commanders=()):
    """Keep the ordinary force and offer individual or bounded mage packages.

    Three absent turns represent outward movement, combat duty, and return: a
    configurable opportunity-cost hypothesis, not an observed campaign duration.
    Eligibility (injuries, duties, province and orderability) belongs to caller.
    """
    if research_gold < 0 or absent_turns < 1 or type(max_packages) is not int or max_packages < 0:
        raise ValueError('nonnegative research price and positive absence required')
    preferred = set(preferred)
    eligible = set(eligible) - preferred
    undead_target = _undead_target(obs, target_province, gamedata_db)
    labs = {p['province_id'] for p in obs.provinces
            if p.get('owner') == obs.nation_id and p.get('has_lab') is True}
    result = []
    blocked_commanders = set(blocked_commanders)
    for u in obs.units:
        if (u.get('instance_id') not in eligible or u.get('instance_id') in blocked_commanders
                or u.get('nation') != obs.nation_id
                or not u.get('is_commander')):
            continue
        inventory = u.get('combat_inventory') or {}
        if inventory.get('known') is not True or inventory.get('turn') != obs.turn:
            continue
        paths = inventory.get('stored_magic_paths') or {}
        if any(type(v) is not int or v < 0 for v in paths.values()):
            continue
        # Pure priests are not battlefield mage support. A holy mage with another
        # current nonholy path remains eligible and is useful in a package.
        nonholy = any(paths.get(k, 0) > 0 for k in 'FAWESDNGB')
        holy = paths.get('H', 0)
        if not nonholy and not (undead_target and type(holy) is int and holy >= 1):
            continue
        items = inventory.get('items_by_slot') or {}
        bonus = (research_bonuses or {}).get(u['instance_id'], 0)
        # Owl Quill's +6 is native-verified; other item bonuses remain unmodeled.
        equipment_bonus = 6 if 322 in items.values() else 0
        points = (0 if not nonholy else
                  max(0, 5 + 2 * sum(v for k, v in paths.items() if k != 'H') + bonus + equipment_bonus))
        cost = (0.0 if not nonholy else
                points * research_gold * absent_turns if u.get('province') in labs else 0.0)
        result.append({'commander': u['instance_id'], 'member_ids': [u['instance_id']],
                       'research_cost': cost,
                       'absent_turns': absent_turns, 'research_points': points,
                       'turn': obs.turn, 'paths': paths, 'type_id': u.get('type_id'),
                       'items': items, 'resources': inventory.get('carried_resources') or {},
                       'research_bonus': bonus, 'equipment_research_bonus': equipment_bonus,
                       'basis': 'stored-path research plus known innate/Owl Quill bonus; active preaching assignments are filtered; other gear and return-route risk unmodeled'})
        if undead_target and holy >= 1:
            result[-1]['undead_support'] = True
            result[-1]['support_spell'] = 'Banishment'
            result[-1]['basis'] = 'current Holy path plus native undead target evidence; active preaching assignments are blocked'
    # Avoid spending every evaluation slot on identical-path individual researchers.
    distinct = {}
    for offer in sorted(result, key=lambda x: (x['research_cost'], x['commander'])):
        signature = (offer['type_id'], tuple(offer['paths'].get(k, 0) for k in 'FAWESDNGBH'),
                     tuple(sorted((str(k), v) for k, v in offer['items'].items())),
                     tuple(sorted(offer['resources'].items())))
        distinct.setdefault(signature, offer)
    individuals = list(distinct.values())
    try:
        from dominions.agent.magic_research_agenda import evaluate, nation_plan
        plan = nation_plan(obs.nation_id)
        agenda_rows = {row['id']: row for row in evaluate(obs)}
    except (AttributeError, KeyError, TypeError):
        plan, agenda_rows = None, {}
    for offer in individuals:
        offer['agenda'] = _agenda_metadata(obs, offer['member_ids'], plan=plan, rows=agenda_rows)
    if max_packages == 0 or len(result) < 2:
        return individuals

    # Build cumulative groups rather than all combinations. The caller's bound
    # remains the hard cap on live combat evaluations.
    packages = []
    ordered = sorted(result, key=lambda x: (x['research_cost'], x['commander']))
    import math
    from pathlib import Path

    from omegaconf import OmegaConf
    policy = OmegaConf.load(Path(__file__).resolve().parents[1] / 'configs/combat_support.yaml')
    source_provinces = {u.get('province') for u in obs.units if u.get('instance_id') in eligible}
    soldiers = sum(u.get('nation') == obs.nation_id and u.get('province') in source_provinces
                   and not u.get('is_commander') and not u.get('is_mount')
                   and u.get('current_hp', 0) > 0 for u in obs.units)
    researched = ((getattr(obs, 'nation_state', None) or {}).get('research_levels') or {}).get('levels') or {}
    high_school = max((int(v) for k, v in researched.items() if str(k) != '6'), default=0)
    density = policy.late_soldiers_per_mage if high_school >= policy.late_research_level else policy.soldiers_per_mage
    baseline = min(len(ordered), max(1, math.ceil(soldiers / density)))
    sizes = ([baseline] if baseline > 1 else []) + list(range(2, min(len(ordered), max_packages) + 1))
    sizes.append(len(ordered))
    for size in dict.fromkeys(sizes):
        members = ordered[:size]
        member_ids = [member['commander'] for member in members]
        agenda = _agenda_metadata(obs, member_ids, plan=plan, rows=agenda_rows)
        packages.append({
            'commander': member_ids[0],  # compatibility with the single-mage contract
            'member_ids': member_ids,
            'research_cost': sum(member['research_cost'] for member in members),
            'absent_turns': max(member['absent_turns'] for member in members),
            'research_points': sum(member['research_points'] for member in members),
            'turn': obs.turn, 'members': [dict(member) for member in members],
            'agenda': agenda,
            'package': True,
            'baseline_support': size == baseline,
            'baseline_requested': max(1, math.ceil(soldiers / density)),
            'army_soldiers': soldiers,
            'baseline_basis': 'tunable army-size/research policy; target-specific combat estimate still required',
            'undead_support': any(member.get('undead_support') for member in members),
            'support_spell': 'Banishment' if any(member.get('undead_support') for member in members) else None,
            'basis': 'bounded mage group; aggregate research opportunity cost; combat benefit requires current assessment',
        })
    return individuals + packages
