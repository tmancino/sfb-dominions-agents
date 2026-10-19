"""Current chassis acquisition options for the research thug catalog.

These are planner inputs, not purchase authorization. Equipment, effective magic,
mission return, and competing duties must be priced before selecting a build.
"""
from copy import deepcopy
from pathlib import Path

from dominions.agent.commander_completion import completion_turns
from dominions.agent.recipe_recruitment import planning_menus
from omegaconf import OmegaConf

CATALOG = Path(__file__).resolve().parents[1] / 'configs' / 'thug_candidates.yaml'


def availability(obs, catalog, *, menus, points):
    """Recompute owned and recruitable chassis; never double-buy a queued leader.

    A paired build requires the caller to combine sufficient acquisition options.
    Gold below is the chassis price only, not the price of the equipped build.
    """
    builders = {iid for project in (getattr(obs, 'nation_state', None) or {}).get('fort_projects', [])
                for iid in project.get('builder_ids', [])}
    rows = []
    for recipe in catalog['candidates']:
        types = recipe.get('leader_type_candidates', [recipe.get('leader_type')])
        options = []
        for unit in getattr(obs, 'units', []):
            if (unit.get('nation') == obs.nation_id and unit.get('type_id') in types
                    and unit.get('is_commander') is True and not unit.get('is_mount')
                    and unit.get('current_hp', 0) > 0):
                options.append({'source': 'owned', 'commander_id': unit['instance_id'],
                                'type_id': unit['type_id'], 'province': unit['province'],
                                'ready_turn': None if unit['instance_id'] in builders else obs.turn,
                                'reassignment_blockers': ['active_fort_construction']
                                    if unit['instance_id'] in builders else [],
                                'acquisition_gold': 0,
                                'condition': deepcopy(unit),
                                'remaining_checks': ['available_for_reassignment']})
        if points.get('turn') == obs.turn:
            for province in getattr(obs, 'provinces', []):
                pid = province['province_id']
                if (province.get('owner') != obs.nation_id
                        or province.get('under_siege') or province.get('recruitment_blocked')
                        or type(province.get('unrest')) is not int
                        or province['unrest'] >= 100):
                    continue
                site = points.get('sites', {}).get(pid, {})
                work = site.get('queued_remaining_points')
                queued = site.get('queued_commander_types', [])
                if not isinstance(work, list) or len(queued) != len(work):
                    continue
                menu = menus.get('sites', {}).get(pid, {}) if menus.get('turn') == obs.turn else {}
                for uid in types:
                    matches = [i for i, value in enumerate(queued) if value == uid]
                    if matches:
                        ready = completion_turns(obs.turn, site.get('points_per_turn'), work,
                                                 carried_points=site.get('carried_points', 0))
                        if ready is not None:
                            for index in matches:
                                options.append({'source': 'queued', 'type_id': uid,
                                                'province': pid, 'queue_position': index,
                                                'ready_turn': ready[index], 'acquisition_gold': 0,
                                                'remaining_checks': ['completion_observed']})
                        continue
                    gold = menu.get(uid)
                    if type(gold) is not int or gold <= 0:
                        continue
                    required = points.get('types', {}).get(uid, {}).get('points')
                    # Queue insertion semantics are not append semantics. Only offer a
                    # fresh purchase at an empty queue until insertion is jointly priced.
                    if work:
                        continue
                    ready = completion_turns(obs.turn, site.get('points_per_turn'), [required],
                                             carried_points=site.get('carried_points', 0))
                    if ready is not None:
                        options.append({'source': 'recruit', 'type_id': uid, 'province': pid,
                                        'ready_turn': ready[0], 'acquisition_gold': gold,
                                        'remaining_checks': ['native_recruitment_legality',
                                                             'shared_budget_and_queue']})
        rows.append({'id': recipe['id'], 'turn': obs.turn, 'nation_id': obs.nation_id,
                     'required_leaders': recipe.get('leader_count', 1),
                     'recipe': deepcopy(recipe), 'acquisition_options': options,
                     'purchase_ready': False,
                     'remaining_checks': ['complete_equipment_and_resource_quote',
                                          'current_mission_net_return',
                                          'shared_allocation_and_execution'],
                     'unresolved_acquisition': [] if options else
                         ['no observed chassis or priced recruitment; summon access not resolved']})
    return rows


def refresh(obs, ctx):
    """Live planner hook: replace prior-turn inventory, including newly blocked options."""
    catalog = OmegaConf.to_container(OmegaConf.load(CATALOG), resolve=True)
    rows = availability(obs, catalog, menus=planning_menus(obs, ctx),
                        points=ctx.features.get('commander_recruitment_points') or {})
    db = ctx.features.get('gamedata_db')
    if db is not None:
        from dominions.agent.thug_equipment import requirements

        for row in rows:
            row['equipment_requirements'] = requirements(row['recipe'], db)
            annotate_owned_equipment(row)
    ctx.features['thug_availability'] = rows
    return rows


def annotate_owned_equipment(row):
    """Price only missing gear later; do not mistake existing equipment for a purchase."""
    from collections import Counter

    requirements = row.get('equipment_requirements', {})
    if not requirements.get('complete'):
        return
    count = row['required_leaders']
    needed = {item['item_id']: item['quantity'] // count for item in requirements['items']}
    for option in row['acquisition_options']:
        if option['source'] != 'owned':
            continue
        inventory = option['condition'].get('combat_inventory', {})
        if inventory.get('turn') != row['turn'] or inventory.get('known') is not True:
            option['equipment_status'] = 'unknown'
            option.pop('missing_items', None)
            continue
        worn = Counter(inventory['items_by_slot'].values())
        missing = {item: quantity - worn[item] for item, quantity in needed.items()
                   if worn[item] < quantity}
        option['missing_items'] = missing
        option['equipment_status'] = 'complete' if not missing else 'incomplete'
        # Gear completeness does not establish scripting, condition or mission value.
