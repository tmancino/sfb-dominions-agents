"""Current remote-search candidates from public Dom6 single-path search effects.

Range, target serialization, native payment/effect and completed-coverage updates
are not verified by this module. Candidates cannot issue orders until those
adapters exist; their economic opportunity remains visible instead of discarded.
"""
import sqlite3
from pathlib import Path

from dominions.agent.research_state import observed_levels, observed_mage_paths
from dominions.agent.site_search_strategy import income_value, policy
from dominions.agent.tactics import site_search

PATHS = 'FAWESDNGBH'
GEMS = ('fire', 'air', 'water', 'earth', 'astral', 'death', 'nature', 'glamour', 'blood')


def catalog(db):
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute('SELECT s.id,s.name,s.school,s.researchlevel,s.path1,s.pathlevel1,'
                            's.path2,s.pathlevel2,s.gemcost,e.raw_argument FROM spells s '
                            'JOIN effects_spells e ON e.record_id=s.effect_record_id '
                            'WHERE e.effect_number="48" AND e.ritual="1"').fetchall()
    result = []
    for row in rows:
        index = int(row['raw_argument'])
        if not 0 <= index < len(PATHS):
            continue  # Multi-path and all-path effect codes need separate verification.
        required = {}
        for slot in (1, 2):
            path, level = int(row[f'path{slot}']), int(row[f'pathlevel{slot}'])
            if level > 0:
                required[PATHS[path]] = level
        primary = int(row['path1'])
        if not 0 <= primary < len(GEMS):
            continue
        result.append({'spell_id': int(row['id']), 'name': row['name'], 'search_path': PATHS[index],
                       'paths': required, 'school': int(row['school']), 'level': int(row['researchlevel']),
                       'gem_path': GEMS[primary], 'gem_cost': int(row['gemcost'])})
    return result


def candidates(obs, db, attempts, *, table=None, facts=None, parameters=None):
    settings = policy(parameters)
    levels = observed_levels(obs)
    units = {u['instance_id']: u for u in obs.units}
    labs = {p['province_id'] for p in obs.provinces if p.get('owner') == obs.nation_id
            and p.get('has_lab') and not p.get('under_siege')}
    casters = [(iid, paths) for iid, paths in observed_mage_paths(obs)
               if units[iid].get('current_hp', 0) > 0 and units[iid].get('province') in labs]
    gems = (obs.nation_state or {}).get('gem_stock_by_path') or {}
    result = []
    for recipe in catalog(db):
        eligible = [iid for iid, paths in casters
                    if all(paths.get(path, 0) >= level for path, level in recipe['paths'].items())]
        if not eligible:
            continue
        for province in obs.provinces:
            if province.get('owner') != obs.nation_id:
                continue
            pid = province['province_id']
            search = {recipe['search_path']: 4}
            discovery = site_search.expected_find(site_search.terrain_of(province), search,
                seen=site_search.seen_gems(province, facts or {}, search), table=table,
                attempted=attempts.get(pid, {}))
            gross = income_value(discovery, obs.turn, parameters=settings)['gross_value']
            if gross <= 0:
                continue
            blockers = ['native remote target/payment/effect adapter unverified', 'ritual range eligibility unverified']
            if levels.get(recipe['school'], -1) < recipe['level']:
                blockers.append('research incomplete')
            if gems.get(recipe['gem_path'], 0) < recipe['gem_cost']:
                blockers.append('insufficient casting gems')
            result.append({**recipe, 'turn': obs.turn, 'province': pid, 'eligible_casters': eligible,
                           'gross_value': gross, 'gem_opportunity_cost': recipe['gem_cost'] * settings['gem_gold'],
                           'net_before_mage_turn': gross - recipe['gem_cost'] * settings['gem_gold'],
                           'discovery': discovery, 'blockers': blockers, 'executable': False,
                           'coverage_scope': 'level1-4 prior; complete native coverage not asserted'})
    return sorted(result, key=lambda row: (-row['net_before_mage_turn'], row['province'], row['spell_id']))
