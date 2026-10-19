"""Offline current-deployment sensitivity experiments; never live attack authority."""
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from dominions.arena.battle_arena import Stack, stage
from dominions.arena.battle_arena import defender_groups as validate_groups
from dominions.arena.deployment_recipe import mixed_baseline
from dominions.arena.intel_scenarios import build
from dominions.arena.multi_force import leadership_preflight
from dominions.arena.multi_runner import run as fight
from dominions.arena.multi_runner import verify


def prepare(obs, plan, *, additions, provenance, enemy_leader, province_defense, db, enemy_groups=None):
    """Pure read-only preparation from current player state and explicit assumptions."""
    if obs.nation_id != 60:
        raise ValueError('current native adapter supports Middle Age Ulm only')
    if type(province_defense) is not int or not 0 <= province_defense <= 125:
        raise ValueError('explicit province defense must be 0..125')
    own = mixed_baseline(obs, plan)
    from dominions.arena.discipline_squads import build as discipline_recipes

    groups = [{'leader_type': r['leader_type'],
               'mix': [pair for squad in r['squads'] for pair in squad['mix']]}
              for r in own['recipes']]
    own['recipes'] = discipline_recipes(groups, db)
    for index, recipe in enumerate(own['recipes']):
        recipe['y'] = 3 + index
        for squad in recipe['squads']:
            squad['y'] += index * 16
    own['assumptions'] = 'Proposed leader assignment with separate discipline classes; generic fresh units, no campaign HP/XP/equipment reconstruction.'
    cases = build(obs, plan['destination'], turn=plan['turn'], additions=additions,
                  provenance=provenance)
    if any(c.nation in (0,60) for c in cases):
        raise ValueError('requires another national defender')
    leadership_preflight(own['recipes'], db)
    if enemy_groups is not None and len(enemy_groups) != len(cases):
        raise ValueError('one defender grouping required per scenario')
    prepared_groups = []
    for index, case in enumerate(cases):
        groups = validate_groups(Stack('defender', list(case.units), leader=enemy_leader,
                                       nation=case.nation, province_defense=province_defense,
                                       stationary=True, controlled_script=True,
                                       defender_groups=([] if not case.units else None) if enemy_groups is None else enemy_groups[index]))
        leadership_preflight([{'leader_type': g['leader_type'],
                               'squads': [{'mix': g['mix']}]} for g in groups], db)
        prepared_groups.append(groups)
    mix = Counter()
    for recipe in own['recipes']:
        for squad in recipe['squads']:
            mix.update(dict(squad['mix']))
    return {'deployment': own, 'cases': [asdict(c) for c in cases],
            'enemy_units': [list(c.units) for c in cases], 'own_mix': sorted(mix.items()),
            'enemy_leader': enemy_leader, 'province_defense': province_defense,
            'enemy_groups': prepared_groups,
            'environment_reconstruction': {
                'staged_terrain_mask': cases[0].terrain if cases[0].terrain is not None else 0,
                'observed_scales_applied': False,
                'observed_terrain_applied': cases[0].terrain is not None,
                'scope': 'observed terrain emitted to map when known; unknown terrain defaults to plains; scales not reconstructed'},
            'live_ready': False, 'scope': 'Unweighted generic-unit sensitivity cases; known observed terrain or assumed plains, explicit defender commander and PD, controlled attack-closest defender scripts.'}


def run(obs, plan, *, additions, provenance, enemy_leader, province_defense,
        db, binary, root, replicates=2, enemy_groups=None):
    """Prepare, stage, host and verify; preserve incremental evidence on failure."""
    from dominions.gym.env import NativeEngine

    if type(replicates) is not int or replicates < 1:
        raise ValueError('positive integer replicate count required')
    manifest = prepare(obs, plan, additions=additions, provenance=provenance,
                       enemy_leader=enemy_leader, province_defense=province_defense, db=db,
                       enemy_groups=enemy_groups)
    manifest['hashes'] = {name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                          for name,p in [('engine',binary),('gamedata',db)]}
    manifest['replicates'] = replicates
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    (root/'inputs.json').write_text(json.dumps(manifest, indent=2))
    engine = NativeEngine(install_dir=Path(binary).parent, binary=Path(binary).name, debug_level=3)
    rows = []
    recipes = manifest['deployment']['recipes']
    for index, case in enumerate(manifest['cases']):
        source = stage(root/f'stage{index}', f'deploy_{uuid4().hex[:12]}',
                       Stack('ours', manifest['own_mix'], leaders=[r['leader_type'] for r in recipes]),
                       Stack('defender', manifest['enemy_units'][index], leader=enemy_leader,
                             nation=case['nation'], stationary=True, province_defense=province_defense,
                             controlled_script=True, assemble_defender=True, defender_groups=manifest['enemy_groups'][index]), Path(db), engine=Path(binary),
                       target_terrain=manifest['environment_reconstruction']['staged_terrain_mask'])
        for rep in range(replicates):
            capture = root/f'case{index}_rep{rep}'
            fight(source, recipes, db=db, engine=engine, root=capture)
            report = verify(capture, db)
            checks = [report[k] for k in ('identities_match','requested_mapping_match','scripts_match')]
            checks += [report['opponent'][k] for k in ('groups_match','base_leadership_valid','composition_match',
                       'controlled_script_match','pd_match','direction_match')]
            rows.append({'case': index, 'replicate': rep, 'capture': str(capture),
                         'verified': all(checks), 'report': report})
            (root/'results.json').write_text(json.dumps({'rows': rows, 'live_ready': False}, indent=2))
            if not all(checks):
                raise ValueError('native scenario fidelity failed; inspect preserved evidence')
    from dominions.arena.scenario_distribution import summarize

    (root/'distribution.json').write_text(json.dumps(summarize(rows), indent=2))
    return rows
