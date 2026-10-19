"""Verified offline sensitivity datasets; assumptions never become live intel."""
import argparse
import hashlib
import json
from pathlib import Path

from dominions.arena.battle_action_features import SCRIPT_SCHEMA, features
from dominions.arena.combat_pairs import verified_object
from dominions.arena.multi_runner import verified_environment, verify
from dominions.arena.native_pd import evidence as pd_evidence

SCHEMA = 'experimental_scenario_action_dataset_v2'


def validate_case(manifest, index, staged):
    expected = {
        'nation': manifest['cases'][index]['nation'],
        'units': manifest['enemy_units'][index],
        'province_defense': manifest['province_defense'],
        'defender_groups': manifest['enemy_groups'][index],
        'controlled_script': True,
        'stationary': True,
    }
    if any(staged.get(k) != v for k, v in expected.items()):
        raise ValueError('scenario declaration differs from archived staged defender')


def validate_environment(manifest, case, native):
    """A reconstruction claim must agree with both intel and archived native state."""
    declared = manifest.get('environment_reconstruction') or {}
    if 'staged_terrain_mask' in declared:
        expected = declared['staged_terrain_mask']
        if type(expected) is not int or expected < 0 or native.get('terrain') != expected:
            raise ValueError('scenario terrain differs from verified native environment')
    if declared.get('observed_terrain_applied'):
        if type(case.get('terrain')) is not int or case['terrain'] != native.get('terrain'):
            raise ValueError('observed terrain reconstruction claim is false')


def build(folder, db):
    root = Path(folder).resolve()
    manifest_path = root / 'inputs.json'
    manifest = json.loads(manifest_path.read_text())
    if hashlib.sha256(Path(db).read_bytes()).hexdigest() != manifest['hashes']['gamedata']:
        raise ValueError('scenario rules database hash mismatch')
    rows = []
    for index, case in enumerate(manifest['cases']):
        for replicate in range(manifest['replicates']):
            capture = root / f'case{index}_rep{replicate}'
            path = capture / 'multi-arena.json'
            record = json.loads(path.read_text())
            report = verify(capture, db)
            checks = [report[k] for k in (
                'identities_match', 'requested_mapping_match', 'scripts_match')]
            checks += [report['opponent'][k] for k in (
                'groups_match', 'base_leadership_valid', 'composition_match',
                'controlled_script_match', 'pd_match', 'direction_match')]
            if not all(checks):
                raise ValueError('unverified native scenario capture')
            _, staged_bytes = verified_object(capture, record['pre'], 'pre/arena_stage.json')
            staged = json.loads(staged_bytes)['theirs']
            validate_case(manifest, index, staged)
            _, debug = verified_object(capture, record['post'], 'post/teacher_engine_debug.txt')
            native_pd = pd_evidence(debug, record['target'], staged['nation'],
                                    staged['province_defense'])
            if record['requested'] != manifest['deployment']['recipes']:
                raise ValueError('scenario action differs from archived requested recipe')
            winner = report['opponent']['winner_nation']
            if winner not in (60, case['nation']):
                raise ValueError('scenario winner is not one of the staged nations')
            environment = verified_environment(capture, record, db)
            validate_environment(manifest, case, environment)
            rows.append({
                'capture': str(capture), 'case': index, 'replicate': replicate,
                'split_group': f"game:{report['game_id']}",
                'source_master_sha256': record['source_hashes']['ftherlnd'],
                'action_features': features(record['requested'], schema=SCRIPT_SCHEMA),
                'action_schema': SCRIPT_SCHEMA,
                'scenario': {
                    'visibility': 'explicit simulation assumptions, not live observations',
                    'defender': staged, 'intel_case': case,
                    'deployment_assumptions': manifest['deployment']['assumptions'],
                    'scope': manifest['scope'],
                    'environment_reconstruction': manifest.get('environment_reconstruction'),
                },
                'simulator_evidence': {'pd_creation': native_pd,
                                       'environment': environment},
                'labels': {'battle_won': winner == 60,
                           'casualties': report['casualties']['groups']},
                'provenance': {
                    'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    'capture_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'pre': record['pre'], 'post': record['post'],
                    'experiment_hashes': manifest['hashes'],
                },
                'live_ready': False,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiments', nargs='+', type=Path)
    parser.add_argument('--gamedata', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    rows = []
    seen = set()
    for experiment in args.experiments:
        for row in build(experiment, args.gamedata):
            digest = row['provenance']['capture_sha256']
            if digest not in seen:
                seen.add(digest)
                rows.append(row)
    summary = {'rows': len(rows), 'source_groups': len({r['split_group'] for r in rows}),
               'wins': sum(r['labels']['battle_won'] for r in rows),
               'scope': 'Conditional development scenarios; split by source game; no scenario probability weights.'}
    with args.out.open('x') as stream:
        json.dump({'schema': SCHEMA, 'summary': summary, 'rows': rows,
                   'promotion_allowed': False}, stream, indent=2)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
