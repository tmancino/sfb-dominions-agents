"""Export complete fixed-recipe batches after rechecking archived native evidence."""
import hashlib
import json
from pathlib import Path

from dominions.arena.battle_action_features import SCRIPT_SCHEMA, features
from dominions.arena.combat_pairs import verified_object
from dominions.arena.multi_runner import verified_environment, verify
from dominions.arena.native_pd import evidence as pd_evidence
from dominions.arena.native_pd import verify_roster


def validate_design(design, record, staged, profile):
    if record['requested'] != design['profiles'][profile]:
        raise ValueError('requested action differs from fixed recipe')
    expected = design['defender']
    if (staged['nation'] != expected['nation'] or staged['units'] != expected['mix']
            or staged['province_defense'] != expected['pd']
            or staged.get('population_type') != expected.get('population_type')
            or staged.get('controlled_script') is not True or staged.get('stationary') is not True
            or sorted(sum(n for _, n in g['mix']) for g in staged['defender_groups'])
            != sorted(expected['groups'])):
        raise ValueError('staged defender differs from fixed design')


def rules_provenance(design, db):
    current = hashlib.sha256(Path(db).read_bytes()).hexdigest()
    execution = design.get('gamedata_sha256')
    if execution is not None and execution != current:
        raise ValueError('execution rules hash differs from verification database')
    return {'verification_rules_sha256': current,
            'execution_rules_sha256': execution,
            'limitation': None if execution is not None else
            'original recipe design did not pin execution rules hash'}


def build(folder, db, *, replicates):
    if type(replicates) is not int or replicates < 1:
        raise ValueError('explicit positive replicate count required')
    root = Path(folder).resolve()
    design_path, results_path = root/'design.json', root/'results.json'
    design, results = (json.loads(p.read_text()) for p in (design_path, results_path))
    rules = rules_provenance(design, db)
    expected = {(profile, rep) for profile in design['profiles'] for rep in range(replicates)}
    pairs = [(r['profile'], r['rep']) for r in results]
    if len(pairs) != len(set(pairs)) or set(pairs) != expected:
        raise ValueError('incomplete or duplicate fixed-recipe batch')
    audit = json.loads((root/'source-audit.json').read_text())
    if audit.get('unchanged') is not True:
        raise ValueError('source audit failed')
    source_hashes = {Path(name).name: digest for name, digest in audit['hashes'].items()}
    rows = []
    for row in results:
        capture = Path(row['capture']).resolve()
        if root not in capture.parents:
            raise ValueError('capture outside experiment')
        record_path = capture/'multi-arena.json'
        record = json.loads(record_path.read_text())
        if record['source_hashes'] != source_hashes:
            raise ValueError('capture source differs from audited source')
        report = verify(capture, db)
        checks = [report[k] for k in ('identities_match', 'requested_mapping_match', 'scripts_match')]
        checks += [report['opponent'][k] for k in (
            'groups_match', 'base_leadership_valid', 'composition_match',
            'controlled_script_match', 'pd_match', 'direction_match')]
        if not all(checks):
            raise ValueError('native recipe fidelity failed')
        _, staged_bytes = verified_object(capture, record['pre'], 'pre/arena_stage.json')
        staged = json.loads(staged_bytes)['theirs']
        validate_design(design, record, staged, row['profile'])
        _, debug = verified_object(capture, record['post'], 'post/teacher_engine_debug.txt')
        native_pd = pd_evidence(debug, record['target'], staged['nation'],
                                staged['province_defense'])
        expected_pd = design['defender'].get('pd_roster')
        if expected_pd is not None:
            verify_roster(native_pd, expected_pd)
        native_pd['predeclared_roster_checked'] = expected_pd is not None
        winner = report['opponent']['winner_nation']
        if winner not in (60, staged['nation']):
            raise ValueError('winner outside staged nations')
        rows.append({
            'capture': str(capture), 'profile': row['profile'], 'replicate': row['rep'],
            'split_group': f"game:{report['game_id']}",
            'source_master_sha256': record['source_hashes']['ftherlnd'],
            'action_features': features(record['requested'], schema=SCRIPT_SCHEMA),
            'action_schema': SCRIPT_SCHEMA,
            'scenario': {'defender': staged, 'intel_case': None,
                         'visibility': 'explicit simulation assumptions, not live observations',
                         'scope': design['scope']},
            'simulator_evidence': {'pd_creation': native_pd,
                                   'environment': verified_environment(capture, record, db)},
            'labels': {'battle_won': winner == 60, 'casualties': report['casualties']['groups']},
            'provenance': {
                'design_sha256': hashlib.sha256(design_path.read_bytes()).hexdigest(),
                'results_sha256': hashlib.sha256(results_path.read_bytes()).hexdigest(),
                'capture_sha256': hashlib.sha256(record_path.read_bytes()).hexdigest(),
                **rules,
                'pre': record['pre'], 'post': record['post'],
            },
            'live_ready': False,
        })
    return rows
