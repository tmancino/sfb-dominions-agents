"""Reproducible native matchup collection for model development.

Explicit scripts and leaders are required. Independent defender scripts remain
native defaults; national defenders require controlled scripts. These are not live-policy evals.
"""
import hashlib
import json
from pathlib import Path


def cases(unit_types, *, count=10, repeats=10):
    """Ordered matrix includes self matches and both attack directions."""
    types = list(unit_types)
    if not types or len(set(types)) != len(types):
        raise ValueError('nonempty unique unit types required')
    if any(type(x) is not int or x <= 0 for x in [*types, count, repeats]):
        raise ValueError('positive integer types, count and repeats required')
    return [dict(attacker_type=a, defender_type=b, count=count, repeats=repeats)
            for a in types for b in types]


def asymmetric_cases(unit_types, count_pairs, *, repeats=10):
    """Ordered type matchups at explicit attacker/defender soldier counts.

    Existing count remains the attacker casualty denominator. Leadership and
    complete recipes must still be supplied and checked during collection.
    """
    pairs = list(count_pairs)
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError('nonempty attacker/defender count pairs required')
    if any(type(n) is not int or n <= 0 for pair in pairs for n in pair):
        raise ValueError('positive integer army counts required')
    if len({tuple(pair) for pair in pairs}) != len(pairs):
        raise ValueError('duplicate count pairs')
    types = list(unit_types)
    return [{**case, 'defender_count': defender}
            for attacker, defender in pairs
            for case in cases(types, count=attacker, repeats=repeats)]


def composition(case, side):
    """Full soldier composition; scalar type is only a legacy representative."""
    if side not in ('attacker', 'defender'):
        raise ValueError('invalid army side')
    mix = case.get(side + '_mix', [(case[side + '_type'],
        case.get('defender_count', case['count']) if side == 'defender' else case['count'])])
    # An explicit national PD-only province has zero standing soldiers.
    # Leave the actual PD roster to the native engine, rather than substituting
    # spawned mobile troops with different combat roles and behavior.
    pd = case.get('province_defense')
    if (side == 'defender' and mix == []
            and type(case.get('defender_count')) is int and case['defender_count'] == 0
            and type(case.get('defender_nation')) is int and case['defender_nation'] > 0
            and type(pd) is int and 1 <= pd <= 125):
        return []
    if not mix or any(len(pair) != 2 or any(type(v) is not int or v <= 0 for v in pair)
                      for pair in mix):
        raise ValueError('positive integer unit/count pairs required')
    if len({pair[0] for pair in mix}) != len(mix):
        raise ValueError('duplicate unit types in army')
    expected = case.get('defender_count', case['count']) if side == 'defender' else case['count']
    if sum(n for _, n in mix) != expected:
        raise ValueError('army count disagrees with composition')
    return sorted((t, n) for t, n in mix)


def mixed_cases(armies, *, repeats=10):
    """Ordered full-composition matrix; leadership/scripts are supplied separately."""
    if type(repeats) is not int or repeats <= 0:
        raise ValueError('positive integer repeats required')
    normalized = []
    for army in armies:
        army = list(army)
        if not army or any(len(p) != 2 or any(type(v) is not int or v <= 0 for v in p)
                           for p in army):
            raise ValueError('positive integer unit/count pairs required')
        row = dict(attacker_type=army[0][0], count=sum(n for _, n in army), attacker_mix=army)
        normalized.append(composition(row, 'attacker'))
    if not normalized or len({tuple(a) for a in normalized}) != len(normalized):
        raise ValueError('nonempty unique army compositions required')
    return [dict(attacker_type=a[0][0], defender_type=b[0][0],
                 attacker_mix=a, defender_mix=b, count=sum(n for _, n in a),
                 defender_count=sum(n for _, n in b), repeats=repeats)
            for a in normalized for b in normalized]


def family_key(case):
    """Unordered troop-type composition pair, ignoring counts and scripts.

    Groups reversed directions, changed ratios and scaled armies together.
    This is a composition-family holdout, not an unseen-unit or campaign split;
    independently enforce source-state separation when combining corpora.
    """
    return tuple(sorted(tuple(t for t, _ in composition(case, side))
                        for side in ('attacker', 'defender')))


def _pd_only_case(case):
    """Recognize the explicit native-PD-only fixture shape."""
    return (
        type(case.get('defender_nation')) is int
        and case['defender_nation'] > 0
        and type(case.get('province_defense')) is int
        and 1 <= case['province_defense'] <= 125
        and type(case.get('defender_count')) is int
        and case['defender_count'] == 0
        and case.get('defender_mix') == []
        and case.get('defender_groups') == []
    )


def split(cases_, heldout_types):
    """Hold out every matchup containing a focal troop type on either side.

    Shared support commanders are allowed; this is a focal-troop holdout, not
    a claim that every participant type is disjoint. Repetitions stay together.
    """
    heldout = set(heldout_types)
    train, test = [], []
    for case in cases_:
        target = test if heldout.intersection(
            {t for side in ('attacker', 'defender') for t, _ in composition(case, side)}) else train
        target.append(case)
    if not train or not test:
        raise ValueError('holdout must produce nonempty train and test sets')
    return train, test


def rejection_reasons(verification, case=None):
    """Name unsupported or failed collection checks without relaxing acceptance."""
    own = ('identities_match', 'requested_mapping_match', 'scripts_match')
    enemy = ('groups_match', 'base_leadership_valid', 'composition_match', 'direction_match')
    case = case or {}
    if case.get('province_defense') is not None:
        enemy += ('pd_match',)
    pd_only = _pd_only_case(case)
    if case.get('defender_nation') is not None and not pd_only:
        enemy += ('controlled_script_match',)
    return ([k for k in own if verification.get(k) is not True]
            + ['opponent.' + k for k in enemy
               if verification.get('opponent', {}).get(k) is not True])


def accepted(verification, case=None):
    """Check requested setup claims; retain raw verifier flags."""
    return not rejection_reasons(verification, case)


def defender_stack(case, leader, db):
    """Validate all defender groups before provisioning a native source game."""
    from dominions.arena.battle_arena import Stack, defender_groups
    from dominions.arena.multi_force import leadership_preflight

    pd = case.get('province_defense')
    if pd is not None and (type(pd) is not int or not 0 <= pd <= 125):
        raise ValueError('province_defense must be an integer from 0 to 125 or unspecified')
    units = composition(case, 'defender')
    pd_only = _pd_only_case(case)
    stack = Stack('matrix defender', units,
                  leader=leader, nation=case.get('defender_nation'),
                  stationary=case.get('defender_nation') is not None,
                  province_defense=pd,
                  # Native generated PD has no local commander to script.  A
                  # national stack with standing troops retains the explicit
                  # controlled baseline; the PD-only case deliberately uses
                  # native default defender behavior.
                  controlled_script=(case.get('defender_nation') is not None and not pd_only),
                  defender_groups=([] if pd_only else case.get('defender_groups')))
    groups = defender_groups(stack)
    leadership_preflight([{'leader_type': g['leader_type'], 'squads': [{'mix': g['mix']}]}
                          for g in groups], db)
    return stack


def collect(case, requested, *, defender_leader, root, game_name, db, binary,
            source_host_wait=20, source_server_port=16600):
    """Stage one matchup, archive each repetition, fail on verification mismatch.

    Caller supplies the full attacker formation (including appropriate ranged
    orders and typed leaders). Existing output roots are never overwritten.
    """
    from collections import Counter

    from dominions.arena.battle_arena import Stack, stage
    from dominions.arena.game_factory import validate_source_startup
    from dominions.arena.multi_force import leadership_preflight
    from dominions.arena.multi_runner import run, verify
    from dominions.gym.env import NativeEngine

    validate_source_startup(source_host_wait, source_server_port)
    cases([case['attacker_type']] if case['attacker_type'] == case['defender_type']
          else [case['attacker_type'], case['defender_type']],
          count=case['count'], repeats=case['repeats'])
    defender_count = case.get('defender_count', case['count'])
    pd_only = _pd_only_case(case)
    if type(defender_count) is not int or (defender_count <= 0 and not pd_only):
        raise ValueError('positive integer defender count required')
    mix = Counter()
    for leader in requested:
        for squad in leader['squads']:
            for unit, count in squad['mix']:
                if type(count) is not int or count <= 0:
                    raise ValueError('positive integer squad count required')
                mix[unit] += count
    attacker_mix = composition(case, 'attacker')
    enemy_stack = defender_stack(case, defender_leader, db)
    if mix != Counter(dict(attacker_mix)):
        raise ValueError('requested army does not match matrix case')
    leadership_preflight(requested, db)
    loadouts = {}
    seen_loadouts = {}
    for recipe in requested:
        lid = recipe['leader_type']
        items = recipe.get('items', [])
        if lid in seen_loadouts and seen_loadouts[lid] != items:
            raise ValueError('distinct loadouts for duplicate leader types are not yet supported')
        seen_loadouts[lid] = items
        if 'items' in recipe:
            loadouts[lid] = items
    root, db, binary = Path(root), Path(db), Path(binary)
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(case=case, requested=requested, defender_leader=defender_leader,
                    source_startup=dict(host_wait=source_host_wait, server_port=source_server_port),
                    db_sha256=hashlib.sha256(db.read_bytes()).hexdigest(),
                    binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    scope=('national defender, stationary controlled scripts' if case.get('defender_nation') is not None
                           else 'independent defender, native default defender scripts'),
                    live_ready=False, status='running', completed=[])

    def save():
        temporary = root / 'manifest.tmp'
        temporary.write_text(json.dumps(manifest, indent=2))
        temporary.replace(root / 'manifest.json')

    save()
    try:
        game = stage(root / 'stage', game_name,
                     Stack('matrix attacker', sorted(mix.items()),
                           leaders=[x['leader_type'] for x in requested], leader_items=loadouts),
                     enemy_stack, db, engine=binary,
                     source_host_wait=source_host_wait, source_server_port=source_server_port)
        engine = NativeEngine(install_dir=binary.parent, binary=binary.name, debug_level=3)
        for index in range(case['repeats']):
            dest = root / f'fight{index}'
            run(game, requested, db=db, engine=engine, root=dest)
            result = verify(dest, db)
            payload = json.dumps(result, indent=2)
            (dest / 'verification.json').write_text(payload)
            if not accepted(result, case):
                raise ValueError(f'matrix verification failed: {dest}; '
                                 f'checks={rejection_reasons(result, case)}')
            manifest['completed'].append(dict(capture=dest.name,
                verification_sha256=hashlib.sha256(payload.encode()).hexdigest()))
            save()
        manifest['status'] = 'complete'
    except Exception as error:
        manifest.update(status='failed', error=str(error))
        raise
    finally:
        save()
    return manifest


def verified_rows(root):
    """Load complete collection labels after checking manifest-bound verifiers.

    This checks archived collection attestations, not the full native replay.
    Raw captures remain necessary to independently reproduce their claims.
    """
    root = Path(root)
    raw_manifest = (root / 'manifest.json').read_bytes()
    manifest = json.loads(raw_manifest)
    case = manifest['case']
    completed = manifest['completed']
    if manifest['status'] != 'complete' or len(completed) != case['repeats']:
        raise ValueError('incomplete matrix collection')
    expected = {f'fight{i}' for i in range(case['repeats'])}
    if len({r['capture'] for r in completed}) != len(completed) or {
        r['capture'] for r in completed
    } != expected:
        raise ValueError('invalid or duplicate capture membership')
    rows = []
    for entry in completed:
        path = root / entry['capture'] / 'verification.json'
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry['verification_sha256']:
            raise ValueError('verification digest mismatch')
        verification = json.loads(payload)
        if not accepted(verification, case):
            raise ValueError('unverified matrix capture')
        winner = verification['opponent'].get('winner_nation')
        enemy_nation = case.get('defender_nation')
        enemy_nation = 0 if enemy_nation is None else enemy_nation
        if type(winner) is not int or winner not in (enemy_nation, 60):
            raise ValueError('unresolved matrix winner')
        soldiers = verification['casualties']['groups']['soldiers']
        if soldiers['total'] != case['count']:
            raise ValueError('matrix casualty denominator mismatch')
        rows.append(dict(
            attacker_type=case['attacker_type'], defender_type=case['defender_type'],
            count=case['count'], defender_count=case.get('defender_count', case['count']),
            composition_family=family_key(case),
            attacker_mix=composition(case, 'attacker'),
            defender_mix=composition(case, 'defender'),
            battle_won=winner == 60, defender_nation=enemy_nation,
            province_defense=case.get("province_defense"),
            own_casualties=soldiers,
            own_combat_casualties=verification['casualties'].get('combat_only', {}).get('groups', {}).get('soldiers'),
            capture=str(path.parent),
            verification_sha256=entry['verification_sha256'],
            manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),
            db_sha256=manifest['db_sha256'], binary_sha256=manifest['binary_sha256'],
            scope=manifest['scope'], live_ready=False,
        ))
    return rows
