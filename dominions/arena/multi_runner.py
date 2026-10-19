"""Isolated native hosting for explicit multi-commander arena recipes."""
import hashlib
import json
import shutil
import time
from copy import deepcopy
from pathlib import Path

from dominions.arena.host_acceptance import require_no_order_rejection
from dominions.arena.multi_force import assemble, bind, leadership_preflight, research_preflight
from dominions.arena.teacher_actions import archive_sources


def environment_snapshot(observation, target):
    """Record observed conditions, not a claim of complete native equivalence."""
    province = next((p for p in observation.provinces if p["province_id"] == target), None)
    research = (getattr(observation, 'nation_state', {}) or {}).get('research_levels')
    if not (isinstance(research, dict) and research.get('turn') == observation.turn
            and research.get('nation_id') == getattr(observation, 'nation_id', None)):
        research = None
    return {
        "research_levels": deepcopy(research),
        "turn": observation.turn,
        "province": target,
        "terrain": (province or {}).get("terrain"),
        "scales": dict(province["scales"]) if province and province.get("scales") is not None else None,
        "scope": "observed pre-host target only; bless,global effects,equipment and XP not covered",
    }


def verified_environment(root, record, db):
    """Re-read archived arena conditions; never trust a copied summary as evidence."""
    from dominions.agent.perception import perceive
    from dominions.arena.combat_pairs import verified_object

    path, raw = verified_object(Path(root), record['pre'], 'pre/mid_ulm.trn')
    result = environment_snapshot(perceive(path, Path(db), 60, 'mid_ulm'), record['target'])
    return {**result, 'player_sha256': hashlib.sha256(raw).hexdigest(),
            'visibility': 'offline simulator observation; not live campaign intel'}


def run(source, requested, *, db, engine, root, target=2):
    """Clone an arena with empty commander slots, bind, assemble, seal and host.

    Source must be an offline staged arena. This is not a live campaign evaluator.
    Retain failure evidence; never automatically retry a changed host state.
    """
    from dominions.gym.env import DominionsEnv, HeadlessSealer

    started = time.monotonic()
    source, root = Path(source).resolve(), Path(root).resolve()
    if not (source / 'arena_stage.json').is_file():
        raise ValueError('multi runner requires a staged offline arena')
    if source == root or source in root.parents or root in source.parents:
        raise ValueError('experiment and source must be separate')
    leadership = leadership_preflight(requested, db)
    research = research_preflight(requested, (source / "mid_ulm.trn").read_bytes(), db)
    root.mkdir(parents=True, exist_ok=False)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in source.iterdir() if p.is_file()}
    game = root / source.name
    shutil.copytree(source, game)
    cloned = time.monotonic()
    report = {'timings': {'preflight_and_clone_seconds': cloned - started}, 'leadership_preflight': leadership, 'research_preflight': research, 'requested': requested, 'target': target, 'host_completed': False,
              'scope': 'offline multi-force experiment; no calibrated odds'}
    try:
        env = DominionsEnv(game_dir=game, gamedata_db=Path(db), nation_file='mid_ulm',
                           nation_id=60, engine=engine, sealer=HeadlessSealer())
        env.begin_turn()
        from dominions.agent.perception import perceive

        report["observed_environment"] = environment_snapshot(
            perceive(game / 'mid_ulm.trn', Path(db), 60, 'mid_ulm'), target
        )
        plans = bind(env, requested)
        report['bound_plans'] = plans
        report['assembly'] = assemble(env, plans, target=target)
        if any('items' in p for p in requested):
            from dominions.arena.inventory_fidelity import check

            report['inventory_fidelity'] = check((game / 'mid_ulm.trn').read_bytes(),
                (game / 'mid_ulm.2h').read_bytes(), requested, plans, db)
            if not report['inventory_fidelity']['matches']:
                raise ValueError('native source/submitted equipment does not match recipe')
        report['pre'] = archive_sources(root, {f'pre/{p.name}': p for p in game.iterdir()
                                               if p.is_file()})
        host_start = time.monotonic()
        report['timings']['prepare_and_archive_seconds'] = host_start - cloned
        env.step()
        report['timings']['host_seconds'] = time.monotonic() - host_start
        debug = game / 'teacher_engine_debug.txt'
        if debug.exists():
            require_no_order_rejection(debug.read_text(errors='replace'))
            if any('items' in p for p in requested):
                from dominions.arena.host_acceptance import require_no_resource_anomaly

                require_no_resource_anomaly(debug.read_text(errors='replace'))
        report['host_completed'] = True
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        files = {f'post/{p.name}': p for p in game.iterdir() if p.is_file()}
        if (game / 'host_input').exists():
            files.update({f'submitted/{p.name}': p for p in (game / 'host_input').iterdir()
                          if p.is_file()})
        report['post'] = archive_sources(root, files)
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in source.iterdir() if p.is_file()}
        report['source_unchanged'] = before == after
        report['source_hashes'] = before
        report['timings']['total_seconds'] = time.monotonic() - started
        (root / 'multi-arena.json').write_text(json.dumps(report, indent=2))
        if before != after:
            raise RuntimeError('source arena changed during experiment')
    return report


def verify(root, db):
    """Verify bound identities and submitted/native setup for a completed host."""
    from dominions.arena.battle_setup import extract
    from dominions.arena.combat_pairs import verified_object
    from dominions.formats import decode_2h, trn_battles

    root = Path(root)
    report = json.loads((root / 'multi-arena.json').read_text())
    if not report['host_completed'] or not report['source_unchanged']:
        raise ValueError('requires completed isolated host')
    _, host_trace = verified_object(root, report['post'], 'post/teacher_engine_debug.txt')
    require_no_order_rejection(host_trace.decode(errors='replace'))
    _, orders = verified_object(root, report['post'], 'submitted/mid_ulm.2h')
    _, post = verified_object(root, report['post'], 'post/mid_ulm.trn')
    a, b = map(decode_2h.read_header, (orders, post))
    if a.game_id is None or a.game_id != b.game_id or b.turn != a.turn + 1:
        raise ValueError('host game/turn mismatch')
    hp = decode_2h.hp_by_type_from_db(Path(db))
    battles = [b for b in trn_battles.find_battles(post, hp) if b.province == report['target']]
    if len(battles) != 1:
        raise ValueError('requires unique target battle')
    plans = report['bound_plans']
    expected = {p['commander_id'] for p in plans} | {i for p in plans for s in p['squads'] for i in s['unit_ids']}
    from dominions.agent.force_members import with_ridden_mounts
    from dominions.agent.perception import perceive

    prepath, pre = verified_object(root, report['pre'], 'pre/mid_ulm.trn')
    inventory = None
    if any('items' in p for p in report['requested']):
        from dominions.arena.host_acceptance import require_no_resource_anomaly
        from dominions.arena.inventory_fidelity import check

        require_no_resource_anomaly(host_trace.decode(errors='replace'))
        inventory = check(pre, orders, report['requested'], plans, db)
        if not inventory['matches']:
            raise ValueError('archived equipment does not match native source/recipe')
    observed = perceive(prepath, Path(db), 60, 'mid_ulm')
    selected = [u for u in observed.units if u['instance_id'] in expected]
    expanded = with_ridden_mounts(selected, observed.units)
    included_mounts = sorted(u['instance_id'] for u in expanded if u.get('is_mount'))
    expected |= set(included_mounts)
    actual = [u.instance_id for u in battles[0].units if u.nation == 60]
    setup = extract(orders, post, hp)
    comparisons = next(b['comparisons'] for b in setup['battles'] if b['province'] == report['target'])
    mapping = verify_mapping(report['requested'], plans, orders, hp)
    from collections import Counter

    from dominions.arena.battle_labels import extract as extract_winners

    _, staged = verified_object(root, report['pre'], 'pre/arena_stage.json')
    stage_manifest = json.loads(staged)
    enemy = dict(stage_manifest['theirs'])
    enemy['nation'] = defender_nation(enemy)
    evacuated = set((stage_manifest.get('defender_preparation') or {}).get('evacuated_commanders', []))
    labels = [r for r in extract_winners(host_trace.decode()) if r['province'] == report['target']]
    expected_enemy = Counter()
    for tid, count in enemy['units']:
        expected_enemy[tid] += count
    groups = enemy.get('defender_groups')
    if groups is None:
        groups = [{'leader_type': enemy['leader'], 'mix': enemy['units']}]
    for group in groups:
        expected_enemy[group['leader_type']] += 1
    try:
        leadership_preflight([{'leader_type': g['leader_type'], 'squads': [{'mix': g['mix']}]} for g in groups], db)
        defender_leadership_valid = True
    except ValueError:
        defender_leadership_valid = False
    defender_mount_links = {}
    if enemy.get('controlled_script'):
        from dominions.arena.game_factory import NATION_IDS

        enemy_file = next(k for k, v in NATION_IDS.items() if v == enemy['nation'])
        enemy_prepath, enemy_pre = verified_object(root, report['pre'], f'pre/{enemy_file}.trn')
        pre_header = decode_2h.read_header(enemy_pre)
        if pre_header.game_id != a.game_id or pre_header.turn != a.turn:
            raise ValueError('defender mount source game/turn mismatch')
        enemy_obs = perceive(enemy_prepath, Path(db), enemy['nation'], enemy_file)
        local = [u for u in enemy_obs.units if u['nation'] == enemy['nation']
                 and u['province'] == report['target']]
        riders = [u for u in local if not u.get('is_mount') and u['instance_id'] not in evacuated]
        if Counter(u['type_id'] for u in riders) != expected_enemy:
            raise ValueError('pre-battle defender roster differs from requested force')
        expanded = with_ridden_mounts(riders, local)
        for u in expanded:
            if u.get('is_mount'):
                defender_mount_links[u['instance_id']] = u['rider_iid']
                expected_enemy[u['type_id']] += 1
    elif enemy['nation'] == 0:
        # Independent defenders have no player .trn. Validate explicit replay
        # pointers against exact static mount types, retaining every extra unit
        # for the full composition check below.
        import sqlite3

        from dominions.arena.replay_mounts import links

        with sqlite3.connect(f'{Path(db).resolve().as_uri()}?mode=ro', uri=True) as con:
            mount_rules = {int(t): int(float(m)) for t, m in
                           con.execute('SELECT id,mountmnr FROM BaseU')
                           if m not in (None, '')}
        enemy_units = [u for u in battles[0].units if u.nation == 0]
        defender_mount_links = links(post, enemy_units, mount_rules)
        by_id = {u.instance_id: u for u in enemy_units}
        for mount in defender_mount_links:
            expected_enemy[by_id[mount].type_id] += 1
    actual_enemy = Counter(u.type_id for u in battles[0].units if u.nation == enemy['nation'])
    label = labels[0] if len(labels) == 1 else {}
    defender_script_match = None
    if enemy.get('controlled_script'):
        from dominions.arena.game_factory import NATION_IDS

        nation_file = next(k for k, v in NATION_IDS.items() if v == enemy['nation'])
        _, defender_orders = verified_object(root, report['post'], f'submitted/{nation_file}.2h')
        defender_setup = extract(defender_orders, post, hp, nation=enemy['nation'])
        defender_battle = next(r for r in defender_setup['battles'] if r['province'] == report['target'])
        leaders = [c for c in defender_battle['commanders'] if c['nation'] == enemy['nation']]
        defender_script_match = len(leaders) == len(groups) and bool(defender_battle['comparisons']) and all(
            c['matches'] for c in defender_battle['comparisons'])
        if not groups:
            defender_script_match = not leaders and not defender_battle['comparisons']
        preparation = stage_manifest.get('defender_preparation') or {}
        if preparation.get('requested'):
            defender_script_match = defender_script_match and verify_mapping(
                preparation['requested'], preparation['bound_plans'], defender_orders, hp)
        for leader in ([] if preparation.get('requested') else leaders):
            defender_script_match = defender_script_match and (
                leader['order'], leader['target'], leader['x'], leader['y']) == ('stay behind troops', 'none', 0, 3)
            defender_script_match = defender_script_match and all(
                (s['order'], s['target'], s['formation'], s['x'], s['y']) ==
                ('attack', 'closest enemy', 'line', 0, 0) for s in leader['squads'])
    from dominions.arena.defender_groups import matches as groups_match

    opponent = {
        'groups_match': groups_match(battles[0], enemy['nation'], groups, mount_links=defender_mount_links),
        'base_leadership_valid': defender_leadership_valid,
        'controlled_script_match': defender_script_match,
        'composition_match': actual_enemy == expected_enemy,
        'pd_match': enemy.get('province_defense') is not None and label.get('province_defense') == enemy['province_defense'],
        'direction_match': label.get('attacker_nation') == 60 and label.get('defender_nation') == enemy['nation'],
        'winner_nation': label.get('winner_nation'),
    }
    from dominions.arena.scenario_casualties import reproduce

    casualties = reproduce(root, db)
    return {'inventory_fidelity': inventory, 'defender_mount_links': defender_mount_links, 'included_mounts': included_mounts, 'casualties': casualties, 'opponent': opponent, 'requested_mapping_match': mapping, 'identities_match': set(actual) == expected and len(actual) == len(expected),
            'expected_participants': len(expected), 'actual_participants': len(actual),
            'scripts_match': {c['instance_id'] for c in comparisons} == {p['commander_id'] for p in plans}
                             and all(c['matches'] for c in comparisons),
            'game_id': a.game_id, 'training_ready': False,
            'scope': 'bound identity and submitted initial setup; requested types, defender composition and PD checked; equipment, HP and experience fidelity remain unverified'}


def verify_mapping(requested, plans, orders, hp):
    """Match each requested leader/mixed squad to submitted identities and ownership."""
    from collections import Counter

    from dominions.formats import decode_2h as D

    records = {r.instance_id: r for r in D.unit_records(orders, hp)}
    commanders = {c.instance_id: c for c in D.find_commanders(orders, list(records.values()))}
    if len(requested) != len(plans):
        return False
    for recipe, plan in zip(requested, plans, strict=True):
        iid = plan['commander_id']
        if iid not in commanders or records[iid].type_id != recipe['leader_type']:
            return False
        cmd = commanders[iid]
        if 'carried_resources' in recipe:
            from dominions.formats.carried_resources import read_order_resources

            desired = recipe['carried_resources']
            actual_resources = read_order_resources(orders, cmd)
            if (not isinstance(desired, dict) or set(desired) - set(actual_resources)
                    or any(type(n) is not int or not 0 <= n <= 40 for n in desired.values())
                    or any(actual_resources[path] != n for path, n in desired.items())):
                return False
        if 'spells' in recipe:
            import struct

            spells = recipe['spells']
            if (not isinstance(spells, (list, tuple)) or len(spells) > 5
                    or any(type(spell) is not int or not 1 <= spell <= 65535 for spell in spells)):
                return False
            if cmd.offset + 146 > len(orders):
                return False
            submitted = struct.unpack_from('<5H', orders, cmd.offset + 136)
            if tuple(spells) != submitted[:len(spells)]:
                return False
        if (D.BATTLE_ORDERS.get(cmd.order), *cmd.placement) != (recipe['order'], recipe['x'], recipe['y']):
            return False
        if len(recipe['squads']) != len(plan['squads']) or len(cmd.squads) != len(plan['squads']):
            return False
        for wanted, bound in zip(recipe['squads'], plan['squads'], strict=True):
            ids = bound['unit_ids']
            if not ids or any(i not in records for i in ids):
                return False
            expected = Counter()
            for tid, n in wanted['mix']:
                expected[tid] += n
            if Counter(records[i].type_id for i in ids) != expected:
                return False
            sid = records[ids[0]].squad_id
            squad = next((s for s in cmd.squads if s.squad_id == sid), None)
            if squad is None or any(records[i].squad_id != sid for i in ids):
                return False
            if {r.instance_id for r in records.values() if r.squad_id == sid} != set(ids):
                return False
            observed = (D.BATTLE_ORDERS.get(squad.order), D.TARGETS.get(squad.target),
                        D.FORMATIONS.get(squad.formation), *squad.placement)
            if observed != tuple(wanted[k] for k in ('order', 'target', 'formation', 'x', 'y')):
                return False
    return True


def defender_nation(staged):
    """The arena's explicit None means independent; native reports use nation 0."""
    if 'nation' not in staged:
        raise ValueError('defender nation absent from staged manifest')
    nation = staged['nation']
    if nation is None:
        return 0
    if type(nation) is not int or nation <= 0:
        raise ValueError('invalid staged defender nation')
    return nation
