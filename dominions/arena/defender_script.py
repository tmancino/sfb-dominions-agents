"""Explicit initial scripts for isolated stationary arena defenders."""
from pathlib import Path


def prepare(game, db, nation_file, nation, *, province=2, requested=None):
    """Reconstruct native commander references before scripting and sealing.

    Generic controlled baseline: every existing squad attacks closest in line at
    (0,0), commander stays behind at (0,3). No troop recruitment or hosting.
    """
    from dominions.formats.birth_2h import first_orders_file
    from dominions.gym.env import DominionsEnv, HeadlessSealer

    game = Path(game)
    path = game / f'{nation_file}.2h'
    env = DominionsEnv(game_dir=game, gamedata_db=Path(db), nation_file=nation_file,
                       nation_id=nation, rebuild_each_turn=True)
    if not path.exists():
        path.write_bytes(first_orders_file(game / f'{nation_file}.trn', db, nation, env.nation_name))
    env.begin_turn()
    records = env.records()
    ids = {r.instance_id for r in records if r.nation == nation and r.province == province}
    commanders = [c for c in env.commanders() if c.instance_id in ids]
    if requested is not None:
        from dominions.arena.multi_force import assemble, bind

        plans = bind(env, requested, nation=nation, province=province) if requested else []
        chosen = {p['commander_id'] for p in plans}
        if plans:
            assemble(env, plans)
        evacuated = [c.instance_id for c in commanders if c.instance_id not in chosen]
        for iid in evacuated:
            commander = next(c for c in env.commanders() if c.instance_id == iid)
            env.move(commander, 3)
        HeadlessSealer().seal(game, nation_file)
        return {'requested': requested, 'bound_plans': plans, 'evacuated_commanders': evacuated, 'evacuation_target': 3}
    if not commanders:
        raise ValueError('controlled defender script requires local commanders')
    report = []
    for commander in commanders:
        for squad in list(commander.squads):
            members = [r for r in records if r.nation == nation and r.squad_id == squad.squad_id]
            if not members:
                raise ValueError('defender squad has no observed members')
            env.script_squad(commander, unit_id=members[0].instance_id, order='attack',
                             target='closest enemy', formation='line', x=0, y=0)
            commander = next(c for c in env.commanders() if c.instance_id == commander.instance_id)
        env.script_commander(commander, order='stay behind troops', target='none', x=0, y=3)
        report.append({'commander': commander.instance_id, 'squads': len(commander.squads)})
    HeadlessSealer().seal(game, nation_file)
    result = {'name': 'line_attack_closest_v1', 'nation': nation, 'province': province,
              'commanders': report}
    if len(report) == 1:
        result.update(report[0])
    return result


def audit(capture, db, nation_file, nation):
    """Verify submitted defender baseline against native-reported setup."""
    import json

    from dominions.arena.battle_setup import extract
    from dominions.arena.combat_pairs import verified_object
    from dominions.formats.decode_2h import hp_by_type_from_db

    capture = Path(capture)
    arena = json.loads((capture / 'arena.json').read_text())
    _, orders = verified_object(capture, arena['post'], f'submitted/{nation_file}.2h')
    _, post = verified_object(capture, arena['post'], 'post/mid_ulm.trn')
    setup = extract(orders, post, hp_by_type_from_db(Path(db)), nation=nation)
    battles = [b for b in setup['battles'] if b['province'] == arena['target']]
    if len(battles) != 1:
        return {'verified': False, 'reason': 'requires unique target battle'}
    battle = battles[0]
    commanders = [c for c in battle['commanders'] if c['nation'] == nation]
    if len(commanders) != 1 or not battle['comparisons'] or not all(c['matches'] for c in battle['comparisons']):
        return {'verified': False, 'reason': 'submitted defender setup differs from report'}
    c = commanders[0]
    leader = (c['order'], c['target'], c['x'], c['y']) == ('stay behind troops', 'none', 0, 3)
    squads = all((s['order'], s['target'], s['formation'], s['x'], s['y']) ==
                 ('attack', 'closest enemy', 'line', 0, 0) for s in c['squads'])
    return {'verified': leader and squads, 'leader_matches': leader, 'squads_match': squads,
            'scope': 'generic initial defender baseline; no spell-sequence verification'}
