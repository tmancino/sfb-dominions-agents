"""Requested versus submitted versus native-reported squad setup."""
import json
from collections import Counter
from pathlib import Path

from dominions.arena.battle_arena import FightSpec, SquadSpec
from dominions.arena.battle_setup import extract
from dominions.arena.combat_pairs import verified_object
from dominions.formats import decode_2h, trn_battles


def audit(capture, requested, db):
    capture = Path(capture)
    arena = json.loads((capture / 'arena.json').read_text())
    _, orders = verified_object(capture, arena['post'], 'submitted/mid_ulm.2h')
    _, post = verified_object(capture, arena['post'], 'post/mid_ulm.trn')
    hp = decode_2h.hp_by_type_from_db(Path(db))
    spec_data = dict(requested)
    if spec_data.get('squads') is not None:
        spec_data['squads'] = [SquadSpec(**s) for s in spec_data['squads']]
    spec = FightSpec(**spec_data)
    plans = spec.squad_plan()
    setup = extract(orders, post, hp)
    reports = [b for b in setup['battles'] if b['province'] == arena['target']]
    battles = [b for b in trn_battles.find_battles(post, hp) if b.province == arena['target']]
    if len(reports) != 1 or len(battles) != 1:
        return {'verified': False, 'reason': 'requires unique battle'}
    report = reports[0]
    commanders = [c for c in report['commanders'] if c['nation'] == 60]
    if len(commanders) != 1 or not report['comparisons'] or not all(c['matches'] for c in report['comparisons']):
        return {'verified': False, 'reason': 'submitted setup does not match native report'}
    commander = commanders[0]
    leader_match = (commander['order'], commander['target'], commander['x'], commander['y']) == (spec.leader_order, 'none', 0, spec.leader_y)
    expected = Counter((p.type_id, p.count, p.order, p.target, p.formation, p.x, p.y) for p in plans)
    actual = Counter()
    for squad in commander['squads']:
        counts = Counter(u.type_id for u in battles[0].units if u.nation == 60 and u.squad_id == squad['squad_id'])
        for tid, count in counts.items():
            actual[(tid, count, squad['order'], squad['target'], squad['formation'], squad['x'], squad['y'])] += 1
    return {'verified': leader_match and expected == actual,
            'leader_matches': leader_match, 'squads_match': expected == actual,
            'scope': 'initial setup and unit assignments; spell sequences and round movement not decoded'}
