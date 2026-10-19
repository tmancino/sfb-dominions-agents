"""Audit attack probabilities against observed ownership after executed battles.

python -m dominions.arena.attack_calibration RUN/review
Development diagnostics only; no model promotion or battle-win claims.
"""
import argparse
import json
from pathlib import Path

from dominions.arena.diary import read_record


def force_matches(record, source, target, prediction):
    """Require the model's entire source army to be assigned to this destination."""
    before = record['observation']
    nation = before['nation_id']
    own = {u['instance_id']: u for u in before.get('units', []) if u.get('nation') == nation}
    army = [u for u in own.values() if u.get('province') == source]
    if not army or any('is_commander' not in u for u in army):
        return False
    moved = {o['commander_iid'] for o in record.get('execution', {}).get('applied', [])
             if o['method'] == 'move' and o['args'].get('destination') == target}
    # Multiple-source battles cannot be scored against a single-source prediction.
    if any(i in own and own[i]['province'] != source for i in moved):
        return False
    commanders = {u['instance_id'] for u in army if u['is_commander']}
    troops = [u for u in army if not u['is_commander']]
    if not commanders or not commanders <= moved or prediction.get('stack_n') != len(troops):
        return False
    led = record.get('planning', {}).get('led_squads') or {}
    if any(str(i) not in led and i not in led for i in commanders):
        return False
    from dominions.arena.diary import troop_assignments
    assigned = troop_assignments(record)
    return all(assigned.get(u['instance_id']) in commanders for u in troops)


def examples(record):
    before = record['observation']
    outcome = record.get('outcome') or {}
    after = outcome.get('observation') or {}
    if after.get('turn') != before['turn'] + 1:
        return []
    nation = before['nation_id']
    units = {u['instance_id']: u for u in before.get('units', []) if u.get('nation') == nation}
    owners = {p['province_id']: p.get('owner') for p in after.get('provinces', []) if not p.get('untagged')}
    fought = {b['province'] for b in after.get('battles', [])
              if (b.get('sides', {}).get(str(nation), b.get('sides', {}).get(nation, 0))) > 0}
    predictions = {(r['from_province'],r['to_province']): r for r in record.get('beliefs', {}).get('belief_attack_option', [])
                   if r.get('turn') == before['turn']}
    rows, seen = [], set()
    for order in record.get('execution', {}).get('applied', []):
        if order['method'] != 'move' or order.get('commander_iid') not in units:
            continue
        source = units[order['commander_iid']]['province']
        target = order['args']['destination']
        key = (source,target)
        prediction = predictions.get(key)
        # Nation 0 is an independent owner, not missing information. Excluding it
        # removes failed expansion attempts and biases calibration toward success.
        owner = owners.get(target)
        if key in seen or not prediction or target not in fought or owner is None or owner < 0:
            continue
        if not force_matches(record, source, target, prediction):
            continue
        probability = prediction.get('p_win')
        if probability is None or not 0 <= probability <= 1:
            continue
        seen.add(key)
        rows.append(dict(turn=before['turn'],source=source,target=target,probability=probability,
                         owned_next_turn=int(owners[target] == nation),model=prediction.get('model')))
    return rows


def audit(folder):
    rows = []
    for path in sorted(Path(folder).glob('turn_*/diary.json')):
        rows.extend(examples(read_record(path)))
    return {'schema':1,'label':'owned target next turn after an observed battle; not battle victory',
            'scope':'development diagnostic; executed attacks only; selection-biased; complete source-force assignment required; actual battle participation may differ',
            'count':len(rows),'brier':sum((r['probability']-r['owned_next_turn'])**2 for r in rows)/len(rows) if rows else None,
            'examples':rows}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('review',type=Path)
    print(json.dumps(audit(parser.parse_args().review),indent=2))
