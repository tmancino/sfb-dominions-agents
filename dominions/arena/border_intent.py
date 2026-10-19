"""Evidence-gated labels for attack risk following a player-visible border sighting.

This labels a nation's attack into a target, conditional on a sighting. Without
origin evidence it does NOT attribute the attack to that exact observed stack.
Coverage/verification flags must be supplied by an evidence-verifying adapter;
this reducer does not authenticate files or invent labels from ownership changes.
"""


def label_horizon(sighting, outcomes, *, horizon=1):
    if type(horizon) is not int or horizon < 1:
        raise ValueError('horizon must be a positive number of turns')
    start = int(sighting['turn'])
    game = sighting['game_id']
    nation, target = sighting['nation'], sighting['province']
    by_turn = {}
    for row in outcomes:
        t = row['turn']
        if row['game_id'] != game or not start < t <= start + horizon:
            continue
        if t in by_turn and by_turn[t] != row:
            raise ValueError(f'conflicting duplicate outcome turn {t}')
        by_turn[t] = row
    positive, incomplete, evidence = [], [], set()
    for t in range(start + 1, start + horizon + 1):
        row = by_turn.get(t)
        if row is None:
            incomplete.append(t)
            continue
        complete = (row.get('coverage_verified') is True and bool(row.get('evidence_id'))
                    and target in row.get('covered_provinces', []) and 'attacks' in row)
        for event in row.get('attacks', []):
            if event.get('target_province') == target and event.get('attacker_nation') is None:
                complete = False
            if event.get('attacker_nation') != nation or event.get('target_province') != target:
                continue
            if event.get('verified') is True and event.get('evidence_id'):
                positive.append(t)
                evidence.add(event['evidence_id'])
            else:
                complete = False
        if complete:
            evidence.add(row['evidence_id'])
        else:
            incomplete.append(t)
    return dict(schema='border_attack_risk_label_v1', game_id=game,
                observation_turn=start, nation=nation, target_province=target,
                source_province=sighting['source_province'], horizon=horizon,
                label=1 if positive else None if incomplete else 0,
                first_observed_attack_delay=min(positive)-start if positive else None,
                incomplete_turns=incomplete, evidence_ids=sorted(evidence),
                stack_origin_verified=False,
                scope='nation attacks this target within horizon; not exact stack movement or battle victory')


def sighting_features(row, *, relation=None, our_planned_conquest=False):
    """Pre-outcome features, recalculated from the current sighting snapshot.

    Relation is a separately established diplomatic state as of this turn;
    historical combat and our intended conquest must not be relabeled as war.
    Missing relation means unknown, not peace. No future outcomes are accepted.
    """
    kind = 'unknown'
    if relation is not None:
        if relation.get('turn') != row['observation_turn']:
            raise ValueError('relationship assessment must be current for this sighting')
        kind = relation.get('kind', 'unknown')
        if kind not in {'war', 'peace', 'nap', 'alliance', 'neutral', 'unknown'}:
            raise ValueError('unsupported diplomatic relationship')
    features = {f'relation:{kind}': 1, 'our_planned_conquest': int(bool(our_planned_conquest)),
                'observed_enemy_units': row['observed_units'],
                'observed_defending_units': row['defending_units']}
    for prefix, field in [('enemy_type', 'composition'), ('defender_type', 'defending_composition')]:
        for type_id, count in row[field].items():
            if type(count) is not int or count < 0:
                raise ValueError('composition counts must be nonnegative integers')
            features[f'{prefix}:{type_id}'] = count
    return features
