"""Conservative chronological labels for contested province experiments.

Consumes independently decoded engine outcomes and message summaries. Caller
must verify participant rosters and provenance before using labels for training.
Repeated same-pair battles need stronger identity linkage and are refused here.
"""
from copy import deepcopy


def reconcile(events, summaries, *, province, initial_owner, final_owner):
    events = sorted((e for e in events if e['province'] == province), key=lambda e: e['start_line'])
    summaries = [s for s in summaries if s.get('decoded') and s['replay']['province_id'] == province]
    if not events or len(events) != len(summaries):
        raise ValueError('battle sequence/summary coverage mismatch')
    owner = initial_owner
    used = set()
    battles = []
    losses = {}
    for event in events:
        attacker, defender = event['attacker_nation'], event['defender_nation']
        if defender != owner or attacker == defender or event['winner_nation'] not in (attacker, defender):
            raise ValueError('inconsistent ownership or winner sequence')
        matches = [(i, s) for i, s in enumerate(summaries)
                   if s['replay']['attacker_nation'] == attacker and s['replay']['defender_nation'] == defender]
        if len(matches) != 1 or matches[0][0] in used:
            raise ValueError('summary identity not unique')
        i, summary = matches[0]
        used.add(i)
        for side, nation in [('attacker', attacker), ('defender', defender)]:
            amounts = losses.setdefault(nation, {'soldiers': 0, 'commanders': 0})
            for kind in amounts:
                c = summary['counts'][side][kind]
                if (any(type(c.get(k)) is not int or c[k] < 0 for k in ['total', 'survived', 'killed'])
                        or c['survived'] + c['killed'] != c['total']):
                    raise ValueError('invalid summary casualty accounting')
                amounts[kind] += c['killed']
        battles.append({**deepcopy(event), 'summary': deepcopy(summary)})
        owner = event['winner_nation']
    if owner != final_owner:
        raise ValueError('final ownership disagrees with battle sequence')
    return {'province': province, 'initial_owner': initial_owner, 'final_owner': final_owner,
            'battles': battles, 'losses_by_nation': losses, 'training_ready': False,
            'scope': 'combat-summary deaths only; retreat/later losses and participant fidelity unverified'}


def merge_player_summaries(reports):
    """Union partial teacher reports by replay identity, requiring overlap agreement.

    A losing player need not observe later battles. Never require all reports to
    contain every event, and never count overlapping reports as extra battles.
    """
    merged = {}
    for report in reports:
        for summary in report:
            if not summary.get('decoded'):
                continue
            identity = tuple(summary['replay'][k] for k in
                             ['province_id', 'attacker_nation', 'defender_nation', 'seed'])
            if identity in merged:
                for key in ['counts', 'counts_by_type']:
                    if merged[identity].get(key) != summary.get(key):
                        raise ValueError('player summary disagreement')
            else:
                merged[identity] = deepcopy(summary)
    return list(merged.values())
