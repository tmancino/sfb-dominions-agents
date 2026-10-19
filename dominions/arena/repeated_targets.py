"""Empirical winner targets for repeated, identical exported army inputs.

Source families must be assigned from provenance before calling this module.
Identical exports do not establish identical hidden engine state or independent RNG.
"""
import hashlib
import json
from copy import deepcopy

from .graph_targets import HEADS


def aggregate(rows):
    """Group within explicit families; retain counts for trial-weighted BCE."""
    groups, captures = {}, set()
    for row in rows:
        family = row.get('source_family')
        capture = row.get('capture')
        if not isinstance(family, str) or not family:
            raise ValueError('explicit source_family required')
        if not isinstance(capture, str) or not capture or capture in captures:
            raise ValueError('unique capture required')
        if type(row.get('battle_won')) is not bool:
            raise ValueError('observed boolean battle_won required')
        if not row.get('units'):
            raise ValueError('nonempty exported units required')
        captures.add(capture)
        signature = json.dumps(row['units'], sort_keys=True, separators=(',', ':'),
                               allow_nan=False)
        groups.setdefault((family, signature), []).append(row)
    output = []
    for (family, signature), trials in groups.items():
        wins = sum(r['battle_won'] for r in trials)
        output.append({
            'source_family': family,
            'input_sha256': hashlib.sha256(signature.encode()).hexdigest(),
            'units': deepcopy(trials[0]['units']),
            'captures': sorted(r['capture'] for r in trials),
            'trial_count': len(trials), 'attacker_wins': wins,
            'target': {'attacker_win': wins / len(trials)},
            'target_masks': {head: head == 'attacker_win' for head in HEADS},
            'training_ready': False,
        })
    return output


def require_disjoint_families(train, evaluation):
    """Reject missing family provenance and all source-family overlap."""
    families = []
    for rows in (train, evaluation):
        values = [r.get('source_family') for r in rows]
        if any(not isinstance(v, str) or not v for v in values):
            raise ValueError('explicit source_family required')
        families.append(set(values))
    if families[0] & families[1]:
        raise ValueError('source-family leakage')
