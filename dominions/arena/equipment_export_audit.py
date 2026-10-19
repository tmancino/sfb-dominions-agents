"""Check unprojected ML exports against current innate equipment descriptors.

Run before fitting vocabulary. This does not certify rules-version compatibility,
visibility, worn items, labels, or live readiness; it never modifies the dataset.
"""
import argparse
import hashlib
import json
from pathlib import Path

from dominions.arena.equipment_features import encode


def audit(dataset, profile_provider):
    cache, errors, examples = {}, {}, []
    nodes = mismatches = 0
    for row in dataset['rows']:
        for unit in row['units']:
            nodes += 1
            tid = unit['type_id_provenance_only']
            if tid not in cache and tid not in errors:
                try:
                    profile = profile_provider(tid)
                    if profile.get('type_id') != tid:
                        raise ValueError('equipment profile type mismatch')
                    cache[tid] = {'equipment:' + k: v for k, v in encode(profile).items()}
                except (ValueError, KeyError) as exc:
                    errors[tid] = str(exc)
            if tid in errors:
                mismatches += 1
                continue
            actual = {k: v for k, v in unit['features'].items()
                      if k.startswith('equipment:')}
            expected = cache[tid]
            fields = sorted(k for k in actual.keys() | expected.keys()
                            if actual.get(k, 0) != expected.get(k, 0))
            if fields:
                mismatches += 1
                if len(examples) < 20:
                    examples.append({'capture': row.get('capture'), 'unit_id': unit.get('id'),
                                     'type_id': tid, 'fields': fields})
    return {'consistent': nodes > 0 and mismatches == 0, 'nodes': nodes,
            'mismatched_nodes': mismatches, 'profile_errors': errors, 'examples': examples,
            'scope': 'Unprojected innate equipment consistency only; not training readiness'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    from dominions.agent.beliefs.unit_capabilities import profile
    raw = args.dataset.read_bytes()
    report = audit(json.loads(raw), lambda tid: profile(args.reference, tid))
    report['dataset_sha256'] = hashlib.sha256(raw).hexdigest()
    report['reference_sha256'] = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    report['encoder_sha256'] = hashlib.sha256(
        Path(__file__).with_name('equipment_features.py').read_bytes()).hexdigest()
    print(json.dumps(report, indent=2))
    return 0 if report['consistent'] else 1


def require_consistent(dataset, profile_provider):
    """Training preflight: refuse stale raw exports before vocabulary projection."""
    report = audit(dataset, profile_provider)
    if not report['consistent']:
        raise ValueError(
            f"innate equipment export failed: {report['mismatched_nodes']}/"
            f"{report['nodes']} inconsistent nodes; profile errors: {report['profile_errors']}")
    return report


if __name__ == '__main__':
    raise SystemExit(main())
