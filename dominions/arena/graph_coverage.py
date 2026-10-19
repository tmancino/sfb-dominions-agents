"""Report graph army-size coverage without treating range overlap as calibration.

This diagnostic never changes orders or refuses an attack. Missing role flags
remain unknown; mounted riders are not counted as separate mount nodes.
"""
import argparse
import hashlib
import json
from pathlib import Path

METRICS = ('nodes', 'commanders', 'mounts', 'soldiers', 'unknown_roles')


def _flag(unit, name):
    explicit = unit.get(name)
    if type(explicit) is bool:
        return explicit
    features = unit.get('features', {})
    key = 'instance:' + name
    if features.get(key + ':unknown') == 0 and features.get(key) in (0, 1):
        return bool(features[key])
    return None


def cardinality(row):
    result = {side: dict.fromkeys(METRICS, 0) for side in (0, 1)}
    seen = set()
    for unit in row['units']:
        side = unit['side']
        if type(side) is not int or side not in result:
            raise ValueError('side must be 0 or 1')
        identity = (side, unit['id'])
        if identity in seen:
            raise ValueError('duplicate unit identity within side')
        seen.add(identity)
        counts = result[side]
        counts['nodes'] += 1
        commander, mount = _flag(unit, 'is_commander'), _flag(unit, 'is_mount')
        if commander is True:
            counts['commanders'] += 1
        if mount is True:
            counts['mounts'] += 1
        if commander is False and mount is False:
            counts['soldiers'] += 1
        if commander is None or mount is None:
            counts['unknown_roles'] += 1
    if not all(result[side]['nodes'] for side in result):
        raise ValueError('both armies required')
    return result


def compare(training, evaluation):
    """Compare marginal node ranges and fully observed role-count ranges.

    In-range is not evidence of composition, joint distribution or outcome
    coverage. Role counts with any unknown flags are excluded from role ranges.
    """
    train = [cardinality(row) for row in training]
    if not train:
        raise ValueError('nonempty training set required')
    ranges = {}
    for side in (0, 1):
        ranges[side] = {}
        for metric in METRICS:
            values = [row[side][metric] for row in train
                      if metric in ('nodes', 'unknown_roles') or not row[side]['unknown_roles']]
            ranges[side][metric] = {'observed_rows': len(values),
                                   'min': min(values) if values else None,
                                   'max': max(values) if values else None}
    rows = []
    for row in evaluation:
        counts = cardinality(row)
        outside, unknown = [], []
        for side in (0, 1):
            for metric in ('nodes', 'commanders', 'mounts', 'soldiers'):
                limits = ranges[side][metric]
                key = f'{side}:{metric}'
                if limits['min'] is None or (metric != 'nodes' and counts[side]['unknown_roles']):
                    unknown.append(key)
                elif not limits['min'] <= counts[side][metric] <= limits['max']:
                    outside.append(key)
        rows.append({'capture': row.get('capture'), 'split_group': row.get('split_group'),
                     'counts': counts, 'outside_training_ranges': outside,
                     'unknown_comparisons': unknown})
    return {'training_rows': len(train), 'evaluation_rows': len(rows),
            'training_ranges': ranges, 'outside_rows': sum(bool(r['outside_training_ranges']) for r in rows),
            'unknown_rows': sum(bool(r['unknown_comparisons']) for r in rows), 'rows': rows,
            'scope': 'marginal cardinality diagnostic; in-range does not establish calibration',
            'changes_policy': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--evaluation', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    inputs = {name: path.read_bytes() for name, path in
              (('train', args.train), ('evaluation', args.evaluation))}
    report = compare(*(json.loads(inputs[name])['rows'] for name in ('train', 'evaluation')))
    report['source_sha256'] = {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()}
    with args.out.open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({key: report[key] for key in
                      ('training_rows', 'evaluation_rows', 'outside_rows', 'unknown_rows')}))


if __name__ == '__main__':
    main()
