"""Deterministic, provenance-bearing parameter mutation over existing dot genes.

This is a search coordinator, not a second proposal or evaluation system.  Every
accepted mutation is checked and minted through ``agent.proposals``; children are
therefore immutable trial dots and remain subject to the normal A/B gate.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from dominions.agent import dot as dotmod
from dominions.agent import proposals

# TOML is parsed through proposals._params as floats, so retain the declared
# integer semantics for knobs whose consumers use counts/turn numbers.
INTEGRAL_PARAMS = frozenset({
    'expand_until', 'queue_target_depth', 'max_commanders_per_turn',
    'max_squads_per_commander', 'min_troops', 'duels_per_turn',
    'collect_min_troops', 'commander_backlog_cap', 'pd_max', 'horizon_turns',
})


def _value(rng, name, current):
    """Sample one in-range value, preserving integer-valued gene types."""
    lo, hi = proposals.RANGES.get(name, (None, None))
    if lo is None:
        return None
    if name in INTEGRAL_PARAMS:
        choices = [v for v in range(int(lo), int(hi) + 1) if v != current]
        return rng.choice(choices) if choices else None
    value = lo + rng.random() * (hi - lo)
    value = round(value, 6)
    return value if value != current else (round((value + lo) / 2, 6) if value != lo else round((value + hi) / 2, 6))


def mutate(dot: dotmod.Dot, *, seed: int, count: int = 8,
           dots_root: Path = dotmod.DOTS_ROOT, report_path: Path | None = None,
           source: str = "parameter_search") -> dict:
    """Mint up to ``count`` deterministic child trials from ``dot``.

    Unknown/unbounded parameters are recorded as skipped.  The parent is never
    changed.  ``seed`` and every selected mutation are included in the optional
    JSON report so the search can be reproduced exactly.
    """
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    if type(count) is not int or not 1 <= count <= 64:
        raise ValueError('count must be an integer from 1 through 64')
    param_map = proposals._params(dot)
    params = sorted(param_map)
    rng = random.Random(seed)
    rows, children = [], []
    eligible, unbounded = [], []
    for name in params:
        current = param_map[name][1]
        if isinstance(current, bool) or name not in proposals.RANGES:
            unbounded.append(name)
        else:
            eligible.append(name)
    rng.shuffle(eligible)
    # Preserve an audit row for every skipped unbounded gene, but let `count`
    # mean successfully minted trials rather than alphabetic scan positions.
    for index, name in enumerate(unbounded):
        lane, current = param_map[name]
        rows.append({'index': index, 'seed': seed, 'param': name, 'lane': lane,
                     'from': current, 'value': None, 'source': source,
                     'parent': dot.coordinate, 'parent_composition': dot.manifest['agent']['composition_hash'],
                     'status': 'skipped', 'reason': 'parameter has no bounded mutation range'})
    for name in eligible:
        if len(children) >= count:
            break
        index = len(rows)
        lane, current = param_map[name]
        value = _value(rng, name, current)
        row = {'index': index, 'seed': seed, 'param': name, 'lane': lane,
               'from': current, 'value': value, 'source': source,
               'parent': dot.coordinate, 'parent_composition': dot.manifest['agent']['composition_hash']}
        if value is None:
            row.update(status='skipped', reason='parameter has no bounded mutation range')
            rows.append(row)
            continue
        proposal = proposals.Proposal(
            kind='gene', lane=lane,
            concern=f'seeded mutation {index} {name}',
            evidence=f'{source}; seed={seed}; index={index}',
            payload={'param': name, 'value': value}, source_game=source, turn=0)
        checked = proposals.check(proposal, dot=dot)
        row.update(status=checked.status, check=checked.check, proposal_id=checked.id)
        if checked.status != 'candidate':
            rows.append(row)
            continue
        child = proposals.mint(checked, dot, dots_root=dots_root)
        row.update(status='minted', child=child.coordinate,
                   child_composition=child.manifest['agent']['composition_hash'])
        children.append(child.coordinate)
        rows.append(row)
    report = {'schema': 1, 'parent': dot.coordinate,
              'parent_composition': dot.manifest['agent']['composition_hash'],
              'seed': seed, 'count': count, 'source': source,
              'mutations': rows, 'children': children}
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f'provenance report already exists: {path}')
        path.write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coordinate')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--count', type=int, default=8)
    parser.add_argument('--dots-root', type=Path, default=dotmod.DOTS_ROOT)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    dot = dotmod.load(args.coordinate, dots_root=args.dots_root)
    print(json.dumps(mutate(dot, seed=args.seed, count=args.count,
                            dots_root=args.dots_root, report_path=args.report),
                     indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
