"""Training-only PD histograms from validated legacy snapshots; never auto-promoted."""

import hashlib
from collections import Counter, defaultdict


def split_group(group):
    """Keep every game with the same experimental design in one partition."""
    return 'test' if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5 == 0 else 'train'


def validate_snapshot(rows, province_ids, participants):
    ids = [r['province_id'] for r in rows]
    if len(ids) != len(set(ids)):
        return 'duplicate_province'
    if set(ids) != set(province_ids):
        return 'map_coverage_mismatch'
    if any(r['owner'] not in {0, *participants} for r in rows):
        return 'nonparticipant_owner'
    if any(type(r['defense']) is not int or not 0 <= r['defense'] <= 255 for r in rows):
        return 'invalid_defense_encoding'
    return None


def fit_snapshots(snapshots, game_groups, province_ids, participants):
    """Return candidate distributions and disjoint evaluation counts, not a live model.

    The byte-range check establishes encoding plausibility, not native correctness.
    Samples are province snapshots; repeated turns are correlated observations.
    """
    hist = {'train': defaultdict(Counter), 'test': defaultdict(Counter)}
    rejected = Counter()
    accepted = Counter()
    groups = {'train': set(), 'test': set()}
    for (game, turn), rows in snapshots.items():
        if game not in game_groups:
            rejected['unknown_game'] += 1
            continue
        reason = validate_snapshot(rows, province_ids, participants)
        if reason:
            rejected[reason] += 1
            continue
        group = game_groups[game]
        split = split_group(group)
        groups[split].add(group)
        accepted[split] += 1
        for r in rows:
            if r['owner'] == 0:
                continue
            key = f"{r['owner']}|fort={int(r['has_fort'])}|turn={turn}"
            hist[split][key][r['defense']] += 1
    return {
        'schema': 'experimental_pd_histogram_v1',
        'promotion_allowed': False,
        'visibility': 'teacher_only_training_labels',
        'limitations': ['legacy decoder correctness unverified',
                        'snapshot-weighted, correlated samples',
                        'single-map normal-AI coverage; no Easy transfer verified',
                        'no province-value or border conditioning yet'],
        'accepted_snapshots': dict(accepted), 'rejected_snapshots': dict(rejected),
        'split_groups': {k: sorted(v) for k, v in groups.items()},
        'histograms': {s: {k: dict(v) for k, v in h.items()} for s, h in hist.items()},
    }
