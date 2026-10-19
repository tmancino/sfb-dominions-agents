"""Training-side unit identity gate; excludes ambiguity without inventing labels."""

from collections import Counter


def screen_snapshot(rows, *, game_id, turn, map_provinces, participants):
    """Require exact snapshot scope and caller-verified map/participant sets.

    Duplicate identities are quarantined in full, not resolved by guessing which
    record looks plausible. Off-map records are excluded from local-army labels,
    not classified as dead. Valid output still requires decoder/mount validation.
    """
    if not map_provinces or not participants:
        raise ValueError('verified map provinces and participants required')
    if any(r['game_id'] != game_id or r['turn'] != turn for r in rows):
        raise ValueError('mixed game or turn in snapshot')
    counts = Counter(r['instance_id'] for r in rows)
    accepted, excluded = [], []
    for row in rows:
        if counts[row['instance_id']] > 1:
            reason = 'ambiguous_identity'
        elif row['nation'] not in participants:
            reason = 'outside_participants'
        elif row['province'] not in map_provinces:
            reason = 'outside_verified_map'
        elif row['current_hp'] <= 0:
            reason = 'no_positive_hp'
        else:
            accepted.append(dict(row))
            continue
        excluded.append({'instance_id': row['instance_id'], 'reason': reason})
    return {'rows': accepted, 'excluded': excluded,
            'promotion_allowed': False, 'scope': 'identity and membership screen only'}


def identity_changes(before, after):
    """Flag cross-snapshot identity changes without inventing casualty labels.

    Commander/type changes may be game mechanics or decoder errors. Missing
    identities are not automatically dead; callers need battle-specific evidence.
    """
    def indexed(rows):
        result = {}
        for row in rows:
            key = row['instance_id']
            if key in result:
                raise ValueError('duplicate snapshot identity')
            result[key] = row
        return result

    pre, post = indexed(before), indexed(after)
    changes = []
    for iid in sorted(pre.keys() & post.keys()):
        fields = {key: [pre[iid].get(key), post[iid].get(key)]
                  for key in ('type_id', 'nation', 'is_commander')
                  if pre[iid].get(key) != post[iid].get(key)}
        if fields:
            changes.append({'instance_id': iid, 'fields': fields})
    return {'changes': changes, 'missing_ids': sorted(pre.keys() - post.keys()),
            'new_ids': sorted(post.keys() - pre.keys()), 'death_labels_inferred': False}


def mask_legacy_commander_roles(rows):
    """Adapt snapshots known to use the historical no-squad commander heuristic.

    Only call for proven legacy lineage, never modern observed commander rows.
    Keep the raw flag for audit but expose the actual role as unknown until
    independently recovered. Do not infer mage or pretender identity from it.
    """
    return [dict(row, legacy_is_commander=row.get('is_commander'), is_commander=None,
                 commander_role_basis='unknown; legacy flag inferred from absent squad',
                 commander_role_verified=False) for row in rows]
