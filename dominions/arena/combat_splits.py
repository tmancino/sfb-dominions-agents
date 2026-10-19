"""Unseen-action evaluation with source-game exclusion across recipe variants."""
import hashlib
import json


def recipe_holdouts(rows):
    if any(not isinstance(r.get('split_group'), str) or not r['split_group'] for r in rows):
        raise ValueError('explicit nonempty source game group required')
    recipes = [hashlib.sha256(json.dumps(r['action_features'], sort_keys=True,
                                        allow_nan=False).encode()).hexdigest() for r in rows]
    splits = []
    for recipe in sorted(set(recipes)):
        test = [i for i, key in enumerate(recipes) if key == recipe]
        excluded = {rows[i]['split_group'] for i in test}
        train = [i for i, r in enumerate(rows) if r['split_group'] not in excluded]
        splits.append({'held_out_recipe': recipe, 'test_indices': test,
                       'train_indices': train, 'excluded_source_groups': sorted(excluded)})
    return splits


def matchup_holdouts(rows, *, unordered=True):
    """Hold out focal type pairs across counts, with source-state exclusion.

    Input rows name attacker_type, defender_type and an explicit source lineage
    split_group. Default groups both directions. IDs select splits only; they
    must not become numeric model inputs. Shared support leaders are permitted.
    """
    rows = list(rows)
    if not rows:
        raise ValueError('nonempty matchup rows required')
    if type(unordered) is not bool:
        raise ValueError('explicit boolean direction grouping required')
    keys = []
    for row in rows:
        source = row.get('split_group')
        pair = (row.get('attacker_type'), row.get('defender_type'))
        if not isinstance(source, str) or not source:
            raise ValueError('explicit nonempty source lineage required')
        if any(type(t) is not int or t <= 0 for t in pair):
            raise ValueError('positive integer focal types required')
        keys.append(tuple(sorted(pair)) if unordered else pair)
    splits = []
    for pair in sorted(set(keys)):
        test = [i for i, key in enumerate(keys) if key == pair]
        excluded = {rows[i]['split_group'] for i in test}
        train = [i for i, row in enumerate(rows) if row['split_group'] not in excluded]
        splits.append({'held_out_types': list(pair), 'unordered': unordered,
                       'train_indices': train, 'test_indices': test,
                       'excluded_source_groups': sorted(excluded)})
    return splits
