"""Versioned experimental combat targets with separate participant categories."""
from dominions.arena.combat_evaluation import eligible
from dominions.arena.combat_loss_targets import build
from dominions.arena.national_outcome import strategic_features

SCHEMA = 'experimental_national_combat_typed_v2'
CATEGORIES = ('soldiers', 'commanders', 'mounts')


def targets(rows, *, feature_builder=strategic_features):
    """Independent masks per category; missing labels never become zero losses."""
    accepted, excluded = eligible(rows)
    result = []
    for row in accepted:
        winner = row['labels'].get('winner') or {}
        if not winner.get('direction_line') or winner.get('attacker_nation') != 60:
            continue
        if winner.get('winner_nation') not in (60, winner.get('defender_nation')):
            continue
        deployment = row['inputs']['deployment']
        if any(u.get('nation') != 60 for u in deployment['units']):
            raise ValueError('training deployment must contain only own units')
        casualties = row['labels'].get('casualties') or {'units': []}
        loss = build(deployment, casualties)['groups']
        result.append({'features': feature_builder(row['inputs']),
                       'win': int(winner['winner_nation'] == 60),
                       'group': row['split_group'],
                       'loss_fraction': {k: loss[k]['death_fraction'] for k in CATEGORIES}})
    return result, excluded


def train(rows, *, feature_builder=strategic_features, feature_schema=None):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    data, excluded = targets(rows, feature_builder=feature_builder)
    groups = sorted({r['group'] for r in data})
    if len(groups) < 3 or len({r['win'] for r in data}) < 2:
        raise ValueError('requires three source games and both outcomes')
    win = make_pipeline(DictVectorizer(), LogisticRegression(max_iter=2000, random_state=0))
    win.fit([r['features'] for r in data], [r['win'] for r in data])
    losses, coverage = {}, {}
    for category in CATEGORIES:
        known = [r for r in data if r['loss_fraction'][category] is not None]
        category_groups = sorted({r['group'] for r in known})
        coverage[category] = {'rows': len(known), 'source_groups': category_groups}
        if len(category_groups) < 3:
            losses[category] = None
            continue
        estimator = make_pipeline(DictVectorizer(), RandomForestRegressor(
            n_estimators=100, max_depth=4, min_samples_leaf=3, random_state=0))
        losses[category] = estimator.fit([r['features'] for r in known],
                                         [r['loss_fraction'][category] for r in known])
    return {'schema': SCHEMA, 'feature_schema': feature_schema or 'legacy_strategic', 'win': win, 'losses': losses, 'coverage': coverage,
            'rows': len(data), 'source_groups': groups, 'excluded': excluded,
            'calibrated': False, 'promotion_allowed': False,
            'cost_scope': 'Category fractions only; no replacement cost or leadership utility implied.'}
