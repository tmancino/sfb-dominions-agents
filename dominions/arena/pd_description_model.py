"""Fit observed PD wording to native teacher labels; never invent phrase bands."""

from collections import Counter, defaultdict


def normalize(text):
    return ' '.join(text.casefold().replace('defense', 'defence').split())


def fit(rows):
    """Require verified same-game/turn/province observation-to-label joins upstream."""
    hist = defaultdict(Counter)
    groups = set()
    for row in rows:
        if row.get('pair_verified') is not True:
            raise ValueError('verified observation/native label pair required')
        text = normalize(row['description'])
        pd = row['native_pd']
        if not text or type(pd) is not int or pd < 0:
            raise ValueError('nonempty observed text and nonnegative integer PD required')
        hist[text][pd] += 1
        groups.add(row['source_group'])
    return {'schema': 'empirical_pd_description_v1',
            'source_groups': sorted(groups),
            'histograms': {k: dict(v) for k, v in hist.items()},
            'promotion_allowed': False}


def predict(model, description):
    counts = model['histograms'].get(normalize(description or ''))
    if not counts:
        return None  # caller uses the contextual no-report prior
    total = sum(counts.values())
    return {'probabilities': {int(k): v / total for k, v in counts.items()},
            'samples': total, 'basis': 'empirical observed-description distribution',
            'bounds_verified': False}


def pair_observation(observation, label):
    """Join separately sourced player wording and native teacher PD.

    Upstream readers must verify artifact hashes. Identity checks here prevent
    stale reports from being paired with current truth or another campaign.
    """
    if observation.get('visibility') != 'player_observation':
        raise ValueError('description must come from player observation')
    if label.get('visibility') != 'teacher_only':
        raise ValueError('PD label must come from native teacher evidence')
    for key in ('source_group', 'game_id', 'turn', 'province_id'):
        if observation.get(key) is None or observation[key] != label.get(key):
            raise ValueError(f'observation/label mismatch: {key}')
    for source in (observation, label):
        digest = source.get('sha256', '')
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('source SHA256 required')
    return {'description': observation['description'], 'native_pd': label['native_pd'],
            'source_group': observation['source_group'], 'game_id': observation['game_id'],
            'turn': observation['turn'], 'province_id': observation['province_id'],
            'observation_sha256': observation['sha256'], 'label_sha256': label['sha256'],
            'pair_verified': True}


def evaluate(training, held_out):
    """Compare observed-text predictions with native truth in separate groups.

    Group related runs/scenarios together upstream. Teacher PD is a training
    target and evaluation label, never an input to the held-out prediction.
    Unseen wording uses PD 10 solely as this benchmark's explicit baseline.
    """
    training, held_out = list(training), list(held_out)
    if not training or not held_out:
        raise ValueError('empty training or held-out data')
    model = fit(training)
    fit(held_out)  # enforce the same verified-label requirements
    if set(model['source_groups']) & {row['source_group'] for row in held_out}:
        raise ValueError('training and held-out source groups overlap')
    training_games = {row['game_id'] for row in training if row.get('game_id') is not None}
    if training_games & {row.get('game_id') for row in held_out}:
        raise ValueError('training and held-out game identities overlap')
    error = baseline_error = covered = 0
    crps = interval_hits = interval_width = 0
    for row in held_out:
        prediction = predict(model, row['description'])
        probabilities = {10: 1.0}
        if prediction is not None:
            covered += 1
            probabilities = prediction['probabilities']
        estimate = _quantile(probabilities, .5)
        low, high = (_quantile(probabilities, q) for q in (.1, .9))
        truth = row['native_pd']
        interval_hits += low <= truth <= high
        interval_width += high - low
        # Proper distribution score: penalizes both error and misplaced certainty.
        crps += sum(p * abs(pd - truth) for pd, p in probabilities.items()) - .5 * sum(
            p * q * abs(pd - other)
            for pd, p in probabilities.items() for other, q in probabilities.items())
        error += abs(estimate - row['native_pd'])
        baseline_error += abs(10 - row['native_pd'])
    count = len(held_out)
    return {'samples': count, 'description_coverage': covered / count,
            'description_mae': error / count, 'pd10_mae': baseline_error / count,
            'description_crps': crps / count, 'pd10_crps': baseline_error / count,
            'central_80_coverage': interval_hits / count,
            'central_80_mean_width': interval_width / count,
            'unseen_description_fallback': 10, 'promotion_allowed': False}


def _quantile(probabilities, level):
    cumulative = 0
    for pd, probability in sorted(probabilities.items()):
        cumulative += probability
        if cumulative >= level:
            return pd
    return max(probabilities)


def pair_artifacts(observation, label, observation_path, label_path):
    """Verify source bytes before pairing extracted observation/teacher records.

    Hash verification establishes artifact integrity, not extraction correctness:
    the capture reader must establish identity and extract text/PD from these
    artifacts. Screenshot wording must never be generated from teacher PD.
    """
    import hashlib
    from pathlib import Path

    for record, path in ((observation, observation_path), (label, label_path)):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest != record.get('sha256'):
            raise ValueError(f'source artifact hash mismatch: {path}')
    return pair_observation(observation, label)
