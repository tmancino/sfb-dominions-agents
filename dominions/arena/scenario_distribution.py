"""Descriptive conditional samples, not calibrated probabilities or confidence bounds."""
import math
from collections import defaultdict


def pd_case_budget(distribution, *, max_cases, provenance):
    """Allocate an offline PD sensitivity budget without discarding tail mass.

    A PD marginal does not specify the enemy army, population roster or magic.
    Caller must construct those explicit hypotheses before battle sampling.
    """
    if type(max_cases) is not int or max_cases < 1:
        raise ValueError('positive integer case budget required')
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError('explicit PD distribution provenance required')
    if not distribution or any(
        type(k) is not int or k < 0 or type(w) not in (int, float)
        or not math.isfinite(w) or w < 0 for k, w in distribution.items()
    ) or not math.isclose(sum(distribution.values()), 1, rel_tol=0, abs_tol=1e-12):
        raise ValueError('normalized nonnegative PD distribution required')
    selected = sorted((k for k, w in distribution.items() if w > 0),
                      key=lambda k: (-distribution[k], k))[:max_cases]
    return {
        'selected_levels': selected,
        'weights': dict(distribution),
        'selected_mass': sum(distribution[k] for k in selected),
        'untested_mass': sum(w for k, w in distribution.items() if k not in selected),
        'provenance': provenance,
        'live_ready': False,
        'scope': 'offline PD marginal sampling budget; no tail renormalization or attack authority',
    }


def weighted_summary(rows, weights, *, provenance):
    """Descriptive mixture under an explicit prior, with untested mass preserved.

    Callers must fingerprint the complete fixed own-force experiment recipe.
    These bounds cover untested scenarios and unresolved casualty labels only;
    they do not cover sampling error, prior error or unmodeled combat conditions.
    """
    rows = list(rows)
    if not provenance or not isinstance(provenance, str):
        raise ValueError('explicit weight provenance required')
    if (not weights or any(type(w) not in (int, float) or not math.isfinite(w) or w < 0
                           for w in weights.values())
            or not math.isclose(sum(weights.values()), 1, rel_tol=0, abs_tol=1e-12)):
        raise ValueError('weights must be finite nonnegative numbers summing to one')
    fingerprints = {r.get('force_fingerprint') for r in rows}
    if (len(fingerprints) != 1 or any(not isinstance(f, str) or len(f) != 64 or
                                    any(c not in '0123456789abcdef' for c in f)
                                    for f in fingerprints)):
        raise ValueError('same explicit own force fingerprint required')
    result = summarize(rows)
    cases = {c['case']: c for c in result['cases']}
    if set(cases) - set(weights):
        raise ValueError('unweighted sampled cases')
    untested = [key for key, weight in weights.items() if weight > 0 and key not in cases]
    missing = sum(weights[key] for key in untested)
    win = sum(weights[key] * c['observed_win_fraction'] for key, c in cases.items())
    losses = {}
    for category in ('soldiers', 'commanders', 'mounts'):
        totals = {c['casualties'][category]['deployed'] for c in cases.values()}
        if len(totals) != 1:
            raise ValueError('scenario mixes different own force sizes')
        n = next(iter(totals))
        bounds = [sum(weights[key] * c['casualties'][category]['sample_mean_death_bounds'][i]
                      for key, c in cases.items()) for i in (0, 1)]
        bounds[1] += missing * n
        losses[category] = bounds
    return {**result, 'weights': dict(weights), 'weight_provenance': provenance,
            'force_fingerprint': next(iter(fingerprints)),
            'covered_mass': 1 - missing, 'untested_cases': untested,
            'weighted_observed_win_bounds': [win, min(1, win + missing)],
            'weighted_mean_death_bounds': losses,
            'scope': 'Descriptive prior-weighted samples only. Bounds cover untested prior mass '
                     'and unresolved casualties, not statistical confidence or model error. '
                     'No renormalization over covered cases; no live attack authority.'}


def summarize(rows):
    cases = defaultdict(list)
    seen = set()
    for row in rows:
        if not row['verified']:
            raise ValueError('unverified scenario sample')
        capture = row['capture']
        if capture in seen:
            raise ValueError('duplicate capture')
        seen.add(capture)
        cases[row['case']].append(row['report'])
    results = []
    for case, reports in sorted(cases.items()):
        n = len(reports)
        wins = sum(r['opponent']['winner_nation'] == 60 for r in reports)
        losses = {}
        for category in ('soldiers','commanders','mounts'):
            groups = [r['casualties']['groups'][category] for r in reports]
            totals = {g['total'] for g in groups}
            if len(totals) != 1:
                raise ValueError('scenario mixes different own force sizes')
            bounds = [g['death_count_bounds'] for g in groups]
            losses[category] = {
                'deployed': next(iter(totals)),
                'sample_death_bounds': bounds,
                'sample_mean_death_bounds': [sum(b[i] for b in bounds)/n for i in (0,1)],
                'unresolved_participants': sum(g['unknown'] for g in groups),
            }
        results.append({'case':case,'samples':n,'wins':wins,'observed_win_fraction':wins/n,
                        'source_games':sorted({r['game_id'] for r in reports}),
                        'casualties':losses})
    return {'cases':results,'live_ready':False,
            'scope':'Descriptive samples conditional on each assumed scenario; no pooling across unweighted cases. Death bounds reflect missing labels, not statistical confidence. Source-game count is not proof of independent random draws.'}
