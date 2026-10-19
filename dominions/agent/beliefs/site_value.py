"""Value undiscovered gem-income potential without counting known income twice.

The empirical prior predicts total gem income, not the number of hidden sites.
Its label provenance must distinguish fully searched provinces from partial
surveys; partial-survey data only estimates realizable income under that policy.
"""
from dominions.agent.beliefs.income_prior import estimate, fit


def fit_sites(samples):
    return {**fit([{**s, 'income': s['gem_income']} for s in samples]),
            'quantity': 'total_gem_income_per_turn'}


def potential(prior, province, known_income, realization=0.5, *, excluded_games=()):
    if not 0 <= realization <= 1:
        raise ValueError('site realization must be in [0, 1]')
    if prior.get('quantity') != 'total_gem_income_per_turn':
        raise ValueError('site prior must predict total gem income')
    prediction = estimate(prior, province, excluded_games=excluded_games)
    if prediction is None:
        return None
    residual = max(0.0, prediction['mean'] - known_income)
    return {**prediction, 'known_income': known_income, 'undiscovered_expected_income': residual,
            'realization': realization, 'realizable_expected_income': residual * realization}
