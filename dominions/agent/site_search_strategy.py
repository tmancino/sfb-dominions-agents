"""Price incremental site discoveries as a stream, not a one-turn reward.

No hidden live sites are read. Empirical discovery priors and economic policy
are separate: these initial prices/retention/horizon assumptions are uncalibrated.
"""
from functools import lru_cache
from math import isfinite
from pathlib import Path

from omegaconf import OmegaConf


@lru_cache(maxsize=1)
def defaults():
    path = Path(__file__).resolve().parents[1] / 'configs/site_search_policy.yaml'
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def policy(overrides=None):
    result = dict(defaults())
    if overrides:
        if set(overrides) - result.keys():
            raise ValueError('unknown site-search parameter')
        result.update(overrides)
    for key, value in result.items():
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError('site-search parameters must be finite nonnegative numbers')
    if not 0 < result['discount'] <= 1 or not 0 <= result['retention'] <= 1:
        raise ValueError('discount and retention must be probabilities')
    for key in ('reference_end_turn', 'minimum_remaining_turns', 'maximum_remaining_turns',
                'max_stops', 'beam_width', 'max_travel'):
        if type(result[key]) is not int:
            raise ValueError('search horizon and routing limits must be integers')
    if (not 1 <= result['max_stops'] <= 5 or not 1 <= result['beam_width'] <= 64
            or not 1 <= result['max_travel'] <= 12
            or not 0 <= result['minimum_remaining_turns'] <= result['maximum_remaining_turns'] <= 500):
        raise ValueError('search policy exceeds bounded planning limits')
    return result


def income_value(discovery, turn, *, delay=0, parameters=None):
    """Gross incremental return. Research/travel are charged by competing duty bids.

    `delay` is travel/earlier searching before this search's resolution. The first
    possible dividend is the following turn. Unknown special site benefits and
    resource income are deliberately omitted. Gem yield remains aggregate because
    the existing discovery prior does not retain the output gem color distribution.
    """
    settings = policy(parameters)
    if type(turn) is not int or turn < 0 or type(delay) is not int or delay < 0:
        raise ValueError('turn and delay must be nonnegative integers')
    horizon = min(settings['maximum_remaining_turns'],
                  max(settings['minimum_remaining_turns'], settings['reference_end_turn'] - turn))
    rate = settings['discount'] * settings['retention']
    annuity = sum(rate ** t for t in range(delay + 1, horizon + 1))
    gems, gold = discovery.get('gems', 0), discovery.get('gold', 0)
    if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in (gems, gold)):
        raise ValueError('discovery income must be finite and nonnegative')
    value = (gems * settings['gem_gold'] + gold) * annuity
    return {'gross_value': value, 'remaining_turns': horizon, 'delay': delay,
            'discounted_income_turns': annuity, 'gem_gold': settings['gem_gold'],
            'discount': settings['discount'], 'retention': settings['retention'],
            'basis': 'incremental expected gem/gold stream; uncalibrated economic assumptions'}
