"""Offline empire-score baseline; no hidden score access in the policy runtime."""

import math
import statistics
from collections import defaultdict


def quantile(values, probability):
    if not values or not 0 <= probability <= 1:
        raise ValueError('nonempty values and probability in [0,1] required')
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def evaluate(train, test):
    """Rows: (nation/checkpoint key, province count, army score).

    Caller must partition by source design before invoking. Compare identical test
    rows; interval coverage is descriptive, not calibrated conditional coverage.
    """
    ratios = defaultdict(list)
    raw = defaultdict(list)
    for key, provinces, army in train:
        if provinces <= 0 or army < 0:
            raise ValueError('requires living nations with nonnegative army score')
        ratios[key].append(army / provinces)
        raw[key].append(army)
    fitted = {k: [quantile(v, p) for p in (.1, .5, .9)] for k, v in ratios.items()}
    errors, base_errors, widths, covered = [], [], [], []
    hidden_covered, hidden_widths = [], []
    hidden_ranges = {k: [quantile(v, p) for p in (.1, .9)] for k, v in raw.items()}
    missing = 0
    for key, provinces, army in test:
        if provinces <= 0 or army < 0:
            raise ValueError('requires living nations with nonnegative army score')
        if key not in fitted:
            missing += 1
            continue
        low, median, high = [v * provinces for v in fitted[key]]
        errors.append(abs(median - army))
        base_errors.append(abs(statistics.median(raw[key]) - army))
        covered.append(low <= army <= high)
        widths.append(high - low)
        hidden_low, hidden_high = hidden_ranges[key]
        hidden_covered.append(hidden_low <= army <= hidden_high)
        hidden_widths.append(hidden_high - hidden_low)
    return {'training_rows': len(train), 'test_rows': len(errors),
            'unsupported_test_rows': missing, 'ratio_quantiles': fitted,
            'mae': statistics.mean(errors) if errors else None,
            'nation_turn_only_mae': statistics.mean(base_errors) if errors else None,
            'nominal_80_interval_coverage': statistics.mean(covered) if covered else None,
            'mean_interval_width': statistics.mean(widths) if widths else None,
            'province_count_hidden': {
                'nominal_80_interval_coverage': statistics.mean(hidden_covered) if hidden_covered else None,
                'mean_interval_width': statistics.mean(hidden_widths) if hidden_widths else None,
                'scope': 'nation and checkpoint only; conditional on living nations; no sightings',
            },
            'promotion_allowed': False}
