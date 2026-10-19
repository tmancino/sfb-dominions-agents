"""Held-out prediction diagnostics; no thresholds or attack policy are fitted here."""

import math


def report(labels, probabilities, ratios=None, *, outcome="province ownership transition"):
    if ratios is None:
        ratios = [None] * len(labels)
    rows = list(zip(labels, probabilities, ratios, strict=True))
    if not rows:
        raise ValueError('calibration requires observations')
    for label, probability, ratio in rows:
        if label not in (0, 1) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('invalid binary outcome or probability')
        if ratio is not None and (not math.isfinite(ratio) or ratio < 0):
            raise ValueError('invalid force ratio')

    def summarize(selected):
        n = len(selected)
        return dict(
            n=n,
            successes=sum(y for y, _, _ in selected),
            mean_probability=sum(p for _, p, _ in selected) / n if n else None,
            observed_success_rate=sum(y for y, _, _ in selected) / n if n else None,
            brier=sum((p - y) ** 2 for y, p, _ in selected) / n if n else None,
        )

    bins = [(0, .2), (.2, .5), (.5, .8), (.8, 1.0000001)]
    probability_bins = [dict(lower=lo, upper=min(hi, 1), **summarize(
        [r for r in rows if lo <= r[1] < hi])) for lo, hi in bins]
    ratio_bins = [(0, .25), (.25, .5), (.5, 1), (1, 2), (2, math.inf)]
    force_bins = [dict(lower=lo, upper=hi if math.isfinite(hi) else None,
                       **summarize([r for r in rows if r[2] is not None and lo <= r[2] < hi]),
                       high_confidence=summarize([r for r in rows if r[2] is not None and lo <= r[2] < hi and r[1] >= .8]))
                  for lo, hi in ratio_bins]
    return dict(outcome=outcome, overall=summarize(rows), probability_bins=probability_bins,
                missing_force_ratio=sum(r[2] is None for r in rows),
                force_ratio_bins=force_bins,
                scope='Descriptive held-out errors; rows may share source games; no independence or deployment support claim')
