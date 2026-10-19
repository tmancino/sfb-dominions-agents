"""Incremental conditional siege support value, before travel/research costs."""
import math


def scenario_deltas(baseline, supported, target_value):
    """Signed paired EV changes; None means unavailable, never zero evidence."""
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    if not finite(target_value) or target_value < 0:
        return None
    before, after = baseline.get('forecasts', []), supported.get('forecasts', [])
    if not before or len(before) != len(after):
        return None
    deltas = []
    for a, b in zip(before, after, strict=True):
        if a.get('hypothesis') != b.get('hypothesis'):
            return None
        values = []
        for row in (a, b):
            f = row.get('forecast') or {}
            p, loss = f.get('p_win'), f.get('exp_loss_gold')
            if not finite(p) or not 0 <= p <= 1 or not finite(loss) or loss < 0:
                return None
            values.append(p * target_value - loss)
        deltas.append(values[1] - values[0])
    return deltas


def improvement(baseline, supported, target_value):
    deltas = scenario_deltas(baseline, supported, target_value)
    return max(0.0, min(deltas)) if deltas is not None else None
