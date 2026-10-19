"""Joint win and two-sided attrition training with explicit missing targets."""
import math

import torch
import torch.nn.functional as F


def joint_loss(logits, targets, *, weights=None):
    """Three targets: attacker win, attacker death fraction, defender death fraction.

    Optional fourth/fifth targets are attacker/defender commander fractions.
    Use None for unobserved targets, including fractions with unresolved deaths.
    Fractions refer to a caller-declared participant category and denominator.
    BCE is a soft-target objective for fractions, not a count likelihood or
    calibrated uncertainty estimate. Each observed head has an explicit weight.
    """
    # Optional final heads are attacker and defender commander loss fractions.
    weights = (1.0,) * len(targets) if weights is None else weights
    if len(targets) not in (3, 5) or logits.shape != (len(targets),) or len(weights) != len(targets):
        raise ValueError('three or five matching logits, targets and weights required')
    if not torch.isfinite(logits).all():
        raise ValueError('finite logits required')
    if any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError('finite nonnegative head weights required')
    terms, active_weights = [], []
    for index, (target, weight) in enumerate(zip(targets, weights)):
        if target is None:
            continue
        if type(target) not in (int, float, bool) or not math.isfinite(target) or not 0 <= target <= 1:
            raise ValueError('observed targets must be fractions in [0,1]')
        if index == 0 and target not in (0, 1):
            raise ValueError('winner label must be binary')
        if weight:
            terms.append(weight * F.binary_cross_entropy_with_logits(
                logits[index], logits.new_tensor(float(target))))
            active_weights.append(weight)
    if not terms:
        raise ValueError('at least one positively weighted observed target required')
    return torch.stack(terms).sum() / sum(active_weights)
