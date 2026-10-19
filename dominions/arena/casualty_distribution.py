"""Experimental categorical casualty-count targets and explicit tail summaries."""
import torch


def interval_loss(logits, *, total, lower, upper):
    """Negative log probability assigned to an observed inclusive death interval.

    One logit per possible count 0..total. Exact labels have lower==upper.
    Fully unknown intervals are rejected: they provide no learning signal.
    Partial bounds require a defensible observation process; this objective
    alone does not correct outcome-dependent censoring or prove calibration.
    """
    if (type(total) is not int or total < 1 or type(lower) is not int
            or type(upper) is not int or not 0 <= lower <= upper <= total):
        raise ValueError('valid integer count and bounds required')
    if logits.shape != (total + 1,) or not torch.isfinite(logits).all():
        raise ValueError('one finite logit per possible death count required')
    if lower == 0 and upper == total:
        raise ValueError('fully unknown interval has no training signal')
    log_probs = torch.log_softmax(logits, dim=0)
    return -torch.logsumexp(log_probs[lower:upper + 1], dim=0)


def summarize(logits, *, catastrophic_count):
    """Return expected deaths and P(deaths >= threshold), without calibration claims."""
    if logits.ndim != 1 or logits.numel() < 2 or not torch.isfinite(logits).all():
        raise ValueError('finite count logits required')
    total = logits.numel() - 1
    if type(catastrophic_count) is not int or not 0 <= catastrophic_count <= total:
        raise ValueError('catastrophic threshold must be a possible count')
    probs = torch.softmax(logits, dim=0)
    return {'expected_deaths': (probs * torch.arange(total + 1, device=logits.device)).sum(),
            'catastrophic_probability': probs[catastrophic_count:].sum(),
            'count_probabilities': probs}
