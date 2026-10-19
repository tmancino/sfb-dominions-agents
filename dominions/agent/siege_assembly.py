"""Conditional value of shortening a siege, distinct from winning the field battle."""
import math


def capture_horizon(assessment):
    times = [s.get('turns_to_breach') for s in assessment.get('siege_scenarios', [])]
    if not times or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in times):
        return None
    return math.ceil(max(times)) + 1  # breach, then storm


def improvement(before, after, target_value, travel_turns=1, discount=0.9):
    """Compare the same fort credit at two conditional completion times.

    This is a timing hypothesis, not a relief-survival probability or assault approval.
    Unknown/stalled durations do not manufacture an infinite improvement.
    """
    old, new = capture_horizon(before), capture_horizon(after)
    if old is None or new is None:
        return 0.0
    if not 0 < discount <= 1 or travel_turns < 0 or not math.isfinite(target_value):
        raise ValueError('invalid siege timing value')
    return max(0.0, target_value * (discount ** (new + travel_turns) - discount ** old))
