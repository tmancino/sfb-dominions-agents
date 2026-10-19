"""Dominions 6 manual siege work, in manual strength-squared units.

Wall values supplied here must use the same scale. Native displayed/internal
wall conversion and special-ability bonuses must be supplied explicitly; this
module does not silently treat unknown defenders or wall strength as zero.
Source: https://www.illwinter.com/dom6/dom6manual.pdf, Siege combat, pp. 71–72.
"""
import math


def unit_work(strength, *, flying=False, defending=False, mindless=False,
              animal=False, monkey=False, undisciplined=False, bonus=0):
    if (type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0
            or type(bonus) not in (int, float) or not math.isfinite(bonus) or bonus < 0):
        raise ValueError('finite nonnegative strength and explicit bonus required')
    work = strength * strength * (2 if flying else 1)
    if defending:
        work /= 2
        if mindless:
            work /= 8
        if animal and not monkey:
            work /= 2
        if undisciplined:
            work /= 2
    return work + bonus


def requirements(attacker_work, defender_repair, remaining_wall, *, desired_turns=3,
                 reinforcement_work=None):
    """Compute a scenario's net work and reinforcement need, not assault odds."""
    if type(desired_turns) is not int or desired_turns <= 0:
        raise ValueError('positive integer desired duration required')
    for value in (attacker_work, defender_repair, remaining_wall, reinforcement_work):
        if value is not None and (type(value) not in (int, float)
                                 or not math.isfinite(value) or value < 0):
            raise ValueError('finite nonnegative work and wall inputs required')
    if attacker_work is None or defender_repair is None or remaining_wall is None:
        return dict(status='unknown', turns_to_breach=None, additional_work=None,
                    additional_units=None, basis='missing wall or force hypothesis')
    net = attacker_work - defender_repair
    required = 0 if remaining_wall == 0 else defender_repair + remaining_wall / desired_turns
    deficit = max(0, required - attacker_work)
    return dict(status='breached' if remaining_wall == 0 else 'progressing' if net > 0 else 'stalled',
                net_work=net, required_work=required, additional_work=deficit,
                turns_to_breach=0 if remaining_wall == 0 else math.ceil(remaining_wall / net) if net > 0 else None,
                additional_units=math.ceil(deficit / reinforcement_work) if reinforcement_work else None,
                basis='conditional manual-scale siege arithmetic; assault capability evaluated separately')
