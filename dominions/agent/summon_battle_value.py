"""Marginal combat value for a summoned chassis.

This module deliberately does not price a chassis from its database cost.  A
summon is useful only insofar as the current deployment model says that adding
it changes a real army's outcome.  Callers must provide the current and
counterfactual deployment rows produced by the live GNN/assessment path.
"""
from __future__ import annotations

import math


def _finite(row, key):
    value = row.get(key) if isinstance(row, dict) else None
    return float(value) if isinstance(value, (int, float)) and math.isfinite(float(value)) else None


def marginal_battle_value(current, counterfactual, *, target_value=None,
                          gem_cost=0.0, gem_price=0.0, research_cost=0.0):
    """Return the observed-model marginal value of one summon.

    ``current`` and ``counterfactual`` are deployment assessment rows.  They
    must contain finite ``p_win`` and ``expected_loss_gold`` values.  The
    target value must be supplied by the current province belief or be present
    in both rows.  Missing model evidence fails closed; no unit-stat or static
    summon price is substituted.
    """
    if not isinstance(current, dict) or not isinstance(counterfactual, dict):
        return {"net_gain": None, "status": "unpriced", "basis": "deployment rows unavailable"}
    p0, p1 = _finite(current, "p_win"), _finite(counterfactual, "p_win")
    l0 = _finite(current, "expected_loss_gold")
    l1 = _finite(counterfactual, "expected_loss_gold")
    if any(v is None for v in (p0, p1, l0, l1)) or not (0 <= p0 <= 1 and 0 <= p1 <= 1):
        return {"net_gain": None, "status": "unpriced", "basis": "deployment outcome evidence incomplete"}
    if target_value is None:
        target_value = current.get("target_value")
    if not isinstance(target_value, (int, float)) or not math.isfinite(float(target_value)) or target_value < 0:
        return {"net_gain": None, "status": "unpriced", "basis": "current target value unavailable"}
    costs = (gem_cost, gem_price, research_cost)
    if any(not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0 for v in costs):
        return {"net_gain": None, "status": "unpriced", "basis": "summon opportunity cost unavailable"}
    outcome_delta = (p1 - p0) * float(target_value) + (l0 - l1)
    spend = float(gem_cost) * float(gem_price) + float(research_cost)
    net = outcome_delta - spend
    return {
        "net_gain": round(net, 6),
        "status": "priced",
        "outcome_delta": round(outcome_delta, 6),
        "p_win_delta": round(p1 - p0, 6),
        "loss_gold_delta": round(l1 - l0, 6),
        "spend": round(spend, 6),
        "basis": "current deployment model counterfactual: target value × Δp_win − Δexpected_loss − gem/research opportunity cost",
    }


def rows_for_target(rows, target):
    """Extract a current-target deployment row from a live assessment list."""
    return [row for row in (rows or ())
            if isinstance(row, dict) and row.get("target", row.get("to_province")) == target]


_STAT_FIELDS = ("hp", "prot", "att", "def", "str", "size", "weapon1damage", "weapon2damage")


def _stat_score(row):
    """Small rules-data combat surrogate; absent fields contribute no evidence."""
    if not isinstance(row, dict):
        return None
    vals = {key: row.get(key) for key in _STAT_FIELDS}
    nums = {key: float(value) for key, value in vals.items()
            if isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) >= 0}
    if not nums:
        return None
    # The score is dimensionless and only used relative to the same DB's
    # recruitable comparator set.  It is not a gold price or a win probability.
    return (nums.get("hp", 0) * 0.25 + nums.get("prot", 0) * 0.5
            + nums.get("att", 0) * 1.5 + nums.get("def", 0) * 1.5
            + nums.get("str", 0) * 0.5 + nums.get("size", 0) * 0.5
            + nums.get("weapon1damage", 0) + nums.get("weapon2damage", 0))


def stat_fallback_value(chassis, comparators, *, target_value, quantity=1):
    """Estimate gross battle benefit relative to observed recruitable troops.

    This fallback is deliberately labelled uncertain.  It supplies a positive
    relative utility for a capable summon so the portfolio can compare it
    against actual gem/research costs; it never claims calibrated p(win), and it
    requires an in-DB comparator population rather than a hand-written price.
    """
    own = _stat_score(chassis)
    peers = sorted(score for score in (_stat_score(row) for row in (comparators or ()))
                   if score is not None and score > 0)
    if own is None or not peers or not isinstance(target_value, (int, float)) or target_value < 0:
        return {"status": "unpriced", "value": None,
                "basis": "stat fallback requires chassis, recruitable comparators, and target value"}
    median = peers[len(peers) // 2]
    ratio = own / median
    value = float(target_value) * ratio * max(1, int(quantity))
    return {"status": "stat_fallback", "value": round(value, 6),
            "relative_strength": round(ratio, 6), "uncertainty": "uncalibrated stat-relative surrogate",
            "basis": "BaseU combat stats relative to observed recruitable comparator median; no gold price"}
