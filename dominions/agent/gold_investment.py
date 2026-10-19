"""Discretionary cash reserve; committed orders retain their own budget claims."""
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=1)
def parameters():
    return yaml.safe_load((Path(__file__).resolve().parents[1]
                           / 'configs/gold_investment.yaml').read_text())


def reserve(turn, trajectory=None):
    # Cash has no standing reserve: a current, named future purchase must
    # explain both the amount and when the money will be used.
    import math
    current = trajectory or {}
    plan = current.get('gold_purchase_plan') or {}
    if current.get('turn') != turn or not isinstance(plan, dict):
        return 0.0
    # HOARDING OUTRANKS A SAVING PLAN. `agent/baseline_pace.py` measures our treasury the
    # way PR #1421 measured the engine AI's -- in turns of income -- and the reference spent
    # down to 0.82-0.98 turns while our V12 games sat at 1.55-2.27. Gold already above that
    # band is not money that needs saving for later; holding MORE of it back is the failure
    # itself. The refusal only ever FREES gold for this turn's claims, never locks any up.
    pace = current.get('baseline_pace') or {}
    hoard = pace.get('treasury') or {}
    if pace.get('applicable') and hoard.get('readable') and hoard.get('hoarding'):
        return 0.0
    amount, due = plan.get('amount'), plan.get('purchase_turn')
    if (not isinstance(plan.get('purchase'), str) or not plan['purchase'].strip()
            or type(amount) not in (int, float) or not math.isfinite(amount) or amount <= 0
            or type(turn) is not int or type(due) is not int or due <= turn):
        return 0.0
    return float(amount)
