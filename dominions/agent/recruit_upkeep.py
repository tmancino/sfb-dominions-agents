"""Standard recruited-unit maintenance; Dom6 manual, national summary p24.

Uses the current recruitment quote, not BaseU's sometimes encoded basecost.
This is a marginal planning estimate, not a native rounded hosting charge.
Summons, existing prophets and transformed units are outside this API.
"""
import sqlite3
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=4)
def half_upkeep_types(db) -> frozenset[int] | None:
    """Every unit TYPE the manual charges at half rate -- sacred (`holy`) or `slave`.

    Same p24 rule `quote` applies to one unit, read once for the whole roster instead of
    one connection per unit. `None` when the oracle cannot answer (no database, or a
    `BaseU` without both columns): a caller must then refuse to report an upkeep, never
    assume the full rate for everything.
    """
    if db is None:
        return None
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as con:
        columns = {r[1] for r in con.execute('PRAGMA table_info(BaseU)')}
        if not {'holy', 'slave'} <= columns:
            return None
        out = set()
        for unit_id, holy, slave in con.execute('SELECT id, holy, slave FROM BaseU'):
            if any(str(v or '').strip() not in {'', '0', '1'} for v in (holy, slave)):
                continue
            if any(str(v or '').strip() == '1' for v in (holy, slave)):
                try:
                    out.add(int(unit_id))
                except (TypeError, ValueError):
                    continue
    return frozenset(out)


def quote(db, unit_id, gold):
    if db is None:
        return None
    with sqlite3.connect(f'file:{db}?mode=ro', uri=True) as con:
        columns = {r[1] for r in con.execute('PRAGMA table_info(BaseU)')}
        if not {'holy', 'slave'} <= columns:
            return None
        row = con.execute('SELECT holy, slave FROM BaseU WHERE id=?', (unit_id,)).fetchone()
    if row is None or any(str(v or '').strip() not in {'', '0', '1'} for v in row):
        return None
    half = any(str(v or '').strip() == '1' for v in row)
    return {'gold_per_turn': float(gold) / (30 if half else 15),
            'basis': 'Dom6 manual p24; recruitment gold /30 sacred or slave, otherwise /15',
            'scope': 'standard newly recruited unit; excludes future transformations and rounding'}


def research_capacity(obs, requested, gold, upkeep, horizon):
    """Stress-test discretionary recruitment against one fresh hosting report.

    Assumes the reported burden and current income persist over the investment
    horizon. Casualties, captures and other spending can change them. This is
    an explicit planning scenario, never an exact upkeep or survival forecast.
    The joint budget must still arbitrate all actual purchases.
    """
    from math import floor, isfinite

    result = {'turn': obs.turn, 'requested': requested, 'allowed': requested,
              'assessed': False, 'basis': 'no unique fresh upkeep report or missing cashflow inputs'}
    reports = [m['upkeep_outcome'] for m in obs.messages
               if m.get('upkeep_outcome')
               and m['upkeep_outcome'].get('report_turn') == obs.turn]
    state = obs.nation_state or {}
    if len(reports) != 1 or upkeep is None:
        return result
    charge = reports[0].get('upkeep_gold')
    cash, income = state.get('gold'), state.get('income')
    marginal = upkeep.get('gold_per_turn')
    if any(type(v) not in (int, float) or not isfinite(v) or v < 0
           for v in (charge, cash, income, marginal, gold, horizon)) or gold == 0:
        return result
    # Pay recruitment now, then cover each season's net outflow. Flat positive
    # cashflow is never borrowed to pay an unaffordable up-front purchase.
    headroom = cash + horizon * (income - charge)
    count = min(requested, floor(cash / gold),
                max(0, floor(headroom / (gold + horizon * marginal))))
    return {**result, 'assessed': True, 'allowed': count,
            'reported_upkeep_gold': charge, 'current_income': income, 'current_gold': cash,
            'marginal_upkeep_gold': marginal, 'horizon': horizon,
            'basis': 'flat reported upkeep/current income scenario; upfront and horizon cash must remain nonnegative',
            'limitations': 'not current-roster upkeep; excludes future ownership/roster changes and other spending'}


def mixed_capacity(capacity, offers):
    """Relax a one-type count cap; joint selection enforces actual mixed costs.

    Separate minimum upfront and total costs give an upper bound only. They
    need not describe the same mage. Unknown upkeep cannot supply this bound.
    """
    from math import floor

    if not capacity.get('assessed'):
        return capacity
    eligible = [o for o in offers if o.get('upkeep_known')
                and o.get('recruit_gold', 0) > 0]
    if not eligible:
        return capacity
    cash = capacity['current_gold']
    headroom = cash + capacity['horizon'] * (
        capacity['current_income'] - capacity['reported_upkeep_gold'])
    allowed = min(capacity['requested'], floor(cash / min(o['recruit_gold'] for o in eligible)),
                  max(0, floor(headroom / min(o['recruit_gold'] + o['upkeep_over_horizon']
                                             for o in eligible))))
    return {**capacity, 'allowed': allowed,
            'primary_type_allowed': capacity['allowed'],
            'scope': 'mixed-recruit count upper bound; actual joint upfront and horizon budgets required'}
