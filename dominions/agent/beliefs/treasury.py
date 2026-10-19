"""`Treasury`: what we can actually SPEND this turn, and what we cannot see.

Plain English. Every plan costs something. Before the strategist can say "take that province,
it needs 500 gold of troops and we have 250 of them already", something has to state the
purse honestly -- including the parts of the purse we cannot read yet, which must be reported
as UNKNOWN rather than assumed to be zero or infinite.

Written per turn into `belief_treasury`:

| field | source | status |
|---|---|---|
| `gold` | the nation record's treasury (`trn_nation.OFF_GOLD`) | DECODED, seven files, two nations |
| `income` | the nation record | decoded |
| `gem_income` | the nation record | decoded |
| `gold_delta` | this turn's gold minus last turn's | net cash flow only; does not isolate upkeep |
| `gems` | -- | pooled currency unavailable; use path-specific `belief_gem_stock` |
| `resource_points` | -- | UNKNOWN: `province.resources` is open |
| `recruit_points` | -- | UNKNOWN: not located |

A consumer must treat a NULL as "not knowable this turn" and refuse to plan against it, the
way the military lane already refuses an unpriced attack. That is why they are columns here
rather than absent: the gap is stated, and closing it is a decode, not a redesign.
"""
from __future__ import annotations

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.perception import Observation

GEM_PATHS = dict(zip(('fire', 'air', 'water', 'earth', 'astral', 'death', 'nature', 'glamour', 'blood'),
                     'FAWESDNGB'))
GEM_TABLE = TableSpec('belief_gem_stock', {'path': 'TEXT', 'stock': 'INTEGER'},
                      key=('path',), volatility={'stock': Volatility.FAST.value})


class Treasury:
    """Tracker: the purse, per turn, with the unreadable parts stated as unknown."""

    name = "treasury"
    needs = ("nation.gold_stock", "nation.income", "nation.gem_income")

    tables = (
        TableSpec("belief_treasury",
                  {"gold": "INTEGER", "income": "INTEGER", "gem_income": "INTEGER", "gold_delta": "INTEGER",
                   "gems": "INTEGER", "resource_points": "INTEGER", "recruit_points": "INTEGER",
                   "unknown": "TEXT"},
                  key=(),
                  volatility={"gold": Volatility.FAST.value, "income": Volatility.SLOW.value}),)

    #: What no decode reaches yet -- stated every turn so a consumer cannot mistake
    #: silence for zero.
    UNREADABLE = ("gems", "resource_points")     # recruit_points: computed from the decoded population (2026-09-05)

    @staticmethod
    def _capital_rp(obs: Observation) -> int | None:
        """Current capital recruitment points, unknown without location and level evidence."""
        from dominions.formats import province_stats as PS
        capital_id = (obs.nation_state or {}).get("capital_id")
        if capital_id is None:
            return None
        cap = next((p for p in obs.provinces if p.get("province_id") == capital_id
                    and p.get("owner") == obs.nation_id and p.get("has_fort")), None)
        if cap is None or cap.get("population") is None:
            return None
        level = cap.get("fort_level")
        if not isinstance(level, int) or isinstance(level, bool) or level not in PS.FORT_RP_BONUS:
            return None
        return PS.recruit_points(int(cap["population"]), int((cap.get("scales") or {}).get("order", 0) or 0), level)

    def update(self, obs: Observation, store: BeliefStore) -> None:
        state = obs.nation_state or {}
        # Separate additive table keeps existing campaign treasury schemas readable.
        store.register(GEM_TABLE)
        stocks = state.get('gem_stock_by_path')
        valid = (isinstance(stocks, dict) and set(stocks) == set(GEM_PATHS)
                 and all(type(v) is int and 0 <= v <= 0xffffffff for v in stocks.values()))
        store.write('belief_gem_stock', [
            {'turn': obs.turn, 'turn_seen': obs.turn, 'confidence': 1.0 if valid else 0.0,
             'basis': 'current native path stock' if valid else 'current stock unknown',
             'path': code, 'stock': stocks[path] if valid else None}
            for path, code in GEM_PATHS.items()])
        if "gold" not in state:
            return                      # no nation record in this .trn: no purse to report
        previous = store.latest("belief_treasury")
        gold = int(state["gold"])
        delta = None if previous is None else gold - int(previous["gold"])
        recruit_points = self._capital_rp(obs)
        unknown = self.UNREADABLE + (("recruit_points",) if recruit_points is None else ())
        store.write("belief_treasury", [{
            "turn": obs.turn, "turn_seen": obs.turn, "confidence": 1.0, "basis": "nation record",
            "gold": gold, "income": int(state.get("income") or 0), "gem_income": int(state.get("gem_income") or 0),
            "gold_delta": delta, "gems": None, "resource_points": None, "recruit_points": recruit_points,
            "unknown": ",".join(unknown)}])
