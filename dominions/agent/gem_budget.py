"""Per-currency planning reservations; inputs require a verified stock adapter.

This module does not decode stocks or authorize engine orders. A new ledger
must be constructed for each observation turn, then shared by competing plans.
Unknown currencies remain unknown; currencies are never pooled or converted.
"""
from collections.abc import Mapping

from dominions.agent.beliefs.research_rules import PATHS


class GemBudget:
    def __init__(self, *, turn: int, nation: int, stocks: Mapping[str, int | None]):
        if type(turn) is not int or turn < 0 or type(nation) is not int or nation <= 0:
            raise ValueError("invalid turn or nation")
        if set(stocks) - set(PATHS):
            raise ValueError("unknown gem currency")
        if any(v is not None and (type(v) is not int or v < 0) for v in stocks.values()):
            raise ValueError("stocks must be nonnegative integers or unknown")
        self.turn = turn
        self.nation = nation
        self._remaining = {path: stocks.get(path) for path in PATHS}

    @property
    def remaining(self):
        return dict(self._remaining)

    def reserve(self, cost: Mapping[str, int], *, turn: int, nation: int) -> bool:
        """Reserve all costs or none; refuse stale/foreign calls before mutation."""
        if type(turn) is not int or type(nation) is not int or (turn, nation) != (self.turn, self.nation):
            raise ValueError("gem budget belongs to another turn or nation")
        if set(cost) - set(PATHS) or any(type(v) is not int or v < 0 for v in cost.values()):
            raise ValueError("cost must use known currencies and nonnegative integers")
        if any(amount and (self._remaining[path] is None or self._remaining[path] < amount)
               for path, amount in cost.items()):
            return False
        for path, amount in cost.items():
            if amount:
                self._remaining[path] -= amount
        return True
