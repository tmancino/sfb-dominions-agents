#!/usr/bin/env python3
"""The trade desk: what an item costs us, what it is worth to THEM, and what to offer.

WHY A TRADE DESK IS DIFFERENT FROM A DIPLOMAT
    A diplomat decides who to talk to. A trader decides what a thing is worth, and the two
    questions have completely different evidence. Value here is not an opinion: an item's forge
    cost is in the game data, and whether a nation can forge it at all is decidable from the
    magic paths its recruitable mages carry.

THE ONE IDEA THAT MAKES TRADE PROFITABLE
    An item is worth far more to a nation that CANNOT FORGE IT. If they have the path, the item
    is worth roughly what it would cost them to make -- they can always make their own. If they
    do not, there is no substitute at any price, and the trade is pure gain for both sides:
    we spend gems we have, they pay in gems we lack. That asymmetry is the whole business.

WHAT CAN ACTUALLY BE SENT
    Gold, magic gems, blood slaves and magic items, to any nation we have made CONTACT with --
    "you share or you're adjacent on some sort of province" [yt:qjcb3G0HN9U p.29]. Contact is a
    precondition, not a formality: an offer to a nation we have never met cannot be sent, so
    reaching a border is itself a trade action.

HONESTY ABOUT THE COST RULE
    `GEMS_PER_LEVEL = 5` is derived from the manual's own worked example -- the Sword of Many
    Colors (Earth 4, Astral 3) costs 20 Earth and 15 Astral gems. Two data points from one
    example. It is pinned by a test so a wrong constant fails loudly rather than quietly
    mispricing every trade we ever propose.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

GAMEDATA = Path(__file__).resolve().parents[1] / "gamedata" / "gamedata.sqlite3"

#: Gems per level of a path requirement. From the manual's worked example (Earth 4 -> 20,
#: Astral 3 -> 15). See the module docstring; pinned by `test_trade.py`.
GEMS_PER_LEVEL = 5

#: The nine paths, as gamedata spells them. H (holy) is not a forging path.
PATHS = ("F", "A", "W", "E", "S", "D", "N", "G", "B")
PATH_NAMES = {"F": "fire", "A": "air", "W": "water", "E": "earth", "S": "astral",
              "D": "death", "N": "nature", "G": "glamour", "B": "blood"}

#: What an item we cannot make is worth, as a multiple of what it costs its maker. There is no
#: substitute at any price, so the premium is the point of the trade -- but it is a GENE, not a
#: law: it is the number a genetic algorithm should tune against real accepted trades.
UNFORGEABLE_PREMIUM = 2.5

#: Below this, an offer is not worth a message. Trades cost attention and reveal what we lack.
MIN_TRADE_GEMS = 5


class UnknownItem(KeyError):
    """No such item in the game data. Never guessed: a mispriced trade is a real loss."""


@dataclass(frozen=True)
class Item:
    id: int
    name: str
    const_level: int
    cost: dict[str, int] = field(default_factory=dict)     # path -> gems

    @property
    def total_gems(self) -> int:
        return sum(self.cost.values())

    def paths_needed(self) -> dict[str, int]:
        """path -> the LEVEL a mage must have to forge it (not the gem count)."""
        return {p: g // GEMS_PER_LEVEL for p, g in self.cost.items()}


def _rows(db: Path, sql: str, args=()) -> list[sqlite3.Row]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(sql, args).fetchall()
    finally:
        con.close()


def _int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class TradeDesk:
    """Values items, decides who wants what, and shapes an offer."""

    def __init__(self, gamedata_db: Path = GAMEDATA):
        self.db = Path(gamedata_db)
        if not self.db.exists():
            raise FileNotFoundError(f"no game data at {self.db}; trade cannot be priced by guessing")
        self._items: dict[str, Item] | None = None
        self._paths: dict[str, dict[str, int]] = {}
        self._caster_paths: dict[int, list[dict[str, int]]] = {}

    # -- items ---------------------------------------------------------------------------
    @property
    def items(self) -> dict[str, Item]:
        if self._items is None:
            out = {}
            for r in _rows(self.db, "SELECT id, name, constlevel, mainpath, mainlevel, "
                                    "secondarypath, secondarylevel FROM BaseI"):
                cost = {}
                for path_key, level_key in (("mainpath", "mainlevel"), ("secondarypath", "secondarylevel")):
                    path, level = (r[path_key] or "").strip(), _int(r[level_key])
                    if path in PATHS and level:
                        cost[path] = cost.get(path, 0) + level * GEMS_PER_LEVEL
                if cost:
                    out[r["name"]] = Item(_int(r["id"]), r["name"], _int(r["constlevel"]), cost)
            self._items = out
        return self._items

    def item(self, name: str) -> Item:
        try:
            return self.items[name]
        except KeyError as exc:
            raise UnknownItem(f"{name!r} is not a forgeable item in the game data") from exc

    # -- who can make what ---------------------------------------------------------------
    def national_paths(self, nation_id: int) -> dict[str, int]:
        """The best GUARANTEED level in each path among the commanders this nation recruits.

        A LOWER BOUND, deliberately. It counts only the paths a recruitable mage always has --
        not random path picks, not path boosters, not empowerment. So `can_forge` is
        CONSERVATIVE: it may say "cannot" where a lucky random or a booster would in fact allow
        it. Measured 2026-09-04: nothing reaches Earth 5, so an Earth-5 item reads as forgeable
        by nobody.

        That bias is safe in one direction and not the other. Selling: we may under-sell, never
        over-promise. Buying or planning OUR OWN forging: do not use this -- read the mages we
        actually have from `belief_mage`, which knows their real paths.
        """
        key = str(nation_id)
        if key in self._paths:
            return self._paths[key]
        ids = [r["monster_number"] for r in _rows(
            self.db, "SELECT monster_number FROM fort_leader_types_by_nation WHERE nation_number = ?", (key,))]
        best: dict[str, int] = {}
        if ids:
            marks = ",".join("?" * len(ids))
            for r in _rows(self.db, f"SELECT {', '.join(PATHS)} FROM BaseU WHERE id IN ({marks})", ids):
                for p in PATHS:
                    level = _int(r[p])
                    if level > best.get(p, 0):
                        best[p] = level
        self._paths[key] = best
        return best

    def can_forge(self, nation_id: int, item: Item | str) -> bool:
        """Public base-path feasibility on ONE recruit type, not live eligibility.

        Research, recruitment access, effective paths, lab and payment are not
        checked. Separate specialists cannot pool paths for a forge order.
        """
        item = item if isinstance(item, Item) else self.item(item)
        if nation_id not in self._caster_paths:
            rows = _rows(self.db,
                         f"SELECT {', '.join('u.' + p for p in PATHS)} FROM BaseU u "
                         "JOIN fort_leader_types_by_nation r ON u.id = r.monster_number "
                         "WHERE r.nation_number = ?", (str(nation_id),))
            self._caster_paths[nation_id] = [{p: _int(r[p]) for p in PATHS} for r in rows]
        return any(all(have.get(p, 0) >= level for p, level in item.paths_needed().items())
                   for have in self._caster_paths[nation_id])

    # -- value ---------------------------------------------------------------------------
    def value_to(self, nation_id: int, item: Item | str) -> float:
        """What this item is worth to `nation_id`, in gems.

        Forgeable: what it costs them, because they can always make their own. Unforgeable:
        the premium, because there is no substitute at any price.
        """
        item = item if isinstance(item, Item) else self.item(item)
        return float(item.total_gems) * (1.0 if self.can_forge(nation_id, item) else UNFORGEABLE_PREMIUM)

    def surplus(self, us: int, them: int, item: Item | str) -> float:
        """What we gain by selling it: their value minus our cost to make it. Negative means we
        are subsidising them, which is a gift and should be called one."""
        item = item if isinstance(item, Item) else self.item(item)
        return self.value_to(them, item) - float(item.total_gems)

    # -- offers --------------------------------------------------------------------------
    def sellable(self, us: int, them: int, *, limit: int = 10, max_level: int | None = None) -> list[tuple[Item, float]]:
        """Items we can forge, they cannot, best surplus first. The trade book, in one call."""
        out = []
        for item in self.items.values():
            if max_level is not None and item.const_level > max_level:
                continue
            if not self.can_forge(us, item) or self.can_forge(them, item):
                continue
            gain = self.surplus(us, them, item)
            if gain >= MIN_TRADE_GEMS:
                out.append((item, gain))
        return sorted(out, key=lambda pair: -pair[1])[:limit]

    def offer(self, us: int, them: int, want: dict[str, int] | None = None,
              *, limit: int = 3, max_level: int | None = None) -> dict:
        """A concrete proposal: what we send, what we ask, and why it is worth it to both.

        `want` is the gems we would like back, by path. The ask is priced at THEIR value of what
        we send, not at our cost -- we are selling scarcity, not labour -- but never above it,
        because an offer they will not take is worth nothing.
        """
        book = self.sellable(us, them, limit=limit, max_level=max_level)
        if not book:
            return {"send": [], "ask": {}, "why": "nothing we can forge that they cannot"}
        send = [{"item": i.name, "our_cost": i.total_gems, "their_value": round(self.value_to(them, i), 1),
                 "paths": {PATH_NAMES[p]: g for p, g in i.cost.items()}} for i, _ in book]
        budget = sum(s["their_value"] for s in send)
        ask = {}
        if want:
            total = sum(want.values()) or 1
            ask = {p: round(budget * n / total, 1) for p, n in want.items()}
        return {"send": send, "ask": ask, "budget_gems": round(budget, 1),
                "why": f"{len(send)} item(s) they cannot forge; worth {budget:.0f} gems to them, "
                       f"{sum(s['our_cost'] for s in send)} to us"}
