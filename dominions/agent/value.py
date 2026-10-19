"""THE SCORING CONTRACT: one unit for every proposed order.

Plain English (user 2026-09-05: "every action, order, spell, etc. scored according to our
nation and strategy / current situation to determine what graphs rise to the top"). A lane
may reason in its own terms, but what it hands the coordinator is a `Valuation` on each
order: how much the order is worth to the nation, in GOLD-EQUIVALENTS, under the strategy
node the trajectory lane holds this turn, with the basis written down. Two orders from two
lanes -- a recruit, a march, a ritual -- then compare on one scale, and so do two playbooks.

The unit. Gold-equivalents (`recruit_mix.composite`: gold + resources + recruit points +
gems at the declared weights). A province is worth its `belief_province_value.value_gold`;
a troop is worth its composite cost; a commander is worth the troops it can lead. A cost is
negative value. Turns are discounted: value that lands in `t` turns is worth `DISCOUNT ** t`
of itself now.

The node. `ctx.features["trajectory"]["route"]` (expand / ascend / conquer / defend / ...)
scales the KINDS of value by `NODE_WEIGHTS`, so the same order scores differently under a
different plan. A missing route scores with weights of one, never a crash.

What this is not. It is not a probability, not a win estimate, and it does not replace a
lane's own score (which stays for ranking inside the lane). It is the common currency the
coordinator, the ledger and the loop read. Assigning it is a claim; every claim carries a
`basis` string so a wrong one can be found.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

UNIT = "gold-eq"
DISCOUNT = 0.9      #: per turn: a thing worth 100 next turn is worth 90 now

#: How much each kind of value counts under each strategy node. Kinds: `land` (provinces),
#: `force` (troops under a leader), `leader` (commanders), `income`, `faith` (dominion),
#: `knowledge` (research, sites). Unlisted node or kind -> 1.0. DECLARED, not learned yet:
#: the loop may move them like any other lever once they are dot params.
NODE_WEIGHTS: dict[str, dict[str, float]] = {
    "expand": {"land": 1.3, "force": 1.1, "leader": 1.1, "income": 1.0, "faith": 0.8, "knowledge": 0.7},
    "conquer": {"land": 1.2, "force": 1.3, "leader": 1.2, "income": 0.9, "faith": 0.8, "knowledge": 0.8},
    "defend": {"land": 1.0, "force": 1.4, "leader": 1.2, "income": 0.8, "faith": 1.0, "knowledge": 0.8},
    "ascend": {"land": 0.9, "force": 0.9, "leader": 0.9, "income": 0.9, "faith": 1.4, "knowledge": 1.2},
}


@dataclass(frozen=True)
class Valuation:
    value: float                    #: gold-equivalents, now, under the node; negative = a cost
    kind: str                       #: what kind of value (see NODE_WEIGHTS)
    node: str                       #: the strategy node it was scored under
    basis: str                      #: how the number was made, in words
    raw: float = 0.0                #: the same before the node weight and discount
    turns: int = 0                  #: how many turns until it lands
    unit: str = UNIT
    win: float | None = None        #: the SECOND AXIS: change in P(win) the order claims, in probability points (None = no model for this turn)
    win_basis: str = ""             #: which score lines moved, by how much

    def as_dict(self) -> dict:
        return asdict(self)


def node_of(ctx) -> str:
    traj = (ctx.features.get("trajectory") or {}) if ctx is not None else {}
    route = str(traj.get("route") or "none")
    return route.split(":", 1)[0]          # "defend:56" carries its target; the node is "defend"


def weight(node: str, kind: str) -> float:
    return float(NODE_WEIGHTS.get(node, {}).get(kind, 1.0))


def value(ctx, raw: float, kind: str, basis: str, turns: int = 0, changes: dict[str, float] | None = None) -> Valuation:
    """A valuation of `raw` gold-equivalents of `kind`, landing in `turns` turns, under this
    turn's node. `changes` = {score line: +units} the order moves (e.g. {"provinces": 1}) gives
    the second axis, the change in P(win) at this turn per the win model; when the caller
    names none, the kind's own line moves by `raw / GOLD_PER[line]` (gold back to units)."""
    node = node_of(ctx)
    v = float(raw) * weight(node, kind) * (DISCOUNT ** max(0, int(turns)))
    turn = int(getattr(ctx, "turn", 0) or (ctx.features.get("turn") if ctx is not None and hasattr(ctx, "features") else 0) or 0)
    if changes is None:
        line = KIND_LINE.get(kind)
        changes = {line: float(raw) / GOLD_PER[line]} if line and GOLD_PER.get(line) else {}
    w = win_delta(turn, changes) if changes else None
    wb = ", ".join(f"{k} {n:+.2f}" for k, n in changes.items()) + (f" at turn {turn}" if changes else "")
    return Valuation(round(v, 2), kind, node, basis, round(float(raw), 2), int(turns), win=w, win_basis=wb)


def province_value(store, turn: int, province: int, default: float | None = None) -> float:
    """`belief_province_value.value_gold` for the province this turn, else `default` -- which is
    the contract's own GOLD_PER["provinces"] unless a caller names another ruler.

    THE MISSING-INCOME REPAIR. `value_gold` is a SUM OF KNOWN COMPONENTS, and the belief
    deliberately refuses to invent an income it has not observed (`ProvinceValue`: unknown
    population/income leaves the estimate absent). But a row is written for EVERY province
    EVERY turn, so "we have no income evidence" reached this ruler as income ZERO, and the
    `else default` branch above became unreachable in any live game. A province we knew a
    LITTLE about then priced BELOW one we knew nothing about: on 2026-09-18 board g003 the
    expansion target province 41 read 200 gold -- topology alone -- against this contract's
    declared 500 for an unseen province, and every consumer that prices an unowned province
    (the early expansion leader's bid, probe attacks, siege and pact quotes) read the low
    number. So an incomplete row is treated as what it is -- a LOWER BOUND -- and the
    contract's declared province worth stands in for the component the belief could not
    observe. This prices; it does not write a belief. An OBSERVED zero population keeps its
    measured zero: nothing is invented where something was measured."""
    if default is None:
        default = GOLD_PER["provinces"]
    if store is None:
        return default
    for r in store.read("belief_province_value", turn=turn):
        if r.get("province") == province and r.get("value_gold") is not None:
            return float(r["value_gold"]) + (default if _income_unobserved(r) else 0.0)
    return default


def _income_unobserved(row: dict) -> bool:
    """True when the belief row carries NO ordinary-land-income evidence at all.

    `ProvinceValue` writes the literal string "unknown" for that case and something else --
    an observed zero, a population estimate, an empire average, a cross-game prior -- for
    every other. An unreadable basis is not read as unknown: no repair without evidence."""
    import json

    components = row.get("components")
    if isinstance(components, str):
        try:
            components = json.loads(components)
        except ValueError:
            return False
    return isinstance(components, dict) and components.get("income_proxy") == "unknown"


def unit_value(ctx, type_id: int, default: float = 20.0) -> float:
    """A troop's composite cost (`ctx.features["unit_value"]`), else `default`."""
    return float((ctx.features.get("unit_value") or {}).get(type_id, default))


def total(valuations: list[Valuation]) -> float:
    return round(sum(v.value for v in valuations), 2)


# -- EVERYTHING NORMALISED INTO GOLD (user 2026-09-05) ---------------------------------------------
#: The engine's eight score lines are counts. To weigh them on one scale each is converted to
#: the gold it costs or yields for this nation -- "a fort should be worth a thousand points,
#: whatever a fort costs in gold, not one". Streams (income, gem income) are worth HORIZON
#: turns of themselves. Every rate is DECLARED with its source; the loop refines them.
HORIZON_TURNS = 10                 #: how many turns of a stream count now (a lever)
GOLD_PER = {
    "provinces": 500.0,            # a province's default worth: ~50 gold/turn x HORIZON; a belief (value_gold) overrides per province
    "forts": 1000.0,               # the fort's price (client refuses below 1000: province-orders.md)
    "income": float(HORIZON_TURNS),   # per gold of income per turn
    "gem_income": 15.0 * HORIZON_TURNS,   # per gem per turn, a gem ~15 gold (recruit_mix.COST_WEIGHTS)
    "research": 8.0,               # per research point (magic lane RESEARCH_POINT_GOLD: what a mage costs per point)
    "dominion": 200.0,             # per candle: a temple (600 gold, measured) raises about three
    "army_size": 25.0,             # per soldier: the mean composite cost of a fielded troop (Ulm: 14-48)
    "victory_points": 5000.0,      # per throne held: the win condition, priced above any single line
}
WIN_GOLD = 20000.0                 #: a won game, on top of its lines
MILESTONE_GOLD = 2000.0            #: the turn-12 goal met (12 provinces + a fort), on top


def gold_of(kind: str, amount: float) -> float:
    """`amount` of one score line in gold."""
    return float(amount) * GOLD_PER.get(kind, 0.0)


def gold_score(final_scores: dict, *, won: bool = False, milestone: float = 0.0, nation: int | None = None) -> float:
    """The nation's standing in gold: every score line normalised by `GOLD_PER`, plus the win
    and the milestone. The same unit every `Valuation` claims, so a claim can be checked."""
    fs = final_scores or {}
    total = sum(gold_of(k, float(fs.get(k) or 0)) for k in GOLD_PER if k != "army_size")
    # our own army EXACT when the harness summed it (army_gold); the head count x average only
    # when it did not (an opponent's line, an old summary)
    total += float(fs["army_gold"]) if fs.get("army_gold") is not None else float(fs.get("army_size") or 0) * head_gold(nation)
    return round(total + (WIN_GOLD if won else 0.0) + MILESTONE_GOLD * float(milestone), 2)


# -- the rates as DOT PARAMETERS (user 2026-09-05: "make the gold rates dot parameters so the
# -- loop can tune them") ---------------------------------------------------------------------
#: `[value] params = { ... }` in a dot's harness.toml: keys `gold_<line>` for the eight lines,
#: `horizon_turns`, `win_gold`, `milestone_gold`, `discount`, and `node_<node>_<kind>` for the
#: node weights. Applied by `dot.compose`; anything unnamed keeps the declared default.
_DEFAULTS = {"GOLD_PER": dict(GOLD_PER), "NODE_WEIGHTS": {k: dict(v) for k, v in NODE_WEIGHTS.items()},
             "HORIZON_TURNS": HORIZON_TURNS, "WIN_GOLD": WIN_GOLD, "MILESTONE_GOLD": MILESTONE_GOLD, "DISCOUNT": DISCOUNT}


def configure(params: dict | None) -> dict:
    """Apply a dot's `[value]` params to the rates (reset to the declared defaults first, so
    one game's dot never leaks into the next). Returns the rates in force."""
    global HORIZON_TURNS, WIN_GOLD, MILESTONE_GOLD, DISCOUNT
    GOLD_PER.clear()
    GOLD_PER.update(_DEFAULTS["GOLD_PER"])
    NODE_WEIGHTS.clear()
    NODE_WEIGHTS.update({k: dict(v) for k, v in _DEFAULTS["NODE_WEIGHTS"].items()})
    HORIZON_TURNS, WIN_GOLD, MILESTONE_GOLD, DISCOUNT = (_DEFAULTS["HORIZON_TURNS"], _DEFAULTS["WIN_GOLD"],
                                                          _DEFAULTS["MILESTONE_GOLD"], _DEFAULTS["DISCOUNT"])
    for k, v in (params or {}).items():
        if k.startswith("gold_") and k[5:] in GOLD_PER:
            GOLD_PER[k[5:]] = float(v)
        elif k == "horizon_turns":
            HORIZON_TURNS = int(v)
            if "gold_income" not in (params or {}):
                GOLD_PER["income"] = float(HORIZON_TURNS)
            if "gold_gem_income" not in (params or {}):
                GOLD_PER["gem_income"] = 15.0 * HORIZON_TURNS
        elif k == "win_gold":
            WIN_GOLD = float(v)
        elif k == "milestone_gold":
            MILESTONE_GOLD = float(v)
        elif k == "discount":
            DISCOUNT = float(v)
        elif k.startswith("node_") and k.count("_") >= 2:
            _, node, kind = k.split("_", 2)
            NODE_WEIGHTS.setdefault(node, {})[kind] = float(v)
        else:
            raise ValueError(f"[value] params: unknown rate {k!r}")
    return {"GOLD_PER": dict(GOLD_PER), "HORIZON_TURNS": HORIZON_TURNS, "WIN_GOLD": WIN_GOLD,
            "MILESTONE_GOLD": MILESTONE_GOLD, "DISCOUNT": DISCOUNT, "NODE_WEIGHTS": {k: dict(v) for k, v in NODE_WEIGHTS.items()}}


# -- an OPPONENT's army line, learned from the corpus ----------------------------------------------
#: gold per head by nation, from the god-view corpus (96 boards, every nation's roster each turn
#: at composite cost / heads): `gamedata/army_head_gold.json`. Ulm's AI 44.7, Pythium 124,
#: Marignon 122 -- the 25 default under-priced everyone. Used for a line we can only read as a
#: head count (an opponent's); our own army is exact (`army_gold`).
_HEAD_GOLD: dict | None = None


def head_gold(nation: int | None) -> float:
    global _HEAD_GOLD
    if _HEAD_GOLD is None:
        import json
        from pathlib import Path
        p = Path(__file__).resolve().parents[1] / "gamedata" / "army_head_gold.json"
        _HEAD_GOLD = json.loads(p.read_text()) if p.exists() else {}
    row = _HEAD_GOLD.get(str(nation)) if nation is not None else None
    return float(row["gold_per_head"]) if row and row.get("heads", 0) >= 50 else GOLD_PER["army_size"]


# -- THE SECOND AXIS: value toward WINNING (user 2026-09-05: "evaluate what the value to
# -- winning the game is, not just a break-even gold calculation") -------------------------------
#: `gamedata/winmodel.json`: P(win | a nation's score lines at turn t), fitted per turn band on
#: the night-one corpus (2,784 decided all-AI games). `dp_per_unit[line]` is how much one more
#: unit of a line moves the chance of winning at that stage. A price tag's `win` is the sum of
#: those over the lines the order changes -- in probability points, the same for every lane.
_WINMODEL: dict | None = None
#: which score line each kind of value moves (heads for `force` are not in the model yet)
KIND_LINE = {"land": "provinces", "income": "income", "faith": "dominion", "knowledge": "research", "gems": "gem_income", "fort": "forts"}


def winmodel() -> dict:
    global _WINMODEL
    if _WINMODEL is None:
        import json
        from pathlib import Path
        p = Path(__file__).resolve().parents[1] / "gamedata" / "winmodel.json"
        _WINMODEL = json.loads(p.read_text()) if p.exists() else {"bands": {}}
    return _WINMODEL


def band_for(turn: int) -> dict | None:
    for key, b in (winmodel().get("bands") or {}).items():
        lo, hi = (int(x) for x in key.split("_"))
        if lo <= int(turn) <= hi:
            return b
    return None


def win_delta(turn: int, changes: dict[str, float]) -> float | None:
    """Change in P(win) for `changes` = {score line: +units} at `turn`, per the model; None when
    no model covers the turn (the tag then says so, never a silent zero)."""
    b = band_for(turn)
    if not b:
        return None
    return round(sum(float(b["dp_per_unit"].get(line, 0.0)) * float(n) for line, n in changes.items()), 5)


def p_win(turn: int, shares: dict[str, float]) -> float | None:
    """The model's P(win) for a nation whose SHARES of the living total of each score line are
    `shares` (0..1) at `turn` -- the joint model is fitted on shares, so pass shares, never
    raw counts (`StandingModel` computes them from every nation's rows)."""
    import math
    b = band_for(turn)
    if not b:
        return None
    coef = b.get("logodds_per_share") or b.get("logodds_per_unit") or {}
    z = float(b["intercept"])
    for i, name in enumerate(winmodel()["names"]):
        z += float(coef.get(name, 0.0)) * (float(shares.get(name, 0.0)) - float(b["mu"][i]))
    return round(1.0 / (1.0 + math.exp(-z)), 4)
