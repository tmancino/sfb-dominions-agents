"""The resource allocator: what each plan may SPEND this turn.

Plain English. The strategist says what it wants; the tactician says what that costs; the
allocator says what it can have. Without this layer the lanes each spend as if the purse were
theirs alone -- the economy lane buying whatever it likes while the military lane assumes an
army it cannot pay for.

The rule is deliberately simple and auditable, because it will be tuned by a genetic algorithm
later (`documents/strategy-graph-and-playbooks.md`):

1. the purse comes from `belief_treasury` -- gold decoded, gems and resource/recruit points
   stated as UNKNOWN, never guessed;
2. a RESERVE is held back first (a fraction of income, so a plan cannot spend the nation into
   an empty treasury with an army still to pay);
3. what remains is offered to claims in priority order. A claim is `(lane, purpose, want)`;
   the trajectory's own route sets the priority, so an expanding nation funds recruitment
   before research and a defending one funds it before anything;
4. a claim gets `min(want, what is left)`, and a claim in a currency we cannot read gets
   NOTHING with a stated reason -- never a guess.

Every grant and refusal is a `Reason`, so "why did the recruiter only buy two soldiers" is
answerable from the stored game.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from dominions.agent.types import Reason

#: Fraction of income held back before any claim is served. GA gene.
DEFAULT_RESERVE = 0.25

#: Which lane's claims are served first, per trajectory route. The route comes from the
#: strategy lane; an unknown route falls back to `default`. GA genes (the orderings).
#: The church sits right behind the fighting lanes: a temple is 600 gold, and measured
#: 2026-09-04 a nation with no priest, no temple beyond the capital and an imprisoned god was
#: extinguished by a neighbour's dominion in four of eight games without a battle.
PRIORITY_BY_ROUTE: dict[str, tuple[str, ...]] = {
    "expand": ("military", "economy", "church", "magic", "diplomacy"),
    "conquer": ("military", "economy", "church", "magic", "diplomacy"),
    "deny": ("military", "church", "economy", "magic", "diplomacy"),
    "defend": ("military", "church", "economy", "magic", "diplomacy"),
    "ascend": ("church", "military", "magic", "economy", "diplomacy"),
    "default": ("economy", "church", "military", "magic", "diplomacy"),
}

#: Currencies. `gold` is decoded; the rest are stated so a claim in them is refused loudly.
GOLD, GEMS, RESOURCES, RECRUIT_POINTS = "gold", "gems", "resource_points", "recruit_points"

#: ORDINAL SPENDING TIERS (user direction, 2026-09-16: "mages, forts, other leaders /
#: scouts / priests etc, then troops"). The route order above decides which LANE is served
#: first; it cannot separate a fort from the troops beside it, because the economy decider
#: claims both under `lane="economy"`. The tier is that missing axis: it is compared BEFORE
#: the route order, so a mage offer at a labbed fort is funded before a fort, a fort before a
#: priest or a scout, and rank-and-file troops last. Measured on `dominions_ulm_ma.191`
#: board g000 (live `v12-round8`): income 2404 gold at turn 60 with the treasury held at
#: 1335, because the economy lane's troop mix was served before the magic lane's mage claims
#: every turn -- five labbed forts stood ready for a 185-gold Master Smith each and the magic
#: lane was granted 100 gold.
TIER_MAGE, TIER_INFRASTRUCTURE, TIER_COMMANDER, TIER_TROOPS = 0, 1, 2, 3

#: The ONE override, and it is gated on a decoded observation, never a mood: when the native
#: turn messages say one of OUR OWN forts is besieged this turn
#: (`siege_reports.defensive_current`), rank-and-file reinforcement is what the turn is for,
#: so the troop tier -- and only the troop tier -- moves to the front. Everything else keeps
#: its order behind it. With no decoded siege report the default order stands.
DEFENCE_TIER = -1

#: The SECOND override, gated the same way -- on a decoded projection, never a mood. Dominion
#: reaching zero ends the nation with no battle fought, and the only lever that raises the
#: dominion CEILING is a temple: maximum dominion is the pretender's dominion score plus one
#: per five temples, and every temple is one more spread check a turn at 50% + 5% per point of
#: that maximum [game p.83]. Preaching cannot substitute -- it raises only the province the
#: priest stands in and only to twice his holy level (2 for a Middle-Age Ulm Black Acolyte, 3
#: with a temple there) [game p.84-85].
#:
#: MEASURED on `dominions_ulm_ma.191` board g000 (`v12-round9`), the 17 turns the collapse
#: alarm was live (turns 97-113): the church lane asked for a temple 25 times and was granted
#: gold ZERO times, while it issued 94 preach orders. The treasury at turn start never once
#: reached the 600 a temple costs (218, 206, 193, 0, 0, 31, 106, 153, 189, 40, 318, 0, 0, 0,
#: 0, 0, 64) because tier-0 claims were served from it first every turn. Dominion fell 117 ->
#: 12 candles over those turns and the nation was extinguished.
#:
#: The alarm has two halves, and either one raises it (`church.analyse`): the decoded
#: turns-to-zero projection, and -- measured across all 27 recorded V12 games, 27.7 turns
#: earlier on average -- a rival holding at least `church.RIVAL_DOMINION_RATIO` times our
#: candles for three turns running. Our own falling candles are the symptom; the rival's
#: runaway total is the cause.
#:
#: So while the alarm is live, a TEMPLE claim -- and only a temple claim -- is served first.
#: This does not conjure gold; `church.save_for_temple` is the other half, holding the purse
#: back across turns until 600 is reachable at all.
DOMINION_TIER = -2

#: THE TROOP FLOOR (user direction, 2026-09-19: "we need to make sure we continue to raise
#: some troops ... we need some troops in order to soak damage etc."). The tier order above is
#: an ORDER, not a ration: it says troops are served last, and with a standing mage bill that
#: is the same as saying troops are never served at all. This share of the spendable purse is
#: held back for the troop tier BEFORE the tiers above it draw, and released back to them the
#: moment no troop claim wants it.
#:
#: MEASURED on `dominions_ulm_ma.199` (live `v12-round34`) board g003, turns 60-72: thirteen
#: consecutive turns bought three Master Smiths and ZERO soldiers, with 226-947 gold in hand
#: and 1,561-1,859 income -- the economy lane's troop claim was granted 0.0 every turn
#: ("minimum defence unaffordable ... available 0.0") because the tier-0 mage claims emptied
#: the purse first. The cost of that is in board g002's own battle records: across 95 battles
#: with our losses decoded, in the 54 fights where a recruited troop line was present our
#: summoned troops died at 0.166 and our recruited leaders at 0.089, and in the 41 fights
#: without one those rates were 1.000 and 0.276 -- the chaff is what the hits land on.
#:
#: This is a FLOOR, not a reordering: the tiers keep their order, and both existing overrides
#: outrank it -- a decoded siege already moves troops to the front (the floor is then moot),
#: and a decoded dominion-collapse projection suspends it entirely, because a nation whose
#: dominion reaches zero loses with no battle fought. GA gene.
TROOP_FLOOR_SHARE = 0.15


@dataclass(frozen=True)
class Claim:
    """One lane asking for resources for one purpose.

    `tier` is the ordinal spending priority (see `TIER_*`); it outranks the route's lane
    order. It defaults to `TIER_TROOPS`, so a claim that has not declared what it buys is
    served last rather than silently promoted.

    `minimum` is the amount below which the purchase cannot be made AT ALL, so the claim
    takes NOTHING and the money reaches the claims below it intact -- the same rule
    `Plan.minimum` has always applied one level up ("a half-funded army is often worse than
    none"). It defaults to 0.0: a claim that has not declared an indivisible price keeps the
    old behaviour and accepts whatever partial amount it is given.

    WHY A CLAIM NEEDS IT TOO. A temple costs 600 gold or it does not exist; `lanes/church.py`
    builds only on `granted >= TEMPLE_GOLD`. Without a minimum the allocator hands an
    indivisible purchase a partial grant, the lane refuses it, and that gold is ALSO denied
    to every claim ranked below -- it buys nothing at either end. MEASURED on
    `dominions_ulm_ma.199` `v12-round48`: 67 partial temple grants across the four boards
    (g002 alone 38 of them, including 317.4 at turn 122, 319.4 at turn 127 and 79.7 at turn
    161), every one of them refused by the church lane. g002's dominion fell 400 candles to
    103 over those turns and the game was lost to a rival's ascension.
    """
    lane: str
    purpose: str
    want: float
    currency: str = GOLD
    priority: int = 0
    tier: int = TIER_TROOPS
    minimum: float = 0.0


@dataclass
class Budget:
    """What was granted, what was refused, and why."""
    purse: dict[str, float | None] = field(default_factory=dict)
    reserve: float = 0.0
    grants: dict[tuple[str, str], float] = field(default_factory=dict)
    trace: list[Reason] = field(default_factory=list)
    currency_grants: dict[tuple[str, str, str], float] = field(default_factory=dict)

    def granted(self, lane: str, purpose: str | None = None, *, currency: str = GOLD) -> float:
        if currency != GOLD:
            return sum(v for (ln, pp, cc), v in self.currency_grants.items()
                       if ln == lane and cc == currency and (purpose is None or pp == purpose))
        if purpose is not None:
            return self.grants.get((lane, purpose), 0.0)
        return sum(v for (ln, _), v in self.grants.items() if ln == lane)


def is_temple_claim(claim: Claim) -> bool:
    """True for the church lane's own `temple:<province>` claims, and nothing else.

    `agent/lanes/church.py` is the only writer of that purpose string; matching on it here
    keeps the override to the one purchase the manual says raises the dominion ceiling.
    """
    return claim.lane == "church" and str(claim.purpose).startswith("temple:")


def purse_from(store, turn: int) -> dict[str, float | None]:
    """This turn's spendable stock per currency; None where nothing decodes it yet."""
    rows = store.read("belief_treasury", turn=turn) if store is not None else []
    row = rows[0] if len(rows) == 1 else None
    if row is None:
        return {GOLD: None, GEMS: None, RESOURCES: None, RECRUIT_POINTS: None, "income": None}
    purse = {GOLD: float(row["gold"]), GEMS: None, RESOURCES: None, RECRUIT_POINTS: None,
             "income": float(row["income"] or 0)}
    for gem in store.read('belief_gem_stock', turn=turn):
        if gem.get('path') in 'FAWESDNGB' and len(gem['path']) == 1:
            stock = gem.get('stock')
            purse['gems:' + gem['path']] = float(stock) if type(stock) is int and stock >= 0 else None
    return purse


def allocate(claims: list[Claim], store, turn: int, route: str | None = None,
             reserve_fraction: float = DEFAULT_RESERVE, *, reserve_gold=None,
             besieged_forts: tuple[int, ...] | list[int] = (),
             dominion_emergency: bool = False) -> Budget:
    """Serve `claims` from the purse, in the route's priority order."""
    import math

    if any(type(c.want) not in (int, float) or not math.isfinite(c.want) or c.want < 0 for c in claims):
        raise ValueError('claim amounts must be finite and nonnegative')
    if any(type(c.minimum) not in (int, float) or not math.isfinite(c.minimum) or c.minimum < 0
           for c in claims):
        raise ValueError('claim minimums must be finite and nonnegative')
    purse = purse_from(store, turn)
    budget = Budget(purse=purse)
    gold = purse.get(GOLD)
    income = purse.get("income") or 0.0
    if gold is None:
        budget.trace.append(Reason("purse", None, "no treasury row this turn -- nothing may be committed"))
        for c in claims:
            budget.trace.append(Reason("refused", {"lane": c.lane, "purpose": c.purpose, "want": c.want},
                                       "the purse is unknown"))
        return budget
    if reserve_gold is not None and (type(reserve_gold) not in (int, float)
                                    or not math.isfinite(reserve_gold) or reserve_gold < 0):
        raise ValueError('reserve must be finite and nonnegative')
    budget.reserve = round(income * reserve_fraction if reserve_gold is None else reserve_gold, 1)
    free = max(0.0, gold - budget.reserve)
    from dominions.agent.route_contract import route_priority_key
    priority_route = route_priority_key(route)
    order = PRIORITY_BY_ROUTE.get(priority_route, PRIORITY_BY_ROUTE["default"])
    budget.trace.append(Reason("purse", {"gold": gold, "income": income, "route": route or "default"},
                               {"reserve": budget.reserve, "spendable": free, "order": list(order),
                                "route_family": priority_route}))
    for currency in (GEMS, RESOURCES, RECRUIT_POINTS):
        if any(c.currency == currency for c in claims):
            budget.trace.append(Reason("currency unknown", {"currency": currency},
                                       "no decode reaches it yet -- every claim in it is refused, never guessed"))
    # ORDINAL TIER first, then the foundation flag, then the route's lane order.
    # Foundation claims are explicit strategic deficits (for example, the first productive
    # mage at a lab); they outrank route-local utility WITHIN their tier while the deficit is
    # present. The tier itself is the user's standing order of business -- mages, forts and
    # labs, other commanders, then troops -- and it is above the route order because the
    # route names lanes and one lane (economy) claims both forts and troops.
    besieged = tuple(besieged_forts)

    def tier_of(claim: Claim) -> int:
        if dominion_emergency and is_temple_claim(claim):
            return DOMINION_TIER
        return DEFENCE_TIER if (besieged and claim.tier == TIER_TROOPS) else claim.tier

    if dominion_emergency:
        budget.trace.append(Reason(
            "dominion emergency", {"temple_tier": DOMINION_TIER},
            "a decoded dominion-collapse projection is live this turn -- temple claims are "
            "served before every other tier; nothing else reorders"))
    if besieged:
        budget.trace.append(Reason(
            "siege override", {"besieged_forts": list(besieged)},
            "decoded siege reports on our own forts this turn -- troop claims are served "
            "first; every other tier keeps its order behind them"))
    ranked = sorted(claims, key=lambda c: (tier_of(c), -int(c.priority),
                                            order.index(c.lane) if c.lane in order else len(order),
                                            -c.want))
    # THE TROOP FLOOR. Held out of the purse the tiers above the troop tier draw from, and
    # never more than the troop claims actually asked for. A dominion emergency suspends it.
    troop_want = sum(float(c.want) for c in claims
                     if c.currency == GOLD and tier_of(c) == TIER_TROOPS)
    troop_floor = 0.0 if dominion_emergency else min(round(free * TROOP_FLOOR_SHARE, 1), troop_want)
    if troop_floor > 0:
        budget.trace.append(Reason(
            "troop floor", {"share": TROOP_FLOOR_SHARE, "held": troop_floor, "wanted": troop_want},
            "a share of the spendable purse is held for the troop tier before the tiers above "
            "it draw, so a standing mage bill cannot buy zero soldiers turn after turn"))
    remaining = {key: value for key, value in purse.items() if key.startswith('gems:')}
    remaining[GOLD] = free
    for claim in ranked:
        available = remaining.get(claim.currency)
        if claim.currency == GOLD and available is not None:
            if tier_of(claim) == TIER_TROOPS:
                troop_floor = 0.0           # the floor is theirs; they draw on the whole remainder
            else:
                available = max(0.0, available - troop_floor)
        if available is None:
            budget.trace.append(Reason("refused", {"lane": claim.lane, "purpose": claim.purpose,
                                                   "currency": claim.currency}, "currency not readable"))
            continue
        give = min(float(claim.want), available)
        if give <= 0:
            budget.trace.append(Reason("refused", {"lane": claim.lane, "purpose": claim.purpose, "want": claim.want},
                                       "nothing left after higher-priority claims"))
            continue
        if claim.currency == GOLD:
            key = (claim.lane, claim.purpose)
            standing = budget.grants.get(key, 0.0)
        else:
            key = (claim.lane, claim.purpose, claim.currency)
            standing = budget.currency_grants.get(key, 0.0)
        # An INDIVISIBLE purchase takes nothing rather than a partial grant its lane will
        # refuse: the money stays in `remaining` and the claims below it get it instead.
        # Claims that share a (lane, purpose) key accumulate, so the test is on the running
        # total, not on this claim alone.
        if claim.minimum > 0 and standing + give < float(claim.minimum):
            budget.trace.append(Reason(
                "refused", {"lane": claim.lane, "purpose": claim.purpose, "want": claim.want,
                            "minimum": float(claim.minimum), "offered": round(standing + give, 1)},
                "below the indivisible price -- takes nothing so the claims below it keep the "
                "money, instead of a partial grant the lane cannot spend"))
            continue
        if claim.currency == GOLD:
            budget.grants[key] = standing + round(give, 1)
        else:
            budget.currency_grants[key] = standing + round(give, 1)
        remaining[claim.currency] -= give
        free = remaining[GOLD]
        budget.trace.append(Reason("granted", {"lane": claim.lane, "purpose": claim.purpose,
                                               "want": claim.want, "tier": tier_of(claim)},
                                   {"got": round(give, 1), "left": round(remaining[claim.currency], 1),
                                    "currency": claim.currency}, weight=give))
    return budget

# ---------------------------------------------------------------------------------------
# Cascading allocation across PLANS
# ---------------------------------------------------------------------------------------
#: A plan asks for several currencies at once ("this attack needs 500 gold AND 30 resource
#: points"). Plans are ranked, and the purse cascades down them: the top plan is funded first,
#: the next takes what is left, and so on until a currency runs dry -- at which point every
#: plan below is STARVED, and the trace says which currency stopped the cascade. That is the
#: shape the strategy graph needs: several live plans, each a subgraph with its own cost, and
#: an honest answer to "what can we actually afford this turn".


@dataclass(frozen=True)
class Plan:
    """One prioritised plan competing for the purse.

    `needs` is per-currency (`{GOLD: 500.0, RESOURCES: 30.0}`). `minimum` is the fraction of
    `needs` below which the plan is not worth starting at all -- a half-funded army is often
    worse than none, so a plan that cannot reach its minimum takes NOTHING and lets the next
    plan have the money instead of dribbling it away. `priority` is higher-is-first; the
    strategy lane sets it from the route and the plan's own expected value.
    """

    id: str
    priority: float
    needs: dict[str, float] = field(default_factory=dict)
    minimum: float = 1.0            # 1.0 = all or nothing; 0.5 = will start at half
    lane: str = ""                  # which lane executes it, for the grant map
    purpose: str = ""


@dataclass
class PlanFunding:
    """What one plan got, and -- when it got less than it asked -- what stopped it."""
    plan_id: str
    granted: dict[str, float] = field(default_factory=dict)
    status: str = "starved"          # funded | partial | starved | blocked
    binding: str | None = None       # the currency that ran out or is unreadable
    share: float = 0.0               # granted / needed, worst currency

    @property
    def started(self) -> bool:
        return self.status in ("funded", "partial")


def cascade(plans: list[Plan], purse: dict[str, float | None], *, reserve: float = 0.0,
            reserve_currency: str = GOLD) -> tuple[list[PlanFunding], dict[str, float | None], list[Reason]]:
    """Fund `plans` in priority order from `purse`, top plan first.

    Returns `(funding per plan, what is left, trace)`. Rules, in order:

    1. a currency the purse cannot READ (None) blocks any plan needing it -- `blocked`, never
       a guess (`nation.gem_stock` and `province.resources` are still undecoded);
    2. a plan that cannot reach its `minimum` share in every currency it needs takes NOTHING,
       so the money reaches the next plan intact;
    3. otherwise it takes the largest share it can, up to what it asked for;
    4. the cascade continues while anything is left; every plan below the point where a
       currency ran dry is `starved`, and its `binding` names that currency.
    """
    import math

    for plan in plans:
        if (type(plan.priority) not in (int, float) or not math.isfinite(plan.priority)
                or type(plan.minimum) not in (int, float) or not 0 <= plan.minimum <= 1
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                       for v in plan.needs.values())):
            raise ValueError('invalid plan priority, minimum, or resource amount')
    remaining: dict[str, float | None] = dict(purse)
    if remaining.get(reserve_currency) is not None and reserve:
        remaining[reserve_currency] = max(0.0, float(remaining[reserve_currency]) - reserve)
    trace: list[Reason] = [Reason("cascade", {"plans": [p.id for p in plans],
                                              "purse": {k: v for k, v in remaining.items() if k != "income"}},
                                  f"reserve {reserve} {reserve_currency} held back")]
    out: list[PlanFunding] = []
    for plan in sorted(plans, key=lambda p: -p.priority):
        unreadable = [c for c in plan.needs if remaining.get(c) is None]
        if unreadable:
            out.append(PlanFunding(plan.id, status="blocked", binding=unreadable[0]))
            trace.append(Reason("blocked", {"plan": plan.id, "currency": unreadable[0]},
                                "nothing decodes that currency -- the plan cannot be priced, so it is not started"))
            continue
        shares = {c: (min(1.0, float(remaining[c]) / want) if want > 0 else 1.0)
                  for c, want in plan.needs.items()}
        share = min(shares.values()) if shares else 1.0
        binding = min(shares, key=shares.get) if shares else None
        if share < plan.minimum:
            out.append(PlanFunding(plan.id, status="starved", binding=binding, share=round(share, 3)))
            trace.append(Reason("starved", {"plan": plan.id, "share": round(share, 3),
                                            "minimum": plan.minimum, "binding": binding},
                                "below its minimum -- takes nothing so the next plan keeps the resources",
                                weight=plan.priority))
            continue
        granted = {}
        for currency, want in plan.needs.items():
            give = want * share
            granted[currency] = round(give, 1)
            remaining[currency] = round(float(remaining[currency]) - give, 1)
        status = "funded" if share >= 1.0 else "partial"
        out.append(PlanFunding(plan.id, granted=granted, status=status, binding=None if status == "funded" else binding,
                               share=round(share, 3)))
        trace.append(Reason(status, {"plan": plan.id, "needs": plan.needs, "share": round(share, 3)},
                            {"granted": granted, "left": {k: v for k, v in remaining.items() if k != "income"}},
                            weight=plan.priority))
    return out, remaining, trace


def fundability(plans: list[Plan], store, turn: int, *, reserve_fraction: float = DEFAULT_RESERVE) -> dict[str, PlanFunding]:
    """`{plan_id: PlanFunding}` for this turn's purse -- what the strategist may promise.

    Called BEFORE the trajectory is chosen, so a route whose plan cannot be funded is not
    chosen on the strength of an army we cannot buy."""
    purse = purse_from(store, turn)
    reserve = (purse.get("income") or 0.0) * reserve_fraction
    funding, _, _ = cascade(plans, purse, reserve=reserve)
    return {f.plan_id: f for f in funding}
