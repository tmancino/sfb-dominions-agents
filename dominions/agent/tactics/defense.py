"""PROVINCE DEFENCE as a priced playbook under the scoring contract (user 2026-09-05:
"recruiting needs to be able to intelligently use province defence; the value needs to be
calculated based on its unique properties and when it makes sense vs not").

Plain English. Province defence is a militia that lives in one province: it costs gold only
(no resources, no recruit points, no upkeep, no commander), every new point costs its own
level (1+2+3... gold), it fights only where it stands, and it stops the small raids that
otherwise take an unguarded province -- barbarian hordes, brigands, knights, the very events
the ledger now reads. It cannot march, so it is worth nothing to an attack and nothing to a
province nobody threatens. So for each owned province this playbook prices every raise from
the current level to `pd_max`:

  value = province worth x P(raid over the horizon) x (stop(target) - stop(current)) - cost

  P(raid)  = per turn: PD_RAID_BASE + PD_RAID_PER_EXPOSED x (neighbours we do not own)
             + PD_RAID_THREAT when an event this turn warns of an attack here
             + PD_RAID_WAR when a neighbour is held by a nation we are at war with;
             over HORIZON_TURNS
  stop(l)  = l / (l + PD_STOP_HALF): the share of raids a level stops (half at PD_STOP_HALF)
  cost     = sum of the new levels' gold (`province_orders.defense_cost`)

and selects the highest total modeled value across provinces within the shared
budget, taking at most one target per province. Every number is declared and named; the
loop moves `pd_max` and the raid rates as levers. What it does NOT model yet: PD still stops
a share of a raid rather than distinguishing a horde from a nation's real army (both use the
same `stop` curve), and the capital (untagged record; its defence cannot be raised
headlessly yet).

PARTIAL FUNDING (added 2026-09-21, autoresearch round investigating a throne we captured
three times and lost three times). The allocation below was ALL-OR-NOTHING: when the purse
could not reach a province's whole target the province got zero defence, not the best level
the gold really bought. That is exactly backwards, because the target is largest on the
provinces that matter most -- a freshly captured throne carries heavy unrest, so its
`unrest_target` is high and its cost is therefore high -- so the refusal landed hardest on
the highest-stake ground. Measured over v12-round38/39/40/42 (16 finished games, 200 turns
each, `beliefs.sqlite3` `decision.trace`): 688 raises were refused whole, and 552 of them
(80.2%) had an affordable smaller raise standing unbought. Thirteen of those refusals were
on THRONE provinces, and every single one could have afforded a real raise.

The case that opened it, v12-round42/g001, throne province 73 (Jotunheim's border):

| turn | province 73 | target | cost | gold in hand | bought (before) | bought (after) |
|---|---|---|---|---|---|---|
| 179 | ours, defence 0, worth 6709 | 40 | 820 | 456.1 | nothing | level 29 |
| 180 | ours, defence 0, worth 6710 | 40 | 820 | 493.0 | nothing | level 30 |
| 181 | ours, defence 0, worth 6715 | 40 | 820 |  14.0 | nothing | level 4 |

On turn 179 province 85 -- worth 1303 gold, modelled raise value 347 -- was funded ahead of
the throne's modelled 3640 purely because it had three open sides to the throne's two. The
throne stood at defence 0 for thirteen turns and Jotunheim retook it on turn 188. So two
things are fixed here: the order is now the modelled value of the raise (the one currency the
scoring contract names) rather than a raw count of exposed sides, and an unreachable target
funds the best level the purse actually reaches. A partial raise is NOT the policy floor, so
it is not funded unconditionally the way the floor is -- it must clear `PD_MIN_VALUE` like
any other priced raise. All thirteen throne cases clear it by 70x to 440x.

PD_RAID_WAR (added 2026-09-14, autoresearch round investigating stalled expansion): a fresh
one-turn arena game has no history, but a live campaign does, and a real one showed the gap
this closes. `war_exposed` below flags an owned province with an observed neighbour held by
a nation `military.at_war_with` us -- the case the old model admitted it did not cover. Measured
on a fresh Easy-AI campaign (research/dominions-easy-win, 2026-09-14): six of six newly
captured border provinces were raised to only the flat PD_RAID_BASE-driven minimum (level
10) because the random-event `threats` set never covered "an enemy nation's army is one
province away, and we are at war with it" -- every one of those six was recaptured within
1-12 turns, net expansion stalling at 3 provinces for the rest of the game (turns 42-69,
zero attacks, zero territory change) while two AI opponents grew to 12 provinces each.
"""
from __future__ import annotations

from dominions.agent import value as V
from dominions.agent.types import ProposedOrder, Reason
from dominions.formats.province_orders import defense_cost

PD_RAID_BASE = 0.01            #: per-turn chance of a raid on an interior province
PD_MIN_VALUE = 20.0            #: a raise worth less than this in gold-eq is not bothered with (trivial insurance)
PD_RAID_PER_EXPOSED = 0.04     #: per neighbour we do not own
PD_RAID_THREAT = 0.5           #: when an event this turn warns of an attack here
PD_RAID_WAR = 0.35             #: when a neighbour is held by a nation we are at war with
PD_STOP_HALF = 15.0            #: the level that stops half of raids

#: UNREST SUPPRESSION, from the manual (p.29, verified against the rules index 2026-09-15):
#: "Every 10 points of province defense reduce unrest by 1 point in that province per turn.
#: So 53 points of province defense would result in a recurring unrest reduction of 5 each
#: turn." PD is therefore the GOLD lever on unrest, where patrolling is the POPULATION one
#: (PR #1415). Unrest cuts a province's gold income and its resources, so a province left
#: sitting at high unrest is paying for itself twice over.
PD_UNREST_PER_LEVELS = 10      #: levels of defence that shed one point of unrest a turn
PD_UNREST_CLEAR_TURNS = 5      #: turns we are willing to take to shed the standing unrest (lever)
PD_UNREST_MAX = 40             #: ceiling on the unrest-driven target; `pd_max` bounds raid insurance only
#: Same page: "For every point of province defense, there must be 10 points of population.
#: If this is not the case, province defense will be reduced accordingly at the end of the
#: turn." Buying past that is gold thrown away, so it is a hard cap, not a preference.
PD_POPULATION_PER_LEVEL = 10
PD_ENGINE_MAX = 100            #: "The maximum level of province defense is 100" (manual p.29)


def unrest_target(unrest, population=None, *, clear_turns=PD_UNREST_CLEAR_TURNS):
    """The defence level that sheds this province's standing unrest, 0 when there is none.

    Unknown unrest is not zero unrest: it returns 0 because nothing may be bought on a
    guess, and the census in the caller's trace says the level was never established.
    """
    if not isinstance(unrest, (int, float)) or isinstance(unrest, bool) or unrest <= 0:
        return 0
    if clear_turns < 1:
        raise ValueError("clear_turns must be at least one turn")
    per_turn = -(-float(unrest) // float(clear_turns))          # ceiling division
    level = int(PD_UNREST_PER_LEVELS * per_turn)
    level = min(level, PD_UNREST_MAX, PD_ENGINE_MAX)
    if isinstance(population, (int, float)) and not isinstance(population, bool):
        level = min(level, int(population) // PD_POPULATION_PER_LEVEL)
    return max(0, level)


def war_exposed(obs, ctx, store, us) -> set[int]:
    """Owned provinces with an observed neighbour owned by a nation we are at war with.

    Reuses `military.at_war_with` (the same political gate an attack decision uses) rather
    than re-deriving war status, so this and the attack lane never disagree about who we
    are fighting. A neighbour whose owner is unobserved or unowned (0) is not hostile --
    silence is not a war declaration.
    """
    from dominions.agent.lanes.military import at_war_with

    owners = {p["province_id"]: p.get("owner") for p in obs.provinces}
    own = {pid for pid, o in owners.items() if o == us}
    by_id = {p["province_id"]: p for p in obs.provinces}
    exposed: set[int] = set()
    hostile_cache: dict[int, bool] = {}
    for pid in own:
        p = by_id.get(pid)
        if not p:
            continue
        for n in p.get("neighbours") or []:
            owner = owners.get(n)
            if owner is None or owner in (0, us):
                continue
            hostile = hostile_cache.get(owner)
            if hostile is None:
                hostile = at_war_with(store, ctx, owner, us)
                hostile_cache[owner] = hostile
            if hostile:
                exposed.add(pid)
                break
    return exposed


def stop(level: float) -> float:
    return float(level) / (float(level) + PD_STOP_HALF) if level > 0 else 0.0


def _raise_tag(ctx, pid, worth, p_raid_h, exposed, threat, at_war, frm, to):
    """The priced valuation of raising `pid` from `frm` to `to`, and its gold cost.

    One place builds this basis string, so the partial raise below prices itself in exactly
    the same currency as the full one rather than in a second, drifting formula.
    """
    cost = defense_cost(frm, to)
    raw = worth * p_raid_h * (stop(to) - stop(frm)) - cost
    tag = V.value(ctx, raw, "land",
                  f"defence {frm}->{to} in {pid}: province worth {worth:.0f} x P(raid over "
                  f"{V.HORIZON_TURNS} turns) {p_raid_h:.2f} ({exposed} exposed side(s)"
                  f"{', threat this turn' if threat else ''}"
                  f"{', at-war border' if at_war else ''}) x stop gain "
                  f"{stop(to) - stop(frm):.2f} minus {cost} gold", turns=1, changes={})
    return tag, cost


def affordable_level(current: int, target: int, gold: float) -> int:
    """The highest level at or below `target` whose full cost fits in `gold`.

    A raise is INCREMENTAL in the engine -- every point bought stands on its own and stops
    its own share of raids -- so a target we cannot reach in one turn is not a reason to buy
    nothing. Returns `current` when not even the next point is affordable.
    """
    level = int(current)
    while level < int(target) and defense_cost(current, level + 1) <= gold:
        level += 1
    return level



def budget_choices(groups, gold):
    """Exact multiple-choice budget allocation, with dominated states removed.

    Each group contains mutually exclusive (cost, value, payload) alternatives.
    Skipping a group is always available. Equal values prefer lower spending.
    """
    frontier = {0: (0.0, ())}
    for group in groups:
        updated = dict(frontier)
        for spent, (value, selected) in frontier.items():
            for cost, gain, payload in group:
                total = spent + cost
                if total <= gold and value + gain > updated.get(total, (float('-inf'), ()))[0]:
                    updated[total] = (value + gain, selected + (payload,))
        frontier = {}
        best = float('-inf')
        for spent, state in sorted(updated.items()):
            if state[0] > best:
                frontier[spent] = state
                best = state[0]
    spent, (_, selected) = max(frontier.items(), key=lambda item: (item[1][0], -item[0]))
    return selected, spent


def pd_options(obs, ctx, store, *, pd_max: int = 20, gold: float = 0.0, pd_min: int = 10,
               target_levels=None, war_exposed_provinces=None) -> tuple[list[ProposedOrder], list[Reason], float]:
    """Raise orders (each with its `Valuation`), the trace, and the gold they spend --
    never past `gold`. `war_exposed_provinces`: precomputed `war_exposed(...)` result, so a
    caller that already has it (or wants to stub it in a test) need not recompute it; None
    computes it here."""
    if type(pd_min) is not int or pd_min < 0:
        raise ValueError("pd_min must be a nonnegative integer")
    if type(pd_max) is not int or pd_max < 0:
        raise ValueError("pd_max must be a nonnegative integer")
    minimum = min(pd_min, pd_max)
    configured = target_levels if target_levels is not None else ctx.features.get("pd_targets") or {}
    own = {p["province_id"]: p for p in obs.provinces if p.get("owner") == obs.nation_id}
    at_war = (war_exposed(obs, ctx, store, obs.nation_id) if war_exposed_provinces is None
             else set(war_exposed_provinces))
    threats = set(ctx.features.get("threats") or [])
    turn = int(ctx.features.get("turn") or getattr(obs, "turn", 0) or 0)
    orders: list[ProposedOrder] = []
    trace: list[Reason] = []
    groups = []
    records = []
    throne_ids = {int(pid) for pid in (getattr(obs, "thrones", None) or {})}
    for pid, p in sorted(own.items()):
        if p.get("untagged"):
            continue                         # the capital's record is not in the file: not raisable yet
        current = int(p.get("defense") or 0)
        configured_target = configured.get(pid, configured.get(str(pid))) if isinstance(configured, dict) else None
        at_war_here = pid in at_war
        explicit_target = (configured_target is not None or p.get("has_fort")
                          or pid in throne_ids or at_war_here)
        strategic_target = int(configured_target) if configured_target is not None else (
            20 if p.get("has_fort") or pid in throne_ids or at_war_here else minimum
        )
        strategic_target = max(minimum, min(pd_max, strategic_target))
        # A province's population is the real ceiling: defence past population/10 is
        # reduced again at the end of the turn, so buying it is gold burnt (manual p.29).
        population = p.get("population")
        known_population = (isinstance(population, (int, float))
                            and not isinstance(population, bool))
        supportable = (min(PD_ENGINE_MAX, int(population) // PD_POPULATION_PER_LEVEL)
                       if known_population else PD_ENGINE_MAX)
        unrest_level = unrest_target(p.get("unrest"), population)
        if not known_population:
            # An unreadable population cannot authorise spending past the level this
            # policy already sanctions: the engine strips defence the people cannot
            # support, and that gold is simply gone. Unrest still raises the floor,
            # but only inside the ceiling we would have paid for anyway.
            unrest_level = min(unrest_level, pd_max)
        strategic_target = min(max(strategic_target, unrest_level), supportable)
        exposed = sum(1 for n in (p.get("neighbours") or []) if n not in own)
        p_raid = (PD_RAID_BASE + PD_RAID_PER_EXPOSED * exposed
                 + (PD_RAID_THREAT if pid in threats else 0.0)
                 + (PD_RAID_WAR if at_war_here else 0.0))
        p_raid_h = 1.0 - (1.0 - min(0.95, p_raid)) ** V.HORIZON_TURNS
        worth = V.province_value(store, turn, pid, default=V.GOLD_PER["provinces"])
        baseline = None
        base = current
        # The floor is a policy minimum PLUS whatever this province's own unrest needs;
        # unrest costs us income and resources every turn it stands, and defence is the
        # gold answer to it. Both are bounded by what the population can support.
        required_target = min(max(minimum, unrest_level), supportable)
        if unrest_level > minimum:
            explicit_target = True
        price = lambda frm, to: _raise_tag(  # noqa: E731
            ctx, pid, worth, p_raid_h, exposed, pid in threats, at_war_here, frm, to)
        if current < required_target:
            tag, cost = price(current, required_target)
            baseline = (pid, current, required_target, tag, cost)
            base = required_target
        choices = []
        for target in range(base + 1, strategic_target + 1):
            tag, increment = price(base, target)
            if increment > gold:
                break
            if tag.value >= PD_MIN_VALUE or explicit_target:
                choices.append((increment, max(1e-6, tag.value) if explicit_target else tag.value,
                                (pid, current, target, tag, increment,
                                 (defense_cost(current, target) if baseline else increment))))
        records.append({"pid": pid, "current": current, "base": base, "baseline": baseline,
                        "choices": choices, "price": price,
                        "priority": (pid in threats, explicit_target, exposed, worth)})

    # Baselines are a policy constraint, so allocate them first by current threat and then by
    # the MODELLED VALUE of the raise itself -- worth, exposure, war and cost in the one
    # currency the scoring contract names -- rather than by a raw count of exposed sides.
    # Measured (v12-round42/g001 turn 179, beliefs.sqlite3): province 85, worth 1303 gold and
    # three exposed sides, was funded ahead of throne province 73, worth 6709 gold with two
    # exposed sides and a modelled raise value of 3640 against 85's 347. The cheap province
    # took the purse first purely on side count. Do not encode a mandatory minimum as a fake
    # positive valuation.
    remaining = float(gold)
    funded = {}
    partial = set()
    for rec in sorted((r for r in records if r["baseline"]),
                      key=lambda r: (not r["priority"][0], not r["priority"][1],
                                     -r["baseline"][3].value, r["pid"])):
        pid, current, target, tag, cost = rec["baseline"]
        if cost <= remaining:
            funded[pid] = (pid, current, target, tag, cost)
            remaining -= cost
            trace.append(Reason("funded minimum defence", {"province": pid, "from": current, "to": target}, tag.as_dict(), tag.value))
            continue
        # A target we cannot reach whole is NOT a reason to buy nothing. Every point of
        # defence bought stands and stops its own share of raids, so fund the highest level
        # the purse really reaches and price THAT raise, rather than leaving the province --
        # in the measured case a throne worth 6709 gold -- at zero for want of the last
        # increment. Measured over batches v12-round38/39/40/42: 552 of 688 refusals
        # (80.2%) had an affordable smaller raise standing unbought, 13 of 13 on thrones.
        #
        # A partial raise is NOT the policy floor -- by definition it does not reach it --
        # so it is not funded unconditionally the way the floor is. It is a priced purchase
        # and it must clear `PD_MIN_VALUE` like any other, which is what stops a province
        # nobody threatens from eating a turn's whole purse for a handful of trivial points.
        reachable = affordable_level(current, target, remaining)
        part_tag, part_cost = rec["price"](current, reachable) if reachable > current else (None, 0)
        if part_tag is not None and part_tag.value >= PD_MIN_VALUE:
            funded[pid] = (pid, current, reachable, part_tag, part_cost)
            partial.add(pid)
            remaining -= part_cost
            trace.append(Reason("funded partial defence",
                                {"province": pid, "from": current, "to": reachable,
                                 "wanted": target, "cost": part_cost},
                                part_tag.as_dict(), part_tag.value))
        else:
            trace.append(Reason("minimum defence unaffordable",
                                {"province": pid, "from": current, "to": target, "cost": cost,
                                 "available": remaining, "affordable_level": reachable,
                                 "partial_value": round(part_tag.value, 2) if part_tag else None},
                                tag.as_dict(), 0.0))

    groups = []
    policy_extensions = []
    for rec in sorted(records, key=lambda r: (not r["priority"][0], not r["priority"][1], -r["priority"][3], r["pid"])):
        if rec["baseline"] and rec["pid"] not in funded:
            continue
        if rec["pid"] in partial:
            # Its baseline already bought every point the purse reached; by construction the
            # next level is unaffordable, and this record's `choices` were priced from the
            # full target it never got to. Nothing here to extend.
            continue
        if rec["priority"][1]:
            affordable = [choice for choice in rec["choices"] if choice[0] <= remaining]
            if affordable:
                choice = max(affordable, key=lambda choice: choice[2][2])
                policy_extensions.append(choice[2])
                remaining -= choice[0]
        elif rec["choices"]:
            groups.append(rec["choices"])
    extension_selected, extension_spent = budget_choices(groups, remaining) if groups else ((), 0)
    extension_selected = tuple(policy_extensions) + tuple(extension_selected)
    selected = list(funded.values())
    selected.extend(extension_selected)
    spent = float(gold) - remaining + extension_spent
    # One final order per province: extensions replace the baseline order rather than
    # creating duplicate raise_defense actions for the same province.
    merged = {row[0]: row for row in selected}
    for pid, current, target, tag, increment, total_cost in extension_selected:
        merged[pid] = (pid, current, target, tag, total_cost)
    orders = [ProposedOrder(method="raise_defense", args={"province_id": int(pid), "level": int(row[2])}, valuation=row[3])
              for pid, row in sorted(merged.items())]
    for pid, row in sorted(merged.items()):
        trace.append(Reason("raise defence", {"province": pid, "from": row[1], "to": row[2], "cost": row[4]}, row[3].as_dict(), row[3].value))
    return orders, trace, spent
