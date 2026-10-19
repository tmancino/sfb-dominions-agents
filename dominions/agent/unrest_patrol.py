#!/usr/bin/env python3
"""PATROL AN UNSETTLED PROVINCE until its unrest is back near the target -- and PRICE every
province either way, so what the patrol was worth can be read back and compared.

USER DIRECTION (2026-09-15): "When conquering a province, we need to make sure it has 10
or so unrest resolved", widened the same day: patrolling is a general strategic lever,
available on ANY province where it is worth it, and its worth must be "a measured,
comparable quantity other lanes/decisions can weigh against alternatives", not a hidden
internal threshold. So a conquest is PROVENANCE here, not a gate -- unrest bought by a spy,
a blood hunt, a hostile global or plain drift suppresses exactly the same income as unrest
bought by a capture, and the price decides. Every owned province is priced every turn and
the survey is published as `belief_unrest_patrol` (see TABLE below), including the provinces
we declined, in the scoring contract's gold-equivalents -- the same unit a gold-spending
alternative such as raising province defence is priced in.

Unrest was READ everywhere in this harness and ACTED ON nowhere:
`perception` decodes it for every province, several modules refuse to recruit above it,
and no lane ever issued an order that brings it down.

THE REAL MECHANISM, from the game's own manual (documents/dom6manuals.index.sqlite3, the
FTS index over dom6manual.pdf), not from lore:

  * Unrest is "people being unhappy with the ruler of the province", and the manual lists
    its sources: a mismatch between the nation that holds a province and the one whose
    dominion covers it ("the people worship one god but are ruled by another"), blood
    hunting, enemy spies and bards, random events such as ill omens, magic sites, targeted
    spells and global enchantments [p.28-29]. The first of those IS a fresh conquest -- we
    hold the land, their candles still stand, and the unhappiness KEEPS BEING GENERATED until
    our dominion catches up -- but every one of them taxes the province the same way, which
    is why this module reads unrest, not its cause.
  * "Patrolling a province both reduces unrest and has a chance to discover hidden units ...
    For each point of unrest eliminated in a province by patrollers, the population is
    reduced by 10 ... The larger the patrolling force, the more effective it is" [p.50].
  * "Defend ... is exactly the same as the Patrol order except that there is no patrolling
    going on ... Unrest is not reduced" [p.51] -- and defend (0) is the DEFAULT order, which
    is why the conquering army sitting on the province does nothing about it today.
  * Unrest is a tax on the province: `Final Income = Modified Income / (1 + unrest * 0.02)`
    with `Modified Income` based on `Population / 100` [p.29]. At 100 unrest the province
    cannot recruit at all [p.29].

The order itself is `decode_2h.MOVE_ORDERS[3] == "patrol province"` -- a stationary,
parameterless commander map order (MOVE_DEST stays 0), hosted-proven in the turn-2 Ulm
client capture that first named the map-order enum (documents/2h-format.md). It is written
through the ordinary `set_map_order` verb, so no new writer is needed.

WHAT THIS IS NOT, AND WHAT IT SITS BESIDE. The church lane raises dominion, which removes
the SOURCE of the unhappiness -- but it preaches only where a priest already stands, it is
slow, and it never touches the unrest already banked. Province defence sheds 1 unrest per 10
PD per turn [p.29] and costs gold instead of people, which makes it the natural ALTERNATIVE
to a patrol rather than a rival to it -- except on a province just taken, which has none:
"having the province be captured ... wipes out all existing province defence" [p.29]. The
two are comparable precisely because this module publishes its number in gold-equivalents;
choosing between them is a decision nothing here makes, and the row is what would let it.

Patrol is the lever the army standing there can already pull. It is refused where OUR FORT
stands: patrollers "engage in combat outside the fort, while defenders will concede the
province and become besieged" [p.51], and no income correction buys away a fort's walls.

THE PRICE IS REAL, SO IT IS CHARGED. Every unrest point a patrol removes kills 10 people,
permanently, and population IS the income. So the order is not issued because unrest is
ugly; it is issued when the income the unrest suppresses is worth more than the population
the patrol spends, over the scoring contract's horizon (`agent/value.py`). On a small or
poor province that arithmetic refuses, and it should.

HOSTED, NOT ASSUMED (experiments/2026-09-15-conquest-unrest/native_probe.py, witness.json).
A three-province MA Ulm game: our army walks into the independent province next door, the
province is pillaged to put real unrest on it, and the game is then CLONED three ways so the
same army in the same province hosts four turns on patrol, four on defend, and four under
the LIVE military lane deciding for itself:

    the province before we touch it                    unrest   0   population 9,210
    the turn we take it                                unrest  10   population 9,210
    after one turn of pillage                          unrest 111   population 8,460
    PATROL (3)   111 -> 82 -> 50 -> 25 -> 18           population 8,350
    DEFEND (0)   111 -> 100 -> 90 -> 80 -> 70          population 8,550
    AGENT        111 -> 91 -> 80 -> 67 -> 49           population 8,450

So: a capture really does deposit unrest -- exactly ten points on a bloodless walk-in that
cost not one person, the user's "10 or so" exactly -- patrol really is the lever that clears
it, in the engine's own words ("Patrolling troops in Elkland have killed 66 filthy brigands
and trouble makers"), it really does cost the population (200 fewer people than the defended
clone), and the live lane really does order it off its own priced survey. The defend branch
also shows unrest decaying on its own, about 10 a turn inside our own dominion, which is why
the target here is 10 rather than 0: the last few points arrive free next turn, and buying
them with people would be the dominated play.

WHAT IS NOT MODELLED, stated rather than guessed: how MUCH unrest a given patrolling force
removes in one turn. The manual says only "the larger the patrolling force, the more
effective it is" and gives no formula, and one probe on one army is not a calibration. So
the valuation prices the CORRECTION the standing patrol pursues (unrest now -> the target),
not a one-turn delta, says so in its basis, and the order simply repeats while the province
stays above target. That is a declared claim, in the same style as the church lane's
declared candle rates -- not a fabricated per-turn rate.
"""
from __future__ import annotations

import json

from dominions.agent import value as V
from dominions.agent.types import ProposedOrder, Reason

PATROL = 3  #: `decode_2h.MOVE_ORDERS[3] == "patrol province"`

#: The user's target: bring a conquered province back to about this much unrest. Not a hard
#: cap on an order -- patrol removes what it removes -- it is what the correction aims at.
#: The native probe measured a plain capture depositing exactly 10 and unfed unrest decaying
#: about 11 a turn in our own dominion, so below this the decay is cheaper than the people.
TARGET_UNREST = 10

#: How many turns after it changed hands a province still counts as freshly conquered. The
#: dominion mismatch that feeds the unrest persists while our candles spread, so the window
#: is a few turns, not one. DECLARED.
RECENT_TURNS = 5

#: Manual p.50: each point of unrest a patrol eliminates costs the province 10 population.
POPULATION_PER_UNREST = 10.0

#: Manual p.29: `Final Income = Modified Income / (1 + unrest * 0.02)`.
UNREST_INCOME_RATE = 0.02

#: Manual p.29: `Income base = Population / 100`. Dominion scales and fort administration
#: also multiply it; they are NOT modelled here, so this is the unscaled base and the
#: comparison below is a ratio in which those factors would cancel anyway.
POPULATION_PER_INCOME = 100.0


def income_at(population: float, unrest: float) -> float:
    """Base province income at a population and an unrest level (manual p.29)."""
    return (max(0.0, float(population)) / POPULATION_PER_INCOME) / (
        1.0 + UNREST_INCOME_RATE * max(0.0, float(unrest)))


def correction_gold(population: float, unrest: float, target: int = TARGET_UNREST) -> dict:
    """What bringing `unrest` down to `target` is worth, in gold-equivalents, net of the
    population the patrol permanently kills to do it. Both sides are streams, so both are
    counted over the scoring contract's income horizon (`V.GOLD_PER["income"]`).

    A province already AT or BELOW the target is worth exactly zero, not a negative number:
    there is nothing to correct, and no patrol raises unrest to meet a target. The published
    row must read as "nothing to buy here", so the reachable level is the floor of the two.
    """
    reachable = min(float(target), float(unrest))
    removable = max(0.0, float(unrest) - reachable)
    killed = POPULATION_PER_UNREST * removable
    recovered = income_at(population, reachable) - income_at(population, unrest)
    forgone = income_at(population, reachable) - income_at(population - killed, reachable)
    net = recovered - forgone
    return {
        "unrest": int(unrest),
        "target": int(target),
        "population": int(population),
        "unrest_removable": removable,
        "population_killed": killed,
        "income_recovered_per_turn": round(recovered, 3),
        "income_forgone_per_turn": round(forgone, 3),
        "net_income_per_turn": round(net, 3),
        "net_gold": round(net * float(V.GOLD_PER["income"]), 2),
        "scope": "manual income and patrol-population rates; dominion scales and fort "
                 "administration cancel in the ratio and are not modelled; the per-turn "
                 "unrest a patrolling force removes is NOT modelled",
    }


def recently_conquered(obs, store, within: int = RECENT_TURNS) -> dict[int, int]:
    """{province: the last turn inside the window when it was not yet ours} for provinces we
    hold now. Read from `belief_province_owner`, whose primary key is (turn, province), so
    the per-turn history is really there.

    The evidence is our OWN holdings, not the previous owner's: an independent province is
    recorded as "seen independent" only when a garrison sighting says so, but a province of
    ours is listed every single turn the tracker runs. So a turn whose belief set exists and
    does NOT list this province as ours is a turn we did not hold it -- which covers a
    conquest from an independent exactly as well as one from a nation.

    A turn with no belief rows at all is the tracker not having run, which is NO EVIDENCE OF
    A CONQUEST, never "it must be fresh": that turn is skipped.
    """
    if store is None or obs.nation_id is None:
        return {}
    ours = {p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id}
    taken: dict[int, int] = {}
    for turn in range(max(0, obs.turn - int(within)), obs.turn):
        rows = store.read("belief_province_owner", turn=turn)
        if not rows:
            continue
        ours_then = {r["province"] for r in rows if r.get("owner_est") == obs.nation_id}
        for pid in ours - ours_then:
            taken[pid] = max(taken.get(pid, turn), turn)
    return taken


def survey(obs, ctx, store, target: int = TARGET_UNREST, within: int = RECENT_TURNS) -> list[dict]:
    """PRICE EVERY PROVINCE WE HOLD, whether or not we end up patrolling it.

    One row per owned province: what taking its unrest down to `target` would be worth, and
    -- when we will not do it -- the named reason. A conquest is PROVENANCE here
    (`conquest_turn`), not a gate: unrest from a spy, a blood hunt, a hostile global or plain
    drift buys back exactly the same income as unrest from a capture, so it is the price that
    decides, not the cause (user direction 2026-09-15).

    The refusals are as much of the answer as the acceptances -- `net_gold` is filled in for
    every province whose record decodes, so a later pass can ask what patrolling a province
    was worth on a turn we declined it, and weigh it against a gold-priced alternative such
    as raising province defence.
    """
    conquests = recently_conquered(obs, store, within)
    rows = []
    for province in sorted(obs.provinces, key=lambda p: p["province_id"]):
        pid = province["province_id"]
        if province.get("owner") != obs.nation_id:
            continue
        unrest, population = province.get("unrest"), province.get("population")
        row = {"province": pid, "target": int(target), "conquest_turn": conquests.get(pid),
               "unrest": unrest, "population": population, "has_fort": bool(province.get("has_fort"))}
        if type(unrest) is not int or type(population) is not int:
            rows.append({**row, "net_gold": None,
                         "refusal": "the province record did not decode unrest and population"})
            continue
        priced = {**row, **correction_gold(population, unrest, target)}
        if unrest <= target:
            priced["refusal"] = f"unrest is at or below the target of {target}; the engine's own decay " \
                                "clears the rest and a patrol would only kill population"
        elif priced["has_fort"]:
            # Manual p.51: patrollers in a fort province fight OUTSIDE the walls, while
            # defenders concede the province and become besieged. Trading a fort's walls for
            # an income correction is not a trade this lane is entitled to make, and a fort
            # province has the temple and the province defence that shed unrest for free.
            priced["refusal"] = "our fort stands here; patrolling would fight outside the walls " \
                                "instead of holding them, which no income correction buys"
        elif priced["net_gold"] <= 0:
            priced["refusal"] = "the population a patrol must kill is worth more than the income the " \
                                "unrest suppresses; leave it to dominion and province defence"
        else:
            priced["refusal"] = None
        rows.append(priced)
    return rows


def candidates(obs, ctx, store, target: int = TARGET_UNREST, within: int = RECENT_TURNS):
    """(rows, refusals, priced): the provinces worth patrolling, the reasons the rest were
    declined, and the full priced survey behind both."""
    priced = survey(obs, ctx, store, target, within)
    rows = [r for r in priced if r.get("refusal") is None]
    refusals = [Reason("unrest patrol declined",
                       {k: r[k] for k in ("province", "unrest", "population", "net_gold", "conquest_turn")},
                       r["refusal"])
                for r in priced if r.get("refusal") is not None]
    return rows, refusals, priced


#: The priced survey, published under a name so another lane or a later analysis pass can
#: read what patrolling a province was worth on a given turn -- including the turns we
#: declined it. `net_gold` is in the scoring contract's gold-equivalents, the SAME unit a
#: gold-spending alternative (raising province defence, say) is priced in.
TABLE = "belief_unrest_patrol"


def register(store) -> None:
    from dominions.agent.beliefs.store import TableSpec

    store.register(TableSpec(TABLE, {
        "province": "INTEGER", "unrest": "INTEGER", "population": "INTEGER",
        "target": "INTEGER", "unrest_removable": "REAL", "population_killed": "REAL",
        "income_recovered_per_turn": "REAL", "income_forgone_per_turn": "REAL",
        "net_income_per_turn": "REAL", "net_gold": "REAL",
        "conquest_turn": "INTEGER", "has_fort": "INTEGER",
        "patrolled": "INTEGER", "commanders": "TEXT", "refusal": "TEXT",
    }, key=("province",)))


def record(store, obs, priced: list[dict], ordered: dict[int, list[int]]) -> int:
    """Write the priced survey for this turn, marking which provinces the chosen plan
    actually patrols and with whom. Returns the number of rows written."""
    if store is None or not priced:
        return 0
    register(store)
    rows = []
    for row in priced:
        commanders = ordered.get(row["province"], [])
        rows.append({
            "turn": obs.turn, "turn_seen": obs.turn, "confidence": 1.0,
            "basis": row.get("scope", "province record did not decode unrest and population"),
            "province": row["province"], "unrest": row["unrest"], "population": row["population"],
            "target": row["target"], "unrest_removable": row.get("unrest_removable"),
            "population_killed": row.get("population_killed"),
            "income_recovered_per_turn": row.get("income_recovered_per_turn"),
            "income_forgone_per_turn": row.get("income_forgone_per_turn"),
            "net_income_per_turn": row.get("net_income_per_turn"),
            "net_gold": row.get("net_gold"), "conquest_turn": row.get("conquest_turn"),
            "has_fort": int(bool(row.get("has_fort"))), "patrolled": int(bool(commanders)),
            "commanders": json.dumps(sorted(commanders)), "refusal": row.get("refusal"),
        })
    return store.write(TABLE, rows)


def patrollers(obs, ctx, province: int, already_ordered: set[int]) -> list[int]:
    """Our commanders standing in `province` who are free to patrol it this turn.

    Excluded, and each for a reason that already exists in this harness: a commander an
    EARLIER lane has given a map duty (`deployment_planning.committed_commanders`); a
    commander this turn's chosen plan already moves; a mage or a priest (the military lane's
    standing "casters and priests stay home" rule -- and the magic lane, which runs after
    this one, would lose its research order to a map-order conflict in Synthesis); and a
    dedicated scout, whose sneak toward an intel gap is worth more than its patrol strength.
    """
    from dominions.agent.deployment_planning import committed_commanders
    from dominions.agent.tactics import scouting as _sc

    busy = set(committed_commanders(ctx, province)) | set(already_ordered)
    orderable = ctx.features.get("orderable")
    store = ctx.features.get("beliefs")
    casters = {m["instance_id"] for m in (store.read("belief_mage", turn=obs.turn) if store is not None else [])
               if (m.get("total_paths") or 0) > 0}
    holy = ctx.features.get("holy_types") or set()
    casters |= {u["instance_id"] for u in obs.units
                if u.get("nation") == obs.nation_id and u.get("type_id") in holy}
    scouts = {u["instance_id"] for u in _sc.scouts_of(obs, ctx.features.get("stealthy_types") or set())}
    return [
        u["instance_id"] for u in obs.units
        if u.get("nation") == obs.nation_id and u.get("is_commander")
        and u.get("province") == province and (u.get("current_hp", 1) or 0) > 0
        and u["instance_id"] not in busy and u["instance_id"] not in casters
        and u["instance_id"] not in scouts
        and (orderable is None or u["instance_id"] in orderable)
    ]


def orders(obs, ctx, rows, current_orders) -> tuple[list[ProposedOrder], list[Reason], dict[int, list[int]]]:
    """Patrol orders for one alternative, plus {province: commanders ordered}: the commanders
    it leaves standing on an over-target province stay there and police it instead of holding.

    There is no priority ordering between provinces here and there is no need for one: a
    commander stands in exactly one province, so two provinces never compete for the same
    man. What a patrol is worth competes with what ELSE that commander could do, and that
    comparison is the coordinator's, on the gold-equivalents this module prices.
    """
    already = {o.commander_iid for o in current_orders if o.commander_iid is not None}
    out, trace, ordered = [], [], {}
    for row in rows:
        free = patrollers(obs, ctx, row["province"], already)
        if not free:
            trace.append(Reason("no free patroller", {"province": row["province"]},
                                "every commander there is marching, committed to an earlier lane, "
                                "a caster/priest, or a scout"))
            continue
        taken = (f" taken at turn {row['conquest_turn']}" if row.get("conquest_turn") is not None
                 else " (not a recent conquest; unrest from another cause)")
        tag = V.value(ctx, row["net_gold"], "income",
                      f"province {row['province']}{taken}: patrol unrest "
                      f"{row['unrest']} -> {row['target']} recovers {row['income_recovered_per_turn']:.2f} "
                      f"income a turn and forgoes {row['income_forgone_per_turn']:.2f} from the "
                      f"{int(row['population_killed'])} population it kills; prices the correction the "
                      f"standing patrol pursues, not a one-turn delta (the per-turn rate is not modelled)")
        share = V.Valuation(round(tag.value / len(free), 2), tag.kind, tag.node,
                            tag.basis + f" (1/{len(free)} per patrolling commander)",
                            round(tag.raw / len(free), 2), tag.turns,
                            win=(round(tag.win / len(free), 5) if tag.win is not None else None),
                            win_basis=tag.win_basis)
        out.extend(ProposedOrder(method="set_map_order", commander_iid=cid,
                                 args={"order_code": PATROL, "arg": 0}, valuation=share)
                   for cid in free)
        already.update(free)
        ordered[row["province"]] = list(free)
        trace.append(Reason("unrest patrol", {**row, "commanders": free},
                            {"order_code": PATROL, "order": "patrol province", "net_gold": row["net_gold"]}))
    return out, trace, ordered
