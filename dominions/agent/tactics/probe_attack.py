#!/usr/bin/env python3
"""PROBE ATTACK -- deliberately lose a cheap fight to learn what is really there.

Plain English. A battle we LOSE still tells us the truth about the enemy garrison: the
native battle report names both sides' units with exact counts, whoever won (measured
2026-09-18, documents/strategy-doctrine-gap-review-part3-2026-09-18.md). So an 80-gold
Spy walked into a province we cannot see into buys a real head-count and a real type
list, for the price of the Spy. That is the only thing a probe buys -- scripted enemy
SPELLS are not readable even in a loss (97 enemy commanders across the saved games, not
one with a decodable spell id), so this module never claims to learn them.

This is NOT the expansion lane's attack. The expansion lane picks fights it expects to
WIN (`CONQUEST_PRIORITY_PWIN` = 0.80); a probe is chosen because we expect to lose it.
The two never compete: a probe only ever uses a commander that no alternative has
already ordered this turn, exactly like the scouting ride-along, so a real winnable
priced attack always keeps its commander and its ceiling is untouched.

## THE SAFETY RULE (user ruling 2026-09-18, non-negotiable)

  "We should only attack for information a province we are already at war with or an
   independent, never a neutral."

Marching on a nation we have no conflict with would START a war purely to gather intel.
So the rule is STRUCTURAL, not a filter: `permitted()` is the ONLY producer of candidate
provinces in this module, and it walks two named sources and nothing else --

  1. `belief_province_owner` rows whose `owner_est` is an independent holder
     (`INDEPENDENT_OWNERS` = the engine's 0 and its "Special Monsters" 4, the same pair
     `agent/lanes/military.py`'s political gate treats as needing no permission), and
  2. rows whose `owner_est` is a nation in `war_nations()` -- the lane's own
     `at_war_with` political gate, or a `belief_war_status` row with `involves_us` and
     status `fighting` (a fight actually observed on the last played turn).

A province held by anyone else is never constructed into a candidate row at all, and
`orders()` re-checks each row's `permission` stamp and RAISES on an unstamped one rather
than quietly dropping it: a bug here has to fail loud, not march.

## A NEIGHBOUR IS NOT A DOOR

Permission says we MAY march; it never said we CAN. `_passable` asks
`agent/movement.refusal` -- the same terrain and border check `agent/deployment.refusals`
runs after the order is written -- of the actual probe body before the row is built, so an
unfordable river or an underwater province costs this turn's next-best probe instead of the
whole turn. See `_passable` for the measured cost of not asking.
"""
from __future__ import annotations

from dominions.agent import value as V
from dominions.agent.types import ProposedOrder, Reason

#: The engine's non-national province holders. 0 = independent, 4 = "Special Monsters";
#: `agent/lanes/military.py` already treats exactly this pair as needing no war.
INDEPENDENT_OWNERS = frozenset({0, 4})

#: LEVERS.
#: At most this many probes leave in a turn -- the same shape as the astral scry cap.
PROBES_PER_TURN = 1
#: A probe unit must cost no more than this in gold. MA Ulm's own Spy (1591) is 80; a
#: captured province's Scout (426) is 35. Read from gamedata, never hardcoded by id.
PROBE_MAX_GOLD = 80.0
#: Our garrison belief is "low confidence" at or below this. `belief_indep` decays 0.02
#: a turn from 1.0 to a 0.3 floor, so this is roughly a sighting 20+ turns old.
LOW_CONFIDENCE = 0.6
#: A target must be worth at least this many times the probe's own gold before a
#: non-throne province is probed at all (the scouting playbook's `SCOUT_PAYBACK` shape).
PROBE_PAYBACK = 3.0


def war_nations(store, ctx, obs) -> dict[int, str]:
    """{nation_id: why} for every nation we may lawfully march on. Nothing else.

    Two witnesses, both already owned by other modules:
    * `agent/lanes/military.at_war_with` -- the political gate a real attack passes
      (a standing `belief_relation` war, or this turn's diplomacy lane declaring it).
    * `belief_war_status` with `involves_us` and status `fighting` -- a fight between
      us and that nation observed on the last played turn.
    A nation with neither witness is absent, so it can never be probed.
    """
    from dominions.agent.lanes.military import at_war_with

    us = obs.nation_id
    out: dict[int, str] = {}
    if store is None or us is None:
        return out
    seen = {int(r["owner_est"]) for r in store.read("belief_province_owner", turn=obs.turn)
            if r.get("owner_est") is not None}
    for nation in sorted(seen - INDEPENDENT_OWNERS - {int(us)}):
        if at_war_with(store, ctx, nation, us):
            out[nation] = "political gate: at war"
    for row in store.read("belief_war_status", turn=obs.turn):
        if not row.get("involves_us") or row.get("status") != "fighting":
            continue
        for side in (row.get("nation_a"), row.get("nation_b")):
            if side is None or int(side) in (int(us), *INDEPENDENT_OWNERS):
                continue
            out.setdefault(int(side), "belief_war_status: fighting")
    return out


def permitted(obs, ctx, store) -> tuple[list[dict], dict[int, str]]:
    """THE ONLY producer of probe candidates: ([{province, owner, permission}], refusals).

    A province reaches the list from exactly two sources -- an independent holder, or a
    nation in `war_nations`. Every other owner is recorded in `refusals` and never built
    into a row, so no later filter has to be trusted to remove it.
    """
    rows: list[dict] = []
    refusals: dict[int, str] = {}
    if store is None or obs.nation_id is None:
        return rows, refusals
    wars = war_nations(store, ctx, obs)
    for row in store.read("belief_province_owner", turn=obs.turn):
        owner, province = row.get("owner_est"), row.get("province")
        if owner is None or province is None or int(owner) == int(obs.nation_id):
            continue
        owner, province = int(owner), int(province)
        if owner in INDEPENDENT_OWNERS:
            rows.append({"province": province, "owner": owner, "permission": "independent"})
        elif owner in wars:
            rows.append({"province": province, "owner": owner,
                         "permission": f"at_war:{owner} ({wars[owner]})"})
        else:
            refusals[province] = (f"nation {owner} is not a holder we are at war with -- "
                                  "probing it would start a war for intel; never a candidate")
    return rows, refusals


def _low_confidence(store, turn: int, row: dict) -> str | None:
    """Why this province's garrison belief is too weak to price. None = we know enough.

    An independent province is read from `belief_indep_revealed` first -- a fight there
    has already bought the truth (PR #1521), so probing it again would buy nothing --
    then from `belief_indep` (missing row = never seen, a `stale` row = what we saw has
    since fought, a decayed row = an old sighting). A nation's province has only ONE
    honest head-count, `belief_national_garrison`, which exists only after a real fight
    -- so no row there means we have never learned it.
    """
    if row["owner"] in INDEPENDENT_OWNERS:
        if store.latest("belief_indep_revealed", province=row["province"]) is not None:
            return None
        belief = store.latest("belief_indep", province=row["province"])
        if belief is None:
            return "no belief_indep row: the garrison has never been seen"
        if belief.get("stale"):
            return "belief_indep marked stale: what we saw there has since fought"
        confidence = belief.get("confidence")
        if confidence is None or float(confidence) <= LOW_CONFIDENCE:
            return f"belief_indep confidence {confidence} <= {LOW_CONFIDENCE}"
        return None
    from dominions.agent.lanes.military import revealed_enemy_force

    if revealed_enemy_force(store, row["province"]) is None:
        return "no belief_national_garrison row: no fight has ever revealed this garrison"
    return None


def _worth_probing(store, turn: int, row: dict, thrones: dict, best_stack: dict,
                   probe_gold: float) -> tuple[bool, float, str] | None:
    """(qualifies, rank value in gold, why). Three real signals, no invented ones."""
    value_gold = V.province_value(store, turn, row["province"])
    if row["province"] in thrones:
        return True, value_gold, "an unheld throne: the ascension condition itself"
    belief = store.latest("belief_indep", province=row["province"]) or {}
    est = belief.get("est_total")
    stack = best_stack.get(row["province"])
    if est is not None and stack is not None and float(est) > float(stack):
        return True, value_gold, (f"believed garrison {float(est):.0f} exceeds the best stack "
                                  f"we priced against it ({stack}) -- a large force we cannot "
                                  "currently price a winnable attack on")
    if value_gold >= PROBE_PAYBACK * probe_gold:
        return True, value_gold, (f"province value {value_gold:.0f} gold >= {PROBE_PAYBACK:g}x "
                                  f"the probe's {probe_gold:.0f} gold")
    return None


def probe_units(obs, ctx, store) -> list[dict]:
    """Our own cheap, expendable, unencumbered commanders -- cheapest first.

    Cheap is read from the rules database (`tactics/pricing.gold_costs`), never from a
    hardcoded unit id. A caster, our god, a wounded commander or one leading a squad is
    never spent: a probe is meant to be lost.
    """
    gamedata = ctx.features.get("gamedata_db")
    if not gamedata:
        return []
    from dominions.agent.tactics.pricing import gold_costs

    prices = gold_costs(gamedata)
    casters = {m["instance_id"] for m in (store.read("belief_mage", turn=obs.turn) if store else [])
               if (m.get("total_paths") or 0) > 0}
    casters |= {u["instance_id"] for u in obs.units
                if u.get("type_id") in (ctx.features.get("holy_types") or set())}
    led = ctx.features.get("led_squads") or {}
    orderable = ctx.features.get("orderable")
    out = []
    for u in obs.units:
        iid, tid = u.get("instance_id"), int(u.get("type_id") or 0)
        gold = prices.get(tid)
        if (u.get("nation") != obs.nation_id or not u.get("is_commander")
                or u.get("is_pretender") or (u.get("current_hp", 1) or 0) <= 0
                or iid in casters or led.get(iid)
                or (orderable is not None and iid not in orderable)
                or gold is None or float(gold) > PROBE_MAX_GOLD):
            continue
        out.append({"unit": u, "gold": float(gold)})
    return sorted(out, key=lambda r: (r["gold"], r["unit"]["instance_id"]))


def _passable(obs, provinces: dict, traits: dict, units: list[dict],
              province: int) -> tuple[list[dict], dict[int, str]]:
    """Split the cheap commanders into (those that can really march there, why the rest cannot).

    A NEIGHBOUR IS NOT A DOOR -- the same rule PR #1564 put on the redeploy fallback, which
    this module never had. Bordering the target only says the two provinces touch; whether
    THIS body can cross that border, or survive the terrain on the far side, is
    `agent/movement.refusal`, and it is the very check `agent/deployment.refusals` applies
    AFTER the order is written. Asking it here instead of there is not a new gate: it is the
    same gate, asked of the same force, one step earlier, so a refusal costs the turn's
    next-best probe rather than the whole turn.

    Measured in `v12-round48` (nation 60, Mid-Era Ulm), read from each game's own
    `order_audit`. g002 marched on province 9 and had it thrown back as `deployment:
    movement: underwater entry unproven for unit types [1975]` on **42 turns, t99 to t200**
    -- the entire back half of the game -- and on province 23 for 8 more (t185-t192).
    Replaying g002's real turn-100 board (`snapshots/turn_100/*.trn` through
    `agent.perception.perceive`) reproduces the recorded order exactly, `move 1542 -> 9`,
    and `refusal` names the same reason the game recorded. Province 9 was the richest
    candidate on the board (5,726 gold), so it was re-picked first every single turn while
    the commander stood still.

    Nothing about that refusal can change while the force does not: a river is a river and
    the sea is the sea, so there is nothing to remember across turns and no repeat count to
    wait out. The refusal is recomputed from THIS turn's observation every turn, so a probe
    that gains a crossing trait, or a border that freezes over, is passable again the moment
    it truly is.

    NOT THIS DEFECT, and still open: g003's province 75 (24 turns, t47-t94, `river crossing
    unproven`) is a different mechanism. Commander 2091 was picked as a probe when its own
    body COULD ford that border; `agent/lanes/army.MusterDecider` then loaded 16 unsquadded
    troops onto it in the same turn, and `agent/deployment.refusals` priced the 17-body
    force it had become. Asking `refusal` of the bare probe here does not reach that, and
    fixing it belongs in the muster lane, not this one.
    """
    from dominions.agent.force_members import with_ridden_mounts
    from dominions.agent.movement import refusal

    target = provinces.get(int(province))
    passable: list[dict] = []
    blocked: dict[int, str] = {}
    for candidate in units:
        unit = candidate["unit"]
        source = provinces.get(int(unit.get("province") or 0))
        if source is None or target is None:
            continue
        if int(province) not in {int(n) for n in (source.get("neighbours") or ())}:
            continue
        why = refusal(with_ridden_mounts([unit], obs.units), source, target, traits)
        if why:
            blocked[int(unit["instance_id"])] = why
            continue
        passable.append(candidate)
    return passable, blocked


def candidates(obs, ctx, store) -> tuple[list[dict], list[Reason]]:
    """This turn's ranked probe rows, and the refusals worth writing down."""
    rows, refusals = permitted(obs, ctx, store)
    trace: list[Reason] = []
    if refusals:
        trace.append(Reason("probe safety rule", {"provinces": sorted(refusals)},
                            "a province held by a nation we are not at war with is never "
                            "built into a probe candidate (user ruling 2026-09-18)"))
    units = probe_units(obs, ctx, store)
    if not rows or not units:
        if not units:
            trace.append(Reason("probe unit", None,
                                f"no orderable commander at or under {PROBE_MAX_GOLD:.0f} gold "
                                "that is not a caster, our god or leading a squad"))
        return [], trace
    from dominions.agent.lanes.military import unheld_thrones

    thrones = unheld_thrones(store, obs.turn, obs.nation_id)
    best_stack: dict[int, int] = {}
    for option in store.read("belief_attack_option", turn=obs.turn):
        pid, n = option.get("to_province"), option.get("stack_n")
        if pid is not None and n is not None:
            best_stack[int(pid)] = max(best_stack.get(int(pid), 0), int(n))
    provinces = {int(p["province_id"]): p for p in obs.provinces}
    traits = ctx.features.get("movement_traits") or {}
    cheapest = units[0]["gold"]
    scored: list[dict] = []
    for row in rows:
        weak = _low_confidence(store, obs.turn, row)
        if weak is None:
            continue
        worth = _worth_probing(store, obs.turn, row, thrones, best_stack, cheapest)
        if worth is None:
            continue
        _, value_gold, why_value = worth
        reachable, blocked = _passable(obs, provinces, traits, units, row["province"])
        if blocked:
            trace.append(Reason(
                "probe cannot cross", {"province": row["province"], "refused": blocked},
                "a neighbour is not a door: the border or the destination's own terrain "
                "refuses this probe, and marching it again next turn would change nothing"))
        if not reachable:
            continue
        scored.append(dict(row, value_gold=value_gold, why_value=why_value,
                           why_confidence=weak, units=[u["unit"]["instance_id"] for u in reachable],
                           gold=reachable[0]["gold"]))
    scored.sort(key=lambda r: (-r["value_gold"], r["province"]))
    return scored, trace


def orders(obs, ctx, rows: list[dict], assigned: set[int]) -> tuple[list[ProposedOrder], list[Reason]]:
    """At most `PROBES_PER_TURN` moves, using only commanders `assigned` does not hold.

    `assigned` is every commander an alternative has ALREADY ordered -- a march, a patrol,
    a sneak. A probe therefore never displaces a real priced attack: it only ever spends a
    commander that this turn's plan left idle.
    """
    out: list[ProposedOrder] = []
    trace: list[Reason] = []
    taken = set(assigned)
    for row in rows:
        if len(out) >= PROBES_PER_TURN:
            break
        permission = row.get("permission")
        if not (permission == "independent" or str(permission).startswith("at_war:")):
            raise ValueError(f"probe candidate for province {row.get('province')} carries no "
                             f"war permission ({permission!r}); refusing to march")
        free = [iid for iid in row["units"] if iid not in taken]
        if not free:
            continue
        iid = free[0]
        taken.add(iid)
        valuation = V.value(
            ctx, float(row["value_gold"]), "knowledge",
            f"probe {iid} attacks {row['province']} to reveal its real garrison "
            f"({row['why_confidence']}; {row['why_value']}; permission {permission}); "
            f"the probe itself is expected to be lost at {row['gold']:.0f} gold",
            changes={})
        out.append(ProposedOrder(method="move", commander_iid=int(iid),
                                 args={"destination": int(row["province"])}, valuation=valuation))
        trace.append(Reason("probe attack",
                            {"province": row["province"], "owner": row["owner"],
                             "permission": permission, "commander": iid,
                             "probe_gold": row["gold"], "value_gold": round(row["value_gold"], 1)},
                            f"{row['why_confidence']}; {row['why_value']}; a lost fight still "
                            "reports the real garrison composition"))
    return out, trace
