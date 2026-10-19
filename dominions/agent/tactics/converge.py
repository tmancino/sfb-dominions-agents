"""Two armies, two provinces, one target, the SAME turn -- the engine joins the battle.

Plain English. When two of our armies stand in two different provinces that both touch the
same hostile province, they have two ways to fight it together. The lane knows one of them:
walk one army into the other's province this turn, and attack together next turn
(`tactics/concentration.propose`). That costs a turn of marching, and it leaves the target
free to reinforce or run while we shuffle.

The other way costs nothing. Both armies issue an attack order at the same province in the
SAME turn, and the game itself puts them in one battle. Nothing in the agent has ever
expressed that. `agent/lanes/military.py` prices one `from_province -> to_province` at a
time, and its `taken_from` rule then allows at most one plan per source province; two
half-strength neighbours therefore either attack alone at bad odds, or are both refused,
or one of them is walked away by the staging path.

## The rules say the engine combines them

`documents/dom6manual.pdf`, "Initiation of combat" (page 49): *"Combat in Dominions 6 is
resolved between any mutually discovered enemy forces in a province"* -- per province, per
SIDE. The paragraph immediately after it, "More than two enemies in combat": *"If forces
from different sides occupy the same province at the end of a turn ... There will never be
more than two sides (attacker and defender) in a single battle."* Our two armies are not
different sides, so they are one attacker in one battle. The order list says the same thing
outright for the stealth case (page 55, "Attack Current Province"): *"The unit will join
with friendly units attacking the province, if there are any."*

## It happens constantly, and we have never once done it

Read from the games' own `beliefs.sqlite3` (batch `v12-round24`, coordinate
`dominions_ulm_ma.199`, nation 60 Mid-Era Ulm, four games, 310 turns):

| game | turn/target pairs with 2+ of our bordering armies | ... where NONE of them reached p_win 0.80 |
|---|---|---|
| g000 | 288 | 80 |
| g001 | 316 | 127 |
| g002 | 397 | 143 |
| g003 | 221 | 49 |

Of the independent-held ones where no single army cleared the bar, 40 had a COMBINED head
count of at least 1.2x the believed garrison -- 15 in g000, 4 in g001, 20 in g002, 1 in
g003. And across all four games, the number of turns on which we actually ordered two
different source provinces into one target province is **zero**.

g002's province 50 is the case this module was written against. It is independent, believed
98.75 bodies (`belief_indep` `est_total`, from 79 seen, Lion Tribe Archers and Warriors),
and for thirteen turns two of our armies sat on its border:

| turn | 56 -> 50 | 58 -> 50 | combined soldiers | combined / believed |
|---|---|---|---|---|
| 45 | p 0.11 | p 0.55 | 148 | 1.50 |
| 46 | p 0.68 | p 0.17 | 163 | 1.65 |
| 54 | p 0.63 | p 0.15 | 187 | 1.89 |
| 55 | p 0.63 (183 troops) | p 0.15 (14 troops) | 197 | 1.99 |
| 57 | p 0.78 | p 0.24 | 126 | 1.28 |

Province 50 was never attacked in that game. Not once, in 71 turns.

## What this does NOT do

* **No gate moves.** The combined force is priced through the SAME odds model
  (`store._attack_odds_model`) on the SAME inputs, and must clear the SAME
  `policy.threshold` (0.80), the same `preservation_refusal`, and the same EV floor when
  the conquest-priority rule does not apply. If the combined force does not clear the bar,
  there is no plan.
* **No new target set.** An independent holder (owner 0, and the engine's "Special
  Monsters" 4) or a nation `military.at_war_with` says we are already fighting -- the
  PR #1523 rule, read through the same gate. A neutral is never a target.
* **It never competes with a working attack.** It only ever looks at targets where NO
  single source reached the threshold on its own, and it only ever uses source provinces
  and commanders this turn's plan left idle. A source the lane already marches, a commander
  already committed, one not in the orders file, or one currently injured is not available.
* **It is not a merge.** No army moves onto our own ground here. Every order is a move into
  the target province, all in this turn.
"""

import json
import math

from dominions.agent.battle_environment import attach
from dominions.agent.force_members import with_ridden_mounts
from dominions.agent.movement import refusal
from dominions.agent.types import Alternative, ProposedOrder, Reason

#: Two source provinces is the whole point; one is the ordinary attack path.
MIN_SOURCES = 2


def _force(obs, ctx, source: int, commanders: list[int]) -> list[dict]:
    """The bodies that actually march: these commanders and the squads they lead.

    The same reconstruction `agent/lanes/military.py` performs when a force changes
    (`known_assignment`), so the priced force is the one the orders move.
    """
    led = ctx.features.get("led_squads") or {}
    army = [u for u in obs.units
            if u.get("nation") == obs.nation_id and u.get("province") == source
            and (not u.get("is_commander") or u["instance_id"] in commanders)]
    if all(c in led for c in commanders):
        squads = {sid for c in commanders for sid in led[c]}
        army = [u for u in army
                if u["instance_id"] in commanders
                or (not u.get("is_commander") and u.get("squad_id") in squads)]
    return with_ridden_mounts(army, obs.units)


def _available(obs, ctx, target: int, commanders: list[int]) -> list[int]:
    """Commanders this turn's plan has left free to march. No gate is relaxed here."""
    from dominions.agent.beliefs.attack_odds import current_injuries
    from dominions.agent.deployment_planning import committed_commanders

    orderable = ctx.features.get("orderable")
    busy = committed_commanders(ctx, target)
    injured = {u["instance_id"] for u in obs.units if current_injuries([u], obs.turn)}
    injured |= {u.get("rider_iid") for u in obs.units
                if u.get("is_mount") and u["instance_id"] in injured}
    return [c for c in commanders
            if (orderable is None or c in orderable) and c not in busy and c not in injured]


def _lawful(store, ctx, obs, provinces: dict, target: int, owner) -> bool:
    """The PR #1523 political rule, unchanged: independents, or a nation we already fight."""
    from dominions.agent.lanes.military import at_war_with
    from dominions.agent.tactics.probe_attack import INDEPENDENT_OWNERS

    if owner is None or target not in provinces or provinces[target].get("owner") != owner:
        return False
    if owner == obs.nation_id:
        return False
    return owner in INDEPENDENT_OWNERS or at_war_with(store, ctx, owner, obs.nation_id)


def _price(model, combined, obs, target: int, owner, belief):
    """`(p_win, exp_loss_troops, exp_loss_gold, stack_gold)` from the lane's own odds model."""
    if owner in (0, 4):
        if belief is None or not callable(getattr(model, "p_win_indep", None)):
            return None
        p = model.p_win_indep(combined, obs.turn, belief)
        if p is None:
            return None
        losses = model.expected_loss(combined, obs.turn, belief)
        if losses is None:
            return None
        estimate = (p, *losses)
    else:
        if not callable(getattr(model, "national_assessment", None)):
            return None
        estimate, _ = model.national_assessment(combined, obs, target)
        if estimate is None:
            return None
    p, lt, lg, sg = estimate
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
               for v in (p, lt, lg, sg)):
        return None
    if not 0 <= p <= 1 or lt < 0 or lg < 0 or sg < 0:
        return None
    return float(p), float(lt), float(lg), float(sg)


def propose(obs, ctx, policy, chosen=(), values=None, taken_from=(), refusals_out=None):
    """One simultaneous multi-province attack, or None.

    `chosen` is the lane's already-selected plans, `taken_from` the `(province, variant)`
    pairs it has already committed; both are read so this can never take a source province
    or a commander that is already marching.

    `refusals_out`, when given, is extended with this tactic's named refusals WHETHER OR NOT
    a plan comes back. Without it the refusals rode only on the returned alternative, so on
    exactly the turns this tactic matters -- the turns the lane holds -- its verdict was
    invisible: v12-round36/g002 holds on 42 of 134 turns and carries not one converging-attack
    reason on any of them, while the same game records 24 of them on turns it attacked. "Did
    combining two armies get considered?" could not be answered from the game's own record.
    """
    store = ctx.features.get("beliefs")
    model = getattr(store, "_attack_odds_model", None)
    if store is None or model is None:
        return None
    provinces = {p["province_id"]: p for p in obs.provinces}
    own = {p for p, r in provinces.items() if r.get("owner") == obs.nation_id}
    traits = ctx.features.get("movement_traits") or {}
    beliefs = {r["province"]: attach(r, obs, r["province"])
               for r in store.read("belief_indep", turn=obs.turn)
               if r.get("province") is not None and not r.get("stale")}
    marching = {order.commander_iid for alternative in chosen for order in alternative.orders}
    spent = {province for province, _variant in taken_from}
    by_target: dict[int, list[dict]] = {}
    for option in store.read("belief_attack_option", turn=obs.turn):
        by_target.setdefault(option.get("to_province"), []).append(option)
    refusals: list[Reason] = []
    rows: list[dict] = []
    for target, options in sorted(by_target.items(), key=lambda kv: (kv[0] is None, kv[0])):
        if target is None or target in own or len(options) < MIN_SOURCES:
            continue
        owner = next((o.get("owner_est") for o in options if o.get("owner_est") is not None), None)
        if not _lawful(store, ctx, obs, provinces, target, owner):
            continue
        # A target ANY single source can already take belongs to the ordinary attack path.
        if any(policy.conquest_priority(o) for o in options):
            continue
        sources: list[dict] = []
        for option in sorted(options, key=lambda o: o.get("from_province") or -1):
            source = option.get("from_province")
            if (source not in own or source in spent
                    or target not in (provinces[source].get("neighbours") or [])
                    or policy._home_threat_reason(ctx, source, obs.turn)):
                continue
            commanders = _available(obs, ctx, target, json.loads(option["stack_cmds"]))
            commanders = [c for c in commanders if c not in marching]
            if not commanders:
                continue
            force = _force(obs, ctx, source, commanders)
            if not force or refusal(force, provinces[source], provinces[target], traits):
                continue
            sources.append({"source": source, "commanders": commanders, "force": force,
                            "soldiers": sum(not u.get("is_commander") and not u.get("is_mount")
                                            for u in force),
                            "p_alone": option.get("p_win")})
        if len(sources) < MIN_SOURCES:
            continue
        combined = [u for s in sources for u in s["force"]]
        priced = _price(model, combined, obs, target, owner, beliefs.get(target))
        if priced is None:
            refusals.append(Reason(
                "converging attack unpriced", {"target": target,
                                               "sources": [s["source"] for s in sources]},
                "the odds model cannot price the combined force; no simultaneous attack claimed"))
            continue
        p, lt, lg, sg = priced
        option = {"p_win": p, "exp_loss_troops": lt, "exp_loss_gold": lg, "stack_gold": sg,
                  "owner_est": owner,
                  "stack_n": sum(not u.get("is_commander") for u in combined),
                  "stack_soldiers": sum(not u.get("is_commander") and not u.get("is_mount")
                                        for u in combined)}
        # THE SAME MEASURED FLOOR THE SINGLE-STACK ATTACK ANSWERS TO (PR #1537). The odds
        # model does NOT keep a small force out of an independent province: across
        # v12-round24..29 the model priced 20 sub-15 marches on an independent at p_win >=
        # 0.80, and the twelve that were fought won 3 -- v12-round28/g003 alone threw 10-12
        # troops at province 67 on turns 35, 36, 37, 39 and 40 at a priced 0.83-0.84 and lost
        # every one. `policy.min_troops` (5) is the general floor; `troop_floor` is the one
        # that reads the target. Gating here on the general floor would have let a combined
        # force back through the door the single-stack path now closes.
        floor = policy.troop_floor(option)
        if option["stack_soldiers"] < floor:
            refusals.append(Reason(
                "converging attack below the troop floor",
                {"target": target, "owner": owner, "floor": floor,
                 "sources": [s["source"] for s in sources],
                 "combined_soldiers": option["stack_soldiers"]},
                f"combined force of {option['stack_soldiers']} soldiers is under the "
                f"{floor}-soldier floor this target demands; no simultaneous attack claimed"))
            continue
        ev, value, loss = policy.expected_value(
            option, (values or {}).get(target), policy.floor_value)
        priority = policy.conquest_priority(option)
        if p < policy.threshold or (not priority and ev < policy.ev_floor):
            refusals.append(Reason(
                "converging attack below the bar",
                {"target": target, "sources": [s["source"] for s in sources],
                 "combined_p_win": round(p, 3), "combined_soldiers": option["stack_soldiers"],
                 "alone": {s["source"]: s["p_alone"] for s in sources}},
                f"combined estimate {p:.3f} against the {policy.threshold:.2f} floor "
                f"(ev {ev:.0f}); no gate was relaxed"))
            continue
        # STRICTER THAN THE ORDINARY PATH, DELIBERATELY. `lanes/military.py` skips force
        # preservation whenever `conquest_priority` holds, and since `threshold` is floored
        # at CONQUEST_PRIORITY_PWIN (0.80) that is every attack it takes -- so the same
        # `None if priority else ...` here would be a branch that can never fire. This
        # tactic therefore always asks, and refuses a combined attack whose own survivors
        # would fall below `min_troops` or whose casualty fraction is ruinous. It can only
        # ever refuse a plan that does not exist today; it relaxes nothing.
        blocked = policy.preservation_refusal(option, target_value=value)
        if blocked:
            refusals.append(Reason("converging attack force preservation",
                                   {"target": target, "expected_losses": lt,
                                    "troops": option["stack_n"]}, blocked))
            continue
        rows.append({"target": target, "owner": owner, "sources": sources, "option": option,
                     "ev": ev, "value": value, "loss": loss, "priority": priority})
    ctx.features["converging_attack"] = {
        "turn": obs.turn, "min_sources": MIN_SOURCES,
        "candidates": [{"target": r["target"], "owner": r["owner"],
                        "sources": [s["source"] for s in r["sources"]],
                        "combined_soldiers": r["option"]["stack_soldiers"],
                        "combined_p_win": r["option"]["p_win"], "ev": r["ev"],
                        "alone": {s["source"]: s["p_alone"] for s in r["sources"]}}
                       for r in rows],
        "refused": [reason.concluded for reason in refusals],
        "basis": "belief_attack_option grouped by target x the same attack odds model, the "
                 "same 0.80 floor, the same political gate; the engine joins same-side "
                 "attackers into one battle (dom6manual.pdf p.49, 'More than two enemies in "
                 "combat'; p.55, 'Attack Current Province')",
    }
    if rows:
        best = max(rows, key=lambda r: r["ev"])
        return _alternative(obs, ctx, policy, best, refusals)
    if refusals_out is not None:
        refusals_out.extend(refusals)
    return None


def _alternative(obs, ctx, policy, row, refusals):
    from dominions.agent import value as V

    target, option = row["target"], row["option"]
    sources = row["sources"]
    commanders = [c for s in sources for c in s["commanders"]]
    where = "+".join(str(s["source"]) for s in sources)
    tag = V.value(
        ctx, row["ev"], "land",
        f"{option['stack_n']} troops attack {target} from {where} in the same turn: "
        f"p_win {option['p_win']:.2f} x province {row['value']:.0f} gold minus expected loss "
        f"{row['loss']:.0f}; the engine joins same-side attackers into one battle",
        turns=1, changes={"provinces": float(option["p_win"])})
    share = V.Valuation(round(tag.value / len(commanders), 2), tag.kind, tag.node,
                        tag.basis + f" (1/{len(commanders)} per commander)",
                        round(tag.raw / len(commanders), 2), tag.turns,
                        win=(round(tag.win / len(commanders), 5) if tag.win is not None else None),
                        win_basis=tag.win_basis)
    alone = {s["source"]: s["p_alone"] for s in sources}
    return Alternative(
        orders=[ProposedOrder("move", c, {"destination": target}, valuation=share)
                for c in commanders],
        plan=(f"converge on {target}: {len(sources)} armies attack from {where} in the same "
              f"turn ({option['stack_n']} troops, p_win {option['p_win']:.2f}, ev {row['ev']:.0f})"),
        score=row["ev"], value=option["p_win"],
        features={"mission": "converge", "to": target, "from_provinces": [s["source"] for s in sources],
                  "from": sources[0]["source"], "p_win": option["p_win"], "ev": row["ev"],
                  "value_gold": row["value"], "exp_loss_gold": row["loss"],
                  "owner_est": row["owner"], "stack_n": option["stack_n"],
                  "conquest_priority": row["priority"], "priced_commanders": commanders,
                  "simultaneous_attack": True, "p_win_alone": alone,
                  "troop_assignment_assumption": "observed assigned troops"},
        trace=[
            Reason("converging attack",
                   {"target": target, "sources": [s["source"] for s in sources],
                    "commanders": commanders,
                    "soldiers_by_source": {s["source"]: s["soldiers"] for s in sources},
                    "p_win_alone": alone},
                   f"no single army clears {policy.threshold:.2f} alone; the combined force "
                   f"is priced at {option['p_win']:.3f} by the same odds model, and the "
                   "engine resolves same-side attackers as one battle -- so no turn is "
                   "spent merging first"),
            Reason("odds", {"target": target, "stack_n": option["stack_n"]},
                   {"p_win": option["p_win"], "exp_loss_troops": option["exp_loss_troops"]}),
            Reason("province value", {"to": target}, {"value_gold": round(row["value"], 1)}),
            Reason("political gate", {"owner": row["owner"]},
                   "clear: independent, Special Monsters, or at war"),
            *refusals,
        ])
