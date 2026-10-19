"""Rank, sequence and schedule EVERY known throne toward the ascension point total.

Plain English. Winning is not "take a throne" -- it is "hold enough throne POINTS". That
makes the real question a set question: which combination of thrones, taken in which order,
reaches the required total soonest? Two layers already exist and neither answered it:

* `agent/throne_portfolio.py` scores every known throne, but knows nothing about force --
  it cannot say how many soldiers a throne costs or when we could afford them.
* `agent/beliefs/campaign.py` sizes force honestly, but its target universe is
  `belief_attack_option`, which is only the provinces we BORDER this turn. A throne three
  hops away is invisible to it.

So no layer ever compared thrones against each other with both facts in hand, and none of
them reasoned about a POINT TOTAL at all. This module is that join, and it is the only
place that decides which throne we actually commit an attack to.

## The four poles of "when does this throne become a point"

A throne scores only when all of these have happened, so the time-to-point is the LONGEST
pole, not the first one:

| pole | where the number comes from |
|---|---|
| travel | `throne_portfolio` `army_distance` -- a real friendly-corridor BFS |
| force | `belief_campaign` `gold_needed` over `belief_treasury` income -- real gold, real income |
| claim | `throne_portfolio` `claimant_distance` -- a real BFS from our Holy-3+ commanders |
| hold | measured post-capture retention, below |

The claim pole is not a formality. Owning the province is NOT the win condition: a
Holy-3+ commander (prophet or pretender) must stand there and issue the claim order, and
`agent/throne_claims.py` only records it when the engine's own message fires. Measured over
batches v12-round35..40 (`beliefs.sqlite3`, nation 60, coordinate `dominions_ulm_ma.199`):

    throne provinces we captured                  22
    ... where our points NEVER rose within 25 turns  9  (40.9%)
    ... claim lag when it did land   median 4 turns, mean 4.4, p90 7, max 11

Four captures in ten produced no point at all. A planner that stops at military control is
aiming at the wrong finish line two fifths of the time, which is why the claim pole is a
first-class term here rather than a downstream lane's problem.

## Readiness is MEASURED, never a flat guess

`configs/throne_portfolio.yaml` carried `preparation_weight: 0.55` -- a stated guess for
"how ready are we for a throne nothing has priced". Measured over the same batches, for
every (throne, turn) with no priced attack option, the rate that the throne became ours
within 10 turns:

| throne state at turn T | n | became ours within 10 turns | rate | 95% CI |
|---|---|---|---|---|
| unpriced, free (holder 0) | 2192 | 50 | **0.0228** | [0.0173, 0.0299] |
| unpriced, enemy-held | 4882 | 27 | **0.0055** | [0.0038, 0.0080] |
| priced < 0.5 | 527 | 24 | 0.0455 | -- |
| priced 0.5-0.9 | 262 | 44 | 0.1679 | -- |
| priced >= 0.90 | 76 | 31 | 0.4079 | -- |

The guess was 0.55. The truth is 0.0228 and 0.0055 -- wrong by 24x and 100x, and the two
classes differ from each other by 4.1x with non-overlapping intervals, so one flat number
could never have been right. This is the whole mechanism behind the throne fixation: a flat
0.55 let an UNREACHABLE enemy throne outscore a free throne we had real 0.71-0.75 odds on,
because the unreachable one was being valued as a coin flip.

It also answers the deferred `denial_value` question. The config adds a flat
`denial_value = point_value` bonus for enemy ownership, on the theory that taking a throne
off a rival is worth extra. The data says enemy ownership is a PENALTY on acquisition, not a
bonus: 4.1x worse unpriced, and 0.41 against 0.61 even at priced odds over 0.90. The
conditional `imminent_denial_bonus` -- a rival actually at the win threshold -- is left
alone, because that is a real and separate effect. The unconditional bonus is now paid
against a readiness 92x smaller, which is where the correction belongs: readiness was the
guess, the denial preference is a stated policy.

## Holding it afterwards

A throne recaptured next turn is not a win. Measured post-capture retention, same batches,
"still ours 10 turns later":

| taken from | n | still ours | rate | 95% CI |
|---|---|---|---|---|
| free/independent | 8 | 8 | 1.000 | [0.676, 1.000] |
| another nation | 12 | 8 | 0.667 | [0.391, 0.862] |

Small samples, and the intervals say so. They are carried as a defensibility multiplier with
their own `n` in the basis string so the number can be audited rather than trusted.

## A throne is worth its LEVEL, and the plan must pay for it

Thrones are not all worth one point. `belief_throne.level` is the real point value, 1 to 3,
and `gamedata/gamedata.sqlite3` holds 36 level-1, 26 level-2 and 12 level-3 throne sites. The
per-throne `rate` has always carried that value (`points * readiness * defensibility /
turns`), but `_minimum_set` did not: it stopped at the smallest feasible number of PROVINCES,
which is only the cheapest plan while every throne is worth the same. One level-3 throne
closes a 3-point gap alone, so it was chosen over three cheap level-1 thrones no matter what
it cost. That is fixed: cost is minimised over every feasible subset, so point value and real
difficulty are netted against one another.

That netting matters because the extra points really are paid for. The manual: "Throne
provinces are guarded by stronger independents, with higher throne levels having stronger
guardians and possibly neutral Pretender chassis." Where an attack option prices a throne,
that difficulty is already in `p_capture` and needs nothing added. Where nothing prices it,
the measured class rates are all we have -- and they were measured on level-1 thrones only,
because EVERY throne in EVERY recorded game (128 belief stores, v12-round11..47, coordinate
`dominions_ulm_ma.199`) is level 1. So the "higher level, stronger defence" claim is supported
by the rules and UNQUANTIFIED by our data. No discount is invented for it; the throne's
readiness is flagged `readiness_level_extrapolated` instead, and closing that number is an
open question for a map that actually carries a level-2 or level-3 throne.

## Parallel build-up, serial execution

Build-up runs in parallel across as many thrones as the treasury genuinely funds: targets are
taken in rank order while their cumulative `gold_needed` fits inside gold plus the income we
will really collect over `PREP_HORIZON` turns. Past that line they are `deferred`, named and
unfunded, rather than quietly starved.

Execution is serial by priority: exactly ONE throne is authorized for attack per turn -- the
highest-rate plan member whose campaign row is `ready`. Splitting a force across several
targets so that none of them clears its own win threshold is dominated play, and dominated
play is a defect.
"""
from __future__ import annotations

import math
from itertools import combinations

#: Measured 10-turn acquisition rate for a throne nothing has priced this turn, by holder
#: class. Replaces the flat 0.55 guess. Table and provenance in the module docstring.
PREPARATION_FREE = 0.0228
PREPARATION_HELD = 0.0055
#: The only throne LEVEL those two rates were measured on. Every throne in every recorded
#: game is level 1; level-2 and level-3 thrones exist in the game data but not on our maps.
MEASURED_LEVEL = 1
#: Measured post-capture retention over 10 turns, by who we took it from.
DEFENSIBILITY_FREE = 1.000
DEFENSIBILITY_HELD = 0.667
#: Measured claim lag, in turns, between owning a throne province and our points rising.
CLAIM_LAG = 4
#: How far ahead the treasury is allowed to promise income when funding parallel build-up.
PREP_HORIZON = 10
#: Exhaustive subset search is exact and cheap for the throne counts we see (4 per map).
#: Past this many candidates it degrades to a greedy pass rather than hanging.
MAX_EXACT = 12
#: A stated, explicitly-unknown horizon for a pole nothing measured. Never a probability.
UNKNOWN_TURNS = 12
#: Turns owed when NOTHING alive can claim a throne: a claimant must be created before any
#: throne can score. Held at the unknown horizon rather than invented, but it is charged to
#: EVERY throne, which is the point -- with no claimant, no throne is close to a point.
CLAIM_FROM_SCRATCH = UNKNOWN_TURNS


def _finite(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _readiness(p_capture, free, points=1):
    """The real odds when something priced them; otherwise the MEASURED class rate.

    Returns `(rate, basis, extrapolated)`. `extrapolated` is True when the number is the
    class rate applied to a throne LEVEL nothing measured -- see `_level_extrapolated`.
    """
    priced = _finite(p_capture)
    if priced is not None and 0 <= priced <= 1:
        return priced, "priced attack option this turn", False
    rate = PREPARATION_FREE if free else PREPARATION_HELD
    basis = (f"no priced option; measured 10-turn acquisition rate for an unpriced "
             f"{'free' if free else 'enemy-held'} throne "
             f"(n={2192 if free else 4882}, v12-round35..40)")
    if points > MEASURED_LEVEL:
        return rate, basis + "; " + _level_extrapolated(points), True
    return rate, basis, False


def _level_extrapolated(points):
    """Why an unpriced level-2/3 throne's odds are a stated extrapolation, not a measurement.

    Every throne in every recorded game -- all 128 belief stores from v12-round11 to
    v12-round47, coordinate `dominions_ulm_ma.199` -- is level 1, so the two class rates above
    were measured on level-1 thrones ONLY. The rules say that is not a safe transfer: the
    Dominions 6 manual states that "throne provinces are guarded by stronger independents,
    with higher throne levels having stronger guardians and possibly neutral Pretender
    chassis", and `gamedata/gamedata.sqlite3` carries 36 level-1, 26 level-2 and 12 level-3
    throne sites, so the harder ones are real, just absent from our maps.

    The manual gives no number and we have no observation, so no discount is invented here --
    inventing one would be the same flat-multiplier mistake the measured class rates replaced.
    The rate is passed through unchanged and flagged, so a reader sees an optimistic figure
    labelled as optimistic rather than a guess dressed as a measurement. The honest fix is a
    priced attack option, which overrides this branch entirely.
    """
    return (f"LEVEL {int(points)} THRONE, ODDS EXTRAPOLATED: this rate was measured on level-1 "
            f"thrones only (no level>1 throne appears in any recorded game) and the manual says "
            f"higher-level thrones carry stronger guardians, so it is optimistic by an "
            f"unmeasured amount")


def _defensibility(own, free):
    if own:
        return 1.0, "already ours; retention is the defence lane's problem, not acquisition's"
    if free:
        return DEFENSIBILITY_FREE, "measured retention after taking a free throne (8/8, v12-round35..40)"
    return DEFENSIBILITY_HELD, "measured retention after taking a throne off a nation (8/12, v12-round35..40)"


def _turns_to_force(gold_needed, income, gold_on_hand):
    """Real turns of real income to close a real gold gap. None when nothing sized it."""
    need = _finite(gold_needed)
    if need is None:
        return None, "campaign never sized this target"
    outstanding = max(0.0, need - max(0.0, _finite(gold_on_hand) or 0.0))
    if outstanding <= 0:
        return 0, "the force is already paid for"
    rate = _finite(income)
    if rate is None or rate <= 0:
        return None, "no income belief; turns to afford it are unknown, not zero"
    return int(math.ceil(outstanding / rate)), f"{outstanding:.0f} gold outstanding at {rate:.0f}/turn"


def _rows_by_province(portfolio):
    """Best portfolio row per throne province: the acquisition action when there is one."""
    best = {}
    for row in (portfolio or {}).get("rows") or ():
        pid = row.get("province")
        if type(pid) is not int:
            continue
        current = best.get(pid)
        acquisition = row.get("action") in {"capture", "capture_and_deny", "claim", "siege"}
        if current is None or (acquisition and current.get("action") not in
                               {"capture", "capture_and_deny", "claim", "siege"}):
            best[pid] = row
    return best


def evaluate(obs, *, portfolio, campaign_rows=(), ascension=(), treasury=None,
             claimed_sites=(), claimant=None):
    """One record per KNOWN throne, ranked, plus the plan, the one execution and the budget.

    Every throne in `obs.thrones` appears in `thrones`, whoever holds it. A throne nothing
    can price is present with its measured class readiness and a stated basis -- never
    silently dropped, which is how thrones went untracked before.
    """
    nation = obs.nation_id
    provinces = {int(p["province_id"]): p for p in obs.provinces}
    rows = _rows_by_province(portfolio)
    campaigns = {r["province"]: r for r in campaign_rows or () if type(r.get("province")) is int}
    asc = {int(r["nation"]): r for r in ascension or ()}
    mine = asc.get(nation, {})
    required = (portfolio or {}).get("required_points")
    if type(required) is not int or required <= 0:
        required = None
    held = mine.get("points_held")
    held = held if type(held) is int else None
    gap = max(0, required - held) if required is not None and held is not None else None
    claimed = {int(s) for s in claimed_sites or ()}
    purse = treasury or {}
    gold, income = _finite(purse.get("gold")) or 0.0, _finite(purse.get("income"))
    # CAN ANYONE CLAIM A THRONE AT ALL? `agent/holy_claimant.py` answers from the live board.
    # A missing assessment is not evidence of a claimant, so it is treated as unknown rather
    # than as "yes" -- the claim-distance branches below still apply in that case.
    no_claimant_at_all = (isinstance(claimant, dict)
                          and claimant.get("can_claim_today") is False)
    claimant_routes = ", ".join(r.get("route", "") for r in (claimant or {}).get("routes", ())) \
        if isinstance(claimant, dict) else ""

    thrones = []
    for raw_pid, throne in sorted((obs.thrones or {}).items(), key=lambda kv: int(kv[0])):
        pid = int(raw_pid)
        points = _finite(throne.get("level"))
        if points is None or points <= 0:
            continue
        province = provinces.get(pid, {})
        owner = province.get("owner")
        own = owner == nation
        free = owner in (None, 0)
        row = rows.get(pid, {})
        campaign = campaigns.get(pid, {})
        site_claimed = own and throne.get("site_id") in claimed

        readiness, readiness_basis, extrapolated = _readiness(row.get("p_capture"), free, points)
        if own:
            readiness, readiness_basis = 1.0, "the province is already ours; only the claim remains"
            extrapolated = False
        defensibility, defensibility_basis = _defensibility(own, free)

        # -- the four poles. Each is a real measurement or an explicit unknown. -----------
        travel = row.get("army_distance")
        travel = int(travel) if type(travel) is int else (0 if own else None)
        force, force_basis = _turns_to_force(campaign.get("gold_needed"), income, gold)
        claim_distance = row.get("claimant_distance")
        if site_claimed:
            claim, claim_basis = 0, "the site is claimed; it is already scoring"
        elif no_claimant_at_all:
            # NOT the same fact as "our claimant is far away". Nothing alive can claim ANY
            # throne, so every throne owes the time to create a claimant first -- and no unit
            # in the game is recruited above Holy 1, so that time is a prophet appointment or
            # a forged kit, never a purchase (agent/holy_claimant.py).
            claim = CLAIM_FROM_SCRATCH
            claim_basis = ("we have NO living Holy-3 commander: nothing could claim this throne "
                           "even standing on it. A claimant must be made first "
                           f"({claimant_routes or 'and no route to one is open'})")
        elif type(claim_distance) is int:
            claim = claim_distance + 1
            claim_basis = f"a Holy-3 claimant is {claim_distance} hop(s) away over our own ground"
        else:
            claim = None
            claim_basis = ("a Holy-3 claimant is alive but cannot reach it over our own ground; "
                           "the claim pole is unknown, and 41% of captures scored nothing (9/22)")
        # Winning the province needs travel AND the force; the claimant can march alongside,
        # so the claim is a parallel pole -- but it is still a pole, and it can be the longest.
        take = max(v for v in ((travel if travel is not None else UNKNOWN_TURNS),
                               (force if force is not None else UNKNOWN_TURNS)))
        if own:
            take = 0
        # A throne we hold but have not claimed still owes the measured claim lag.
        claim_pole = (claim if claim is not None else UNKNOWN_TURNS)
        if own and not site_claimed:
            claim_pole = max(claim_pole, CLAIM_LAG)
        turns = max(take, claim_pole)
        scoring = own and site_claimed

        expected = turns / (readiness * defensibility) if readiness * defensibility > 0 else math.inf
        rate = (points * readiness * defensibility / turns) if turns > 0 else math.inf
        status = ("scoring" if scoring else
                  "held_unclaimed" if own else
                  campaign.get("status") if campaign.get("status") in {"ready", "building"} else
                  "unpriced" if row.get("p_capture") is None else "building")

        thrones.append({
            "province": pid, "site_id": throne.get("site_id"), "points": int(points),
            "holder": owner, "own": own, "free": free, "claimed": site_claimed,
            "status": status, "scoring": scoring,
            "p_capture": _finite(row.get("p_capture")),
            "readiness": readiness, "readiness_basis": readiness_basis,
            "readiness_level_extrapolated": extrapolated,
            "defensibility": defensibility, "defensibility_basis": defensibility_basis,
            "turns_to_travel": travel, "turns_to_force": force, "turns_to_claim": claim,
            "force_basis": force_basis, "claim_basis": claim_basis,
            "turns_to_point": turns, "longest_pole": ("claim" if claim_pole >= take else
                                                      "force" if force is not None and travel is not None
                                                      and force >= travel else "travel"),
            "expected_turns": expected, "rate": rate,
            "troops_now": campaign.get("troops_now"), "troops_needed": campaign.get("troops_needed"),
            "gold_needed": _finite(campaign.get("gold_needed")),
            "campaign_tracked": pid in campaigns,
            "basis": "measured readiness and retention; portfolio corridors; campaign force",
        })

    thrones.sort(key=lambda t: (-t["rate"], t["province"]))
    plan, plan_points = _minimum_set(thrones, gap)
    plan_ids = [t["province"] for t in plan]

    # -- serial execution: exactly one attack commitment, the best READY plan member -------
    execute = next((t["province"] for t in plan if t["status"] == "ready" and not t["own"]), None)
    # -- parallel build-up: as many as the real purse funds, in rank order -----------------
    affordable = gold + (income or 0.0) * PREP_HORIZON
    prepare, deferred, spent = [], [], 0.0
    for throne in plan:
        if throne["province"] == execute or throne["scoring"]:
            continue
        cost = throne["gold_needed"] or 0.0
        if spent + cost <= affordable:
            spent += cost
            prepare.append(throne["province"])
        else:
            deferred.append(throne["province"])

    return {
        "turn": obs.turn, "required_points": required, "points_held": held, "points_gap": gap,
        "thrones": thrones, "coverage": len(thrones),
        "plan": plan_ids, "plan_points": plan_points,
        "plan_turns": max((t["expected_turns"] for t in plan), default=None),
        "execute": execute, "prepare": prepare, "deferred": deferred,
        "budget": {"gold": gold, "income": income, "horizon": PREP_HORIZON,
                   "affordable": affordable, "committed": spent},
        "basis": ("minimum throne set closing the point gap in the fewest expected turns; "
                  "build-up parallel within the real purse, attack commitment serial"),
        "scope": "planning priority only; the military lane still prices every attack",
    }


def _minimum_set(thrones, gap):
    """The cheapest combination of thrones whose points close the gap.

    Cost is EXPECTED turns -- each throne's time-to-point divided by the measured chance we
    actually get it -- so a fast throne we probably cannot take does not beat a slower one
    we can. Exact over every subset while the count is small, which it always is here.

    FEWEST THRONES IS NOT CHEAPEST once thrones are worth different points. The search used
    to stop at the smallest feasible SIZE, on the stated ground that "larger sets only add
    expected turns". That is true only while every throne is worth one point, because then no
    larger set is ever feasible when a smaller one is. A level-3 throne makes it false: one
    province can close a 3-point gap by itself, so size 1 is feasible, and the search
    committed to it however expensive it was. Measured on the reproduction in
    `tests/dominions/test_throne_sequence.py`, a level-3 throne priced at 0.25 against three
    level-1 thrones priced at 0.95 was chosen at 48.0 expected turns over a 37.9-turn trio
    that outranked it on every throne's own rate. Cost is now minimised over EVERY feasible
    subset, so the point value and the real difficulty are netted against each other instead
    of the point value winning on province count alone.
    """
    candidates = [t for t in thrones if not t["scoring"] and math.isfinite(t["expected_turns"])]
    scoring_points = sum(t["points"] for t in thrones if t["scoring"])
    if gap is None or gap <= 0:
        # No known requirement, or already there: still rank, but commit to nothing extra.
        return ([] if gap == 0 else candidates[:1]), scoring_points
    if len(candidates) > MAX_EXACT:
        chosen, total = [], 0
        for throne in candidates:          # already sorted by rate
            chosen.append(throne)
            total += throne["points"]
            if total >= gap:
                break
        return chosen, total
    best, best_key = None, None
    for size in range(1, len(candidates) + 1):
        for subset in combinations(candidates, size):
            points = sum(t["points"] for t in subset)
            if points < gap:
                continue
            # Cheapest expected turns first; ties broken on fewer thrones, then on the
            # province ids, so the same board always produces the same plan.
            key = (sum(t["expected_turns"] for t in subset), size,
                   tuple(sorted(t["province"] for t in subset)))
            if best_key is None or key < best_key:
                best, best_key = subset, key
    if best is None:
        return candidates, sum(t["points"] for t in candidates)
    ordered = sorted(best, key=lambda t: (-t["rate"], t["province"]))
    return list(ordered), sum(t["points"] for t in ordered)


def priority_targets(sequence) -> list[int]:
    """Provinces an idle army should walk toward, best first: the execution, then build-up.

    `agent/tactics/redeploy.py` consumes this. Before it existed, an army that had secured a
    throne and run out of neighbours walked to the NEAREST foreign province, ties broken on
    the lower province id -- entirely throne-blind, so a force that had just taken one throne
    would wander at whatever the map happened to put next to it instead of joining the next
    target in the winning sequence.
    """
    if not isinstance(sequence, dict):
        return []
    out = []
    if type(sequence.get("execute")) is int:
        out.append(sequence["execute"])
    out.extend(p for p in sequence.get("prepare") or () if type(p) is int and p not in out)
    return out
