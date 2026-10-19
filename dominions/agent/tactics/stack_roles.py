"""What KIND of stack is this, is it right for THAT objective, and is it already in place?

Plain English. `tactics/concentration.stage_unpriced` already walks an army over our own
ground and parks it next door to a hostile province -- the "get into position" half of the
job. What it never asked was *which* army, toward *which* objective, and -- the one that
costs turns -- *whether this army is already standing where it needs to be*. Every staging
candidate it builds scores 0.0, so the winner is decided by a dimensionless hint,
`residual_priority = 1/turns`: the CLOSEST detachment toward the CLOSEST objective,
whatever either of them is made of.

Measured in v12-round24 (coordinate `dominions_ulm_ma.199`, nation 60 Mid-Era Ulm, four
games, read from each game's own `beliefs.sqlite3`):

**Undersized stacks sent at objectives they cannot take.** Of the 72 `stage reserve` plans
those games chose, 37 name an objective whose garrison we actually believed; 12 of the 37
(32%) staged fewer soldiers than that garrison. Not close calls: g002 t48 walked TEN
soldiers two hops at province 38's believed 72.5, and g002 parked commander 7236's 29
soldiers on the road to province 6 (believed 46.25) for ten straight turns, t33 to t42,
until a 195-strong group finally arrived.

**And armies pacing between two staging provinces.** 14 of the 94 commander-staging events
changed objective within three turns; four walked straight back the province they had just
left. g002's commander 1094 is the clean case -- a ~98-soldier army on the frontier:

| turn | stands on | staged toward | objective | the objective's believed garrison |
|---|---|---|---|---|
| 49 | 44 | 56 | 51 | 56.2 |
| 50 | 56 | 44 | 38 | 75.0 |
| 51 | 44 | 56 | 51 | 135.0 |

Province 44 borders objective 38; province 56 borders objective 51. So on turn 51 that
army stood on 44, next door to a province holding a believed 30 bodies against its own
132, and the only thing the staging rule offered it was a march AWAY, to 56, for an
objective holding 135. It is not a ranking accident: `stage_unpriced` skips any candidate
whose `source` equals its `stage`, so a stack that is ALREADY next to a valid objective
can only ever be offered a journey somewhere else -- and next turn, the journey back.

## What this module adds

Two answers per candidate, both from beliefs that already exist:

1. **Can THIS force finish THAT objective?** -- an ordinal preference plus the sentence
   behind it, inserted BELOW every priced signal the chooser already has
   (`conquest_advance_priority`, then `score`) and ABOVE the route-length hint.
2. **Is this stack already on the frontier it belongs on?** -- if the province it stands
   in already borders a lawful objective it suits at least as well as the one it is being
   sent to, the march away is refused, and it stays in staging range to build up.

## What it does NOT do

* **No attack gate moves.** `ratio >= 0.84`, `p >= 0.8` and `ev >= 0` price attacks. This
  is a MOVE, exactly as `redeploy.py` is, and it consults none of them.
* **An under-strength stack still stages.** That is the point of staging: reach the
  objective and build up there (`concentration.propose` folds a neighbour in and reprices).
  Being under-strength costs a candidate a rank, never its candidacy.
* **An unknown garrison claims nothing.** No belief, no number: the candidate keeps the
  middle rank, which is where every candidate sits today.
* **It never widens the target set.** A bordering objective counts only if it is one we
  may lawfully march on -- an independent holder, or a nation we are already at war with,
  the PR #1523 rule, read through the same `at_war_with` political gate.

## The roles, and the three that are NOT here

| role | signal | in v12-round24 |
|---|---|---|
| `siege_train` | the objective is a fort AND the stack does real siege work | g000 province 77, g002 province 34 |
| `main_attack` | soldiers >= the believed garrison | 25 of the 37 stagings with a known garrison |
| `raid` | soldiers < the believed garrison -- it must build up first | the 12 above |
| `unassessed` | the garrison was never seen | 35 of the 72 |

`thug`, `counter_thug` and `super_combatant` are deliberately NOT here. The corpus defines
all three, so the definitions are not the problem -- the rosters are.

**What the corpus says** (`documents/doctrine/military/thugs.md`, synthesised 2026-09-04
from 30 retrieved passages, and the two investment papers that cite it):

* A **thug** is "a commander equipped with specialized gear and buffs designed to take
  enemy provinces or kill armies alone" [E1][E10], and it splits in two: "army thugs,
  which operate as part of a larger army to kill specific threats, and solo thugs, which
  take provinces on their own" [E10][E29]. The distinguishing investment is gems and
  items -- "you must invest in magical gems and equipment to improve their survivability
  and deadliness" [E24][E29] -- plus mobility gear so it can act away from the army [E18].
* A **counter-thug** in this lab's own papers is the ARMY thug, the specific-threat
  killer: `documents/magic-strategy-graph-audit-2026-09-10.md` prices a "Minimal army
  thug -- Black Lord plus Greatsword of Sharpness (C3E1) -- army support/counterthug
  mission where the weapon changes outcome", `documents/MAGIC-INVESTMENT-SELECTION.md`
  names "army support, counter-thug interception and army breaking" as the mission set,
  and `documents/summoned-army-plans-2026-09-10.md` lists "minimal Black Lord
  counterthug" as an Iron Angel comparison arm. So its intent is INTERCEPTION, not
  territory, and its composition is one strong chassis whose WEAPON decides the fight.
* A **super-combatant** is a tier above: it "often has the job of killing a full-fledged
  enemy army, including mage support, all by itself" [E1], versus the solo thug which
  ranges only "from facing native defense to fighting entire armies" [E10]. The corpus
  also records its own limit -- "it is much more difficult for super-combatants like
  titans to kill entire armies in the mid-game because mage support and enemy armies are
  sufficient to kill most of them" [E4].

**Why none of the three is built.** Measured on the same four games, both halves fail:

* *We never fielded one.* Every item forged across the four games is research or forging
  gear -- Owl Quill (322), Lightless Lantern (399), Earth Boots (295) -- except TWO combat
  items in one game: g002's single Sword of Sharpness (20) and Charcoal Shield (173), both
  on one Golem (iid 2403), two slots filled. That is the whole armoury of 485 forge rows.
  No commander ever marched alone either: `belief_attack_option` rows with `stack_n <= 2`
  number 52, 20, 16 and 49, and not one became a `solo summon` plan in 208 turns.
* *We never faced one.* Twelve times a province was observed held by one to three bodies.
  Every one of them is a scout, a priest or a plain line commander -- Milesian Scout
  (1789), Scout (426), Jotun Scout (786), Agarthan Scout (1448), Priest (240), Ceremonial
  Master (807), Jotun Herse (437), White Centaur (769), Satyr Commander (2118), Satyr
  (228/229). The best of them has 36 hp and protection 6 and carries nothing forged.
  There has never been an enemy thug on the board to counter.

So a `counter_thug` classifier would have nothing to detect and a `super_combatant` one
would have nothing to label. The staging path also refuses any detachment under
`policy.min_troops` (5), so a lone commander is not a staging candidate in the first
place, and where a lone strong body IS handled is one layer up, at ATTACK pricing --
`military.solo_summon_options` reprices an equipped summon on its own stats beside the
province-wide march. Building the roles now would be classification nothing on either
roster could match. The trigger to revisit is the roster, not the taxonomy: a forged
combat kit of our own, or a one-body enemy garrison that is not a scout.
"""
from __future__ import annotations

import math

#: Ordinal preference, highest first. Not a probability and not gold -- a ranking key.
RANK_FIT = 2         #: this force can finish this objective on its own
RANK_UNASSESSED = 1  #: no garrison belief; no claim either way (today's behaviour for all)
RANK_BUILD_UP = 0    #: under-strength: stage anyway, but a force that can finish outranks it

#: A fort objective needs a stack that can actually work at the walls. `siege_strength`
#: prices work as strength-squared per body, so one ordinary soldier is ~100-225 and this
#: floor is several real bodies rather than a lone escort. Read against the fort stagings
#: in v12-round24 (g000 province 77, g002 province 34), staged with 15 to 100 soldiers.
MIN_SIEGE_WORK = 1000.0


def objective_need(store, obs, provinces: dict, target: int, cache: dict | None = None) -> dict:
    """`{soldiers, has_fort, basis}` -- what we BELIEVE stands on `target`, or None soldiers.

    Two witnesses, both already owned by other modules and neither invented here:

    * `belief_indep.est_total` -- despite the name this tracker carries the VISIBLE
      garrison of any province, a nation's included (v12-round24 g002 turn 51 holds a row
      for province 38, `owner_est` 52, `est_total` 30.0 from `visible_n` 24). A row marked
      stale is no belief.
    * `military.revealed_enemy_force` -- a real head-count from a fought battle, the only
      honest number for a province we cannot see into.

    Neither present returns `soldiers=None`, which ranks `unassessed` and claims nothing.
    """
    if cache is not None and target in cache:
        return cache[target]
    has_fort = bool((provinces.get(target) or {}).get("has_fort"))
    soldiers, basis = None, "no garrison belief for this province"
    if store is not None:
        row = next((r for r in store.read("belief_indep", turn=obs.turn)
                    if r.get("province") == target and not r.get("stale")), None)
        est = None if row is None else row.get("est_total")
        if isinstance(est, (int, float)) and not isinstance(est, bool) and math.isfinite(est) and est >= 0:
            soldiers, basis = float(est), f"belief_indep est_total {float(est):.1f}"
        else:
            from dominions.agent.lanes.military import revealed_enemy_force

            revealed = revealed_enemy_force(store, target)
            if revealed is not None:
                soldiers = float(revealed)
                basis = f"belief_national_garrison head-count {revealed} from a fought battle"
    need = {"soldiers": soldiers, "has_fort": has_fort, "basis": basis}
    if cache is not None:
        cache[target] = need
    return need


def siege_work(donor, gamedata_db) -> float | None:
    """The stack's own manual-scale siege work, or None when the rules cannot price it."""
    if not gamedata_db:
        return None
    from dominions.agent.siege_assessment import force_work

    work = force_work([u for u in donor if not u.get("is_mount")], gamedata_db)
    return work if isinstance(work, (int, float)) and math.isfinite(work) else None


def suitability(donor, soldiers: int, need: dict, gamedata_db) -> tuple[str, int, str]:
    """`(role, rank, why)` for one staging candidate. Ranking only -- no gate is consulted."""
    believed = need.get("soldiers")
    if need.get("has_fort"):
        work = siege_work(donor, gamedata_db)
        if work is not None and work >= MIN_SIEGE_WORK:
            return ("siege_train", RANK_FIT,
                    f"a fort objective and this stack does {work:.0f} units of siege work "
                    f"(>= {MIN_SIEGE_WORK:.0f}): the kind of force that reduces a wall")
        if work is not None:
            return ("raid", RANK_BUILD_UP,
                    f"a fort objective but this stack does only {work:.0f} units of siege "
                    f"work (< {MIN_SIEGE_WORK:.0f}); it stages to build up, not to besiege")
    if believed is None:
        return ("unassessed", RANK_UNASSESSED, need.get("basis", "no garrison belief"))
    if soldiers >= believed:
        return ("main_attack", RANK_FIT,
                f"{soldiers} soldiers against a believed {believed:.1f}: strong enough to "
                "finish this objective without waiting for a second force")
    return ("raid", RANK_BUILD_UP,
            f"{soldiers} soldiers against a believed {believed:.1f}: under-strength, so it "
            "stages to build up on the spot and reprices next turn")


def lawful_objectives(obs, ctx, store, provinces: dict, own: set, source: int) -> list[int]:
    """Provinces next door to `source` we may lawfully march on. Never widens the target set.

    The PR #1523 rule, unchanged and read through the same gate the attack path uses: an
    independent holder (the engine's 0 and its "Special Monsters" 4), or a nation
    `military.at_war_with` says we are already fighting. A neutral is never one.
    """
    from dominions.agent.lanes.military import at_war_with
    from dominions.agent.tactics.probe_attack import INDEPENDENT_OWNERS

    out = []
    for neighbour in (provinces.get(source) or {}).get("neighbours", []):
        owner = (provinces.get(neighbour) or {}).get("owner")
        if neighbour in own or owner is None or owner == obs.nation_id:
            continue
        if owner in INDEPENDENT_OWNERS or at_war_with(store, ctx, owner, obs.nation_id):
            out.append(neighbour)
    return out


def already_in_position(obs, ctx, store, provinces: dict, own: set, source: int, donor,
                        soldiers: int, rank: int, gamedata_db, cache: dict | None = None):
    """`(province, role, why)` when this stack should STAY, or None when it may march.

    It stays when the ground it stands on already borders a lawful objective it suits at
    least as well as the one it is being sent to. That is the whole of the "positioned
    close to the target until it builds up" rule: no gate is consulted, no odds are
    claimed, and a stack that fits the DESTINATION better than anything on its own
    doorstep is free to go.

    A doorstep objective we have NEVER SEEN (`RANK_UNASSESSED`) never holds the stack. No
    belief is not a reason to stand still, and an unseen province on one side is no
    evidence against marching at an unseen province on the other -- so where neither end
    is believed, today's behaviour is unchanged.
    """
    for neighbour in lawful_objectives(obs, ctx, store, provinces, own, source):
        need = objective_need(store, obs, provinces, neighbour, cache)
        role, here, why = suitability(donor, soldiers, need, gamedata_db)
        if here != RANK_UNASSESSED and here >= rank:
            return neighbour, role, why
    return None
