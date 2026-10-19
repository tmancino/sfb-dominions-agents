#!/usr/bin/env python3
"""`ExpansionDecider`: the military lane's first real decider. It CHOOSES among the
attack options the staff priced this turn (`belief_attack_option`, `AttackOdds`).
It reprices the selected commanders and observed assigned troops before selection.

Two gates before an option can be chosen, in this order:
1. **Politics.** A province a nation holds is never attacked unless we are at war, or
   going to war, with that nation: a `belief_relation` row (the PoliticalTracker, when
   present) of kind `war`, or THIS turn's diplomacy lane declaring it (`stance`
   `war:<nation_id>` or `features["war"]` listing the nation). No political belief means
   no permission -- the gate fails closed. An independent province needs no permission.
2. **Expected value.** `ev = p_win x value_gold(target) - exp_loss_gold`, from the
   `AttackOdds` row and the `ProvinceValue` row (`belief_province_value`, the target's
   gems, fort, win contribution). An option needs `p_win` (a NULL is "no belief", never
   "safe"), `p_win >= p_floor`, and `ev >= ev_floor`; options are ranked by `ev`. Without
   a value row the target is worth its floor value only; without a loss estimate the
   loss is taken as the whole stack's gold times (1 - p_win) -- stated, pessimistic.
   `p_floor` is never below `CONQUEST_PRIORITY_PWIN` (0.80): once the contents are known
   well enough to price the fight, an attack launches only at 80% or better.
3. **Force size.** A march needs soldiers the odds model cannot count for it. An INDEPENDENT
   target needs `INDEPENDENT_MIN_TROOPS` (15) of them -- measured, see the constant; every
   other target keeps the general `MIN_TROOPS`. The combat-package and exact-recipe
   exemptions are unchanged, because a head count does not describe those forces.

Two SOFT inputs -- never gates: among targets that already passed both gates, (a) a
province held by a nation whose OWN dominion is collapsing is worth a little more
(`rival_collapse_weight`), and (b) a THRONE province we do not hold is worth a little more
when the priced force carries a high-value summoned combatant -- a Troll King, a Golem, an
Iron Angel (`summon_throne_weight`, user direction 2026-09-16). Each moves the ranking
only; neither can open the political gate nor lower the 0.80 odds floor.

One ORDERING override, also never a gate: the strategy lane's own goal provinces
(`ctx.features["trajectory"]["goal_provinces"]`) rank ahead of every other target that
passed the same gates (`prioritize_trajectory_goals`). Without it this lane ranked on gold
alone and the general's committed objective -- a throne, which is the actual win condition
and which `belief_province_value` does not price -- never reached execution.

Every commander in the chosen stack receives the same move, so the whole army goes.
Ranked alternatives: the top is what fast mode submits; the next-best targets and
"hold" are offered for deliberate mode.
"""
from __future__ import annotations

import json
import math
import sqlite3

from dominions.agent.battle_environment import attach
from dominions.agent.decider import DeterministicDecider
from dominions.agent.types import (
    Alternative,
    Lane,
    LaneResult,
    Observation,
    ProposedOrder,
    Reason,
    TurnContext,
)

#: THE ATTACK FLOOR. Once the province's contents are known well enough to price odds at
#: all, no attack launches below this probability -- user ruling 2026-09-16. Measured
#: (v12-round4, two live games): the lane's own 0.65 general floor let 20 of the 31 priced
#: marches go at 0.65-0.79, including seven separate attacks on province 27 in one game
#: (turns 5, 8, 19, 24, 25, 46 at p_win 0.78, 0.73, 0.74, 0.76, 0.71, 0.77) that never took
#: it. This floor is enforced, not advisory: a dot that configures a lower `threshold` is
#: raised to it (see `ExpansionDecider.__init__`), so every consumer of `policy.threshold`
#: -- breakout, concentration, siege assault, deployment assessment -- gates on 0.80 too.
CONQUEST_PRIORITY_PWIN = 0.80
DEFAULT_THRESHOLD = CONQUEST_PRIORITY_PWIN
MIN_TROOPS = 5
#: THE INDEPENDENT-TARGET TROOP FLOOR. The odds floor above gates on a PROBABILITY; it does
#: not see how many bodies carry the march, and the independent outcome model gives a
#: ten-soldier force and a fifty-soldier force against the same garrison the same 0.82-0.85.
#: Measured over the 24 games of v12-round24..29 (every march the lane CHOSE against an
#: independent province, linked to the battle it produced the following turn -- 292 marches):
#:
#:   planned force  < 15 soldiers:   3 wins of  12  (25%), 42% of the force killed
#:   planned force >= 15 soldiers: 199 wins of 280  (71%), 25% of the force killed
#:   Fisher exact, two-sided: p = 0.0017
#:
#: The failures are not spread thin: r27/g001 marched 9, then 6, then 13 soldiers on
#: province 68 on turns 3, 5 and 8 and lost all three while its province count sat at 2 for
#: seven turns; r28/g003 marched 10-14 soldiers on province 67 on ten separate turns. This
#: is the same repeat-until-wiped pattern the 0.80 odds floor was raised to stop, on the
#: axis that floor cannot see. A wiped stack is also the slowest thing that can happen to
#: expansion: the troops must be bought and walked back before ANY province is taken.
#: INDEPENDENT TARGETS ONLY. A national target is a different fight and no comparable
#: measurement exists for it, so nothing there changes. The combat-package and exact-recipe
#: exemptions are untouched: a Golem or a validated `expansion_recipe` subset is a force
#: whose size a head count does not describe.
INDEPENDENT_MIN_TROOPS = 15
#: A stated floor on troops / believed garrison. Measured 2026-09-03: the outcome model
#: (trained on the in-game AI's OWN attacks, which it picks well) gave 0.84-0.88 for a
#: 12-24 troop starting army against 35-60 defenders, and three such marches were wiped
#: out to the last man. The model carries the AI's target selection, not the fight; until
#: an odds model from random matchups exists, no attack goes below this ratio.
MIN_RATIO = 1.2

#: The rival-collapse window, in turns. Same horizon the church lane uses for OUR OWN
#: collapse alarm (`agent/lanes/church.py: DOMINION_DEATH_HORIZON`), and for the same
#: measured reason: in the two training games that died of dominion (v12-round8/g000,
#: v12-round7/g001) the tracker's `linear_turns_to_zero` first crossed 25 about 20 and 15
#: turns before the nation was eliminated and never rose back above it. `belief_dominion_-
#: projection` computes that same number for EVERY nation it can see, under role
#: `offensive_assessment` -- measured, e.g. v12-round8/g003 turn 25 carries nation 69 at
#: 33.1 and v12-round8/g001 turn 63 carries nation 79 at 16.9.
RIVAL_COLLAPSE_HORIZON = 25.0
#: How much a target is re-weighted at the worst end of that window. DECLARED, not
#: measured: the projection is a linear extrapolation the tracker itself stamps
#: `confidence 0.0, "uncalibrated, not a probability or causal effect"`, so it is allowed
#: to break a near-tie between two already-legal targets and nothing more. At most +25% of
#: the target's gold value, taper to +0% at the horizon.
RIVAL_COLLAPSE_MAX_BONUS = 0.25


def rival_collapse_weight(turns_to_zero: float | None) -> float:
    """A multiplier on a target's gold value for its owner's own dominion collapse.

    1.0 (no change) when there is no projection, when the number is not a usable
    positive finite value, or when the projected collapse is further off than
    `RIVAL_COLLAPSE_HORIZON`. Inside the window it rises linearly to
    `1 + RIVAL_COLLAPSE_MAX_BONUS` as the projected collapse approaches this turn.
    A soft preference, never a gate: it only ever RAISES a value, so it cannot
    refuse an attack the odds and political gates allowed.
    """
    if turns_to_zero is None:
        return 1.0
    try:
        t = float(turns_to_zero)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(t) or t <= 0.0 or t >= RIVAL_COLLAPSE_HORIZON:
        return 1.0
    return 1.0 + RIVAL_COLLAPSE_MAX_BONUS * (1.0 - t / RIVAL_COLLAPSE_HORIZON)


def rival_collapse_turns(store, turn: int, us: int | None) -> dict[int, float]:
    """This turn's `offensive_assessment` projections: nation -> projected turns to zero.

    Only OTHER nations, only rows that actually carry a number. A nation with no row is
    absent from the mapping -- "no belief", never "healthy" and never "collapsing".
    """
    if store is None:
        return {}
    out: dict[int, float] = {}
    for row in store.read("belief_dominion_projection", turn=turn):
        if row.get("role") != "offensive_assessment" or row.get("nation") == us:
            continue
        t = row.get("linear_turns_to_zero")
        if t is None:
            continue
        out[int(row["nation"])] = float(t)
    return out


#: How much a THRONE province is re-weighted when the marching stack carries a high-value
#: summoned combatant (user direction 2026-09-16: "use the powerful summons to take the
#: throne provinces as a strategy preference if possible"). DECLARED, not measured, and the
#: same shape and size as `RIVAL_COLLAPSE_MAX_BONUS` above: at most +25% of the target's
#: gold value, applied ONLY to a target that has already cleared the political gate and the
#: 0.80 odds floor with the summon counted in the priced force. A throne is the victory
#: condition itself (`belief_throne`, decoded from the turn file since 2026-09-03), so a
#: near-tie between a throne and an ordinary province should go to the throne -- but the
#: odds still decide whether the march happens at all, which is what "if possible" means.
SUMMON_THRONE_BONUS = 0.25


def unheld_thrones(store, turn: int, us: int | None) -> dict[int, dict]:
    """This turn's throne board, minus the thrones we already hold: province -> row.

    `ThroneModel` writes one `belief_throne` row per throne VISIBLE on the map, with its
    level and its holder as seen or believed (-1 = never seen who holds it). A province
    with no row is not a throne as far as this agent knows -- "no belief", never "throne"."""
    if store is None:
        return {}
    return {int(r["province"]): r for r in store.read("belief_throne", turn=turn)
            if r.get("holder") != us}


def summon_throne_weight(commanders, summon_ids: set[int], throne: dict | None) -> float:
    """A multiplier on a throne target's gold value when a summoned combatant marches on it.

    1.0 (no change) unless the target is a throne we do not hold AND at least one of the
    commanders in the priced force is a high-value summoned combatant -- a Troll King, a
    Golem, an Iron Angel -- read from the two planning catalogs, never a hardcoded list
    (`agent/beliefs/summon_engagement.high_value_summons`). A soft preference, never a
    gate: it only ever RAISES a value, so it cannot authorise a march the odds and
    political gates refused, and it cannot make a throne an attack the model says we lose.
    """
    if throne is None or not summon_ids:
        return 1.0
    return (1.0 + SUMMON_THRONE_BONUS) if summon_ids.intersection(commanders or ()) else 1.0


def summon_combatant_ids(obs: Observation) -> set[int]:
    """Our own living commanders whose TYPE is a high-value summoned combatant."""
    from dominions.agent.beliefs.summon_engagement import high_value_summons

    types = set(high_value_summons())
    return {u["instance_id"] for u in obs.units
            if u.get("nation") == obs.nation_id and u.get("type_id") in types
            and u.get("is_commander") and not u.get("is_mount")}


#: How many turns a freshly-arrived summon may be held back from a march so the kit
#: already waiting for it in the treasury actually lands on it first. ONE, by user
#: direction (2026-09-19): "We could add value to having a summon wait until its forged
#: items are equipped, but should cap it at 1 turn to ensure they aren't wasted."
#:
#: The cap is ARITHMETIC ON A REAL TURN NUMBER, never a condition that could keep
#: re-evaluating true: a summon is eligible only while `turn - arrival < 1`, which is its
#: arrival turn and nothing after it. That is deliberate. `tests/dominions/
#: test_summons_that_never_fight.py` is what happens when bodies stop marching, and a hold
#: that can renew itself is that bug wearing a feature's name.
SUMMON_EQUIP_HOLD_TURNS = 1


def summon_arrival_turn(store, obs: Observation, iid: int, type_id) -> int | None:
    """The turn a summoned commander first appeared, from the belief store.

    `belief_mage` carries one row per commander instance per turn, so its earliest row for
    an instance IS that body's arrival (verified in `v12-round34` g002: the Golem 3103's
    first row is turn 50, the turn `belief_army_composition` first counts it). A summon
    with no magic path at all leaves no `belief_mage` row -- the Iron Angel's
    `magicboostALL` is -10 -- so the per-TYPE summoned census is the fallback, and it was
    exact for the Angel in that same game (type 1975, first turn 71). The type census can
    only ever read EARLIER than a second instance of the same type really arrived, which
    makes the hold fire less often, never longer.
    """
    if store is None:
        return None
    turns = [int(row["turn"]) for row in store.read("belief_mage", instance_id=int(iid))]
    if not turns and type_id is not None:
        turns = [int(row["turn"]) for row in store.read(
            "belief_army_composition", nation=obs.nation_id,
            unit_type=int(type_id), source="summoned")]
    return min(turns) if turns else None


def summon_equip_hold(obs: Observation, ctx: TurnContext, store,
                      cmds: list[int], summon_ids: set[int]) -> set[int]:
    """Summons in this march that should wait ONE turn for the kit that is already theirs.

    THE MEASUREMENT. Across the fourteen finished `v12-round31..34` games, seven summoned
    commanders were both equipped and marched, and six of them marched at least one turn
    AFTER their first item landed -- the hold has nothing to say about those. The seventh,
    the Golem 3103 of `v12-round34` g002, arrived on turn 50 and was marched by THIS lane
    on turn 51 with nothing on it; its Sword of Sharpness and Charcoal Shield were not
    forged until turn 56. A one-turn hold would not have saved that Golem, because on turn
    51 no piece of its kit existed anywhere -- that gap is what `summon_armament` (#1548)
    closes by forging the kit BEFORE the body arrives.

    What is left for a hold is the case #1548 creates: the kit is in the treasury when the
    chassis lands, so `portfolio` equips it that same turn -- and seven of the twenty-four
    summoned commanders in those games were marched on the very turn they arrived, which
    is one turn too early to be wearing anything. Those are the marches this defers.

    It reuses `combat_package_pipeline.equipping_commanders`, which is `portfolio`'s own
    equip test, rather than tracking gear here. A summon whose kit is NOT ready is never
    held, so "wait for gear that never comes" cannot happen.
    """
    db = ctx.features.get("gamedata_db")
    candidates = set(summon_ids).intersection(cmds)
    if db is None or not candidates:
        return set()
    from dominions.agent.combat_package_pipeline import equipping_commanders, ready_commanders

    candidates -= ready_commanders(obs)
    if not candidates:
        return set()
    candidates &= equipping_commanders(obs, gamedata_db=db)
    types = {u["instance_id"]: u.get("type_id") for u in obs.units or []}
    held = set()
    for iid in sorted(candidates):
        arrival = summon_arrival_turn(store, obs, iid, types.get(iid))
        # NO ARRIVAL ON RECORD MEANS NO HOLD. The cap has to count real turns; without one
        # the summon marches, which is the failure this codebase can afford.
        if arrival is None or obs.turn - arrival >= SUMMON_EQUIP_HOLD_TURNS:
            continue
        held.add(iid)
    return held


#: How many solo summon marches one province option may spawn. A bound on SEARCH, not a
#: policy: each one costs a full `price_candidate` deployment pass, and a fort can hold
#: seven Troll Kings at once (v12-round8/g003). Same shape as `mage_support_limit`.
SOLO_SUMMON_LIMIT = 3


def solo_summon_options(obs: Observation, ctx: TurnContext, options: list[dict]) -> list[dict]:
    """Offer each equipped high-value summon its OWN march beside the province-wide one.

    THE GEMS BOUGHT A GOLEM AND THE GOLEM NEVER FOUGHT. `belief_attack_option` carries one
    row per (from_province, to_province) and prices the WHOLE departing province together
    (`agent/beliefs/attack_odds.py:523-645`), so a single powerful summoned body has no
    force shape of its own: it is folded into whatever the rest of the garrison does, or
    into nothing at all when the whole-stack row is refused. Measured read-only on the live
    games of 2026-09-18 (`v12-round21`, coordinate `dominions_ulm_ma.199`): 76% of all
    attack-option rows in both games carry no odds, and the three largest refusal classes
    -- `underwater entry unproven` (284 + 183 rows), `model does not cover current injuries`
    (313 + 330) and `unsupported combat composition vocabulary` (121 + 98) -- are all
    WHOLE-STACK properties that one unit of the stack imposes on every other.

    g001 is the exact case. The only option out of province 42, where the summoned Golem
    stood with the pretender and some twenty Master Smiths, was `42 -> 39` with 30
    commanders in one row, refused `underwater entry unproven for unit types [...]` on
    every turn from 50 to 56 -- province 39 is sea (`#terrain 39 1540`, bit 4). The Golem
    (BaseU 471) is `pooramphibian`, so it is in `movement.load_traits`' water set and could
    have walked in ALONE. It stood still for seven turns instead.

    So this offers the smaller force the row cannot express, and nothing else. The option is
    a copy of the real one with `stack_cmds` cut to the single summon and
    `force_current_pricing` set, so `deployment_planning.price_candidate` re-runs the WHOLE
    chain on that one body -- the terrain and border refusal, `AttackOdds.p_win_indep` or
    the national model, the expected loss -- exactly as it does for `expansion_forces.
    detachments`. No gate is relaxed and no combat model is added; the province-wide row is
    untouched and still priced first. Only a summon already wearing its complete catalogue
    kit (`combat_package_pipeline.ready_commanders`) is offered, because the lane's own
    troop floor (`min_troops`) and leadership floor exempt exactly that chassis and would
    otherwise drop the option again as "stack too small".
    """
    if ctx.features.get("gamedata_db") is None or ctx.features.get("led_squads") is None:
        return []
    from dominions.agent.combat_package_pipeline import ready_commanders

    solo = summon_combatant_ids(obs) & ready_commanders(obs)
    if not solo:
        return []
    extra: list[dict] = []
    for option in options:
        if option.get("expansion_recipe") or option.get("solo_summon"):
            continue
        cmds = json.loads(option["stack_cmds"])
        if len(cmds) < 2:
            continue  # the province already marches this one body alone
        for cid in sorted(c for c in cmds if c in solo)[:SOLO_SUMMON_LIMIT]:
            extra.append(dict(
                option, stack_cmds=json.dumps([cid]), solo_summon=cid,
                force_current_pricing=True,
                basis="solo summoned combatant: repriced alone on its own movement traits "
                      "and combat stats, not on the province-wide stack"))
    return extra


def trajectory_goals(ctx: TurnContext, turn: int) -> set[int]:
    """THIS turn's strategy goal provinces, from `ctx.features["trajectory"]`.

    The strategy lane (`agent/lanes/strategy.py`) holds ONE trajectory toward one of the
    ways to win and publishes `goal_provinces` for the later lanes. A stale row -- one
    written for another turn -- is no belief about this turn's board and is ignored.
    """
    row = ctx.features.get("trajectory") or {}
    if row.get("turn") != turn:
        return set()
    return {int(p) for p in (row.get("goal_provinces") or ()) if type(p) is int}


def prioritize_trajectory_goals(scored, goals: set[int]):
    """Rank the strategy lane's own goal provinces ahead of richer ordinary targets.

    THE MISSING WIRE. Before this, `ctx.features["trajectory"]` reached this lane for one
    purpose only -- standing an independent attack down under a `defend:` route -- and the
    attack ranking was gold expected value alone. A throne province is worth an ASCENSION
    POINT, which is the actual win condition and which `belief_province_value` does not
    price at all, so the province the general committed to never outranked whichever
    ordinary province happened to be richest, and the trajectory never reached execution.
    Measured live (v12-round17/g000, MA Ulm, coordinate dominions_ulm_ma.191): route
    `ascend` held from turn 37 to turn 87 with 28 provinces -- the largest empire on the
    map -- and ZERO move orders were ever issued toward any throne, while two rivals each
    banked a throne point.

    This is an ORDERING override in the spirit of `church.prioritize_fort_temples`, never a
    gate: every option here has already passed, or will still face, the political gate, the
    0.80 odds floor, force preservation and the expected-value floor. A goal province only
    gets first claim on its source stack (`taken_from`), so the general's own objective
    stops losing the stack to a side target. Returns a new list; the input is not mutated.
    """
    if not goals:
        return list(scored)
    return sorted(scored, key=lambda row: (row[3]["to_province"] not in goals, -row[0]))


def revealed_enemy_force(store, province: int) -> int | None:
    """How many enemy units a fought battle last revealed standing on `province`.

    `belief_national_garrison` is the only enemy head-count in the belief store
    that is a COUNT rather than a model estimate -- `belief_attack_option.stack_n`
    is our own marching stack, and `target_est` is NULL against a nation once the
    national model abstains. Returns None when no battle has ever revealed this
    province: "no belief", which stands the death-stack scripts down.
    """
    if store is None:
        return None
    row = store.latest("belief_national_garrison", province=province)
    if row is None:
        return None
    try:
        # `.get`, not `[...]`: a row without the column is "no belief", the same answer a
        # malformed one already gave. Indexing it raised KeyError instead, which crashed
        # the caller rather than standing it down.
        composition = json.loads(row.get("composition"))
    except (TypeError, ValueError):
        return None
    if not isinstance(composition, dict):
        return None
    counts = [v for v in composition.values() if type(v) is int and v >= 0]
    if len(counts) != len(composition):
        return None
    return sum(counts)


def revealed_enemy_composition(store, province: int) -> dict | None:
    """The enemy unit TYPES a fought battle last revealed on `province`.

    The same `belief_national_garrison` row `revealed_enemy_force` counts, kept
    whole instead of summed, so `combat_magic_plans.repertoire_rounds` can tell
    a spell that works against THIS enemy from one it is immune to. It gates
    nothing: `None` is no belief and leaves every composition term neutral.
    """
    if store is None:
        return None
    row = store.latest("belief_national_garrison", province=province)
    if row is None:
        return None
    try:
        composition = json.loads(row.get("composition"))
    except (TypeError, ValueError):
        return None
    if not isinstance(composition, dict):
        return None
    counts = {k: v for k, v in composition.items() if type(v) is int and v >= 0}
    return counts or None


#: TOTAL MAGIC PATH LEVELS that put a caster beyond replacement. MEASURED across the
#: finished V12 round 1-9 games (27 games, 146,021 `belief_mage` rows): every Master
#: Smith this nation ever recruited read 3, or 4 with a self-forged booster on. Nothing
#: we can buy reached 5. The bodies that did are the pretender (12-13), a captured High
#: Magus or Adept of the Iron Order (5) and a Couatl (6) -- one-of-a-kind casters whose
#: loss no recruitment queue undoes.
KEY_CASTER_PATHS = 5


def pretender_chassis_types(gamedata_db) -> frozenset[int]:
    """Every unit type that is a PRETENDER CHASSIS, from the game-data oracle.

    A pretender chassis is the only kind of unit that carries both a `pathcost` (what a
    path level costs this god at design time) and a `startdom` (the dominion it brings).
    Measured on the pulled `gamedata.sqlite3`: 284 types carry both, and NOT ONE of them
    appears on any nation's fort troop or leader menu, so the test never mistakes a
    recruit for a god. `pretender_types_by_nation` is NOT the oracle here -- it lists only
    176 of them, and our own god (Deives of the Sun, type 3086) is not among its rows.
    """
    import sqlite3
    from pathlib import Path

    con = sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return frozenset(
            int(i) for i, pathcost, startdom in
            con.execute("SELECT id, pathcost, startdom FROM BaseU")
            if str(pathcost or "").strip() and str(startdom or "").strip()
            and str(i or "").strip().isdigit())
    finally:
        con.close()


def key_combat_assets(obs: Observation, commanders, mages, *, chassis=()) -> tuple[str, ...]:
    """The irreplaceable bodies of ours marching in this force, as evidence tags.

    User ruling 2026-09-16: a battle our expensive summons, our god or our powerful
    combat mages are actually in is a battle worth gems. Three kinds, each read from
    evidence the harness already holds, never from a name or a hardcoded id:

    | tag | evidence |
    |---|---|
    | `summon:<iid>` | the type is a high-value summoned COMMANDER in the two planning catalogs (`agent/beliefs/summon_engagement.high_value_summons`): Troll King, Golem, Iron Angel today |
    | `god:<iid>` | the type is in `chassis`, the game-data pretender-chassis oracle (`pretender_chassis_types`), read once a turn by the decider so an unreadable oracle is reported once rather than guessed at per option |
    | `caster:<iid>` | `belief_mage.total_paths` >= `KEY_CASTER_PATHS`, above anything this nation can recruit |

    Returns an empty tuple when nothing of ours in this force is irreplaceable -- "no
    key asset", which stands the key-asset scripts down, never "spend anyway".
    """
    from dominions.agent.beliefs.summon_engagement import high_value_summons

    ids = {int(c) for c in (commanders or ())}
    if not ids:
        return ()
    types = {u["instance_id"]: u.get("type_id") for u in obs.units
             if u.get("nation") == obs.nation_id and u.get("instance_id") in ids}
    summons = set(high_value_summons())
    chassis = set(chassis or ())
    tags = set()
    for iid, type_id in types.items():
        if type_id in summons:
            tags.add(f"summon:{iid}")
        if type_id in chassis:
            tags.add(f"god:{iid}")
    for mage in mages or ():
        if mage.get("instance_id") in ids and (mage.get("total_paths") or 0) >= KEY_CASTER_PATHS:
            tags.add(f"caster:{mage['instance_id']}")
    return tuple(sorted(tags))


def battle_severity(option, own_army: int | None) -> float | None:
    """How much of everything we own is in this battle, times how badly it may go.

    `engaged share x (1 - p_win)`: the share of our WHOLE standing army (the count of
    our own soldiers, `belief_army_composition` role `troop`) that marches in this one
    option, weighted by the odds the lane already priced. User ruling 2026-09-16: "the
    bigger the battle and the lower the odds, the more we need to include battle magic
    and stronger gem spells." A battle holding most of our army is existential whatever
    its absolute size, and bad odds are a reason for MORE magic, not less.

    None when either term is missing -- no army belief, or an unpriced option. That
    stands the severity trigger down; it never reads as "not severe".
    """
    p_win = option.get("p_win")
    stack = option.get("stack_n")
    if (own_army is None or own_army <= 0 or type(stack) is not int or stack < 0
            or p_win is None):
        return None
    return min(1.0, stack / own_army) * (1.0 - min(1.0, max(0.0, float(p_win))))


def own_standing_army(store, turn: int) -> int | None:
    """Our whole soldier count this turn, from `belief_army_composition` (role `troop`).

    None when the tracker wrote no row for this turn: the denominator of the severity
    fraction is missing, so no severity is claimed."""
    if store is None:
        return None
    rows = [r for r in store.read("belief_army_composition", turn=turn)
            if r.get("role") == "troop" and type(r.get("count")) is int]
    if not rows:
        return None
    return sum(r["count"] for r in rows)


def at_war_with(store, ctx: TurnContext, nation: int, us: int | None) -> bool:
    """The political gate: a standing `war` relation with `nation`, or this turn's
    diplomacy lane saying so. Absent both, False."""
    if str(nation) in ctx.remember(Lane.DIPLOMACY).get('eliminated_nations', {}):
        return False
    if store is not None and us is not None:
        for a, b in ((us, nation), (nation, us)):
            row = store.latest("belief_relation", nation_a=a, nation_b=b)
            if row and row.get("kind") == "war":
                return True
    dip = ctx.lane_results.get(Lane.DIPLOMACY)
    if dip is not None:
        if dip.stance == f"war:{nation}":
            return True
        top = dip.proposal.top if dip.proposal else None
        if top and nation in (top.features.get("war") or ()):
            return True
    return False


class ExpansionDecider(DeterministicDecider):
    needs = ("unit.own", "province.owner")
    lane = Lane.MILITARY
    name = "expansion_v1"
    version = 1

    def __init__(self, threshold: float = DEFAULT_THRESHOLD, min_troops: int = MIN_TROOPS,
                 ev_floor: float = 0.0, floor_value: float | None = None, min_ratio: float = MIN_RATIO,
                 independent_min_troops: int = INDEPENDENT_MIN_TROOPS,
                 duels_per_turn: int = 0, max_loss_fraction: float = 0.2,
                 mage_support_limit: int = 3, mage_support_research_gold: float = 8.0,
                 mage_support_absent_turns: int = 3, mage_support_package_limit: int = 2,
                 mage_support_script_limit: int = 5):
        if not 0 <= max_loss_fraction <= 1:
            raise ValueError("max_loss_fraction must be in [0, 1]")
        import math

        if type(mage_support_limit) is not int or mage_support_limit < 0:
            raise ValueError("mage_support_limit must be a nonnegative integer")
        if type(mage_support_absent_turns) is not int or mage_support_absent_turns < 1:
            raise ValueError("mage_support_absent_turns must be a positive integer")
        if type(mage_support_package_limit) is not int or mage_support_package_limit < 0:
            raise ValueError("mage_support_package_limit must be a nonnegative integer")
        if type(mage_support_script_limit) is not int or mage_support_script_limit < 0:
            raise ValueError("mage_support_script_limit must be a nonnegative integer")
        if not math.isfinite(mage_support_research_gold) or mage_support_research_gold < 0:
            raise ValueError("mage_support_research_gold must be finite and nonnegative")
        self.mage_support_limit = mage_support_limit
        self.mage_support_research_gold = float(mage_support_research_gold)
        self.mage_support_absent_turns = mage_support_absent_turns
        self.mage_support_package_limit = mage_support_package_limit
        self.mage_support_script_limit = mage_support_script_limit
        self.max_loss_fraction = float(max_loss_fraction)
        self.duels_per_turn = int(duels_per_turn)   # LEVER: engine-run duels for the top options (arena/duel.py)
        # p_floor. A dot gene may raise this floor, never lower it: CONQUEST_PRIORITY_PWIN is
        # the attack floor the user set, and a silently lower configured value is what let
        # 0.65-0.79 marches through. The configured value stays visible in the turn trace.
        self.configured_threshold = float(threshold)
        self.threshold = max(float(threshold), CONQUEST_PRIORITY_PWIN)
        self.min_troops = int(min_troops)
        self.ev_floor = float(ev_floor)
        # A province with no value belief is worth at least what the scoring contract says a
        # province is worth -- ONE ruler (agent/value.py GOLD_PER["provinces"]), not 200 here
        # and 500 there: 35 confident attacks were refused as "EV below the floor" against a
        # 200-gold province while the environment pays +1 per province (audit 2026-09-11, #3).
        from dominions.agent.value import GOLD_PER
        self.floor_value = float(GOLD_PER["provinces"] if floor_value is None else floor_value)
        self.min_ratio = float(min_ratio)       # troops / believed garrison must clear this, whatever the model says
        # An independent-target floor a dot gene may RAISE, never lower: the measurement
        # behind INDEPENDENT_MIN_TROOPS is what makes the number a floor at all.
        self.configured_independent_min_troops = int(independent_min_troops)
        self.independent_min_troops = max(int(independent_min_troops), INDEPENDENT_MIN_TROOPS)

    def troop_floor(self, option) -> int:
        """The minimum soldier count this target demands.

        An independent province is measured (`INDEPENDENT_MIN_TROOPS`); everything else
        keeps the lane's general `min_troops`. The floor is the larger of the two, so a
        raised `min_troops` still applies to independents.
        """
        if option.get("owner_est") == 0:
            return max(self.min_troops, self.independent_min_troops)
        return self.min_troops

    def preservation_refusal(self, option, target_value=None):
        """A valuable target cannot purchase permission to destroy the army."""
        losses = option.get("exp_loss_troops")
        troops = option.get("stack_n", 0)
        if option.get('combat_package_commanders') and troops < self.min_troops:
            # Troop-loss fractions cannot describe a commander-only force.
            # Keep the probability gate, including its inventory-aware reprice.
            if option.get('p_win', 0) < self.threshold:
                return 'combat package below conquest confidence'
            return None
        if losses is None or troops <= 0:
            return "casualty estimate unavailable"
        import math
        if not math.isfinite(float(losses)) or losses < 0:
            return "invalid casualty estimate"
        if losses / troops > self.max_loss_fraction:
            loss_gold = option.get("exp_loss_gold")
            capital = option.get("stack_gold")
            economic_exception = (
                target_value is not None and loss_gold is not None and capital is not None
                and all(math.isfinite(float(v)) for v in (target_value, loss_gold, capital))
                and capital > 0 and loss_gold >= 0 and losses / troops <= 0.5
                and option.get("p_win", 0) >= self.threshold
                and option["p_win"] * target_value - loss_gold > capital
            )
            if not economic_exception:
                return "expected casualty fraction exceeds limit"
        # The loss model currently counts non-commanders including mounts.
        # Retain that denominator for its casualty fraction, but mounts cannot
        # satisfy a soldier floor. Subtracting aggregate losses from soldiers
        # is a conservative bound until separate casualty estimates exist.
        soldiers = option.get("stack_soldiers", troops)
        if soldiers - losses < self.min_troops:
            return "expected surviving force below minimum"
        return None

    @staticmethod
    def _home_threat_reason(ctx, province, current_turn):
        """Return a blocking reason for a threatened source, if coverage is unsafe.

        A threat event alone is deliberately insufficient to prove that an attack
        must stop forever, but it is also not evidence that the home province is
        safe.  Only a current, explicitly computed reserve/defender assignment can
        release the stack.  This keeps the uncertainty visible until the defense
        lane supplies such an assignment.
        """
        threats = set(ctx.features.get("threats") or ())
        if province not in threats:
            return None
        sources = (
            ctx.features.get("defensive_coverage"),
            ctx.features.get("reserve_assignments"),
            ctx.features.get("defender_estimates"),
        )
        row = None
        for source in sources:
            if isinstance(source, dict):
                row = source.get(province, source.get(str(province)))
            elif isinstance(source, (list, tuple)):
                row = next((item for item in source
                            if isinstance(item, dict)
                            and item.get("province", item.get("province_id")) == province), None)
            if row is not None:
                break
        if not isinstance(row, dict):
            return "current home-defense assignment unavailable; preserving threat uncertainty"
        turn = row.get("turn", row.get("observation_turn"))
        if turn is None:
            return "home-defense assignment has no current-turn provenance"
        if turn != current_turn:
            return "home-defense assignment is stale for the current turn"
        safe = row.get("safe", row.get("covered"))
        if safe is True:
            return None
        if safe is False:
            return "current home-defense assignment marks the source unsafe"
        return "home-defense evidence is not an explicit safe/covered assignment"

    @staticmethod
    def conquest_priority(option):
        """Retain a legal attack whose current estimated odds meet the 0.80 floor."""
        probability = option.get("p_win")
        return (isinstance(probability, (int, float))
                and math.isfinite(float(probability))
                and float(probability) >= CONQUEST_PRIORITY_PWIN)

    @staticmethod
    def expected_value(o: dict, value: dict | None, floor_value: float,
                       weight: float = 1.0) -> tuple[float, float, float]:
        """Territorial base plus observed economic/strategic value, less losses.

        The legacy floor_value parameter is the intrinsic territorial benefit.
        Unknown income never removes it; probability and loss gates still apply.

        `weight` is the soft rival-collapse preference (`rival_collapse_weight`); it
        scales the target's value and nothing else, so the returned `ev` and `v` stay
        the same quantity the plan text and the trace already print.
        """
        v = floor_value + max(0.0, float(value["value_gold"])) if value else floor_value
        v *= float(weight)
        loss = o.get("exp_loss_gold")
        if loss is None:
            loss = float(o.get("stack_gold") or 0.0) * (1.0 - float(o["p_win"]))
        return float(o["p_win"]) * v - float(loss), v, float(loss)

    @staticmethod
    def investment_return(option, target_value, expected_loss):
        """Economic evidence, not a calibrated survival or holding model.

        Existing army capital is the denominator, not another purchase expense.
        Expected losses are charged once, including losses in winning battles.
        """
        gain = float(option["p_win"]) * float(target_value)
        net = gain - float(expected_loss)
        capital = float(option.get("stack_gold") or 0)
        return {
            "expected_capture_value": gain,
            "expected_loss_value": float(expected_loss),
            "expected_net_value": net,
            "committed_troop_gold": capital,
            "net_return_on_committed_troop_gold": net / capital if capital > 0 else None,
            "net_return_on_expected_loss": net / expected_loss if expected_loss > 0 else None,
            "scope": "current province-value and troop-loss estimates; excludes separately unpriced commander losses, travel opportunity cost and holding risk",
        }

    def claim(self, obs: Observation, ctx: TurnContext) -> list:
        """The scouting playbook's ask: one more scout when the intel side's unassigned gaps
        are worth it (agent/tactics/scouting.py); published as a demand the economy recruits."""
        from dominions.agent.allocator import TIER_COMMANDER, Claim
        from dominions.agent.tactics import scouting as _sc
        gaps = ctx.features.get("intel_gaps") or []
        scouts = _sc.scouts_of(obs, ctx.features.get("stealthy_types") or set())
        gaps = _sc.reconnaissance_gaps(obs, ctx, gaps, scouts, store=ctx.features.get("beliefs"))
        demand = ctx.features.setdefault("demand", {})
        ask = _sc.scout_demand(gaps, scouts, ctx.features.get("scout_type"))
        if ask is None:
            demand.pop(self.lane.value, None)
            return []
        sites = [int(pid) for pid in (ctx.features.get("scout_sites") or ())]
        if sites:
            # The chosen stealthy type is a province's own commander, not the fort's: name the
            # provinces so site recruitment queues it there (agent/site_recruitment.py).
            ask = dict(ask, turn=obs.turn, province_ids=sites)
        demand[self.lane.value] = ask
        return [Claim(self.lane.value, ask["purpose"], ask["gold_each"], tier=TIER_COMMANDER)]

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        ctx.features['military_investment_policy'] = {
            'turn': obs.turn, 'threshold': self.threshold,
            'configured_threshold': self.configured_threshold,
            'attack_pwin_floor': CONQUEST_PRIORITY_PWIN,
            'min_troops': self.min_troops, 'max_loss_fraction': self.max_loss_fraction,
        }
        store = ctx.features.get("beliefs")
        if store is None:
            return self.result(Alternative(plan="no beliefs on the turn context -- hold"), summary="no beliefs: hold")
        ctx.features["mage_support_evaluations"] = {"turn": obs.turn, "rows": []}
        options = list(store.read("belief_attack_option", turn=obs.turn))
        from dominions.agent import expansion_forces as EF
        options.extend(EF.detachments(obs, ctx, options))
        options.extend(solo_summon_options(obs, ctx, options))
        from dominions.agent.siege_reports import defensive_current
        hostile_relief = {
            r['province']: r for r in defensive_current(obs)
            if next((p for p in obs.provinces if p.get('province_id') == r['province']), {}).get('owner')
            not in (None, 0, obs.nation_id)
        }
        # Attach the native objective to the existing attack option.  Hostile
        # relief remains subject to AttackOdds, deployment pricing, movement,
        # political and expected-value gates.
        options = [dict(o, fort_relief_evidence=hostile_relief[o['to_province']],
                        force_current_pricing=True)
                   if o.get('to_province') in hostile_relief else o for o in options]
        ctx.features['hostile_fort_relief_options'] = sorted(
            o['to_province'] for o in options if o.get('to_province') in hostile_relief)
        ctx.features['hostile_fort_relief_unpriced'] = sorted(
            set(hostile_relief) - set(ctx.features['hostile_fort_relief_options']))
        values = {v["province"]: v for v in store.read("belief_province_value", turn=obs.turn)}
        from dominions.agent.siege_assessment import field_values

        values = field_values(obs, values)
        # A RIVAL'S OWN COLLAPSING DOMINION IS A TARGETING SIGNAL. The tracker already
        # projects turns-to-zero for every nation it can see (role `offensive_assessment`)
        # and, until now, nothing but our OWN row was ever read: a nation visibly falling
        # apart ranked exactly like a healthy one. This is the rival FIRE path -- soft, and
        # applied only to targets that already cleared the political and 0.80-odds gates.
        collapse = rival_collapse_turns(store, obs.turn, obs.nation_id)
        ctx.features["rival_dominion_collapse"] = {
            "turn": obs.turn, "horizon_turns": RIVAL_COLLAPSE_HORIZON,
            "max_value_bonus": RIVAL_COLLAPSE_MAX_BONUS,
            "basis": "belief_dominion_projection linear extrapolation; uncalibrated, not a probability",
            "turns_to_zero": {str(n): round(t, 1) for n, t in sorted(collapse.items())},
        }
        # A THRONE IS THE WIN CONDITION, AND A SUMMONED COMBATANT IS WHAT MIGHT CRACK ONE
        # (user direction 2026-09-16). Same shape as the rival-collapse preference above:
        # soft, ranking only, applied after the political gate and the 0.80 odds floor.
        thrones = unheld_thrones(store, obs.turn, obs.nation_id)
        summon_ids = summon_combatant_ids(obs)
        ctx.features["summon_throne_preference"] = {
            "turn": obs.turn, "max_value_bonus": SUMMON_THRONE_BONUS,
            "unheld_throne_provinces": sorted(thrones),
            "summon_combatants": sorted(summon_ids),
            "basis": "belief_throne (decoded throne board) x the high-value summon catalogs; "
                     "ranking preference only, no gate relaxed",
        }
        garrisons ={r["province"]: r for r in store.read("belief_indep", turn=obs.turn)}
        chosen: list[Alternative] = []
        forbidden: list[str] = []
        unpriced = 0
        dropped: list[Reason] = []      # every option this gate refused, and why
        scored: list[tuple[float, float, float, dict]] = []
        # THE BATTLES THAT DECIDE THE GAME (user ruling 2026-09-16). The denominator of
        # the severity fraction below: our whole standing army this turn. Read once.
        own_army = own_standing_army(store, obs.turn)
        # The pretender-chassis oracle, read ONCE a turn. An unreadable rules database
        # cannot tell a god from a recruit, and that is said here, out loud and once,
        # rather than silently costing every option its `god:` tag.
        pretender_types: frozenset[int] = frozenset()
        chassis_refusal = None
        if ctx.features.get("gamedata_db"):
            try:
                pretender_types = pretender_chassis_types(ctx.features["gamedata_db"])
            except (OSError, sqlite3.Error) as exc:
                chassis_refusal = str(exc)
                dropped.append(Reason(
                    "pretender chassis oracle unavailable", {"turn": obs.turn},
                    f"{exc}: no commander can be identified as our god this turn, so the "
                    "key-asset scripts see only summons and irreplaceable casters"))
        ctx.features["key_asset_combat_scripting"] = {
            "turn": obs.turn, "own_standing_army": own_army,
            "key_caster_total_paths": KEY_CASTER_PATHS,
            "pretender_chassis_types": len(pretender_types),
            "pretender_oracle_refusal": chassis_refusal,
            "basis": "belief_army_composition (role troop) x belief_mage x the summon "
                     "catalogs x the gamedata pretender-chassis oracle; a trigger for the "
                     "battlefield-wide scripts only, no gate relaxed",
        }
        if ctx.features['hostile_fort_relief_unpriced']:
            dropped.append(Reason(
                'fort relief attack option unavailable',
                {'provinces': ctx.features['hostile_fort_relief_unpriced']},
                'current native siege objective has no priced hostile attack option; no direct move issued'))
        from dominions.agent.defensive_recovery import targets as recovery_targets

        recoveries = recovery_targets(obs, ctx)
        for o in options:
            where = f"{o['from_province']}->{o['to_province']}"
            from dominions.agent.execution_monitor import repeats_stalled_move

            stalled = [r for r in ctx.features.get('stalled_moves', [])
                       if any(repeats_stalled_move(
                           ProposedOrder('move', cid, {'destination': o['to_province']}), obs, [r])
                              for cid in json.loads(o['stack_cmds']))]
            if stalled:
                dropped.append(Reason('execution recovery', {'option': where, 'stalled': stalled},
                                      'consider another attack option after repeated stationary submissions'))
                continue
            focus = ctx.features.get('campaign_focus')
            if (focus and focus.get('turn') == obs.turn
                    and o.get('owner_est') not in (None, 0, 4, obs.nation_id)
                    and o.get('owner_est') != focus.get('target')
                    and o['to_province'] not in recoveries
                    and o['to_province'] not in hostile_relief):
                dropped.append(Reason('single campaign focus', {'option': where, 'focus': focus},
                                      'avoid opening an additional offensive front'))
                continue
            trajectory = ctx.features.get('trajectory') or {}
            if (trajectory.get('turn') == obs.turn
                    and str(trajectory.get('route', '')).startswith('defend:')
                    and o['from_province'] in trajectory.get('goal_provinces', [])
                    and o['from_province'] in (ctx.features.get('threats') or [])
                    and o.get('owner_est') == 0):
                dropped.append(Reason('defensive commitment', {'option': where, 'trajectory': trajectory},
                                      'retain this protected-province army instead of independent expansion'))
                continue
            # POLITICS IS GATE ONE, AND IT RUNS FIRST (this module's own docstring). It reads
            # `owner_est` and nothing else -- a field `price_supported_candidate` and the whole
            # mage-support expansion below only ever READ, never write -- so asking it here
            # refuses exactly the options it refused when it ran after the pricing, and refuses
            # each of them ONCE. Measured over v12-round24..36 (4,656 military turns, 52 games):
            # 3,595 political-gate refusals stood for only 682 distinct from->to options. The
            # other 2,913 (81%) were mage-support offers and combat-magic-plan variants of a
            # target already forbidden, each one having paid for an offer search, a
            # `combat_magic_plans.variants` call and a full province deployment pricing before
            # being told the nation is not one we are at war with. Worst single turn measured:
            # 103 refusal rows for 7 distinct options (v12-round36/g001 turn 81). The repeated
            # "8(nation 51), 8(nation 51), ..." in the lane summary is that duplication, not
            # eight independent tries. No gate moves and no decision changes: this is the same
            # test on the same field, asked before the work instead of after it.
            if o["owner_est"] not in (0, 4) and not at_war_with(store, ctx, o["owner_est"], obs.nation_id):
                forbidden.append(f"{o['to_province']}(nation {o['owner_est']})")
                dropped.append(Reason("political gate", {"option": where, "owner": o["owner_est"]},
                                      "not at war -- refused"))
                continue
            # Assemble and price a feasible province-wide force BEFORE any
            # size, probability or value filter sees the standing assignment.
            if ctx.features.get("gamedata_db") is not None and ctx.features.get("led_squads") is not None:
                from dominions.agent.deployment_planning import price_supported_candidate
                candidates = json.loads(o["stack_cmds"])
                offered_candidates = list(candidates)
                candidate_filters = {}
                mage_rows = store.read("belief_mage", turn=obs.turn)
                caster_ids = {m["instance_id"] for m in mage_rows
                              if (m.get("total_paths") or 0) > 0}
                caster_ids |= {u["instance_id"] for u in obs.units
                               if u.get("type_id") in (ctx.features.get("holy_types") or set())}
                available = ctx.features.get("orderable")
                if available is not None:
                    candidate_filters.update({str(c): "not currently orderable" for c in candidates if c not in available})
                    candidates = [c for c in candidates if c in available]
                from dominions.agent.deployment_planning import committed_commanders
                busy = committed_commanders(ctx, o["to_province"])
                candidate_filters.update({str(c): "committed to an earlier lane" for c in candidates if c in busy})
                candidates = [c for c in candidates if c not in busy]
                # Apply the deployment injury gate before role preference: an
                # unusable ordinary leader must not suppress usable casters.
                from dominions.agent.beliefs.attack_odds import current_injuries
                injured = {u["instance_id"] for u in obs.units if current_injuries([u], obs.turn)}
                injured |= {u.get("rider_iid") for u in obs.units
                            if u.get("is_mount") and u["instance_id"] in injured}
                candidate_filters.update({str(c): "current injury" for c in candidates if c in injured})
                candidates = [c for c in candidates if c not in injured]
                from dominions.agent.deployment_planning import leadership_candidates
                preferred = leadership_candidates(obs, ctx, o["from_province"], candidates,
                                                   o["to_province"], caster_ids)
                candidate_filters.update({str(c): "ordinary commander preference; no assigned special troops"
                                          for c in candidates if c not in preferred})
                support = o.get("mage_support")
                if support:
                    members = support.get("member_ids") or [support["commander"]]
                    if (support["turn"] != obs.turn or not members
                            or any(member not in candidates for member in members)):
                        continue
                    candidates = list(dict.fromkeys([*preferred, *members]))
                elif not o.get("expansion_recipe"):
                    # A caster who is ALREADY the stack's own preferred leadership
                    # (e.g. a Master Smith or the Troll King leading his own squad)
                    # never enters the "ordinary + support offer" path below, which
                    # only ever offers to ADD an extra mage from outside `preferred`.
                    # Without this, an already-departing caster's spell is never
                    # scripted at all -- confirmed live: zero script_spell orders
                    # across 240+ turns of real play (see documents/combat-buff-
                    # scripting-2026-09-15.md). Script the existing leader directly;
                    # this never touches or reorders the offer-based path below.
                    existing_casters = [c for c in preferred if c in caster_ids]
                    if (existing_casters and not o.get("leadership_only_alternative")
                            and not o.get("own_leader_scripted")):
                        from dominions.agent.combat_magic_plans import (
                            variants as _own_leader_variants,
                        )

                        try:
                            own_scripts = _own_leader_variants(
                                obs, existing_casters, ctx.features['gamedata_db'],
                                enemy_force=revealed_enemy_force(store, o['to_province']),
                                enemy_composition=revealed_enemy_composition(
                                    store, o['to_province']),
                                key_assets=key_combat_assets(
                                    obs, preferred, mage_rows, chassis=pretender_types),
                                own_force=o.get('stack_n'),
                                severity=battle_severity(o, own_army),
                                limit=self.mage_support_script_limit)
                        except (OSError, ValueError) as exc:
                            own_scripts = []
                            dropped.append(Reason('national spell plan for existing stack leadership unavailable',
                                                  {'option': where}, str(exc)))
                        for script in own_scripts:
                            # `options` is a live work queue this loop appends to, so
                            # every option it generates must be TERMINAL. An offer-based
                            # option is terminal because `mage_support` sends it down the
                            # other branch; this one carries no offer, so it is stamped
                            # instead -- without the stamp it would re-expand itself
                            # forever (a real hang, caught by the lane's own test).
                            options.append(dict(o, combat_magic_plan=script,
                                                own_leader_scripted=True))
                    ordinary = [c for c in preferred if c not in caster_ids]
                    if (ordinary and not o.get("leadership_only_alternative")
                            and not o.get("own_leader_scripted")):
                        from dominions.agent.mage_support import alternatives
                        from dominions.agent.types import Lane
                        church_result = ctx.lane_results.get(Lane.CHURCH)
                        preaching = {
                            order.commander_iid for order in
                            (church_result.chosen_orders() if church_result else [])
                            if order.method == 'set_map_order' and order.args.get('order_code') == 6
                        }

                        support_offers = alternatives(obs, candidates, preferred,
                                research_gold=self.mage_support_research_gold,
                                absent_turns=self.mage_support_absent_turns,
                                target_province=o['to_province'],
                                gamedata_db=ctx.features.get('gamedata_db'),
                                blocked_commanders=preaching,
                                research_bonuses={m["instance_id"]: m.get("research_bonus", 0) or 0
                                    for m in store.read("belief_mage", turn=obs.turn)
                                    if m.get("turn") == obs.turn},
                                max_packages=self.mage_support_package_limit)
                        singles = [offer for offer in support_offers if not offer.get("package")]
                        packages = [offer for offer in support_offers if offer.get("package")]
                        # Reserve slots for group comparisons after one single-mage
                        # baseline; diverse singleton offers remain available at larger limits.
                        bounded_offers = [p for p in packages if p.get('baseline_support')] + singles[:1] + [p for p in packages if not p.get('baseline_support')] + singles[1:]
                        for offer in bounded_offers[:self.mage_support_limit]:
                            options.append(dict(o, mage_support=offer))
                            from dominions.agent.combat_magic_plans import variants

                            try:
                                scripts = variants(obs, offer['member_ids'], ctx.features['gamedata_db'],
                                                   undead_target=offer.get('undead_support', False),
                                                   enemy_force=revealed_enemy_force(store, o['to_province']),
                                                   enemy_composition=revealed_enemy_composition(
                                                       store, o['to_province']),
                                                   key_assets=key_combat_assets(
                                                       obs, [*preferred, *offer['member_ids']],
                                                       mage_rows, chassis=pretender_types),
                                                   own_force=o.get('stack_n'),
                                                   severity=battle_severity(o, own_army),
                                                   limit=self.mage_support_script_limit)
                            except (OSError, ValueError) as exc:
                                scripts = []
                                dropped.append(Reason('national spell plan unavailable',
                                                      {'option': where}, str(exc)))
                            for script in scripts:
                                options.append(dict(o, mage_support=offer, combat_magic_plan=script))
                    candidates = preferred
                compact = o.get("leadership_only_alternative", False)
                if candidates and set(candidates) <= caster_ids and not compact:
                    options.append(dict(o, leadership_only_alternative=True))
                if o.get("expansion_recipe"):
                    from dominions.agent.deployment_planning import price_candidate
                    priced, deployment_plan = price_candidate(obs, ctx, store, o, candidates,
                        excluded_unit_ids=o["expansion_excluded_ids"])
                    if priced is not None and not EF.exact_detachment(obs, priced, deployment_plan):
                        priced = None
                        if deployment_plan is not None:
                            deployment_plan["pricing_status"] = "expansion recipe membership changed"
                elif compact:
                    from dominions.agent.deployment_planning import price_leadership_detachment
                    priced, deployment_plan = price_leadership_detachment(obs, ctx, store, o, candidates)
                else:
                    priced, deployment_plan = price_supported_candidate(obs, ctx, store, o, candidates)
                if deployment_plan is not None:
                    deployment_plan["military_candidate_filters"] = {
                        "turn": obs.turn, "offered_ids": offered_candidates,
                        "excluded": candidate_filters, "remaining_ids": list(candidates)}
                if support:
                    ctx.features["mage_support_evaluations"]["rows"].append({
                        "source": o["from_province"], "target": o["to_province"],
                        "support": support, "commanders": list(candidates),
                        "combat_magic_plan": o.get('combat_magic_plan'),
                        "support_member_ids": list(support.get("member_ids") or [support["commander"]]),
                        "status": (deployment_plan or {}).get("pricing_status"),
                        "p_win": priced.get("p_win") if priced else None,
                        "exp_loss_gold": priced.get("exp_loss_gold") if priced else None,
                        "exp_loss_troops": priced.get("exp_loss_troops") if priced else None,
                        "stack_n": priced.get("stack_n") if priced else None,
                        "scope": "candidate estimate before selection and execution"})
                if priced is None:
                    dropped.append(Reason("province deployment unavailable", {"option": where}, deployment_plan))
                    continue
                o = priced
            recipe_exact = EF.exact_detachment(obs, o, o.get("deployment_plan"))
            floor = self.troop_floor(o)
            if (o.get("stack_soldiers", o["stack_n"]) < floor
                    and not o.get("combat_package_commanders") and not recipe_exact):
                dropped.append(Reason("stack too small", {"option": where, "stack_n": o["stack_n"],
                                                          "owner": o["owner_est"], "floor": floor},
                                      f"need >= {floor}"))
                continue
            if o["p_win"] is None:
                unpriced += 1
                dropped.append(Reason("no odds model", {"option": where, "owner": o["owner_est"]}, o["basis"]))
                continue
            garrison = garrisons.get(o["to_province"], {})
            # Mirror the final execution gate. Otherwise the highest-valued
            # proposal is repeatedly selected then cancelled, hiding executable
            # alternatives. This remains an uncalibrated risk constraint; battle
            # validation should replace it jointly in planning and execution.
            if unsupported_outnumbered(o, garrison, self.min_ratio):
                dropped.append(Reason("unsupported garrison risk",
                    {"option": where, "ratio": o.get("ratio"),
                     "prior_n": garrison.get("prior_n"), "target_est": o.get("target_est")},
                    "execution gate would reject: seek another target, scouting or reinforcement"))
                continue
            # THE SIZE FLOOR IS ADVISORY, NOT A VETO. Measured 2026-09-04 (eight-game batch):
            # province 2 held 47 tribesmen, read EXACTLY by the garrison decoder; the calibrated
            # model priced 37 heavy infantry at p_win 0.89; the 1.2 count-ratio floor (0.63 here)
            # refused it -- and refused every early attack in every game: thirty turns, one
            # province, until a neighbour took the target and the nation died of dominion. An
            # unpriced option is already dropped above, so the floor only ever vetoed answers the
            # model had given. It now fires as a TRACE for review and for the ML ledger, and the
            # calibrated model decides.
            if o.get("ratio") is not None and o["ratio"] < self.min_ratio:
                dropped.append(Reason("size floor", {"option": where, "ratio": round(o["ratio"], 2),
                                                     "stack_n": o["stack_n"], "target_est": o.get("target_est")},
                                      f"advisory: below min_ratio {self.min_ratio}; the calibrated p_win {o['p_win']:.2f} decides", 0.0))
            o["rival_collapse_turns"] = collapse.get(o["owner_est"])
            o["rival_collapse_weight"] = rival_collapse_weight(o["rival_collapse_turns"])
            o["target_throne"] = thrones.get(o["to_province"])
            o["summon_throne_weight"] = summon_throne_weight(
                json.loads(o["stack_cmds"]), summon_ids, o["target_throne"])
            ev, v, loss = self.expected_value(o, values.get(o["to_province"]), self.floor_value,
                                              o["rival_collapse_weight"] * o["summon_throne_weight"])
            ev -= (o.get("mage_support") or {}).get("research_cost", 0.0)
            if o.get("mage_support"):
                ctx.features["mage_support_evaluations"]["rows"][-1].update(
                    expected_value=ev, target_value=v,
                    preservation_refusal=self.preservation_refusal(o, target_value=v),
                    probability_gate=o["p_win"] >= self.threshold,
                    value_gate=ev >= self.ev_floor)
            scored.append((ev, v, loss, o))
        # Prefer a viable baseline mage package over its unsupported army variant.
        # If no supported alternative clears the current battle gates, keep the
        # evidence visible rather than fabricating mage availability or benefit.
        supported_targets = {(o['from_province'], o['to_province']) for ev, v, loss, o in scored
                             if (o.get('mage_support') or {}).get('baseline_support')
                             and o.get('p_win', 0) >= self.threshold
                             and self.preservation_refusal(o, target_value=v) is None}
        scored = [row for row in scored
                  if (row[3]['from_province'], row[3]['to_province']) not in supported_targets
                  or (row[3].get('mage_support') or {}).get('baseline_support')]
        # Equal-value conquests prefer the smaller priced investment. No probability,
        # injury, movement, garrison-risk or execution gate is weakened.
        scored.sort(key=lambda t: (-t[0], t[3].get("stack_gold", float("inf"))))
        goals = trajectory_goals(ctx, obs.turn)
        scored = prioritize_trajectory_goals(scored, goals)
        goal_options = sorted({row[3]["to_province"] for row in scored
                               if row[3]["to_province"] in goals})
        ctx.features["trajectory_goal_priority"] = {
            "turn": obs.turn, "goals": sorted(goals), "priced_goal_targets": goal_options,
            "basis": "ranking override only; every combat, political and preservation gate is unchanged"}
        if goals and not goal_options:
            # The general named an objective and the staff priced no way to reach it. That
            # was previously silent, which is how one unreachable throne held the trajectory
            # for fifty turns; it is now a refusal on the record, gradeable like any other.
            dropped.append(Reason("trajectory goal unreachable", {"goals": sorted(goals)},
                                  "no priced attack option this turn reaches a strategy goal province", 0.0))
        # Full-save duels contain hidden enemy state and a single outcome is not
        # a probability estimate. Keep that diagnostic tool out of live decisions.
        if ctx.features.get("duel") is not None and self.duels_per_turn > 0:
            dropped.append(Reason("duel unavailable", {},
                                  "requires fog-limited scenario ensemble; full-save samples are diagnostic only", 0.0))
        taken_from: set[tuple[int, bool]] = set()
        for ev, v, loss, o in scored:
            where = f"{o['from_province']}->{o['to_province']}"
            threat_reason = self._home_threat_reason(ctx, o["from_province"], obs.turn)
            if threat_reason:
                dropped.append(Reason("threat at home", {"option": where, "province": o["from_province"]},
                                      threat_reason))
                continue
            source_variant = (o["from_province"], bool(o.get("leadership_only_alternative")))
            priority = self.conquest_priority(o)
            if ((not priority) and o["p_win"] < self.threshold
                    or ((not priority) and ev < self.ev_floor)
                    or source_variant in taken_from):
                why = ("p_win below threshold" if o["p_win"] < self.threshold else
                       "expected value below the floor" if (not priority) and ev < self.ev_floor
                       else "that stack already marches elsewhere")
                dropped.append(Reason("ranking gate", {"option": where, "p_win": round(o["p_win"], 2), "ev": round(ev, 1),
                    "investment_return": self.investment_return(o, v, loss)}, why))
                continue
            refusal = None if priority else self.preservation_refusal(o, target_value=v)
            if refusal:
                dropped.append(Reason("force preservation", {"option": where,
                    "expected_losses": o.get("exp_loss_troops"), "troops": o.get("stack_n"),
                    "max_loss_fraction": self.max_loss_fraction,
                    "investment_return": self.investment_return(o, v, loss)}, refusal))
                continue
            force_trace = []
            cmds = json.loads(o["stack_cmds"])
            orderable = ctx.features.get("orderable")
            if orderable is not None:
                cmds = [c for c in cmds if c in orderable]
            # CASTERS ARE NOT ARMY LEADERS while any other commander can lead: the military
            # marched every recruited smith with the army, so no mage ever researched (the
            # magic lane found them "already committed"; research 15 vs the AI's 102, 2026-09-05).
            casters = {m["instance_id"] for m in (store.read("belief_mage", turn=obs.turn) if store is not None else [])
                       if (m.get("total_paths") or 0) > 0}
            holy_types = ctx.features.get("holy_types") or set()
            casters |= {u["instance_id"] for u in obs.units if u.get("nation") == obs.nation_id and u.get("type_id") in holy_types}
            without = [c for c in cmds if c not in casters]
            if without and len(without) < len(cmds) and not o.get("deployment_plan"):
                dropped.append(Reason("casters and priests stay home", {"option": where, "kept": sorted(set(cmds) - set(without))},
                                      "mages research, priests tend the faith; the other commander(s) lead the march"))
                cmds = without
            if not cmds:
                dropped.append(Reason("not orderable", {"option": where},
                                      "no commander in that stack is in this turn's orders file"))
                continue
            # A SUMMON THAT MARCHES THE TURN IT LANDS FIGHTS BARE, AND THEN CANNOT BE
            # DRESSED AT ALL -- `portfolio` serves a chassis only while it stands in a lab.
            # Measured in `v12-round34` g002: the Iron Angel's Mace of Eruption and Bracers
            # of Protection were forged on turn 76 and never worn by anything, ever. So a
            # summon whose whole kit is sitting in the treasury waits exactly one turn.
            waiting = summon_equip_hold(obs, ctx, store, cmds, summon_ids)
            if waiting:
                armed = [c for c in cmds if c not in waiting]
                reason = Reason("summon waits for its kit",
                    {"option": where, "waiting": sorted(waiting),
                     "hold_turns": SUMMON_EQUIP_HOLD_TURNS, "marching": armed},
                    "its whole catalogued kit is in the treasury and it stands in a lab, so "
                    "it wears the kit next turn; the wait is capped at one turn and it "
                    "marches then whatever it is wearing")
                dropped.append(reason)
                if not armed:
                    # The summon IS the stack: the option itself waits a turn.
                    continue
                cmds = armed
            leadership = ctx.features.get("leadership")
            if leadership is not None:
                unit_types = {u["instance_id"]: u.get("type_id") for u in obs.units
                              if u.get("nation") == obs.nation_id}
                capacity = sum(max(0, leadership.get(unit_types.get(c), 0)) for c in cmds)
                if capacity < self.min_troops and not o.get("combat_package_commanders"):
                    dropped.append(Reason("insufficient leadership",
                        {"option": where, "commanders": cmds, "capacity": capacity},
                        "selected commanders cannot lead the minimum attack force"))
                    continue
            led = ctx.features.get("led_squads")
            known_assignment = led is not None and all(c in led for c in cmds)
            if (not o.get("deployment_plan") and
                    (set(cmds) != set(json.loads(o["stack_cmds"])) or known_assignment
                     or o.get('force_current_pricing'))):
                tracker = getattr(store, "_attack_odds_model", None)
                belief = next((b for b in store.read("belief_indep", turn=obs.turn)
                               if b["province"] == o["to_province"] and not b.get("stale")), None)
                if tracker is None or (o["owner_est"] == 0 and belief is None) or (o["owner_est"] != 0 and getattr(tracker, "national", None) is None
                        and getattr(tracker, "gnn_fallback", None) is None):
                    dropped.append(Reason("changed force unpriced", {"option": where, "commanders": cmds},
                                          "cannot reuse whole-stack odds after removing commanders"))
                    continue
                army = [u for u in obs.units if u.get("nation") == obs.nation_id
                        and u["province"] == o["from_province"]
                        and (not u.get("is_commander") or u["instance_id"] in cmds)]
                if known_assignment:
                    squads = {sid for c in cmds for sid in led[c]}
                    army = [u for u in army if u["instance_id"] in cmds
                            or (not u.get("is_commander") and u.get("squad_id") in squads)]
                from dominions.agent.force_members import with_ridden_mounts
                army = with_ridden_mounts(army, obs.units)
                o = dict(o)
                if known_assignment:
                    o["stack_n"] = sum(not u.get("is_commander") for u in army)
                    o["stack_soldiers"] = sum(
                        not u.get("is_commander") and not u.get("is_mount") for u in army
                    )
                if o["owner_est"] == 0:
                    belief = attach(belief, obs, o["to_province"])
                    o["p_win"] = tracker.p_win_indep(army, obs.turn, belief)
                else:
                    estimate = tracker.national_estimate(army, obs, o["to_province"])
                    if estimate is None:
                        dropped.append(Reason("changed force unpriced", {"option": where}, "national estimate unavailable"))
                        continue
                    o["p_win"], lt, lg, sg = estimate
                probability = o["p_win"]
                if not isinstance(probability, (int, float)) or not math.isfinite(probability) or not 0 <= probability <= 1:
                    dropped.append(Reason("invalid repriced probability", {"option": where},
                                          "model output cannot justify an attack"))
                    continue
                if o["owner_est"] == 0:
                    lt, lg, sg = tracker.expected_loss(army, obs.turn, belief)
                if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in (lt, lg, sg)):
                    dropped.append(Reason("invalid repriced loss", {"option": where},
                                          "model output cannot justify an attack"))
                    continue
                o.update(exp_loss_troops=lt, exp_loss_gold=lg, stack_gold=sg,
                         stack_cmds=json.dumps(cmds), model=(getattr(tracker, "model_name", "repriced independent model") if o["owner_est"] == 0 else "EXPERIMENTAL national combat v1; uncalibrated"))
                # The force changed, so the summon preference is recomputed from the
                # commanders that are ACTUALLY marching, never from the original stack.
                o["summon_throne_weight"] = summon_throne_weight(cmds, summon_ids, o.get("target_throne"))
                ev, v, loss = self.expected_value(o, values.get(o["to_province"]), self.floor_value,
                                                  o.get("rival_collapse_weight", 1.0) * o["summon_throne_weight"])
                force_trace.append(Reason("force repriced", {"option": where, "commanders": cmds},
                                      {"p_win": o["p_win"], "ev": ev,
                                       "investment_return": self.investment_return(o, v, loss),
                                       "troop_assignment": "observed assigned troops" if known_assignment else "assumes all source troops"}))
                priority = self.conquest_priority(o)
                if ((not priority) and o["p_win"] < self.threshold
                        or ((not priority) and ev < self.ev_floor)
                        or ((not priority) and self.preservation_refusal(o, target_value=v))):
                    dropped.extend(force_trace)
                    continue
                if priority:
                    force_trace.append(Reason("conquest priority", {"option": where, "p_win": o["p_win"]},
                                              "estimated odds >= 0.80 bypass gold EV and force-preservation economics"))
            taken_from.add(source_variant)
            from dominions.agent.siege_assessment import invasion

            fort_campaign = invasion(obs, ctx, o['to_province'], cmds, o.get('deployment_plan'),
                                     self, target_value=v)
            if fort_campaign is not None:
                fort_campaign['deferred_fort_capture_value_gold'] = (
                    values.get(o['to_province'], {}).get('deferred_fort_capture_value_gold'))
                force_trace.append(Reason('pre-invasion siege assessment', None, fort_campaign))
            # THE SCORING CONTRACT (agent/value.py): the march is worth p_win x the province's
            # gold minus the expected loss in gold -- the odds model's, or the duel's when one ran
            from dominions.agent import value as V
            odds = (f"duel: {'taken' if o['p_win'] >= 1.0 else 'lost'}, {o.get('exp_loss_troops', 0)} of ours died"
                    if o.get("model") == "duel" else f"p_win {o['p_win']:.2f} ({o.get('model')})")
            tag = V.value(ctx, ev, "land",
                          f"{o['stack_n']} troops {o['from_province']}->{o['to_province']}: {odds} x province {v:.0f} gold "
                          f"minus expected loss {loss:.0f} and support research opportunity "
                          f"{(o.get('mage_support') or {}).get('research_cost', 0):.0f}", turns=1, changes={"provinces": float(o["p_win"])})
            per_cmd = V.Valuation(round(tag.value / len(cmds), 2), tag.kind, tag.node, tag.basis + f" (1/{len(cmds)} per commander)",
                                  round(tag.raw / len(cmds), 2), tag.turns,
                                  win=(round(tag.win / len(cmds), 5) if tag.win is not None else None), win_basis=tag.win_basis)
            assembly_orders = []
            if o.get("deployment_plan"):
                from dominions.agent.deployment_planning import transfer_orders
                assembly_orders = transfer_orders(obs, o["deployment_plan"], ctx.features["led_squads"], ctx.features.get("guard_squads"), protected_ids=ctx.features.get("protected_unit_ids") or ())
            movement_orders = [ProposedOrder(method="move", commander_iid=c, args={"destination": o["to_province"]}, valuation=per_cmd)
                               for c in cmds]
            magic_orders = []
            if o.get('combat_magic_plan'):
                from dominions.agent.combat_magic_plans import orders as spell_orders

                members = set(o['deployment_plan']['priced_unit_ids'])
                magic_orders = spell_orders(o['combat_magic_plan'], obs,
                                           [u for u in obs.units if u['instance_id'] in members],
                                           ctx.features['gamedata_db'])
            if assembly_orders:
                from dominions.agent.deployment_planning import value_assembly
                value_assembly(assembly_orders, movement_orders, turn=obs.turn)
            chosen.append(Alternative(
                orders=assembly_orders + magic_orders + movement_orders,
                plan=f"march {len(cmds)} commander(s), {o['stack_n']} troops from {o['from_province']} on {o['to_province']} "
                     f"(ev {ev:.0f} = p_win {o['p_win']:.2f} x value {v:.0f} - loss {loss:.0f}; {o['basis']})",
                score=ev, value=o["p_win"],
                features={"from": o["from_province"], "to": o["to_province"], "p_win": o["p_win"], "ev": ev,
                          "value_gold": v, "exp_loss_gold": loss, "owner_est": o["owner_est"],
                          # the marching stack, so a later tactic can read how much of the
                          # empire this one battle commits (key_asset_reinforcement)
                          "stack_n": o["stack_n"],
                          "investment_return": self.investment_return(o, v, loss),
                          "conquest_priority": priority,
                          "priced_commanders": cmds, "deployment_plan": o.get("deployment_plan"),
                          "expansion_recipe": o.get("expansion_recipe"),
                          "solo_summon": o.get("solo_summon"),
                          "mage_support": o.get("mage_support"),
                          "combat_magic_plan": o.get('combat_magic_plan'),
                          "fort_campaign": fort_campaign,
                          "troop_assignment_assumption": ("proposed province-wide assignments" if o.get("deployment_plan")
                                                          else "observed assigned troops" if known_assignment else "all source troops")},
                trace=force_trace + [Reason("odds", {"option": where, "stack_n": o["stack_n"], "target_est": o.get("target_est"),
                                       "ratio": o.get("ratio")}, {"p_win": o["p_win"], "model": o["model"]}),
                       Reason("province value", {"to": o["to_province"]}, {"value_gold": round(v, 1)}),
                       *([Reason("strategy goal", {"to": o["to_province"], "goals": sorted(goals),
                                                   "route": (ctx.features.get("trajectory") or {}).get("route")},
                                 "the trajectory's own goal province: ranked ahead of higher-gold targets "
                                 "(ordering only -- no gate was relaxed)")]
                         if o["to_province"] in goals else []),
                       *([Reason("rival dominion collapsing",
                                 {"owner": o["owner_est"],
                                  "linear_turns_to_zero": round(float(o["rival_collapse_turns"]), 1)},
                                 f"target value weighted x{o['rival_collapse_weight']:.2f} "
                                 f"(soft preference within {RIVAL_COLLAPSE_HORIZON:.0f} turns; "
                                 "uncalibrated linear extrapolation, not a probability -- "
                                 "ranking only, no gate was relaxed)")]
                         if o.get("rival_collapse_weight", 1.0) > 1.0 else []),
                       *([Reason("summoned combatant on a throne",
                                 {"to": o["to_province"],
                                  "throne_level": (o.get("target_throne") or {}).get("level"),
                                  "holder": (o.get("target_throne") or {}).get("holder"),
                                  "summons": sorted(summon_ids.intersection(json.loads(o["stack_cmds"])))},
                                 f"target value weighted x{o['summon_throne_weight']:.2f} "
                                 "(soft preference: a throne is the ascension condition and this force "
                                 "carries a gem-bought combatant -- ranking only, the 0.80 odds floor "
                                 "and the political gate both already passed)")]
                         if o.get("summon_throne_weight", 1.0) > 1.0 else []),
                       Reason("expected cost", {"exp_loss_gold": round(loss, 1)}, {"ev": round(ev, 1)}, weight=ev),
                       Reason("investment return", None, self.investment_return(o, v, loss)),
                       *([Reason("conquest priority", {"p_win": o["p_win"]},
                                 "estimated odds >= 0.80: legal attack retained despite negative gold EV")]
                         if priority else []),
                       Reason("political gate", {"owner": o["owner_est"]}, "clear: independent, Special Monsters, or at war"),
                       Reason("basis", None, o["basis"])]))
        # EVERY ARMY MARCHES, NOT JUST THE BEST-RANKED ONE. The loop above prices one source
        # province at a time and `taken_from` allows one plan per source, so the alternatives
        # just appended are DIFFERENT armies in DIFFERENT provinces -- each already past the
        # 0.80 odds floor, the EV floor, the political gate, force preservation and the
        # threat-at-home check. They were then offered as mutually EXCLUSIVE alternatives and
        # fast mode submits `alternatives[0]`, so only one army in the whole empire moved per
        # turn. Measured over v12-round50..52, 12 games x the first 40 turns: `attack_mission`
        # rows per turn were 0 on 326 turns and 1 on 154, and NEVER 2 -- not once in 480
        # game-turns. Against `easy` engine AI that held us to 2-5 provinces at turn 10 where
        # the best rival held 9-16, and we were eliminated in 13 of 16 games.
        # Composed by the same fail-closed disjointness rule concentration staging uses; no
        # gate is relaxed, nothing is re-priced, and every single march remains on offer.
        from dominions.agent.tactics.disjoint_plans import with_disjoint_attacks

        chosen = with_disjoint_attacks(obs, chosen)
        # TWO ARMIES, TWO PROVINCES, ONE TARGET, THE SAME TURN (user direction 2026-09-18:
        # "we must be able to combine forces as well so we have enough to attack or to attack
        # from multiple locations"). Everything above prices ONE source province at a time,
        # and `taken_from` then allows one plan per source -- so two half-strength neighbours
        # of the same target are both refused. The engine itself joins same-side attackers
        # into a single battle (dom6manual.pdf p.49), so the merge march concentration.py
        # offers is not the only way to combine them. Runs AFTER the ordinary attacks and
        # only on targets no single source could take: it can never displace a working
        # attack, and the 0.80 floor, the political gate and force preservation all re-apply
        # to the combined force, priced by the same model. v12-round24 g002: province 50,
        # independent, believed 98.75 bodies, two of our armies on its border for thirteen
        # turns with a combined 1.2x-2.0x the garrison -- never attacked once in 71 turns.
        from dominions.agent.tactics.converge import propose as converge_proposal

        # `dropped` becomes the hold alternative's trace below, so a converging attack that
        # was considered and refused is now on the record even when nothing is proposed.
        converge = converge_proposal(obs, ctx, self, chosen, values, taken_from,
                                     refusals_out=dropped)
        if converge is not None:
            chosen.append(converge)
            for source in converge.features["from_provinces"]:
                taken_from.add((source, False))
        # THE GOD GOES TO THE BATTLES THAT DECIDE THE GAME (user direction 2026-09-18). Our
        # pretender carries 13 path levels against a Master Smith's 3-4 and joined 7 of 163
        # real attack missions -- nothing held him back, nothing ever marched him anywhere.
        # Applied to the marches this lane has ALREADY chosen, so the political gate, the
        # 0.80 odds floor, force preservation and the EV floor have all already passed; the
        # tactic re-reads the odds floor itself and refuses on its own evidence.
        from dominions.agent.tactics import key_asset_reinforcement as _key_asset

        ctx.features["key_asset_reinforcement"] = {
            "turn": obs.turn, "own_standing_army": own_army,
            "troop_share_threshold": _key_asset.MAJOR_BATTLE_TROOP_SHARE,
            "march_turn_ceiling": _key_asset.MAJOR_BATTLE_MARCH_TURNS,
            "rows": _key_asset.reinforce(obs, ctx, chosen, own_army, chassis=pretender_types),
            "basis": "troop share of belief_army_composition (role troop) on a nation-held "
                     "target x the 0.80 attack floor x an owned-land corridor; adds a "
                     "commander to an already-chosen march, no gate relaxed",
        }
        from dominions.agent.tactics.siege import propose as siege_proposals
        from dominions.agent.tactics.siege import with_independent_attacks

        chosen = with_independent_attacks(obs, siege_proposals(obs, ctx, self), chosen)
        from dominions.agent.tactics.breakout import propose as breakout_proposal
        breakout = breakout_proposal(obs, ctx, self)
        if breakout is not None:
            chosen.append(breakout)
        from dominions.agent.tactics.concentration import propose

        concentration = propose(obs, ctx, self)
        if concentration is not None:
            if concentration.features.get("staging_without_combat_estimate"):
                from dominions.agent.tactics.disjoint_plans import with_disjoint_staging

                chosen = with_disjoint_staging(obs, concentration, chosen)
            else:
                chosen.append(concentration)
        # AN ARMY RAISED AWAY FROM A HOSTILE BORDER MUST WALK TO ONE (user direction
        # 2026-09-18). Everything above prices what this army can reach FROM WHERE IT
        # STANDS; when the whole of that is refused, turn after turn, nothing used to ask
        # whether anything was worth walking to. v12-round23 g000: 409 bodies at province 1
        # for 17 straight turns, one foreign neighbour, its option unpriceable every turn,
        # ten independents two hops away. Offered only when the lane would otherwise hold,
        # and it is a MOVE -- the attack gates above are untouched and reprice next turn.
        # A LANE THAT ATTACKS SOMEWHERE IS NOT A LANE WITH NOTHING IDLE (v12-round24 g002).
        # `if not chosen` asked the question only when the WHOLE lane held, and in that batch
        # no game ever held two turns running -- so this never ran once, while 150 of 163
        # summoned bodies stood in a cul-de-sac at province 76 for 18 turns, its only land
        # neighbour a nation diplomacy had deferred and its only other neighbour the sea.
        # The march is now offered alongside the attacks, composed by the same disjoint rule
        # concentration staging uses: it may ride WITH an attack whose commanders, source
        # province and troops it does not touch, and it may never displace one.
        from dominions.agent.tactics.redeploy import propose as redeploy_proposal

        redeploy = redeploy_proposal(obs, ctx, self)
        if redeploy is not None:
            if not chosen:
                chosen.append(redeploy)
            else:
                from dominions.agent.tactics.disjoint_plans import with_disjoint_staging

                composed = with_disjoint_staging(obs, redeploy, chosen)
                # `with_disjoint_staging` returns `combined + [staging] + attacks`; with no
                # combination it would put the bare march first and lose the attacks, so the
                # composition is adopted only when it actually produced one.
                if len(composed) > len(chosen) + 1:
                    chosen = composed
        from dominions.agent.execution_monitor import repeats_stalled_move

        reviews = ctx.features.get('stalled_moves') or []
        feasible = []
        for alternative in chosen:
            if any(repeats_stalled_move(order, obs, reviews) for order in alternative.orders):
                dropped.append(Reason('execution recovery', {'plan': alternative.plan},
                                      'whole coupled plan deferred after repeated stationary movement'))
            else:
                feasible.append(alternative)
        chosen = feasible
        chosen.append(Alternative(plan="hold" if not chosen else "hold instead", score=0.0, trace=dropped))
        # UNREST (user 2026-09-15: "when conquering a province, we need to make sure it has 10
        # or so unrest resolved", widened the same day to any province worth policing). A
        # province holds on DEFEND by default, which the manual says reduces no unrest at all,
        # while the unrest taxes its income every turn -- whether it came from a capture, a spy,
        # a blood hunt or a hostile global. Whichever commanders an alternative does NOT march
        # police the best-priced unsettled province instead, on every alternative, a march or a
        # hold alike, exactly as scouting rides along below. Every owned province is PRICED
        # either way and published as `belief_unrest_patrol`, so what a patrol was worth can be
        # read back and weighed against a gold-priced alternative.
        from dominions.agent import unrest_patrol

        patrol_rows, patrol_refusals, patrol_priced = unrest_patrol.candidates(obs, ctx, store)
        patrol_ordered: dict[int, list[int]] = {}
        for index, alt in enumerate(chosen):
            patrol_orders, patrol_trace, ordered = unrest_patrol.orders(obs, ctx, patrol_rows, alt.orders)
            alt.orders.extend(patrol_orders)
            alt.trace.extend(patrol_trace)
            if index == 0:      # what fast mode submits is what the belief row records
                patrol_ordered = ordered
        if patrol_refusals:
            chosen[-1].trace.extend(patrol_refusals)
        unrest_patrol.record(store, obs, patrol_priced, patrol_ordered)
        ctx.features["unrest_patrol_value"] = {"turn": obs.turn, "rows": patrol_priced}
        # SCOUTING (user 2026-09-05): every turn, each stealthy commander sneaks a step toward the
        # intel side's best unresolved gap -- on every alternative, a march or a hold alike
        from dominions.agent.tactics import scouting as _sc
        gaps = ctx.features.get("intel_gaps") or []
        scouts = _sc.scouts_of(obs, ctx.features.get("stealthy_types") or set())
        gaps = _sc.reconnaissance_gaps(obs, ctx, gaps, scouts, store=store)
        sneaks = _sc.scout_orders(obs, ctx, gaps, scouts)
        sneaks = [o for o in sneaks if not repeats_stalled_move(o, obs, reviews)]
        for alt in chosen:
            diagnostic = ctx.features.get('breakout_diagnostic')
            if diagnostic is not None:
                from copy import deepcopy
                alt.trace.append(Reason('breakout assessment', None, deepcopy(diagnostic)))
            marching = {o.commander_iid for o in alt.orders}
            alt.orders.extend(o for o in sneaks if o.commander_iid not in marching)
            if sneaks:
                alt.trace.append(Reason("scouting", {"gaps": [(g["province"], g["score"], g["why"]) for g in gaps[:3]]},
                                        [f"{o.commander_iid}->{o.args.get('destination', 'hide')}" for o in sneaks]))
        # PROBE ATTACK (user direction 2026-09-18): a fight we LOSE still reports the real
        # enemy garrison, so one cheap expendable commander is spent to learn what is really
        # standing on a high-value province our beliefs cannot price. Deliberately LAST, and
        # deliberately a ride-along like scouting above: it only ever uses a commander this
        # turn's plan left idle, so it can never displace a real winnable priced attack. The
        # safety rule -- "only a province we are already at war with or an independent, never
        # a neutral" -- is enforced where the candidates are BUILT (tactics/probe_attack.py).
        from dominions.agent.tactics import probe_attack as _probe

        probe_rows, probe_trace = _probe.candidates(obs, ctx, store)
        ctx.features["probe_attack"] = {
            "turn": obs.turn, "probes_per_turn": _probe.PROBES_PER_TURN,
            "max_probe_gold": _probe.PROBE_MAX_GOLD, "low_confidence": _probe.LOW_CONFIDENCE,
            "candidates": [{k: r[k] for k in ("province", "owner", "permission", "value_gold",
                                              "why_confidence", "why_value")} for r in probe_rows],
            "basis": "belief_province_owner x the political war gate x belief_indep/"
                     "belief_national_garrison confidence x belief_province_value/belief_throne; "
                     "reconnaissance only -- no attack gate relaxed",
        }
        for alt in chosen:
            probes, more = _probe.orders(obs, ctx, probe_rows,
                                         {o.commander_iid for o in alt.orders})
            probes = [o for o in probes if not repeats_stalled_move(o, obs, reviews)]
            alt.orders.extend(probes)
            alt.trace.extend(more)
        if probe_trace:
            chosen[-1].trace.extend(probe_trace)
        # A redeploy is a march, not an attack: it must not read as `expanding`, and it must
        # not reset the holding streak that let it fire -- otherwise a stuck army would take
        # one step per IDLE_TURNS turns instead of walking.
        marching = sum(alt.features.get("mission") == "redeploy"
                       or (alt.features.get("staging") or {}).get("mission") == "redeploy"
                       for alt in chosen)
        summary = (f"{len(chosen) - 1 - marching} attack(s) with ratio>={self.min_ratio}, p>={self.threshold} and ev>={self.ev_floor:.0f} of {len(options)} option(s); "
                   f"{unpriced} unpriced; politics forbids {', '.join(forbidden) if forbidden else 'none'}")
        return self.result(*chosen, summary=summary,
                           stance="expanding" if len(chosen) - marching > 1 else "holding")


def unsupported_outnumbered(option, garrison, min_ratio):
    """Provisional risk gate; it is not a calibrated probability correction."""
    ratio = option.get("ratio")
    return (option.get("owner_est") == 0 and ratio is not None
            and ratio < min(min_ratio, 0.5)
            and garrison.get("prior_n") == 0)
