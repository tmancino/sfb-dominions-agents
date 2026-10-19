#!/usr/bin/env python3
"""The `Decider` interface every lane implementation shares, `DeterministicDecider`
as the safe hand-rules base, and one trivial concrete deterministic decider per
lane -- enough for a complete, legal, isolated turn with zero learning (plan
section 2's P0 gate: "All lanes deterministic = a full, legal, isolated turn played
end-to-end").

None of these are meant to play WELL. `EconomyDecider` recruits the cheapest
available unit; `MilitaryDecider` holds; `MagicDecider` sets a fixed research
school. Each is later swapped, per-lane, for an `LLMDecider`/`LearnedDecider`
without anything else in the harness moving -- that swap is the whole point of the
lane/`Decider` split (plan section 2).
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from dominions.agent import recruit_mix as RM
from dominions.agent.types import (
    Alternative,
    Lane,
    LaneResult,
    Observation,
    Proposal,
    ProposedOrder,
    Reason,
    TurnContext,
)


@runtime_checkable
class Decider(Protocol):
    """LLM-agnostic, ML-agnostic: any object with a `lane` and this `decide`
    signature can serve a lane, whether it is a hand rule, a trained net, or a
    tool-calling LLM behind a provider shim (plan section 2)."""

    lane: Lane

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult: ...


class DeterministicDecider:
    #: registry observable names this decider reads (agent/obs_registry.py); the dot refuses
    #: to compose a decider whose needs are not wired. The P0 placeholders read units only.
    needs: tuple[str, ...] = ("unit.own",)
    """Base for a hand-rules decider: no learned weights, no LLM call, the same
    output for the same `(obs, ctx)` every time. The safe default for a lane
    until it is swapped for something that plays better."""

    lane: Lane
    name: str = "deterministic"

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:  # pragma: no cover
        raise NotImplementedError

    def result(
        self,
        *alternatives: Alternative,
        summary: str = "",
        stance: str | None = None,
        cost: dict | None = None,
    ) -> LaneResult:
        """A `LaneResult` carrying a ranked `Proposal` (first alternative = this
        decider's own choice), so fast mode submits `alternatives[0]` and
        deliberate mode can see every alternative. Any decider -- rules, net,
        search, language model -- returns the same shape."""
        proposal = Proposal(alternatives=list(alternatives), summary=summary, cost=dict(cost or {}))
        top = proposal.top
        return LaneResult(
            lane=self.lane,
            decider=self.name,
            plan=top.plan if top else summary,
            stance=stance,
            proposal=proposal,
        )


class PerceptionDecider(DeterministicDecider):
    """Summarises the legal observation into a short plan string and a `ctx`
    feature later lanes can read -- no orders of its own."""

    lane = Lane.PERCEPTION
    name = "perception.summary"

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        summary = f"turn {obs.turn}: {len(obs.commanders)} commander(s), {len(obs.units)} unit(s)"
        ctx.features["perception_summary"] = summary
        return self.result(
            Alternative(
                plan=summary,
                features={
                    "commanders": len(obs.commanders),
                    "units": len(obs.units),
                    "turns_seen": len(ctx.history) + 1,
                },
            ),
            summary=summary,
        )


class StrategyDecider(DeterministicDecider):
    """A fixed stance -- "expand" -- until a corpus-grounded `LLMDecider` (plan
    section 7) reads the board and picks one instead."""

    lane = Lane.STRATEGY
    name = "strategy.default_expand"
    STANCE = "expand"

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        return self.result(
            Alternative(plan=f"default stance: {self.STANCE}", horizon=5),
            summary="a fixed expand stance until a strategist reads the board",
            stance=self.STANCE,
        )


def _bordering_nations(obs) -> set[int]:
    """Nations owning a province adjacent to one of ours, as observed THIS turn.

    Our own border is the one part of the map we always see. An empty set means the
    observation carried no neighbour or owner data at all, and the caller then keeps
    its previous behaviour rather than acting on an absence.
    """
    provinces = list(getattr(obs, "provinces", ()) or ())
    us = getattr(obs, "nation_id", None)
    owners = {p.get("province_id"): p.get("owner") for p in provinces
              if p.get("province_id") is not None}
    mine = {p.get("province_id") for p in provinces if p.get("owner") == us}
    border: set[int] = set()
    for province in provinces:
        if province.get("province_id") not in mine:
            continue
        for neighbour in province.get("neighbours") or ():
            owner = owners.get(neighbour)
            if isinstance(owner, int) and owner not in (0, us):
                border.add(owner)
    return border


def _concentration_front(focus, hostilities, obs=None) -> int | None:
    """The ONE war we keep fighting offensively when we are overextended.

    The standing focus if it is a nation actually fighting us; otherwise the attacker
    we have been fighting longest (`first_seen`), because the war we are already in is
    the war we finish -- the same doctrine `war_focus.select_focus` applies to the wars
    we choose. None when nobody is fighting us.

    A FRONT WE CANNOT REACH IS NOT A FRONT. This list is the political gate the military
    lane reads, so naming a nation whose territory does not touch ours forbids every
    attack we could actually make. Measured in `v12-round19/g000` (MA Ulm, read-only):
    from turn 94 the front was nation 58 -- one province, no shared border, and zero
    priced attack options from turn 100 on -- while nation 78 supplied 743 options and
    nation 63 another 110 over turns 94-121. The empire launched its last attack on turn
    90 and none in the 31 turns that followed. Among the nations fighting us, one whose
    provinces touch ours is therefore preferred; the longest-standing rule then decides
    between them, and it still decides alone when the observation shows no border at all.
    """
    fighting = {int(n): v for n, v in hostilities.items()}
    if not fighting:
        return None
    reachable = fighting.keys() & _bordering_nations(obs) if obs is not None else set()
    candidates = {n: v for n, v in fighting.items() if n in reachable} or fighting
    if focus is not None and int(focus) in candidates:
        return int(focus)
    return min(candidates, key=lambda n: (candidates[n].get("first_seen", 0), n))


def _peace_queue(held, state, hostilities) -> list[int]:
    """The held fronts in the order we sue for peace in them.

    The engine carries ONE diplomatic emissary at a time ("A diplomatic emissary was
    sent last month, we are currently waiting for him to return" -- the engine's own
    string), so this is a QUEUE and not a score: the caller asks the head of it and
    leaves the rest for the turns that follow.

    The order is the user's rule read literally, and uses only facts already recorded:

    1. **A war we never chose comes first** (`overextension.Assessment.unchosen`: a
       nation is fighting us and we never declared war on it). Those are the wars the
       de-escalation rule exists for; a war we started is ours to finish or to lose.
    2. **Then the war that has stood longest**, by the turn we first saw that nation
       take a province from us (`hostilities[n]["first_seen"]`) -- the burden we have
       carried longest, and the same witness `_concentration_front` already ranks by.
    3. Nation id, so the order is deterministic.

    No weight is invented here, because no evidence for one exists yet: no finished
    game on this box ever sent a proposal, so nothing measures which front is cheapest
    to buy out. That is a real gap, and it is named rather than papered over with a
    number (`documents/diplomacy-and-treaties.md`).
    """
    unchosen = {int(n) for n in state.unchosen}
    seen = {int(n): v for n, v in hostilities.items()}
    return sorted(held, key=lambda n: (0 if n in unchosen else 1,
                                       seen.get(n, {}).get("first_seen", 0), n))


class DiplomacyDecider(DeterministicDecider):
    """Recognize observed conflicts involving our forces; proximity alone is not war.

    It also holds the war DOWN to one chosen enemy at a time (`agent/war_focus.py`):
    nations that attack us are always at war with us, but of the nations the strategy
    route and the throne planner merely WANT a war with, only the standing focus is
    declared. The focus is sticky -- re-examined on a real event (the focus eliminated,
    the plan no longer naming it, or a newly observed war between two other nations),
    never every turn. `concentrate=False` restores the previous declare-them-all
    behaviour for an A/B.

    It also refuses to make a bad situation worse (`agent/overextension.py`): once two
    or more nations are actually fighting us and our own province and dominion trends
    say we are NOT clearly winning, no new elective war is declared, and the political
    gate the military lane reads (`features["war"]`) narrows to the single front we
    concentrate on -- every other attacker is held, not attacked. Defence is untouched:
    it never consulted that gate. `deescalate=False` restores the previous behaviour
    for an A/B.

    And it ASKS. Holding a front is half the response; the other half is offering the
    nation we are holding a way out. `propose_non_aggression_pact` is the real client
    order (`formats/diplomatic_missive.py`), and it is offered only to a nation that is
    ACTUALLY FIGHTING US -- which is the contact the engine's dialog requires, since a
    nation we have never met cannot be attacking us. `sue_for_peace=False` restores the
    silent hold for an A/B.

    It asks ONE nation per turn, because the engine carries one emissary at a time
    ("A diplomatic emissary was sent last month, we are currently waiting for him to
    return"). `_peace_queue` decides which: a war we never chose before a war we
    declared, then the one that has stood against us longest. And it listens for the
    answer -- a nation the engine reported as DECLINING (`belief_peace_offer`, written
    by `agent/beliefs/peace_offers.py`) is not asked again on this spell, and one that
    ACCEPTED is bound by the `belief_relation` veto above.

    And it can CHANGE ITS MIND, which it never could before. A pact used to be forever:
    written once, never revisited, and the partner could hold priced, undefended ground
    inside our reach for the rest of the game (measured: `arena/campaign_autopsy.pact_cost`,
    PR #1507). `agent/pact_review.py` now prices every standing pact against that same
    ground each turn -- but a pact is a FRONT WE ARE NOT FIGHTING, and priced ground alone is
    not worth spending it, so the cancel is gated on the user's two cases
    (`pact_review.break_justification`): the partner holds a throne our own point plan needs,
    or a third empire is already taking them apart. Measured over batches v12-round38..40,
    that refuses 14 of the 15 declarations this lane really sent against a pact partner.
    When a pact does stop earning its veto this lane sends the real
    "Declare War" missive (`formats/diplomatic_missive.append_war_declaration`, captured
    off the client 2026-09-18) -- which in Dominions IS the cancel; the dialog offers no
    other verb to a pact partner. The veto does not lift the moment we declare: the pact's
    own notice period runs first (`NAP-3` on the game this was captured from) and
    `pact_review.pact_binds` keeps every war gate closed until it has. Afterwards the
    nation is an ordinary neighbour again -- it can be fought, and if it later fights us
    the peace queue above can offer it a pact again, so the whole cycle can run more than
    once in a game. `revisit_pacts=False` restores the permanent pact for an A/B.

    And in an EARLY-GAME war it asks EVERYONE. Both paths above speak only to a nation that
    is already fighting us, and only while overextended, so a game carrying a single early war
    proposed nothing at all -- `v12-round22/g000` entered a war on turn 13 and by turn 43 had
    not written one `propose_non_aggression_pact` order. `agent/early_outreach.py` carries the
    user's rule ("in an early game war, seek NAPs with all other players"), the measured window
    it applies in (turn <= 35, the median turn the first war reaches us over 61 recorded V12
    games) and the real engine evidence that the old contact worry was unfounded: 18 proposals
    hosted against the live engine, to belligerents and to nations never met alike, and all 18
    answered. It still spends ONE emissary a turn, never asks the same nation twice (a refusal
    really costs `Dominion -1`), and stops speaking the moment the window closes.
    `early_outreach=False` restores the belligerent-only behaviour for an A/B.

    And A LIVE PACT IS NOT A WAR. `features["war"]` -- the political gate `military.at_war_with`
    puts before every attack -- is built from `hostilities` + `declared_wars`, memory that is
    only ever added to, so a nation that fought us once stayed in it even after the engine
    ACCEPTED a pact with it (`v12-round35/g002`: fought turn 38, pact accepted turn 41, still
    named a war afterwards; 28 pairs and 416 such turn-rows over 25 recorded games). The list is
    now filtered through `pact_review.pact_vetoes_war` -- the same `pact_binds` the elective-war
    vetoes above already trust, notice period included -- so a pact we have declared war on
    keeps its veto only while the countdown runs, and a partner fighting us THIS turn has broken
    the pact in fact and stays in the list.
    """

    lane = Lane.DIPLOMACY
    name = "diplomacy.observed_hostilities"

    def __init__(self, concentrate: bool = True, deescalate: bool = True,
                 sue_for_peace: bool = True, revisit_pacts: bool = True,
                 early_outreach: bool = True):
        if type(concentrate) is not bool:
            raise ValueError("concentrate must be a bool")
        if type(deescalate) is not bool:
            raise ValueError("deescalate must be a bool")
        if type(sue_for_peace) is not bool:
            raise ValueError("sue_for_peace must be a bool")
        if type(revisit_pacts) is not bool:
            raise ValueError("revisit_pacts must be a bool")
        if type(early_outreach) is not bool:
            raise ValueError("early_outreach must be a bool")
        self.concentrate = concentrate
        self.deescalate = deescalate
        self.sue_for_peace = sue_for_peace
        self.revisit_pacts = revisit_pacts
        self.early_outreach = early_outreach

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        from dominions.agent import early_outreach, overextension, pact_review, war_focus
        from dominions.agent.war_completion import reconcile

        eliminated = reconcile(obs, ctx)
        memory = ctx.remember(self.lane)
        hostilities = dict(memory.get("hostilities") or {})
        known_nations = ({int(n) for n in obs.gods} | {int(n) for n in obs.nation_scores}) - eliminated
        previous_own = set(memory.get("owned_provinces") or [])
        if memory.get("ownership_turn") == obs.turn - 1:
            for province in obs.provinces:
                nation = province.get("owner")
                if (
                    province["province_id"] not in previous_own
                    or nation == obs.nation_id
                    or nation not in known_nations
                ):
                    continue
                key = str(nation)
                previous = hostilities.get(key, {})
                hostilities[key] = {
                    "first_seen": previous.get("first_seen", obs.turn),
                    "last_seen": obs.turn,
                    "province": province["province_id"],
                    "basis": "observed ownership changed from us to this nation",
                }
        # Wars between two OTHER nations, read from the same observations (and the same
        # one-turn freshness rule) before this turn's owners overwrite last turn's.
        third_party = war_focus.observe_third_party_wars(obs, memory, known_nations)
        memory["owned_provinces"] = [
            p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id
        ]
        memory["ownership_turn"] = obs.turn
        replay_contexts = {}
        for message in obs.messages:
            replay = (message.get("battle_summary") or {}).get("replay") or {}
            if replay:
                replay_contexts.setdefault(replay.get("province_id"), []).append(replay)
        for battle in obs.battles:
            contexts = replay_contexts.get(battle.get("province"), [])
            field_opponents = set()
            for replay in contexts:
                participants = {replay.get("attacker_nation"), replay.get("defender_nation")}
                if replay.get("version") == 4 and replay.get("mode") == 2 and obs.nation_id in participants:
                    field_opponents.update(participants - {obs.nation_id})
            sides = {int(n): count for n, count in (battle.get("sides") or {}).items()}
            if not sides.get(obs.nation_id, 0):
                continue
            for nation, count in sides.items():
                if nation not in known_nations or nation == obs.nation_id or not count:
                    continue
                if contexts and nation not in field_opponents:
                    continue  # scout discovery, arena and unknown contexts are not open warfare
                key = str(nation)
                previous = hostilities.get(key, {})
                hostilities[key] = {
                    "first_seen": previous.get("first_seen", obs.turn),
                    "last_seen": obs.turn,
                    "province": battle.get("province"),
                    "basis": "observed battle involving our forces",
                }
        memory["hostilities"] = hostilities
        # Declarations persist separately from evidence of enemy attacks.
        declared = dict(memory.get('declared_wars') or {})
        store = ctx.features.get("beliefs")
        trajectory = ctx.features.get("trajectory") or {}
        target = trajectory.get("target")
        from dominions.agent.route_contract import route_kind
        route, route_target = route_kind(trajectory.get("route"))
        if target is None:
            target = route_target
        planned = []
        #: (nation, objective) pairs the PLAN wants a war with this turn, before the
        #: one-war-at-a-time filter below. A nation already fighting us is never in
        #: here: that hostility is a fact, recorded above, not an elective choice.
        elective: list[tuple[int, dict]] = []
        if (
            target in known_nations
            and target != obs.nation_id
            and route in {"conquer", "deny"}
            and route_target == target
        ):
            if not pact_review.pact_binds(
                store, obs.nation_id, target,
                cancellations=memory.get("pact_cancellations"), turn=obs.turn
            ):
                elective.append((target, {'turn': obs.turn,
                                          'objective': 'eliminate opponent'}))
        # The unified throne planner can name several independent foreign
        # throne owners in one turn.  Consume only explicit war actions here;
        # claim/defend/encircle remain available to their downstream lanes and
        # must not be turned into blanket declarations.  Existing NAP/peace
        # evidence still vetoes a declaration.
        portfolio = ctx.features.get("throne_portfolio") or {}
        for action in portfolio.get("diplomacy", ()) if isinstance(portfolio, dict) and portfolio.get("turn") == obs.turn else ():
            if not isinstance(action, dict) or action.get("stance") != "war":
                continue
            try:
                portfolio_target = int(action.get("nation"))
            except (TypeError, ValueError):
                continue
            if portfolio_target not in known_nations or portfolio_target == obs.nation_id:
                continue
            if pact_review.pact_binds(
                store, obs.nation_id, portfolio_target,
                cancellations=memory.get("pact_cancellations"), turn=obs.turn
            ):
                continue
            if portfolio_target not in [n for n, _ in elective]:
                elective.append((portfolio_target, {
                    "turn": obs.turn,
                    "objective": action.get("reason") or "throne objective",
                    "goal_provinces": list(action.get("goals") or ()),
                }))
        # ONE war at a time. Every nation the plan named is a candidate; only the focus
        # becomes a declaration, so a second front is never opened while the first is
        # unresolved. An already-declared war and an observed hostility both stand.
        focus, focus_basis = war_focus.select_focus(
            obs, memory, [n for n, _ in elective], hostilities, known_nations, third_party,
            committed=[int(n) for n in declared])
        # ARE WE OVEREXTENDED? Several nations attacking us at once is not a plan we can
        # defer -- it is happening. What we still control is whether we make it worse.
        # `agent/overextension.py` carries the measured thresholds and the evidence.
        province_trend, dominion_trend = overextension.own_trends(store, obs.nation_id, obs.turn)
        front = _concentration_front(focus, hostilities, obs)
        state = overextension.assess(
            [int(n) for n in hostilities], declared, province_trend, dominion_trend,
            focus=front)
        deferred = []
        for nation, objective in elective:
            if (
                self.concentrate
                and nation != focus
                and str(nation) not in hostilities
                and str(nation) not in declared
            ):
                deferred.append(nation)
                continue
            if (
                self.deescalate
                and state.overextended
                and str(nation) not in hostilities
                and str(nation) not in declared
            ):
                # The measured cost of adding a front while already carrying two:
                # -0.72 provinces over the next 20 turns against -0.47 without.
                deferred.append(nation)
                continue
            if nation not in planned:
                planned.append(nation)
            declared.setdefault(str(nation), objective)
        if focus is not None and (memory.get("war_focus") or {}).get("nation") != focus:
            memory["war_focus"] = {"nation": focus, "turn": obs.turn, "basis": focus_basis}
        memory['declared_wars'] = declared
        wars = sorted({int(n) for n in hostilities} | {int(n) for n in declared})
        if self.deescalate and state.overextended:
            # The political gate the military and mercenary lanes read (`at_war_with`)
            # is this list. Overextended, it names only the front we concentrate on:
            # every other attacker is held, never attacked. Defence is unaffected --
            # it never consulted this list.
            wars = [front] if front is not None else []
        # A LIVE PACT IS NOT A WAR. `wars` is built from memory that is only ever added to
        # (`agent/war_completion.reconcile` prunes it for permanent elimination and nothing
        # else), so a nation that fought us once stayed in this list -- the list
        # `military.at_war_with` reads -- even after the engine ACCEPTED a pact with it.
        # Measured in `v12-round35/g002`: nation 80 fought us on turn 38, the engine
        # accepted our pact on turn 41, and 80 was still named a war afterwards; across 25
        # recorded V12 games 28 pairs carry 416 turn-rows of that contradiction. The veto
        # reuses the signal the elective-war paths below already trust
        # (`pact_review.pact_binds`, notice period included), so a pact we have declared war
        # on keeps it only while the countdown runs. A partner fighting us THIS turn has
        # broken the pact in fact and stays in the list: defence is never gated on paper.
        wars = [
            n for n in wars
            if not pact_review.pact_vetoes_war(
                store, obs.nation_id, n,
                cancellations=memory.get("pact_cancellations"), turn=obs.turn,
                fresh_hostility=(hostilities.get(str(n)) or {}).get("last_seen") == obs.turn)
        ]
        # SUE FOR PEACE. The nations we are holding rather than fighting are the ones a
        # pact would actually take off our hands. Every one of them is attacking us, so
        # contact -- the engine's own gate on the missive dialog -- is established fact.
        held = [
            int(n) for n in sorted(hostilities, key=int)
            if int(n) != front and int(n) not in eliminated
        ] if (self.sue_for_peace and self.deescalate and state.overextended) else []
        offered = dict(memory.get("nap_proposals") or {})
        orders = []
        # IS A STANDING PACT STILL WORTH ITS VETO? Until now it always was: the pact was
        # written once and never revisited, and the partner could hold priced, undefended
        # ground inside our reach for the rest of the game. `agent/pact_review.py` runs
        # the same `belief_attack_option` x `belief_relation` join PR #1507 reports, and
        # `formats/diplomatic_missive.append_war_declaration` is the real client order
        # that acts on it -- there is no separate "cancel pact" verb; declaring war IS
        # the cancel. It does not free us to attack at once: the pact's own notice runs
        # first (`NAP-3` on the checkpoint this was captured from), and the veto below
        # stays in force for exactly that long.
        cancellations = dict(memory.get("pact_cancellations") or {})
        pact_reviews = (
            pact_review.review(obs, store, overextended=state.overextended,
                               cancellations=cancellations,
                               # The strategy lane runs first (`agent/context.LANE_ORDER`),
                               # so the throne plan that says which thrones we actually NEED
                               # is already on the blackboard. It is the gate on breaking a
                               # pact at all -- see `pact_review.break_justification`.
                               throne_sequence=ctx.features.get("throne_sequence"))
            if (self.revisit_pacts and store is not None) else []
        )
        for verdict in pact_reviews:
            if not verdict.cancel_worthy:
                continue
            orders.append(ProposedOrder(
                method="declare_war", args={"recipient_nation": verdict.nation}))
            cancellations[str(verdict.nation)] = {
                "turn": obs.turn,
                "hostilities_possible_turn": verdict.hostilities_possible_turn,
                "value_gold": verdict.value_gold,
                "basis": verdict.reason,
            }
            break      # one emissary a month; a declaration spends it
        memory["pact_cancellations"] = cancellations
        # ONE emissary. The engine allows a single missive outstanding at a time --
        # "A diplomatic emissary was sent last month, we are currently waiting for him
        # to return" -- so the two-and-three-at-once offers this lane used to write
        # could never all be delivered. `_peace_queue` puts the wars we did NOT choose
        # first, oldest first, and only the head of that queue is asked this turn; the
        # rest keep their place and are asked on the turns that follow.
        for nation in _peace_queue(held, state, hostilities) if not orders else ():
            if pact_review.pact_binds(store, obs.nation_id, nation,
                                      cancellations=cancellations, turn=obs.turn):
                continue           # already bound: a second offer is noise
            # The engine's own answer, where a tracker recorded one
            # (`agent/beliefs/peace_offers.py`). A nation that DECLINED is not asked
            # again on this spell: the refusal is a fact, not a timeout.
            answer = store.latest("belief_peace_offer", nation=nation) if store else None
            if answer and answer.get("status") == "declined":
                continue
            # Offered ONCE per spell of being a held front, not every turn: re-asking a
            # nation that is still ignoring the first offer spends an order for nothing.
            # Event-driven, so no invented cool-down number -- the offer is repeated only
            # after the nation has stopped being a held front and become one again.
            if str(nation) in offered:
                continue
            orders.append(ProposedOrder(
                method="propose_non_aggression_pact", args={"recipient_nation": nation}))
            offered[str(nation)] = obs.turn
            break
        memory["nap_proposals"] = {k: v for k, v in offered.items() if int(k) in held}
        # AN EARLY-GAME WAR ASKS EVERYONE. The queue above only ever speaks to a nation that
        # is ALREADY FIGHTING US, and only while overextended -- so a game with a single early
        # war sent nothing at all (`v12-round22/g000`: war on turn 13, not one proposal by
        # turn 43). `agent/early_outreach.py` carries the user's rule and the real engine
        # evidence that licenses it: 18 proposals measured against the live engine, to nations
        # at war with us and to nations we had never met, and every one of them answered.
        # `sue_for_peace=False` means this lane asks NOBODY for peace, so it silences this path
        # too -- a switch that stopped one kind of proposal and not the other would be a switch
        # whose name lies. `early_outreach=False` turns off only the broadcast.
        broadcast = dict(memory.get("early_pact_offers") or {})
        for nation in (early_outreach.queue(
            obs.turn, known_nations, hostilities, us=obs.nation_id, eliminated=eliminated,
            bound=[n for n in known_nations
                   if pact_review.pact_binds(store, obs.nation_id, n,
                                             cancellations=cancellations, turn=obs.turn)],
            asked=[n for n in known_nations
                   if str(n) in broadcast or str(n) in offered
                   or early_outreach.already_asked(store, n)],
        ) if (self.early_outreach and self.sue_for_peace and not orders) else ()):
            orders.append(ProposedOrder(
                method="propose_non_aggression_pact", args={"recipient_nation": nation}))
            broadcast[str(nation)] = obs.turn
            break                      # one emissary a month, the same as every path above
        memory["early_pact_offers"] = broadcast
        # The two verbs are counted apart. `peace_offered` is what
        # `agent/beliefs/peace_offers.py` reads to know which nation it is waiting on an
        # answer from, so a declaration of war must never be filed under it.
        peace_offered = sorted(o.args["recipient_nation"] for o in orders
                               if o.method == "propose_non_aggression_pact")
        war_declared = sorted(o.args["recipient_nation"] for o in orders
                              if o.method == "declare_war")
        plan = f"observed conflicts {sorted(hostilities)}; planned conquest {planned}"
        if deferred:
            plan += f"; deferred {sorted(deferred)} to concentrate on {focus}"
        if state.overextended:
            plan += f"; {state.reason}"
        if peace_offered:
            plan += f"; offering a non-aggression pact to {peace_offered}"
        for nation in war_declared:
            row = cancellations.get(str(nation)) or {}
            plan += (f"; cancelling the pact with {nation} -- {row.get('basis', '')}"
                     f" (hostilities from turn {row.get('hostilities_possible_turn')})")
        return self.result(
            Alternative(
                orders=orders,
                plan=plan,
                features={"war": wars, "hostilities": hostilities, "planned_war": planned,
                          'declared_wars': declared, 'war_focus': focus,
                          'war_focus_basis': focus_basis, 'deferred_war': sorted(deferred),
                          'third_party_wars': third_party,
                          'overextension': state.as_feature(),
                          'peace_offered': peace_offered,
                          'war_declared': war_declared,
                          'pact_cancellations': cancellations,
                          'pact_review': [
                              {"nation": v.nation, "value_gold": v.value_gold,
                               "best_p_win": v.best_p_win, "cancel_worthy": v.cancel_worthy,
                               "dominion_turns_to_zero": v.dominion_turns_to_zero,
                               "rival_dominion_ratio": v.rival_dominion_ratio,
                               # The partner's own standing, so a pact partner running away
                               # with the game is on the record of the turn we kept the pact.
                               "partner_leads_provinces": v.partner_threat.leads_provinces,
                               "partner_overtook_this_turn": v.partner_threat.overtook_this_turn,
                               "partner_leads_ascension": v.partner_threat.leads_ascension,
                               "partner_provinces": v.partner_threat.partner_provinces,
                               "partner_points_held": v.partner_threat.partner_points,
                               # The two cases that license spending the front a pact closes,
                               # on the record of every turn a pact was kept or broken.
                               "break_thrones": list(v.justification.throne_provinces),
                               "break_losing_war_with": list(v.justification.losing_war_with),
                               "break_justified": v.justification.justified,
                               "reason": v.reason} for v in pact_reviews]},
            ),
            summary=plan,
            stance="war" if wars else "neutral",
        )


def _mean_troop(ctx) -> float:
    """The mean composite cost of a troop we can recruit (agent/value.py's unit for a soldier)."""
    vals = [
        v
        for uid, v in (ctx.features.get("unit_value") or {}).items()
        if uid not in (ctx.features.get("commander_types") or set())
    ]
    return (sum(vals) / len(vals)) if vals else 25.0


class EconomyDecider(DeterministicDecider):
    """Recruits toward the army the turn's plan needs, inside the gold the allocator
    granted this lane -- not "one cheapest unit a turn", which is what left a
    fourteen-turn game holding one province with 7,000 gold in the bank.

    It CLAIMS first (`claim`, called by the Coordinator before any lane spends): the gold
    to close the gap between the troops we have and the troops the military lane's best
    attack option needs to clear its size floor. Then it spends what it was granted,
    best value first -- the most soldier per gold among the units this nation's fort
    offers (`ctx.features["recruitable"]`, the gamedata oracle's own recruit list).
    """

    lane = Lane.ECONOMY
    name = "economy.recruit_to_plan"

    #: Gold per point of "army" we assume when nothing prices the gap -- deliberately
    #: crude, and replaced the moment the military lane states a force requirement.
    DEFAULT_TARGET_GOLD = 400.0
    #: The military lane's own size floor, so the two agree on what "enough army" means.
    SIZE_FLOOR = 1.2
    #: How deep the fort's recruit queue is kept. Recruitment points are not decoded, so the
    #: lane TOPS UP to this depth from the pending count the .trn carries rather than adding
    #: a fresh batch every turn -- a live game piled 60 a turn onto a queue the fort drained
    #: at ~30 and hung the engine at 252 pending (2026-09-03). GA gene.
    QUEUE_TARGET_DEPTH = 40
    #: A fort produces one commander a turn, so queueing many is waste. GA gene.
    MAX_COMMANDERS_PER_TURN = 2

    def __init__(
        self,
        target_gold: float | None = None,
        queue_target_depth: int | None = None,
        max_commanders_per_turn: int | None = None,
        size_floor: float | None = None,
        prior_weight: float = 0.5,
        commander_backlog_cap: int = 1,
        pd_max: int = 20,
        pd_share: float = 0.15,
        production_resources: float | None = None,
        production_rp: float | None = None,
        experimental_neighbor_resources: float = 0.0,
        fort_provinces_per_fort: int = 6,
        fort_gold_reserve: float = 800,
        fort_coverage_path: Path | None = None,
        targeted_expansion: bool = False,
    ):
        import yaml

        self.targeted_expansion = bool(targeted_expansion)
        self.fort_winner_prior = (
            yaml.safe_load(Path(fort_coverage_path).read_text())
            if fort_coverage_path
            else {"checkpoints": []}
        )
        self.fort_provinces_per_fort = int(fort_provinces_per_fort)
        self.fort_gold_reserve = float(fort_gold_reserve)
        if self.fort_provinces_per_fort < 1 or self.fort_gold_reserve < 0:
            raise ValueError("fort coverage must be positive and reserve nonnegative")
        self.prior_weight = float(prior_weight)
        self.PROVINCE_ROOM = 5  # units a province's queue takes per turn from the mix
        self.COMMANDER_BACKLOG_CAP = int(
            commander_backlog_cap
        )  # LEVER: pending commanders that stop new commander buys
        self.PD_MAX = int(pd_max)  # LEVER: the highest defence level the playbook prices
        self.PRODUCTION_RESOURCES = (
            production_resources  # LEVER: a fort's prior resources a turn (None = module prior)
        )
        # Accepted for coordinate compatibility, but never applied to allocation.
        # Native 6.37 private Newspring probe (2026-09-13): neighbor uplift to450
        # queued13 troops, delivered6 and stranded7. No verified collection cap.
        self.experimental_neighbor_resources = float(experimental_neighbor_resources)
        self.PRODUCTION_RP = production_rp  # LEVER: a fort's prior recruit points a turn
        self.PD_SHARE = float(
            pd_share
        )  # retained tuning surface for compatibility; live PD uses remaining uncommitted gold
        """The four numbers above are LEVERS (autoresearch, 2026-09-05): every overnight round
        found idle gold in 24/24 games with the recruit queue capped at `queue_target_depth`,
        and a lever the dot does not declare is one the loop cannot test. Instance values
        shadow the class defaults, so a dot that says nothing plays exactly as before."""
        if target_gold is not None:
            self.DEFAULT_TARGET_GOLD = float(target_gold)
        if queue_target_depth is not None:
            self.QUEUE_TARGET_DEPTH = int(queue_target_depth)
        if max_commanders_per_turn is not None:
            self.MAX_COMMANDERS_PER_TURN = int(max_commanders_per_turn)
        if size_floor is not None:
            self.SIZE_FLOOR = float(size_floor)

    #: WHICH troops are worth buying, best role first. "The cheapest unit" bought War Dogs --
    #: 7 gold of chaff with 8 hit points -- for every game this agent played, because cheap is
    #: not the same as worth it. A nation pack states its own order; this is Ulm's default.
    #: GA gene (the ordering itself).
    TROOP_PREFERENCE = ("heavy_infantry", "light_infantry", "archer", "cavalry", "militia", "chaff")

    def _publish_fort_capacity_demand(self, obs, ctx, need):
        """Publish current production pressure for the fort investor.

        This is intentionally derived from the native queue observation.  A
        historical fort ratio may be exceeded only when a live recruitment
        queue is occupied and the current force/mage demand still exists.
        Unknown queue state produces no expansion signal.
        """
        from dominions.agent.objective_recruitment import fort_sites
        from dominions.agent.queue_capacity import current_queues

        sites = fort_sites(obs)
        if not sites:
            ctx.features.pop("fort_capacity_demand", None)
            return
        queues = current_queues(obs, ctx.features.get("prepared_recruitment") or {})
        capital = (obs.nation_state or {}).get("capital_id")
        pending_by_site = {}
        for site in sites:
            queue = queues.get(site, queues.get(str(site)))
            if queue is None and site == capital:
                queue = (obs.nation_state or {}).get("recruit_queue")
            pending_by_site[site] = (queue or {}).get("troops") if isinstance(queue, dict) else None

        def positive_demand(value):
            if not isinstance(value, dict):
                return False
            max_recruits = value.get("max_recruits")
            if isinstance(max_recruits, (int, float)) and max_recruits <= 0:
                return False
            for key in ("value", "gold_each", "max_recruits", "quantity", "count"):
                amount = value.get(key)
                if isinstance(amount, (int, float)) and amount > 0:
                    return True
            for key in ("units", "marginal_values"):
                amounts = value.get(key)
                if isinstance(amounts, dict) and any(
                    isinstance(amount, (int, float)) and amount > 0
                    for amount in amounts.values()
                    if not isinstance(amount, (list, tuple, dict))
                ):
                    return True
            return False

        demand = any(positive_demand(row) for row in (ctx.features.get("demand") or {}).values())
        demand = demand or bool(need.get("troops", 0) > 0)
        # A queue that is empty after the resource/RP ceiling was reached is
        # still production constrained.  The proposal records this evidence
        # after each production decision for the next turn; it is never inferred
        # from an empty queue alone.
        pressure = ctx.features.get("fort_capacity_pressure") or {}
        pressure_turn = pressure.get("turn")
        pressure_sites = set(pressure.get("sites") or ())
        pressure_saturated = (
            pressure_turn in {getattr(obs, "turn", None), getattr(obs, "turn", 0) - 1}
            and bool(pressure.get("saturated"))
            and bool(pressure.get("unspent_gold_demand"))
            and bool(set(sites) & pressure_sites)
        )
        queued_sites = {site for site, pending in pending_by_site.items()
                        if isinstance(pending, int) and pending > 0}
        queue_saturated = bool(queued_sites)
        constrained = demand and (queue_saturated or pressure_saturated)
        constrained_sites = sorted(
            (set(sites) & pressure_sites) if pressure_saturated else queued_sites
        )
        site = sites[0]
        pending = pending_by_site[site]
        # ONE RELIEF SITE PER SATURATED SITE, not a constant one. Each site in
        # `constrained_sites` is a production queue we observed standing full, so
        # each is its own bottleneck; asking for a single extra site however many
        # are jammed made the fort target `completed + 1` every turn, and the
        # batch proposer -- built to start several -- was refused after the first
        # with "already meet the target" on every turn of every measured game
        # (board h000 of dominions_ulm_ma.191, 2026-09-16: 39 turns, never two in
        # a turn, three saturated forts, gold for five more). The count is an
        # uncalibrated relief proxy like the rest of this evidence, and it buys
        # nothing on its own: `fort_investment.propose` still funds each site out
        # of surplus gold above the reserve, still caps the target at the number
        # of provinces we own, and still needs a legal site, a free builder and
        # an owned route for every fort in the batch.
        ctx.features["fort_capacity_demand"] = {
            "constrained": constrained,
            "additional_sites": len(constrained_sites) if constrained else 0,
            "basis": ("estimated production resource/RP ceiling with current force demand"
                      if pressure_saturated else
                      "native recruitment queue occupied with current force demand"),
            "turn": getattr(obs, "turn", None),
            "sites": sites,
            "pending_troops": pending,
            "constrained_sites": constrained_sites,
            "capacity_evidence": pressure.get("basis") if pressure_saturated else "current native queue",
        }

    def claim(self, obs: Observation, ctx: TurnContext) -> list:
        """What this lane wants: the gold for the force the plan needs -- TROOPS AND THE
        COMMANDERS TO LEAD THEM. Troops nobody can lead never march, so a claim for soldiers
        alone buys an army that sits in the garrison, which is what the first working games
        did (2026-09-03)."""
        from dominions.agent.allocator import TIER_INFRASTRUCTURE, Claim

        need = self.force_needed(obs, ctx)
        # The army's stated need, published for the fort lane: a fort funded beyond
        # the historical coverage ratio is funded out of what is left AFTER this.
        ctx.features["force_needed"] = {**need, "turn": obs.turn}
        self._publish_fort_capacity_demand(obs, ctx, need)
        claims = (
            [Claim(lane="economy", purpose="keep recruiting", want=self.DEFAULT_TARGET_GOLD)]
            if need["troops"] <= 0 and need["commanders"] <= 0
            else [Claim(lane="economy", purpose=need["purpose"], want=round(need["gold"], 1))]
        )
        if ctx.features.get("gamedata_db") is not None:
            from dominions.agent.recruit_leadership_evidence import build

            ctx.features["recruitment_leadership"] = build(obs, ctx)
        investments = self._fort_investments(obs, ctx)
        ctx.features["fort_investment"] = investments[0] if investments else None
        ctx.features["fort_investments"] = investments
        # One claim per fort, each with its own `fort:<province>` purpose. A
        # single claim funded a single fort however much gold was idle; the
        # treasury then climbed past 20,000 with two forts built in sixty-three
        # turns (measured 2026-09-15).
        for investment in investments:
            claims.append(
                Claim(lane="economy", purpose=investment["purpose"], want=investment["gold"],
                      tier=TIER_INFRASTRUCTURE)
            )
        # A fort recruits troops; recruiting MAGES there also needs a laboratory.
        # The magic lane asks for labs too, but only through a spare mage who
        # must walk to the site, and only out of the fourth-priority magic share
        # -- measured 27 forts to 3-4 labs over a whole game. Ask for the ones a
        # commander already standing in the fort can raise now, on the same
        # purse and in the same priority as the fort that created the need.
        labs = self._lab_investments(obs, ctx, investments)
        ctx.features["lab_investments"] = labs
        for lab in labs:
            claims.append(Claim(lane="economy", purpose=lab["purpose"], want=lab["gold"],
                                tier=TIER_INFRASTRUCTURE))
        options = self._mercenary_options(obs, ctx)
        if options:
            claims.append(self._mercenary_claim(obs, ctx, options[0]["amount"]))
        return claims

    #: How long "early" lasts for the mercenary auction. User direction, 2026-09-16:
    #: "we should favor the first 20 turns if we have the gold". A company is a
    #: pre-built army with its own commander, and it is worth most while our own
    #: recruitment is smallest -- one fort and one turn's income per batch.
    EARLY_MERCENARY_TURNS = 20

    def _mercenary_claim(self, obs, ctx, want):
        """The auction claim, promoted above rank-and-file troops only when paid for.

        `Claim` defaults to `TIER_TROOPS`, so a mercenary company -- a commander and
        his squad, bought whole -- was ranked below the turn's loose soldiers. In the
        first twenty turns, and ONLY while the decoded treasury covers the whole bid
        with the allocator's income reserve still standing, it is served at the
        commander tier instead. Mages and forts (tiers 0 and 1) keep their places
        ahead of it, and a turn where the gold is genuinely tight falls back to the
        default tier rather than starving them.
        """
        from dominions.agent.allocator import (
            DEFAULT_RESERVE,
            GOLD,
            TIER_COMMANDER,
            TIER_TROOPS,
            Claim,
            purse_from,
        )

        tier, basis = TIER_TROOPS, "default tier"
        if obs.turn <= self.EARLY_MERCENARY_TURNS:
            purse = purse_from(ctx.features.get("beliefs"), obs.turn)
            gold, income = purse.get(GOLD), purse.get("income") or 0.0
            spendable = None if gold is None else float(gold) - income * DEFAULT_RESERVE
            if spendable is not None and spendable >= float(want):
                tier, basis = TIER_COMMANDER, "early auction funded from spendable gold"
            else:
                basis = ("early auction, but the treasury is unreadable"
                         if spendable is None else
                         f"early auction beyond spendable gold {spendable:.0f}")
        ctx.features["mercenary_claim_tier"] = {"turn": obs.turn, "want": want,
                                                "tier": tier, "basis": basis}
        return Claim(lane="economy", purpose="mercenary mission", want=want, tier=tier)

    def _fort_investments(self, obs, ctx):
        """Every fort this empire can genuinely start now, best first."""
        from dominions.agent.fort_investment import propose_batch

        return propose_batch(
            obs,
            ctx,
            provinces_per_fort=self.fort_provinces_per_fort,
            gold_reserve=self.fort_gold_reserve,
            winner_prior=self.fort_winner_prior,
        )

    def _lab_investments(self, obs, ctx, fort_investments=()):
        """Every laboratory an on-site commander can raise now, given the forts started."""
        from dominions.agent.lab_investment import propose_batch

        return propose_batch(
            obs,
            ctx,
            gold_reserve=self.fort_gold_reserve,
            committed_gold=sum(float(plan["gold"]) for plan in fort_investments),
            exclude_builders={plan["builder"] for plan in fort_investments},
        )

    @staticmethod
    def _lab_order(investment):
        """Raise the laboratory where the builder stands; otherwise walk him there.

        `build` takes ONLY `building`. An extra `gold_cost` argument -- added to
        help the residual-spend accounting -- made the tool refuse every order
        ("'build' does not take ['gold_cost']") and 18 consecutive turns of a
        stored game re-ordered the same laboratory that never appeared.

        The one-province-a-turn march is the same shape `_fort_order` uses, and
        for the same reason: a fort with nobody standing in it was otherwise
        skipped every turn forever, however much gold was idle.
        """
        path = investment.get("path") or [investment["province"]]
        return (
            ProposedOrder(
                method="build",
                commander_iid=investment["builder"],
                args={"building": "lab"},
            )
            if len(path) == 1
            else ProposedOrder(
                method="move",
                commander_iid=investment["builder"],
                args={"destination": path[1]},
            )
        )

    @staticmethod
    def _fort_order(investment):
        """Start construction where the builder stands; otherwise route it there."""
        return (
            ProposedOrder(
                method="build", commander_iid=investment["builder"], args={"building": "fort"}
            )
            if len(investment["path"]) == 1
            else ProposedOrder(
                method="move",
                commander_iid=investment["builder"],
                args={"destination": investment["path"][1]},
            )
        )

    @staticmethod
    def _mercenary_options(obs, ctx):
        from dominions.agent.mercenary_missions import assess, candidates, investment_options

        missions = assess(obs, ctx, candidates(obs, ctx))
        ctx.features["mercenary_mission_candidates"] = missions
        options = investment_options(obs, ctx, missions)
        ctx.features["mercenary_investment_options"] = [
            {**o, "valuation": o["valuation"].as_dict()} for o in options]
        return options

    # -- how big a force the plan needs, and what it costs ------------------------------
    def force_needed(self, obs: Observation, ctx: TurnContext) -> dict:
        """`{troops, commanders, gold, purpose, capacity}` for the turn's best-priced attack.

        `commanders` is the shortfall in LEADERSHIP expressed in commanders: the troops we
        would hold after buying, minus what our present commanders can still lead, divided by
        what one recruitable commander leads. At Ulm's prices that is ten gold for the right to
        march a hundred more soldiers, so it is nearly always worth buying.
        """
        store = ctx.features.get("beliefs")
        troop_id, troop_cost = self._cheapest(ctx, commanders=False)
        cmd_id, cmd_cost, cmd_leads = self._cheapest_commander(ctx)
        troops_wanted, purpose = 0.0, "keep recruiting"
        if store is not None:
            options = [o for o in store.read("belief_attack_option", turn=obs.turn)
                       if o.get("target_est") and o.get("stack_n")]
            if options:
                worst = max(options, key=lambda o: (o["target_est"] or 0) - (o["stack_n"] or 0))
                shortfall = float(worst["target_est"]) * self.SIZE_FLOOR - float(worst["stack_n"])
                if shortfall > 0:
                    troops_wanted = shortfall
                    purpose = f"army for province {worst['to_province']}"
        from dominions.agent.objective_recruitment import fort_sites, rank_forts
        sites = fort_sites(obs)
        objective_sites = rank_forts(obs, ctx, cmd_id)
        production_site = (objective_sites[0][0] if objective_sites else sites[0] if sites
                           else (getattr(obs, "nation_state", None) or {}).get("capital_id"))
        local_units = [u for u in obs.units
                       if production_site is None or u.get("province") == production_site]
        held = sum(1 for u in local_units if u.get("nation") == obs.nation_id
                   and not u.get("is_commander") and not u.get("is_mount"))
        leadership = ctx.features.get("leadership") or {}
        total_capacity = sum(leadership.get(u.get("type_id"), 0) for u in local_units
                             if u.get("nation") == obs.nation_id and u.get("is_commander"))
        assigned = sum(1 for u in local_units if u.get("nation") == obs.nation_id
                       and not u.get("is_commander") and not u.get("is_mount")
                       and u.get("squad_id") is not None)
        capacity = float(max(0, total_capacity - assigned))
        # Compare all troops to total capacity, not spare capacity which already
        # deducts assigned troops. Mounts follow riders without another slot.
        unled = max(0.0, (held + troops_wanted) - total_capacity)
        commanders_wanted = int(-(-unled // cmd_leads)) if cmd_leads > 0 else 0
        gold = troops_wanted * (troop_cost or 0) + commanders_wanted * (cmd_cost or 0)
        return {"production_site": production_site, "troops": troops_wanted, "commanders": commanders_wanted, "gold": gold, "purpose": purpose,
                "capacity": capacity, "unled": unled, "troop_id": troop_id, "troop_cost": troop_cost,
                "commander_id": cmd_id, "commander_cost": cmd_cost, "commander_leads": cmd_leads}

    def _demand_orders(
        self, ctx: TurnContext, commander_slots: int | None = None
    ) -> tuple[list, list]:
        """Recruit what other lanes DEMANDED and were GRANTED. The church judges dominion and
        signals "two priests"; the economy is the one lane that recruits. A demand whose claim
        was not funded is recorded and not bought -- money is the allocator's call."""
        budget = ctx.features.get("budget")
        orders, trace = [], []
        # the dearest decision first: a demand may carry `value` (gold-eq of what it unblocks,
        # e.g. the scouting playbook's best gap) and the one commander slot goes to the highest
        demands = sorted(
            (ctx.features.get("demand") or {}).items(),
            key=lambda kv: -float(kv[1].get("value") or 0.0),
        )
        from dominions.agent.joint_plans import JointPlan, select

        candidates, capacity, candidate_keys = [], {}, {}
        if commander_slots is not None:
            capacity["commander_slots"] = commander_slots
        for lane, demand in demands:
            if demand.get("value") is None:
                continue  # retain legacy handling for explicitly unscored demands
            currency = f"grant:{lane}:{demand.get('purpose', '')}"
            grant = (
                budget.grants.get((lane, demand.get("purpose", "")), 0.0)
                if budget is not None
                else 0.0
            )
            capacity[currency] = grant
            each = float(demand.get("gold_each") or 0)
            for uid, count in (demand.get("units") or {}).items():
                affordable = min(int(count), int(grant // each)) if each > 0 else 0
                for index in range(
                    min(affordable, commander_slots) if commander_slots is not None else affordable
                ):
                    key = f"{lane}:{uid}:{index}"
                    costs = {currency: each}
                    if commander_slots is not None:
                        costs["commander_slots"] = 1
                    marginal = demand.get("marginal_values", {}).get(uid)
                    candidate_value = float(marginal[index] if marginal is not None
                                            else demand["value"])
                    candidates.append(JointPlan(key, candidate_value, costs))
                    candidate_keys[key] = (lane, uid)
        selected = select(candidates, capacity, score=ctx.features.get("recruitment_bundle_scorer"))
        chosen_counts = {}
        for key in selected["selected"]:
            pair = candidate_keys[key]
            chosen_counts[pair] = chosen_counts.get(pair, 0) + 1
        ctx.features["joint_recruitment"] = {
            **selected,
            "candidates": [{"id": p.id, "value": p.value, "costs": p.costs} for p in candidates],
            "capacities": capacity,
            "scope": "funded commander recruitment; unscored demands handled separately",
        }
        # Execute the selected scored bundle before any unscored requests.
        demands.sort(key=lambda item: item[1].get("value") is None)
        for lane, d in demands:
            granted = (
                budget.grants.get((lane, d.get("purpose", "")), 0.0) if budget is not None else 0.0
            )
            each = float(d.get("gold_each") or 0.0)
            for uid, n in (d.get("units") or {}).items():
                afford = int(granted // each) if each > 0 else 0
                qty = (
                    chosen_counts.get((lane, uid), 0)
                    if d.get("value") is not None
                    else min(int(n), afford)
                )
                if commander_slots is not None:  # one leader/mage in the queue at a time
                    qty = min(qty, commander_slots)
                    commander_slots -= qty
                if qty > 0:
                    # the demanding lane's purpose names the KIND: the church buys faith, magic buys
                    # knowledge; worth = the unit's composite (what the standing counts it at)
                    from dominions.agent import value as V

                    kind = {"church": "faith", "magic": "knowledge"}.get(str(lane), "leader")
                    comp = V.unit_value(ctx, int(uid), default=each)
                    orders.append(
                        ProposedOrder(
                            method="recruit",
                            args={"unit_id": int(uid), "quantity": qty},
                            valuation=V.value(
                                ctx,
                                qty * (comp - each),
                                kind,
                                f"{qty} x {uid} demanded by {lane} ({d.get('purpose', '')}): composite {comp:.0f} minus {each:.0f} gold paid, each",
                                turns=1,
                            ),
                        )
                    )
                    granted -= qty * each
                trace.append(
                    Reason(
                        "demand",
                        {
                            "from": lane,
                            "unit_id": uid,
                            "wanted": n,
                            "granted_gold": granted + qty * each,
                        },
                        f"recruiting {qty}"
                        if qty
                        else (
                            "no commander slot"
                            if afford > 0 and commander_slots == 0
                            else "not funded"
                        ),
                        0.6 if qty else 0.0,
                    )
                )
        return orders, trace

    @staticmethod
    def leadership_spare(obs: Observation, ctx: TurnContext) -> float:
        """How many more troops our present commanders could lead."""
        leadership = ctx.features.get("leadership") or {}
        total = sum(
            leadership.get(u.get("type_id"), 0)
            for u in obs.units
            if u.get("nation") == obs.nation_id and u.get("is_commander")
        )
        led = sum(
            1
            for u in obs.units
            if u.get("nation") == obs.nation_id
            and not u.get("is_commander")
            and not u.get("is_mount")
            and u.get("squad_id") is not None
        )
        return float(max(0, total - led))

    def _rank_troops(self, recruitable: list, ctx: TurnContext) -> list:
        """Recruitable troops, best first: by ROLE preference, then by price within a role.

        The role comes from the tactics `RoleBook` when the turn carries one (the Coordinator
        publishes `roles`); without it the old cheapest-first ordering stands, which is honest
        but buys chaff."""
        roles = ctx.features.get("roles")
        if roles is None:
            return sorted(recruitable, key=lambda pair: pair[1])

        def key(pair):
            role = roles.get(pair[0], "unknown")
            rank = (
                self.TROOP_PREFERENCE.index(role)
                if role in self.TROOP_PREFERENCE
                else len(self.TROOP_PREFERENCE)
            )
            return (rank, pair[1])

        return sorted(recruitable, key=key)

    def _cheapest(self, ctx: TurnContext, commanders: bool) -> tuple[int | None, float | None]:
        types = ctx.features.get("commander_types") or set()
        pool = [
            (uid, cost)
            for uid, cost in (ctx.features.get("recruitable") or [])
            if (uid in types) == commanders
        ]
        if not pool:
            return None, None
        uid, cost = min(pool, key=lambda pair: pair[1])
        return uid, float(cost)

    @staticmethod
    def _current_leader_requests(obs, prior):
        """Refresh request sizes and discover commanderless stacks immediately.

        This detects a definite shortage (no local commander). Typed residual
        capacity at sites with commanders is handled by the assignment/gate path.
        """
        owned = {
            p["province_id"]
            for p in obs.provinces
            if p.get("owner") == obs.nation_id and not p.get("untagged")
        }
        counts = {}
        commanded = set()
        seen = set()
        for unit in obs.units:
            pid = unit.get("province")
            iid = unit.get("instance_id")
            if (
                pid not in owned
                or unit.get("nation") != obs.nation_id
                or unit.get("current_hp", 0) <= 0
                or iid is None
                or iid in seen
            ):
                continue
            seen.add(iid)
            if unit.get("is_commander"):
                commanded.add(pid)
            elif not unit.get("is_mount"):
                counts[pid] = counts.get(pid, 0) + 1
        prior_sites = {int(pid) for pid in prior}
        return {
            pid: count
            for pid, count in counts.items()
            if pid not in commanded or pid in prior_sites
        }

    @staticmethod
    def _refresh_transport_requests(obs, ctx, requests):
        """Retire requests satisfied by current available typed leadership.

        Casters, priests and committed commanders retain their missions. A
        queued recruit alone establishes no present transport capacity.
        """
        if not ctx.features.get("gamedata_db"):
            return requests
        from dominions.agent.deployment_planning import committed_commanders
        from dominions.agent.recruit_leadership_evidence import build

        evidence = build(obs, ctx)
        store = ctx.features.get("beliefs")
        casters = {r["instance_id"] for r in store.read("belief_mage", turn=obs.turn)} if store else set()
        holy = ctx.features.get("holy_types") or set()
        orderable = ctx.features.get("orderable")
        remaining = dict(requests)
        residuals = {}
        for pid in requests:
            demand, capacity = {}, {}
            unknown = False
            busy = committed_commanders(ctx, pid)
            seen = set()
            for unit in obs.units:
                if (unit.get("province") != pid or unit.get("nation") != obs.nation_id
                        or unit.get("current_hp", 0) <= 0 or unit.get("is_mount")):
                    continue
                iid = unit.get("instance_id")
                if iid is None or iid in seen:
                    unknown = True
                    continue
                seen.add(iid)
                if unit.get("is_commander"):
                    if (iid in casters or iid in busy or unit.get("type_id") in holy
                            or (orderable is not None and iid not in orderable)):
                        continue
                    for kind, amount in (evidence["capacities"].get(iid) or {}).items():
                        capacity[kind] = capacity.get(kind, 0) + max(0, amount)
                else:
                    req = evidence["requirements_by_type"].get(unit.get("type_id"))
                    if req is None:
                        unknown = True
                    for kind, amount in (req or {}).items():
                        demand[kind] = demand.get(kind, 0) + amount
            if not unknown:
                residual = {k: max(0, n - capacity.get(k, 0)) for k, n in demand.items()}
                residuals[pid] = residual
                count = sum(residual.values())
                if count:
                    remaining[pid] = count
                else:
                    remaining.pop(pid)
        ctx.features["transport_shortfalls"] = {"turn": obs.turn, "by_province": residuals}
        return remaining

    @staticmethod
    def _local_commander(pool, ctx, granted, obs=None, province=None, *, with_coverage=False,
                         required=None):
        """Prefer capacity compatible with current local troops, within budget.

        Public base capacities are selection estimates; final authorization uses
        the separate current leadership gate. Unknown special restrictions skip.
        """
        leadership = ctx.features.get("leadership") or {}
        demands = {"ordinary": 1}
        capacities = {uid: {"ordinary": value} for uid, value in leadership.items()}
        db = ctx.features.get("gamedata_db")
        if db is not None and obs is not None:
            from pathlib import Path

            from dominions.agent.deployment_planning import _number, _rules

            path = Path(db)
            stat = path.stat()
            rules = _rules(str(path), stat.st_mtime_ns, stat.st_size)
            demands = {}
            for unit in obs.units:
                if (
                    unit.get("province") != province
                    or unit.get("nation") != obs.nation_id
                    or unit.get("current_hp", 0) <= 0
                    or unit.get("is_commander")
                    or unit.get("is_mount")
                ):
                    continue
                rule = rules.get(unit.get("type_id"))
                if rule is None:
                    return None
                kind = (
                    "undead"
                    if any(_number(rule[k]) for k in ("undead", "demon", "almostundead"))
                    else "magic"
                    if _number(rule["magicbeing"])
                    else "ordinary"
                )
                demands[kind] = demands.get(kind, 0) + 1
            if not demands and required is None:
                return None
            capacities = {
                uid: {
                    "ordinary": _number(r["leader"]),
                    "magic": _number(r["magicleader"]),
                    "undead": _number(r["undeadleader"]),
                }
                for uid, r in rules.items()
                if not _number(r["minsizeleader"])
            }
        if required is not None:
            demands = required
        eligible = []
        for uid, cost in pool:
            cap = capacities.get(uid, {})
            coverage = sum(min(count, cap.get(kind, 0)) for kind, count in demands.items())
            relevant_capacity = sum(cap.get(kind, 0) for kind in demands)
            if cost <= granted and coverage > 0:
                eligible.append((uid, cost, coverage, relevant_capacity))
        if not eligible:
            return None
        uid, cost, coverage, capacity = min(eligible, key=lambda row: (-row[2], -row[3], row[1], row[0]))
        return (uid, cost, coverage, capacity) if with_coverage else (uid, cost)

    def _cheapest_commander(self, ctx: TurnContext) -> tuple[int | None, float | None, float]:
        """Prefer greater ordinary leadership, then lower cost; legacy method name.

        Special troop cohorts require the typed leadership authorization gate.
        """
        types = ctx.features.get("commander_types") or set()
        leadership = ctx.features.get("leadership") or {}
        pool = [
            (uid, float(cost), float(leadership.get(uid, 0)))
            for uid, cost in (ctx.features.get("recruitable") or [])
            if uid in types and leadership.get(uid, 0) > 0
        ]
        if not pool:
            return None, None, 0.0
        uid, cost, leads = min(pool, key=lambda t: (-t[2], t[1], t[0]))
        return uid, cost, leads

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        """Reserve auction funding before production, then compare funded bids."""
        from copy import deepcopy
        from dataclasses import replace

        budget = ctx.features.get("budget")
        options = self._mercenary_options(obs, ctx)
        grant = budget.granted("economy", "mercenary mission") if budget is not None else 0
        funded = [o for o in options if o["amount"] <= grant
                  and budget.purse.get("gold") is not None]
        if grant:
            grants = dict(budget.grants)
            grants.pop(("economy", "mercenary mission"), None)
            ctx.features["budget"] = replace(budget, grants=grants)
        try:
            result = self._decide_production(obs, ctx)
        finally:
            if grant:
                ctx.features["budget"] = budget
        if not funded or result.proposal is None:
            return result
        originals = result.proposal.alternatives
        bids = []
        for option in funded:
            for original in originals:
                alternative = deepcopy(original)
                alternative.orders.append(ProposedOrder(
                    method="bid_mercenary", args={"slot": option["slot"],
                        "amount": option["amount"], "province_id": option["arrival_province"]},
                    valuation=option["valuation"]))
                detail = {k: v for k, v in option.items() if k != "valuation"}
                alternative.features["mercenary_investment"] = detail
                alternative.plan = (alternative.plan or "economy") + (
                    f"; bid {option['amount']} for company {option['slot']} "
                    f"at {option['arrival_province']} toward {option['target']}")
                alternative.trace.append(Reason("conditional mercenary investment", detail,
                    "auction success unknown; acquisition and combat rechecked on subsequent turns"))
                bids.append(alternative)
        # Each alternative makes at most one bid. The same grant cannot fund
        # multiple auction slots, and original no-bid plans remain selectable.
        from dominions.agent.economy_value import comparable_scores
        from dominions.agent.investment_selection import rank_production

        alternatives = bids + originals
        scores = comparable_scores(alternatives)
        for i, alternative in enumerate(alternatives):
            alternative.score = scores[i] if scores is not None else None
        result.proposal.alternatives = rank_production(obs, ctx, alternatives)
        result.plan = result.proposal.top.plan
        result.proposal.summary = result.plan
        return result

    def _decide_production(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        if ctx.features.get("gamedata_db") is not None:
            from dominions.agent.commander_point_evidence import build as point_inputs
            from dominions.agent.recruit_leadership_evidence import build

            ctx.features["recruitment_leadership"] = build(obs, ctx)
            ctx.features["commander_recruitment_points"] = point_inputs(obs, ctx)
        investment = ctx.features.get("fort_investment")
        investments = ctx.features.get("fort_investments")
        if investments is None:
            investments = [investment] if investment is not None else []
        budget = ctx.features.get("budget")
        paid = [
            plan
            for plan in investments
            if budget is not None
            and budget.granted("economy", plan["purpose"]) >= plan["gold"]
        ]
        paid_labs = [
            plan
            for plan in (ctx.features.get("lab_investments") or [])
            if budget is not None and budget.granted("economy", plan["purpose"]) >= plan["gold"]
        ]
        funded = bool(paid)
        reserved = funded or bool(paid_labs)
        if reserved:
            # Keep fort and laboratory money out of the recruitment purse.
            # Restore the shared budget before later lanes see it; grants are
            # never mutated in place.
            from dataclasses import replace

            grants = dict(budget.grants)
            for plan in [*paid, *paid_labs]:
                grants.pop(("economy", plan["purpose"]), None)
            ctx.features["budget"] = replace(budget, grants=grants)
        try:
            result = self._propose(obs, ctx)
        finally:
            if reserved:
                ctx.features["budget"] = budget
        # Production publishes capacity pressure after the claim phase. Refresh
        # the candidates so same-turn residual gold can fund a concrete fort.
        current_batch = []
        current = None
        if result.proposal is not None:
            current_batch = self._fort_investments(obs, ctx)
            current = current_batch[0] if current_batch else None
        if funded and result.proposal is not None:
            # Every funded fort whose case still stands after recruitment was
            # priced. One order per turn was the whole ceiling before this.
            started = [plan for plan in paid if plan in current_batch]
            for plan in started:
                order = self._fort_order(plan)
                for alternative in result.proposal.alternatives:
                    alternative.orders.insert(0, order)
                    alternative.features["fort_investment"] = dict(started[0])
                    if len(started) > 1:
                        alternative.features["fort_investments"] = [dict(p) for p in started]
                    alternative.plan = (
                        alternative.plan or "economy"
                    ) + f"; fort investment @{plan['province']}"
                    alternative.trace.append(
                        Reason(
                            "funded fort investment",
                            plan,
                            "start construction"
                            if order.method == "build"
                            else "move selected builder over owned route",
                        )
                    )
            # Sites already started this turn are not offered again below.
            current_batch = [plan for plan in current_batch if plan not in started]
            current = current_batch[0] if current_batch else None

        # If recruitment hit the production ceiling, the same economy grant
        # may still fund a concrete fort start.  Price each alternative from
        # its actual recruit orders; unknown prices do not authorize a build.
        if not funded and result.proposal is not None and current is not None:
            budget_gold = budget.granted("economy") if budget is not None else 0.0
            costs = ctx.features.get("unit_costs") or {}
            for alternative in result.proposal.alternatives:
                spent = 0.0
                priced = True
                for order in alternative.orders:
                    if order.method != "recruit":
                        continue
                    cost = (costs.get(int(order.args.get("unit_id"))) or {}).get("gold")
                    quantity = order.args.get("quantity", 1)
                    if not isinstance(cost, (int, float)) or not isinstance(quantity, int):
                        priced = False
                        break
                    spent += float(cost) * quantity
                if not priced:
                    continue
                # Keep starting sites while the same residual grant still pays
                # for one. Stopping after the first left the rest of the grant
                # idle even with several routed builders standing ready.
                placed = []
                for candidate in current_batch:
                    if any(
                        order.method == "build" and order.commander_iid == candidate["builder"]
                        for order in alternative.orders
                    ):
                        continue
                    if budget_gold - spent < float(candidate["gold"]):
                        break
                    spent += float(candidate["gold"])
                    alternative.orders.insert(0, self._fort_order(candidate))
                    placed.append(candidate)
                    alternative.trace.append(
                        Reason("residual fort investment", candidate,
                               "resource-bound recruitment left a feasible fort order")
                    )
                    alternative.plan = (alternative.plan or "economy") + (
                        f"; residual fort investment @{candidate['province']}")
                if placed:
                    alternative.features["residual_fort_investment"] = dict(placed[0])
                    if len(placed) > 1:
                        alternative.features["residual_fort_investments"] = [
                            dict(p) for p in placed
                        ]

        projects = (obs.nation_state or {}).get("fort_projects") or []
        if projects and result.proposal is not None:
            from dominions.agent.fort_continuation import (
                assess_continuations,
                continuation_orders,
                recovery_candidates,
            )

            available = ctx.features.get("orderable")
            if available is None:
                available = {u["instance_id"] for u in obs.units if u.get("is_commander")}
            prior = [
                o
                for lane, row in ctx.lane_results.items()
                if lane != Lane.ECONOMY
                for o in row.chosen_orders()
            ]
            assessments = assess_continuations(
                obs,
                projects,
                available_builder_ids=set(available),
                recovery_builder_ids=recovery_candidates(obs, ctx),
                current_orders=prior,
                cancelled_builder_ids=ctx.features.get("cancelled_fort_builders", []),
            )
            continuing = continuation_orders(projects, assessments, turn=obs.turn)
            for alternative in result.proposal.alternatives:
                alternative.orders = continuing + alternative.orders
                if continuing:
                    alternative.features["continuing_fort_builders"] = [
                        o.commander_iid for o in continuing
                    ]
                    alternative.plan = (
                        alternative.plan or "economy"
                    ) + "; continue paid fort construction"
                alternative.trace.append(
                    Reason(
                        "current paid fort projects",
                        assessments,
                        "reserve continuing builders before later lane duties",
                    )
                )
        if paid_labs and result.proposal is not None:
            # Re-ask with this turn's committed builders excluded: an on-site
            # commander may since have taken a fort or another lane's duty. Only
            # a site that is STILL a standing lab job with a free commander is
            # ordered, and only if its own grant paid for it.
            current_labs = self._lab_investments(obs, ctx, investments)
            granted = {plan["purpose"] for plan in paid_labs}
            ordered_sites = []
            for plan in current_labs:
                if plan["purpose"] not in granted:
                    continue
                order = self._lab_order(plan)
                ordered_sites.append(plan["province"])
                for alternative in result.proposal.alternatives:
                    if any(
                        o.commander_iid == plan["builder"] and o.method in {"build", "move"}
                        for o in alternative.orders
                    ):
                        continue
                    alternative.orders.insert(0, order)
                    alternative.features.setdefault("lab_investments", []).append(dict(plan))
                    alternative.plan = (
                        alternative.plan or "economy"
                    ) + f"; laboratory @{plan['province']}"
                    alternative.trace.append(
                        Reason(
                            "funded laboratory investment",
                            plan,
                            "owned fort cannot recruit mages without one; "
                            + (
                                "built on the spot"
                                if order.method == "build"
                                else "the nearest free commander walks there to raise it"
                            ),
                        )
                    )
            # The magic lane runs after this one and asks for the same labs
            # through a travelling mage. Two lanes paying 600 gold each for one
            # laboratory is a defect, so name the sites this lane has taken.
            ctx.features["economy_lab_sites"] = sorted(set(ordered_sites))
        # The standalone decider can run without rules; the full coordinator
        # supplies these inputs and also repeats authorization after all lanes.
        if ctx.features.get("gamedata_db") is None and "recruitment_leadership" not in ctx.features:
            return result
        from dominions.agent.recruit_leadership_plan import fit

        prior = [
            order
            for lane, row in ctx.lane_results.items()
            if lane != Lane.ECONOMY
            for order in row.chosen_orders()
        ]
        if result.proposal is None:
            return result
        commanders = set(ctx.features.get("commander_types") or ())
        for alt in result.proposal.alternatives:
            fitted, changes = fit(obs, ctx, alt.orders, prior)
            if not changes:
                continue
            from dominions.agent.prospective_leaders import recover
            fitted, prospective = recover(obs, ctx, fitted, changes, prior, self._local_commander)
            old_features = dict(alt.features)
            old_plan = alt.plan
            alt.orders = fitted
            recruits = [o for o in fitted if o.method == "recruit"]
            troops = sum(
                o.args.get("quantity", 1)
                for o in recruits
                if o.args.get("unit_id") not in commanders
            )
            leaders = sum(
                o.args.get("quantity", 1) for o in recruits if o.args.get("unit_id") in commanders
            )
            alt.score = float(troops + leaders)
            alt.value = None
            alt.features = {
                **{
                    k: v
                    for k, v in old_features.items()
                    if k in ("fort_investment", "continuing_fort_builders", "lab_investments")
                },
                "leadership_limited": True,
                "troops": troops,
                "commanders": leaders,
                "original_proposal": {"plan": old_plan, "features": old_features},
                "quantity_changes": changes,
                "prospective_leaders": prospective,
            }
            alt.plan = "leadership-limited recruitment: " + (
                ", ".join(
                    f"{o.args.get('quantity', 1)} x {o.args['unit_id']} @{o.args.get('province_id', 'capital')}"
                    for o in recruits
                )
                or "hold troop purchases"
            )
            if "fort_investment" in alt.features:
                alt.plan += f"; fort investment @{alt.features['fort_investment']['province']}"
            if alt.features.get("continuing_fort_builders"):
                alt.plan += "; continue paid fort construction"
            alt.trace.append(
                Reason(
                    "current leadership capacity",
                    changes,
                    "fit before submission; final review rechecks later lane commitments",
                )
            )
        from dominions.agent.economy_value import comparable_scores

        scores = comparable_scores(result.proposal.alternatives)
        for index, alternative in enumerate(result.proposal.alternatives):
            alternative.score = scores[index] if scores is not None else None
            alternative.trace.append(
                Reason(
                    "post-feasibility value comparison",
                    None,
                    "gold-equivalent marginal order values; identical unknown orders cancel"
                    if scores is not None
                    else "unshared unknown order values; proposals unranked, original proposal order retained",
                )
            )
        from dominions.agent.investment_selection import rank_production

        result.proposal.alternatives = rank_production(obs, ctx, result.proposal.alternatives)
        top = result.proposal.top
        if top is not None and ctx.features.get("fort_capacity_pressure") is not None:
            # Leadership fitting can remove recruits from the preliminary mix.
            # Recompute from the orders that actually won rather than retaining
            # a capacity claim for purchases which will not be submitted.
            remaining_by_site = {}
            saturated_sites = []
            from dominions.agent.objective_recruitment import fort_sites
            from dominions.agent.tactics import production as _prod

            forts = fort_sites(obs)
            pressure = ctx.features["fort_capacity_pressure"]
            fort_pid = pressure.get("primary_site")
            if fort_pid is None and forts:
                fort_pid = forts[0]
            if not forts or fort_pid not in forts:
                # A stale pressure row must never manufacture a site or make
                # the finalizer index an absent primary fort.
                ctx.features.pop("final_fort_capacity_pressure", None)
                result.plan = result.proposal.top.plan if result.proposal.top else result.plan
                result.proposal.summary = result.plan or result.proposal.summary
                return result
            capital = (obs.nation_state or {}).get("capital_id")
            all_costs = ctx.features.get("unit_costs") or {}
            recruitable = ctx.features.get("recruitable") or []
            troop_pool = [
                (uid, cost) for uid, cost in recruitable
                if uid not in (ctx.features.get("commander_types") or set())
            ]
            for pid in dict.fromkeys(p for p in forts if p is not None):
                site_cap = _prod.capacity(
                    ctx, pid, fort=True, prior_resources=self.PRODUCTION_RESOURCES,
                    prior_rp=self.PRODUCTION_RP, obs=obs,
                    experimental_neighbor_resources=0.0,
                )
                unknown_cost = False
                spent = {resource: 0.0 for resource in ("resources", "rp")}
                for order in top.orders:
                    if order.method != "recruit" or order.args.get("province_id", capital) != pid:
                        continue
                    try:
                        uid = int(order.args["unit_id"])
                        quantity = order.args.get("quantity", 1)
                    except (KeyError, TypeError, ValueError):
                        unknown_cost = True
                        continue
                    costs = all_costs.get(uid, all_costs.get(str(uid)))
                    if not isinstance(quantity, int) or quantity < 0 or not isinstance(costs, dict):
                        unknown_cost = True
                        continue
                    for resource in ("resources", "rp"):
                        value = costs.get(resource)
                        if not isinstance(value, (int, float)) or isinstance(value, bool):
                            unknown_cost = True
                        else:
                            spent[resource] += quantity * float(value)
                remaining = {
                    resource: max(0.0, float(site_cap[resource]) - spent[resource])
                    for resource in ("resources", "rp")
                }
                province_pools = ctx.features.get("province_recruits") or {}
                site_pool = province_pools.get(pid, province_pools.get(str(pid), troop_pool))
                verified_pool = [
                    (uid, cost) for uid, cost in site_pool
                    if uid not in (ctx.features.get("commander_types") or set())
                    and all(isinstance((all_costs.get(uid, all_costs.get(str(uid))) or {}).get(resource), (int, float))
                            for resource in ("resources", "rp"))
                ]
                can_fit = any(all(
                    float((all_costs.get(uid) or {}).get(resource, 0.0)) <= remaining[resource]
                    for resource in ("resources", "rp")
                ) for uid, _cost in verified_pool)
                saturated = (not unknown_cost and not can_fit) if verified_pool else None
                remaining_by_site[str(pid)] = {**remaining, "saturated": saturated}
                if saturated:
                    saturated_sites.append(pid)
            primary_remaining = remaining_by_site[str(fort_pid)]
            recruit_spend = sum(
                int(order.args.get("quantity", 1))
                * float((all_costs.get(int(order.args["unit_id"])) or {}).get("gold", 0.0))
                for order in top.orders if order.method == "recruit"
            )
            ctx.features["final_fort_capacity_pressure"] = {
                "turn": obs.turn,
                "primary_site": fort_pid,
                "sites": saturated_sites,
                "saturated": bool(saturated_sites),
                "unspent_gold_demand": (
                    budget is not None and budget.granted("economy") > recruit_spend
                ),
                "resources_remaining": primary_remaining["resources"],
                "rp_remaining": primary_remaining["rp"],
                "by_site": remaining_by_site,
                "basis": "final selected recruitment resource/RP ceiling by owned fort; base priors and arrival lower bounds, not verified native resource ceilings; unverified neighbor uplift disabled",
            }
            # Feed the final, leadership-fitted evidence back through the live
            # demand producer.  This is the causal handoff consumed by the
            # fort investor; the preliminary pressure remains in the diary for
            # audit, while this field governs same-turn residual investment.
            ctx.features["fort_capacity_pressure"] = dict(ctx.features["final_fort_capacity_pressure"])
            self._publish_fort_capacity_demand(
                obs, ctx,
                self.force_needed(obs, ctx),
            )
            final_batch = self._fort_investments(obs, ctx)
            if final_batch:
                budget_gold = budget.granted("economy") if budget is not None else 0.0
                for alternative in result.proposal.alternatives:
                    spent_gold = 0.0
                    priced = True
                    for order in alternative.orders:
                        if order.method == "recruit":
                            try:
                                uid = int(order.args["unit_id"])
                                quantity = order.args.get("quantity", 1)
                            except (KeyError, TypeError, ValueError):
                                priced = False
                                break
                            costs = all_costs.get(uid, all_costs.get(str(uid)))
                            gold_cost = costs.get("gold") if isinstance(costs, dict) else None
                            if (not isinstance(quantity, int) or quantity < 0
                                    or not isinstance(gold_cost, (int, float))
                                    or isinstance(gold_cost, bool)):
                                priced = False
                                break
                            spent_gold += quantity * float(gold_cost)
                        elif order.method in {"bid_mercenary", "buy_mercenary", "mercenary"}:
                            amount = order.args.get("amount")
                            if not isinstance(amount, (int, float)) or isinstance(amount, bool):
                                priced = False
                                break
                            spent_gold += float(amount)
                        elif order.method in {"move", "set_map_order", "script_spell",
                                              "cast_ritual", "forge", "transfer_gems",
                                              "alchemise"}:
                            # These orders consume commander turns or gems,
                            # which the existing lane fitters validate; they
                            # do not consume this gold grant.
                            continue
                        else:
                            # Never append a fort order around an unpriced
                            # action such as a building or custom purchase.
                            priced = False
                            break
                    if not priced:
                        continue
                    reserved = set(ctx.features.get("reserved_fort_builders") or ())
                    committed = {order.commander_iid for order in alternative.orders}
                    placed = []
                    for current in final_batch:
                        builder = current.get("builder")
                        if builder in committed or builder in reserved:
                            continue
                        if budget_gold - spent_gold < float(current.get("gold", 0)):
                            break
                        spent_gold += float(current.get("gold", 0))
                        committed.add(builder)
                        alternative.orders.insert(0, self._fort_order(current))
                        placed.append(current)
                        alternative.plan = (alternative.plan or "economy") + (
                            f"; final-pressure fort investment @{current['province']}")
                        alternative.trace.append(Reason(
                            "final selected capacity pressure", current,
                            "leadership-fitted recruitment left a feasible fort order"))
                    if placed:
                        alternative.features["final_fort_investment"] = dict(placed[0])
                        if len(placed) > 1:
                            alternative.features["final_fort_investments"] = [
                                dict(p) for p in placed
                            ]
        result.plan = result.proposal.top.plan if result.proposal.top else result.plan
        result.proposal.summary = result.plan or result.proposal.summary
        return result

    @staticmethod
    def _known_empty_forts(forts, queues):
        """Return sites whose current native troop queue is explicitly empty."""
        empty = []
        for pid in forts:
            queue = queues.get(pid, queues.get(str(pid)))
            if isinstance(queue, dict) and queue.get("troops") == 0:
                empty.append(pid)
        return empty

    def _propose(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        from dominions.agent import expansion_forces as EF
        from dominions.agent.queue_capacity import current_queues
        ctx.features["targeted_expansion"] = self.targeted_expansion
        ctx.features.pop("expansion_force_plan", None)
        recruitable = ctx.features.get("recruitable") or []
        if not recruitable:
            return self.result(Alternative(plan="no recruitable units known -- hold"),
                               summary="hold: recruitment menu unknown")
        budget = ctx.features.get("budget")
        # An allocator with no current treasury has refused spending. Preserve
        # that decision; the standalone no-allocator mode is a separate case.
        if budget is not None and budget.purse.get("gold") is None:
            return self.result(Alternative(plan="current treasury unavailable -- hold",
                trace=[Reason("budget", None, "no current treasury; recruitment deferred")]),
                summary="hold: current treasury unavailable")
        granted = budget.granted("economy") if budget is not None else None
        ranked = self._rank_troops(recruitable, ctx)
        # recruit at our own fort province when the observation names one; else the env
        # defaults to it (the untagged capital has no record, the writer finds its queue)
        # the UNTAGGED capital (has_fort, no record) is where the writer recruits by default and
        # cannot be named by id (29 refusals a game when it was, 2026-09-05); name only a
        # tagged fort province
        from dominions.agent.objective_recruitment import fort_sites, rank_forts
        forts = fort_sites(obs)
        objective_forts = rank_forts(obs, ctx, self._cheapest_commander(ctx)[0])
        objective_ids = [pid for pid, _ in objective_forts]
        forts = objective_ids + [pid for pid in forts if pid not in objective_ids]
        # A high value objective can have a known occupied troop queue while a
        # different owned fort is known empty.  Select the first explicitly
        # empty queue so native production capacity at the other site is not
        # discarded.  Unknown queues remain ineligible; this never authorizes
        # queueing past an unobserved native queue.
        queue_snapshot = current_queues(obs, ctx.features.get("prepared_recruitment") or {})
        empty_forts = self._known_empty_forts(forts, queue_snapshot)
        if empty_forts:
            forts = empty_forts + [pid for pid in forts if pid not in empty_forts]
            ctx.features["production_site_selection"] = {
                "turn": obs.turn, "selected": empty_forts[0],
                "basis": "first ranked owned fort with explicitly empty native troop queue",
                "skipped_occupied": [pid for pid in objective_ids if pid not in empty_forts],
            }
        ctx.features["objective_recruitment_sites"] = {
            "turn": obs.turn, "ranked": objective_forts,
            "basis": "legal owned-route hops to current objective staging; not battle odds"}
        fort = {"province_id": forts[0]} if forts else {}
        if granted is None:
            alternatives = [Alternative(
                orders=[ProposedOrder(method="recruit", args={"unit_id": uid, "quantity": 1, **fort})],
                plan=f"recruit unit {uid} (cost {cost})", score=-float(cost),
                features={"unit_id": uid, "cost": cost},
                trace=[Reason("no budget", None, "no allocator this turn -- one unit, the old behaviour")])
                for uid, cost in ranked[:3]]
            return self.result(*alternatives, summary=f"no budget: cheapest of {len(recruitable)} units")
        # PRODUCTION (user 2026-09-05): what the fort can deliver in a turn in resources and
        # recruit points, learned from what it delivered; the mix never queues past it
        from dominions.agent.tactics import production as _prod
        all_costs = ctx.features.get("unit_costs") or {}
        _prod.record(obs, ctx, all_costs)
        fort_pid = forts[0] if forts else None
        cap = _prod.capacity(ctx, fort_pid, fort=True, prior_resources=self.PRODUCTION_RESOURCES, prior_rp=self.PRODUCTION_RP, obs=obs, experimental_neighbor_resources=0.0)
        queue = (obs.nation_state or {}).get("recruit_queue") or {}
        province_queues = queue_snapshot
        site_queue = province_queues.get(fort_pid, province_queues.get(str(fort_pid)))
        if site_queue is None and fort_pid in {None, (obs.nation_state or {}).get("capital_id")}:
            site_queue = queue
        pending = (site_queue or {}).get("troops")
        capital_id = (obs.nation_state or {}).get("capital_id")
        capital_queue = province_queues.get(capital_id, province_queues.get(str(capital_id), queue))
        pending_commanders = capital_queue.get("commanders")
        # NO QUEUE-AHEAD (user 2026-09-05: "you should not queue soldiers ahead of time but do the
        # analysis turn by turn"): soldiers are bought only when the fort's queue is EMPTY, and
        # only what this turn's gold pays. Topping the queue up every turn piled up units the
        # treasury could not pay for. One multi-turn leader or mage may wait in the queue
        # (COMMANDER_BACKLOG_CAP, default 1); nothing else is queued ahead.
        room = RM.affordable_room(granted, recruitable) if type(pending) is int and pending == 0 else 0

        # COMMANDERS FIRST. A commander is a CAPACITY purchase: troops nobody can lead never
        # march; its current menu price pays for additional compatible leadership.
        # Buying soldiers alone is what left earlier games with an army in the garrison.
        need = self.force_needed(obs, ctx)
        from dominions.agent.adaptive_strategy import (
            advance_instance,
            record_instance,
            ulm_expansion_operations,
        )
        expansion_composition = ulm_expansion_operations(obs, ctx, fort_pid, cap)
        expansion_candidates = list(expansion_composition.candidates)
        expansion_plan = expansion_composition.selected_row
        ctx.features["expansion_force_candidates"] = expansion_candidates
        ctx.features["expansion_strategy_operations"] = expansion_composition.operations
        from dominions.agent.types import Lane as _StrategyLane
        graph_memory = ctx.remember(_StrategyLane.ECONOMY).setdefault("strategy_graph_instances", {})
        instance = advance_instance(
            graph_memory.get(expansion_composition.instance.definition_id),
            expansion_composition.instance,
            observed_owners={p["province_id"]: p.get("owner") for p in obs.provinces},
        )
        graph_memory[instance.definition_id] = instance.as_dict()
        ctx.features.setdefault("strategy_graph_instances", {})[
            instance.definition_id
        ] = instance.as_dict()
        record_instance(ctx.features.get("beliefs"), instance)
        if expansion_plan:
            ctx.features["expansion_force_plan"] = expansion_plan
            if expansion_plan["leader_missing"]:
                need = {**need, "commander_id": expansion_plan["leader"],
                        "commander_cost": expansion_plan["leader_gold"],
                        "commanders": 1, "troops": sum(expansion_plan["missing"].values())}
        # ONE leader or mage in the queue at a time, across every lane's demand, the collector's
        # asks and the fort's own commander: the slots left under the cap this turn
        slots = (max(0, self.COMMANDER_BACKLOG_CAP - pending_commanders)
                 if type(pending_commanders) is int and pending_commanders >= 0 else 0)
        from dominions.agent.types import Lane as _Lane
        wanted_at = self._current_leader_requests(
            obs, (ctx.memory.get(_Lane.BATTLE) or {}).get("leaders_wanted_at") or {})
        wanted_at = self._refresh_transport_requests(obs, ctx, wanted_at)
        prov_cmds = ctx.features.get("province_commanders") or {}
        transport_bids = []
        # Typed coverage requires public unit rules. Do not turn an ordinary
        # leadership fallback into an assertion about magic/undead troops.
        if ctx.features.get("gamedata_db"):
            residuals = ctx.features["transport_shortfalls"]["by_province"]
            for pid, count in wanted_at.items():
                if pid not in residuals:
                    continue  # Ambiguous identities or unknown troop requirements.
                pool = prov_cmds.get(pid) or prov_cmds.get(str(pid)) or []
                if pid == capital_id:
                    pool = list(pool) + [(uid, cost) for uid, cost in recruitable
                        if uid in (ctx.features.get("commander_types") or set())]
                selected = self._local_commander(pool, ctx, granted, obs, pid,
                                                  with_coverage=True, required=residuals[pid])
                if selected is None:
                    continue
                uid, cost, coverage, _ = selected
                valuation = RM.leader_valuation(ctx, uid, 1, cost, count,
                                                int(coverage), _mean_troop(ctx))
                transport_bids.append({"turn": obs.turn, "province_id": pid,
                    "unit_id": uid, "gold_each": cost, "value": valuation.value,
                    "valuation": valuation})
        if expansion_plan and expansion_plan["leader_missing"]:
            # Compete for the SAME native site slot as mage/priest demands. Buying
            # the leader only after those demands always lost the slot, so the
            # recipe never reached troop production in native diagnostic games.
            from dominions.agent.expansion_forces import leader_valuation
            valuation = leader_valuation(obs, ctx, expansion_plan)
            if valuation is not None and valuation.value > 0:
                transport_bids.append({"turn": obs.turn, "province_id": fort_pid,
                    "unit_id": expansion_plan["leader"], "gold_each": expansion_plan["leader_gold"],
                    "value": valuation.value, "valuation": valuation})
                expansion_plan["leader_bid"] = valuation.value
        if transport_bids or any("province_ids" in d for d in (ctx.features.get("demand") or {}).values()):
            from dominions.agent.site_recruitment import demand_orders as site_demands
            demand_orders, demand_trace = site_demands(
                obs, ctx, transport_bids=transport_bids, transport_budget=granted)
            joint = ctx.features["joint_site_recruitment"]
            granted -= joint["transport_spent"]
            for pid in joint["transport_provinces"]:
                wanted_at.pop(pid, None)
        else:
            demand_orders, demand_trace = self._demand_orders(ctx, commander_slots=slots)
        slots -= sum(int(o.args.get("quantity", 0)) for o in demand_orders if o.method == "recruit"
                     and o.args.get("province_id", (obs.nation_state or {}).get("capital_id")) == (obs.nation_state or {}).get("capital_id"))
        commander_orders: list[ProposedOrder] = []
        spent = 0.0
        # the collector's ask from last turn: provinces with troops under nobody and no idle
        # leader to send (agent/tactics/collector.py) -- one more commander at the fort each
        # "create a leader AT the province" (user 2026-09-05): the province's own commander
        # type (agent/tactics/poptypes.py) when the roster knows one, one per province per turn
        # (the engine's commander points); what no roster covers asks the fort for one more
        local_orders: list[ProposedOrder] = []
        owned = {p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id}
        capital = (obs.nation_state or {}).get("capital_id")
        # Each province has its own commander capacity. National demand orders
        # currently omit province_id and therefore use the capital queue.
        national_locations = {capital} if capital is not None else {fort_pid}
        occupied_sites = {o.args.get("province_id", capital) for o in demand_orders
                          if o.method == "recruit"}
        for pid in sorted(wanted_at, key=lambda pid: (-wanted_at[pid], int(pid))):
            if int(pid) not in owned or int(pid) in occupied_sites:
                continue
            if province_queues.get(int(pid), province_queues.get(str(pid), {})).get("commanders") != 0:
                continue
            pool = prov_cmds.get(int(pid)) or prov_cmds.get(str(pid))
            if pool:
                selected = self._local_commander(pool, ctx, granted, obs, int(pid))
                if selected is None:
                    continue
                uid, cost = selected
                shares_national_slot = int(pid) in national_locations
                if cost <= granted and (not shares_national_slot or slots > 0):
                    if shares_national_slot:
                        slots -= 1
                    local_orders.append(ProposedOrder(method="recruit", args={"unit_id": uid, "quantity": 1, "province_id": int(pid)},
                                                      valuation=RM.leader_valuation(ctx, uid, 1, cost, int(wanted_at.get(pid) or 0),
                                                                                    int((ctx.features.get("leadership") or {}).get(uid, 40)),
                                                                                    _mean_troop(ctx))))
                    granted -= cost
                    wanted_at.pop(pid)
        # A remote request is not an executable purchase at this fort. Local
        # bids above have a destination and typed coverage; this fallback did
        # not, and repeatedly bought idle leaders for unreachable remote needs.
        ctx.features["pending_transport_requests"] = {
            "turn": obs.turn, "by_province": dict(wanted_at),
            "reason": "requires local recruitment or a compatible dispatch and delivery plan"}
        extra = 0
        if fort_pid in wanted_at and need["commander_id"] is not None and need["commander_cost"]:
            local = self._local_commander(
                [(need["commander_id"], need["commander_cost"])], ctx, granted, obs, fort_pid)
            extra = int(local is not None)
        expansion_leaders = max(0, need["commanders"] - int(pending_commanders)) if objective_forts else 0
        want_commanders = max(expansion_leaders, extra)
        if expansion_plan and expansion_plan["leader_missing"]:
            already_ordered = any(o.method == "recruit" and o.args.get("unit_id") == expansion_plan["leader"]
                and o.args.get("province_id", capital) == fort_pid for o in demand_orders + local_orders)
            want_commanders = 0 if already_ordered else max(want_commanders, 1)
        # THE COMMANDER BACKLOG. The fort delivers about one commander a turn (commander
        # points) and the engine's queue holds at most ten (province_orders.MAX_COMMANDERS_QUEUED);
        # a queue past the cap killed the host ("rcq"). Buy no commander while the backlog
        # is at the cap -- the gold waits, the turn does not die.
        if fort_pid is None or fort_pid == capital or capital is None:
            fort_slots = slots
        else:
            province_queues = current_queues(obs, ctx.features.get("prepared_recruitment") or {})
            fort_queue = province_queues.get(fort_pid, province_queues.get(str(fort_pid), {}))
            queued = fort_queue.get("commanders")
            # A different province has its own backlog. Unknown queue state
            # cannot establish room; local orders already accepted here count.
            local_count = sum(int(o.args.get("quantity", 0)) for o in local_orders + demand_orders
                              if o.method == "recruit" and o.args.get("province_id", capital) == fort_pid)
            fort_slots = (max(0, self.COMMANDER_BACKLOG_CAP - int(queued) - local_count)
                          if isinstance(queued, int) and queued >= 0 else 0)
        if want_commanders and need["commander_id"] is not None and need["commander_cost"]:
            affordable = int(granted // need["commander_cost"])
            buy = min(want_commanders, affordable, self.MAX_COMMANDERS_PER_TURN + extra, fort_slots)
            if buy > 0:
                commander_orders.append(ProposedOrder(
                    method="recruit", args={"unit_id": need["commander_id"], "quantity": buy, **fort},
                    valuation=RM.leader_valuation(ctx, need["commander_id"], buy, need["commander_cost"],
                                                  int(need.get("unled") or need.get("troops") or 0),
                                                  int((ctx.features.get("leadership") or {}).get(need["commander_id"], 40)),
                                                  _mean_troop(ctx))))
                spent = buy * need["commander_cost"]
        commander_orders = local_orders + commander_orders
        # PROVINCE DEFENCE (user 2026-09-05): a priced playbook of its own -- gold only, no
        # resources, fights only where it stands; uses remaining uncommitted gold after named orders
        from dominions.agent.tactics import defense as _pd
        pd_orders, pd_trace, pd_spent = _pd.pd_options(
            obs, ctx, ctx.features.get("beliefs"), pd_max=self.PD_MAX, pd_min=10,
            target_levels=ctx.features.get("pd_targets"),
            gold=max(0.0, granted - spent))
        demand_orders = demand_orders + pd_orders        # beside the demands: a plan text reads commander_orders[0]['quantity']
        demand_trace = demand_trace + pd_trace
        spent += pd_spent
        left = max(0.0, granted - spent)

        alternatives = []
        # THE MIX (user 2026-09-05): spend by role shares from what we expect to fight, anchored
        # on the engine AI's own shares -- the first alternative whenever roles are known. The
        # single-type buys below stay as the next alternatives for the deliberator.
        # the commanders and demands bought above already take their share of the production
        used = {"resources": 0.0, "rp": 0.0}
        for o in demand_orders + commander_orders:
            if o.method == "recruit" and o.args.get("province_id", capital if capital is not None else fort_pid) == fort_pid:
                c = all_costs.get(int(o.args["unit_id"])) or {}
                used["resources"] += float(c.get("resources", 0.0)) * int(o.args.get("quantity", 1))
                used["rp"] += float(c.get("rp", 0.0)) * int(o.args.get("quantity", 1))
        fort_caps = {"resources": max(0.0, cap["resources"] - used["resources"]), "rp": max(0.0, cap["rp"] - used["rp"])}
        roles = ctx.features.get("roles")
        if roles:
            book_role = ctx.features.get("role_book")
            role_of = lambda t: roles.get(t) or (book_role(t) if book_role else "unknown")  # noqa: E731
            profile = RM.threat_profile(obs, ctx, role_of)
            troop_pool = [(uid, cost) for uid, cost in recruitable if uid not in (ctx.features.get("commander_types") or set())]
            shares = RM.target_shares(profile, {roles.get(uid, "unknown") for uid, _ in troop_pool}, prior_weight=self.prior_weight)
            value = ctx.features.get("unit_value") or {}
            have = RM.army_shares(obs, roles)          # the roles we already field: the contract's fit
            existing_value = {}
            for unit in obs.units:
                if (unit.get("nation") != obs.nation_id or unit.get("province") != fort_pid
                        or unit.get("is_commander") or unit.get("is_mount")
                        or not 0 < unit.get("current_hp", 0) < 2000):
                    continue
                role = role_of(unit["type_id"])
                worth = value.get(unit["type_id"], all_costs.get(unit["type_id"], {}).get("gold", 0.0))
                existing_value[role] = existing_value.get(role, 0.0) + worth
            leader_funded = bool(expansion_plan and (not expansion_plan["leader_missing"] or any(
                o.method == "recruit" and o.args.get("unit_id") == expansion_plan["leader"]
                and o.args.get("province_id", capital) == fort_pid
                for o in commander_orders + demand_orders)))
            recipe_recruitment = bool(expansion_plan and leader_funded and expansion_plan["missing"])
            if recipe_recruitment:
                # Native menu gold is authoritative; the public rules supply other currencies.
                expansion_costs = {t: {**all_costs.get(t, {}), "gold": price} for t, price in troop_pool}
                plan_units = EF.purchase(expansion_plan, left, max(0, room), fort_caps, expansion_costs)
                expansion_plan["purchases"] = {t: n for t, n, _ in plan_units}
                expansion_plan["leader_funded"] = True
            else:
                plan_units = RM.allocate(left, troop_pool, roles, shares, max(0, room), start=int(getattr(obs, "turn", 0) or 0), value=value,
                                         caps=fort_caps, costs=all_costs, existing_value=existing_value,
                                         preferred_types=RM.nation_mix_preferences(obs.nation_id, troop_pool))
                if expansion_plan:
                    expansion_plan["leader_funded"] = leader_funded
                    expansion_plan["recruitment_fallback"] = (
                        "recipe complete; continue ordinary production while military evaluates launch"
                        if leader_funded else "recipe leader not funded")
            # province recruits: each owned province spends from what is left, by the same shares
            prov_orders, prov_plan = [], []
            left_after = left - sum(q * c for _, q, c in plan_units)
            for pid, pool in sorted((ctx.features.get("province_recruits") or {}).items()):
                if left_after <= 0:
                    break
                pid = int(pid)
                if recipe_recruitment and pid == fort_pid:
                    continue  # do not refill the completed party with the generic role mix
                if pid not in owned:
                    continue
                local_queue = province_queues.get(pid, province_queues.get(str(pid)))
                if local_queue is None and pid == capital:
                    local_queue = queue
                local_pending = (local_queue or {}).get("troops")
                if type(local_pending) is not int or local_pending != 0:
                    continue
                # A local roster and a national roster spend the SAME province
                # budget. Deduct already planned purchases before allocating it.
                if pid == fort_pid:
                    pcap = dict(fort_caps)
                    for uid, quantity, _ in plan_units:
                        for resource in ("resources", "rp"):
                            pcap[resource] = max(0.0, pcap[resource] - quantity * float(
                                (all_costs.get(uid) or {}).get(resource, 0.0)))
                else:
                    pcap = _prod.capacity(
                        ctx, pid, fort=pid in forts, obs=obs,
                        prior_resources=self.PRODUCTION_RESOURCES if pid in forts else None,
                        prior_rp=self.PRODUCTION_RP if pid in forts else None,
                        experimental_neighbor_resources=0.0,
                    )
                    for order in demand_orders + commander_orders:
                        if order.method != "recruit" or order.args.get("province_id", capital) != pid:
                            continue
                        for resource in ("resources", "rp"):
                            pcap[resource] = max(0.0, pcap[resource] - int(order.args.get("quantity", 1)) * float(
                                (all_costs.get(int(order.args["unit_id"])) or {}).get(resource, 0.0)))
                bought = RM.allocate(left_after, pool, roles, RM.target_shares(profile, {roles.get(u, "unknown") for u, _ in pool},
                                                                                 prior_weight=self.prior_weight),
                                     RM.affordable_room(left_after, pool), start=int(getattr(obs, "turn", 0) or 0), value=value,
                                     caps={"resources": pcap["resources"], "rp": pcap["rp"]}, costs=all_costs,
                                     marginal_value_gate=True,
                                     preferred_types=RM.nation_mix_preferences(obs.nation_id, pool))
                for uid, q, c in bought:
                    prov_orders.append(ProposedOrder(method="recruit", args={"unit_id": uid, "quantity": q, "province_id": pid},
                                                     valuation=RM.valuation_for(ctx, uid, q, c, roles.get(uid, "unknown"), shares, have)))
                    prov_plan.append(f"{q} x {uid} @{pid}")
                    left_after -= q * c
            if plan_units or prov_orders or recipe_recruitment:
                spend_mix = left - left_after
                minimum_resource = min(
                    (float((all_costs.get(uid) or {}).get("resources", 0))
                     for uid, _ in troop_pool
                     if float((all_costs.get(uid) or {}).get("resources", 0)) > 0),
                    default=None,
                )
                # ONLY THE SITE THIS FLAG WAS MEASURED ON. `saturated` below
                # compares the PRIMARY site's own ceiling (`fort_caps`) with the
                # cheapest troop; listing every owned fort under it reported one
                # site's observation as every site's. The fort investor counts
                # each listed site as its own bottleneck and asks for one relief
                # site each, so a list wider than the measurement inflates the
                # ask. The final, per-site record below replaces this one in the
                # same turn; this preliminary row must not overstate while it
                # stands alone.
                pressure_sites = [fort_pid] if fort_pid is not None else []
                ctx.features["fort_capacity_pressure"] = {
                    "turn": obs.turn,
                    "primary_site": fort_pid,
                    "sites": pressure_sites,
                    "saturated": (minimum_resource is not None
                                  and fort_caps["resources"] < minimum_resource),
                    "unspent_gold_demand": left_after > 0,
                    "resources_remaining": fort_caps["resources"],
                    "rp_remaining": fort_caps["rp"],
                    "basis": "pre-feasibility proposal capacity; final selected pressure replaces this",
                }
                # The claim phase ran before production was proposed.  Publish
                # this same-turn native capacity evidence now so the investor
                # can be evaluated by the economy consumer below, rather than
                # waiting for a queue observation on the next turn.
                self._publish_fort_capacity_demand(obs, ctx, need)
                alternatives.append(Alternative(
                    orders=demand_orders + commander_orders + [ProposedOrder(method="recruit", args={"unit_id": uid, "quantity": q, **fort},
                                                                             valuation=RM.valuation_for(ctx, uid, q, c, roles.get(uid, "unknown"), shares, have))
                                                               for uid, q, c in plan_units] + prov_orders,
                    plan="recruit a MIX: " + ", ".join(f"{q} x {uid} ({roles.get(uid, '?')})" for uid, q, _ in plan_units)
                         + (" + provinces " + ", ".join(prov_plan) if prov_plan else "")
                         + f" ({spend_mix + spent:.0f} of {granted:.0f} granted)",
                    score=float(sum(q for _, q, _ in plan_units) + len(prov_orders)) + 0.5,
                    features={"expansion_force_plan": expansion_plan,
                              "mix": {str(uid): q for uid, q, _ in plan_units}, "shares": shares, "spend": spend_mix + spent,
                              "granted": granted, "province_orders": len(prov_orders)},
                    trace=demand_trace + [Reason("grant", {"lane": "economy"}, {"gold": granted}),
                           Reason("threat profile", dict(profile.most_common(6)), "roles we expect to fight, nearest weighted most"),
                           Reason("recruit shares", {"prior_weight": self.prior_weight}, {r: round(v, 2) for r, v in shares.items()}),
                           Reason("production cap", {"province": fort_pid, "basis": cap["basis"]}, fort_caps),
                           Reason("mix", {"room": room}, {str(uid): q for uid, q, _ in plan_units}, weight=float(sum(q for _, q, _ in plan_units)))]))
        for uid, cost in ranked[:3]:
            if uid in (ctx.features.get("commander_types") or set()):
                continue                       # commanders are bought above, by capacity need
            affordable = int(left // cost) if cost > 0 else 0
            single = RM.allocate(left, [(uid, cost)], {uid: "single"}, {"single": 1.0},
                                 max(0, room), caps=fort_caps, costs=all_costs)
            quantity = sum(q for _, q, _ in single)
            if quantity < 1:
                continue
            alternatives.append(Alternative(
                orders=demand_orders + commander_orders + [ProposedOrder(method="recruit",
                                                          args={"unit_id": uid, "quantity": quantity, **fort}, valuation=RM.valuation_for(ctx, uid, quantity, cost, roles.get(uid, "unknown"), shares, have) if roles else None)],
                plan=(f"recruit {len(commander_orders) and commander_orders[0].args['quantity'] or 0} commander(s) "
                      f"and {quantity} x unit {uid} ({quantity * cost + spent:.0f} of {granted:.0f} granted)"),
                score=float(quantity), features={"unit_id": uid, "cost": cost, "quantity": quantity,
                                                 "commanders": commander_orders[0].args["quantity"] if commander_orders else 0,
                                                 "spend": quantity * cost + spent, "granted": granted,
                                                 "leadership_spare": need["capacity"]},
                trace=demand_trace + [Reason("grant", {"lane": "economy"}, {"gold": granted}),
                       Reason("leadership", {"spare": need["capacity"], "commanders_needed": need["commanders"],
                                             "already queued": pending_commanders},
                              {"buying": commander_orders[0].args["quantity"] if commander_orders else 0,
                               "gold": spent}),
                       Reason("queue", {"pending": pending, "bound_basis": "current affordable units; provincial production caps enforced"},
                              {"room": room, "affordable": affordable}),
                       Reason("production cap", {"province": fort_pid, "basis": cap["basis"]},
                              {**fort_caps, "unit_costs": all_costs.get(uid, {}),
                               "remaining": {resource: max(0.0, fort_caps.get(resource, 0) -
                                   quantity * float(all_costs.get(uid, {}).get(resource, 0)))
                                   for resource in ("resources", "rp")}}),
                       Reason("unit", {"unit_id": uid, "cost": cost}, {"quantity": quantity}, weight=float(quantity)),
                       Reason("spend", {"quantity": quantity}, {"gold": quantity * cost, "left": granted - quantity * cost})]))
        if alternatives:
            alternatives.append(Alternative(orders=list(demand_orders)+list(commander_orders), plan="defer troop purchases; retain demand and commander commitments", score=0.0, features={"defer_troops": True}))
        if not alternatives and (commander_orders or demand_orders):
            # nothing left for troops, but the capacity purchase still stands
            return self.result(Alternative(orders=demand_orders + commander_orders,
                                           plan="retain funded demands and commander purchases",
                                           score=1.0,
                                           trace=demand_trace + [Reason("leadership", {"spare": need["capacity"]},
                                                         {"buying": sum(o.args.get("quantity", 0) for o in commander_orders)})]),
                               summary="capacity first: commanders only this turn")
        if not alternatives:
            why = "the queue is full enough" if room <= 0 else "too little for any unit"
            return self.result(Alternative(plan=f"granted {granted:.0f} gold, {why}",
                                           trace=[Reason("grant", None, {"gold": granted}),
                                                  Reason("queue", {"pending": pending}, {"room": room})]),
                               summary=f"granted {granted:.0f} gold: {why}")
        return self.result(*alternatives,
                           summary=f"granted {granted:.0f} gold, {len(alternatives)} option(s) among {len(recruitable)} units")


class MilitaryDecider(DeterministicDecider):
    """v1: hold every commander in place. "Advance toward the nearest enemy
    province" needs a province-adjacency observation the fog layer does not
    expose yet (plan section 4's read-gap backlog) -- holding is the legal, safe
    default until it does, not a placeholder that silently does the wrong thing.
    """

    lane = Lane.MILITARY
    name = "military.hold"

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        return self.result(
            Alternative(plan="hold every commander"),
            summary="no province-adjacency observation yet -- holding is the legal default",
        )


class MagicDecider(DeterministicDecider):
    """Sets a fixed research priority. Ulm is magic-light and Smith-forging
    (plan section 5), so the default school is Construction -- index 3 in
    `DominionsEnv.set_research_priority`'s documented 0=Conjuration..6=Blood
    ordering."""

    lane = Lane.MAGIC
    name = "magic.default_research"
    DEFAULT_SCHOOL = 3  # Construction

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        # The queue PERSISTS across turns: re-proposing a queued school spends an order for a
        # writer refusal every turn ("school 3 (construction) is already queued" -- 13 of 14
        # turns in headless game 21). Ask what is queued and only add what is missing.
        queued = ctx.features.get("research_queue")
        if queued is not None and self.DEFAULT_SCHOOL in queued:
            return self.result(
                Alternative(
                    plan=f"school {self.DEFAULT_SCHOOL} is already queued",
                    trace=[Reason("queue", {"queued": list(queued)}, "nothing to add")],
                ),
                summary="research queue already holds Ulm's line",
            )
        order = ProposedOrder(
            method="set_research_priority", args={"school_id": self.DEFAULT_SCHOOL}
        )
        return self.result(
            Alternative(
                orders=[order],
                plan=f"research priority: school {self.DEFAULT_SCHOOL}",
                horizon=10,
                trace=[
                    Reason(
                        "queue",
                        {"queued": list(queued or [])},
                        f"adding school {self.DEFAULT_SCHOOL}",
                    )
                ],
            ),
            summary="Construction, Ulm's forging line",
        )


class BattleDecider(DeterministicDecider):
    """v1: no pre-battle scripting. An untouched, freshly rebuilt turn already
    hosts as a clean hold (`gym.env._clear_stale_orders`), so proposing nothing
    is a complete, legal contribution, not a gap."""

    lane = Lane.BATTLE
    name = "battle.default"

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        return self.result(
            Alternative(plan="no battle script"),
            summary="a rebuilt turn already hosts as a clean hold",
        )


#: Every pluggable lane's trivial deterministic implementation. SYNTHESIS is
#: deliberately absent -- it is not a lane a caller configures a `Decider` for;
#: it is the Coordinator's own fixed, always-deterministic reconciliation step
#: (`coordinator.Synthesis`).
def _church():
    from dominions.agent.lanes.church import ChurchDecider

    return ChurchDecider


DETERMINISTIC_DECIDERS: dict[Lane, type[DeterministicDecider]] = {
    Lane.PERCEPTION: PerceptionDecider,
    Lane.STRATEGY: StrategyDecider,
    Lane.DIPLOMACY: DiplomacyDecider,
    Lane.ECONOMY: EconomyDecider,
    Lane.CHURCH: _church(),
    Lane.MILITARY: MilitaryDecider,
    Lane.MAGIC: MagicDecider,
    Lane.BATTLE: BattleDecider,
}


def default_deciders() -> dict[Lane, Decider]:
    """One fresh instance of each lane's trivial deterministic decider -- a
    config a `Coordinator` can run out of the box for a complete, legal,
    isolated turn (plan section 2's P0 gate)."""
    return {lane: cls() for lane, cls in DETERMINISTIC_DECIDERS.items()}
