#!/usr/bin/env python3
"""Is this standing pact still worth keeping? -- the one comparison nothing made.

Plain English. Until now a non-aggression pact, once the engine confirmed it, was
permanent. `agent/beliefs/peace_offers.py` wrote the `belief_relation` row and nothing
ever revisited it; `agent/campaign_focus.py` then dropped every frontier province that
nation owned out of our goals for the rest of the game, and `agent/decider.py` vetoed an
elective war on it. The partner could sit in our capital circle holding undefended ground
we had already PRICED, and nothing compared that ground against the pact.

PR #1507 measured exactly that gap (`arena/campaign_autopsy.pact_cost`) and stopped there,
for one honest reason: the harness had no order for breaking a pact. It has one now --
`formats/diplomatic_missive.append_war_declaration`, captured off the real client on
2026-09-18. So this module is the SAME join #1507 reports, now driving a decision.

## The real mechanic this respects

Read off the real client on `checkpoints/g000-turn120-pre-attackbug-fix`:

* The relation screen shows the pact as **`NAP-3`**, tooltipped *"Non-aggression pact
  with this many turns notice before a war can start."* The `N` is a per-pact number and
  this game's is 3.
* The same game's settings screen reads **"Diplomacy is binding"** -- the mode in which
  *"non-aggression pacts cannot be broken without proper warning in advance."*
* With the pact standing, the missive dialog offered **one** verb: *Declare War*. There
  is no separate "cancel pact". Declaring war IS the cancel, and it starts the clock.

So a cancellation is not a free option: it buys ground three turns from now, and for
those three turns we have told the partner we are coming. `NOTICE_TURNS` carries the
measured 3 as the default, and it stays a PARAMETER rather than a constant in the
decision, because the engine carries it per pact and no decoder reads it out of a save
yet. When a future decoder can read the real `N`, pass it.

## What makes a pact cancel-worthy

Nothing new is invented. Every number below is one the harness already computes:

1. **We are not overextended.** `agent/overextension.py` measured it: adding a front while
   already carrying two and not clearly winning costs -0.72 provinces over 20 turns
   against -0.47 without. Cancelling a pact opens a front, so the same gate applies.
2. **Their ground clears our own attack floor.** A `belief_attack_option` row against the
   partner THIS TURN with `p_win >= CONQUEST_PRIORITY_PWIN` (0.80) -- the same floor
   `agent/lanes/military.py` uses to authorise any conquest.
3. **The prize is quoted, not assumed.** That province has a `belief_province_value`
   row, so the gain is in gold, the currency every other decision here uses.
4. **Our dominion is not already dying.** `agent/beliefs/dominion.py`'s own projection says
   we are not inside `DOMINION_DEATH_HORIZON` turns of zero candles, and
   `agent/lanes/church.rival_dominion_alarm` says no rival has run away with the candle
   race. See the section below for why this belongs here and not only in the church lane.

A pact that fails any of the four is kept. This module never says "attack": it says the
pact is no longer worth its veto, and hands back the turn hostilities could start.

## The fifth reading: is the PARTNER the problem?

The four above are all about the ground and about us. Every one of them answers "is there a
cheap, winnable, priceable target of theirs, and can we afford a front". None of them ever
asked the other question a player asks about a pact: **is this partner running away with the
game?**

`dominions_ulm_ma.199` (`v12-round21/g000`), watched live on 2026-09-18, is the reading. We
are nation 60; Vanheim is nation 78 and accepted our pact on turn 53. By turn 60 Vanheim held
20.3 provinces to our 17.0 and never gave the lead back (turn 68: 20.6 to 19.0), and on turn
65 Vanheim became the **first nation in the game to hold an ascension point** -- 1 of the 3
that win it -- while we held none. On turns 64 and 65 the partner had NO province above our
attack floor, so the four gates above returned "no priced ground above p_win 0.80 this turn"
and the whole fact went unrecorded. The pact partner was first on the actual win condition
and the pact review said nothing about it.

`PartnerThreat` below reads exactly that, from tables that already exist, with no new number:

* `leads_provinces` -- their `belief_provinces.count_est` above ours THIS turn, and
  `overtook_this_turn` when they did not lead on the previous turn we can read. A state, not
  only an edge: Vanheim had already led for ten turns when the user saw it, so an edge-only
  check would have stayed silent on the very case that prompted this.
* `leads_ascension` -- their `belief_ascension.points_held` above ours. Provinces are a proxy;
  throne points are the win condition itself.

### What a threat does, and what it deliberately does NOT do

It does not cancel anything. Being outgrown is not a reason to buy a war we cannot pay for,
and every one of the four gates above still has to pass before a single declaration is
written -- a threatening partner we have no priced target of, or one we would fight while
overextended or inside our own dominion death horizon, is KEPT, with the threat named in the
reason so the reading is visible rather than lost.

What it does do is make the threat a real part of this decision instead of an absent one:
it is carried on every verdict and into the lane's decision record, and it ORDERS the review,
so when more than one pact clears all four gates, the single missive the engine allows per
turn (`decide` sends one and breaks) is spent on the partner who is outgrowing us rather than
on whichever nation happens to have the lower id.

`agent/beliefs/diplo_value.py` (PR #1516) scores "being the leader" as one of eleven weighted
factors, and it is deliberately NOT read here. Its own weights are an honest first cut, and
its validation is split -- rank AUC 0.913/1.0 on finished games against 0.567/0.225 on live
ones. A raw province count and a raw throne-point count are two facts we can point at in the
save; a mixed-validation composite is not yet something to hang a war on. When
`arena/diplo_value_validate.py` says the score holds up live, it is the natural replacement
for both readings below.

## Why a candle number vetoes a war

`dominions_ulm_ma.199`, the game the user watched live to its end on 2026-09-18, is the
reading. We were at war with Vanheim from turn 126 to the end, held 13-17 provinces the
whole way, lost no ground -- and were eliminated at engine turn 141 with five candles left.
The manual's own words are the mechanism, and they are blunt:

* *"conquering provinces does not expand your dominion. Your armies can march across entire
  continents without changing the dominion in the provinces they've conquered"* (p.82).
  Dominion radiates from four sources only -- pretender, capital, temples, prophet -- plus
  claimed Thrones of Ascension, worth 1 to 7 temple checks each (p.83).
* *"If a pretender has no friendly dominion on the map, he or she is eliminated from the
  game ... the Tinkerbell Effect"* (p.87), and the turn sequence's step 56 states it without
  any battle attached: *"Players without any provinces or dominion are eliminated"*.

So an elective war returns exactly nothing to the clock that was killing us, and it is spent
out of the same purse a 600-gold temple needs. In that game the treasury sat at **zero gold
for turns 126-130** -- army upkeep eating the whole 2,400-gold income -- which are precisely
the turns the church lane's collapse alarm first spoke. The first temple was not built until
turn 132, when the army had shrunk enough to free gold. The alarm was right, loud and
twelve turns early; there was simply no money left to answer it with.

The church lane already spends harder when it hears that alarm. This is the other half: a
nation inside its own death horizon does not go **buy another war**. It is a hold, not an
attack order -- the pact keeps its veto, and nothing else about the turn changes.

## The gate the four readings above do NOT supply: what a pact is FOR

Everything above prices the pact against ground. Nothing above ever asked what the pact was
bought with. The user's rule, verbatim:

> *"NAPs allow the harness to focus the war effort on one or fewer opponents, and should only
> be broken with a major overall value case, such as: the NAP partner losing a war against
> another empire, or it holding thrones needed to win."*

A pact is a FRONT we are not fighting. Trading that away for an ordinary opportunistic attack
score -- which is exactly what "priced ground above p_win 0.80" is, the same floor every
routine conquest clears -- spends the thing the pact bought to buy nothing the pact was
protecting us from. Measured on the real batches, that is not a corner case; it is the
default behaviour:

| batches v12-round38..40, nation 60 | count |
|---|---:|
| wars declared against a standing pact partner | 15 |
| ... where the partner held a known throne that turn | **1** |
| ... where the partner was losing a war to a third empire | **0** |
| ... declared on the very turn the engine accepted the pact | 5 |

`v12-round40/g001` is the case the user read. The engine accepted the pact with nation 80 on
turn 23 ("since_turn 23"); on turn 24 this module returned cancel-worthy for one province
(72) worth 6,010.7 gold at p_win 0.89, and the lane declared war. Province 72 is not a
throne -- the map's thrones are 6, 18, 69, 73 -- and throne 69 was OURS on turn 24, so there
was no throne in the case at all. We then proposed a new pact to the same nation on turn 138.

### The two justifications, and the evidence bar each has to clear

1. **The partner holds a throne we need.** Read from `agent/throne_sequence.py`'s `plan` --
   the minimum set of thrones that closes our own point gap -- so "needed to win" is the
   planner's own arithmetic, not an opinion about any throne being nice to have. With no
   sequence available the same question is put to the beliefs directly: a `belief_throne`
   row this turn whose holder is the partner, while `belief_ascension` still shows a real
   point gap for us.
2. **The partner is losing a war to a third empire.** `belief_war_status` already records
   wars between two nations that are not us (`involves_us = 0`, written from
   `war_focus.observe_third_party_wars`), and `belief_provinces.count_est` already records
   every nation's holdings each turn. "Losing" is the join of the two, and its threshold is
   MEASURED rather than picked. Over 1,662 (turn, nation) samples from batches
   v12-round35..40 where a nation stood in an open third-party war:

   | its province change over the previous 5 turns | n | next 10 turns | share still declining |
   |---|---:|---:|---:|
   | **<= -1.0 (losing ground)** | 565 | **-1.05** | 64% |
   | -1.0 to 0 | 221 | -0.39 | 60% |
   | flat | 19 | -0.85 | 58% |
   | gaining | 857 | **+0.38** | 47% |

   A nation that has already given up a whole province over five turns while a third empire
   fights it goes on losing another province over the next ten; one that is holding its own
   goes on gaining. One whole province is the band boundary, not a tuned number, and the two
   ends of it differ by 1.4 provinces with the decline share moving 47% -> 64%.

Neither reading invents a table and neither is a soft preference: with neither of them true,
`cancel_worthy` is False and the pact keeps its veto, whatever the ground is worth. Applied
to the 15 real declarations above, 14 are refused and the one real case -- `v12-round40/g003`
turn 31, where nation 73 held throne province 90 -- still stands.
"""
from __future__ import annotations

from dataclasses import dataclass

from dominions.agent.beliefs.dominion import DOMINION_DEATH_HORIZON

#: The relations that veto a war. Same tuple `arena/campaign_autopsy.py` uses.
PACT_KINDS = ("nap", "peace", "alliance", "ally")

#: Turns of notice before a declared war can become an attack. Measured off the real
#: client (`NAP-3`) on the turn-120 checkpoint. A DEFAULT, never an assumption: the
#: engine carries this per pact and nothing in this tree decodes it from a save yet.
NOTICE_TURNS = 3

#: How far back a third empire's war has to have been costing the partner ground, and how
#: much ground. MEASURED over 1,662 samples from batches v12-round35..40 -- table and
#: provenance in the module docstring. Not a tuned pair: it is the band boundary at one
#: whole province, where the next ten turns turn from +0.38 to -1.05.
PACT_BREAK_LOOKBACK = 5
PACT_BREAK_LOSS = 1.0


@dataclass(frozen=True)
class BreakJustification:
    """Is there a major value case for spending the front this pact was bought with?

    A reading, like `PartnerThreat`, but unlike that one this is a GATE: with nothing in it,
    no pact is cancel-worthy however rich the partner's ground looks. The two fields are the
    user's two cases, and each carries the evidence it stands on rather than a bare flag.
    """

    #: Throne provinces the partner holds that our own point plan needs.
    throne_provinces: tuple[int, ...] = ()
    #: Third empires with an open war against the partner while the partner is losing ground.
    losing_war_with: tuple[int, ...] = ()
    #: The partner's province change over `PACT_BREAK_LOOKBACK` turns, where both ends read.
    partner_province_delta: float | None = None
    reason: str = ""

    @property
    def justified(self) -> bool:
        return bool(self.throne_provinces or self.losing_war_with)


@dataclass(frozen=True)
class PartnerThreat:
    """Is this pact partner outgrowing us, or ahead of us on the win condition?

    Every field is a reading, never a verdict: a threat does not cancel a pact, it only
    makes the partner's own standing part of the review that can. `threat` is True when
    either lead is real; an unreadable board leaves every field None/False, which is the
    same conservative direction the rest of this module takes.
    """

    our_provinces: float | None = None
    partner_provinces: float | None = None
    leads_provinces: bool = False
    #: True when they lead now and did NOT lead on the previous turn we can read.
    overtook_this_turn: bool = False
    our_points: int | None = None
    partner_points: int | None = None
    leads_ascension: bool = False
    reason: str = ""

    @property
    def threat(self) -> bool:
        return self.leads_provinces or self.leads_ascension


@dataclass(frozen=True)
class PactReview:
    """One standing pact, and whether its veto still earns its keep."""

    nation: int
    kind: str
    since_turn: int | None
    #: Provinces of theirs priced above our own attack floor this turn.
    priced_provinces: tuple[int, ...] = ()
    #: Their value in gold, from `belief_province_value` -- only quoted provinces count.
    value_gold: float = 0.0
    best_p_win: float | None = None
    #: Our own projected turns to zero candles this turn, where the tracker projected one.
    dominion_turns_to_zero: float | None = None
    #: The strongest rival's candle lead over ours, when it has held for the alarm's window.
    rival_dominion_ratio: float | None = None
    cancel_worthy: bool = False
    #: The earliest turn hostilities could start if we declared this turn.
    hostilities_possible_turn: int | None = None
    #: Is the PARTNER the problem -- are they outgrowing us, or ahead on the throne race?
    #: A reading only: it never cancels a pact by itself. See the module docstring.
    partner_threat: PartnerThreat = PartnerThreat()
    #: The major value case for spending this front, and the gate on `cancel_worthy`.
    justification: BreakJustification = BreakJustification()
    reason: str = ""


def _number(value) -> float | None:
    if type(value) not in (int, float) or value != value or value in (float("inf"), float("-inf")):
        return None
    return float(value)


def standing_pacts(store, us: int) -> list[tuple[int, str, int | None]]:
    """`(partner, kind, since_turn)` for every pact `belief_relation` records for us.

    The pair is stored unordered (`min`, `max`), so both directions are read.
    """
    read = getattr(store, "read", None)
    if read is None:
        return []
    out: dict[int, tuple[int, str, int | None]] = {}
    for row in read("belief_relation"):
        if row.get("kind") not in PACT_KINDS:
            continue
        try:
            a, b = int(row["nation_a"]), int(row["nation_b"])
        except (KeyError, TypeError, ValueError):
            continue
        if us not in (a, b):
            continue
        partner = b if a == us else a
        since = row.get("since_turn")
        since = int(since) if type(since) is int else None
        previous = out.get(partner)
        # The earliest recorded start is the one that binds; a carried-forward row
        # restates the same pact.
        if previous is None or (since is not None and previous[2] is not None and since < previous[2]):
            out[partner] = (partner, str(row["kind"]), since)
    return sorted(out.values())


def notice_elapsed(cancellations, nation: int, turn: int) -> bool:
    """Have the notice turns run out on a war we declared on `nation`?

    `cancellations` is the diplomacy lane's own record, keyed by nation as a string, as
    every other map in that memory is. A nation we never declared on returns False, and
    so does one still inside its notice -- during which the pact is still in force and
    the engine would count an attack as a violation.
    """
    row = (cancellations or {}).get(str(nation))
    if not isinstance(row, dict):
        return False
    possible = row.get("hostilities_possible_turn")
    return type(possible) is int and turn >= possible


def pact_binds(store, us: int, nation: int, *, cancellations=None, turn=None) -> bool:
    """Does a pact with `nation` still veto a war on it?

    The four places that vetoed an elective war (`agent/decider.py` x3,
    `agent/campaign_focus.py`) all asked the same question of `belief_relation` and all
    got "forever" for an answer, because nothing ever revoked a row. This is that same
    question with the one thing that DOES end a pact folded in: a declaration of war we
    really wrote, once its notice period has run out.

    The `belief_relation` row is deliberately left alone. Only
    `agent/beliefs/peace_offers.py` writes that table, and it writes what the ENGINE
    said; what we decided is ours to remember, not to restate as the engine's word.
    """
    latest = getattr(store, "latest", None)
    if latest is None:
        return False
    rows = [latest("belief_relation", nation_a=a, nation_b=b)
            for a, b in ((us, nation), (nation, us))]
    if not any(r and r.get("kind") in PACT_KINDS for r in rows):
        return False
    if turn is not None and notice_elapsed(cancellations, nation, turn):
        return False
    return True


def pact_vetoes_war(store, us: int, nation: int, *, cancellations=None, turn=None,
                    fresh_hostility: bool = False) -> bool:
    """Does a pact say we are NOT at war with `nation` -- whatever our own memory says?

    `pact_binds` above answers "may we ELECT a war on this nation". This answers the other
    half nothing asked: "are we at war with it RIGHT NOW", the question
    `agent/lanes/military.at_war_with` puts before every attack. The two were never the same
    reading, and that is the defect measured in `v12-round35/g002` (`dominions_ulm_ma.199`):
    nation 80 (Jotunheim) fought us on turn 38, the engine ACCEPTED our pact with it on turn
    41 ("The proposed peace and non-aggression pact between Ulm and Jotunheim has been
    accepted"), and the diplomacy lane went on listing 80 in `features["war"]` because
    `hostilities` is a memory that is only ever added to (`agent/war_completion.reconcile`
    prunes it for ONE reason, permanent elimination). Across 25 recorded V12 games, 28
    nation-pairs carry 416 `belief_war_status` turn-rows claiming an open war with us while
    a pact of ours was binding.

    `fresh_hostility` is the one thing that overrides the paper. A partner whose forces
    fought us THIS turn has broken the pact in fact, and defence must never be gated on a
    document the other side is already ignoring -- so the war stands and every lane that
    reads `at_war_with` may answer it.

    The notice period is inherited from `pact_binds`: a pact we have really declared war on
    keeps vetoing until `hostilities_possible_turn`, which is the user's own carve-out --
    at war and pacted at once is legal only while the countdown runs.
    """
    if fresh_hostility:
        return False
    return pact_binds(store, us, nation, cancellations=cancellations, turn=turn)


def dominion_at_risk(store, *, turn: int, nation: int) -> tuple[float | None, float | None]:
    """`(our turns to zero candles, the rival candle ratio)` where either alarm is live.

    Both readings come from machinery that already exists and was already measured: the
    projection `agent/beliefs/dominion.DominionTracker` writes every turn, and the rival-lead
    alarm `agent/lanes/church.rival_dominion_alarm` calibrated over 27 recorded games. Nothing
    new is declared here; this is the same pair of alarms the church lane spends on, read by
    the decision that can open a war.

    An unreadable board returns `(None, None)` -- the same conservative direction the church
    lane takes. A missing belief is not an emergency, and it must not silently veto a war the
    rest of the evidence earned.
    """
    read = getattr(store, "read", None)
    if read is None:
        return None, None
    turns_to_zero = None
    for row in read("belief_dominion_projection", turn=turn):
        if row.get("nation") != nation:
            continue
        value = _number(row.get("linear_turns_to_zero"))
        if value is not None and value <= DOMINION_DEATH_HORIZON:
            turns_to_zero = value
        break
    from dominions.agent.lanes.church import rival_dominion_alarm

    return turns_to_zero, rival_dominion_alarm(store, turn=turn, nation=nation)


def partner_threat(store, *, turn: int, us: int, nation: int) -> PartnerThreat:
    """Is `nation` outgrowing us, or ahead of us on the ascension points that win the game?

    Both readings come off tables the trackers already write every turn --
    `agent/beliefs/provinces.py` and `agent/beliefs/thrones.py` -- and neither invents a
    threshold: one count is simply larger than the other, or it is not.

    `overtook_this_turn` needs the previous turn's rows, so it is False on the first turn of
    a run and on any turn those rows are missing. That is a narrowing of the EDGE reading
    only; the STATE reading (`leads_provinces`) does not depend on it, deliberately -- the
    live case this was built for (`v12-round21/g000`, Vanheim) had already been leading for
    ten turns when the lead was noticed, and an edge-only check would have said nothing.
    """
    read = getattr(store, "read", None)
    if read is None:
        return PartnerThreat(reason="no belief store to read")

    def counts(t):
        out = {}
        for row in read("belief_provinces", turn=t):
            value = _number(row.get("count_est"))
            if value is not None and type(row.get("nation")) is int:
                out[row["nation"]] = value
        return out

    now = counts(turn)
    ours, theirs = now.get(us), now.get(nation)
    leads = ours is not None and theirs is not None and theirs > ours
    before = counts(turn - 1) if leads else {}
    was_ahead = (before.get(us) is not None and before.get(nation) is not None
                 and before[nation] > before[us])
    points = {}
    for row in read("belief_ascension", turn=turn):
        held = row.get("points_held")
        if type(held) is int and type(row.get("nation")) is int:
            points[row["nation"]] = held
    our_points, their_points = points.get(us), points.get(nation)
    ahead = (our_points is not None and their_points is not None
             and their_points > our_points)

    notes = []
    if leads:
        notes.append(f"they hold {theirs:.1f} provinces to our {ours:.1f}"
                     + (" -- they took the lead this turn" if before and not was_ahead else ""))
    if ahead:
        notes.append(f"they hold {their_points} ascension point(s) to our {our_points}")
    return PartnerThreat(
        our_provinces=ours, partner_provinces=theirs, leads_provinces=leads,
        overtook_this_turn=bool(leads and before and not was_ahead),
        our_points=our_points, partner_points=their_points, leads_ascension=ahead,
        reason="; ".join(notes),
    )


def _province_counts(store, turn: int) -> dict[int, float]:
    """`{nation: count_est}` for one turn, from the tracker's own table."""
    read = getattr(store, "read", None)
    if read is None:
        return {}
    out: dict[int, float] = {}
    for row in read("belief_provinces", turn=turn):
        value = _number(row.get("count_est"))
        if value is not None and type(row.get("nation")) is int:
            out[row["nation"]] = value
    return out


def needed_thrones(store, *, turn: int, us: int, nation: int, sequence=None) -> tuple[int, ...]:
    """Throne provinces `nation` holds that our own point plan needs.

    The plan is `agent/throne_sequence.evaluate`'s `plan` -- the minimum set of thrones whose
    points close our gap -- so "needed to win" is that module's arithmetic and not a fresh
    opinion. The strategy lane runs before diplomacy (`agent/context.LANE_ORDER`) and leaves
    it in `ctx.features["throne_sequence"]`, so the caller passes what is already computed
    rather than paying for it twice.

    With no sequence to read, the same question goes to the beliefs directly: a throne this
    nation holds THIS turn while `belief_ascension` still shows us a real point gap. That is
    a wider reading than the plan and it is deliberately not silently treated as the plan --
    it is the honest answer available when no planner ran.
    """
    read = getattr(store, "read", None)
    if read is None:
        return ()
    held = tuple(sorted(
        row["province"] for row in read("belief_throne", turn=turn)
        if row.get("holder") == nation and type(row.get("province")) is int))
    if not held:
        return ()
    if isinstance(sequence, dict) and type(sequence.get("points_gap")) is int:
        if sequence["points_gap"] <= 0:
            return ()
        plan = {int(p) for p in (sequence.get("plan") or ()) if type(p) is int}
        return tuple(p for p in held if p in plan)
    for row in read("belief_ascension", turn=turn):
        if row.get("nation") != us:
            continue
        needed, mine = row.get("points_needed"), row.get("points_held")
        if type(needed) is int and type(mine) is int and needed - mine <= 0:
            return ()
        break
    return held


def losing_third_party_war(store, *, turn: int, us: int, nation: int,
                           lookback: int = PACT_BREAK_LOOKBACK,
                           loss: float = PACT_BREAK_LOSS) -> tuple[tuple[int, ...], float | None]:
    """`(the third empires beating `nation`, its province change over `lookback` turns)`.

    `belief_war_status` already records wars between two nations that are not us
    (`involves_us = 0`, sourced from `war_focus.observe_third_party_wars`), and
    `belief_provinces` already records every nation's holdings each turn. This is only the
    join, with the measured threshold in the module docstring: a partner that has given up a
    whole province over five turns while a third empire fights it is losing that war, and a
    partner holding its own is not -- whoever else it happens to be fighting.

    Either end of the span unreadable returns no war and a `None` delta. An unknown is never
    read as a loss: the gate this feeds may only OPEN on evidence.
    """
    read = getattr(store, "read", None)
    if read is None:
        return (), None
    opponents = set()
    for row in read("belief_war_status", turn=turn):
        if row.get("involves_us") or row.get("status") not in ("open", "fighting"):
            continue
        pair = (row.get("nation_a"), row.get("nation_b"))
        if nation not in pair or us in pair:
            continue
        other = pair[1] if pair[0] == nation else pair[0]
        if type(other) is int:
            opponents.add(other)
    if not opponents:
        return (), None
    now = _province_counts(store, turn).get(nation)
    before = _province_counts(store, turn - lookback).get(nation)
    if now is None or before is None:
        return (), None
    delta = round(now - before, 2)
    return (tuple(sorted(opponents)) if delta <= -loss else ()), delta


def break_justification(store, *, turn: int, us: int, nation: int,
                        sequence=None) -> BreakJustification:
    """The major value case for cancelling this pact, or an empty one with the reason why.

    The user's rule: a pact holds the war down to fewer fronts, and only two things are worth
    that front -- the partner holding a throne our point plan needs, or the partner already
    being taken apart by a third empire. Ordinary priced ground is not one of them; it is the
    same p_win 0.80 floor every routine conquest clears.
    """
    thrones = needed_thrones(store, turn=turn, us=us, nation=nation, sequence=sequence)
    losing, delta = losing_third_party_war(store, turn=turn, us=us, nation=nation)
    notes = []
    if thrones:
        notes.append("they hold throne province(s) "
                     + ", ".join(str(p) for p in thrones)
                     + (" named in our own point plan" if isinstance(sequence, dict)
                        else " while our ascension points are still short"))
    if losing:
        notes.append(f"they are losing a war to {', '.join(str(n) for n in losing)} -- "
                     f"{delta:+.1f} provinces over the last {PACT_BREAK_LOOKBACK} turns")
    if not notes:
        notes.append("they hold no throne our point plan needs and no third empire is "
                     "beating them"
                     + (f" (their provinces are {delta:+.1f} over the last "
                        f"{PACT_BREAK_LOOKBACK} turns)" if delta is not None else ""))
    return BreakJustification(throne_provinces=thrones, losing_war_with=losing,
                              partner_province_delta=delta, reason="; ".join(notes))


def review(obs, store, *, overextended: bool, notice_turns: int = NOTICE_TURNS,
           floor: float | None = None, cancellations=None, throne_sequence=None
           ) -> list[PactReview]:
    """Every standing pact, priced against the ground the partner holds this turn.

    `overextended` comes from `agent/overextension.assess` -- the caller already computes
    it, so it is passed in rather than recomputed on different inputs. A pact we have
    already declared war on is not reviewed again: the declaration is sent, the notice is
    running, and a second one would spend the turn's single emissary for nothing.

    `throne_sequence` is `agent/throne_sequence.evaluate`'s record, as the strategy lane left
    it in `ctx.features`. It is what makes "a throne we NEED" an arithmetic rather than an
    opinion; without it `break_justification` falls back to the beliefs, which is a wider
    reading and says so in its own reason.
    """
    from dominions.agent.lanes.military import CONQUEST_PRIORITY_PWIN

    if type(notice_turns) is not int or isinstance(notice_turns, bool) or notice_turns < 0:
        raise ValueError(f"notice_turns must be a non-negative int, not {notice_turns!r}")
    p_floor = CONQUEST_PRIORITY_PWIN if floor is None else float(floor)
    us = int(obs.nation_id)
    pacts = standing_pacts(store, us)
    if not pacts:
        return []

    read = getattr(store, "read", None)
    options = list(read("belief_attack_option", turn=obs.turn)) if read else []
    values: dict[int, float] = {}
    for row in (read("belief_province_value", turn=obs.turn) if read else []):
        gold = _number(row.get("value_gold"))
        province = row.get("province")
        if gold is not None and type(province) is int:
            values[province] = gold

    reviews = []
    declared = {str(n) for n in (cancellations or {})}
    turns_to_zero, rival_ratio = dominion_at_risk(store, turn=obs.turn, nation=us)
    dying = turns_to_zero is not None or rival_ratio is not None
    for partner, kind, since in pacts:
        if str(partner) in declared:
            continue
        best: dict[int, float] = {}
        for option in options:
            if option.get("owner_est") != partner or option.get("turn") != obs.turn:
                continue
            p_win = _number(option.get("p_win"))
            province = option.get("to_province")
            if p_win is None or p_win < p_floor or type(province) is not int:
                continue
            if province not in values:
                # Unquoted ground is not counted: the comparison must be in gold.
                continue
            best[province] = max(best.get(province, 0.0), p_win)
        priced = tuple(sorted(best))
        gold = round(sum(values[p] for p in priced), 1)
        top = max(best.values()) if best else None
        if not priced:
            reason = f"nation {partner} holds no priced ground above p_win {p_floor:.2f} this turn"
        elif overextended:
            reason = (f"nation {partner} holds {gold:.1f} gold of priced ground, but we are "
                      "overextended -- opening another front is the measured mistake")
        elif dying:
            alarm = (f"our own candles reach zero in {turns_to_zero:.0f} turn(s) at this trend"
                     if turns_to_zero is not None else
                     f"a rival has held {rival_ratio:.2f}x our candles for the alarm window")
            reason = (f"nation {partner} holds {gold:.1f} gold of priced ground, but {alarm} -- "
                      "conquest buys no candles [game p.82] and a nation with no dominion "
                      "anywhere is eliminated without a battle [game p.87], so the gold goes "
                      "to temples, not to a second war")
        else:
            reason = (f"nation {partner} holds {len(priced)} province(s) worth {gold:.1f} gold "
                      f"priced at p_win {top:.2f}, above our own attack floor {p_floor:.2f}")
        # The fifth reading, and the one the four above never took: is the PARTNER the
        # problem? It cannot cancel a pact on its own -- `cancel` below is untouched -- but
        # it is named in the reason so a partner running away with the game is never
        # silently absent from the turn this decision was taken.
        threat = partner_threat(store, turn=obs.turn, us=us, nation=partner)
        if threat.threat:
            reason = f"{reason}; and this partner is outgrowing us -- {threat.reason}"
        # THE GATE. A pact is a front we are not fighting; priced ground is the same
        # p_win 0.80 floor every routine conquest clears, so on its own it is not worth
        # that front. Only the user's two cases are -- a throne our point plan needs, or a
        # partner a third empire is already taking apart. See the module docstring for the
        # 15 real declarations this refuses 14 of.
        justification = break_justification(store, turn=obs.turn, us=us, nation=partner,
                                            sequence=throne_sequence)
        cancel = bool(priced) and not overextended and not dying and justification.justified
        if priced and not overextended and not dying and not justification.justified:
            reason = (f"{reason}; but the pact is what keeps this front closed and there is no "
                      f"major value case for spending it -- {justification.reason}")
        elif justification.justified:
            reason = f"{reason}; and the pact is worth spending -- {justification.reason}"
        reviews.append(PactReview(
            nation=partner, kind=kind, since_turn=since, priced_provinces=priced,
            value_gold=gold, best_p_win=top, cancel_worthy=cancel,
            dominion_turns_to_zero=turns_to_zero, rival_dominion_ratio=rival_ratio,
            hostilities_possible_turn=(obs.turn + notice_turns) if cancel else None,
            partner_threat=threat, justification=justification, reason=reason,
        ))
    # The engine allows ONE missive a turn and `agent/decider.py` sends the first
    # cancel-worthy verdict it is handed. Where several pacts clear all four gates, the
    # partner who is outgrowing us goes first; ties keep the nation order above, so a board
    # with no threat on it is reviewed in exactly the order it always was.
    reviews.sort(key=lambda v: not v.partner_threat.threat)
    return reviews
