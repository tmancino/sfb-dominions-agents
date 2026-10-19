#!/usr/bin/env python3
"""In an EARLY-GAME war, ask EVERY other nation for a pact -- not only the one hitting us.

Plain English. Until now the harness only ever proposed a non-aggression pact to a nation
that was ALREADY FIGHTING US, and only while `agent/overextension.py` said we were carrying
too many fronts. Two nations fighting us is the trigger; one is not. So a game with a single
early war sent nothing at all. `v12-round22/g000` is the live reading the user watched on
2026-09-18: we entered a war with Vanheim on turn 13 over a contested throne and, by turn 43,
`order_audit` held **no `propose_non_aggression_pact` row whatsoever**. Three other nations
were on the board and none of them was ever asked for anything.

The user's rule, read literally: *"in an early game war, seek NAPs with all other players."*
A pact signed while we are small turns a possible second front into a nation that cannot open
one. This module is that rule, and only that rule.

## The blocker it walks through, and the real evidence that it is not a blocker

The reason the old code asked only a belligerent was never a preference. It was the one case
with PROVEN contact: `formats/diplomatic_missive.py` records the client's *Send Missive To*
list answering **"We currently have no contact with this nation"**, and being at war is proof
of contact -- you cannot fight a nation you have never met. What the engine does with a
missive addressed to a nation we have NOT met was left explicitly open
(`documents/diplomacy-and-treaties.md`).

**It is open no longer.** Measured on 2026-09-18 against the real engine (`dom6_mac`,
`--host`), on five real game states taken from this project's own V12 snapshots
(`v12-round21/g000` t20, `v12-round21/g001` t20 and t40, `v12-round22/g000` t20 and t40,
`v12-round22/g001` t20). Each arm is a byte-identical copy of the snapshot with ONE sealed
`propose_non_aggression_pact` record appended for one recipient, hosted three turns; a
control arm that sends nothing runs beside every one of them:

| reading | result |
|---|---|
| proposals sent | **18**, to every other nation in each game, at war with us or not |
| replies received | **18** -- every single one, two turns later, named, in the engine's own words |
| accepted | **9** |
| declined | **9** |
| control arms with any diplomacy message | **0** |

So the engine does NOT silently drop a missive to a nation we have never fought. It delivers
it and answers it. Nation 58 (Eriu) in `v12-round22/g000` had never taken a province from us,
never stood against our forces in a battle, and appears in no `belief_war_status` row in that
game at all -- and it answered both times it was asked (declining at turn 40, ACCEPTING at
turn 20). The "no contact" tooltip belongs to the isolated-arena probe family, where seats are
deliberately kept apart; it is not a property of a real game.

**And being at war is not what decides the answer.** `v12-round22/g000` turn 20: we were at war
with Vanheim (78), which ACCEPTED, and so did Eriu (58), which we had never fought.
`v12-round21/g000` turn 20: we were at war with nobody, and all three nations refused. The
belligerent-only gate was never tracking the thing the engine cares about.

## The price, measured, and why it is still worth paying

A refusal is not free. Every decline message read in full ends with the engine's own effect
line **`##EFF Dominion -1`**:

> *Two months ago we sent a herald to negotiate with the false pretender of Eriu. Now the head
> of our herald has been returned to us. This is clearly a sign of disrespect towards [our god]
> and there shall be no non-aggression pacts between Ulm and Eriu.*
> `##EFF Dominion -1`

Dominion is the loss condition (`agent/pact_review.py`, game p.87: a pretender with no friendly
dominion anywhere is eliminated without a battle), so this is a real cost and it is stated here
rather than waved away. It is priced as follows, on the measured numbers and nothing else: one
ask costs one emissary-turn and, at the measured 50% refusal rate, half a candle in expectation;
what it buys, at the measured 50% acceptance rate, is an even chance of a front that can never
open. A front costs provinces every turn it stands. That trade is taken ONLY inside the early
window below, where the fronts we cannot afford are the whole problem, and it is taken at most
once per nation per game -- a nation that refuses is never asked again (the decline is a fact
recorded by `agent/beliefs/peace_offers.py`, not a timeout), so the candle cost is bounded by
the number of nations on the board.

## What "early game" means here, and where the number comes from

Not invented. `EARLY_WAR_TURN` is the MEDIAN turn at which the first war reaches us, measured
across **61 recorded V12 games** on this box (the first `hostilities[*].first_seen` the
diplomacy lane ever recorded in each game): min 13, p25 26.5, **median 35**, p75 41, max 105.
So "early" means "at or before the turn by which half of all the wars we have ever fought had
already started" -- our own history, not a guess. A war that reaches us inside that window is
one we are, by our own record, unusually unready for.

Both halves of the window are checked as one rule: the turn is at or before `EARLY_WAR_TURN`
AND a nation is really fighting us now. After it, this module says nothing and the existing
overextension path is again the only thing that sues for peace.

## What it deliberately does NOT do

* **It does not send more than one missive a turn.** The engine carries one emissary
  ("A diplomatic emissary was sent last month, we are currently waiting for him to return"),
  so this is a QUEUE like `decider._peace_queue`: the caller asks the head and the rest wait
  for the turns that follow.
* **It never re-asks.** A nation with any `belief_peace_offer` row -- offered and unanswered,
  or declined -- is out. A refusal costs a candle; paying it twice for the same answer is the
  defect this guards against.
* **It does not ask a nation we are already bound to**, and it does not ask an eliminated one.
* **It does not order the queue by distance.** A nation first seen next door is a different
  risk from one across the map, and ordering by it is the obviously better rule -- but the
  hop distance is only being written now (`agent/beliefs/map_graph.py`, `belief_nation_contact`)
  and has never been read by a decision. Until it has, the order is: the nations actually
  fighting us first (a pact there ends a war we are paying for this turn), then by nation id,
  which is deterministic and claims nothing. Named as the follow-up rather than guessed at.
* **It does not override `sue_for_peace=False`.** That switch means the diplomacy lane asks
  NOBODY for peace, so it silences this path too; `early_outreach=False` turns off only the
  broadcast. A switch that stopped one kind of proposal and not the other would be a switch
  whose name lies.
"""
from __future__ import annotations

#: The median turn at which the first war reaches us, over 61 recorded V12 games
#: (min 13, p25 26.5, median 35, p75 41, max 105 -- the first `first_seen` in each game's
#: diplomacy-lane `hostilities`). A war inside this window is earlier than half of every war
#: this agent has ever fought. Measured 2026-09-18; a parameter, not a constant of the game.
EARLY_WAR_TURN = 35


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def in_early_war(turn: int, hostilities) -> bool:
    """Is a nation really fighting us, on a turn still inside the early window?

    `hostilities` is the diplomacy lane's own map, keyed by nation as a string -- the same
    record `_concentration_front` and `_peace_queue` read. An empty map is not an early war:
    this module speaks only when a war is real.
    """
    return bool(hostilities) and type(turn) is int and turn <= EARLY_WAR_TURN


def already_asked(store, nation: int) -> bool:
    """Has this nation ever been sent a proposal we have a record of?

    True for an offer still outstanding AND for one the engine reported as declined. A
    refusal costs `Dominion -1` (see the module docstring), so the same question is never
    bought twice. An accepted pact is caught by the caller's `pact_binds` check instead.
    """
    latest = getattr(store, "latest", None)
    if latest is None:
        return False
    row = latest("belief_peace_offer", nation=nation)
    return bool(row) and row.get("status") in ("offered", "declined")


def queue(turn: int, known_nations, hostilities, *, us: int, eliminated=(), bound=(),
          asked=()) -> list[int]:
    """The nations to offer a pact to this turn, in the order to offer them.

    The caller sends the HEAD and leaves the rest for the turns that follow -- one emissary a
    month. Returns an empty list outside the early window, or when nothing is fighting us.

    * `known_nations` -- the nations on the board, as the diplomacy lane already computes them
      (gods and score rows, minus the eliminated).
    * `hostilities` -- the lane's own record of who is fighting us, keyed by nation as a string.
    * `bound` -- nations a pact already binds us to (`pact_review.pact_binds`).
    * `asked` -- nations we have already sent a proposal to, from either the belief store
      (`already_asked`) or this lane's own memory of the turn it has just written.
    """
    if not in_early_war(turn, hostilities):
        return []
    fighting = {n for n in (_int(k) for k in hostilities) if n is not None}
    out, done = [], {_int(n) for n in eliminated} | {_int(n) for n in bound} | {_int(n) for n in asked}
    for nation in sorted({n for n in (_int(k) for k in known_nations) if n is not None}):
        if nation == us or nation in done or nation <= 0:
            continue
        out.append(nation)
    # A war we are paying for THIS turn first; then by nation id, which claims nothing.
    out.sort(key=lambda n: (0 if n in fighting else 1, n))
    return out
