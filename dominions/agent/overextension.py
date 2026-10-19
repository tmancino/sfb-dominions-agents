#!/usr/bin/env python3
"""Are we fighting more wars than we can carry -- and if so, stop making it worse.

Plain English. `agent/war_focus.py` keeps down the wars WE choose to start. It says
nothing about the situation this module is for: two or three nations have attacked US,
we did not pick any of it, and the question is whether to keep pushing or to pull in.
The user's rule, verbatim: *"When forced into a multi-front war by others' aggression
(not our own choice), we should actively seek peace with one or more attackers UNLESS
we're clearly winning and can genuinely sustain fighting on two fronts."*

Asking for peace is not mechanically possible yet (`documents/diplomacy-and-treaties.md`
-- the client's "Send diplomatic missive" is gated on CONTACT with the recipient and no
game on this box has ever reached that state, so the bytes have never been captured).
What IS possible today, and is the whole of this module, is the other half of the same
sentence: **stop being the one who escalates, and stop attacking on the fronts we are
not concentrating on.**

## What "clearly winning" means here, and the games that set it

Measured over 2,859 turn-samples from the 24 finished V12 games on this box (rounds 1-8;
round 9 was live and was not read). For each turn: how many nations were fighting us
(the diplomacy lane's own "observed conflicts"), our province trend and dominion trend
as the trackers recorded them, and what happened to our province count over the NEXT 20
turns.

| nations fighting us | provinces gained over the next 20 turns | turns that lost ground |
|---|---:|---:|
| 0 | **+4.12** | 1% |
| 1 | +0.88 | 31% |
| 2 | **-0.33** | 45% |
| 3 | -0.73 | 48% |

The second front is where growth stops. Inside the two-or-more band, one split separates
the nations that carried it from the nations that were being taken apart:

| while 2+ nations fight us | next 20 turns | lost ground |
|---|---:|---:|
| province trend >= +1 **and** dominion trend >= 0 | **+0.87** | 36% |
| everything else | **-0.63** | 47% |

Pushing the bar higher does NOT buy anything -- province trend >= +1.5 falls back to
+0.42 -- so `+1 province and a dominion that is not shrinking` is a floor, not a
"more is better" score. `WINNING_PROVINCE_TREND` and `WINNING_DOMINION_TREND` below are
exactly those two numbers.

And the direct evidence for the rule this module enforces, same games, same band:

| while 2+ nations fight us | next 20 turns |
|---|---:|
| overextended, no NEW elective war planned | -0.47 |
| overextended, a NEW elective war planned too | **-0.72** |
| clearly winning, a new elective war planned | +0.17 |

## What is deliberately NOT used

The combat odds against our attackers (`belief_attack_option.p_win`). They point the
WRONG way: in the same band, turns where we held a priced attack at `p_win >= 0.8`
against one of the nations fighting us went on to LOSE 0.80 provinces over the next 20
turns (52% losing), worse than turns with no priced attack at all (+0.55, 35% losing).
Being able to win one battle says nothing about carrying two fronts, and a rule built on
it would have fired hardest exactly where it hurt most. So this module reads the two
trends and nothing else, and says so.
"""
from __future__ import annotations

from dataclasses import dataclass, field

#: Two nations fighting us at once is where the measured province growth turns negative
#: (+0.88 at one front, -0.33 at two). GA gene.
OVEREXTENDED_FRONTS = 2

#: "Clearly winning": provinces still growing by at least this much over the tracker's
#: own window. Measured floor, not a preference -- see the module docstring.
WINNING_PROVINCE_TREND = 1.0

#: ...and a dominion that is not shrinking. Below zero is the loss mode this project
#: already named (`project_dominions_dominion_death_is_the_loss_mode`).
WINNING_DOMINION_TREND = 0.0


@dataclass(frozen=True)
class Assessment:
    """What we concluded, and why -- every field is something we actually observed."""

    fronts: int                      #: nations fighting us right now
    unchosen: tuple[int, ...]        #: of those, the ones we never declared war on
    province_trend: float | None     #: our own belief_provinces trend, None if unknown
    dominion_trend: float | None     #: our own belief_dominion trend, None if unknown
    winning: bool | None             #: None when either trend is unknown
    overextended: bool               #: 2+ fronts and NOT clearly winning
    reason: str
    defensive_only: tuple[int, ...] = field(default=())  #: fronts we hold but do not attack

    def as_feature(self) -> dict:
        return {
            "fronts": self.fronts,
            "unchosen": list(self.unchosen),
            "province_trend": self.province_trend,
            "dominion_trend": self.dominion_trend,
            "winning": self.winning,
            "overextended": self.overextended,
            "defensive_only": list(self.defensive_only),
            "reason": self.reason,
        }


def own_trends(store, nation: int, turn: int) -> tuple[float | None, float | None]:
    """Our own province and dominion trend for this turn, or None where the tracker has
    no row. Unknown is reported as unknown: it is never read as zero."""
    if store is None:
        return None, None

    def trend(table: str) -> float | None:
        try:
            rows = store.read(table, turn=turn)
        except Exception:
            return None
        row = next((r for r in rows if r.get("nation") == nation), None)
        if row is None:
            return None
        value = row.get("trend")
        return float(value) if value is not None else None

    return trend("belief_provinces"), trend("belief_dominion")


def assess(hostile, declared, province_trend, dominion_trend, *,
           focus: int | None = None,
           fronts_floor: int = OVEREXTENDED_FRONTS,
           province_floor: float = WINNING_PROVINCE_TREND,
           dominion_floor: float = WINNING_DOMINION_TREND) -> Assessment:
    """Judge the situation from what we observed.

    `hostile` is the set of nations whose forces have actually fought ours (the
    diplomacy lane's `hostilities`), `declared` the wars we ourselves declared. A war
    is UNCHOSEN when a nation is fighting us and we never declared it -- that is the
    case the user's rule is about.

    With either trend unknown the gate stands DOWN and says so: an unknown is not
    evidence of trouble, and inventing a zero here would quietly turn every unobserved
    turn into a de-escalation.
    """
    hostile = tuple(sorted(int(n) for n in hostile))
    chosen = {int(n) for n in declared}
    unchosen = tuple(n for n in hostile if n not in chosen)
    fronts = len(hostile)

    if fronts < fronts_floor:
        return Assessment(fronts, unchosen, province_trend, dominion_trend, None, False,
                          f"{fronts} nation(s) fighting us: fewer than the {fronts_floor} "
                          f"that stopped province growth in the measured games")
    if province_trend is None or dominion_trend is None:
        missing = " and ".join(n for n, v in (("province trend", province_trend),
                                              ("dominion trend", dominion_trend)) if v is None)
        return Assessment(fronts, unchosen, province_trend, dominion_trend, None, False,
                          f"{fronts} fronts, but {missing} is unknown -- the "
                          f"overextension gate stands down rather than guess")

    winning = province_trend >= province_floor and dominion_trend >= dominion_floor
    if winning:
        return Assessment(fronts, unchosen, province_trend, dominion_trend, True, False,
                          f"{fronts} fronts, and we are clearly winning "
                          f"(provinces {province_trend:+.0f} >= {province_floor:+.0f}, "
                          f"dominion {dominion_trend:+.1f} >= {dominion_floor:+.1f})")
    defensive = tuple(n for n in hostile if focus is None or n != focus)
    return Assessment(fronts, unchosen, province_trend, dominion_trend, False, True,
                      f"OVEREXTENDED: {fronts} nations fight us ({len(unchosen)} of them "
                      f"wars we never chose) and we are not clearly winning "
                      f"(provinces {province_trend:+.0f}, dominion {dominion_trend:+.1f}); "
                      f"no new elective war, and only "
                      f"{'front ' + str(focus) if focus is not None else 'no front'} is attacked",
                      defensive_only=defensive)
