"""Multi-turn force assembly: gather across turns, arrive together, and say why it changed.

WHY THIS EXISTS (2026-09-10)

Every option the harness can form answers "what can I do THIS turn". Measured over a native
Easy-AI batch:

    best single stack, ratio        median 0.16   (g000, turns 1-40)
    one-move coalition, ratio       median 0.23
    the veto threshold                     0.50

One move of massing adds about 40% relative and closes nothing. The live measurement was
harsher than that offline estimate: of 164 coalitions priced during a running game, 10 (6%)
crossed 0.50 where no single stack did, and every one was a NEAR MISS -- single 0.47-0.50
tipping to 0.51-0.76. Aggregate force rescues marginal attacks; it cannot manufacture
decisive ones.

Decisive force needs turns. The winning game found that by accident: g001 held its army
together, waited to turn 7, crossed 0.51 and ran to 0.37 provinces/turn and peak 28. g000
spent its opening army on a turn-4 attack, lost a third of it (36 -> 23 troops) and never
recovered tempo. "Hold two more turns, gather at 3, then take 75" is the plan that wins, and
it was unrepresentable, so when it happened it was luck.

THE HARD PART IS NOT GATHERING, IT IS CHANGING YOUR MIND HONESTLY

A plan that cannot change is worse than none -- targets reinforce, stacks die, softer
provinces open. But a plan that changes without a recorded reason is drift wearing the
costume of deliberation. That is precisely what CivBench measured in LLM agents (RAG@10 of
48-65%: commitments stated, then silently dropped within ten turns), and
`agent/execution_monitor.py` -- itself CivBench-inspired -- already sets this project's
standard for single orders: "a dropped order requires an explicit reason to count as a
justified replan", with `dropped_unexplained` as its own status.

A multi-turn plan is held to that same standard. `review()` returns `(plan, reason)` and
NEVER drops a plan with `reason=None`. The reason names the number that changed.

DELIBERATELY PURE. No store, no observation, no model -- callers pass current beliefs in and
persist what comes out. That keeps the decision logic testable without a save, and it keeps
this module honest about what it does not know: it prices force COUNTS against a believed
defender estimate, which is the same ratio the existing gates use. It is not a calibrated
probability, and a plan clearing the threshold still has to pass `p_win` when it arrives.
"""
from __future__ import annotations


def propose(*, turn, target, target_est, sources, distance, horizon=3, threshold=0.5):
    """Form an assembly plan, or return None if even the full gathering falls short.

    `sources`   province -> movable soldiers it can contribute
    `distance`  province -> moves needed to reach `target`

    Contributors further than `horizon` are excluded rather than counted optimistically:
    inflating the expected force is the over-confidence this work exists to remove.
    Refusing to plan is a real answer -- a plan that arrives and loses costs three turns of
    tempo to discover.
    """
    if not target_est or target_est <= 0:
        return None
    joining = {p: n for p, n in sources.items()
               if n > 0 and distance.get(p) is not None and distance[p] <= horizon}
    if not joining:
        return None
    pooled = sum(joining.values())
    ratio = pooled / float(target_est)
    if ratio < threshold:
        return None
    # Arrival is set by the SLOWEST contributor. Arriving piecemeal is how a stack dies,
    # and it is what happened to g000 on turn 4.
    arrival = turn + max(distance[p] for p in joining)
    return {
        "target": target,
        "created_turn": turn,
        "arrival_turn": arrival,
        "sources": dict(joining),
        "distance": {p: distance[p] for p in joining},
        "expected_pooled": pooled,
        "expected_ratio": ratio,
        "target_est": float(target_est),
        "status": "active",
    }


def review(plan, *, turn, target_est, sources, threshold=0.5):
    """Re-price an existing plan against CURRENT beliefs. Returns (plan_or_None, reason).

    Called every turn. The plan is scored on what is believed now, never on the numbers it
    was born with. A surviving plan keeps its target and arrival turn so the commitment is
    real; a dropped one always carries a reason.
    """
    if plan is None:
        return None, None
    remaining = {p: n for p, n in plan["sources"].items() if sources.get(p, 0) > 0}
    lost = sorted(set(plan["sources"]) - set(remaining))
    if not remaining:
        return None, (
            f"abandoned: every contributing province ({', '.join(map(str, sorted(plan['sources'])))}) "
            f"no longer holds movable troops")
    # Contribute what is actually there now, not what was promised.
    remaining = {p: sources[p] for p in remaining}
    pooled = sum(remaining.values())
    if not target_est or target_est <= 0:
        return None, "abandoned: no current strength estimate for the target"
    ratio = pooled / float(target_est)
    if ratio < threshold:
        return None, (
            f"abandoned: {pooled} soldier(s) against an estimate now {target_est:.0f} "
            f"gives {ratio:.2f}, under the {threshold:.2f} threshold "
            f"(was {plan['expected_ratio']:.2f} against {plan['target_est']:.0f})")
    revised = dict(plan, sources=remaining, expected_pooled=pooled,
                   expected_ratio=ratio, target_est=float(target_est), status="active")
    if lost:
        # Still viable, but the loss is STATED. An agent that quietly re-plans is
        # indistinguishable from one that forgot.
        return revised, (
            f"continuing without province(s) {', '.join(map(str, lost))}; "
            f"{pooled} soldier(s) still gives {ratio:.2f}")
    if abs(ratio - plan["expected_ratio"]) > 1e-9:
        return revised, None
    return revised, None


def legs_for_turn(plan, *, turn):
    """Which provinces must move THIS turn for everyone to arrive together.

    A contributor departs when its remaining travel time exactly fills the turns left, so
    the near stacks HOLD while the far ones close. Sending the adjacent stack early is the
    piecemeal attack that cost g000 its opening army.
    """
    if plan is None:
        return {}
    left = plan["arrival_turn"] - turn
    if left <= 0:
        return {}
    return {p: n for p, n in plan["sources"].items() if plan["distance"].get(p) == left}
