"""Fixed competitive evaluator, independent of the player's tunable valuations.

Repeated engine resolutions form one starting-board block. A conservative exact
sign test across independent blocks requires consistent win-rate improvement;
it neither assumes common random numbers nor counts repeats as new boards.
Exploratory economic scores remain available separately in autoresearch.
"""

from collections import defaultdict
from math import comb

VERSION = "competitive-wins-v2"
ALPHA = 0.025  # two directions, familywise 0.05 for a single comparison


def _blocks(rows):
    blocks = defaultdict(list)
    for row in rows:
        board = row.get("board_id")
        if not isinstance(board, str) or not board:
            raise ValueError("competitive evaluation requires a content-derived board_id")
        won = row.get("won", False)
        if not isinstance(won, bool):
            raise ValueError("won must be a boolean engine outcome")
        if won and (row.get("truncated") or not row.get("terminated")):
            raise ValueError("a win requires a verified terminal outcome, never a turn cap")
        status = row.get("outcome_status")
        if status is not None:
            if status not in {"win", "loss", "truncated", "winner_unknown", "incomplete", "error"}:
                raise ValueError("unknown outcome_status")
            if won != (status == "win"):
                raise ValueError("won contradicts outcome_status")
            if status in {"win", "loss", "winner_unknown"} and not row.get("terminated"):
                raise ValueError("terminal outcome_status requires terminated")
            valid = row.get("outcome_label_valid")
            if valid is not None and valid != (status in {"win", "loss"}):
                raise ValueError("outcome_label_valid contradicts outcome_status")
        blocks[board].append(row)
    return blocks


def _tail(successes, n):
    return sum(comb(n, k) for k in range(successes, n + 1)) / (2**n) if n else 1.0


def compare(parent, child, *, min_n=8, alpha=ALPHA):
    from dominions.arena.autoresearch import Verdict

    if not 0 < alpha < 1:
        raise ValueError("competitive alpha must be in (0, 1)")

    p, c = _blocks(parent), _blocks(child)
    names = sorted(set(p) & set(c))
    reason = None
    if any(r.get("outcome_status") in ("winner_unknown", "incomplete") for r in parent + child):
        reason = "unresolved terminal outcomes cannot establish competitive improvement"
    elif set(p) != set(c):
        reason = "incomplete slate: every parent and child board is required"
    elif any(len(p[n]) != len(c[n]) for n in names):
        reason = "unbalanced resolutions: repeat counts must match per board"
    elif len(names) < min_n:
        reason = f"only {len(names)} independent boards; need {min_n}"
    if reason:
        return Verdict("UNSETTLED", len(names), 0, 0, 0, 0, 0, f"{VERSION}: {reason}")

    # Failed attempts stay in the denominator, even if a partial result claimed victory.
    def rate(rs):
        return sum((r.get("won", False) and (not r.get("failed")) for r in rs)) / len(rs)

    ps, cs = [rate(p[n]) for n in names], [rate(c[n]) for n in names]
    pm, cm = sum(ps) / len(ps), sum(cs) / len(cs)
    better = sum(b > a for a, b in zip(ps, cs))
    worse = sum(b < a for a, b in zip(ps, cs))
    up, down = _tail(better, better + worse), _tail(worse, better + worse)
    fp = sum(bool(r.get("failed")) for r in parent)
    fc = sum(bool(r.get("failed")) for r in child)
    verdict = "UNSETTLED"
    if cm > pm and up < alpha and fc == 0:
        verdict = "PROMOTE"
    elif cm < pm and down < alpha:
        verdict = "REJECT"
    reason = (
        f"{VERSION}: board-mean win rate {pm:.3f} -> {cm:.3f}; "
        f"exact sign-test tails up={up:.6g}, down={down:.6g}; "
        f"failures parent={fp}, child={fc}; alpha={alpha:.6g}; all attempts retained; "
        "promotion requires zero candidate failures and fresh confirmation"
    )
    return Verdict(
        verdict,
        len(names),
        pm,
        cm,
        cm - pm,
        sum(r.get("won", False) and not r.get("failed") for r in child),
        sum(r.get("won", False) and not r.get("failed") for r in parent),
        reason,
    )


def confirm(parent, child, fresh_parent, fresh_child, *, min_n=8, alpha=ALPHA):
    """Confirm a frozen candidate on previously unused starting boards.

    Call once per preregistered candidate. Repeated adaptive looks require a new
    experiment; this function does not implement sequential hypothesis testing.
    """
    from dataclasses import replace

    screen = compare(parent, child, min_n=min_n, alpha=alpha)
    validation = compare(fresh_parent, fresh_child, min_n=min_n, alpha=alpha)
    used = set(_blocks(parent)) | set(_blocks(child))
    fresh = set(_blocks(fresh_parent)) | set(_blocks(fresh_child))
    if used & fresh:
        return replace(validation, decision="UNSETTLED", why="confirmation reuses screening boards")
    if screen.decision != "PROMOTE" or validation.decision != "PROMOTE":
        return replace(
            validation,
            decision="UNSETTLED",
            why=f"screen={screen.decision}; confirmation={validation.decision}: {validation.why}",
        )
    return replace(validation, why="independent confirmation passed: " + validation.why)
