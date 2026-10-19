"""KNOWLEDGE GAPS -- what the intelligence side wants to know next, ranked and priced.

User 2026-09-05: "The intel system should rank knowledge it wants and the scout should be
assigned to move toward the current best opportunity to resolve those holes while sneaking."

A gap is a province whose state the beliefs cannot price: an owner nobody has seen, an
independent garrison never sighted or gone stale, a throne, an enemy border with no army
sighting. Each gap is priced in the scoring contract's currency (agent/value.py): a share of
the province's own gold value, because a gap's worth is the decision it unblocks -- the
attack odds cannot be priced for a garrison never seen, and a march into an unknown owner
is a political risk. The shares are priors (levers), stated on every row.
"""
from __future__ import annotations

from collections import deque

#: Share of a province's gold value that knowing it is worth, by what is missing (priors).
SHARE_UNKNOWN_OWNER = 0.10
SHARE_UNSEEN_GARRISON = 0.15
SHARE_STALE_GARRISON = 0.08
SHARE_ENEMY_BORDER = 0.08
# Decision-impact prior, not a learned expected value of information.
SHARE_BLOCKED_ARMY = 0.20
SHARE_THRONE = 0.20
DEFAULT_PROVINCE_GOLD = 500.0
#: A gap two steps out is worth this much of the same gap next door; three steps, the square.
DISTANCE_DECAY = 0.5
MAX_DISTANCE = 3


def distances_from(start: set[int], neighbours: dict[int, list[int]], limit: int = MAX_DISTANCE) -> dict[int, int]:
    """Province -> steps from any province in `start` over the neighbour graph, up to `limit`."""
    dist = {p: 0 for p in start}
    q = deque(start)
    while q:
        p = q.popleft()
        if dist[p] >= limit:
            continue
        for n in neighbours.get(p, []):
            if n not in dist:
                dist[n] = dist[p] + 1
                q.append(n)
    return dist


def rank_gaps(obs, store) -> list[dict]:
    """[{province, score, dist, why}] best first -- the intel side's wish list this turn."""
    turn = obs.turn
    own = {p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id}
    # the capital's record is untagged on some turns (no owner byte); where our units stand is
    # ours too -- without this the reach was empty and the wish list blank (turn 4, 2026-09-05)
    own |= {int(u["province"]) for u in obs.units if u.get("nation") == obs.nation_id and u.get("province")
           and any(p["province_id"] == u["province"] and p.get("owner") in (obs.nation_id, 0, None) for p in obs.provinces)}
    neighbours = {p["province_id"]: list(p.get("neighbours") or []) for p in obs.provinces}
    seen_owner = {p["province_id"]: p.get("owner") for p in obs.provinces}
    dist = distances_from(own, neighbours)
    owners = {b["province"]: b for b in store.read("belief_province_owner", turn=turn)} if store is not None else {}
    indep = {b["province"]: b for b in store.read("belief_indep", turn=turn)} if store is not None else {}
    values = {v["province"]: float(v.get("value_gold") or DEFAULT_PROVINCE_GOLD)
              for v in store.read("belief_province_value", turn=turn)} if store is not None else {}
    blocked = {
        row.get("to_province")
        for row in (store.read("belief_attack_option", turn=turn) if store is not None else [])
        if row.get("turn") == turn
        and row.get("from_province") in own
        and row.get("to_province") in neighbours.get(row.get("from_province"), [])
        and (row.get("stack_n") or 0) > 0
        and row.get("p_win") is None
        and (
            row.get("basis") == "national target has no visible garrison report"
            or (
                row.get("basis") == "national model does not cover current injuries"
                and hasattr(obs, "garrisons")
                and not obs.garrisons.get(row.get("to_province"))
                and not obs.garrisons.get(str(row.get("to_province")))
            )
        )
    }
    sighted = {s["province"] for s in getattr(obs, "sightings", [])}
    # Native scouting prose can describe an army even when the older aggregate
    # sighting parser supplies no row. Do not repeatedly buy the same report.
    sighted |= {p['province_id'] for p in obs.provinces
                if any(type(r.get('turn')) is int and r['turn'] == turn
                       and r.get('text', '').startswith((
                           'The province contains about ',
                           'The province seems to contain only one enemy unit.',
                           'The province is free from enemy military units.'))
                       for r in p.get('scout_message_reports', []))}
    out = []
    for pid, d in dist.items():
        if pid in own or d == 0:
            continue
        gold = values.get(pid, DEFAULT_PROVINCE_GOLD)
        owner_row = owners.get(pid)
        owner = owner_row["owner_est"] if owner_row else seen_owner.get(pid)
        known = bool(owner_row and owner_row.get("known"))
        why, share = [], 0.0
        if not known and not owner:
            why.append("owner unknown")
            share += SHARE_UNKNOWN_OWNER
        if not owner:                                   # independent as far as we know
            row = indep.get(pid)
            if row is None and pid not in sighted:
                why.append("garrison never seen")
                share += SHARE_UNSEEN_GARRISON
            elif row is not None and row.get("stale"):
                why.append("garrison stale")
                share += SHARE_STALE_GARRISON
        elif owner != obs.nation_id and pid not in sighted:
            why.append(f"nation {owner} border, no army seen")
            share += SHARE_ENEMY_BORDER
        if pid in blocked:
            why.append("current army blocked by missing report (decision-impact prior)")
            share += SHARE_BLOCKED_ARMY
        if share <= 0:
            continue                                    # nothing unknown: a seen throne is not a gap
        if pid in (getattr(obs, "thrones", None) or {}):
            why.append("throne")                        # a bonus on what is unknown there, never a gap by itself
            share += SHARE_THRONE
        score = gold * share * (DISTANCE_DECAY ** (d - 1))
        out.append({"province": pid, "score": round(score, 1), "dist": d, "gold": round(gold, 1), "why": ", ".join(why)})
    out.sort(key=lambda g: -g["score"])
    return out
