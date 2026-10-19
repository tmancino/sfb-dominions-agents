"""A fort builder's ASSIGNMENT, held across turns until the fort is built or the job
becomes impossible.

WHY THIS EXISTS, MEASURED. Every lane re-competes for every free commander every turn.
The only thing that ever protected a fort builder was the engine's own `fort_projects`
record (`mission_pool.construction_leaders`, `leader_missions.allocate`), and that record
does not exist until a REAL ``build`` order has been issued -- which cannot happen until
the builder has ARRIVED. A builder still walking to the site was therefore invisible as
"already committed" and was taken by another lane before he ever got there.

Measured read-only over the sixteen finished games of `v12-round52` .. `v12-round55`
(482 fort-building attempts recorded in the economy lane's own decision trace):

    same builder, same site next turn        94   19.5%
    site kept, a DIFFERENT builder chosen   164   34.0%
    builder kept, a different site           23    4.8%
    the whole project vanishes              201   41.7%

Only one attempt in five survived a single turn intact. Concretely, `v12-round52/g001`
site 51: eighteen attempts across turns 39-68, eleven different builders, each starting
the walk again from two to four hops away; the fort was never built. `v12-round54/g003`
site 53: nine attempts, eight builders, turns 22-30.

And the churn is not attrition. Of the 250 builders dropped from one turn to the next,
**249 were still issuing orders afterwards** -- they were alive and simply reassigned.
Exactly one was never seen again.

THE RULE (user direction, 2026-09-22): "Never reassign a builder until the fort is built,
or the situation becomes impossible -- such as losing the province."

So a commitment is released for exactly three observed reasons, and for nothing else:

* ``fort built`` -- the site now carries a fort. The job is done.
* ``province lost`` -- the site is observed under another owner. The user's own example.
* ``builder gone`` -- our own commander roster is readable and the builder is not in it.
  This is the one measured in the data above, once in 250. It is kept because it is a
  genuine, observable impossibility and because without it a single casualty would
  deadlock its site for the rest of the game.

An UNKNOWN is never a release. A province we cannot see this turn, or a roster we cannot
read, leaves the commitment standing: fog is not evidence that the job died.
"""

from dominions.agent.beliefs.store import TableSpec

TABLE = TableSpec(
    "fort_commitment",
    {"builder": "INTEGER", "province": "INTEGER", "started_turn": "INTEGER"},
    ("builder",),
)


def register(store):
    if store is None:
        return None
    store.register(TABLE)
    return store


def _store(ctx):
    store = getattr(ctx, "features", {}).get("beliefs") if ctx is not None else None
    return register(store)


def _carried(store, turn):
    """The newest standing commitments written on any turn BEFORE `turn`.

    A gap in the record is not a release: a turn the agent never planned (a crash,
    a resumed game) must not silently drop a project that is still under way.
    """
    rows = store.read("fort_commitment")
    prior = [row for row in rows if row["turn"] < turn]
    if not prior:
        return []
    newest = max(row["turn"] for row in prior)
    return [row for row in prior if row["turn"] == newest]


def _living_commanders(obs):
    """Our own commanders this turn, or None when the roster cannot be read.

    Our own units are never fogged, so an absent commander is a dead one -- but only
    if the roster itself was observed. An empty `units` is unreadable, not an empire
    without commanders.
    """
    units = getattr(obs, "units", None) or []
    ours = {
        u["instance_id"]
        for u in units
        if u.get("nation") == getattr(obs, "nation_id", None)
        and u.get("is_commander") is True
        and u.get("current_hp", 0) > 0
    }
    return ours or None


def _release_reason(row, obs):
    """Why this commitment is over, or None while it still stands."""
    by_province = {
        p["province_id"]: p for p in (getattr(obs, "provinces", None) or [])
        if not p.get("untagged")
    }
    site = by_province.get(row["province"])
    if site is not None:
        if site.get("has_fort") is True:
            return "the fort at province %d is built" % row["province"]
        owner = site.get("owner")
        if owner is not None and owner != getattr(obs, "nation_id", None):
            return "province %d is lost; its owner is now %s" % (row["province"], owner)
    living = _living_commanders(obs)
    if living is not None and row["builder"] not in living:
        return "builder %d is no longer among our commanders" % row["builder"]
    return None


def live(obs, ctx):
    """Standing (builder, site) commitments for THIS turn, with every release stated.

    Carried forward from the newest earlier turn, released only for an observed
    completion, an observed loss of the province, or an observed dead builder, and
    re-written at this turn so the next turn inherits them. Cached on the context: the
    economy lane asks `fort_investment.propose` three times a turn.
    """
    turn = getattr(obs, "turn", None)
    features = getattr(ctx, "features", None)
    if isinstance(features, dict):
        cached = features.get("fort_commitments")
        if isinstance(cached, dict) and cached.get("turn") == turn:
            return cached["held"]
    store = _store(ctx)
    held, released = [], []
    if store is not None and turn is not None:
        for row in _carried(store, turn):
            reason = _release_reason(row, obs)
            if reason:
                released.append({"builder": row["builder"], "province": row["province"],
                                 "reason": reason})
                continue
            held.append({"builder": row["builder"], "province": row["province"],
                         "started_turn": row["started_turn"]})
        store.write("fort_commitment", [
            dict(turn=turn, turn_seen=turn, confidence=1.0,
                 basis="fort builder held across turns until built, lost or dead",
                 **row) for row in held])
    if isinstance(features, dict):
        features["fort_commitments"] = {
            "turn": turn, "held": held, "released": released,
            "basis": ("no belief store; this turn carries no fort commitment"
                      if store is None else
                      "carried from the newest earlier turn; releases stated"),
        }
    return held


def builders(obs, ctx):
    """Commander ids no other lane may take: each is mid-project on a fort."""
    return {row["builder"] for row in live(obs, ctx)}


def sites(obs, ctx):
    """Provinces already spoken for by a standing commitment."""
    return {row["province"] for row in live(obs, ctx)}


def record(store, obs, ctx, applied, *, hosted):
    """Open or renew a commitment for every fort mission this turn actually SUBMITTED.

    Only an applied order counts, and only a hosted turn: a plan that never reached the
    orders file commits nobody. The site comes from the economy lane's own investment
    plan, so a builder still WALKING (a `move` along the plan's route) is recorded
    exactly like one already building.
    """
    if store is None or not hosted:
        return []
    register(store)
    turn = getattr(obs, "turn", None)
    if turn is None:
        return []
    ordered = {
        order.commander_iid for order in applied
        if order.commander_iid is not None and order.method in {"move", "build"}
    }
    plans = {}
    features = getattr(ctx, "features", {}) or {}
    for key in ("fort_investment", "fort_investments", "residual_fort_investment",
                "residual_fort_investments", "final_fort_investment",
                "final_fort_investments"):
        value = features.get(key)
        for plan in (value if isinstance(value, list) else [value]):
            if (isinstance(plan, dict) and plan.get("builder") in ordered
                    and isinstance(plan.get("province"), int)):
                plans[plan["builder"]] = plan["province"]
    # The engine's own record is the same commitment, already earned.
    for project in (getattr(obs, "nation_state", None) or {}).get("fort_projects") or []:
        for iid in project.get("builder_ids") or []:
            plans[iid] = project["province_id"]
    standing = {row["builder"]: row for row in live(obs, ctx)}
    rows = []
    for builder, province in sorted(plans.items()):
        prior = standing.get(builder)
        started = prior["started_turn"] if prior and prior["province"] == province else turn
        rows.append(dict(turn=turn, turn_seen=turn, confidence=1.0,
                         basis="submitted fort mission; builder held until built, lost or dead",
                         builder=builder, province=province, started_turn=started))
    store.write("fort_commitment", rows)
    return rows
