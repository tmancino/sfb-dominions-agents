"""Send the god to the battles that decide the game.

THE GAP THIS CLOSES. Our pretender carries by far the most magic strength in the empire
(13 total path levels against the 3-4 of any Master Smith we can recruit) and joined 7 of
the 163 real attack missions -- 4% -- across the four finished v12-round18 games
(`arena/campaign_autopsy.mage_commitment`). No rule holds him back: `deployment_planning`,
`agent/lanes/military.py` and `agent/tactics/concentration.py` carry no safety rule naming
the god. It is an accident of the selection mechanism. `military.py` only ever draws mage
support from commanders ALREADY standing in an attack's source province
(`mage_support.alternatives` over that stack's candidates), and nothing in the harness has
ever marched a caster TOWARD a fight. The lane already knows a powerful caster is worth
something once one happens to be in a battle -- `key_combat_assets` tags a 5+ path caster,
a high-value summon or the god and unlocks the gem-spend scripts -- but it had no mechanism
to put one there. This module is that mechanism, and only that.

WHAT COUNTS AS A MAJOR BATTLE, MEASURED. The user's proposal was "a battle committing 50%
of our troops". Measured on the same four games, a bare 50% share does NOT select the
battles that decide anything, because the denominator grows about tenfold over a game:
median troop commitment is 51.5% over turns 0-19 (a 95-troop army walking into independent
provinces) and 12.5-19.2% over turns 40+ (a ~1000-troop empire fighting real wars). At a
bare >= 50%, 24 of the 31 missions selected are `expand` marches on independents at median
turn 10, and exactly ONE is on the general's own `ascend`/`conquer` route. So the share is
kept -- it is the user's idea and it is the right quantity -- but it is read only on a
target a NATION holds, which is where the quartiles are real: among the 97 nation-held
missions the commitment quartiles are 11.3 / 18.3 / 32.6 percent. `MAJOR_BATTLE_TROOP_SHARE`
is that upper quartile, stated as 0.30. It selects 22 of the 163 missions, at median turn
61, median stack 195 troops, 75% of them taken -- the real wars, not the early walkovers.

WHAT "IN TIME" MEANS. A battle is resolved at the end of THIS turn, so only a key asset
standing one legal step from the target can actually fight in it (`JOIN`). Anything further
is an approach toward the front and is said to be exactly that, with no claim of joining
this battle and no capture value credited (`APPROACH`) -- the same honest shape, the same
owned-land `_path` corridor and the same 4-turn ceiling that
`agent/tactics/concentration.stage_unpriced` already uses for an ordinary reserve.

WHAT IS NOT RELAXED. This adds a commander to a march the lane has ALREADY chosen: every
alternative reaching here has passed the political gate, the 0.80 odds floor
(`CONQUEST_PRIORITY_PWIN`), force preservation and the expected-value floor. The odds floor
is re-read here as an explicit condition rather than assumed, so the god is never sent into
a fight the model does not already call a win, and a key asset standing in a province the
threat lane flags is kept home. No gate is lowered and no order's value is invented.
"""
from __future__ import annotations

from dominions.agent.types import ProposedOrder, Reason

#: The share of our WHOLE standing army (`belief_army_composition` role `troop`, the same
#: numerator and denominator `military.battle_severity` and `campaign_autopsy.mage_commitment`
#: use) that makes a nation-held target a major battle. MEASURED -- see the module docstring:
#: the upper quartile of troop commitment across the 97 nation-held attack missions of the
#: four finished v12-round18 games. A dot gene may RAISE it, never lower it.
MAJOR_BATTLE_TROOP_SHARE = 0.30

#: How far a key asset may be routed, in owned-land steps. The same ceiling
#: `agent/tactics/concentration.stage_unpriced` already applies to an ordinary staged
#: reserve. Only a one-step asset arrives in time to fight (see `JOIN` below).
MAJOR_BATTLE_MARCH_TURNS = 4


def troop_commitment(stack_n, own_army) -> float | None:
    """The share of everything we own that this one option commits.

    None when either term is missing -- no army belief, or an option with no priced stack.
    That stands the trigger down; it never reads as "not a major battle"."""
    if (own_army is None or own_army <= 0 or type(stack_n) is not int or stack_n < 0):
        return None
    return min(1.0, stack_n / own_army)


def key_asset_ids(obs, store, turn: int, chassis=()) -> dict[int, str]:
    """Our irreplaceable bodies alive this turn: instance id -> its evidence tag.

    Reuses `military.key_combat_assets`, the harness's own definition, offered every one of
    our living commanders rather than one stack's -- the whole point is to find the ones
    NOT in the force."""
    from dominions.agent.lanes.military import key_combat_assets

    ours = [u["instance_id"] for u in obs.units
            if u.get("nation") == obs.nation_id and u.get("is_commander")
            and not u.get("is_mount")]
    mages = list(store.read("belief_mage", turn=turn)) if store is not None else []
    tags = key_combat_assets(obs, ours, mages, chassis=chassis)
    out: dict[int, str] = {}
    for tag in tags:
        kind, _, iid = tag.partition(":")
        out[int(iid)] = kind
    return out


def reinforce(obs, ctx, alternatives, own_army, chassis=()) -> list[dict]:
    """Route a key asset into every major battle this lane has already chosen to fight.

    Mutates each qualifying alternative in place -- one move order and one reason, the way
    `unrest_patrol` and the scouting ride-along already extend an alternative. Returns one
    audit row per major battle considered, published by the caller as
    `ctx.features["key_asset_reinforcement"]`, so a battle that was major and reached by
    nobody is a refusal on the record rather than a silence.
    """
    from dominions.agent import value as V
    from dominions.agent.deployment_planning import committed_commanders
    from dominions.agent.force_members import with_ridden_mounts
    from dominions.agent.lanes.military import CONQUEST_PRIORITY_PWIN
    from dominions.agent.movement import refusal
    from dominions.agent.tactics.collector import _path

    store = ctx.features.get("beliefs")
    provinces = {p["province_id"]: p for p in obs.provinces}
    own = {p for p, r in provinces.items() if r.get("owner") == obs.nation_id}
    adjacency = {p: list(r.get("neighbours") or ()) for p, r in provinces.items()}
    threats = set(ctx.features.get("threats") or ())
    orderable = ctx.features.get("orderable")
    traits = ctx.features.get("movement_traits") or {}
    assets = key_asset_ids(obs, store, obs.turn, chassis=chassis)
    where = {u["instance_id"]: u.get("province") for u in obs.units
             if u.get("instance_id") in assets}
    rows: list[dict] = []
    for alt in alternatives:
        f = alt.features or {}
        target = f.get("to")
        if target is None or target not in provinces:
            continue
        share = troop_commitment(f.get("stack_n"), own_army)
        if share is None or share < MAJOR_BATTLE_TROOP_SHARE:
            continue
        row = {"target": target, "troop_share": round(share, 3),
               "p_win": f.get("p_win"), "owner_est": f.get("owner_est"),
               "routed": [], "refused": {}}
        rows.append(row)
        # An independent province is not a war. The share only reads as a MAJOR battle on a
        # target a nation holds -- the measured reason is in the module docstring.
        if f.get("owner_est") in (None, 0, 4):
            row["refused"]["target"] = "independent province: a big share of a small early army, not a war"
            continue
        p_win = f.get("p_win")
        if not isinstance(p_win, (int, float)) or p_win < CONQUEST_PRIORITY_PWIN:
            row["refused"]["odds"] = (f"p_win {p_win} below the {CONQUEST_PRIORITY_PWIN} attack floor: "
                                      "the god is never sent into a fight the model does not call a win")
            continue
        marching = set(f.get("priced_commanders") or ())
        busy = committed_commanders(ctx, target)
        for iid, kind in sorted(assets.items()):
            if iid in marching:
                row["refused"][str(iid)] = "already marching with this force"
                continue
            if iid in busy or (orderable is not None and iid not in orderable):
                row["refused"][str(iid)] = "committed to an earlier lane, or not in this turn's orders file"
                continue
            source = where.get(iid)
            if source is None or source not in provinces:
                row["refused"][str(iid)] = "no readable province for this commander"
                continue
            if source in threats:
                row["refused"][str(iid)] = "the threat lane flags this commander's own province; it stays"
                continue
            path = _path(source, target, adjacency, own)
            if path is None:
                row["refused"][str(iid)] = "no owned-land corridor to the battle"
                continue
            turns = len(path) - 1
            if not 1 <= turns <= MAJOR_BATTLE_MARCH_TURNS:
                row["refused"][str(iid)] = f"{turns} owned-land steps away; the ceiling is {MAJOR_BATTLE_MARCH_TURNS}"
                continue
            if any(p in threats for p in path):
                row["refused"][str(iid)] = "the route crosses a province the threat lane flags"
                continue
            body = with_ridden_mounts([u for u in obs.units if u["instance_id"] == iid], obs.units)
            if refusal(body, provinces[source], provinces[path[1]], traits):
                row["refused"][str(iid)] = "movement refused: terrain or border"
                continue
            joins = turns == 1
            basis = (f"{kind} routed {source}->{target} into a major battle: "
                     f"{share:.0%} of our standing army marches and the odds are {p_win:.2f}"
                     if joins else
                     f"{kind} approaching the front {source}->{path[1]} toward {target} "
                     f"({turns} owned-land steps): NO claim of joining this battle, which is "
                     "resolved this turn; reprice on arrival")
            tag = V.Valuation(0.0, "force", V.node_of(ctx), basis, raw=0.0, turns=turns,
                              win=None, win_basis="")
            alt.orders.append(ProposedOrder(
                method="move", commander_iid=iid,
                args={"destination": target if joins else path[1]}, valuation=tag))
            alt.trace.append(Reason(
                "key asset to a major battle",
                {"commander": iid, "kind": kind, "route": path, "target": target,
                 "troop_share": round(share, 3), "p_win": p_win,
                 "arrives_in_time": joins},
                basis))
            row["routed"].append({"commander": iid, "kind": kind, "route": path,
                                  "arrives_in_time": joins})
    return rows
