#!/usr/bin/env python3
"""ONE war at a time: which foreign nation our elective aggression is pointed at, and
which OTHER nations we have seen fighting each other.

Plain English. The diplomacy lane used to turn every nation the strategy lane or the
throne planner named into a declared war, so a game could open a second and a third
front while the first one was still unresolved. This module keeps that down to a single
CHOSEN enemy (nations that attack US are never filtered -- that is a fact, not a
choice), and it keeps that choice STICKY: once a focus is set it is re-examined only
when a real, observed event invalidates it, never merely because a turn passed.

The invalidating events, all of them observations this harness already makes:

* the focus nation was eliminated (`war_completion.reconcile`) or dropped out of the
  known nations;
* the focus is no longer a candidate of the strategy/throne planner AND is not fighting
  us, so nothing points at it any more;
* a THIRD-PARTY WAR involving one of the candidates was observed for the first time
  this turn -- a nation that is busy fighting somebody else is a materially different
  target than it was last turn, and that is exactly the moment to look again.

## Third-party wars: what we can really see

Two other nations fighting each other is visible to us only through the fog of war, so
this module reads the two witnesses this harness already decodes, and nothing else:

1. **A province changing hands between two other nations** on consecutive observed
   turns (`belief_province_owner`'s own input, `obs.provinces`). Measured in real
   games: `/private/tmp/abcap2/abcap1/g003/beliefs.sqlite3` records province flips
   `61 -> 4` and `4 -> 61` while we held neither, and four other games in that batch
   carry foreign flips as well.
2. **A battle block in our `.trn` with two foreign sides and none of ours**
   (`trn_battles.find_battles` via `obs.battles`) -- what a scout or a neighbouring
   army sees. Rarer than the ownership witness (none in the 10 battles of the 40
   late-game `.trn` files sampled on this box), so it is a second witness, not the
   primary one.

Both are strictly what we observed; nothing here assumes a god view of the map.
"""
from __future__ import annotations


def _pair(a: int, b: int) -> str:
    """A war between two nations has no direction: one key per unordered pair."""
    return f"{min(a, b)}:{max(a, b)}"


def observe_third_party_wars(obs, memory, known_nations: set[int]) -> dict:
    """Update (and return) the remembered wars between nations that are NOT us.

    Reads only what this turn observed. Province flips are attributed only when the
    previous observation is the immediately preceding turn, the same freshness rule the
    diplomacy lane already applies to captures taken FROM us -- an owner remembered
    from five turns ago cannot tell us who took the province.
    """
    wars = dict(memory.get("third_party_wars") or {})
    previous_owners = dict(memory.get("province_owners") or {})
    fresh = memory.get("ownership_turn") == obs.turn - 1

    def record(a: int, b: int, basis: str, province=None) -> None:
        key = _pair(a, b)
        existing = wars.get(key, {})
        wars[key] = {
            "nations": [min(a, b), max(a, b)],
            "first_seen": existing.get("first_seen", obs.turn),
            "last_seen": obs.turn,
            "province": province if province is not None else existing.get("province"),
            "basis": basis,
        }

    for province in obs.provinces:
        owner = province.get("owner")
        if owner is None or owner not in known_nations or owner == obs.nation_id:
            continue
        before = previous_owners.get(str(province["province_id"]))
        if (
            fresh
            and before is not None
            and before != owner
            and before in known_nations
            and before != obs.nation_id
        ):
            record(before, owner, "observed province changed hands between two other nations",
                   province["province_id"])

    for battle in obs.battles:
        sides = {int(n) for n, count in (battle.get("sides") or {}).items() if count}
        if obs.nation_id in sides:
            continue  # our own fight: the hostility path owns that, not this one
        foreign = sorted(n for n in sides if n in known_nations and n != obs.nation_id)
        for i, a in enumerate(foreign):
            for b in foreign[i + 1:]:
                record(a, b, "observed battle between two other nations",
                       battle.get("province"))

    memory["third_party_wars"] = wars
    memory["province_owners"] = {
        str(p["province_id"]): p.get("owner")
        for p in obs.provinces
        if p.get("owner") is not None
    }
    return wars


def fighting_someone_else(nation: int, wars: dict, us: int) -> bool:
    """Is this nation, by our own observation, already at war with a third party?"""
    return any(nation in war["nations"] and us not in war["nations"] for war in wars.values())


def select_focus(obs, memory, candidates, hostilities, known_nations, wars,
                 committed=()) -> tuple:
    """Return `(focus, basis)`: the ONE nation our elective aggression points at.

    `candidates` is this turn's ordered elective list (the strategy route's target
    first, then the throne planner's), `hostilities` the nations already fighting us,
    `committed` the wars we already declared. A nation fighting us outranks any plan:
    there is no choice to make about a war that is already happening. A war we already
    declared holds the focus until that nation is out of the game -- switching focus
    while a declared war stands would be exactly the two-front behaviour this is here
    to stop. Otherwise the standing focus is kept unless invalidated.
    """
    current = memory.get("war_focus") or {}
    focus = current.get("nation")
    hostile = {int(n) for n in hostilities} & known_nations
    committed = {int(n) for n in committed} & known_nations

    def alive(nation) -> bool:
        return nation in known_nations and (
            nation in candidates or nation in hostile or nation in committed)

    new_event = any(
        war.get("first_seen") == obs.turn
        and any(n in candidates or n in hostile for n in war["nations"])
        for war in wars.values()
    )
    if focus is not None and (focus in hostile or focus in committed):
        return focus, current.get("basis", "standing focus")
    if focus is not None and alive(focus) and not new_event:
        return focus, current.get("basis", "standing focus")

    # A recheck. Prefer a nation already fighting us (the war we are in is the war we
    # finish); then a candidate we have seen fighting somebody else, which is real
    # evidence of a divided enemy; then the planner's own order.
    for nation in candidates:
        if nation in hostile:
            return nation, "already fighting us"
    if hostile and focus in hostile:
        return focus, "already fighting us"
    distracted = [n for n in candidates if fighting_someone_else(n, wars, obs.nation_id)]
    if distracted:
        return distracted[0], "observed at war with a third party"
    if candidates:
        return candidates[0], "the plan's own target"
    return None, "no elective target"
