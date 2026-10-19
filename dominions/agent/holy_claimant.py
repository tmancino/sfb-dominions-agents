"""Do we have anyone who can actually CLAIM a throne, and if not, what would it take?

Plain English. Owning a throne province scores nothing. A commander with Holy 3 or better
must stand on it and issue the claim order, and `agent/throne_claims.py` only believes the
claim once the engine's own message says so. Measured over batches v12-round35..40 (nation
60, coordinate `dominions_ulm_ma.199`), we captured 22 throne provinces and our points never
rose at all for 9 of them -- 41%. A planner that treats "we took the province" as "we scored"
is aiming at the wrong finish line two games in five.

So claimant availability is an INPUT to throne planning, not a downstream detail: a throne we
can storm tomorrow but cannot claim for twenty turns is slower to a point than a harder one
we can claim the turn it falls.

## Where a Holy 3 can come from -- read off gamedata.sqlite3, not assumed

**No unit in the game has innate Holy above 1.** Every one of the 4091 rows in `BaseU` carries
Holy blank (2955) or 1 (1136); `select count(*) from BaseU where holy not in ('','0','1')`
returns zero. Holy 3 is never recruited and never summoned. It has exactly two sources:

1. **The Prophet.** The appointment (map order 10, already implemented in
   `agent/lanes/church.py`) fixes the holder at an effective Holy 3 for the game. This is the
   primary and normally the only claimant. One at a time, and the title dies with the body.
2. **Items.** Five items in `BaseI` grant +1 Holy. Three are forgeable by the live pretender
   (`ma_ulm_golem_reinvig_farcaster_earth4.json`: Fire 3, Air 2, Astral 4, Earth 4, Nature 1):

   | item | id | slot | forge |
   |---|---|---|---|
   | Sword of Justice | 100 | **2-h wpn** | Fire 3 + Astral 3 |
   | Immaculate Shield | 181 | shield | Fire 3 + Astral 2 |
   | Crown of the Shah | 225 | crown | Fire 1 + Air 1 |

   The other two are out of reach: Sword of Injustice needs Death 4 and Ring of the False
   Prophet needs Glamour 4, and this god has neither.

**The three do not stack to +3.** Sword of Justice is a TWO-HANDED weapon, so it and the
shield cannot be worn together -- the most any body can carry from this list is +2, the crown
plus one of the other two. That matters, because it means a geared claimant cannot be built on
an ordinary commander: Commander of Ulm, Black Lord, Master Smith and Spy all carry no Holy at
all, and 0 + 2 is not 3.

**The backup claimant must be a priest.** Ulm MA's roster (`nation_roster`, nation 60, era 2)
holds exactly one Holy-capable recruit: the Black Acolyte, unit 1974, Holy 1. Holy 1 plus the
crown plus one of the shield or the sword is Holy 3, and that is the whole of the alternative.

So this module reports two real routes and no others, with the constraint that made them real.
"""
from __future__ import annotations

#: A throne claim needs this much Holy. `agent/throne_claims.py` enforces it on the order.
CLAIM_HOLY = 3
#: The Prophet appointment's fixed effective Holy (agent/lanes/church.py).
PROPHET_HOLY = 3
#: Ulm MA's only Holy-capable recruit: Black Acolyte, Holy 1 (nation_roster, nation 60, era 2).
PRIEST_UNIT = 1974
PRIEST_HOLY = 1
#: The +1 Holy items this god can forge, by slot. Verified against BaseI; see the docstring
#: for the two that need paths this god does not have.
HOLY_ITEMS = (
    {"item": 100, "name": "Sword of Justice", "slot": "weapon", "two_handed": True,
     "paths": {"F": 3, "S": 3}, "holy": 1},
    {"item": 181, "name": "Immaculate Shield", "slot": "shield", "two_handed": False,
     "paths": {"F": 3, "S": 2}, "holy": 1},
    {"item": 225, "name": "Crown of the Shah", "slot": "crown", "two_handed": False,
     "paths": {"F": 1, "A": 1}, "holy": 1},
)


def wearable_sets(paths):
    """Every set of forgeable Holy items one body can actually wear, best first.

    A two-handed weapon occupies the shield slot, so `Sword of Justice` and
    `Immaculate Shield` are mutually exclusive: this returns +2 at most, never +3.
    `paths` is our best forger's magic paths, e.g. {"F": 3, "S": 4, "A": 2}.
    """
    forgeable = [i for i in HOLY_ITEMS
                 if all(int(paths.get(p, 0)) >= level for p, level in i["paths"].items())]
    sets, seen = [], set()
    for first in forgeable:
        group = [first]
        for other in forgeable:
            if other is first:
                continue
            if other["slot"] in {g["slot"] for g in group}:
                continue
            if (other["two_handed"] and any(g["slot"] == "shield" for g in group)) or \
               (other["slot"] == "shield" and any(g["two_handed"] for g in group)):
                continue      # a two-handed weapon leaves no shield hand
            group.append(other)
        key = tuple(sorted(g["item"] for g in group))
        if key not in seen:
            seen.add(key)
            sets.append({"items": [g["item"] for g in group],
                         "names": [g["name"] for g in group],
                         "holy": sum(g["holy"] for g in group)})
    sets.sort(key=lambda s: (-s["holy"], s["items"]))
    return sets


def reported_holy(unit):
    """The Holy level the engine itself currently reports for this commander, else None.

    This is the same evidence `agent/throne_portfolio.py` uses to find claimants, and the
    same `agent/throne_claims.py` requires before it will emit a claim: the resolved
    combat inventory's stored magic paths, and only while perception marks it known and
    current. A prophet's Holy 3 is an INSTANCE fact -- the unit type still reads Holy 1 --
    so the type table cannot answer this question and is deliberately not consulted.
    """
    inventory = unit.get("combat_inventory")
    if not isinstance(inventory, dict) or inventory.get("known") is not True:
        return None
    paths = inventory.get("stored_magic_paths")
    if not isinstance(paths, dict):
        return None
    value = paths.get("H")
    return int(value) if type(value) is int else None


def claimants(obs, effective_holy=None):
    """Our LIVING commanders that can claim a throne today, with where each one stands.

    `effective_holy` defaults to `reported_holy`. A caller that already holds a richer reader
    -- `agent/lanes/church.py`'s `effective_holy`, which falls back to the unit type when the
    instance detail is missing -- may pass it instead.
    """
    effective_holy = effective_holy or reported_holy
    out = []
    for unit in getattr(obs, "units", None) or ():
        if (unit.get("nation") != obs.nation_id or not unit.get("is_commander")
                or (unit.get("current_hp") or 0) <= 0 or unit.get("province") is None):
            continue
        holy = effective_holy(unit)
        if holy is not None and holy >= CLAIM_HOLY:
            out.append({"instance_id": unit.get("instance_id"), "province": unit["province"],
                        "holy": holy})
    return sorted(out, key=lambda c: (c["province"], c["instance_id"] or 0))


def assess(obs, effective_holy=None, *, paths=None, prophet_appointed=False):
    """Can we claim a throne at all today, and if not, what is the real route to a claimant?

    Never guesses a probability. It answers with the routes the game actually offers and the
    constraint that rules the others out, so a caller can price them or refuse them.
    """
    live = claimants(obs, effective_holy)
    routes = []
    if not live:
        if not prophet_appointed:
            # Free, one order, immediate: this is the primary route and it costs no gold.
            routes.append({"route": "appoint_prophet", "holy": PROPHET_HOLY, "gold": 0,
                           "basis": "map order 10 fixes the holder at Holy 3 for the game "
                                    "(agent/lanes/church.py); no unit is ever recruited above Holy 1"})
        sets = [s for s in wearable_sets(paths or {}) if PRIEST_HOLY + s["holy"] >= CLAIM_HOLY]
        if sets:
            best = sets[0]
            routes.append({"route": "gear_a_priest", "holy": PRIEST_HOLY + best["holy"],
                           "unit": PRIEST_UNIT, "items": best["items"], "names": best["names"],
                           "basis": f"Black Acolyte (Holy {PRIEST_HOLY}, the only Holy recruit Ulm MA "
                                    f"has) wearing {' + '.join(best['names'])}; a two-handed weapon "
                                    f"leaves no shield hand, so no body reaches +3 from items alone"})
    return {"turn": getattr(obs, "turn", None), "claimants": live,
            "can_claim_today": bool(live), "routes": routes,
            "basis": ("a throne scores only when a Holy-3 commander claims it; 41% of our "
                      "captures (9 of 22, v12-round35..40) never scored a point"),
            "scope": "availability and the routes the game offers; no order and no funding asserted"}
