"""Public terrain and border eligibility shared by planning lanes.

## How far one turn's march reaches (dom6 manual, "General rules governing movement", p.47-49)

A move is not one province a turn. Every unit has a MAP MOVE allowance in points, and a
march spends `half-step out of the province it leaves` + `half-step into the province it
enters`, per province crossed, out of that allowance. The manual's own worked example --
Aethelwald, map move 22 -- crosses two provinces on one turn's orders and stops at the
third only because the third would cost 28. So a commander with points to spare and only a
neighbour's destination in its orders has thrown the rest of the turn's march away.

`HALF_STEP_COST` is the manual's table (p.47) and `LEGACY_MAPMOVE` the mod manual's own
conversion of the four old Dominions 4 values the data files still carry (`#mapmove`).

## What this module will NOT claim

The manual states that **armour reduces map move**, and states no formula anywhere we hold.
So a unit wearing armour has no provable budget here and `march_budget` returns None for it,
which leaves the caller on its existing single-hop behaviour. That is not caution for its
own sake -- it is measured. Three commanders were each ordered two hops (12 points of a
nominal 14) over our own plains in a real hosted turn (2026-09-18, savedgames `h032`,
`cap_g010` and `cap_g019`, engine 6.36, `--nosteam`):

| commander | armour encumbrance | ordered | where it stood after the host |
|---|---|---|---|
| Spy (1591) | 0 (leather cuirass + cap) | 1 -> 3 | **province 3** -- both hops |
| Commander of Ulm (114) | 5 (full chain, half helm, tower shield) | 1 -> 3 | province 1 -- **did not move at all** |
| Master Smith (325) | 1 (ring mail hauberk) | 1 -> 3 | province 1 -- **did not move at all** |

All three moved one hop when ordered one hop, so none of them was stuck. Two things come
out of that table and both are load-bearing here:

* the engine really does path a `.2h` destination two provinces away, and
* an order it cannot afford is **dropped whole** -- the mover does not fall back to the
  hop it could have made, it loses the turn. Over-reaching is strictly worse than the
  single hop we do today, so the budget is priced against the worst case (`SNOW_MARGIN`)
  and is refused outright wherever it cannot be proven.
"""

#: Points to leave, or to enter, a province of each terrain (dom6 manual p.47, "Half step
#: move cost for ground units"). `farm` and `mountains` are not in the printed table: farm
#: is plains with a farm bit and mountains is priced as highlands, the masks' nearest named
#: kind either way.
HALF_STEP_COST = {"plains": 3, "farm": 3, "cave": 4, "forest": 5, "waste": 5, "sea": 5,
                  "highlands": 6, "mountains": 6, "swamp": 7}

#: Entering a province that is not ours: +4, or +3 for a unit with stealth (manual p.47).
ENEMY_PROVINCE_COST = 4
STEALTH_ENEMY_PROVINCE_COST = 3

#: "Snow: +1" (manual p.47). Weather is not in the turn file and perception does not carry
#: it, so every province entered is priced AS IF it were snowing. An over-estimate costs at
#: worst the second hop; an under-estimate costs the whole turn's march (see the table above).
SNOW_MARGIN = 1

#: ## A river and a mountain pass open and shut WITH THE SEASON
#:
#: "Rivers may not be crossed unless the Cold scales in the provinces on both sides of that
#: river border are +1 or greater (the river is frozen) ... Mountain passes may be crossed if
#: the Heat scales in the provinces on both sides of that mountain border are +1 or greater"
#: (manual p.48) -- and that scale is NOT the fixed one a province was designed with:
#: "The heat scale of a province is affected by the current season and terrain in addition to
#: the dominion that is present. Summer makes it one step warmer and winter makes it one step
#: colder. Cave and outer planar provinces are not affected by seasons however." (manual p.86).
#:
#: The turn file carries the DOMINION scale alone, so the season has to be added back here.
#: Measured, not assumed, on 2026-09-21:
#:
#: * **the `.trn` scale does not move with the season.** 754 turn files from the finished
#:   `v12-round*` batches, bucketed by `turn % 12`, have modal heat 0 in every bucket --
#:   including buckets that must contain summer and winter months. A 34-turn controlled game
#:   (one seat, one AI, `season_cal`) holds its capital at heat -1 straight through year 0's
#:   winter, year 1's summer and year 2's winter.
#: * **a turn is a month and the calendar starts at Early Spring.** The engine stamps every
#:   province event with its month ("Late Spring in the year 1 of the ascension wars"). Over
#:   the per-turn snapshots of a real agent game, ten months first appear in the turn file
#:   exactly one turn after their own index -- and never sooner -- so `month = turn - 1`,
#:   counted from `Early Spring` at turn 1. The same floor holds over 749 `v12` turn files.
#:
#: What that is worth on the map we play (`Biddyn`, 20 river borders and 9 mountain passes):
#: over those 754 turn files, 11,424 river-border readings sat at cold 0 on both sides -- a
#: crossing the engine opens every winter that we refused all year -- and 407 permits rested
#: on cold exactly 1, which summer thaws, so the order would have been dropped whole.
MONTHS = ("Early Spring", "Spring", "Late Spring", "Early Summer", "Summer", "Late Summer",
          "Early Fall", "Fall", "Late Fall", "Early Winter", "Winter", "Late Winter")

#: `#terrain` bit 4096 (Map Making Manual p.4). A cave is exempt from the season (manual p.86).
CAVE_TERRAIN = 4096


def month_index(turn):
    """Which of `MONTHS` this turn falls in, or None when the turn is not a usable number."""
    try:
        number = int(turn)
    except (TypeError, ValueError):
        return None
    return (number - 1) % 12 if number >= 1 else None


def season_heat_shift(turn):
    """Steps of heat the season adds to every province this turn: +1 summer, -1 winter, else 0.

    None turn -> 0, which is the reading the agent had before the season was modelled at all.
    """
    index = month_index(turn)
    if index is None:
        return 0
    return {1: 1, 3: -1}.get(index // 3, 0)


def effective_heat(province, season_shift):
    """The heat scale the ENGINE reads for this province, or None when we cannot say.

    The season is added only where the province's terrain is KNOWN and is not a cave, because
    a cave is exempt (manual p.86) and an unknown terrain cannot be proven not to be one. That
    leaves an unknown-terrain province on the dominion-only reading it had before -- never on a
    guess that could open a border the engine will refuse.
    """
    heat = (province.get("scales") or {}).get("heat")
    if heat is None:
        return None
    terrain = province.get("terrain")
    if terrain is None or int(terrain) & CAVE_TERRAIN:
        return heat
    return heat + season_shift


#: The old Dominions 4 values the data files still carry, with the engine's own conversion:
#: "1 for heavy infantry, 2 for a lightly armed human or knights and 3 for light cavalry"
#: (mod manual, `#mapmove`), read against the Dominions 6 table on manual p.48 -- heavy
#: infantry 8, light infantry 14, light cavalry 20.
LEGACY_MAPMOVE = {1: 8, 2: 14, 3: 20}


def half_step(terrain):
    """Points to leave or to enter a province of this terrain, or None when it is unknown."""
    if terrain is None:
        return None
    from dominions.formats.map_file import terrain_name

    return HALF_STEP_COST.get(terrain_name(int(terrain)))


def step_cost(source, target, nation, *, stealth):
    """Movement points to march out of `source` and into `target`, or None when unknown.

    Priced against the worst case in both directions we cannot see: the snow surcharge is
    always charged, and a province whose owner we do not currently believe to be ours is
    charged the enemy surcharge.
    """
    out, into = half_step(source.get("terrain")), half_step(target.get("terrain"))
    if out is None or into is None:
        return None
    if target.get("owner") != nation:
        into += STEALTH_ENEMY_PROVINCE_COST if stealth else ENEMY_PROVINCE_COST
    return out + into + SNOW_MARGIN


def march_budget(type_id, traits):
    """Movement points this unit type can be PROVEN to have this turn, or None.

    None is not "zero" and not "one hop": it is "no number we can stand behind", and the
    caller keeps whatever it does today. Armour is why -- see the module docstring.
    """
    encumbrance = (traits.get("armour_enc") or {}).get(type_id)
    if encumbrance is None or encumbrance > 0:
        return None
    points = (traits.get("mapmove") or {}).get(type_id)
    return float(points) if points else None


def water_entry_refusal(army, terrain, water_types):
    """Require every member to breathe underwater; shared item capacity is not yet decoded."""
    if terrain is None or not int(terrain) & 4:
        return None
    missing = sorted({u["type_id"] for u in army if u["type_id"] not in water_types})
    return f"underwater entry unproven for unit types {missing}" if missing else None


def habitat_refusal(army, terrain, aquatic_types):
    """Do not assume aquatic units can live on land or in an unknown habitat."""
    aquatic = sorted({u["type_id"] for u in army if u.get("type_id") in aquatic_types})
    if not aquatic:
        return None
    if terrain is None:
        return f"aquatic habitat unproven for unit types {aquatic}"
    if not int(terrain) & 4:
        return f"aquatic units entering land unproven for unit types {aquatic}"
    return None


def border_refusal(army, source, target, river_types, mountain_types, *, season_shift=0):
    borders = source.get("border_types", {})
    kind = borders.get(target["province_id"], borders.get(str(target["province_id"]), 0))
    if kind & 4:
        return "impassable border"
    heat = [effective_heat(p, season_shift) for p in (source, target)]
    if kind & 2 and not all(h is not None and h <= -1 for h in heat):
        if any(u["type_id"] not in river_types for u in army):
            return "river crossing unproven: not frozen on both sides and force lacks crossing traits"
    if kind & 1 and not all(h is not None and h >= 1 for h in heat):
        if any(u["type_id"] not in mountain_types for u in army):
            return "mountain pass crossing unproven: not warm on both sides and force lacks survival traits"
    return None


def load_traits(db, *, turn=None):
    """Everything `refusal` needs about a force and about the turn it is marching in.

    `turn` carries the SEASON. Six lanes build their own traits dict from their own database
    handle rather than taking the coordinator's, and a lane that left the season out would
    price the same river differently from the lane standing beside it -- which is the very
    split PR #1571 fixed on a different pair of modules. So the season lives in the dict every
    one of them already builds, and a caller with no turn gets the dominion-only reading.
    """
    aquatic = {int(r[0]) for r in db.execute("select id from BaseU where cast(aquatic as real)>0")}
    water = {int(r[0]) for r in db.execute("select id from BaseU where cast(aquatic as real)>0 or cast(amphibian as real)>0 or cast(pooramphibian as real)>0 or cast(waterbreathing as real)>0")}
    river = water | {int(r[0]) for r in db.execute("select id from BaseU where cast(flying as real)>0 or cast(float as real)>0 or cast(swimming as real)>0")}
    mountain = {int(r[0]) for r in db.execute("select id from BaseU where cast(flying as real)>0 or cast(float as real)>0 or cast(mountainsurvival as real)>0")}
    return {"aquatic": aquatic, "water": water, "river": river, "mountain": mountain,
            "mapmove": _mapmove(db), "armour_enc": _armour_encumbrance(db),
            "season_heat_shift": season_heat_shift(turn)}


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _mapmove(db):
    """{type_id: map move points}, with the legacy 1/2/3 values converted as the engine does."""
    out = {}
    for uid, points in db.execute("select id, mapmove from BaseU"):
        unit, value = _int(uid), _int(points)
        if unit is None or value is None:
            continue
        out[unit] = LEGACY_MAPMOVE.get(value, value)
    return out


def _armour_encumbrance(db):
    """{type_id: total encumbrance of the armour it wears}. 0 is the only provable budget.

    A unit with a slot naming armour we cannot price is left OUT of the map rather than
    recorded as unarmoured, so `march_budget` refuses it like any other unknown.
    """
    weight = {}
    for aid, enc in db.execute("select id, enc from armors"):
        armour, value = _int(aid), _int(enc)
        if armour is not None and value is not None:
            weight[armour] = value
    out = {}
    for row in db.execute("select id, armor1, armor2, armor3, armor4 from BaseU"):
        unit = _int(row[0])
        if unit is None:
            continue
        total, known = 0, True
        for slot in row[1:]:
            armour = _int(slot)
            if armour is None:
                continue                      # an empty slot wears nothing
            if armour not in weight:
                known = False
                break
            total += weight[armour]
        if known:
            out[unit] = total
    return out


def refusal(army, source, target, traits):
    return (habitat_refusal(army, target.get("terrain"), traits.get("aquatic", set()))
            or water_entry_refusal(army, target.get("terrain"), traits.get("water", set()))
            or border_refusal(army, source, target, traits.get("river", set()), traits.get("mountain", set()),
                              season_shift=traits.get("season_heat_shift", 0)))
