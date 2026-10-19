"""Named gem-spend contingencies: an idle gem pile must name its own blocker.

Three finished v12-round2 campaigns show the shape of the problem.  Counting
every turn-to-turn rise and fall of ``belief_gem_stock``, Earth was the only
currency this empire ever actually spent (g000 1138 gained / 1130 spent), and
five of the other eight piles were spent EXACTLY ZERO times while they kept
growing: g000 Death 436 gained / 0 spent and Nature 222 / 0, g001 Blood 490
gained / 9 spent and Nature 117 / 0, g002 Nature 87 / 0.  Nothing in the
harness ever said why.  A pile with no outlet looked the same as a pile being
saved on purpose, so a 436-gem Death hoard could sit through 200 turns without
one line of evidence.

This module answers one question per currency, every turn: how many gems of
this path could the empire physically spend, and if the answer is none, WHICH
precondition is missing.  Two real engine facts do the work:

* A commander gets ONE order a month (``documents/campaign-summary.md``), so
  the most the empire can spend on a path in a turn is, per eligible caster,
  the dearest ritual that caster may currently cast.  That is a counted
  ceiling, not an assumed appetite.
* The funding window is the one already used to price gems everywhere else
  (``configs/ritual_investments.yaml: funding_window_turns``); this module
  invents no second horizon.

Stock above that ceiling times that window is surplus by arithmetic, and the
ledger releases it: the magic lane re-prices a released path by the share of
the pile our own orders could ever claim, so the rituals the empire CAN cast
stop being refused on an opportunity cost the empire was never going to
collect.

ALCHEMY IS BIDIRECTIONAL, and an earlier version of this module said the
opposite.  The correction matters enough to keep the reasoning here.

The Convert Gems dialog gives every gem row a double-headed arrow with a click
target on EACH side.  Three native sweeps clicked only the left one, saw
``(a) Convert two astral pearls to one air gem``, and concluded there was no
reverse row -- generalising from a test that had never been run.  Clicking the
RIGHT icon of the Earth row shows ``(E) Convert two earth gem to one astral
pearl`` and moves real stock: earth 40 -> 34 against pearls 1 -> 4 over three
clicks, 2:1 every time, with the commander block still decoding to ``order=0``
afterwards (``documents/cast-forge.md``, "the dialog has TWO arrows per row").
The rulebook agrees, page 82 of ``documents/dom6manual.pdf`` (chunk rowid 317 of
``documents/dom6manuals.index.sqlite3``): "In general, alchemy can only convert
gems into Astral gems, or convert Astral gems into gems of any other type.
Either way, the rate is 2:1 old:new gems ... A commander can only perform
alchemy if he or she is in a province with a friendly laboratory."

So a Death or Nature hoard CAN become astral pearls, at two gems per pearl,
through the astral hub -- there is no direct row between two non-astral paths,
and chaining X -> Astral -> Y inside one turn costs an effective 4:1.  Blood
slaves are not on the dialog and are not alchemisable.

ACTUATION IS NOW REAL.  Alchemy still writes no order byte -- what it writes is
the nation gem treasury inside the same ``.2h``, at the very offsets
``formats/gem_treasury`` already reads.  Driving the real client against scratch
copies of one save and byte-diffing each result against a no-click control showed
the only payload bytes that move are two of those nine uint32 counters, in both
directions and on two different gem rows; hosting a hand-written file reproduced
the client's own post-host totals exactly (documents/alchemy-write.md).  So this
contingency now emits a real ``alchemise`` order through
``gym.env.DominionsEnv.alchemise`` instead of naming a blocker.

Separately, the four ``Alchemy``-named spells in gamedata (759 Distill Gold, 778
Alchemical Transmutation, 825 Transmute Fire, 856 Earth Gem Alchemy) are a
different mechanism entirely: they convert Fire or Earth gems into GOLD, and
touch no other path.
"""
from __future__ import annotations

import math
from pathlib import Path

from omegaconf import OmegaConf

GRAPH_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "magic_strategy_graphs.yaml"
INVESTMENT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ritual_investments.yaml"

#: Trigger vocabulary.  A contingency declaring anything else is a typo, not a
#: silently inert rule, so loading refuses it.
TRIGGERS = frozenset({
    # Stock exceeds what the empire could spend on this path inside the window.
    "surplus_above_window_demand",
    # Stock is real and no declared ritual of this path is castable at all.
    "hoard_without_outlet",
    # This path funds a verified non-ritual outlet when no ritual wants it.
    "idle_path_funds_scouting",
    # Surplus of a non-astral path is alchemised into the pearls astral is short of.
    "alchemy_surplus_to_astral",
    # Kept only to stop a refuted idea being re-proposed; never fires.
    "refuted",
})
STATUSES = frozenset({"live", "refuted"})

#: Alchemy, as the installed rulebook states it (dom6manual.pdf p.82, chunk 317
#: of dom6manuals.index.sqlite3) and as the Convert Gems dialog was natively
#: captured in BOTH directions (documents/cast-forge.md).
ALCHEMY_HUB = "astral"          # every conversion goes through the astral hub
ALCHEMY_RATE = 2                # two old gems buy one new gem, either way
#: Blood slaves are not gems: they are absent from the Convert Gems dialog
#: entirely, so no blood pile is alchemisable at any rate.
ALCHEMY_EXCLUDED = frozenset({"blood"})
#: Alchemy changes nation-level gem totals and writes NO commander order byte.
#: Those totals ARE decoded, and `formats/gem_treasury.convert` writes them at
#: the natively captured, host-verified offsets, so the conversion is orderable.
ALCHEMY_WRITER = "formats.gem_treasury.convert, via gym.env.DominionsEnv.alchemise"

#: The one non-ritual gem outlet this harness can already order, read off the
#: module that owns it (``agent/astral_scouting.py``): Astral Projection, 2
#: pearls, Thaumaturgy 1, Astral 1.
SCOUTING_SPELL_ID = 643
SCOUTING_COST = 2

#: What a gem-dump outlet may be, and which adapter spends it.  ``forge`` goes
#: through ``agent/thug_equipment.py`` (exact ``BaseI`` name lookup), ``ritual``
#: through the summon catalogue, ``order`` through the module it names.
OUTLET_KINDS = frozenset({"forge", "ritual", "order"})


def load_gem_dump_graph(path=None) -> dict:
    """Load the declared gem-dump graph; a malformed section refuses the file.

    The graph answers the half of the gem question the contingency ledger could
    not: what a surplus pile should try BEFORE it converts, and how many pearls
    the astral hub may want when it cannot cast one astral ritual.
    """
    raw = OmegaConf.to_container(OmegaConf.load(Path(path) if path else GRAPH_CONFIG),
                                 resolve=True)
    if raw.get("schema") != "dominions_magic_graph_v1":
        raise ValueError("unsupported magic graph schema")
    graph = raw.get("gem_dump_graph")
    if not isinstance(graph, dict) or not graph:
        raise ValueError("magic graph declares no gem dump graph")
    floor = graph.get("hub_non_ritual_floor_pearls")
    if isinstance(floor, bool) or not isinstance(floor, int) or floor < 0:
        raise ValueError("gem dump graph needs a nonnegative hub_non_ritual_floor_pearls")
    seen = set()
    for node in graph.get("nodes") or ():
        if not isinstance(node, dict) or node.get("id") in seen \
                or not set(node.get("needs") or ()).issubset(seen):
            raise ValueError("gem dump graph must be unique and topologically ordered")
        seen.add(node["id"])
    if not seen:
        raise ValueError("gem dump graph declares no nodes")
    outlets = graph.get("outlets")
    if not isinstance(outlets, dict) or not outlets:
        raise ValueError("gem dump graph declares no outlets")
    known = set(_PATH_NAMES.values())
    for path_name, rows in outlets.items():
        if path_name not in known:
            raise ValueError(f"gem dump outlets name an unknown currency {path_name!r}")
        # An empty list is a real answer: blood is not on the Convert Gems dialog
        # and has no dumpable outlet at all.  ``None`` is a typo, and refused.
        if not isinstance(rows, list):
            raise ValueError(f"{path_name}: gem dump outlets must be a list")
        for row in rows:
            if not isinstance(row, dict) or row.get("kind") not in OUTLET_KINDS:
                raise ValueError(f"{path_name}: a gem dump outlet needs a known kind")
            key = "item_id" if row["kind"] == "forge" else "spell_id"
            if isinstance(row.get(key), bool) or not isinstance(row.get(key), int):
                raise ValueError(f"{path_name}: a {row['kind']} outlet needs an integer {key}")
            if not isinstance(row.get("name"), str) or not row["name"].strip():
                raise ValueError(f"{path_name}: a gem dump outlet needs a name")
    # Blood can never reach the hub, so an outlet list for it would be a lie.
    if outlets.get("blood"):
        raise ValueError("blood slaves are not on the Convert Gems dialog and cannot be dumped")
    return graph


def dump_outlets(graph, path):
    """The declared outlets for one currency, in the order the graph ranks them."""
    return [dict(row) for row in (graph.get("outlets") or {}).get(path) or ()]


def load_contingencies(path=None) -> list[dict]:
    """Load the declared contingencies; a malformed entry refuses the file."""
    raw = OmegaConf.to_container(OmegaConf.load(Path(path) if path else GRAPH_CONFIG),
                                 resolve=True)
    if raw.get("schema") != "dominions_magic_graph_v1":
        raise ValueError("unsupported magic graph schema")
    entries = raw.get("gem_spend_contingencies")
    if not isinstance(entries, list) or not entries:
        raise ValueError("magic graph declares no gem spend contingencies")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("a gem spend contingency must be a mapping")
        for key in ("id", "trigger", "status", "why"):
            if not isinstance(entry.get(key), str) or not entry[key].strip():
                raise ValueError(f"gem spend contingency needs a {key}")
        if entry["trigger"] not in TRIGGERS:
            raise ValueError(f"{entry['id']}: unknown gem spend trigger {entry['trigger']!r}")
        if entry["status"] not in STATUSES:
            raise ValueError(f"{entry['id']}: unknown gem spend status {entry['status']!r}")
        if (entry["trigger"] == "refuted") != (entry["status"] == "refuted"):
            raise ValueError(f"{entry['id']}: a refuted contingency must carry the refuted trigger")
        paths = entry.get("paths")
        known = set(_PATH_NAMES) | set(_PATH_NAMES.values())
        if paths is not None and (not isinstance(paths, list) or not paths
                                  or any(p not in known for p in paths)):
            raise ValueError(f"{entry['id']}: paths must name declared gem currencies")
        if entry["trigger"] == "alchemy_surplus_to_astral" and paths is not None:
            named = {_PATH_NAMES.get(p, p) for p in paths}
            # Astral is the hub, not a source, and blood slaves are not on the
            # Convert Gems dialog at all -- either would be a silently dead rule.
            bad = named & ({ALCHEMY_HUB} | ALCHEMY_EXCLUDED)
            if bad:
                raise ValueError(
                    f"{entry['id']}: {', '.join(sorted(bad))} cannot be alchemised "
                    "into astral pearls")
        floor = entry.get("floor_gems")
        if floor is not None and (isinstance(floor, bool) or not isinstance(floor, int)
                                  or floor < 0):
            raise ValueError(f"{entry['id']}: floor_gems must be a nonnegative integer")
        if entry["id"] in seen:
            raise ValueError(f"duplicate gem spend contingency {entry['id']!r}")
        seen.add(entry["id"])
    return [dict(entry) for entry in entries]


def funding_window_turns(path=None) -> int:
    """The single funding horizon already used to price gems for investments."""
    config = OmegaConf.to_container(
        OmegaConf.load(Path(path) if path else INVESTMENT_CONFIG), resolve=True)
    window = config.get("funding_window_turns")
    if (isinstance(window, bool) or not isinstance(window, (int, float))
            or not math.isfinite(window) or window <= 0):
        raise ValueError("gem spend contingencies need a positive funding window")
    return int(window)


def unlock_reservation_levels(path=None) -> int:
    """How many research levels short a ritual may be and still hold its gems.

    MEASURED, not guessed.  Across the four finished v12-round8 games, counting
    every one-level climb in `belief_research`: ONE level took a median 4 turns
    (n=156, mean 8.4), TWO levels a median 9.5 turns (n=130).  The funding
    window these gems are already priced against is 6 turns
    (`configs/ritual_investments.yaml: funding_window_turns`), so a ritual one
    level short is expected to unlock INSIDE that window and two levels short is
    not.  The default is therefore 1, and a reservation for a level the empire
    is nowhere near is refused rather than carried for forty turns.
    """
    config = OmegaConf.to_container(
        OmegaConf.load(Path(path) if path else INVESTMENT_CONFIG), resolve=True)
    levels = config.get("unlock_reservation_levels", 1)
    if (isinstance(levels, bool) or not isinstance(levels, int) or levels < 0):
        raise ValueError("unlock reservation levels must be a nonnegative integer")
    return levels


#: The nine gem currencies, same spelling the observation and every other gem
#: module already use (``booster_chain._PATH_NAMES``).
_PATH_NAMES = {"F": "fire", "A": "air", "W": "water", "E": "earth", "S": "astral",
               "D": "death", "N": "nature", "G": "glamour", "B": "blood"}


def declared_rituals(nation_id, *, gamedata_db, package_path=None, graph_path=None):
    """Every declared ritual of both catalogues, priced from the installed rules.

    The catalogue merge is ``summon_selection.merged_profiles`` -- the same one
    the magic lane already buys from -- plus the global enchantments, so this
    ledger measures demand against exactly the spells the empire can order, not
    against a private list.
    """
    from dominions.agent.booster_chain import _spell_rule
    from dominions.agent.global_rituals import catalog as global_catalog
    from dominions.agent.summon_selection import merged_profiles

    profiles, _rejected = merged_profiles(nation_id, gamedata_db=gamedata_db,
                                          package_path=package_path, graph_path=graph_path)
    spell_ids = {int(p["spell_id"]) for p in profiles}
    globals_ = {int(row["spell_id"]) for row in global_catalog()}
    spell_ids.update(globals_)
    rituals = []
    for spell_id in sorted(spell_ids):
        rule = _spell_rule(gamedata_db, spell_id)
        if rule is None:
            continue
        primary = int(rule["path1"])
        if not 0 <= primary < len("FAWESDNGB"):
            continue
        cost = int(rule["gemcost"])
        if cost <= 0:
            continue  # a free ritual consumes no pile and cannot drain a hoard
        rituals.append({
            "spell_id": spell_id,
            "name": str(rule["name"]),
            "gem_path": _PATH_NAMES["FAWESDNGB"[primary]],
            "gem_cost": cost,
            "school": int(rule["school"]),
            "research_level": int(rule["researchlevel"]),
            "requirements": dict(rule["requirements"]),
            # A global is permanent, once-per-world and cast by a portfolio that
            # runs AFTER the summons in the magic lane.  A summon is re-orderable
            # every turn.  That asymmetry is why the reservation below treats the
            # two differently on a global's very unlock turn.
            "global": spell_id in globals_,
        })
    return rituals


def _missing(rule, levels, casters):
    """Why this empire cannot cast this ritual right now, in plain words."""
    reasons = []
    level = levels.get(rule["school"])
    if level is None:
        reasons.append("current research levels are not observed this turn")
    elif level < rule["research_level"]:
        reasons.append(
            f"research school {rule['school']} is level {level}, "
            f"below the required {rule['research_level']}")
    if not any(all(c["paths"].get(path, 0) >= need
                   for path, need in rule["requirements"].items())
               for c in casters):
        reasons.append(
            "no living laboratory caster holds "
            + ", ".join(f"{path}{need}" for path, need in sorted(rule["requirements"].items())))
    return reasons


def _research_short(rule, levels):
    """Levels of its own school this ritual still lacks, or None when unknown."""
    level = levels.get(rule["school"])
    if level is None:
        return None
    return max(0, int(rule["research_level"]) - int(level))


def _caster_ready(rule, casters):
    """True when a living laboratory caster already holds every required path."""
    return any(all(caster["paths"].get(path, 0) >= need
                   for path, need in rule["requirements"].items())
               for caster in casters)


def unlock_reservation(rows, levels, casters, *, levels_ahead):
    """Gems to HOLD for a ritual of this path that only research still blocks.

    A ritual counts here only when research is the LAST gate: a living
    laboratory caster already holds the paths, and the school is within the
    measured window of the level it needs.  That is deliberately the narrow
    reading of "almost researchable" -- gems are never held for a caster the
    empire does not have, so the reservation can never starve a certain purchase
    for a ritual nothing could cast anyway.

    The held amount is the DEAREST such ritual, never their sum.  A commander
    gets one order a month, so one unlock turn can pay for one of them; summing
    would hold gems no single turn could ever spend.
    """
    if (isinstance(levels_ahead, bool) or not isinstance(levels_ahead, int)
            or levels_ahead < 0):
        raise ValueError("unlock reservation levels must be a nonnegative integer")
    held, reserved_for = 0, []
    for rule in rows:
        short = _research_short(rule, levels)
        if short is None or short > levels_ahead or not _caster_ready(rule, casters):
            continue
        if short == 0 and not rule.get("global"):
            # Only a GLOBAL holds its gems on the turn it is already legal.  It
            # is cast by a portfolio that runs after the summons, so without
            # this the pile is gone before it is asked for: v12-round8 g003
            # turn 105, Enchantment reached 6 and a 65-gem summon took 65 of the
            # 69 Earth gems in the same turn's orders.  An ordinary summon
            # reserves nothing at zero -- it is re-orderable next turn, and
            # holding for it would just block its cheaper siblings.
            continue
        reserved_for.append({"spell_id": rule["spell_id"], "name": rule["name"],
                             "gem_cost": rule["gem_cost"], "school": rule["school"],
                             "research_level": rule["research_level"],
                             "levels_short": short})
        held = max(held, int(rule["gem_cost"]))
    reserved_for.sort(key=lambda row: (-row["gem_cost"], row["spell_id"]))
    return held, reserved_for


def path_capacity(obs, *, gamedata_db, rituals=None, package_path=None, graph_path=None,
                  levels_ahead=None):
    """Per-path: the most gems one turn of orders could actually spend, and why not.

    ``max_spend_per_turn`` counts one cast per eligible caster of the dearest
    ritual that caster may currently cast -- the engine's own one-order-a-month
    ceiling, not an assumed appetite.  A path whose ceiling is zero names every
    blocker instead of reading as "nothing wanted".

    ``forge_reservation`` is the OTHER half of that question, and it used to be
    missing entirely: this ledger measured demand against the declared RITUAL
    catalogue alone, so a path whose real use is FORGING read as a dead
    currency and was converted first.  Live v12-round42/g001: on turn 98 the
    whole Fire pile (66 gems) and the whole Air pile (42) went to pearls in one
    turn; Fire then sat at two gems or fewer for 54 of the game's 160 turns and
    Air for 67, while that same game ordered Lightless Lantern (F1) sixteen
    times, Charcoal Shield (E2+F1) nine times and Owl Quill (A1) eleven times.
    The number comes from `adaptive_strategy.gem_reservation`, a composable
    per-nation graph node, because what a nation must keep gems FOR depends on
    the kit it can really forge; a nation that graph does not support reserves
    nothing and this ledger behaves exactly as it did before.
    """
    from dominions.agent.adaptive_strategy import gem_reservation
    from dominions.agent.booster_chain import _current_casters
    from dominions.agent.research_state import observed_levels

    if gamedata_db is None:
        raise ValueError("gem spend contingencies need the native rules database")
    rituals = declared_rituals(obs.nation_id, gamedata_db=gamedata_db,
                              package_path=package_path,
                              graph_path=graph_path) if rituals is None else rituals
    casters = _current_casters(obs, gamedata_db)
    levels = observed_levels(obs)
    levels_ahead = unlock_reservation_levels() if levels_ahead is None else int(levels_ahead)
    stock = dict((getattr(obs, "nation_state", None) or {}).get("gem_stock_by_path") or {})
    forge_plan = gem_reservation(obs, gamedata_db=gamedata_db, levels=levels)
    forge_held = dict(forge_plan.by_path)
    capacity = {}
    for path in sorted(set(_PATH_NAMES.values())):
        rows = [r for r in rituals if r["gem_path"] == path]
        castable, blocked, per_caster = [], [], []
        for rule in rows:
            reasons = _missing(rule, levels, casters)
            if reasons:
                blocked.append({"spell_id": rule["spell_id"], "name": rule["name"],
                                "gem_cost": rule["gem_cost"], "missing": reasons})
            else:
                castable.append({"spell_id": rule["spell_id"], "name": rule["name"],
                                 "gem_cost": rule["gem_cost"]})
        for caster in casters:
            affordable = [r for r in rows
                          if not _missing(r, levels, casters)
                          and all(caster["paths"].get(p, 0) >= n
                                  for p, n in r["requirements"].items())]
            if affordable:
                per_caster.append(max(r["gem_cost"] for r in affordable))
        blocked.sort(key=lambda row: (row["gem_cost"], row["spell_id"]))
        held, reserved_for = unlock_reservation(rows, levels, casters,
                                                levels_ahead=levels_ahead)
        capacity[path] = {
            # Gems this path must stop reading as free surplus, because a ritual
            # whose only remaining gate is a nearly-reached research level will
            # want them the turn it unlocks.
            "unlock_reservation": held,
            "unlock_reserved_for": reserved_for,
            "unlock_reservation_levels": levels_ahead,
            # Gems this path must stop reading as free surplus because a real,
            # currently forgeable item of this nation's declared kit will want
            # them.  Priced natively, per item, once -- never a rate.
            "forge_reservation": int(forge_held.get(path, 0)),
            "forge_reserved_for": [dict(row) for row in forge_plan.items
                                   if path in (row.get("costs_by_path") or {})],
            "forge_reservation_basis": forge_plan.instance.definition_id,
            "stock": int(stock.get(path) or 0),
            "stock_observed": stock.get(path) is not None,
            "max_spend_per_turn": sum(per_caster),
            "eligible_casters": len(per_caster),
            # Alchemy needs only a magically skilled commander at a friendly lab
            # (dom6manual.pdf p.82) -- no research, no path level in the currency
            # being converted.  `_current_casters` already enforces exactly that.
            "laboratory_casters": len(casters),
            # Alchemy needs A caster at a lab, not a specific one, so the order
            # names the lowest instance id for a stable, replayable plan.
            "laboratory_caster_ids": sorted(int(c["id"]) for c in casters),
            "castable": sorted(castable, key=lambda row: (-row["gem_cost"], row["spell_id"])),
            "cheapest_blocked": blocked[0] if blocked else None,
            "declared_rituals": len(rows),
        }
    return capacity


def hub_demand(hub, *, hub_floor=0):
    """Pearls the astral hub may want this turn, ritual demand or not.

    A hub with no castable astral ritual has a near-term RITUAL demand of zero,
    and an earlier version of this module stopped there -- so an empire whose
    astral catalogue was out of reach could never convert anything, however dead
    the pile beside it.  v12-round12/g001 is that bug in one line: alchemy ran 25
    times between turns 37 and 63 and never again in 116 further turns; glamour
    climbed 4 -> 351 while astral sat at ONE pearl from turn 126 to the end and
    Astral Projection -- a real 2-pearl order, cast 733 times across 31 of the 37
    games -- stopped dead at turn 125 for want of pearls.

    ``hub_floor`` is that missing demand, and it is counted, not assumed: one
    order a month, one caster, over the shared funding window, at the price of
    the one non-ritual astral outlet this harness already orders.
    """
    return max(int(hub["near_term_demand"]), int(hub_floor))


def alchemy_plan(capacity, wanted, *, floor=ALCHEMY_RATE, hub_floor=0):
    """Which surplus gems to alchemise into pearls, sharing ONE pearl shortfall.

    The shortfall is a single number for the whole empire, so every path must
    draw on the same budget: six hoards each promising to cover it would promise
    six times the pearls astral can use.  Dead currencies go first -- a path with
    no castable ritual of its own loses nothing by being converted -- and the
    rest follow by descending surplus, with the path name as a stable tiebreak so
    the same turn always yields the same plan.
    """
    hub = capacity.get(ALCHEMY_HUB)
    if hub is None or not hub.get("stock_observed"):
        return {}
    # pearls still wanted, counting the hub's non-ritual floor
    budget = max(0, hub_demand(hub, hub_floor=hub_floor) - hub["stock"])
    plan = {}
    eligible = [p for p in wanted
                if p != ALCHEMY_HUB and p not in ALCHEMY_EXCLUDED
                and (capacity.get(p) or {}).get("stock_observed")
                and capacity[p].get("laboratory_casters")
                and capacity[p]["stock"] >= max(floor, ALCHEMY_RATE)]
    # "Dead currency first" must mean dead to FORGING as well as to casting.
    # Keyed on the ritual ceiling alone, Fire and Air read as dead in every MA
    # Ulm game and were converted ahead of genuinely unusable piles, while the
    # nation's own Charcoal Shields and Owl Quills went on being ordered.
    eligible.sort(key=lambda p: (capacity[p]["max_spend_per_turn"] > 0
                                 or capacity[p].get("forge_reservation", 0) > 0,
                                 -capacity[p]["surplus"], p))
    for path in eligible:
        if budget <= 0:
            break
        gems = min(capacity[path]["surplus"], budget * ALCHEMY_RATE)
        gems -= gems % ALCHEMY_RATE
        if gems < ALCHEMY_RATE:
            continue
        plan[path] = gems
        budget -= gems // ALCHEMY_RATE
    return plan


def ledger(obs, *, gamedata_db, contingencies=None, window=None, rituals=None,
           package_path=None, graph_path=None, config_path=None, levels_ahead=None,
           dump_graph=None):
    """Fire every declared contingency against this turn's real gem facts.

    Returns the per-path capacity, one record per fired contingency, and
    ``release`` -- the gems per path the magic lane may price at its floor
    because no near-term order of ours could have claimed them.
    """
    import sqlite3

    declared = load_contingencies(config_path) if contingencies is None else contingencies
    dump_graph = load_gem_dump_graph(config_path) if dump_graph is None else dump_graph
    hub_floor = int(dump_graph["hub_non_ritual_floor_pearls"])
    window = funding_window_turns() if window is None else int(window)
    if window <= 0:
        raise ValueError("gem spend contingencies need a positive funding window")
    try:
        capacity = path_capacity(obs, gamedata_db=gamedata_db, rituals=rituals,
                                 package_path=package_path, graph_path=graph_path,
                                 levels_ahead=levels_ahead)
    except sqlite3.Error as error:
        # A rules database that cannot answer the ritual price query leaves this
        # ledger with nothing to measure surplus against.  Say so and claim
        # nothing: a silent empty ledger would read as "every pile is needed".
        return {"turn": obs.turn, "window_turns": window, "paths": {},
                "fired": [], "release": {}, "reserve": {},
                "refuted": [e["id"] for e in declared if e["status"] == "refuted"],
                "blockers": [f"the installed rules database cannot price the declared "
                             f"rituals ({error}); no gem currency was assessed this turn"],
                "basis": "no assessment: the native ritual catalogue did not load"}
    for path, row in capacity.items():
        # A ritual one research level from unlocking is near-term demand too.
        # Leaving it out is what let a pile be spent down to fourteen gems the
        # turn a global became legal (v12-round8 g003: Enchantment reached 6 on
        # turn 105 with 69 of the 70 Earth gems Riches from Beneath needs, then
        # 55 gems went to a summon on turn 106 and the pile did not clear 70
        # again until turn 116 -- an eleven-turn catch-up after the unlock).
        # Forging is near-term demand too, and leaving it out is what made a
        # forge-only path read as a dead currency and convert FIRST.  It is
        # added, not maxed, because a mage who forges this month is not the
        # mage who casts: the two claims are on different orders.
        row["near_term_demand"] = (row["max_spend_per_turn"] * window
                                   + row["unlock_reservation"]
                                   + row["forge_reservation"])
        row["surplus"] = max(0, row["stock"] - row["near_term_demand"])
    fired, release, blockers = [], {}, []
    reserve = {path: row["unlock_reservation"] for path, row in capacity.items()
               if row["unlock_reservation"]}
    for entry in declared:
        if entry["status"] != "live":
            continue
        floor = int(entry.get("floor_gems") or 0)
        wanted = entry.get("paths") or sorted(set(_PATH_NAMES.values()))
        wanted = [_PATH_NAMES.get(p, p) for p in wanted]
        plan = None  # the alchemy allocation, computed once per declaring entry
        for path in wanted:
            row = capacity.get(path)
            if row is None or not row["stock_observed"]:
                continue
            record = {"contingency": entry["id"], "trigger": entry["trigger"], "path": path,
                      "turn": obs.turn, "stock": row["stock"],
                      "near_term_demand": row["near_term_demand"],
                      "max_spend_per_turn": row["max_spend_per_turn"],
                      "window_turns": window, "why": entry["why"]}
            if entry["trigger"] == "surplus_above_window_demand":
                if row["max_spend_per_turn"] <= 0 or row["surplus"] < max(floor, 1):
                    continue
                record.update(action="release", release_gems=row["surplus"],
                              outlets=row["castable"][:3])
                release[path] = max(release.get(path, 0), row["surplus"])
            elif entry["trigger"] == "hoard_without_outlet":
                if row["max_spend_per_turn"] > 0 or row["stock"] < max(floor, 1):
                    continue
                blocked = row["cheapest_blocked"]
                record.update(
                    action="refused",
                    refused=(f"{row['stock']} {path} gems have no castable declared ritual; "
                             + ("the cheapest declared one is "
                                f"{blocked['name']} ({blocked['gem_cost']} gems): "
                                + "; ".join(blocked["missing"])
                                if blocked else
                                f"no ritual of any catalogue is paid in {path} gems")),
                    # A pile with no castable RITUAL may still have a forged
                    # outlet the ritual catalogue never sees, so the record names
                    # what the dump graph would have bought with it.
                    dump_outlets=dump_outlets(dump_graph, path),
                    declared_rituals=row["declared_rituals"])
            elif entry["trigger"] == "idle_path_funds_scouting":
                if row["max_spend_per_turn"] > 0 or row["stock"] < max(floor, SCOUTING_COST):
                    continue
                # Astral Projection is already a live order (agent/astral_scouting.py,
                # native range verified through distance 5, UI maximum 7) and it is
                # gated on stock, not on a gem price -- so this records the funded
                # cast count rather than pretending a price discount would move it.
                record.update(action="redirect", outlet_module="agent.astral_scouting",
                              outlets=[{"spell_id": SCOUTING_SPELL_ID,
                                        "name": "Astral Projection",
                                        "gem_cost": SCOUTING_COST}],
                              funded_casts=row["stock"] // SCOUTING_COST)
            elif entry["trigger"] == "alchemy_surplus_to_astral":
                # Only ever move gems the empire's own orders could not claim into
                # pearls the empire's own orders are short of.  Both halves are the
                # same counted one-order-a-month ceiling used everywhere else here;
                # neither is an appetite, and the shortfall is shared once across
                # every path rather than promised to each of them.
                if plan is None:
                    plan = alchemy_plan(capacity, wanted, floor=floor, hub_floor=hub_floor)
                convertible = plan.get(path, 0)
                if convertible < ALCHEMY_RATE:
                    continue
                hub = capacity[ALCHEMY_HUB]
                alchemists = row.get("laboratory_caster_ids") or []
                if not alchemists:
                    # The rulebook precondition is a commander at a friendly lab.
                    # Without one there is no one to make the trade, and saying so
                    # is the honest record -- not a conversion nobody can perform.
                    blockers.append(
                        f"{row['surplus']} surplus {path} gems could alchemise, but no "
                        "commander of ours stands at a friendly laboratory this turn")
                    continue
                record.update(
                    action="convert", hub=ALCHEMY_HUB, rate=ALCHEMY_RATE,
                    convert_gems=convertible,
                    pearls_gained=convertible // ALCHEMY_RATE,
                    astral_shortfall=max(0, hub_demand(hub, hub_floor=hub_floor)
                                         - hub["stock"]),
                    hub_non_ritual_floor=hub_floor,
                    surplus=row["surplus"],
                    alchemist=alchemists[0], writer=ALCHEMY_WRITER)
            fired.append(record)
    return {"turn": obs.turn, "window_turns": window, "paths": capacity,
            "hub_non_ritual_floor": hub_floor,
            "fired": fired, "release": release, "reserve": reserve, "blockers": blockers,
            "refuted": [e["id"] for e in declared if e["status"] == "refuted"],
            "basis": "counted one-order-a-month caster ceiling against the declared "
                     "ritual catalogues, over the shared funding window"}


def alchemy_orders(ledger_result):
    """Turn every fired ``convert`` record into a real, submittable order.

    One order per source path, each naming the commander that makes the trade,
    the two currencies and the gems SPENT.  ``DominionsEnv.alchemise`` re-checks
    the laboratory precondition against the live turn file and
    ``gem_treasury.convert`` refuses anything the Convert Gems dialog could not
    do, so a stale plan is rejected rather than half-written.
    """
    from dominions.agent.types import ProposedOrder

    orders = []
    for record in ledger_result.get("fired") or ():
        if record.get("action") != "convert":
            continue
        orders.append(ProposedOrder(
            "alchemise", int(record["alchemist"]),
            {"source": record["path"], "target": record["hub"],
             "gems": int(record["convert_gems"])},
            valuation={"reservation": {"turn": record["turn"],
                                       "costs_by_path": {record["path"]: int(record["convert_gems"])},
                                       "gains_by_path": {record["hub"]: int(record["pearls_gained"])}},
                       "basis": record["why"]}))
    return orders


def released_prices(prices, ledger_result, *, minimum_price_fraction):
    """Re-price a released path by the share of the pile our orders could claim.

    This is the actuation.  The magic lane refuses a ritual whose gems are
    priced above its benefit, and the standing price model discounts surplus
    against a PROXY reserve (national gem income times the window).  Here the
    reserve is measured instead: it is the near-term demand this turn's own
    castable catalogue actually generates.  A path holding twenty times what
    the empire could spend is priced at a twentieth, subject to the SAME
    ``minimum_price_fraction`` floor the standing price model already honours
    (``configs/ritual_investments.yaml``) -- this changes what "surplus" is
    measured against, it does not weaken that floor.

    A path is only ever made CHEAPER, never dearer, and a path with no release
    keeps whatever price the caller already computed.
    """
    if (isinstance(minimum_price_fraction, bool)
            or not isinstance(minimum_price_fraction, (int, float))
            or not math.isfinite(minimum_price_fraction)
            or not 0 <= minimum_price_fraction <= 1):
        raise ValueError("minimum price fraction must lie in [0, 1]")
    out = dict(prices)
    for path, gems in (ledger_result.get("release") or {}).items():
        row = (ledger_result.get("paths") or {}).get(path) or {}
        current = out.get(path)
        if gems <= 0 or current is None or not row.get("stock"):
            continue
        share = (float(row["near_term_demand"]) + 1.0) / (float(row["stock"]) + 1.0)
        out[path] = min(float(current),
                        float(current) * max(float(minimum_price_fraction), min(1.0, share)))
    return out
