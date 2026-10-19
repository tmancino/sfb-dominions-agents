"""Comparative, phase-aware choice across the whole declared summon catalogue.

This module decides WHICH declared summon competes for a caster turn and for the
shared gem ledger.  It never executes anything: every candidate it admits still
passes the existing nine-gate ritual pipeline (objective, access, resources,
acquisition, leadership, equipment, script, validation, deployment, review) in
``ritual_profile_pipeline``.

Two catalogues declare rituals.  ``combatant_packages.yaml`` carries chassis
plus items, and it was the only catalogue the magic lane read, so a summon
declared only in ``magic_strategy_graphs.yaml`` could never be chosen however
many of its gems sat idle.  This module merges both, refuses any profile whose
native batch quantity is not plainly decodable, and then scores the survivors
against each other instead of consulting a fixed four-spell bonus table.

Nothing here invents an observation.  A missing policy value, an undeclared
role, or a malformed number raises; unobserved demand evidence yields a refused
candidate with a written reason, never an assumed default.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from omegaconf import OmegaConf

DEFAULT_POLICY = Path(__file__).resolve().parents[1] / "configs" / "summon_selection.yaml"
GRAPH_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "magic_strategy_graphs.yaml"

# Declared roles, mapped onto the two things a summon can be worth buying for.
SUPERCOMBATANT_ROLES = frozenset({
    "combatant_candidate", "army_raider", "flying_raider", "thug",
})
REINFORCEMENT_ROLES = frozenset({
    "summoned_troops", "troops", "army_reinforcement", "army_support",
})
PHASES = ("early", "mid", "late")
SELECTION_ROLES = ("reinforcement", "supercombatant")


def load_policy(path=None) -> dict:
    """Load and validate the comparative selection policy."""
    policy = OmegaConf.to_container(
        OmegaConf.load(Path(path) if path is not None else DEFAULT_POLICY), resolve=True)
    if policy.get("schema") != 1:
        raise ValueError("unsupported summon selection policy schema")
    for key in ("phase_role_weight", "max_stock_fraction", "need"):
        if not isinstance(policy.get(key), dict):
            raise ValueError(f"summon selection policy needs a {key} mapping")
    for phase_name in PHASES:
        weights = policy["phase_role_weight"].get(phase_name)
        if not isinstance(weights, dict) or set(weights) != set(SELECTION_ROLES):
            raise ValueError(f"summon selection policy needs both role weights for {phase_name}")
        for value in weights.values():
            _positive(value, "role weight", allow_zero=True)
        _positive(policy["max_stock_fraction"].get(phase_name), "stock fraction")
    for key in ("reference_soldiers", "reference_defense", "max_scale"):
        _positive(policy["need"].get(key), f"need.{key}")
    _positive(policy.get("decisive_multiplier"), "decisive multiplier")
    return policy


def _positive(value, name, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError(f"summon selection policy needs a finite positive {name}")
    return float(value)


def phase(turn) -> str:
    """The campaign phase, from the lab's single phase definition."""
    from dominions.agent.tactics.naming import phase_of

    if isinstance(turn, bool) or not isinstance(turn, int):
        raise ValueError("campaign phase needs an integer turn")
    return phase_of(turn)


def selection_role(profile) -> str:
    """Map a declared catalogue role onto a selectable purpose."""
    role = profile.get("role")
    if role in SUPERCOMBATANT_ROLES:
        return "supercombatant"
    if role in REINFORCEMENT_ROLES:
        return "reinforcement"
    raise ValueError(
        f"summon profile {profile.get('id')!r} declares role {role!r}, which is not selectable")


def native_summon_type(gamedata_db, spell_id):
    """Which unit type this ritual actually puts on the map, from the native rules.

    `spells.damage` carries the summoned chassis (`summon_kind` above already pins it
    against `effects_spells.raw_argument`), so a profile that declares no `chassis_type` --
    every troop summon in `magic_strategy_graphs.yaml` does not -- can still be matched
    against what we already own. Verified against `gamedata.sqlite3`: spell 1088
    "Clockwork Horrors" -> type 982 Clockwork Horror, spell 1096 "Mechanical Men" -> type
    532 Mechanical Man. An unreadable row yields None, never a guess."""
    from dominions.agent.ritual_profile_pipeline import _row

    spell = _row(gamedata_db, "spells", spell_id)
    try:
        return int(spell["damage"]) if spell else None
    except (KeyError, TypeError, ValueError):
        return None


def native_summon_kind(gamedata_db, spell_id):
    """Read commander/troop from the native effect rather than trusting a label."""
    from dominions.agent.ritual_profile_pipeline import summon_kind

    for declared in ("commander", "troop"):
        if summon_kind(gamedata_db, spell_id, declared) == declared:
            return declared
    return None


def merged_profiles(nation_id, *, gamedata_db, package_path=None, graph_path=None):
    """Merge both ritual catalogues into one nation-filtered candidate list.

    Returns ``(profiles, rejected)``.  ``rejected`` records every declared
    summon this turn cannot responsibly consider, with the reason, so a silent
    catalogue hole can never again look like an absence of demand.
    """
    from dominions.agent.combatant_packages import load_catalog
    from dominions.agent.ritual_profile_pipeline import _native_batch_quantity

    if gamedata_db is None:
        raise ValueError("merged summon catalogue needs the native rules database")
    profiles, rejected, spells = [], [], set()
    catalog = load_catalog(package_path) if package_path is not None else load_catalog()
    for package_id, package in catalog.items():
        chassis = package.get("chassis") or {}
        if chassis.get("acquisition") != "summon" or not chassis.get("spell_id"):
            continue
        profiles.append({
            "id": package_id,
            "acquisition": "ritual",
            "spell_id": int(chassis["spell_id"]),
            "chassis_type": int(chassis["type_id"]),
            "role": chassis.get("role"),
            "summon_kind": chassis.get("summon_kind"),
            "repeatable_reinforcement": chassis.get("repeatable_reinforcement", False),
            "catalogue": "combatant_packages",
        })
        spells.add(int(chassis["spell_id"]))
    graph = OmegaConf.to_container(
        OmegaConf.load(Path(graph_path) if graph_path is not None else GRAPH_CONFIG),
        resolve=True)
    for profile in graph.get("profiles", []):
        if profile.get("acquisition") != "ritual" or not profile.get("spell_id"):
            continue
        nations = profile.get("nation_ids") or []
        if nations and nation_id not in nations:
            continue
        spell_id = int(profile["spell_id"])
        if spell_id in spells:
            # An equipped package already carries this chassis; the package
            # entry is the richer declaration, so it stays the candidate.
            continue
        kind = native_summon_kind(gamedata_db, spell_id)
        if kind is None:
            rejected.append({"id": profile["id"], "spell_id": spell_id,
                             "reason": "native effect does not declare a commander or troop summon"})
            continue
        quantity = _native_batch_quantity(gamedata_db, spell_id, profile.get("paths") or {})
        if quantity is None:
            rejected.append({"id": profile["id"], "spell_id": spell_id,
                             "reason": "native batch quantity encoding is not decodable; "
                                       "a summoned count must never be guessed"})
            continue
        profiles.append({
            "id": profile["id"],
            "acquisition": "ritual",
            "spell_id": spell_id,
            "chassis_type": (int(profile["chassis_type"]) if profile.get("chassis_type")
                             else native_summon_type(gamedata_db, spell_id)),
            "role": profile.get("role"),
            "summon_kind": kind,
            "repeatable_reinforcement": False,
            "catalogue": "magic_strategy_graphs",
            "evidence_status": profile.get("evidence_status", "recipe_requires_native_validation"),
        })
        spells.add(spell_id)
    return profiles, rejected


def idle_reserves(store, turn):
    """How many of each summoned chassis we already hold, against how many we have ever
    actually brought to a fight.

    Two beliefs we already keep, read together for the first time:

    * `belief_army_composition` -- every body we own, by unit type, every turn. The
      `standing` count is the latest one at or before `turn`.
    * `belief_battle.losses_by_type` -- the native replay's own roster of BOTH sides of
      every battle, by type, with the total that stood in it. Our side of it is the only
      honest answer to "has this chassis ever fought, and how many of it at once?".

    Measured on the finished game `v12-round22/g001` (coordinate `dominions_ulm_ma.199`,
    eliminated by dominion death at turn 111): by turn 110 we held 378 Clockwork Horrors
    and 166 Mechanical Men. Across the whole game the battle records name 60 Clockwork
    Horrors in one fight and NOT ONE Mechanical Man in any. So 318 + 166 = 484 summoned
    bodies were bought and never used, while our province count fell 11 -> 8.

    Returns `{unit_type: {"standing", "committed_peak", "held_turns"}}`. No store, or no
    history yet, yields `{}` -- "no evidence", which the caller reads as no reason to
    refuse, never as a reason to keep casting."""
    if store is None:
        return {}
    series: dict[int, list[tuple[int, int]]] = {}
    for row in store.read("belief_army_composition"):
        if row.get("role") != "troop" or row.get("source") not in ("summoned", "ambiguous"):
            continue
        unit_type, count, seen = row.get("unit_type"), row.get("count"), row.get("turn")
        if unit_type is None or count is None or seen is None or int(seen) > turn:
            continue
        series.setdefault(int(unit_type), []).append((int(seen), int(count)))
    if not series:
        return {}
    committed: dict[int, int] = {}
    for battle in store.read("belief_battle"):
        if battle.get("turn") is None or int(battle["turn"]) > turn:
            continue
        try:
            roster = json.loads(battle.get("losses_by_type") or "{}")
        except (TypeError, ValueError):
            continue
        ours = roster.get(battle.get("our_side")) or {}
        for type_id, roles in ours.items():
            try:
                present = sum(int((roles.get(role) or {}).get("total") or 0)
                              for role in ("soldiers", "commanders"))
                key = int(type_id)
            except (AttributeError, TypeError, ValueError):
                continue
            if present > committed.get(key, 0):
                committed[key] = present
    out = {}
    for unit_type, points in series.items():
        points.sort()
        out[unit_type] = {
            "standing": points[-1][1],
            "committed_peak": committed.get(unit_type, 0),
            "held_turns": turn - points[0][0],
        }
    return out


def unused_reserve_refusal(profile, reserve, policy, turn):
    """Refuse one more batch of a chassis we already hold more of than we have ever fought.

    The bar is the largest number of THIS chassis our own play has ever managed to put into
    a single battle, plus `need.reference_soldiers` -- the policy's own already-declared
    "field army size at which a province's reinforcement demand is satisfied", carried here
    as one satisfied army's worth of slack so a reserve can always be rebuilt to the size
    it actually fights at. No new number is invented, and nothing is capped in the
    abstract: a chassis that really does go to war raises its own ceiling every time it
    fights, and a chassis that never leaves the province stops being bought.

    Why the marginal batch is worth nothing when it fires: in `v12-round22/g001` the mage
    lane cast Clockwork Horrors 27 times and Mechanical Men 11 times between turns 79 and
    110 -- 27 x 9 + 11 x 15 = 408 Earth gems and 38 mage-turns -- and bought 484 bodies
    that never stood in a battle. At the same catalogue's own prices those gems are six
    Troll King's Courts (`spell_id` 1033, 65 Earth gems), which this game cast zero times;
    the mage-turns are research the same lane was short of."""
    chassis = profile.get("chassis_type")
    held = reserve.get(int(chassis)) if chassis is not None else None
    if held is None:
        return None
    slack = float(policy["need"]["reference_soldiers"])
    ceiling = held["committed_peak"] + slack
    if held["standing"] <= ceiling:
        return None
    fought = (f"the most of it we have ever had in one battle is {held['committed_peak']}"
              if held["committed_peak"] else "not one of it has ever been in a battle")
    return (f"{held['standing']} of this chassis already stand after {held['held_turns']} "
            f"turns and {fought}; another batch is past the "
            f"{ceiling:.0f} this nation's own fighting has ever used")


def _reinforcement_gap(demand, policy):
    reference = float(policy["need"]["reference_soldiers"])
    soldiers = demand.get("army_soldiers")
    if (isinstance(soldiers, bool) or not isinstance(soldiers, (int, float))
            or not math.isfinite(soldiers) or soldiers < 0):
        return None
    return max(0.0, 1.0 - float(soldiers) / reference)


def _target_pressure(obs, demand, policy):
    reference = float(policy["need"]["reference_defense"])
    provinces = {p.get("province_id"): p for p in (getattr(obs, "provinces", None) or ())}
    observed = None
    for province_id in demand.get("target_provinces") or ():
        defense = (provinces.get(province_id) or {}).get("defense")
        if (isinstance(defense, bool) or not isinstance(defense, (int, float))
                or not math.isfinite(defense) or defense < 0):
            continue
        observed = float(defense) if observed is None else max(observed, float(defense))
    if observed is None:
        return None
    return min(1.0, observed / reference)


def priority_policy(obs, *, policy=None, reserve=None):
    """Build the comparative priority decision used by the ritual pipeline.

    The returned callable answers one question per candidate: how much extra
    campaign value, in gold, this particular summon is worth over its own cast
    price right now.  It replaces a fixed per-spell bonus table, so a summon that
    no catalogue ever hard-coded can win, and a hard-coded one can lose.
    """
    policy = load_policy() if policy is None else policy
    reserve = {} if reserve is None else reserve

    def decide(*, profile, demand, spell_id, stock, cost, gem_price, mission, turn):
        for value, name in ((stock, "gem stock"), (cost, "gem cost"), (gem_price, "gem price")):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"comparative summon priority needs a finite nonnegative {name}")
        role = selection_role(profile)
        phase_name = phase(turn)
        weight = float(policy["phase_role_weight"][phase_name][role])
        cap = float(stock) * float(policy["max_stock_fraction"][phase_name])
        record = {"triggered": False, "priority_bonus": 0.0, "reserve": 0,
                  "phase": phase_name, "selection_role": role, "role_weight": weight,
                  "spell_id": int(spell_id), "profile": profile.get("id"),
                  "stock_cap_gems": cap,
                  "basis": "comparative phase/need summon priority; "
                           "a declared hypothesis, not a measured combat return"}
        if cost > cap:
            record["refused"] = (
                f"one cast of {cost} gems exceeds the {phase_name}-phase share "
                f"of the current {stock}-gem stock")
            return record
        unused = unused_reserve_refusal(profile, reserve, policy, turn)
        if unused is not None:
            record["refused"] = unused
            record["unused_reserve"] = reserve.get(int(profile["chassis_type"]))
            return record
        need = (_reinforcement_gap(demand, policy) if role == "reinforcement"
                else _target_pressure(obs, demand, policy))
        if need is None:
            record["refused"] = ("current demand evidence for this role is not observed; "
                                 "no default need is assumed")
            return record
        if (isinstance(mission, dict) and mission.get("turn") == turn
                and (mission.get("decisive_capture") or mission.get("imminent_rival"))):
            need *= float(policy["decisive_multiplier"])
            record["decisive"] = True
        need = min(need, float(policy["need"]["max_scale"]))
        bonus = weight * need * float(cost) * float(gem_price)
        record.update(need_scale=need, priority_bonus=bonus, triggered=bonus > 0)
        if bonus <= 0:
            record["refused"] = "no current unmet need for this role at this objective"
        return record

    return decide
