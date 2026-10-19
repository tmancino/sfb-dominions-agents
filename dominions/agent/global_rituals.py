"""Evidence-gated MA Ulm global enchantment selection.

The catalogue is a planning aid; spell legality comes from the native database and the
current observation.  A global is proposed only when a current demand supplies a priced
benefit, a living observed caster has the required path in a lab, research is complete,
and the current gem ledger can fund it.
"""
from __future__ import annotations

import math
import sqlite3
from pathlib import Path

from dominions.agent.types import ProposedOrder
from omegaconf import OmegaConf

_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "global_rituals.yaml"
_PATHS = "FAWESDNGBH"
_GEM_NAMES = {"F": "fire", "A": "air", "W": "water", "E": "earth",
              "S": "astral", "D": "death", "N": "nature", "G": "glamour", "B": "blood"}


def catalog(config_path: str | Path | None = None) -> list[dict]:
    path = Path(config_path) if config_path is not None else _CONFIG
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    return [dict(row) for row in raw.get("rituals", [])]


def _spell(db, spell_id: int):
    with sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True) as con:
        row = con.execute(
            "SELECT id,name,school,researchlevel,path1,pathlevel1,path2,pathlevel2,gemcost "
            "FROM spells WHERE id=?", (str(spell_id),)
        ).fetchone()
    if row is None:
        return None
    keys = ("id", "name", "school", "researchlevel", "path1", "pathlevel1", "path2", "pathlevel2", "gemcost")
    return dict(zip(keys, row))


def validate_catalog(db, *, config_path=None) -> list[dict]:
    """Return catalogue rows whose declared native spell fields match the database."""
    checked = []
    for spec in catalog(config_path):
        row = _spell(db, int(spec["spell_id"]))
        if row is None:
            continue
        fields = {"school": "school", "research": "researchlevel", "gem_cost": "gemcost"}
        if any(int(row[key]) != int(spec[name]) for name, key in fields.items()):
            continue
        if int(row["path1"]) != int(spec["path_id"]) or int(row["pathlevel1"]) != int(spec["path_level"]):
            continue
        checked.append({**spec, "native_name": row["name"]})
    return checked


def research_gates(db, *, config_path=None) -> list[dict]:
    """Every catalogued global's RESEARCH gate, validated against the native rules.

    Two separate consumers need exactly these rows and must not each keep a
    private copy of them: the research queue (which school to push, and how far
    short it still is) and the gem reservation (which pile must stop reading as
    free surplus before the unlock lands).  Rows are ordered by the catalogue's
    own declared priority, so both consumers aim at the same global first.
    """
    config_data = OmegaConf.to_container(OmegaConf.load(config_path or _CONFIG), resolve=True)
    priority = {int(sid): i for i, sid in enumerate(config_data.get("priority_spell_ids") or [])}
    rows = []
    for spec in validate_catalog(db, config_path=config_path):
        sid = int(spec["spell_id"])
        path = _PATHS[int(spec["path_id"])]
        rows.append({"spell_id": sid, "name": spec["native_name"],
                     "school": int(spec["school"]),
                     "research_level": int(spec["research"]),
                     "path": path, "path_level": int(spec["path_level"]),
                     "gem_path": _GEM_NAMES.get(path, path.lower()),
                     "gem_cost": int(spec["gem_cost"]),
                     "priority": priority.get(sid, len(priority))})
    return sorted(rows, key=lambda row: (row["priority"], row["spell_id"]))


def valuation(config_path=None) -> dict:
    """The declared valuation contract parameters for globals."""
    data = OmegaConf.to_container(
        OmegaConf.load(config_path or _CONFIG), resolve=True).get("valuation") or {}
    for key in ("benefit_horizon_turns", "dispel_hazard_per_turn",
                "income_bonus_fraction", "forge_bonus_levels"):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"global ritual valuation needs a finite {key}")
    if not 0 <= data["dispel_hazard_per_turn"] < 1:
        raise ValueError("dispel hazard must lie in [0, 1)")
    if data["benefit_horizon_turns"] <= 0:
        raise ValueError("global benefit horizon must be positive")
    return data


def survivable_duration(*, horizon, hazard) -> float:
    """Expected number of turns a cast global actually keeps paying.

    The manual is explicit that a global can be dispelled and generally depends
    on its caster surviving.  A global is therefore never worth its nominal
    horizon: it is worth the horizon discounted by the per-turn chance of losing
    it.  This is the "expected duration" the coverage table says was missing.
    """
    if (isinstance(horizon, bool) or not isinstance(horizon, (int, float))
            or not math.isfinite(horizon) or horizon <= 0):
        raise ValueError("survivable duration needs a positive horizon")
    if not isinstance(hazard, (int, float)) or isinstance(hazard, bool) or not 0 <= hazard < 1:
        raise ValueError("survivable duration needs a dispel hazard in [0, 1)")
    survival = 1.0 - float(hazard)
    if survival == 1.0:
        return float(horizon)
    turns = int(horizon)
    return survival * (1.0 - survival ** turns) / (1.0 - survival)


def forge_volume_benefit(obs, orders, *, gamedata_db, horizon, bonus_levels, gem_gold):
    """Price the forging a permanent empire forge bonus would cheapen.

    This reuses the Dwarven Hammer's own future-forging quote machinery rather
    than inventing a second model, so "sufficient feasible future forging
    volume" is measured from current lab smiths, current research and the real
    item recipes.  The returned figure is the best single caster's savings: a
    deliberate lower bound, because the empire-wide benefit across every smith
    is not separately priced yet.
    """
    from dominions.agent.hammer_pipeline import _future_value, _smith_orders
    from dominions.agent.hammer_pipeline import _levels as _forge_levels
    from dominions.agent.research_equipment import _fixed_bonus

    state = getattr(obs, "nation_state", None) or {}
    research, levels = _forge_levels(state)
    treasury = state.get("item_treasury") or {}
    if (research.get("turn") != getattr(obs, "turn", None)
            or treasury.get("turn") != getattr(obs, "turn", None)
            or not isinstance(treasury.get("items"), list)):
        return 0.0, {"basis": "no current research or item-treasury observation for forge volume"}
    stock = state.get("gem_stock_by_path") or {}
    recipients = [o for o in orders
                  if getattr(o, "method", None) == "set_map_order"
                  and (getattr(o, "args", None) or {}).get("order_code") == 4]
    best, evidence = 0.0, []
    for _prior, unit, inv in _smith_orders(obs, orders, gamedata_db, minimum_earth=1):
        paths = inv.get("stored_magic_paths") or {}
        future = _future_value(obs, gamedata_db, levels, stock, paths, recipients,
                               int(horizon), {}, gem_gold=gem_gold,
                               innate_bonus=_fixed_bonus(gamedata_db, unit.get("type_id")),
                               bonus_levels=int(bonus_levels), pending_orders=orders)
        if future is None:
            continue
        savings, count = future[0], future[1]
        evidence.append({"caster": unit.get("instance_id"), "future_forges": count,
                         "savings_gold": savings})
        best = max(best, float(savings))
    return best, {"forge_capable_casters": len(evidence), "per_caster": evidence,
                  "bonus_levels": int(bonus_levels), "horizon_turns": int(horizon),
                  "basis": "best single current smith's future forge savings; "
                           "a lower bound on the empire-wide benefit"}


def _levels(obs):
    state = getattr(obs, "nation_state", None) or {}
    research = state.get("research_levels") or {}
    return {int(k): int(v) for k, v in (research.get("levels", research) or {}).items()
            if str(k).lstrip("-").isdigit() and isinstance(v, (int, float))}


def derive_demand(obs, ctx, *, income_horizon=None, income_bonus_fraction=None,
                  border_benefit_fraction=0.25, orders=(), gem_price=None,
                  config_path=None) -> dict[int, dict]:
    """Derive priced global demand from current evidence already in the turn context.

    This deliberately returns an empty mapping when the evidence is absent.  It consumes
    current incremental forge valuations, observed border sightings with current unit
    values, and a decoded income/gold pair for Riches.  These are opportunity estimates,
    not fixed gem-stock bonuses or an instruction to spend.

    ``income_horizon`` defaults to the SURVIVABLE duration from the declared
    valuation contract, not to a nominal window: a global that is expected to be
    dispelled in five turns must not be paid for as if it ran for twelve.  An
    explicit number still overrides it.  ``orders`` supplies this turn's mage
    orders so Forge of the Ancients can be priced against real forging volume
    instead of waiting for a producer that never published one.
    """
    if getattr(obs, "nation_id", None) != 60:
        return {}
    contract = valuation(config_path)
    if income_horizon is None:
        income_horizon = survivable_duration(
            horizon=contract["benefit_horizon_turns"],
            hazard=contract["dispel_hazard_per_turn"])
    if income_bonus_fraction is None:
        income_bonus_fraction = contract["income_bonus_fraction"]
    if (not isinstance(income_horizon, (int, float)) or income_horizon <= 0
            or not isinstance(income_bonus_fraction, (int, float)) or not 0 < income_bonus_fraction <= 1
            or not isinstance(border_benefit_fraction, (int, float)) or not 0 < border_benefit_fraction <= 1):
        return {}
    result: dict[int, dict] = {}
    features = getattr(ctx, "features", {}) or {}
    state = getattr(obs, "nation_state", None) or {}
    turn = getattr(obs, "turn", None)
    # Forge of the Ancients: only already-priced, current-turn forge jobs establish demand.
    forge_value = 0.0
    candidates = features.get("production_investment_candidates") or features.get("forge_candidates") or ()
    for candidate in candidates if isinstance(candidates, (list, tuple)) else ():
        if candidate.get("turn") != turn:
            continue
        for order in candidate.get("orders", ()):
            if order.get("method") != "forge_item":
                continue
            # A gross job quote is not the global's marginal benefit.  Producers must
            # publish an explicitly incremental value for this selector to consume.
            value = order.get("incremental_net_gold")
            value = value if value is not None else order.get("incremental_value_gold")
            if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
                forge_value += float(value)
    forge_basis = "current-turn incrementally valued forge jobs"
    if forge_value <= 0:
        # No producer published an incremental forge quote, which is how this
        # global stayed unvalued for a whole campaign.  Price the feasible
        # forging volume directly, from the same machinery the Dwarven Hammer
        # uses, instead of reading silence as "no demand".
        db = features.get("gamedata_db")
        if db and orders:
            forge_value, forge_evidence = forge_volume_benefit(
                obs, list(orders), gamedata_db=db,
                horizon=income_horizon, bonus_levels=contract["forge_bonus_levels"],
                gem_gold=float(gem_price) if isinstance(gem_price, (int, float))
                and not isinstance(gem_price, bool) and gem_price > 0 else 40.0)
            forge_basis = forge_evidence
    if forge_value > 0:
        result[1095] = {"benefit_gold": forge_value, "basis": forge_basis}

    # Mechanical Militia: visible hostile units on our current border are a lower-bound
    # demand signal; unit_value is used only when the caller has decoded that value.
    own = {p.get("province_id") for p in getattr(obs, "provinces", []) or [] if p.get("owner") == 60}
    border = {n for p in getattr(obs, "provinces", []) or [] if p.get("province_id") in own
              for n in (p.get("neighbours") or ()) if n not in own}
    unit_values = features.get("unit_value") or {}
    border_value = 0.0
    for sighting in getattr(obs, "sightings", []) or ():
        if sighting.get("province") not in border:
            continue
        value = unit_values.get(sighting.get("type_id"))
        count = sighting.get("count")
        if isinstance(value, (int, float)) and isinstance(count, (int, float)) and value > 0 and count > 0:
            border_value += float(value) * float(count)
    if border_value > 0:
        result[1100] = {"benefit_gold": border_value * float(border_benefit_fraction),
                        "basis": "observed hostile border units; configurable marginal-benefit fraction",
                        "marginal_benefit_fraction": float(border_benefit_fraction)}

    # Riches from Beneath: require both decoded current income and gold, and value only
    # the observed income stream over the explicit planning horizon.
    income, gold = state.get("income"), state.get("gold")
    if (isinstance(income, (int, float)) and isinstance(gold, (int, float))
            and math.isfinite(income) and math.isfinite(gold) and income > 0 and gold >= 0):
        result[1199] = {"benefit_gold": float(income) * float(income_horizon) * float(income_bonus_fraction),
                        "basis": "decoded current income; configurable incremental bonus fraction",
                        "marginal_benefit_fraction": float(income_bonus_fraction)}
    # Earth Blood Deep Well pays in GEMS, so its benefit must be converted at the
    # current marginal gem price before it can be compared with a gold cost.  The
    # old code compared a gem count against a gold cost and also insisted on an
    # ``earth_income`` field the perception layer has never decoded, which is why
    # this global was unreachable.  Prefer a path-specific income when one exists;
    # otherwise use the decoded national gem income, which is an upper bound on
    # the Earth share and is reported as such.
    earth_income, source = state.get("earth_income"), "explicit decoded Earth gem income"
    if not isinstance(earth_income, (int, float)) or isinstance(earth_income, bool):
        earth_income = state.get("gem_income")
        source = "decoded national gem income; not split by path, so an upper bound on Earth"
    price = float(gem_price) if (isinstance(gem_price, (int, float))
                                 and not isinstance(gem_price, bool)
                                 and math.isfinite(gem_price) and gem_price > 0) else None
    if (isinstance(earth_income, (int, float)) and not isinstance(earth_income, bool)
            and math.isfinite(earth_income) and earth_income > 0 and price is not None):
        result[1222] = {"benefit_gold": float(earth_income) * float(income_horizon)
                        * float(income_bonus_fraction) * price,
                        "basis": source + "; valued at the current marginal gem price",
                        "marginal_benefit_fraction": float(income_bonus_fraction),
                        "gem_price": price}
    return result


def _active_ids(active_globals):
    result = set()
    for item in active_globals or ():
        value = item.get("spell_id") if isinstance(item, dict) else item
        try:
            result.add(int(value))
        except (TypeError, ValueError):
            continue
    return result


def _current_active_globals(obs, explicit):
    """Read active globals from the current observation when the caller omits them.

    An absent field is different from an empty decoded list: the former refuses
    selection because duplicate-global state is unknown.
    """
    if explicit is not None:
        return explicit
    state = getattr(obs, "nation_state", None) or {}
    for key in ("active_globals", "globals", "global_enchantments"):
        value = state.get(key)
        if isinstance(value, (list, tuple)):
            return value
    return None


def active_global_state(obs):
    """The current decoded active-global list, or ``None`` when nothing decodes it.

    Exposed so a lane can REPORT this blocker rather than watch the selector go
    quiet.  No producer decodes active globals from the turn file yet, so a live
    campaign refuses every global here; reading the absent field as an empty
    list would risk paying eighty gems to recast an enchantment already up.
    """
    return _current_active_globals(obs, None)


def _refuse(refusals, spell_id, reason, **detail):
    """Record WHY a global was not proposed, when the caller asked to be told.

    Every gate below used to refuse in silence, so "this global never fired"
    could only be established by reading a whole campaign's orders afterwards
    (three 200-turn games, 2026-09-16: spells 1095 and 1199 cast zero times and
    nothing said why).  A refusal with no stated reason is a half-rule.
    """
    if refusals is not None:
        refusals.append({"spell_id": spell_id, "reason": reason, **detail})
    return []


def qualified_labs(obs, *, config_path=None) -> set:
    """Provinces a global may legally and safely be cast from, this turn.

    A global generally dies with its caster, so an unfortified lab is not a
    place to spend eighty gems from.  The fort requirement is declared in the
    valuation contract so it can be relaxed deliberately, never by accident.

    Exposed because two callers need the SAME set: the selector, which asks
    "does a qualified caster stand in one", and `global_ritual_dispatch`, which
    asks "which one should a qualified caster walk to".  A second, drifting copy
    of this rule would let the dispatcher march a caster to a lab the selector
    would then refuse to cast from.
    """
    config_data = OmegaConf.to_container(OmegaConf.load(config_path or _CONFIG), resolve=True)
    protected = bool((config_data.get("valuation") or {}).get("require_fortified_caster"))
    return {p.get("province_id") for p in getattr(obs, "provinces", []) or []
            if p.get("owner") == 60 and p.get("has_lab") and not p.get("under_siege")
            and (not protected or p.get("has_fort"))}


def choices(obs, ctx, *, demand, gem_price, active_globals=None, global_slots=None,
            config_path=None, orders=(), refusals=None) -> list[dict]:
    """Rank currently actionable MA Ulm globals by contextual net value.

    ``demand`` is caller-owned current strategy evidence: ``{spell_id: {benefit_gold,
    basis}}``.  Missing or non-positive benefits refuse the spell.  ``global_slots`` is
    optional because the engine's active-global limit is not encoded in every observation;
    an unknown limit is preserved as unknown rather than guessed.

    A global generally lasts only as long as its caster does, so a caster whose
    lab has no fort is refused when the valuation contract asks for a protected
    one.  ``orders`` are this turn's mage orders, used to price forging volume
    when the caller lets the demand be derived here.

    ``refusals``, when a list is passed, is filled with one record per refused
    gate (``spell_id`` is ``None`` for a refusal that stops every global at
    once).  The selector is otherwise silent, and silence is what hid a whole
    campaign's worth of unreachable globals.
    """
    if (getattr(obs, "nation_id", None) != 60 or not isinstance(gem_price, (int, float))
            or gem_price <= 0):
        return _refuse(refusals, None, "not MA Ulm, or no current marginal gem price",
                       gem_price=gem_price)
    active_globals = _current_active_globals(obs, active_globals)
    if active_globals is None:
        return _refuse(refusals, None, "active globals not decoded from this turn file")
    if demand is None:
        demand = derive_demand(obs, ctx, orders=orders, gem_price=gem_price,
                              config_path=config_path)
    if not isinstance(demand, dict):
        return _refuse(refusals, None, "no priced global demand this turn")
    active = _active_ids(active_globals)
    if global_slots is not None and len(active) >= int(global_slots):
        return _refuse(refusals, None, "every global slot in the world is already taken",
                       global_slots=int(global_slots), active=sorted(active))
    stock = (getattr(obs, "nation_state", None) or {}).get("gem_stock_by_path") or {}
    config_data = OmegaConf.to_container(OmegaConf.load(config_path or _CONFIG), resolve=True)
    trigger_by_path = config_data.get("gem_trigger_by_path", {}) or {}
    priority = {int(sid): i for i, sid in enumerate(config_data.get("priority_spell_ids", []))}
    state = getattr(obs, "nation_state", None) or {}
    research = state.get("research_levels") or {}
    if research.get("turn") != getattr(obs, "turn", None):
        return _refuse(refusals, None, "no current-turn research observation",
                       research_turn=research.get("turn"), turn=getattr(obs, "turn", None))
    levels = _levels(obs)
    labs = qualified_labs(obs, config_path=config_path)
    casters = []
    for unit in getattr(obs, "units", []) or []:
        if (unit.get("nation") != 60 or not unit.get("is_commander")
                or unit.get("current_hp", 0) <= 0 or unit.get("province") not in labs):
            continue
        inv = unit.get("combat_inventory") or {}
        if inv.get("turn") != getattr(obs, "turn", None) or inv.get("known") is not True:
            continue
        paths = inv.get("stored_magic_paths") or {}
        try:
            from dominions.agent.booster_pipeline import effective_magic_paths
            effective = effective_magic_paths(ctx.features.get("gamedata_db"), inv, paths)
        except (OSError, sqlite3.Error, TypeError, ValueError):
            effective = None
        if effective is None:
            continue
        casters.append((unit, effective["paths"]))
    result = []
    db = ctx.features.get("gamedata_db")
    if not db:
        return _refuse(refusals, None, "no gamedata database on the turn context")
    for spec in validate_catalog(db, config_path=config_path):
        sid = int(spec["spell_id"])
        if sid in active:
            _refuse(refusals, sid, "already up somewhere in the world")
            continue
        if sid not in {int(k) for k in demand}:
            _refuse(refusals, sid, "no current priced demand for this global")
            continue
        native = _spell(db, sid)
        if native is None:
            continue
        req_path = _PATHS[int(native["path1"])]
        cost = int(native["gemcost"])
        gem_key = _GEM_NAMES.get(req_path, req_path.lower())
        available = stock.get(gem_key)
        if levels.get(int(native["school"]), -1) < int(native["researchlevel"]):
            _refuse(refusals, sid, "research level not reached",
                    school=int(native["school"]), have=levels.get(int(native["school"]), -1),
                    need=int(native["researchlevel"]))
            continue
        item = demand.get(sid, demand.get(str(sid))) or {}
        benefit = item.get("benefit_gold")
        if not isinstance(benefit, (int, float)) or not math.isfinite(benefit) or benefit <= 0:
            _refuse(refusals, sid, "demand carries no positive benefit", benefit_gold=benefit)
            continue
        opportunity = item.get("research_opportunity_gold", 0.0)
        if not isinstance(opportunity, (int, float)) or not math.isfinite(opportunity) or opportunity < 0:
            _refuse(refusals, sid, "demand carries an unusable opportunity cost",
                    research_opportunity_gold=opportunity)
            continue
        net = float(benefit) - cost * float(gem_price) - float(opportunity)
        if net <= 0:
            _refuse(refusals, sid, "priced benefit does not clear the cast price",
                    benefit_gold=float(benefit), cast_price_gold=cost * float(gem_price),
                    research_opportunity_gold=float(opportunity))
            continue
        # The caster gate is checked AFTER the price, so a "nobody can cast it"
        # refusal is only ever raised for a global this empire actually wants.
        # That is what lets `global_ritual_dispatch` read this refusal as a
        # standing order to WALK a qualified caster to a lab: the march is only
        # worth its travel turns when the cast at the end of it clears its price.
        qualified = [(u, paths) for u, paths in casters
                     if int(paths.get(req_path, 0)) >= int(native["pathlevel1"])]
        # Reaching the path level is not the same as being able to cast it. The engine
        # performs no cast at all for a (caster, spell) pair it has already refused in
        # silence, so such a caster is not a caster for THIS global and the next
        # qualified one is taken instead.
        refused_pairs = {tuple(pair) for pair in
                         (getattr(ctx, "features", {}).get("refused_casts") or ())}
        caster = next(((u, paths) for u, paths in qualified
                       if (u["instance_id"], sid) not in refused_pairs), None)
        if caster is None:
            if qualified:
                # Distinct from "nobody reaches the path": walking another caster to a
                # lab would not help, because the casters that reach it are here and the
                # engine will not cast for them. `accumulation_hold` keys only on the
                # gem_stock gate, so this also stops the empire hoarding gems for a
                # global it has been shown it cannot cast.
                _refuse(refusals, sid,
                        "every caster that reaches the path has already had this exact "
                        "ritual refused by the engine, without a report and without an effect",
                        gate="caster_refused", path=req_path,
                        need=int(native["pathlevel1"]), gem_path=gem_key, gem_cost=cost,
                        net_gain=net, native_name=native["name"],
                        refused_casters=sorted(int(u["instance_id"]) for u, _p in qualified))
                continue
            # The binding gate in every real MA Ulm game measured so far: the
            # empire's best effective Earth was 4 (an Earth-3 Master Smith plus
            # self-forged Earth Boots) against a native requirement of 5.
            _refuse(refusals, sid, f"no living observed caster reaches {req_path}"
                                   f"{int(native['pathlevel1'])} in a protected lab",
                    gate="caster_location", path=req_path, need=int(native["pathlevel1"]),
                    gem_path=gem_key, gem_cost=cost, net_gain=net,
                    native_name=native["name"],
                    best_observed=max((int(paths.get(req_path, 0)) for _u, paths in casters),
                                      default=None),
                    casters_in_labs=len(casters))
            continue
        # THE PILE IS CHECKED LAST, on purpose.  It used to be checked first, so
        # "not enough earth gems" was reported for a global that also had no
        # caster and no research, and nothing downstream could tell the two apart
        # (29 finished v12 games: 3,262 gem refusals, and the reason they masked
        # had to be reconstructed from the orders afterwards).  Checked here, the
        # refusal means exactly one thing -- everything else about this global is
        # legal, priced and worth it, and only the stock is short -- which is the
        # single fact `accumulation_hold` is allowed to hold gems on.
        if type(available) not in (int, float) or not math.isfinite(available) or available < cost:
            _refuse(refusals, sid, f"not enough {gem_key} gems to cast it",
                    gate="gem_stock", gem_path=gem_key, have=available, need=cost)
            continue
        trigger = trigger_by_path.get(gem_key)
        if trigger is not None and (type(trigger) not in (int, float)
                                    or not math.isfinite(trigger) or available < trigger):
            _refuse(refusals, sid, f"{gem_key} stock below the configured spend trigger",
                    have=available, trigger=trigger)
            continue
        unit, paths = caster
        result.append({"order": ProposedOrder("cast_ritual", unit["instance_id"], {"spell_id": sid}),
                       "spell_id": sid, "caster": unit["instance_id"], "net_gain": net,
                       "basis": {"benefit_gold": float(benefit), "gem_cost": cost,
                                 "gem_price": float(gem_price), "research_opportunity_gold": float(opportunity),
                                 "demand_basis": item.get("basis"), "path": req_path,
                                 "path_level": int(native["pathlevel1"]), "active_globals": sorted(active),
                                 "native_name": native["name"], "observed_paths": dict(paths)}})
    return sorted(result, key=lambda row: (priority.get(row["spell_id"], len(priority)),
                                           -row["net_gain"], row["spell_id"]))


def reserved_casters(obs, ctx, *, gem_price, demand=None, active_globals=None,
                     global_slots=None, config_path=None, orders=(),
                     refusals=None) -> set[int]:
    """Commanders a currently castable global has FIRST claim on this turn.

    A global is a once-per-world, permanent purchase that needs one commander
    who is simultaneously in a protected laboratory and at the required path
    level.  In MA Ulm that is normally exactly one unit -- the pretender wearing
    the Earth Boots this lab spent gems to forge.  Every cheaper ritual that
    wants a research order back is re-orderable next turn; the global is not.

    Nothing expressed that.  The remote site-search stage runs earlier in the
    magic lane and simply takes the first research order it finds, so in four
    finished v12 campaigns the ONLY E5 caster spent his month on a site search
    and the selector below then refused the global with "its caster holds no
    research order to convert into the cast" -- 72 turns of it (v12-round11
    g000 41, g002 6, v12-round15 g000 25), with the Earth pile standing at 95
    to 101 gems against a 70-gem cast price.  Across 34 stored v12 games ONE
    global was ever cast, in `v12-round11/g003` -- the one game of the five
    with an E5 pretender in which the site search never took his order.

    This is the SAME selector, asked one question earlier: it returns a caster
    only when research, demand, price, path level, lab and gem stock have all
    cleared, so the claim exists only on a turn the cast would really happen.
    """
    rows = choices(obs, ctx, demand=demand, gem_price=gem_price,
                   active_globals=active_globals, global_slots=global_slots,
                   config_path=config_path, orders=orders, refusals=refusals)
    return {int(row["caster"]) for row in rows if row.get("caster") is not None}


def accumulation_hold(refusals) -> dict[str, int]:
    """Gems per path to HOLD because a global is now only a short pile away.

    A global is a once-per-world, permanent purchase that costs 70-80 gems of a
    single path.  Every other buyer of that path -- clockwork summons, combat
    kits, boosters, hammers -- is re-orderable next turn and costs 5-15 gems.
    Nothing coordinated them, so across 29 finished v12 games an average of 487
    Earth gems per game went to those cheap re-orderable buyers (746 Clockwork
    Horrors, 469 Mechanical Men, 74 Earth Boots) while the Earth pile was never
    allowed to stand still long enough to reach 70, and ZERO globals were cast.
    v12-round8 g002 is the clean witness: Riches from Beneath finished research
    on turn 81 with 77 Earth gems in the treasury, a 65-gem summon took them the
    same turn, and in the remaining 32 turns the pile never saw 70 again.

    The hold is deliberately narrow.  It is keyed on the ONE refusal that means
    "the pile is the last gate" -- the selector checks stock after research,
    demand, price and caster -- so it cannot hold gems for a global the empire
    could not cast anyway, and it disappears by itself the turn the global is
    cast or any other gate closes.  Per path it is the DEAREST such global, never
    their sum: a commander gets one order a month, so one turn buys one of them.
    """
    held: dict[str, int] = {}
    for refusal in refusals or ():
        if not isinstance(refusal, dict) or refusal.get("gate") != "gem_stock":
            continue
        path, need = refusal.get("gem_path"), refusal.get("need")
        if not isinstance(path, str) or isinstance(need, bool) or not isinstance(need, int) or need <= 0:
            continue
        held[path] = max(held.get(path, 0), need)
    return held


def choice(obs, ctx, **kwargs):
    """Return the best current global, or ``None`` when no priced legal action exists."""
    rows = choices(obs, ctx, **kwargs)
    return rows[0] if rows else None


def portfolio(obs, ctx, orders=(), *, demand=None, gem_price, active_globals=None,
              global_slots=None, gem_stock=None, config_path=None, refusals=None):
    """Return one shared-ledger global investment for the current mage orders.

    A ritual needs a current map order to replace.  The returned record follows
    the same ``replaces``/``order``/``basis`` contract as other investment
    portfolios, so the magic lane can merge it with forging and rituals without
    reusing a caster or gem stock.

    ``refusals`` is the same optional out-list ``choices`` fills, extended with
    the two refusals only this stage can see: a caster already spending its turn
    on another global, and a caster with no research order to convert.
    """
    stock = dict(gem_stock if gem_stock is not None else
                 ((getattr(obs, "nation_state", None) or {}).get("gem_stock_by_path") or {}))
    rows = choices(obs, ctx, demand=demand, gem_price=gem_price,
                   active_globals=active_globals, global_slots=global_slots,
                   config_path=config_path, orders=orders, refusals=refusals)
    used = set()
    out = []
    for row in rows:
        caster = row["caster"]
        if caster in used:
            _refuse(refusals, row["spell_id"], "its only caster is casting another global",
                    caster=caster)
            continue
        req_path = row["basis"]["path"]
        cost = int(row["basis"]["gem_cost"])
        gem_key = _GEM_NAMES[req_path]
        if stock.get(gem_key, 0) < cost:
            _refuse(refusals, row["spell_id"],
                    f"the shared {gem_key} ledger is already spent this turn",
                    have=stock.get(gem_key, 0), need=cost)
            continue
        prior = next((o for o in orders
                      if getattr(o, "commander_iid", None) == caster
                      and getattr(o, "method", None) == "set_map_order"
                      and (getattr(o, "args", None) or {}).get("order_code") == 4), None)
        if prior is None:
            _refuse(refusals, row["spell_id"],
                    "its caster holds no research order to convert into the cast",
                    caster=caster)
            continue
        out.append({"replaces": prior, "order": row["order"], "basis": row["basis"],
                    "net_gain": row["net_gain"]})
        used.add(caster)
        stock[gem_key] -= cost
    return out
