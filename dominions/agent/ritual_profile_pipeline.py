"""Evidence-gated order proposal for graph-declared summon rituals.

The graph remains planning data.  This adapter requires a current, caller
supplied army demand and native spell/unit rows before emitting one ritual
order for one observed caster.
"""
import math
import sqlite3
from pathlib import Path

from dominions.agent.types import ProposedOrder

PATHS = tuple("FAWESDNGBH")
GEM_NAMES = {"F": "fire", "A": "air", "W": "water", "E": "earth",
             "S": "astral", "D": "death", "N": "nature", "G": "glamour",
             "B": "blood", "H": "holy"}
LEADERSHIP_TRAITS = frozenset({"normal", "ordinary", "magic", "undead"})


def _row(db, table, ident):
    with sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(f"SELECT * FROM {table} WHERE id=?", (str(ident),)).fetchone()
    return dict(row) if row is not None else None


def summon_kind(gamedata_db, spell_id, declared):
    """Validate a caller's commander/troop label against the native effect.

    BaseU.leader is not a classifier: ordinary troops and non-leading summons
    can both be zero.  The effect must be a native ritual whose target chassis is
    the spell's damage row; the caller must then provide the typed kind from its
    package/effect decoder.
    """
    if declared not in {"commander", "troop"}:
        return None
    spell = _row(gamedata_db, "spells", spell_id)
    if spell is None or not spell.get("damage"):
        return None
    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as conn:
        row = conn.execute(
            "SELECT ritual, object_type, raw_argument, effect_number FROM effects_spells "
            "WHERE record_id=? ORDER BY effect_number LIMIT 1",
            (str(spell.get("effect_record_id")),),
        ).fetchone()
    if row is None or int(row[0] or 0) != 1 or row[1] != "Spell":
        return None
    if str(row[2]) != str(spell["damage"]):
        return None
    native_kind = {1: "troop", 21: "commander"}.get(int(row[3]))
    return declared if declared == native_kind else None


def _native_batch_quantity(gamedata_db, spell_id, caster_paths=None):
    """Read the native effect count; callers cannot invent a summon batch.

    `effects_count` is not a plain number.  Above 1000 the thousands digit is a
    per-path-level slope; between 500 and 999 the 500 is a flag and the
    remainder is the batch the engine guarantees; below 100 it is a literal
    count.  Anything it cannot read, it refuses.
    """
    spell = _row(gamedata_db, "spells", spell_id)
    if spell is None:
        return None
    try:
        count = int(spell.get("effects_count") or 0)
    except (TypeError, ValueError):
        return None
    if count >= 1000:
        # Native E2 witnesses yield 15; the encoded formula predicts 16
        # at E3 (not yet independently witnessed). Do not generalize encoded quantity flags without evidence.
        if int(spell_id) not in {1088, 1096} or not isinstance(caster_paths, dict):
            return None
        path = PATHS[int(spell['path1'])]
        level = caster_paths.get(path)
        return count % 1000 + (count // 1000) * level if type(level) is int and level > 0 else None
    if count >= 500:
        # 500 is a FLAG, not a count: the batch is the remainder, and the engine
        # may add more (the manual prints these spells as "x5+" / "x10+").  Four
        # native casts on 2026-09-15 (experiments/2026-09-15-summon-batch-decode,
        # witness.json) each produced exactly the remainder -- Summon Shades 505
        # -> 5, Summon Bog Beasts 505 -> 5, Summon Killer Mantis 510 -> 10,
        # Summon Gryphons 510 -> 10 -- including casters one path level above the
        # requirement, so the remainder does not scale with the caster's paths.
        # The remainder is therefore the GUARANTEED batch, the only figure a
        # comparison may price.
        return count - 500 if count % 500 > 0 else None
    if count >= 100:
        # 100..499 carries no witnessed meaning (four spells: 100, 150, 200) and
        # a summoned batch must never be guessed -- reading 200 literally would
        # price two hundred bodies off one cast.  Refuse until a native witness
        # establishes the quantity.
        return None
    return count if count > 0 else None


def _native_unit_requirements(gamedata_db, unit_id):
    unit = _row(gamedata_db, "BaseU", unit_id)
    if unit is None:
        return None

    def positive(name):
        try:
            return float(unit.get(name) or 0) > 0
        except (TypeError, ValueError):
            return False

    kind = ("undead" if any(positive(k) for k in ("undead", "demon", "almostundead"))
            else "magic" if positive("magicbeing") else "ordinary")
    return {kind: 1}


def _spell_requirements(spell):
    required = {}
    for slot in (1, 2):
        raw_path = spell.get(f"path{slot}")
        path = -1 if raw_path is None or raw_path == "" else int(raw_path)
        level = int(spell.get(f"pathlevel{slot}") or 0)
        if level:
            if not 0 <= path < len(PATHS):
                return None
            required[PATHS[path]] = max(level, required.get(PATHS[path], 0))
    return required


def _current_levels(obs):
    research = (obs.nation_state or {}).get("research_levels") or {}
    if research.get("turn") != obs.turn:
        return None
    levels = research.get("levels") or {}
    return {int(k): int(v) for k, v in levels.items() if str(k).isdigit()}


def _caster_orders(obs, orders, db, requirements, effective_cache=None):
    effective_cache = {} if effective_cache is None else effective_cache
    labs = {p.get("province_id") for p in (obs.provinces or [])
            if p.get("owner") == obs.nation_id and p.get("has_lab") is True
            and not p.get("under_siege")}
    units = {u.get("instance_id"): u for u in (obs.units or [])}
    for order in orders:
        if order.method != "set_map_order" or order.args.get("order_code") != 4:
            continue
        unit = units.get(order.commander_iid)
        if (not unit or unit.get("nation") != obs.nation_id or unit.get("province") not in labs
                or unit.get("current_hp", 0) <= 0 or not unit.get("is_commander")):
            continue
        inv = unit.get("combat_inventory") or {}
        paths = inv.get("stored_magic_paths") or {}
        if inv.get("known") is not True or inv.get("turn") != obs.turn:
            continue
        from dominions.agent.booster_pipeline import effective_magic_paths
        cache_key = unit.get("instance_id")
        if cache_key not in effective_cache:
            effective_cache[cache_key] = effective_magic_paths(db, inv, paths)
        effective = effective_cache[cache_key]
        if effective is None:
            continue
        paths = effective['paths']
        if any(int(paths.get(path, 0)) < level for path, level in requirements.items()):
            continue
        yield order, unit, paths


def _troop_leadership(package, province, completion_turn, quantity):
    """Authorize a whole summoned-troop batch from typed local evidence.

    ``leadership_evidence`` is deliberately explicit: the producer must provide
    the province, completion turn, current and completing leaders, existing
    obligations, and the summoned unit's typed requirement.  A missing trait is
    unknown, rather than an ordinary troop with zero leadership cost.
    """
    from dominions.agent.recruit_leadership_gate import authorize

    evidence = package.get("leadership_evidence")
    if not isinstance(evidence, dict):
        return None
    by_province = evidence.get("by_province")
    if isinstance(by_province, dict):
        evidence = by_province.get(province, by_province.get(str(province)))
        if not isinstance(evidence, dict):
            return None
    if evidence.get("province") != province:
        return None
    if evidence.get("completion_turn") != completion_turn:
        return None
    leaders = evidence.get("leaders")
    existing = evidence.get("existing")
    requirements = evidence.get("unit_requirements")
    if not isinstance(leaders, list) or not isinstance(existing, list):
        return None
    if not isinstance(requirements, dict) or not requirements:
        return None
    # These are the only troop leadership classes this lane can establish from
    # native typed data.  In particular, never collapse magic/undead to normal.
    if set(requirements) - LEADERSHIP_TRAITS:
        return None
    def normalize(req):
        return {"ordinary" if key in {"normal", "ordinary"} else key: value
                for key, value in req.items()}
    requirements = normalize(requirements)
    leaders = [dict(leader, capacity=normalize(leader.get("capacity") or {}))
               for leader in leaders]
    existing = [dict(obligation,
                     requirements=normalize(obligation.get("requirements") or {}))
                for obligation in existing]
    recruits = [{"requirements": dict(requirements)} for _ in range(quantity)]
    result = authorize(province, completion_turn, leaders, existing, recruits)
    if result.get("allowed") is not True:
        return None
    return {
        "allowed": True,
        "basis": {
            "province": province,
            "completion_turn": completion_turn,
            "traits": dict(requirements),
            "existing_obligations": len(existing),
            "leaders": [leader.get("id") for leader in leaders],
            "gate_reason": result.get("reason"),
        },
    }


def _observation_leadership(package, obs, province, quantity):
    """Produce typed gate input from current observation-owned evidence."""
    evidence = (obs.nation_state or {}).get("leadership_evidence")
    if not isinstance(evidence, dict) or evidence.get("turn") != obs.turn:
        return None
    by_province = evidence.get("by_province")
    if not isinstance(by_province, dict):
        return None
    local = by_province.get(province, by_province.get(str(province)))
    if not isinstance(local, dict):
        return None
    package = dict(package)
    # Requirements belong to this summon, never to shared provincial capacity.
    # Copy before adding them so evaluating one profile cannot authorize another
    # profile against the wrong leadership class.
    local = dict(local)
    if package.get("unit_requirements") is not None:
        local["unit_requirements"] = dict(package["unit_requirements"])
    package["leadership_evidence"] = local
    completion_turn = local.get("completion_turn")
    if not isinstance(completion_turn, int) or completion_turn < obs.turn:
        return None
    return _troop_leadership(package, province, completion_turn, quantity)


def build_leadership_evidence(obs, orders, evidence, *, led_squads=None):
    """Adapt coordinator recruitment evidence for current ritual demands."""
    if not isinstance(evidence, dict) or evidence.get("turn") != obs.turn:
        return None
    from dominions.agent.recruit_leadership_context import current_inputs

    normalized_orders = [
        {"method": order.method, "commander_iid": order.commander_iid,
         "args": dict(order.args)} if hasattr(order, "method") else order
        for order in orders
    ]

    leaders, existing = current_inputs(
        obs, normalized_orders, capacities=evidence.get("capacities") or {},
        requirements_by_type=evidence.get("requirements_by_type") or {},
        ready_leaders=evidence.get("ready_leaders") or [], led_squads=led_squads,
    )
    by_province = {}
    for leader in leaders:
        province = leader.get("province")
        by_province.setdefault(province, {"province": province, "leaders": [], "existing": []})
        by_province[province]["leaders"].append(leader)
    for province, obligations in existing.items():
        by_province.setdefault(province, {"province": province, "leaders": [], "existing": []})
        by_province[province]["existing"] = obligations
    for local in by_province.values():
        ready = [leader.get("ready_turn", obs.turn) for leader in local["leaders"]
                 if isinstance(leader.get("ready_turn", obs.turn), int)]
        local["completion_turn"] = max([obs.turn, *ready])
    return {"turn": obs.turn, "by_province": by_province,
            "basis": "coordinator recruitment_leadership plus current_inputs"}


def derive_demands(obs, *, trajectory, combatant_packages, profile_id):
    """Derive one-unit ritual demand from the current campaign and armies.

    Combatant package values are caller-supplied native/valuation evidence;
    this function only supplies current ownership, army presence, target and
    one missing slot.  It never materializes future units or invents a target.
    """
    if not isinstance(trajectory, dict) or trajectory.get("turn") != obs.turn:
        return []
    route = str(trajectory.get("route") or "")
    if not (route.startswith(("conquer:", "deny:", "defend:", "expand", "ascend"))):
        return []
    targets = {p for p in trajectory.get("goal_provinces", []) if type(p) is int}
    if not targets:
        return []
    package = (combatant_packages or {}).get(profile_id)
    if not isinstance(package, dict):
        return []
    try:
        value = float(package["value_gold_each"])
    except (KeyError, TypeError, ValueError):
        return []
    if not math.isfinite(value) or value <= 0:
        return []
    declared_role = package.get("role")
    if declared_role in {"summoned_troops", "troops", "army_reinforcement"} \
            and package.get("summon_kind") != "troop":
        return []
    troop_profile = package.get("summon_kind") == "troop"
    provinces = {p.get("province_id"): p for p in (obs.provinces or [])}
    armies = {}
    for unit in obs.units or []:
        if (unit.get("nation") != obs.nation_id or unit.get("current_hp", 0) <= 0
                or unit.get("province") not in provinces):
            continue
        row = armies.setdefault(unit["province"], {"soldiers": 0, "commanders": 0})
        row["commanders" if unit.get("is_commander") else "soldiers"] += 1
    result = []
    for province, army in sorted(armies.items()):
        if army["soldiers"] <= 0 or army["commanders"] <= 0:
            continue
        chassis = package.get('chassis_type')
        if (not troop_profile and not package.get('repeatable_reinforcement')
                and chassis is not None) and any(
                u.get('nation') == obs.nation_id and u.get('province') == province
                and u.get('current_hp', 0) > 0 and u.get('type_id') == chassis
                for u in obs.units):
            continue
        site = provinces[province]
        if site.get("owner") != obs.nation_id or site.get("under_siege"):
            continue
        if not any(target != province for target in targets):
            continue
        leadership = None
        if troop_profile:
            # The current one-unit demand is still authorized as a batch.  The
            # helper repeats the typed requirement for every requested unit so
            # future callers cannot accidentally authorize only the first one.
            quantity = package.get("batch_quantity")
            if type(quantity) is not int or quantity <= 0:
                continue
            leadership = _observation_leadership(package, obs, province, quantity)
            if leadership is None and isinstance(package.get("leadership_evidence"), dict):
                leadership = _troop_leadership(package, province, obs.turn, quantity)
            if leadership is None:
                continue
        demand = {"turn": obs.turn, "province_id": province,
                  "remaining_units": quantity if troop_profile else 1, "value_gold_each": value,
                  "army_soldiers": army["soldiers"],
                  "army_commanders": army["commanders"],
                  "target_provinces": sorted(targets),
                  "basis": "current owned field army plus current trajectory target",
                  "package": profile_id, "throne_objective": trajectory.get("throne_objective")}
        for key in ("leadership_spare", "leadership_per_unit"):
            if key in package:
                demand[key] = package[key]
        if troop_profile:
            demand["leadership_authorization"] = leadership
        result.append(demand)
    return result


def choice(obs, orders, *, gamedata_db, profile, demand, research_gold=8.0,
           gem_prices_by_path=None, priority=None, _effective_cache=None):
    """Return one native ``cast_ritual`` proposal when all evidence is current.

    ``demand`` is deliberately explicit and caller-owned.  Required fields are
    current ``turn``, destination ``province_id``, positive ``remaining_units``
    and ``value_gold_each``, plus ``leadership_spare`` and
    ``leadership_per_unit`` for the known deployment plan.

    ``priority`` is the caller's comparative selection decision.  When it is
    absent this falls back to the per-spell ``summon_trigger`` table, which can
    only speak for the four spells it lists; ``summon_selection.priority_policy``
    supplies a decision for every candidate in the merged catalogue instead.
    """
    if not isinstance(profile, dict) or profile.get("acquisition") != "ritual":
        return None
    if not isinstance(demand, dict) or demand.get("turn") != obs.turn:
        return None
    try:
        remaining = int(demand["remaining_units"])
        value_each = float(demand["value_gold_each"])
        research_gold = float(research_gold)
    except (KeyError, TypeError, ValueError):
        return None
    if remaining <= 0 or not math.isfinite(value_each) or value_each <= 0:
        return None
    declared_role = profile.get("role")
    if declared_role in {"summoned_troops", "troops", "army_reinforcement"} \
            and profile.get("summon_kind") != "troop":
        return None
    troop_profile = profile.get("summon_kind") == "troop"
    if troop_profile and not (
        isinstance(demand.get("leadership_authorization"), dict)
        and demand["leadership_authorization"].get("allowed") is True
        and demand["leadership_authorization"].get("basis")
    ):
        return None
    if not math.isfinite(research_gold) or research_gold < 0:
        return None
    spell_id = profile.get("spell_id")
    spell = _row(gamedata_db, "spells", spell_id)
    if spell is None:
        return None
    requirements = _spell_requirements(spell)
    if not requirements or int(spell.get("gemcost") or 0) <= 0:
        return None
    unit_id = int(spell.get("damage") or 0)
    unit = _row(gamedata_db, "BaseU", unit_id)
    if unit is None or int(unit.get("hp") or 0) <= 0:
        return None
    if profile.get("chassis_type") is not None and int(profile["chassis_type"]) != unit_id:
        return None
    levels = _current_levels(obs)
    if levels is None or levels.get(int(spell["school"]), -1) < int(spell["researchlevel"]):
        return None
    stock = (obs.nation_state or {}).get("gem_stock_by_path") or {}
    gem_path = GEM_NAMES[PATHS[int(spell["path1"])] ]
    cost = int(spell["gemcost"])
    if stock.get(gem_path, 0) < cost:
        return None
    prices = dict(gem_prices_by_path or {})
    gem_price = prices.get(gem_path)
    if not isinstance(gem_price, (int, float)) or not math.isfinite(gem_price) or gem_price <= 0:
        return None
    target = demand.get("province_id")
    if type(target) is not int:
        return None
    for prior, caster, paths in _caster_orders(
            obs, orders, gamedata_db, requirements,
            effective_cache=_effective_cache):
        if profile.get("caster_id") is not None and caster.get("instance_id") != profile["caster_id"]:
            continue
        if caster.get("province") != target:
            continue
        points = 5 + 2 * sum(int(v) for p, v in paths.items() if p != "H")
        opportunity = points * research_gold
        # Golem and Iron Angel are commander chassis (BaseU leader=0); they do
        # not consume another leader.  Troop profiles may opt into an explicit
        # observed leadership budget supplied by the caller.
        leader_cost = float(demand.get("leadership_per_unit", 0) or 0)
        leader_spare = float(demand.get("leadership_spare", 0) or 0)
        if leader_cost < 0 or leader_spare < 0 or leader_spare < leader_cost:
            return None
        value_total = value_each * remaining
        if priority is None:
            from dominions.agent.summon_trigger import evaluate as summon_trigger
            trigger = summon_trigger(spell_id=int(spell_id), stock=stock[gem_path], cost=cost,
                                     mission=demand.get('throne_objective'), turn=obs.turn)
        else:
            trigger = priority(profile=profile, demand=demand, spell_id=int(spell_id),
                               stock=stock[gem_path], cost=cost, gem_price=gem_price,
                               mission=demand.get('throne_objective'), turn=obs.turn)
            if (not isinstance(trigger, dict) or "triggered" not in trigger
                    or not isinstance(trigger.get("priority_bonus"), (int, float))
                    or isinstance(trigger.get("priority_bonus"), bool)
                    or not math.isfinite(trigger["priority_bonus"])):
                raise ValueError("a summon priority policy must return a decided record")
        net = value_total - cost * gem_price - opportunity + trigger['priority_bonus']
        if net <= 0:
            continue
        return {"replaces": prior,
                "order": ProposedOrder("cast_ritual", prior.commander_iid,
                                        {"spell_id": int(spell_id)}),
                "net_gain": net,
                "basis": {"profile": profile.get("id"), "spell_id": int(spell_id),
                          "unit_id": unit_id, "caster": prior.commander_iid,
                          "target_province": target, "remaining_units": remaining,
                          "repeatable_reinforcement": bool(
                              profile.get("repeatable_reinforcement")),
                          "objective_provinces": demand.get("target_provinces", []),
                          "throne_objective": demand.get("throne_objective"),
                          "gem_path": gem_path, "gem_cost": cost,
                          "gem_price": gem_price, "research_opportunity_cost": opportunity,
                          # The caster and any worn/treasury boosters are current,
                          # reusable assets.  Their acquisition is reported by the
                          # prerequisite portfolio and is not charged again on every
                          # cast.  This row prices only resources consumed this turn.
                          "marginal_cast_cost_gold": cost * gem_price + opportunity,
                          "reusable_asset_acquisition_cost_gold": 0.0,
                          "cost_scope": "consumed gems plus this caster turn; current caster and boosters not reacquired",
                          "research_level": int(spell.get("researchlevel") or 0),
                          "required_path_level": max(requirements.values(), default=0),
                          "summon_trigger": trigger,
                          "leadership_spare": leader_spare, "leadership_per_unit": leader_cost,
                          "native_basis": "current spells/BaseU rows and current-turn caster/lab/gem/research evidence"}}
    return None


def portfolio(obs, orders, *, gamedata_db, profiles, trajectory, unit_values,
              research_gold=8.0, gem_prices_by_path=None, priority=None,
              refused_casts=()):
    """Fund current ritual orders from distinct casters against one gem ledger.

    Profiles are the native combatant package catalog; values come from the
    current caller's unit-value table.  One mage/order and one gem ledger are
    shared, so this selector never duplicates a caster or stacks candidates.

    ``refused_casts`` are the ``(caster, spell)`` pairs the engine has already
    performed no cast for (``execution_monitor.known_refusals``).  Reaching the
    path level is not the same as being able to cast: such a caster is dropped
    from THIS spell's candidates so a different qualified caster can take it,
    instead of the same futile order being priced and paid for every turn.
    """
    candidates = []
    expanded_profiles = []
    effective_cache = {}
    refused_pairs = {tuple(pair) for pair in (refused_casts or ())}
    for profile in profiles or ():
        spell = _row(gamedata_db, 'spells', profile.get('spell_id'))
        if spell is None:
            continue
        for _, caster, paths in _caster_orders(
                obs, orders, gamedata_db, _spell_requirements(spell) or {},
                effective_cache=effective_cache):
            if (caster['instance_id'], int(profile['spell_id'])) in refused_pairs:
                continue
            quantity = _native_batch_quantity(gamedata_db, profile.get('spell_id'), paths)
            if quantity is not None:
                expanded_profiles.append(dict(profile, caster_id=caster['instance_id'], native_quantity=quantity))
    for profile in expanded_profiles:
        if profile.get("acquisition") != "ritual":
            continue
        profile_id = profile.get("id")
        # Recruitment-cost composites are not summon utility (zero-price
        # Golems previously received 0.5). Use the explicit spell prior until
        # current counterfactual combat benefits replace it.
        from dominions.agent.summon_value_prior import estimate
        spell = _row(gamedata_db, 'spells', profile.get('spell_id'))
        if spell is None:
            continue
        declared_kind = profile.get("summon_kind")
        if declared_kind is not None:
            native_kind = summon_kind(gamedata_db, profile.get("spell_id"), declared_kind)
            if native_kind is None:
                continue
        quantity = profile['native_quantity']
        prior = estimate(spell, quantity=quantity)
        # Prefer a positive current combat/economic value supplied by the live
        # caller. Recruitment composites for summons are commonly zero, so an
        # absent/nonpositive entry falls back to the explicit spell prior.
        supplied_value = (unit_values or {}).get(int(spell.get("damage") or 0))
        value = (float(supplied_value)
                 if isinstance(supplied_value, (int, float))
                 and math.isfinite(float(supplied_value)) and supplied_value > 0
                 else prior['gross_unit_value'])
        package = dict(profile)
        package["value_gold_each"] = float(value)
        package["batch_quantity"] = quantity
        if package.get("summon_kind") == "troop":
            package["unit_requirements"] = _native_unit_requirements(
                gamedata_db, spell.get("damage"))
            if not package["unit_requirements"]:
                continue
        for demand in derive_demands(obs, trajectory=trajectory,
                                     combatant_packages={profile_id: package},
                                     profile_id=profile_id):
            candidate = choice(obs, orders, gamedata_db=gamedata_db,
                               profile=profile, demand=demand,
                               research_gold=research_gold,
                               gem_prices_by_path=gem_prices_by_path,
                               priority=priority, _effective_cache=effective_cache)
            if candidate is not None:
                candidate['basis']['utility_prior'] = prior
                candidates.append(candidate)
    if not candidates:
        return []
    remaining = dict((obs.nation_state or {}).get('gem_stock_by_path') or {})
    selected, casters, demands = [], set(), set()
    reserved = {}
    from dominions.agent.summon_trigger import rank_candidates
    for candidate in rank_candidates(candidates, remaining):
        basis = candidate['basis']
        caster = candidate['order'].commander_iid
        demand_key = (basis['unit_id'], basis['target_province'],
                      caster if basis.get('repeatable_reinforcement') else None)
        path, cost = basis['gem_path'], basis['gem_cost']
        trigger = basis.get('summon_trigger', {})
        reserve = max(reserved.get(path, 0),
                      trigger.get('reserve', 0) if trigger.get('triggered') else 0)
        if caster in casters or demand_key in demands or remaining.get(path, 0) - cost < reserve:
            continue
        reserved[path] = reserve
        remaining[path] -= cost
        casters.add(caster)
        demands.add(demand_key)
        selected.append(candidate)
    return selected


def reserved_casters(obs, orders, *, gamedata_db, profiles, trajectory, unit_values,
                     research_gold=8.0, gem_prices_by_path=None,
                     priority=None, refused_casts=()) -> set[int]:
    """Commanders a currently fundable summon ritual has FIRST claim on this turn.

    The high-path summons in our catalogue ask for the same one commander the
    globals do.  Troll King's Court needs Earth 4 and Contact Iron Angel needs
    Earth 5 with Astral 2; in MA Ulm that is the pretender alone, because a
    Master Smith stands at Earth 2 and no Astral at all.  The remote site
    search needs Astral as well (Acashic Record 2, Acashic Knowledge 3), so it
    can only ever take THAT commander's month -- and it runs first.

    Four finished v12 campaigns show the cost.  Counting only the turns on
    which Troll King's Court was genuinely castable (Conjuration 6 reached and
    65 Earth gems banked):

        v12-round10/g000   54 castable turns, 54 with the site search holding
                           the caster -> 0 casts
        v12-round11/g000   54 castable turns, 48 held (commander 8019) -> 0
        v12-round11/g001   27 castable turns, 23 held -> 0
        v12-round11/g002   16 castable turns, 16 held -> 0
        v12-round11/g003   11 castable turns,  0 held -> CAST on turn 44

    Every stored game in which nothing held that commander cast the summon;
    every game in which the site search held him cast it zero times.

    This is the SAME portfolio selector asked one question earlier, exactly as
    ``global_rituals.reserved_casters`` asks the global selector earlier: it
    names a commander only after research, path level, protected lab, priced
    demand, leadership and the gem ledger have all cleared, so the claim exists
    only on a turn the cast would really happen.
    """
    return {int(candidate['order'].commander_iid)
            for candidate in portfolio(
                obs, orders, gamedata_db=gamedata_db, profiles=profiles,
                trajectory=trajectory, unit_values=unit_values,
                research_gold=research_gold,
                gem_prices_by_path=gem_prices_by_path, priority=priority,
                refused_casts=refused_casts)
            if candidate['order'].commander_iid is not None}
