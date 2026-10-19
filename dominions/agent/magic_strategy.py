"""Evidence-gated summon/thug/combatant graphs, reevaluated from current state.

Graph evaluation is planning, not order authorization. In particular, missing
resource, equipment, script or matchup adapters remain explicit blockers. Public
chassis/path recipes never assert effective instance capabilities or victories.
"""

import hashlib
import sqlite3
from copy import deepcopy
from pathlib import Path

from omegaconf import OmegaConf

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "magic_strategy_graphs.yaml"


def validate_ritual_rules(config, db):
    """Check declared ritual requirements against pinned public game data.

    This verifies definitions, not current research, effective paths, access,
    discounts, summoned quantities, or native execution.
    """
    from dominions.agent.beliefs.research_rules import PATHS

    path = Path(db)
    checked = []
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        for profile in config['profiles']:
            if profile['acquisition'] != 'ritual':
                continue
            row = conn.execute('SELECT * FROM spells WHERE id = ?',
                               (str(profile['spell_id']),)).fetchone()
            if row is None:
                raise ValueError(f"{profile['id']}: unknown spell")
            required = {}
            for slot in (1, 2):
                index, level = int(row[f'path{slot}']), int(row[f'pathlevel{slot}'])
                if level > 0:
                    if not 0 <= index < len(PATHS):
                        raise ValueError(f"{profile['id']}: unsupported ritual path")
                    required[PATHS[index]] = max(level, required.get(PATHS[index], 0))
            primary = int(row['path1'])
            if not 0 <= primary < len(PATHS):
                raise ValueError(f"{profile['id']}: unsupported primary path")
            expected = {'paths': required,
                        'research': {'school': int(row['school']), 'level': int(row['researchlevel'])},
                        'gem_path': PATHS[primary], 'gem_cost': int(row['gemcost'])}
            for key, value in expected.items():
                if profile.get(key) != value:
                    raise ValueError(f"{profile['id']}: {key} disagrees with game data")
            checked.append({'profile': profile['id'], 'spell_id': profile['spell_id'],
                            'name': row['name'], **expected})
    return {'gamedata_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'rituals': checked, 'scope': 'public requirements only; not order authorization'}


def load(path=DEFAULT_CONFIG):
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if config["schema"] != "dominions_magic_graph_v1":
        raise ValueError("unsupported magic graph schema")
    seen = set()
    for node in config["nodes"]:
        if node["id"] in seen or not set(node["needs"]).issubset(seen):
            raise ValueError("magic graph must be unique and topologically ordered")
        seen.add(node["id"])
    ids = [p["id"] for p in config["profiles"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate magic profile")
    return config


def evaluate(config, *, turn, state):
    """No cached active decisions: all evidence must be stamped for this turn.

    `casters` contains observed effective paths per individual living, available
    commander. Paths from different mages must never be pooled. Node evidence
    maps each profile and evidence key to {turn, value}; only literal True passes.
    These facts must be supplied by verified adapters, not an LLM assertion.
    """
    if state.get("turn") != turn:
        raise ValueError("magic graph state is not from the current turn")
    results = []
    for profile in config["profiles"]:
        if profile["nation_ids"] and state["nation_id"] not in profile["nation_ids"]:
            continue
        eligible = [
            c["instance_id"]
            for c in state.get("casters", [])
            if c.get("turn") == turn
            and c.get("available") is True
            and all(
                c.get("paths", {}).get(path, 0) >= level for path, level in profile["paths"].items()
            )
        ]
        evidence = (state.get("evidence") or {}).get(profile["id"], {})
        acquisition = evidence.get("acquisition_observed", {})
        acquired_ids = acquisition.get("unit_ids", [])
        acquired = (
            acquisition.get("turn") == turn and acquisition.get("value") is True
            and isinstance(acquired_ids, list) and bool(acquired_ids)
            and all(type(i) is int and i >= 0 for i in acquired_ids)
            and len(set(acquired_ids)) == len(acquired_ids)
        )
        statuses = {}
        nodes = []
        for node in config["nodes"]:
            fact = evidence.get(node["evidence"], {})
            own_ready = fact.get("turn") == turn and fact.get("value") is True
            if node["id"] == "access" and profile["acquisition"] == "ritual":
                own_ready = own_ready and bool(eligible)
            # Current observed ownership can satisfy acquisition without paying
            # again. A bool alone does not identify an existing force. Adapters
            # must verify these IDs are still living, owned, and fit the profile.
            needs = ["objective"] if node["id"] == "acquire" and acquired else node["needs"]
            dependencies = [n for n in needs if not statuses[n]]
            ready = own_ready and not dependencies
            statuses[node["id"]] = ready
            nodes.append(
                {
                    "id": node["id"],
                    "satisfied": ready,
                    "blocked_by": dependencies,
                    "evidence_missing_or_unmet": not own_ready,
                    "required_now": not (acquired and node["id"] in ("access", "resources")),
                }
            )
        frontier = [n["id"] for n in nodes if n["required_now"] and not n["satisfied"] and not n["blocked_by"]]
        results.append(
            {
                "profile": profile["id"],
                "role": profile["role"],
                "eligible_casters": eligible if profile["acquisition"] == "ritual" else [],
                "nodes": nodes,
                "next_requirements": frontier,
                "deploy_ready": statuses["deploy"],
                "scope": "planning only; no order submitted or victory predicted",
            }
        )
    return results


def refresh_acquisition(config, state, obs):
    """Recheck declared chassis groups against this observation, without inventing IDs."""
    state = deepcopy(state)
    units = {}
    duplicates = set()
    for unit in getattr(obs, "units", []):
        iid = unit.get("instance_id")
        if iid in units:
            duplicates.add(iid)
        units[iid] = unit
    for profile in config["profiles"]:
        fact = (state.get("evidence") or {}).get(profile["id"], {}).get("acquisition_observed")
        if not fact:
            continue
        ids = fact.get("unit_ids", [])
        valid = (fact.get("turn") == obs.turn and fact.get("value") is True
                 and isinstance(ids, list) and bool(ids)
                 and all(type(i) is int and i >= 0 for i in ids))
        selected = [units[i] for i in ids if i in units] if valid else []
        valid = valid and len(set(ids)) == len(ids) and len(selected) == len(ids)
        valid = valid and not any(i in duplicates for i in ids)
        valid = valid and all(u.get("nation") == obs.nation_id
                              and u.get("current_hp", 0) > 0 and not u.get("is_mount")
                              for u in selected)
        chassis = profile.get("chassis_type")
        escort = profile.get("escort_type")
        valid = valid and chassis is not None and any(
            u.get("type_id") == chassis and u.get("is_commander") for u in selected)
        allowed_types = {t for t in (chassis, escort) if t is not None}
        valid = valid and all(u.get("type_id") in allowed_types for u in selected)
        if escort is not None:
            valid = valid and sum(u.get("type_id") == escort and not u.get("is_commander")
                                  for u in selected) >= profile.get("escort_min", 0)
        valid = valid and len({u.get("province") for u in selected}) == 1
        valid = valid and all(type(u.get("province")) is int and u["province"] > 0 for u in selected)
        fact["value"] = bool(valid)
        fact["verification"] = "current owned living chassis group" if valid else "acquisition not verified"
    return state


def observed_recipe_options(config, obs):
    """Offer current same-province recipe subsets; never reserve or authorize them.

    Garrison transfers, typed capacity, earlier commitments and combat fidelity
    remain explicit downstream checks. Alternatives may share the same units.
    """
    groups = {}
    seen = set()
    duplicated = set()
    for unit in getattr(obs, "units", []):
        iid = unit.get("instance_id")
        if iid in seen:
            duplicated.add(iid)
        seen.add(iid)
    for unit in getattr(obs, "units", []):
        iid, province = unit.get("instance_id"), unit.get("province")
        if (type(iid) is not int or iid < 0 or iid in duplicated
                or unit.get("nation") != obs.nation_id or unit.get("is_mount")
                or unit.get("current_hp", 0) <= 0
                or type(province) is not int or province <= 0):
            continue
        groups.setdefault(province, []).append(unit)
    options = []
    for profile in config["profiles"]:
        if profile["nation_ids"] and obs.nation_id not in profile["nation_ids"]:
            continue
        if not profile.get("chassis_type"):
            continue
        for province, units in sorted(groups.items()):
            leaders = sorted((u for u in units if u.get("is_commander")
                              and u.get("type_id") == profile["chassis_type"]),
                             key=lambda u: u["instance_id"])
            escorts = sorted((u for u in units if not u.get("is_commander")
                              and u.get("type_id") == profile.get("escort_type")),
                             key=lambda u: (-u["current_hp"], u["instance_id"]))
            count = profile.get("escort_min", 0)
            if len(escorts) < count:
                continue
            for leader in leaders:
                options.append({"profile": profile["id"], "turn": obs.turn,
                                "province": province,
                                "unit_ids": [leader["instance_id"]] + [u["instance_id"] for u in escorts[:count]],
                                "scope": "composition candidate; assignment, availability and matchup unverified"})
    return options


def observed_graph_state(config, obs, *, orderable=None, committed=()):
    """Supply current bare-caster access, not funding or execution authority.

    Equipment-adjusted paths remain unsupported here. Native execution must
    still quote costs and recheck the final orders file. An owned lab and known
    research do not establish that this investment is worth making.
    """
    from collections import Counter

    counts = Counter(u.get('instance_id') for u in obs.units)
    labs = {p['province_id'] for p in obs.provinces
            if p.get('owner') == obs.nation_id and p.get('has_lab') is True
            and not p.get('under_siege')}
    casters = []
    for unit in obs.units:
        iid = unit.get('instance_id')
        inventory = unit.get('combat_inventory') or {}
        paths = inventory.get('stored_magic_paths')
        if (type(iid) is not int or iid < 0 or counts[iid] != 1
                or unit.get('nation') != obs.nation_id or not unit.get('is_commander')
                or unit.get('current_hp', 0) <= 0 or unit.get('province') not in labs
                or inventory.get('turn') != obs.turn or inventory.get('known') is not True
                or inventory.get('items_by_slot') != {} or not isinstance(paths, dict)
                or not paths or any(type(v) is not int or v < 0 for v in paths.values())):
            continue
        casters.append({'instance_id': iid, 'turn': obs.turn, 'paths': dict(paths),
                        'available': iid not in committed and (orderable is None or iid in orderable),
                        'province': unit['province'], 'basis': 'current bare stored paths at owned lab'})
    research = (obs.nation_state or {}).get('research_levels') or {}
    levels = research.get('levels') or {}
    evidence = {}
    for profile in config['profiles']:
        if profile['acquisition'] != 'ritual':
            continue
        requirement = profile['research']
        level = levels.get(requirement['school'], levels.get(str(requirement['school'])))
        researched = (research.get('turn') == obs.turn and type(level) is int
                      and level >= requirement['level'])
        eligible = [c['instance_id'] for c in casters if c['available']
                    and all(c['paths'].get(p, 0) >= n for p, n in profile['paths'].items())]
        evidence[profile['id']] = {'acquisition_access': {
            'turn': obs.turn, 'value': bool(researched and eligible),
            'caster_ids': eligible, 'research_satisfied': researched,
            'basis': 'current observed path, lab and research access; native quote still required'}}
    return {'turn': obs.turn, 'nation_id': obs.nation_id, 'casters': casters, 'evidence': evidence}


def candidates_for_turn(obs, ctx):
    """Expose possible plans to strategy without inventing missing execution facts."""
    from dominions.agent.thug_availability import refresh

    refresh(obs, ctx)
    config = load()
    ctx.features["magic_recipe_options"] = observed_recipe_options(config, obs)
    from dominions.agent.recipe_recruitment import missing_leaders, planning_menus

    menus = planning_menus(obs, ctx)
    ctx.features["recipe_recruitment_menus"] = menus
    points = ctx.features.get("commander_recruitment_points") or {}
    ctx.features["magic_recipe_completion_candidates"] = missing_leaders(
        obs, config["profiles"], menus=menus, points=points)
    from dominions.agent.recipe_selection import choose, value_candidates

    if "magic_recipe_outcome_estimates" in ctx.features:
        ctx.features["magic_recipe_valuation"] = value_candidates(
            obs, ctx, ctx.features["magic_recipe_completion_candidates"],
            ctx.features["magic_recipe_outcome_estimates"] or {})
    ctx.features["magic_recipe_selection"] = choose(
        obs.turn, ctx.features["magic_recipe_completion_candidates"],
        ctx.features.get("magic_recipe_valuation") or {})
    db = ctx.features.get("gamedata_db")
    if db is not None:
        ctx.features["magic_graph_rule_validation"] = validate_ritual_rules(config, db)
    state = ctx.features.get("magic_graph_state")
    if state is None:
        committed = {o.commander_iid for lane in ctx.lane_results.values()
                     for o in lane.chosen_orders(0) if o.commander_iid is not None}
        state = observed_graph_state(config, obs, orderable=ctx.features.get('orderable'),
                                     committed=committed)
    if state.get("nation_id") != obs.nation_id:
        raise ValueError("magic graph state belongs to another nation")
    state = bind_campaign_objectives(config, state, obs, ctx.features.get("trajectory") or {})
    state = refresh_acquisition(config, state, obs)
    ctx.features["magic_mission_plans"] = mission_plans(config, turn=obs.turn, state=state)
    from dominions.agent.investment_selection import choose_investments

    ctx.features["campaign_investment_selection"] = choose_investments(
        turn=obs.turn, nation_id=obs.nation_id,
        candidates=ctx.features.get("campaign_investment_candidates") or [],
        assessment=ctx.features.get("campaign_investment_assessment") or {})
    rows = evaluate(config, turn=obs.turn, state=state)
    profiles = {p["id"]: p for p in config["profiles"]}
    from dominions.agent.magic_research_agenda import evaluate as agenda
    from dominions.agent.magic_research_agenda import nation_plan

    plan = nation_plan(obs.nation_id)
    branches = []
    if plan is not None:
        research_rows = {r['id']: r for r in agenda(obs)}
        ritual_rows = {r['profile']: r for r in rows}
        for branch in plan['branches']:
            if branch['kind'] == 'ritual':
                profile = profiles.get(branch['profile'])
                if (profile is None or profile['acquisition'] != 'ritual'
                        or (profile['nation_ids'] and obs.nation_id not in profile['nation_ids'])):
                    raise ValueError('nation plan links an unavailable ritual profile')
                assessment = ritual_rows[branch['profile']]
            else:
                assessment = research_rows.get(branch['objective'], {
                    'turn': obs.turn, 'choose_research': False,
                    'blockers': ['current research observation unavailable']})
            branches.append({**branch, 'assessment': assessment})
    ctx.features['nation_magic_plan'] = {
        'turn': obs.turn, 'nation_id': obs.nation_id,
        'plan': plan['id'] if plan else None, 'branches': branches,
        'scope': 'current planning evidence; spending requires native order checks'}
    for row in rows:
        profile = profiles[row["profile"]]
        row["source"] = profile["source"]
        row["acquisition"] = profile["acquisition"]
        row["initial_recruit_gold"] = profile.get("initial_recruit_gold")
        row["escort_min"] = profile.get("escort_min")
        row["script_policy"] = profile["script_policy"]
        row["matchup_observations"] = profile.get("matchup_observations", [])
        row["evidence_status"] = profile.get("evidence_status", "recipe_requires_native_validation")
    return rows


def mission_plans(config, *, turn, state):
    """Expand creation graphs into current mission branches; never submit orders.

    Mission facts are keyed by profile then mission under mission_evidence.
    Creation dependencies remain shared; mission checks merge before deployment.
    """
    plans = []
    for creation in evaluate(config, turn=turn, state=state):
        for name, mission in config.get("missions", {}).items():
            if creation["role"] not in mission["roles"]:
                continue
            facts = state.get("mission_evidence", {}).get(creation["profile"], {}).get(name, {})
            missing = [key for key in mission["evidence"]
                       if facts.get(key, {}).get("turn") != turn
                       or facts.get(key, {}).get("value") is not True]
            plans.append({"profile": creation["profile"], "mission": name,
                          "purpose": mission["purpose"],
                          "creation_requirements": creation["next_requirements"],
                          "mission_requirements": missing,
                          "deploy_ready": creation["deploy_ready"] and not missing,
                          "scope": "planning only; matchup evidence required"})
    return plans


def value_creation(*, turn, quote, budget, prices):
    """Value a complete incremental plan using caller-supplied shadow prices.

    Flat resource keys preserve locality and path, e.g. resources:17, gems:E,
    commander_points:17, mage_orders:42, research_points. Quotes must include
    recruitment, summons, forging, transfers/travel and recurring upkeep over
    the declared horizon. Existing assets have no acquisition charge, but their
    deployment opportunity cost still belongs in the quote. Expected replacement
    losses belong in the separate outcome assessment, avoiding double counting. Unknown costs/prices block valuation rather than imply zero.
    Prices express a common utility unit, not a fixed gem-to-gold conversion.
    """
    import math

    for value in (quote, budget, prices):
        if value.get("turn") != turn:
            raise ValueError("creation valuation requires current turn inputs")
    costs = quote.get("costs")
    if quote.get("complete") is not True or not isinstance(costs, dict):
        return {"ready": False, "reason": "incomplete cost quote"}
    missing = [key for key in costs if costs[key] is None
               or budget.get("available", {}).get(key) is None
               or prices.get("values", {}).get(key) is None]
    if missing:
        return {"ready": False, "reason": "unknown costs, budget or prices", "missing": missing}
    for mapping in (costs, {k: budget["available"][k] for k in costs},
                    {k: prices["values"][k] for k in costs}):
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) or v < 0 for v in mapping.values()):
            raise ValueError("resource amounts and prices must be finite and nonnegative")
    shortages = {k: v - budget["available"][k] for k, v in costs.items()
                 if v > budget["available"][k]}
    return {"ready": not shortages, "costs": dict(costs), "shortages": shortages,
            "opportunity_cost": sum(v * prices["values"][k] for k, v in costs.items()),
            "scope": "incremental cost only; benefit and battle risk require separate evidence"}


def bind_campaign_objectives(config, state, obs, trajectory):
    """Connect ritual support to a current campaign goal, without funding approval.

    A campaign goal is intent, not a matchup assessment or permission to attack.
    All resource, transport, leadership and deployment gates remain independent.
    """
    from copy import deepcopy

    result = deepcopy(state)
    if (trajectory.get('turn') != obs.turn or state.get('turn') != obs.turn
            or state.get('nation_id') != obs.nation_id):
        return result
    known = {p['province_id'] for p in obs.provinces}
    goals = [p for p in trajectory.get('goal_provinces', [])
             if type(p) is int and p > 0 and p in known]
    if not goals:
        return result
    for profile in config['profiles']:
        if profile.get('acquisition') != 'ritual':
            continue
        if profile.get('nation_ids') and obs.nation_id not in profile['nation_ids']:
            continue
        facts = result.setdefault('evidence', {}).setdefault(profile['id'], {})
        if facts.get('objective_selected', {}).get('turn') == obs.turn:
            continue
        facts['objective_selected'] = {
            'turn': obs.turn, 'value': True, 'province': goals[0],
            'alternatives': goals[1:], 'route': trajectory.get('route'),
            'basis': 'support currently selected campaign goal; not a casting or attack approval',
        }
    return result
