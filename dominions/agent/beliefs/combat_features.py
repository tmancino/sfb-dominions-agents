"""Fair pre-action combat features shared by offline learning and future inference.

Accept only the explicit pre-action input object, never resolver labels. Garrison
reports are observations, not claims of complete enemy force or current PD.
"""

from collections import Counter

FEATURE_SCHEMA = "combat_pre_action_v2"
INJURY_SCHEMA = "combat_pre_action_v3_partial_injuries"
MARCH_RISK_SCHEMA = "combat_pre_action_v4_experimental_march_risk"
PD_REPORT_SCHEMA = "combat_pre_action_v5_observed_pd"
#: A fort changes the fight itself (walls, and the storm-vs-siege choice this harness does
#: not script yet) -- not modelling it at all made every national target look like open
#: ground to the odds model. `has_fort` is decoded and stored on every province record
#: already (agent/perception.py); this schema is the first to actually read it.
FORT_SCHEMA = "combat_pre_action_v6_fort_aware"
#: The schemas that actually emit `enemy_standing_army_reported_empty` (see `features`
#: below). A model trained on any of these can be asked about a province whose only
#: intel is a current scout report saying it holds no standing army -- the raid target.
#: A new schema must be added here deliberately, or the abstention in
#: `AttackOdds.national_assessment` holds, which is the correct fail-closed direction.
EMPTY_REPORT_SCHEMAS = frozenset({PD_REPORT_SCHEMA, FORT_SCHEMA})


def features(inputs, *, schema="combat_pre_action_v1"):
    if schema not in {"combat_pre_action_v1", FEATURE_SCHEMA, INJURY_SCHEMA, MARCH_RISK_SCHEMA,
                      PD_REPORT_SCHEMA, FORT_SCHEMA}:
        raise ValueError("unsupported combat feature schema")
    units = inputs["deployment"]["units"]
    own = {u["instance_id"]: u for u in units}
    f = Counter()
    f["own_n"] = len(units)
    f["own_commanders"] = sum(bool(u.get("is_commander")) for u in units)
    for u in units:
        f[f"own_type:{u['type_id']}"] += 1
    hp = sum(max(0, u.get("current_hp", 0)) for u in units)
    full = sum(max(0, u.get("full_hp", 0)) for u in units)
    f["own_hp_fraction"] = hp / full if full else 0
    f["own_hp_unknown"] = int(not full)
    target = inputs.get("target") or {}
    if target.get("terrain") is not None:
        f[f"terrain:{target['terrain']}"] = 1
    if schema == FORT_SCHEMA:
        # has_fort is map/observation data, not fog-of-war-gated troop intel -- decoded
        # for every province record already (agent/perception.py), so "unknown" is not
        # a real state here the way it is for enemy troop counts below.
        f["target_has_fort"] = int(bool(target.get("has_fort")))
    f["enemy_pd_unknown"] = 1  # raw numeric enemy province field is not visibility-validated
    if schema in {PD_REPORT_SCHEMA, FORT_SCHEMA}:
        from dominions.agent.beliefs.province_defense import estimate

        turn, reported = inputs.get('turn'), target.get('defense_report_turn')
        valid = (type(turn) is int and type(reported) is int and 0 <= reported <= turn)
        pd = estimate(target.get('defense_description'), observed_turn=reported,
                      current_turn=turn) if valid else {}
        known = valid and pd.get('lower') is not None
        f['enemy_pd_report_unknown'] = int(not known)
        if known:
            # Report bands are evidence, not exact current PD; purchases and
            # bonuses after observation remain outside these provisional bounds.
            f['enemy_pd_report_lower'] = pd['lower']
            f['enemy_pd_report_upper'] = pd['upper']
            f['enemy_pd_report_age'] = turn-reported
            f['enemy_pd_report_bounds_verified'] = int(pd['bounds_verified_dom6'])
    report = inputs.get("garrison_report") or {}
    f["enemy_report_missing"] = int(not report)
    if schema in {PD_REPORT_SCHEMA, FORT_SCHEMA}:
        from dominions.formats.message_intel import confirmed_empty_standing_army

        empty = not report and confirmed_empty_standing_army(target, inputs.get('turn'))
        f['enemy_standing_army_reported_empty'] = int(empty)
        if empty:
            f['enemy_report_missing'] = 0
            f['visible_enemy_total'] = 0
    if report:
        f["visible_enemy_total"] = sum(report.values())
        for tid, n in report.items():
            f[f"visible_enemy:{tid}"] = n
    orders = inputs.get("battle_orders") or []
    f["own_scripts_missing"] = int(not orders)
    for c in orders:
        if c["instance_id"] not in own:
            raise ValueError("scripted commander outside deployed own force")
        f[f"commander_order:{c['order']}"] += 1
        f["commander_x_sum"] += c["x"]
        f["commander_y_sum"] += c["y"]
        for s in c["squads"]:
            members = s["unit_ids"]
            if any(i not in own for i in members):
                raise ValueError("scripted squad outside deployed own force")
            n = len(members)
            for key in ("order", "target", "formation"):
                f[f"squad_{key}:{s[key]}"] += n
            f["squad_x_weighted"] += n * s["x"]
            f["squad_y_weighted"] += n * s["y"]
            if schema in {FEATURE_SCHEMA, INJURY_SCHEMA, MARCH_RISK_SCHEMA, PD_REPORT_SCHEMA, FORT_SCHEMA}:
                commander_type = own[c["instance_id"]]["type_id"]
                for iid in members:
                    tid = own[iid]["type_id"]
                    prefix = f"assigned_type:{tid}:commander_type:{commander_type}"
                    for key in ("order", "target", "formation"):
                        f[f"{prefix}:{key}:{s[key]}"] += 1
                    # Joint coordinates distinguish mirrored assignments and preserve
                    # formation membership instead of only population-wide sums.
                    f[f"{prefix}:placement:{s['x']}:{s['y']}"] += 1
    if schema in {INJURY_SCHEMA, MARCH_RISK_SCHEMA, PD_REPORT_SCHEMA, FORT_SCHEMA}:
        turn = inputs.get("turn")
        if type(turn) is not int or turn < 0:
            raise ValueError("current turn required for injury features")
        for u in units:
            category = "mount" if u.get("is_mount") else "commander" if u.get("is_commander") else "soldier"
            evidence = u.get("afflictions") or {}
            current = evidence.get("turn") == turn
            fields = ("limp", "chest_wound", "experimental_march_risk") if schema in {MARCH_RISK_SCHEMA, PD_REPORT_SCHEMA, FORT_SCHEMA} else ("limp", "chest_wound")
            for injury in fields:
                flag = evidence.get(injury) if current else None
                suffix = "unknown" if type(flag) is not bool else "present" if flag else "absent"
                f[f"injury:{category}:{injury}:{suffix}"] += 1
            f[f"injury:{category}:other_unknown"] += int(not current or evidence.get("complete") is not True)
            if u.get("is_mount") and current and evidence.get("limp") is True:
                rider = own.get(u.get("rider_iid"))
                if rider is not None and not rider.get("is_mount"):
                    kind = "commander" if rider.get("is_commander") else "soldier"
                    f[f"injury:{kind}:linked_limping_mount"] += 1
                else:
                    f["injury:limping_mount:link_unknown"] += 1
            if schema in {MARCH_RISK_SCHEMA, PD_REPORT_SCHEMA, FORT_SCHEMA} and u.get("is_mount") and current and evidence.get("experimental_march_risk") is True:
                rider = own.get(u.get("rider_iid"))
                if rider is not None and not rider.get("is_mount"):
                    kind = "commander" if rider.get("is_commander") else "soldier"
                    f[f"injury:{kind}:linked_experimental_march_risk_mount"] += 1
                else:
                    f["injury:experimental_march_risk_mount:link_unknown"] += 1
    return dict(f)
