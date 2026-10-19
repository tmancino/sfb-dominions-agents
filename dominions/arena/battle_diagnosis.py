"""Post-action commander protection evidence, without inferred death or causality."""


def diagnose(battle, live_after, nation):
    def fate(unit):
        matches = [r for r in live_after
                   if r.instance_id == unit.instance_id and r.nation == unit.nation
                   and r.type_id == unit.type_id]
        if len(matches) != 1:
            return {"status": "unknown"}
        r = matches[0]
        if r.current_hp == 0:
            return {"status": "observed_dead"}
        if not 0 < r.current_hp < 2000:
            return {"status": "unknown"}
        return {"status": "observed_alive", "province": r.province,
                "at_battle_province": r.province == battle.province}

    own = [u for u in battle.units if u.nation == nation]
    leaders = []
    for c in battle.commanders:
        if c.nation != nation:
            continue
        records = [u for u in own if u.instance_id == c.instance_id]
        guards = {s.squad_id for s in c.squads if s.order == "guard commander"}
        members = [u for u in own if u.squad_id in guards]
        leaders.append({"instance_id": c.instance_id, "name": c.name,
                        "fate": fate(records[0]) if len(records) == 1 else {"status": "unknown"},
                        "placement": {"x": c.x, "y": c.y}, "order": c.order,
                        "bodyguard_squads": sorted(guards),
                        "bodyguards_fought": [{"instance_id": u.instance_id, "fate": fate(u)}
                                             for u in members]})
    commander_ids = {c.instance_id for c in battle.commanders}
    troops = [u for u in own if u.instance_id not in commander_ids]
    counts = {"observed_alive": 0, "observed_dead": 0, "unknown": 0}
    for u in troops:
        counts[fate(u)["status"]] += 1
    return {"commanders": leaders, "troop_fates": counts,
            "cause_of_loss": "unresolved",
            "limitations": ["Survival is observed at turn end, not at each combat round.",
                            "Being elsewhere does not prove routing; absence does not prove death.",
                            "Guard orders and participation do not prove interception or protection.",
                            "Commander death alone does not establish that it caused defeat."]}
