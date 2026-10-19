"""Offline resolver labels. Never expose engine debug content to a playing policy."""

import re

_START = re.compile(r"^host_battle: lnr (\d+),")
_PD = re.compile(r"^crvcr: put land (\d+), owner (-?\d+), fortowner (-?\d+), pd (\d+)$")
_DIRECTION = re.compile(
    r"^host_battle lnr (\d+) \(owner -?\d+/-?\d+\), cstlmode -?\d+, att (-?\d+), def (-?\d+),"
)
_WINNER = re.compile(r"^_____ the winner is (\d+) _____$")


def extract(log):
    rows = []
    current = None
    for number, line in enumerate(log.splitlines(), 1):
        start = _START.match(line)
        if start:
            current = {"province": int(start[1]), "start_line": number}
            continue
        direction = _DIRECTION.match(line)
        if direction and current is not None and int(direction[1]) == current["province"]:
            pair = (int(direction[2]), int(direction[3]))
            previous = (current.get("attacker_nation"), current.get("defender_nation"))
            if current.get("direction_conflict") or (previous != (None, None) and previous != pair):
                for key in ("attacker_nation", "defender_nation", "direction_line"):
                    current.pop(key, None)
                current["direction_conflict"] = True
            elif min(pair) >= 0 and pair[0] != pair[1]:
                current.update(
                    attacker_nation=pair[0], defender_nation=pair[1], direction_line=number
                )
        pd = _PD.match(line)
        if pd and current is not None and int(pd[1]) == current["province"]:
            current.update(
                province_defense=int(pd[4]),
                province_defense_line=number,
                defender_owner=int(pd[2]),
                fort_owner=int(pd[3]),
                roster_scope="persistent units; generated province defense requires separate coverage",
            )
        winner = _WINNER.match(line)
        if winner and current is not None:
            rows.append(
                {
                    **current,
                    "winner_nation": int(winner[1]),
                    "winner_line": number,
                    "visibility": "teacher_only",
                    "basis": "explicit engine battle winner",
                    "training_ready": False,
                }
            )
            current = None
    return rows


def match_player_reports(labels, battles, nation_id):
    """Join unique province reports or uniquely identified opposing nation pairs.

    Post-battle composition is a training target/context, never a fair pre-action
    input. A matched winner is not sufficient to make a row training-ready.
    """
    from collections import Counter

    label_counts = Counter(r["province"] for r in labels)
    report_counts = Counter(b["province"] for b in battles)
    rows = []
    for index, battle in enumerate(battles):
        province = battle["province"]
        sides = {int(n): count for n, count in battle.get("sides", {}).items()}
        if sides.get(nation_id, 0) <= 0:
            continue
        row = {
            "province": province,
            "report_index": index,
            "training_ready": False,
            "visibility": "teacher_only",
            "winner_nation": None,
            "status": "unmatched",
            "direction_verified": False,
        }
        unique_province = report_counts[province] == 1 and label_counts[province] == 1
        pair = {n for n, count in sides.items() if count > 0}
        candidates = [r for r in labels if r["province"] == province]
        if not unique_province:
            candidates = [r for r in candidates
                          if not r.get("direction_conflict") and r.get("direction_line")
                          and len(pair) == 2
                          and {r.get("attacker_nation"), r.get("defender_nation")} == pair]
            same_pair_reports = [b for b in battles if b["province"] == province
                                 and {int(n) for n, count in b.get("sides", {}).items()
                                      if count > 0} == pair]
            if len(same_pair_reports) != 1:
                candidates = []
        if len(candidates) != 1:
            row["reason"] = "requires unique province or unique report and explicit nation-pair label"
        else:
            label = candidates[0]
            winner = label["winner_nation"]
            if sides.get(winner, 0) <= 0:
                row["reason"] = "winner not represented in player battle participants"
            else:
                row.update(
                    status="matched",
                    winner_nation=winner,
                    start_line=label["start_line"],
                    winner_line=label["winner_line"],
                    reason=("unique province and participant match" if unique_province
                            else "unique explicit nation-pair and participant match"),
                )
                attacker, defender = label.get("attacker_nation"), label.get("defender_nation")
                direction_ok = (
                    not label.get("direction_conflict")
                    and type(attacker) is int
                    and type(defender) is int
                    and attacker != defender
                    and sides.get(attacker, 0) > 0
                    and sides.get(defender, 0) > 0
                    and bool(label.get("direction_line"))
                )
                row["direction_verified"] = direction_ok
                if direction_ok:
                    row.update(
                        attacker_nation=attacker,
                        defender_nation=defender,
                        direction_line=label["direction_line"],
                    )
                for key in (
                    "province_defense",
                    "province_defense_line",
                    "defender_owner",
                    "fort_owner",
                    "roster_scope",
                    "direction_conflict",
                ):
                    if key in label:
                        row[key] = label[key]
        rows.append(row)
    return rows


_DISEASE_DEATH = re.compile(r"^(.+) \(unr (\d+), hp (-?\d+), lnr (\d+)\) died from disease$")
_DEATH = re.compile(
    r"^remove dead (.+) \(unr (\d+), hp (-?\d+), lnr (\d+) \[(-?\d+),(-?\d+)\]\) from bg "
)


def death_events(log):
    """Explicit resolver death events, without guessing unit identity.

    `unr` is an engine reference, not yet a validated persistent instance ID.
    Terrain objects and temporary summons can appear here. Consumers must join
    verified participants before using these as troop-loss training labels.
    """
    events = []
    battle = None
    finished = False
    for number, line in enumerate(log.splitlines(), 1):
        start = _START.match(line)
        if start:
            battle = {"province": int(start[1]), "start_line": number}
            finished = False
        disease = _DISEASE_DEATH.match(line)
        if (
            disease
            and battle is not None
            and int(disease[4]) == battle["province"]
            and int(disease[3]) <= 0
        ):
            events.append(
                {
                    **battle,
                    "line": number,
                    "name": disease[1],
                    "engine_unit_ref": int(disease[2]),
                    "hp": int(disease[3]),
                    "position": None,
                    "visibility": "teacher_only",
                    "basis": "explicit engine disease death",
                    "cause": "disease",
                    "instance_id": None,
                    "nation": None,
                    "type_id": None,
                    "training_ready": False,
                }
            )
        match = None if finished else _DEATH.match(line)
        if match and battle is not None and int(match[4]) == battle["province"]:
            events.append(
                {
                    **battle,
                    "line": number,
                    "name": match[1],
                    "engine_unit_ref": int(match[2]),
                    "hp": int(match[3]),
                    "position": [int(match[5]), int(match[6])],
                    "visibility": "teacher_only",
                    "basis": "explicit remove dead engine event",
                    "instance_id": None,
                    "nation": None,
                    "type_id": None,
                    "training_ready": False,
                }
            )
        if _WINNER.match(line):
            finished = True
    return events


_ACTOR = re.compile(r"^gettarget player (\d+) .*? targtype \d+ unr (.+) \((\d+)\) eu ")


def attributed_death_events(log):
    """Attach a nation only when explicit actor lines agree within this battle.

    Engine references remain distinct from persistent IDs. Repeated/conflicting
    identities and actors absent from target-selection traces stay unresolved.
    """
    identities = {}
    battle = None
    for number, line in enumerate(log.splitlines(), 1):
        start = _START.match(line)
        if start:
            battle = number
        actor = _ACTOR.match(line)
        if actor and battle is not None:
            key = (battle, int(actor[3]))
            identities.setdefault(key, set()).add((int(actor[1]), actor[2]))
        if _WINNER.match(line):
            battle = None
    rows = death_events(log)
    for row in rows:
        matches = identities.get((row["start_line"], row["engine_unit_ref"]), set())
        if len(matches) == 1:
            nation, name = next(iter(matches))
            if name == row["name"]:
                row.update(
                    nation=nation,
                    nation_basis="unique explicit gettarget player and matching actor name",
                )
    return rows


def _commander_name_forms(name, type_name):
    """Match native byte-preserving names against Unicode resolver text."""
    if not name:
        return set()
    names = {name}
    try:
        names.add(name.encode("latin1").decode("utf-8"))
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    if type_name:
        names.update(f"{personal} the {type_name}" for personal in tuple(names))
    return names


def persistent_death_candidates(log, battles, unit_names):
    """Match explicit deaths only to this battle's stored participants.

    Candidates still require cross-capture validation before training promotion.
    Whole-resolver IDs are unsafe: absent units' slots can be reused for PD.
    """
    from collections import Counter

    counts = Counter(b.province for b in battles)
    events = attributed_death_events(log)
    labels = extract(log)
    starts = Counter(r["province"] for r in labels)
    reports = [dict(province=b.province, sides=dict(Counter(u.nation for u in b.units)))
               for b in battles]
    scoped = {}
    for nation in {u.nation for b in battles for u in b.units}:
        for row in match_player_reports(labels, reports, nation):
            if row["status"] == "matched":
                scoped[(row["province"], row["start_line"])] = battles[row["report_index"]]
    for event in events:
        province = event["province"]
        if counts[province] == 1 and starts[province] == 1:
            battle = next(b for b in battles if b.province == province)
        else:
            battle = scoped.get((province, event["start_line"]))
            if battle is None:
                continue
        units = [u for u in battle.units if u.instance_id == event["engine_unit_ref"]]
        if len(units) != 1:
            continue
        unit = units[0]
        names = {unit_names.get(unit.type_id)}
        for commander in battle.commanders:
            if commander.instance_id == unit.instance_id:
                names.update(_commander_name_forms(commander.name, unit_names.get(unit.type_id)))
        if event["name"] not in names or event["nation"] not in (None, unit.nation):
            continue
        event.update(
            instance_id=unit.instance_id,
            nation=unit.nation,
            type_id=unit.type_id,
            identity_basis="unique stored battle participant reference and matching name; candidate",
            participant_kind="persistent_roster_candidate",
        )
    return events


def reconcile_persistent_casualties(battle, events, live_after, *, start_line=None):
    """Offline per-participant masks; no losses inferred from absence or PD.

    Explicit matching deaths plus post-host survival can close the own-force
    label. Contradictions remain unknown, and generated units are out of scope.
    """
    events = [r for r in events if r["province"] == battle.province]
    if start_line is not None:
        events = [r for r in events if r.get("start_line") == start_line]
    elif len({r["start_line"] for r in events if r.get("start_line") is not None}) > 1:
        raise ValueError("repeated battle events require an explicit start_line")
    alive = {(u.instance_id, u.nation, u.type_id) for u in live_after if 0 < u.current_hp < 2000}
    dead = {
        (r["instance_id"], r["nation"], r["type_id"])
        for r in events
        if r["province"] == battle.province
        and r.get("participant_kind") == "persistent_roster_candidate"
        and r.get("instance_id") is not None
    }
    rows = []
    for unit in battle.units:
        key = (unit.instance_id, unit.nation, unit.type_id)
        conflict = key in alive and key in dead
        status = (
            "unknown"
            if conflict
            else "dead"
            if key in dead
            else "survived"
            if key in alive
            else "unknown"
        )
        evidence = [
            r
            for r in events
            if r["province"] == battle.province
            and (r.get("instance_id"), r.get("nation"), r.get("type_id")) == key
            and r.get("participant_kind") == "persistent_roster_candidate"
        ]
        rows.append(
            dict(
                instance_id=unit.instance_id,
                nation=unit.nation,
                type_id=unit.type_id,
                status=status,
                conflict=conflict,
                label_mask=status != "unknown",
                death_causes=sorted({r.get("cause", "unspecified") for r in evidence}),
                death_evidence_lines=sorted({r["line"] for r in evidence if "line" in r}),
            )
        )
    return dict(
        province=battle.province,
        visibility="teacher_only",
        scope="stored persistent battle participants; generated defenders excluded",
        units=rows,
        complete=all(r["label_mask"] for r in rows),
        training_ready=False,
    )


_CAST = re.compile(
    r"^castspell: cnr(\d+) spl(\d+) \((.+)\) vis(-?\d+) x(-?\d+) y(-?\d+) spldmg(-?\d+)$"
)


def spell_events(log, *, battles=None, unit_names=None):
    """Explicit battle cast invocations, not spell-choice evaluations or effect claims.

    cnr is a battle-local commander reference, not a persistent instance ID.
    Names and local references do not establish nation/identity on their own.
    Optional decoded battle reports and gamedata names permit a conservative
    persistent commander join; generated units remain outside that roster.
    """
    events = []
    current = None
    actor = None
    announced = None
    tick = None
    tick_line = None
    invocation_index = 0
    for number, line in enumerate(log.splitlines(), 1):
        start = _START.match(line)
        if start:
            current = {"province": int(start[1]), "start_line": number}
            actor = None
            announced = None
            tick = None
            tick_line = None
            invocation_index = 0
        elif _WINNER.match(line):
            current = None
            actor = None
            announced = None
        elif current is not None:
            tick_match = re.match(r"^TickBattle (\d+) \+\d+ \(bcs -?\d+\)$", line)
            if tick_match:
                tick = int(tick_match[1])
                tick_line = number
            if line.startswith("executeorder:"):
                actor = None
                announced = None
                match = re.match(
                    r"^executeorder: (.+) \(unr (\d+), hp -?\d+, lnr (\d+) \[.*\]\) \(\d+\) preparing ",
                    line,
                )
                if match and int(match[3]) == current["province"]:
                    actor = {
                        "engine_unit_ref": int(match[2]),
                        "caster_name": match[1],
                        "actor_line": number,
                    }
            narrative = re.match(r"^(.+) casts (.+)$", line)
            if narrative:
                announced = (narrative[1], narrative[2])
            cast = _CAST.match(line)
            if cast:
                invocation_index += 1
                attribution = {}
                if (
                    actor
                    and announced
                    and announced[1] == cast[3]
                    and (
                        actor["caster_name"] == announced[0]
                        or actor["caster_name"].startswith(announced[0] + " the ")
                    )
                ):
                    attribution = {
                        **actor,
                        "actor_basis": "same executeorder context and matching cast announcement",
                    }
                events.append(
                    {
                        **attribution,
                        **current,
                        "line": number,
                        "battle_commander_ref": int(cast[1]),
                        "spell_id": int(cast[2]),
                        "spell_name": cast[3],
                        "invocation_index": invocation_index,
                        "invocation_key": [current["start_line"], invocation_index],
                        "battle_tick": tick,
                        "battle_tick_line": tick_line,
                        "target_position": [int(cast[5]), int(cast[6])],
                        "instance_id": None,
                        "nation": None,
                        "visibility": "teacher_only",
                        "basis": "explicit engine castspell invocation",
                        "effect_verified": False,
                        "training_ready": False,
                    }
                )
                actor = None
                announced = None
    if battles is not None and unit_names is not None:
        _match_spell_participants(events, log, battles, unit_names)
    return events


def _match_spell_participants(events, log, battles, unit_names):
    """Join only unique completed battle scopes and named persistent commanders.

    Never search the whole resolver roster: temporary PD references can collide
    with nonparticipants. Repeated province battles have no validated ordering.
    This is an offline identity candidate, not a spell-effect verification.
    """
    from collections import Counter

    reports = Counter(b.province for b in battles)
    labels = extract(log)
    starts = Counter(r["province"] for r in labels)
    completed = {(r["province"], r["start_line"]) for r in labels}
    for event in events:
        province = event["province"]
        if (
            reports[province] != 1
            or starts[province] != 1
            or (province, event["start_line"]) not in completed
            or "engine_unit_ref" not in event
        ):
            continue
        battle = next(b for b in battles if b.province == province)
        ref = event["engine_unit_ref"]
        units = [u for u in battle.units if u.instance_id == ref]
        commanders = [c for c in battle.commanders if c.instance_id == ref]
        if len(units) != 1 or len(commanders) != 1:
            continue
        unit, commander = units[0], commanders[0]
        if commander.nation != unit.nation:
            continue
        type_name = unit_names.get(unit.type_id)
        # Require a named commander, not merely a matching generic unit type.
        names = _commander_name_forms(commander.name, type_name)
        if event["caster_name"] not in names:
            continue
        event.update(
            instance_id=unit.instance_id,
            nation=unit.nation,
            type_id=unit.type_id,
            participant_kind="persistent_roster_candidate",
            identity_basis="unique stored battle commander and unit reference with matching personal name; candidate",
        )


# This is the explicit role record, NOT the colon-form battle check used by
# existing winner/casualty readers. Keep the two start conventions separate.
_ATTACK_ROLES = re.compile(
    r"^host_battle lnr (\d+) \(owner (-?\d+)/(-?\d+)\), "
    r"cstlmode (\d+), att (-?\d+), def (-?\d+), "
    r"attcoms (\d+), defcoms (\d+), xvcr (-?\d+)\s*$"
)


def attack_role_events(log: str) -> list[dict]:
    """Explicit native battle roles, for offline referee labels only.

    No inferred direction from roster order, ownership or winner. Each matched
    line is a distinct event, including repeated provinces. These records do
    not certify coverage of attack attempts without battles, source-stack
    identity, battle completion, or a negative observation window. Negative
    unresolved nation IDs and same-nation pairs are not usable role records.
    Province zero is retained as an explicitly unlocated event, never mapped
    to a real province or included in a province-target label by inference.
    """
    rows = []
    for number, line in enumerate(log.splitlines(), 1):
        match = _ATTACK_ROLES.match(line)
        if match is None:
            continue
        province, land, fort, mode, attacker, defender, ac, dc, xvcr = map(int, match.groups())
        if attacker < 0 or defender < 0 or attacker == defender:
            continue
        rows.append(
            {
                "start_line": number,
                "province": province if province > 0 else None,
                "raw_province": province,
                "location_status": "located" if province > 0 else "unresolved",
                "attacker_nation": attacker,
                "defender_nation": defender,
                "land_owner": land,
                "fort_owner": fort,
                "castle_mode": mode,
                "attacker_commanders": ac,
                "defender_commanders": dc,
                "xvcr": xvcr,
                "visibility": "teacher_only",
                "basis": "explicit native battle role record",
                "complete_attack_coverage": False,
                "training_ready": False,
            }
        )
    return rows
