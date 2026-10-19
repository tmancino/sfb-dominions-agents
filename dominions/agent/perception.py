#!/usr/bin/env python3
"""B1 of the turn loop (documents/agent-harness-loops.md): ONE function that turns a
nation's fog-limited `.trn` into the `Observation` every decider and every intelligence
sub-agent reads. File in, Observation out, no engine, no god view.

What it reads, and from which proven decoder:
- own and visible units (`decode_2h.unit_records` on the `.trn`, with nation and province);
- every province record with its map position and neighbours (`trn_provinces`);
- the two-line independent garrison records of neighbouring provinces (`trn_garrisons`);
- the reading nation's own state when the record is present (`trn_nation`);
- every province's terrain mask, dominion scales and visible magic-site slots, and from the
  slots the visible THRONES with their level (`trn_provinces`, decoded 2026-09-03);
- the score rows (`trn_scores`): the latest scoreboard numbers per nation the file carries
  (our own always; every nation's when the game exposes score graphs), including the
  victory points = throne points held.

Other nations' units are aggregated into `sightings` (nation, province, type_id, count):
the `.trn` shows an enemy army only in part (41 of 98 in the `capture` game), so a
sighting is a lower bound, never a roster. Independents are never unit records here;
their two-line garrison is the only thing the player is told (see `trn_garrisons`).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from dominions.agent.isolation import assert_fog_limited
from dominions.agent.types import Observation
from dominions.formats import (
    decode_2h,
    province_stats,
    state_reader,
    trn_garrisons,
    trn_nation,
    trn_provinces,
    trn_roster,
    trn_scores,
)

#: Owner id the engine uses for the independent unit pool in the unit block (not a
#: nation); such records are not sightings of anyone.
INDEPENDENT_POOL_OWNER = 2


def capital_from_nation_record(data: bytes, nation_name: str) -> int | None:
    """Known header province, only when the nation's record is unambiguous.

    This is the same field copied by birth_2h into the orders header; it is
    not inferred from where a scout or traveling commander happens to stand.
    """
    import struct

    from dominions.formats.reconstruct_2h import nation_name_marker

    marker = nation_name_marker(nation_name)
    candidates = []
    offset = data.find(marker)
    while offset >= 0:
        if offset >= 4:
            province = struct.unpack_from("<I", data, offset - 4)[0]
            if 1 <= province <= trn_provinces.MAX_PLAUSIBLE_PROVINCE:
                candidates.append(province)
        offset = data.find(marker, offset + 1)
    return candidates[0] if len(set(candidates)) == 1 else None


def observed_commander_ids(details: dict) -> set[int]:
    """Commander identities with the same chain/name validity as the order writer."""
    from dominions.formats import trn_commanders

    return {
        iid
        for iid, (name, number, _squads) in details.items()
        if number is not None
        and 0 <= number < 0x10000
        and trn_commanders.printable_native_name(name)
    }


def commander_inventory_observation(
    data, records, instance_id, turn, *, record_by_id=None, region_lo=None,
    squad_ids=None, detail_anchors=None,
):
    """Current owned-detail inventory; unreadable is unknown, never empty gear."""
    from dominions.formats.carried_resources import read_detail_resources
    from dominions.formats.stored_magic_paths import read as read_stored_paths
    from dominions.formats.trn_commanders import _find_detail_block, equipped_items

    if record_by_id is None:
        matches = [r for r in records if r.instance_id == instance_id]
        record = matches[0] if len(matches) == 1 else None
    else:
        record = record_by_id.get(instance_id)
    if record is None or not records:
        return {'turn': turn, 'known': False, 'reason': 'current commander record missing or ambiguous'}
    if region_lo is None:
        region_lo = max(r.offset for r in records) + decode_2h.RECORD_STRIDE
    if squad_ids is None:
        squad_ids = {r.squad_id for r in records if r.squad_id is not None}
    _, _, detail, _ = _find_detail_block(
        data, region_lo, instance_id, squad_ids,
        candidates=None if detail_anchors is None else detail_anchors.get(instance_id, ()),
    )
    if detail is None:
        return {'turn': turn, 'known': False, 'reason': 'current commander detail missing'}
    try:
        resources = read_detail_resources(data, detail, instance_id)
        items = equipped_items(data, detail)
        paths = read_stored_paths(data, detail, instance_id, include_holy=True)
    except ValueError as error:
        return {'turn': turn, 'known': False, 'reason': str(error)}
    return {'turn': turn, 'known': True, 'items_by_slot': items,
            'carried_resources': resources, 'stored_magic_paths': paths}


def fort_project_observations(data: bytes, hp: dict[int, int], nation_id: int) -> list[dict]:
    """Owned paid Palisades and their still-assigned, alive current builders.

    A hold order means interrupted work, not permission to assign a new builder.
    Current roster/detail identities exclude stale battle records and type-only
    commander guesses. No engine debug or hidden state is consumed.
    """
    from dominions.formats import province_orders, trn_commanders

    projects = [
        r
        for r in trn_provinces.read_provinces(data)
        if r.owner == nation_id and province_orders.fort_under_construction(data, r.province_id)
    ]
    if not projects:
        return []
    records = trn_roster.current_records(data, hp)
    ids = observed_commander_ids(trn_commanders.commander_numbers(data, hp, records=records))
    alive = {
        r.instance_id: r
        for r in records
        if r.nation == nation_id and r.current_hp > 0 and r.instance_id in ids
    }
    builders = {}
    for iid, unit in alive.items():
        commander = decode_2h.commander_at(data, records, iid)
        if (
            commander is not None
            and commander.offset + decode_2h.MOVE_DEST + 2 <= len(data)
            and decode_2h.read_move_order(data, commander).order == 20
        ):
            builders.setdefault(unit.province, []).append(unit.instance_id)
    return [
        {"province_id": r.province_id, "builder_ids": sorted(set(builders.get(r.province_id, [])))}
        for r in projects
    ]


def province_queue_observations(data, provinces, nation_id):
    """Current per-site queue depths; unreadable queues remain explicit unknowns."""
    from dominions.formats.province_orders import UnsupportedProvince, read_recruit_queue_depth
    from dominions.formats.recruitment_progress import read as read_recruitment_progress

    rows = {}
    for province in provinces:
        if province.get("owner") != nation_id:
            continue
        pid = province["province_id"]
        try:
            commanders, troops = read_recruit_queue_depth(data, pid)
            rows[pid] = {
                "commanders": commanders,
                "troops": troops,
                "basis": "current province queue",
            }
            try:
                progress = read_recruitment_progress(data, pid)
                rows[pid].update(
                    commander_types=list(progress["commander_types"]),
                    troop_types=list(progress["troop_types"]),
                    recruitment_progress_basis=progress["basis"],
                )
            except Exception as exc:
                # Queue depth remains useful, but typed pending work is
                # explicitly unavailable when the progress tail is absent.
                rows[pid]["typed_queue_reason"] = str(exc)
        except (ValueError, UnsupportedProvince) as exc:
            rows[pid] = {
                "commanders": None,
                "troops": None,
                "basis": "unreadable queue",
                "reason": str(exc),
            }
    return rows


def perceive(
    trn_path: Path, gamedata_db: Path, nation_id: int, nation_file: str | None = None,
    game_settings: dict | None = None,
) -> Observation:
    trn_path = Path(trn_path)
    data = trn_path.read_bytes()
    header = decode_2h.read_header(data)
    turn = header.turn
    hp = state_reader._hp_by_type(gamedata_db)
    valid = trn_roster.valid_types(gamedata_db)

    units: list[dict] = []
    seen: Counter = Counter()
    all_records = trn_roster.current_records(data, hp)
    from dominions.formats import trn_commanders

    # Detail blocks are a property of this immutable turn file. Build the
    # measured anchor index once; doing it per commander turns one linear scan
    # into O(commanders * file-size) work on large armies.
    # Preserve the old ambiguity behavior: duplicate instance ids must remain
    # unreadable rather than silently selecting whichever record came last.
    record_by_id = {}
    duplicate_ids = set()
    for record in all_records:
        if record.instance_id in record_by_id:
            duplicate_ids.add(record.instance_id)
        else:
            record_by_id[record.instance_id] = record
    for instance_id in duplicate_ids:
        record_by_id.pop(instance_id, None)
    region_lo = (
        max((r.offset for r in all_records), default=0) + decode_2h.RECORD_STRIDE
    )
    squad_ids = {r.squad_id for r in all_records if r.squad_id is not None}
    detail_anchors = trn_commanders._detail_anchor_index(data, region_lo)

    commander_ids = observed_commander_ids(
        trn_commanders.commander_numbers(
            data, hp, records=all_records, anchors=detail_anchors
        )
    )
    mount_types = decode_2h.mount_types_from_db(gamedata_db)
    mount_links = decode_2h.mount_pairs(
        data, [r for r in all_records if r.nation == nation_id], mount_types
    )
    # a commander is a unit of a leader TYPE (fort leader or pretender, gamedata); a
    # missing squad id also marks an UNASSIGNED recruit, which stays in the garrison and
    # takes no orders -- measured 2026-09-03 when recruited War Dogs were "commanders"
    leader_types = decode_2h.leader_types_from_db(gamedata_db)
    from dominions.agent.tactics import poptypes

    leader_types = set(leader_types) | set(
        poptypes.all_commanders()
    )  # a province's own commanders too
    for r in all_records:
        row = {
            "instance_id": r.instance_id,
            "type_id": r.type_id,
            "current_hp": r.current_hp,
            "full_hp": r.full_hp,
            "squad_id": r.squad_id,
            "province": r.province,
            "nation": r.nation,
            "is_commander": r.instance_id in commander_ids or r.type_id in leader_types,
            "is_mount": r.type_id in mount_types,
            "rider_iid": mount_links.get(r.instance_id) if r.type_id in mount_types else None,
        }
        if r.nation == nation_id and r.instance_id in commander_ids:
            row['combat_inventory'] = commander_inventory_observation(
                data, all_records, r.instance_id, turn,
                record_by_id=record_by_id, region_lo=region_lo,
                squad_ids=squad_ids, detail_anchors=detail_anchors,
            )
        if r.nation == nation_id:
            from dominions.formats.unit_afflictions import read as read_afflictions

            row["afflictions"] = (
                {**read_afflictions(data[r.offset:r.offset + 173]), "turn": turn}
                if header.known_build else None
            )
            units.append(row)
        elif r.nation != INDEPENDENT_POOL_OWNER:
            seen[(r.nation, r.province, r.type_id)] += 1
    sightings = [
        {"nation": n, "province": p, "type_id": t, "count": c}
        for (n, p, t), c in sorted(seen.items())
    ]

    records = trn_provinces.read_provinces(data)
    from dominions.agent.known_site_income import observed_site_yields

    site_yields = observed_site_yields(records, gamedata_db)
    from dominions.formats import map_file

    map_name = map_file.map_name_in(data)
    map_path = map_file.find_map(map_name, trn_path.parent) if map_name else None
    layout = trn_provinces.read_layout(
        data, records, map_neighbours=map_file.read_neighbours(map_path) if map_path else None,
        map_size=map_file.read_size(map_path) if map_path else None)
    # Bound demographic anchor searches so missing fields cannot borrow the
    # following province's queue marker. The final record retains the scan cap.
    ordered_offsets = sorted(r.offset for r in records)
    demographic_spans = {
        offset: min(500, following - offset)
        for offset, following in zip(ordered_offsets, [*ordered_offsets[1:], len(data)])
    }
    provinces = [
        {
            "province_id": r.province_id,
            "name": r.name,
            "original_name": r.original_name,
            "owner": r.owner,
            # The native province table uses owner=0 for both fog and an actual
            # independent province. Keep that ambiguity explicit so consumers
            # do not turn a scout's disappearance into a capture/razing fact.
            "owner_observed": r.owner != 0,
            "owner_observation_basis": "native owner field" if r.owner else "owner=0 ambiguous",
            "infrastructure_observed": r.owner != 0,
            "has_fort": r.has_fort,
            "has_lab": r.has_lab,
            "defense": r.defense,
            "gem_income": None,  # old fixed-offset byte fails native multi-province validation
            "unverified_gem_income_byte": r.gem_income,
            "known_site_income": site_yields[r.province_id],
            "x": layout[r.province_id].x,
            "y": layout[r.province_id].y,
            "neighbours": list(layout[r.province_id].neighbours),
            "terrain": r.terrain,
            "scales": dict(zip(trn_provinces.SCALE_AXES, r.scales)),
            "sites": list(r.sites),
            # decoded 2026-09-05 against the client (formats/province_stats): None when unreadable
            "population": province_stats.population_at(data, r.offset, span=demographic_spans[r.offset]),
            "unrest": province_stats.unrest_at(data, r.offset, span=demographic_spans[r.offset]),
        }
        for r in records
    ]
    # TERRAIN comes from the map the turn file names, when that map declares it -- the record's
    # own terrain word is not a field (documents/province-orders.md, 2026-09-05)
    from dominions.formats import map_file

    declared = map_file.terrain_for(data, trn_path.parent)
    for p in provinces:
        mask = declared.get(p["province_id"])
        p["terrain"] = mask if mask is not None else p["terrain"]
        p["terrain_name"] = map_file.terrain_name(mask) if mask is not None else None
    gods = {
        n: {**g, "paths_guess": trn_nation.guess_paths(g["title"])}
        for n, g in trn_nation.read_god_titles(data).items()
    }
    thrones = {
        pid: {"site_id": sid, "level": lvl, "name": name}
        for pid, (sid, lvl, name) in trn_provinces.thrones(records, gamedata_db).items()
    }
    nation_scores = {
        n: {
            "turn_index": row.turn_index,
            "provinces": row.provinces,
            "forts": row.forts,
            "income": row.income,
            "gem_income": row.gem_income,
            "research": row.research,
            "dominion": row.dominion,
            "army": row.army,
            "victory_points": row.victory_points,
        }
        for n, row in trn_scores.latest(trn_scores.read_score_rows(data)).items()
    }

    # The engine leaves the LOWEST-id province untagged: no record in the table (measured on
    # te_referee_20, where Ulm's capital is province 1; project_dominions_unit_array_corpses).
    # Any province id that neighbour lists cite but the table lacks is added: owned by us
    # only for the header-identified capital with our units present; elsewhere unknown.
    known = {p["province_id"] for p in provinces}
    cited = {n for p in provinces for n in p["neighbours"]} - known
    from dominions.formats import reconstruct_2h as _r2
    from dominions.formats.province_orders import nation_name

    own_name = nation_name(gamedata_db, nation_id)
    capital_id = capital_from_nation_record(data, own_name) if own_name else None
    marker = _r2.nation_name_marker(own_name) if own_name else None
    capital_held = marker is not None and not _r2.capital_lost(data, nation_id, marker)
    for pid in sorted(cited):
        # Header identity plus current ownership; mere unit presence is insufficient.
        capital = pid == capital_id and capital_held
        first = min((r.offset for r in records), default=len(data))
        provinces.append(
            {
                "province_id": pid,
                "name": "",
                "original_name": "",
                "owner": nation_id if capital else 0,
                "has_fort": capital,
                "has_lab": capital,
                "defense": 0,
                "gem_income": 0,
                "x": 0,
                "y": 0,
                "neighbours": sorted(p["province_id"] for p in provinces if pid in p["neighbours"]),
                # the map declares the capital's terrain too (plains by construction on factory maps)
                "terrain": declared.get(pid, 0),
                "scales": {},
                "sites": [],
                "untagged": True,
                "terrain_name": map_file.terrain_name(declared[pid]) if pid in declared else None,
                # the capital's fields sit in the nation header, before the first record
                "population": province_stats.population_at(data, 0, span=first)
                if capital
                else None,
                "unrest": province_stats.unrest_at(data, 0, span=first) if capital else None,
            }
        )
    # A revealed province whose exact name matches one current-era nation is a
    # labelled capital heuristic.  Keep it separate from native capital_id:
    # map renames and fog can make the name evidence wrong.
    from dominions.agent.fort_conquest_value import infer_capital_name

    known_nations = set(nation_scores) | {nation_id}
    known_nations.update(p["owner"] for p in provinces
                         if p.get("owner_observed") and p.get("owner") not in (None, 0))
    era = (game_settings or {}).get("era")
    for province in provinces:
        inference = infer_capital_name(
            province, gamedata_db, era=era, known_nation_ids=known_nations)
        if inference is not None:
            province["capital_inference"] = inference
    garrisons = {
        g.province: g.visible()
        for g in trn_garrisons.read_garrisons(
            data, valid, valid_provinces={p["province_id"] for p in provinces}
        )
        if g.seen
    }
    # A decoded two-line independent garrison is direct visibility evidence for
    # owner=0. It must not be inferred merely from the raw owner byte, which is
    # also what fogged former enemy provinces contain.
    for province in provinces:
        if province["province_id"] in garrisons and province["owner"] == 0:
            province["owner_observed"] = True
            province["owner_observation_basis"] = "native independent garrison"
    from dominions.formats import trn_events

    events = [
        {"province": e.province, "season": e.season, "year": e.year, "message": e.message}
        for e in trn_events.read_events(data)
    ]  # the turn's province messages (agent/beliefs/events.py)

    nation_state: dict = {}
    native_provenance = {
        "turn": turn,
        "sha256": hashlib.sha256(data).hexdigest(),
        "path": str(trn_path),
        "basis": "current player .trn",
    }
    try:
        st = trn_nation.read_nation_state(data, nation_id)
        nation_state = {
            "provinces": st.provinces,
            "dominion": st.dominion,
            "research": st.research,
            "gem_income": st.gem_income,
            "income": st.income,
            "gold": st.gold,
            "native_provenance": native_provenance,
        }
        try:
            from dominions.formats import province_orders as _po
            from dominions.formats import reconstruct_2h as _r2

            name = _po.nation_name(gamedata_db, nation_id)
            marker = _r2.nation_name_marker(name) if name else None
            c, t = _po.read_recruit_queue_depth(data, None, marker)
            nation_state["recruit_queue"] = {"commanders": c, "troops": t}
        except ValueError:
            pass  # no locatable queue: the lane treats depth as unknown
    except trn_nation.NotANationRecord:
        pass

    # The ascension threshold is game setup provenance.  It is not encoded in
    # the player .trn and must never be reconstructed from visible thrones.
    settings = dict(game_settings or {})
    nation_state["thrones_required"] = settings.get("thrones_required")

    from dominions.formats.trn_commanders import NoTreasury, read_treasury

    try:
        nation_state["item_treasury"] = {"turn": turn, "items": read_treasury(data, nation_id)}
    except NoTreasury as exc:
        nation_state["item_treasury"] = {"turn": turn, "items": None, "error": str(exc)}

    from dominions.formats.research_levels import read as read_research_levels

    try:
        nation_state["research_levels"] = read_research_levels(data, nation=nation_id)
    except ValueError as exc:
        nation_state["research_levels"] = None
        nation_state["research_levels_decode_error"] = str(exc)

    # Only our decoded school levels are observable here; enemy research stays unknown.
    from copy import deepcopy

    for unit in units:
        if unit.get('nation') == nation_id:
            unit['research_context'] = deepcopy(nation_state.get('research_levels'))

    from dominions.formats.gem_treasury import read as read_gem_treasury
    from dominions.formats.trn_commanders import NoTreasury

    try:
        nation_state["gem_stock_by_path"] = read_gem_treasury(data, nation_id)
    except (ValueError, NoTreasury) as exc:
        nation_state["gem_stock_by_path"] = None
        nation_state["gem_stock_decode_error"] = str(exc)

    # ACTIVE GLOBAL ENCHANTMENTS (formats/trn_globals): world state, not ours alone --
    # every nation's, because a global slot is contested and the same enchantment can
    # never be up twice.  An unreadable array leaves the key ABSENT on purpose: the
    # global selector treats a missing key as "we cannot see what is up" and refuses,
    # which is right, while an empty LIST means "we looked, nothing is up".
    from dominions.formats.trn_globals import NoGlobalArray
    from dominions.formats.trn_globals import active_globals as read_active_globals

    try:
        nation_state["active_globals"] = read_active_globals(data)
    except NoGlobalArray as exc:
        nation_state["active_globals_decode_error"] = str(exc)
    # How many globals the world allows at once is game-setup provenance (`--globals`),
    # not a turn-file field -- the same rule the ascension threshold above follows.
    nation_state["global_slots"] = settings.get("global_slots")

    from dominions.agent.temple_observations import read as read_temples

    temple_observations = read_temples(data, nation_id)
    for province in provinces:
        temple = temple_observations.get(province["province_id"])
        if temple is not None:
            province["has_temple"] = temple["has_temple"]
            province["temple_observation_turn"] = temple["turn"]
    nation_state["capital_id"] = capital_id
    nation_state["province_recruit_queues"] = province_queue_observations(
        data, provinces, nation_id
    )
    nation_state["fort_projects"] = fort_project_observations(data, hp, nation_id)

    from dominions.agent.mercenary_observations import observe as observe_mercenaries

    nation_state["mercenary_auction"] = observe_mercenaries(data, turn)
    if nation_state["mercenary_auction"]["status"] == "decoded":
        from dominions.agent.mercenary_observations import attach_rosters

        try:
            auction_commanders = trn_commanders.read_commanders(
                data, gamedata_db, records=all_records)
            nation_state["mercenary_auction"] = attach_rosters(
                nation_state["mercenary_auction"], auction_commanders,
                all_records, mount_types)
        except (ValueError, trn_commanders.NotATrnCommanderFile) as exc:
            nation_state["mercenary_auction"]["roster_error"] = str(exc)

    from dominions.formats import trn_battles

    battles = []
    for b in trn_battles.find_battles(data, hp):
        battles.append(
            {
                "province": b.province,
                "sides": b.sides,
                "composition": {n: b.composition(n) for n in b.sides},
                "commanders": [
                    {
                        "name": c.name,
                        "instance_id": c.instance_id,
                        "nation": c.nation,
                        "x": c.x,
                        "y": c.y,
                        "order": c.order,
                        "target": c.target,
                        "squads": [
                            {
                                "squad_id": s.squad_id,
                                "x": s.x,
                                "y": s.y,
                                "order": s.order,
                                "target": s.target,
                                "formation": s.formation,
                            }
                            for s in c.squads
                        ],
                    }
                    for c in b.commanders
                ],
                "casualties": trn_battles.casualties(b, all_records),
            }
        )
    map_name = map_file.map_name_in(data)
    map_path = map_file.find_map(map_name, trn_path.parent) if map_name else None
    borders = map_file.read_borders(map_path) if map_path else {}
    for province in provinces:
        province["border_types"] = borders.get(province["province_id"], {})
    from dominions.formats.message_battles import summaries
    from dominions.formats.message_intel import apply_scout_reports
    from dominions.formats.message_outcomes import battle_outcome, retreat_outcome, upkeep_outcome
    from dominions.formats.trn_messages import read_messages

    messages = []
    message_status = {"turn": turn, "decoded": False, "reason": "unknown native build"}
    if header.known_build:
        try:
            inbox = read_messages(data, nation_id)
            messages = inbox['messages']
            apply_scout_reports(provinces, messages, turn)
            battle_summaries = summaries(data, messages)
            for message in messages:
                if message['type_code'] == 4:
                    message['battle_outcome'] = battle_outcome(message, nation_id, turn)
                    message['battle_summary'] = battle_summaries[message['index']]
                elif message['type_code'] == 0:
                    message['upkeep_outcome'] = upkeep_outcome(message, turn)
                elif message['type_code'] == 10:
                    message['retreat_outcome'] = retreat_outcome(message, turn)
            message_status = {"turn": turn, "decoded": True, "count": len(messages),
                              "offset": inbox['offset'], "end": inbox['end'],
                              "basis": inbox['boundary_basis'],
                              "semantic_coverage": "raw headers and complete text; type-specific interpretation partial"}
        except ValueError as exc:
            message_status = {"turn": turn, "decoded": False, "reason": str(exc)}
    obs = Observation(
        turn=turn,
        nation_file=nation_file or trn_path.stem,
        units=units,
        nation_id=nation_id,
        battles=battles,
        provinces=provinces,
        garrisons=garrisons,
        garrison_provenance={pid: {
            'file_observation_turn': turn,
            'owner_at_read': next((p.get('owner') for p in provinces if p['province_id'] == pid), None),
            'report_owner': None, 'report_turn': None,
            'basis': 'two-line garrison record; owner and report age undecoded',
        } for pid in garrisons},
        events=events,
        sightings=sightings,
        nation_state=nation_state,
        messages=messages,
        message_status=message_status,
        thrones=thrones,
        nation_scores=nation_scores,
        gods=gods,
        game_settings=settings,
    )
    assert_fog_limited(obs)
    return obs
