"""Read serialized commander decisions using the same layout as harness writers.

This reads submitted intent, not execution. It cannot cause the engine AI to
serialize its decisions; callers must supply a captured orders file.
"""

import hashlib
import struct
from dataclasses import asdict

from dominions.formats import decode_2h as d
from dominions.formats.battle_spell_slots import read_slots


def commander_order(data, commander):
    move = d.read_move_order(data, commander)
    spell_words = read_slots(data, commander)
    raw = struct.unpack_from("<H", data, commander.offset + d.MOVE_DEST)[0]
    if move.order in d.MOVE_ORDERS_WITH_DESTINATION:
        kind = "province"
    elif move.order in d.MOVE_ORDERS_WITH_SPELL_ARG:
        kind = "spell_id"
    elif move.order in d.MOVE_ORDERS_WITH_ITEM_ARG:
        kind = "item_id"
    elif move.order in d.ORDER_ARGUMENT_VALUES:
        kind = "order_parameter"
    else:
        kind = None
    return {
        "commander_iid": commander.instance_id,
        "map_order": {
            "code": move.order,
            "name": d.MOVE_ORDERS.get(move.order),
            "argument_kind": kind,
            "argument": raw if kind else None,
            "raw_argument": raw,
        },
        "battle": {
            "specific_spell_slot_words": spell_words,
            "specific_spell_slots": {i: spell for i, spell in enumerate(spell_words) if 0 < spell < 65535},
            "placement": list(commander.placement),
            "order": commander.order,
            "target": commander.target,
            "squads": [asdict(s) for s in commander.squads],
        },
        "execution_verified": False,
    }


def snapshot(data, hp_by_type, *, nation):
    records = d.unit_records(data, hp_by_type)
    own = {r.instance_id: r for r in records if r.nation == nation}
    commanders = [c for c in d.find_commanders(data, records) if c.instance_id in own]
    rows = []
    for c in commanders:
        row = commander_order(data, c)
        row["province"] = own[c.instance_id].province
        for squad in row["battle"]["squads"]:
            squad["members"] = sorted(
                r.instance_id for r in own.values() if r.squad_id == squad["squad_id"]
            )
        rows.append(row)
    return {
        "schema": 1,
        "sha256": hashlib.sha256(data).hexdigest(),
        "nation": nation,
        "commanders": rows,
        "economy": economy_orders(data, hp_by_type, nation=nation),
        "coverage": "commander orders, general battle setup and requested specific-spell slots, province queues/PD, research and gold messages",
        "not_decoded": ["generic per-round orders and actual casting", "equipment", "other nation-level orders"],
        "training_ready": False,
    }


def recruit_queue(data, province_id):
    """Read the writer's variable-length unit-ID and quoted-cost arrays in order."""
    from dominions.formats import province_orders as p

    anchor = p._locate_recruit_queue(data, province_id)
    commanders, troops = p.read_recruit_queue_depth(data, province_id)
    start = p._recruit_ids_start(data, anchor)
    count = commanders + troops
    if start + count * 4 > len(data):
        raise ValueError("recruit queue extends beyond file")
    ids = struct.unpack_from(f"<{count}H", data, start)
    costs = struct.unpack_from(f"<{count}H", data, start + count * 2)
    return [
        {"unit_id": iid, "commander": i < commanders, "quoted_gold": costs[i]}
        for i, iid in enumerate(ids)
    ]


def economy_orders(data, hp_by_type, *, nation):
    from dominions.formats import nation_orders as n
    from dominions.formats import province_orders as p

    provinces = []
    for pid, record in sorted(p.order_province_records(data).items()):
        if record.owner != nation:
            continue
        row = {"province_id": pid, "defense_level": record.defense}
        try:
            row["recruit_queue"] = recruit_queue(data, pid)
        except (p.RecruitQueueNotFound, ValueError, struct.error) as exc:
            row["recruit_queue"] = None
            row["decode_error"] = str(exc)
        provinces.append(row)
    result = {
        "provinces": provinces,
        "defense_semantics": "stored target; compare baseline to identify purchases",
    }
    try:
        offset = n.research_queue_offset(data, set(hp_by_type), nation)
        result["research_priorities"] = n.read_queue_at(data, offset)[1]
    except (ValueError, struct.error) as exc:
        result["research_priorities"] = None
        result["research_decode_error"] = str(exc)
    try:
        result["gold_messages"] = [asdict(x) for x in n.read_gold_messages(data)]
    except n.NoGoldListFound as exc:
        result["gold_messages"] = None
        result["gold_decode_error"] = str(exc)
    return result
