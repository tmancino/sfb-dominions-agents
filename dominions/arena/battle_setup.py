"""Submitted versus reported battle setup; report data is post-action evidence."""

from dominions.formats import decode_2h as D
from dominions.formats import trn_battles as B
from dominions.formats.battle_spell_slots import read_slots


def extract(orders, post, hp, nation=60):
    records = D.unit_records(orders, hp)
    own = {r.instance_id for r in records if r.nation == nation}
    submitted = {}
    for c in D.find_commanders(orders, records):
        if c.instance_id not in own:
            continue
        words = read_slots(orders, c)
        submitted[c.instance_id] = dict(
            specific_spell_slot_words=words,
            specific_spell_slots={i: spell for i, spell in enumerate(words) if 0 < spell < 65535},
            instance_id=c.instance_id,
            x=c.placement[0],
            y=c.placement[1],
            order=D.BATTLE_ORDERS.get(c.order, f"code {c.order}"),
            target=D.TARGETS.get(c.target, f"code {c.target}"),
            squads=[
                dict(
                    squad_id=s.squad_id,
                    x=s.placement[0],
                    y=s.placement[1],
                    order=D.BATTLE_ORDERS.get(s.order, f"code {s.order}"),
                    target=D.TARGETS.get(s.target, f"code {s.target}"),
                    formation=D.FORMATIONS.get(s.formation, f"code {s.formation}"),
                )
                for s in c.squads
            ],
        )
    from dominions.arena.battle_diagnosis import diagnose
    from dominions.formats.trn_roster import current_records

    live_after = current_records(post, hp)
    battles = []
    for b in B.find_battles(post, hp):
        commanders = []
        comparisons = []
        for c in b.commanders:
            row = dict(
                instance_id=c.instance_id,
                nation=c.nation,
                name=c.name,
                x=c.x,
                y=c.y,
                order=c.order,
                target=c.target,
                squads=[
                    dict(
                        squad_id=s.squad_id,
                        x=s.x,
                        y=s.y,
                        order=s.order,
                        target=s.target,
                        formation=s.formation,
                    )
                    for s in c.squads
                ],
            )
            commanders.append(row)
            if c.nation != nation:
                continue
            before = submitted.get(c.instance_id)
            differences = []
            if before is not None:
                # This field comes from submitted own orders, never the replay.
                row['submitted_spell_intent'] = {
                    'specific_spell_slot_words': list(before['specific_spell_slot_words']),
                    'specific_spell_slots': dict(before['specific_spell_slots']),
                    'source': 'submitted_own_orders', 'execution_verified': False}
                for field in ("x", "y", "order", "target"):
                    if before[field] != row[field]:
                        differences.append(field)
                a = {s["squad_id"]: s for s in before["squads"]}
                z = {s["squad_id"]: s for s in row["squads"]}
                for sid in sorted(a.keys() | z.keys()):
                    if a.get(sid) != z.get(sid):
                        differences.append(f"squad:{sid}")
            comparisons.append(
                dict(
                    instance_id=c.instance_id,
                    submitted_found=before is not None,
                    matches=before is not None and not differences,
                    differences=differences,
                )
            )
        battles.append(
            dict(
                province=b.province,
                commanders=commanders,
                comparisons=comparisons,
                diagnosis=diagnose(b, live_after, nation),
            )
        )
    return dict(
        schema=1,
        submitted=list(submitted.values()),
        battles=battles,
        visibility="submitted own orders; reported setups are post-action evidence",
        limitations=[
            "positions are setup offsets, not round-by-round movement",
            "generic per-round orders and actual spell invocations are not decoded",
        ],
    )


def retain(folder, submitted, returned, hp, nation=60):
    """Archive exact player inputs/reports, including undecoded script bytes."""
    import json
    from pathlib import Path

    from dominions.arena.teacher_actions import archive_sources

    folder = Path(folder)
    if not Path(submitted).exists():
        # A host can advance without a submitted player file. Preserve the
        # returned report, but never substitute previous-turn orders.
        manifest = archive_sources(folder, {"returned_player_report": returned})
        setup = {"schema": 1, "submitted": [], "battles": [],
                 "status": "unavailable", "reason": "submitted orders file missing",
                 "missing_source": str(submitted), "source_manifest": manifest,
                 "visibility": "returned player report only",
                 "limitations": ["no setup comparison; empty battles does not mean no battles occurred"]}
        (folder / "battle_setup.json").write_text(json.dumps(setup, indent=2))
        return setup
    manifest = archive_sources(
        folder, {"submitted_orders": submitted, "returned_player_report": returned}
    )
    manifest["visibility"] = "own submitted orders and returned player report"

    # Decode the archived objects, so evidence and comparisons use identical bytes.
    def contents(role):
        return (folder / manifest["sources"][role]["object"]).read_bytes()

    setup = extract(contents("submitted_orders"), contents("returned_player_report"), hp, nation)
    setup["source_manifest"] = manifest
    (folder / "battle_setup.json").write_text(json.dumps(setup, indent=2))
    return setup
