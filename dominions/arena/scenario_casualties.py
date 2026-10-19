"""Reproduce casualty bounds from hash-verified native archives, offline only."""
import hashlib
import json
import sqlite3
from pathlib import Path

from dominions.agent.perception import perceive
from dominions.arena.battle_labels import (
    extract,
    persistent_death_candidates,
    reconcile_persistent_casualties,
)
from dominions.arena.combat_loss_targets import build
from dominions.arena.combat_pairs import attack_deployment, verified_object
from dominions.formats import decode_2h, trn_battles


def battle_and_retreat_targets(battle, deployment, events, retreats, live_after, *, start_line):
    """Separate combat scope from own-party retreat candidates; never relabel absence."""
    scoped = [e for e in events if e.get("start_line") == start_line]
    labels = reconcile_persistent_casualties(battle, scoped, live_after, start_line=start_line)
    combat = build(deployment, labels)
    after = reconcile_persistent_casualties(battle, scoped + retreats, live_after)
    total = build(deployment, after)
    # Preserve the established expedition-loss meaning for existing consumers.
    total["combat_only"] = combat
    total["including_retreat"] = {
        **build(deployment, after),
        "scope": "selected battle plus uniquely matched submitted-party retreat deaths; candidate identities",
        "retreat_evidence": retreats,
        "promotion_allowed": False,
    }
    return total


def reproduce(capture, db):
    capture, db = Path(capture), Path(db)
    manifests = [capture / name for name in ('arena.json', 'multi-arena.json')
                 if (capture / name).is_file()]
    if len(manifests) != 1:
        raise ValueError('requires exactly one arena manifest')
    multi = manifests[0].name == 'multi-arena.json'
    arena = json.loads(manifests[0].read_text())
    if multi and (not arena.get('host_completed') or not arena.get('source_unchanged')):
        raise ValueError('requires completed isolated host')
    prepath, pre = verified_object(capture, arena['pre'], 'pre/mid_ulm.trn')
    _, post = verified_object(capture, arena['post'], 'post/mid_ulm.trn')
    _, orders = verified_object(capture, arena['post'], 'submitted/mid_ulm.2h')
    _, master = verified_object(capture, arena['post'], 'post/ftherlnd')
    debug_key = 'post/teacher_engine_debug.txt' if multi else 'debug'
    _, debug = verified_object(capture, arena['post'], debug_key)
    a, b, c, m = map(decode_2h.read_header, (pre, post, orders, master))
    if (a.game_id is None or not a.game_id == b.game_id == c.game_id == m.game_id
            or b.turn != a.turn + 1 or c.turn != a.turn or m.turn != b.turn):
        raise ValueError('casualty archive game or turn mismatch')
    hp = decode_2h.hp_by_type_from_db(db)
    battles = trn_battles.find_battles(post, hp)
    targets = [b for b in battles if b.province == arena['target']]
    if len(targets) != 1:
        raise ValueError('requires exactly one target battle')
    with sqlite3.connect(f'{db.resolve().as_uri()}?mode=ro', uri=True) as con:
        names = {int(uid): name for uid, name in con.execute('SELECT id,name FROM BaseU')}
    events = persistent_death_candidates(debug.decode(), battles, names)
    obs = perceive(prepath, db, 60, 'mid_ulm')
    deployment = attack_deployment(orders, db, obs, arena['target'])
    if not deployment:
        raise ValueError('submitted deployment unavailable')
    from dominions.arena.retreat_losses import deployed_candidates

    retreats = deployed_candidates(debug.decode(), battles, names, deployment)
    winners = [w for w in extract(debug.decode()) if w["province"] == arena["target"]]
    if len(winners) != 1:
        raise ValueError('requires exactly one target winner for casualty scope')
    result = battle_and_retreat_targets(
        targets[0], deployment, events, retreats, decode_2h.unit_records(master, hp),
        start_line=winners[0]["start_line"],
    )
    result['sources'] = {key: hashlib.sha256(data).hexdigest() for key, data in
                         [('pre', pre), ('post', post), ('orders', orders), ('master', master),
                          ('debug', debug), ('gamedata', db.read_bytes())]}
    result['basis'] = 'Recomputed persistent casualty labels from native archives; not independent validation of the parser.'
    return result
