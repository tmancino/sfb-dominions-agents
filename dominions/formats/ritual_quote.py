"""Current-file quote for the native-verified bare MA Ulm Smith/Clockwork Horrors recipe."""
import hashlib
import sqlite3
from pathlib import Path

from dominions.formats import decode_2h as D
from dominions.formats import gem_treasury, research_levels, stored_magic_paths, trn_commanders
from dominions.formats.carried_resources import RESOURCE_OFFSETS
from dominions.formats.trn_provinces import read_provinces


def clockwork_horrors(orders, turn_file, db, *, nation, commander_id):
    """Validate current eligibility and return an exact snapshot-bound nine-Earth quote.

    Narrow measured recipe: no equipment modifiers, no booster assumptions. Other
    nations/items require their own verified costs. Does not reserve or spend gems.
    """
    a, b = D.read_header(orders), D.read_header(turn_file)
    if (a.game_id, a.turn) != (b.game_id, b.turn) or nation != 60:
        raise ValueError('recipe requires matching current Ulm game and turn')
    records = D.unit_records(orders, D.hp_by_type_from_db(Path(db)))
    units = [u for u in records if u.instance_id == commander_id]
    if len(units) != 1 or units[0].nation != nation or units[0].type_id != 325 or units[0].current_hp <= 0:
        raise ValueError('recipe requires one living owned Master Smith')
    commanders = [c for c in trn_commanders.read_commanders(orders, db, records=records)
                  if c.instance_id == commander_id and c.detail_offset is not None]
    if len(commanders) != 1 or commanders[0].items:
        raise ValueError('recipe requires uniquely observed bare commander equipment')
    native = [c for c in trn_commanders.read_commanders(turn_file, db)
              if c.instance_id == commander_id and c.detail_offset is not None]
    if len(native) != 1:
        raise ValueError("current native caster paths unavailable")
    paths = stored_magic_paths.read(turn_file, native[0].detail_offset, commander_id)
    if paths['E'] < 2:
        raise ValueError('Clockwork Horrors requires observed Earth 2')
    sites = [p for p in read_provinces(turn_file) if p.province_id == units[0].province]
    from dominions.formats.message_intel import apply_scout_reports, held_laboratory
    from dominions.formats.trn_messages import read_messages

    provinces = [dict(province_id=p.province_id, owner=p.owner,
                      has_lab=p.has_lab, has_fort=p.has_fort) for p in sites]
    if provinces and provinces[0]['owner'] != nation:
        inbox = read_messages(turn_file, nation)
        apply_scout_reports(provinces, inbox['messages'], b.turn)
    if len(provinces) != 1 or not held_laboratory(provinces[0], nation, b.turn):
        raise ValueError('current controlled laboratory required')
    levels = research_levels.read(turn_file, nation=nation)
    if levels['levels'].get(3, levels['levels'].get('3', 0)) < 4:
        raise ValueError('Construction 4 required')
    if gem_treasury.read(orders, nation)['earth'] < 9:
        raise ValueError('nine current Earth gems required')
    return {'spell_id': 1088, 'gem_cost': 9,
            'snapshot_sha256': hashlib.sha256(orders).hexdigest()}


def spell_quote(orders, turn_file, db, *, nation, commander_id, spell_id):
    """Quote a current ritual using native innate paths and current equipped items.

    This generic adapter covers database-defined path, research, laboratory,
    and gem requirements. Treasury equipment can change before casting;
    use its current orders state. Forged outputs are never assumed available.
    """
    a, b = D.read_header(orders), D.read_header(turn_file)
    if (a.game_id, a.turn) != (b.game_id, b.turn):
        raise ValueError('ritual files have different game or turn')
    records = D.unit_records(orders, D.hp_by_type_from_db(Path(db)))
    units = [u for u in records if u.instance_id == commander_id]
    if len(units) != 1 or units[0].nation != nation or units[0].current_hp <= 0:
        raise ValueError('requires one living owned ritual caster')
    commanders = [c for c in trn_commanders.read_commanders(orders, db, records=records)
                  if c.instance_id == commander_id and c.detail_offset is not None]
    native = [c for c in trn_commanders.read_commanders(turn_file, db)
              if c.instance_id == commander_id and c.detail_offset is not None]
    if len(commanders) != 1 or len(native) != 1:
        raise ValueError('requires one current ritual caster with native path evidence')
    paths = stored_magic_paths.read(turn_file, native[0].detail_offset, commander_id)
    from dominions.agent.booster_pipeline import effective_magic_paths

    effective = effective_magic_paths(
        db, {'known': True, 'turn': b.turn, 'items_by_slot': commanders[0].items}, paths)
    if effective is None:
        raise ValueError('current worn-item path evidence unavailable')
    paths = effective['paths']
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        spell = conn.execute('SELECT * FROM spells WHERE id=?', (str(spell_id),)).fetchone()
    if spell is None:
        raise ValueError('unknown ritual spell')
    try:
        with sqlite3.connect(db) as conn:
            ritual = conn.execute(
                'SELECT e.ritual FROM spells s JOIN effects_spells e '
                'ON e.record_id=s.effect_record_id WHERE s.id=?', (str(spell_id),)
            ).fetchall()
    except sqlite3.OperationalError as exc:
        raise ValueError('ritual effect metadata unavailable') from exc
    if len(ritual) != 1 or int(ritual[0][0] or 0) != 1:
        raise ValueError('spell is not a uniquely identified ritual')
    required = {}
    names = tuple('FAWESDNGBH')
    for slot in (1, 2):
        index, level = int(spell[f'path{slot}']), int(spell[f'pathlevel{slot}'] or 0)
        if level:
            required[names[index]] = max(level, required.get(names[index], 0))
    if any(paths.get(path, 0) < level for path, level in required.items()):
        raise ValueError('caster lacks native ritual paths')
    levels = research_levels.read(turn_file, nation=nation)['levels']
    if levels.get(int(spell['school']), levels.get(str(spell['school']), 0)) < int(spell['researchlevel']):
        raise ValueError('required research level unavailable')
    sites = [p for p in read_provinces(turn_file) if p.province_id == units[0].province]
    if len(sites) != 1 or sites[0].owner != nation or not sites[0].has_lab:
        raise ValueError('current controlled laboratory required')
    cost = int(spell['gemcost'])
    if cost <= 0 or cost > 255:
        raise ValueError('unsupported ritual cost')
    path = list(RESOURCE_OFFSETS)[int(spell['path1'])]
    if gem_treasury.read(orders, nation)[path] < cost:
        raise ValueError('insufficient ritual resources')
    return {'spell_id': int(spell_id), 'gem_cost': cost,
            'snapshot_sha256': hashlib.sha256(orders).hexdigest(),
            'gem_path': path, 'required_paths': required}
