"""Current-file quote for the native-verified bare MA Ulm Smith research-item recipes."""
import hashlib
from pathlib import Path

from dominions.formats import decode_2h as D
from dominions.formats import gem_treasury, research_levels, stored_magic_paths, trn_commanders
from dominions.formats.trn_provinces import read_provinces


def research_item(orders, turn_file, db, *, nation, commander_id, item_id):
    """Validate current eligibility and return an exact snapshot-bound three-gem quote.

    Narrow measured recipe: no equipment modifiers, no booster assumptions. Other
    nations/items require their own verified costs. Does not reserve or spend gems.
    """
    rules = {322: ("A", "air", 3), 399: ("F", "fire", 7)}
    if item_id not in rules:
        raise ValueError("unsupported research item")
    path, gem, level = rules[item_id]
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
    if paths[path] < 1:
        raise ValueError('research item requires observed magic path access')
    sites = [p for p in read_provinces(turn_file) if p.province_id == units[0].province]
    if len(sites) != 1 or sites[0].owner != nation or not sites[0].has_lab:
        raise ValueError('current owned laboratory required')
    levels = research_levels.read(turn_file, nation=nation)
    if levels['levels'].get(3, levels['levels'].get('3', 0)) < level:
        raise ValueError(f'Construction {level} required')
    if gem_treasury.read(orders, nation)[gem] < 3:
        raise ValueError('three current path-specific gems required')
    return {'item_id': item_id, 'costs_by_path': {gem: 3},
            'snapshot_sha256': hashlib.sha256(orders).hexdigest()}


def owl_quill(orders, turn_file, db, *, nation, commander_id):
    return research_item(orders, turn_file, db, nation=nation,
                         commander_id=commander_id, item_id=322)
