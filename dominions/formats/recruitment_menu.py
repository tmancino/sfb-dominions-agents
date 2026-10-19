"""Complete native troop menus scoped to an exact player turn snapshot.

Evidence is supplied alongside a game, never inferred from a garrison family.
A later snapshot requires renewed evidence; absence retains existing inference.
"""
import hashlib
import json
from pathlib import Path


def load(game_dir, nation_file):
    root = Path(game_dir)
    path = root / 'verified_troop_menus.json'
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    trn = (root / f'{nation_file}.trn').read_bytes()
    if data['player_snapshot_sha256'] != hashlib.sha256(trn).hexdigest():
        return {}
    if data['nation_file'] != nation_file:
        return {}
    result = {}
    for row in data['provinces']:
        if row.get('complete') is not True or not row.get('evidence_sha256'):
            raise ValueError('native troop menu requires complete capture and evidence hash')
        pid, troops = row['province_id'], row['troops']
        if type(pid) is not int or pid <= 0 or pid in result:
            raise ValueError('invalid or duplicate menu province')
        if not isinstance(troops, list) or any(type(t) is not int or t <= 0 for t in troops):
            raise ValueError('invalid menu troop IDs')
        result[pid] = frozenset(troops)
    return result
