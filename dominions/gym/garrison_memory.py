"""Persist player-observed independent populations across worker restarts."""
import json
import os
from pathlib import Path


def update(path, *, game_id, nation, turn, observations, source_sha256):
    """Return memory at this turn; never import future or another game's sightings.

    Observations come only from the player's independent-owner filter. This
    stores provenance, not an authorization to recruit or current enemy intel.
    """
    path = Path(path)
    identity = {'game_id': str(game_id), 'nation': nation}
    saved = json.loads(path.read_text()) if path.exists() else {}
    if saved and saved.get('schema') != 1:
        raise ValueError('unsupported garrison memory schema')
    events = saved.get('events', []) if saved.get('identity') == identity else []
    visible = [e for e in events if e['turn'] < turn
               or (e['turn'] == turn and e['source_sha256'] == source_sha256)]
    latest = {}
    for event in sorted(visible, key=lambda e: e['turn']):
        latest[event['province']] = event['line']
    changed = False
    for province, line in observations.items():
        line = {str(t): n for t, n in line.items()}
        if latest.get(province) != line:
            visible.append({'turn': turn, 'province': province, 'line': line,
                            'source_sha256': source_sha256, 'observed_owner': 0})
            latest[province] = line
            changed = True
    # Replaying an earlier turn produces a new history branch, not a future
    # knowledge cache. Save the truncated branch when the source turn retreats.
    if changed or saved.get('identity') != identity or len(visible) != len(events):
        payload = {'schema': 1, 'identity': identity, 'events': visible}
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_text(json.dumps(payload, sort_keys=True))
        os.replace(temporary, path)
    types, lines = {}, {}
    for event in sorted(visible, key=lambda e: e['turn']):
        province = event['province']
        line = {int(t): n for t, n in event['line'].items()}
        types.setdefault(province, set()).update(line)
        lines[province] = line
    return types, lines
