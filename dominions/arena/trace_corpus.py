"""Reproducible offline trace extraction from sealed native arena captures."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from dominions.arena.battle_trace import parse
from dominions.arena.combat_pairs import verified_object
from dominions.formats.decode_2h import NotA2hFile, read_header


def build(captures, output, *, observation_key=None):
    """Create a new corpus; retain failures and never silently overwrite a run.

    Trace hashes deduplicate exact captures, not independently sampled battles.
    Native game IDs are provenance hints, not guaranteed globally unique splits.
    Raw traces remain in their verified source archives, which must be retained.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, errors, duplicates = [], [], []
    seen = set()
    totals = Counter()
    for entry in captures:
        name = entry.get('capture') if isinstance(entry, dict) else entry
        capture = Path(name)
        try:
            manifest = json.loads((capture / 'multi-arena.json').read_text())
            if manifest.get('host_completed') is not True or manifest.get('source_unchanged') is not True:
                raise ValueError('host/source validation unavailable')
            target = manifest['target']
            if type(target) is not int or target <= 0:
                raise ValueError('positive province target required')
            source, raw = verified_object(capture, manifest['post'], 'post/teacher_engine_debug.txt')
            digest = hashlib.sha256(raw).hexdigest()
            key = (digest, target)
            selected_key = entry.get('observation_key', observation_key) if isinstance(entry, dict) else observation_key
            candidates = [k for k in manifest['pre']['sources']
                          if k.startswith('pre/') and k.endswith('.trn')]
            if selected_key is None:
                if len(candidates) != 1:
                    raise ValueError('explicit observation_key required for multiple or absent player observations')
                selected_key = candidates[0]
            if selected_key not in candidates:
                raise ValueError('observation_key must name an archived pre-turn player observation')
            _, before = verified_object(capture, manifest['pre'], selected_key)
            header = read_header(before)
            if header.game_id is None:
                raise ValueError('assigned source game required')
            if key in seen:
                duplicates.append(str(capture))
                continue
            parsed = parse(raw, target)
            filename = f'{digest}-p{target}.json.gz'
            payload = json.dumps(parsed, sort_keys=True).encode()
            (output / filename).write_bytes(gzip.compress(payload, mtime=0))
            counts = Counter(e['kind'] for e in parsed['events'])
            rows.append({'capture': str(capture.resolve()), 'source': str(source),
                         'source_sha256': digest, 'target': target, 'events': filename,
                         'game_id': header.game_id, 'input_turn': header.turn,
                         'pre_observation_key': selected_key,
                         'pre_observation_sha256': hashlib.sha256(before).hexdigest(),
                         'counts': dict(counts), 'unparsed_lines': parsed['unparsed_lines'],
                         'winner': parsed['battle']['winner_nation']})
            seen.add(key)
            totals.update(counts)
        except (ValueError, OSError, KeyError, TypeError, NotA2hFile) as exc:
            errors.append({'capture': str(capture), 'reason': f'{type(exc).__name__}: {exc}'})
    result = {'captures': len(rows), 'duplicates': duplicates, 'errors': errors,
              'event_counts': dict(totals), 'rows': rows, 'training_ready': False,
              'scope': 'Offline teacher traces only. Exact-source deduplication is not scenario independence; full fidelity, identity joins and source-family splits remain separate requirements.'}
    (output / 'index.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures', type=Path, help='JSON array of paths or objects with capture and observation_key')
    parser.add_argument('output', type=Path, help='New output directory')
    parser.add_argument('--observation-key', help='Default archived pre-turn .trn key; per-capture selections override')
    args = parser.parse_args()
    result = build(json.loads(args.captures.read_text()), args.output, observation_key=args.observation_key)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))
    raise SystemExit(bool(result['errors']))
