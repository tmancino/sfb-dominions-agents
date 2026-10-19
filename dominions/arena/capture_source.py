"""Retain teacher-only native bytes so capture labels can be reconstructed."""

import gzip
import hashlib
import json
from pathlib import Path

from dominions.formats.decode_2h import read_header


def retain_master(game_dir, output_dir, turn, *, host_debug=False):
    data = (Path(game_dir) / 'ftherlnd').read_bytes()
    header = read_header(data)
    if header.turn != turn:
        raise ValueError('capture source native turn disagrees with snapshot turn')
    target = Path(output_dir) / f'turn_{turn:05d}'
    target.mkdir(parents=True, exist_ok=False)
    compressed = gzip.compress(data, mtime=0)
    (target / 'ftherlnd.gz').write_bytes(compressed)
    manifest = dict(schema=1, turn=turn, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                    compressed_sha256=hashlib.sha256(compressed).hexdigest(),
                    scope='teacher-only master source; never a player observation',
                    source=str(Path(game_dir) / 'ftherlnd'))
    if host_debug:
        debug = (Path(game_dir) / 'teacher_engine_debug.txt').read_bytes()
        packed = gzip.compress(debug, mtime=0)
        (target / 'teacher_engine_debug.txt.gz').write_bytes(packed)
        manifest['host_debug'] = dict(
            sha256=hashlib.sha256(debug).hexdigest(), bytes=len(debug),
            compressed_sha256=hashlib.sha256(packed).hexdigest(),
            turn_association='caller observed completed host',
            scope='teacher-only; event identities and outcomes require separate verification')
    (target / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def read_master(source_dir):
    """Return verified native bytes; never trust a path or manifest alone."""
    source_dir = Path(source_dir)
    manifest = json.loads((source_dir / 'manifest.json').read_text())
    if manifest.get('schema') != 1 or type(manifest.get('turn')) is not int:
        raise ValueError('unsupported capture source manifest')
    compressed = (source_dir / 'ftherlnd.gz').read_bytes()
    if hashlib.sha256(compressed).hexdigest() != manifest.get('compressed_sha256'):
        raise ValueError('compressed capture source hash mismatch')
    data = gzip.decompress(compressed)
    if len(data) != manifest.get('bytes') or hashlib.sha256(data).hexdigest() != manifest.get('sha256'):
        raise ValueError('native capture source integrity mismatch')
    if read_header(data).turn != manifest['turn']:
        raise ValueError('capture source native turn disagrees with manifest')
    return data


def read_debug(source_dir):
    """Read an optional verified host log; initial captures do not imply a host."""
    source_dir = Path(source_dir)
    read_master(source_dir)
    manifest = json.loads((source_dir / 'manifest.json').read_text())
    evidence = manifest.get('host_debug')
    if evidence is None:
        return None
    packed = (source_dir / 'teacher_engine_debug.txt.gz').read_bytes()
    if hashlib.sha256(packed).hexdigest() != evidence['compressed_sha256']:
        raise ValueError('compressed debug source hash mismatch')
    data = gzip.decompress(packed)
    if len(data) != evidence['bytes'] or hashlib.sha256(data).hexdigest() != evidence['sha256']:
        raise ValueError('debug source integrity mismatch')
    return data
