"""Lossless content-addressed JSON snapshots backed by one SQLite object store."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import zlib
from pathlib import Path
from typing import Any

_CODEC = "te.snapshot.sqlite.v1"
_LEGACY_CODEC = "te.snapshot.v1"
_MARKER = "__snapshot_store__"
_HASH = re.compile(r"^[0-9a-f]{64}$")


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TypeError(f"snapshot value is not strict JSON: {exc}") from exc


def _object_db(path: Path) -> Path:
    return path.parent.parent / "snapshot_objects.sqlite3"


def _open_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS snapshot_objects (
            hash TEXT PRIMARY KEY,
            encoding TEXT NOT NULL,
            payload BLOB NOT NULL
        );
    """)
    try:
        db.execute("BEGIN IMMEDIATE")
        versions = db.execute("SELECT version FROM schema_version").fetchall()
        if not versions:
            db.execute("INSERT INTO schema_version(version) VALUES (1)")
        elif versions != [(1,)]:
            raise ValueError("unsupported snapshot database schema")
        db.commit()
        return db
    except Exception:
        db.close()
        raise


def _node(value: Any, db: sqlite3.Connection, minimum: int) -> Any:
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("snapshot object keys must be strings")
        node = {"type": "dict", "items": [[key, _node(item, db, minimum)]
                                                 for key, item in value.items()]}
    elif isinstance(value, list):
        node = {"type": "list", "items": [_node(item, db, minimum) for item in value]}
    elif value is None or isinstance(value, (str, int, float, bool)):
        node = value
    else:
        raise TypeError(f"unsupported snapshot value: {type(value).__name__}")
    encoded = _canonical(node)
    if len(encoded) < minimum:
        return node
    digest = hashlib.sha256(encoded).hexdigest()
    payload = zlib.compress(encoded, level=1)
    db.execute("INSERT OR IGNORE INTO snapshot_objects(hash, encoding, payload) VALUES (?, ?, ?)",
               (digest, "zlib1", payload))
    return {"type": "ref", "sha256": digest}


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_snapshot(path: str | Path, value: Any, min_bytes: int = 256) -> Any:
    """Write *value* and return it; large subtrees are interned transactionally."""
    if type(min_bytes) is not int or min_bytes < 0:
        raise ValueError("min_bytes must be a nonnegative integer")
    path = Path(path)
    db = _open_db(_object_db(path))
    try:
        db.execute("BEGIN IMMEDIATE")
        root = _node(value, db, min_bytes)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    _atomic_write(path, _canonical({_MARKER: 1, "codec": _CODEC, "root": root}))
    return value


def _legacy_object_bytes(objects: Path, digest: Any) -> bytes:
    if not isinstance(digest, str) or not _HASH.fullmatch(digest):
        raise ValueError("invalid snapshot object reference")
    root = objects.resolve()
    target = (objects / digest).resolve()
    if target.parent != root:
        raise ValueError("snapshot object reference escapes object store")
    if not target.exists():
        raise FileNotFoundError(f"missing snapshot object: {digest}")
    if not target.is_file():
        raise ValueError(f"snapshot object is not a file: {digest}")
    data = target.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"corrupt snapshot object: {digest}")
    return data


def _sqlite_object_bytes(db: sqlite3.Connection, digest: Any) -> bytes:
    if not isinstance(digest, str) or not _HASH.fullmatch(digest):
        raise ValueError("invalid snapshot object reference")
    row = db.execute("SELECT encoding, payload FROM snapshot_objects WHERE hash = ?", (digest,)).fetchone()
    if row is None:
        raise FileNotFoundError(f"missing snapshot object: {digest}")
    encoding, payload = row
    if encoding != "zlib1":
        raise ValueError(f"unknown snapshot object encoding: {encoding!r}")
    try:
        data = zlib.decompress(bytes(payload))
    except zlib.error as exc:
        raise ValueError(f"corrupt snapshot object (invalid compression): {digest}") from exc
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"corrupt snapshot object: {digest}")
    return data


def _decode(node: Any, objects: Path | None, db: sqlite3.Connection | None,
            active: set[str]) -> Any:
    if node is None or isinstance(node, (str, int, float, bool)):
        return node
    if not isinstance(node, dict) or not isinstance(node.get("type"), str):
        raise ValueError("invalid snapshot node")
    kind = node["type"]
    if kind == "ref":
        digest = node.get("sha256")
        if digest in active:
            raise ValueError("cyclic snapshot object reference")
        data = (_sqlite_object_bytes(db, digest) if db is not None
                else _legacy_object_bytes(objects, digest))
        try:
            child = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid snapshot object JSON: {digest}") from exc
        return _decode(child, objects, db, active | {digest})
    if kind == "list":
        items = node.get("items")
        if set(node) != {"type", "items"} or not isinstance(items, list):
            raise ValueError("invalid list snapshot node")
        return [_decode(item, objects, db, active) for item in items]
    if kind == "dict":
        items = node.get("items")
        if set(node) != {"type", "items"} or not isinstance(items, list):
            raise ValueError("invalid dict snapshot node")
        result = {}
        for item in items:
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
                raise ValueError("invalid dict snapshot entry")
            if item[0] in result:
                raise ValueError("duplicate dict snapshot key")
            result[item[0]] = _decode(item[1], objects, db, active)
        return result
    raise ValueError(f"unknown snapshot node type: {kind!r}")


def _validate_refs(node: Any) -> None:
    """Reject malformed references before opening a possibly missing backend."""
    if isinstance(node, dict):
        if node.get("type") == "ref":
            if not isinstance(node.get("sha256"), str) or not _HASH.fullmatch(node["sha256"]):
                raise ValueError("invalid snapshot object reference")
            return
        for value in node.values():
            _validate_refs(value)
    elif isinstance(node, list):
        for value in node:
            _validate_refs(value)


def read_snapshot(path: str | Path) -> Any:
    """Read a new SQLite envelope, a legacy file-backed envelope, or raw JSON."""
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or _MARKER not in document:
        return document
    if document.get(_MARKER) != 1 or set(document) != {_MARKER, "codec", "root"}:
        raise ValueError("invalid snapshot envelope")
    codec = document.get("codec")
    if codec == _CODEC:
        _validate_refs(document["root"])
        try:
            db = sqlite3.connect(_object_db(path).resolve().as_uri() + "?mode=ro", uri=True)
        except sqlite3.OperationalError as exc:
            raise FileNotFoundError(f"missing snapshot object store: {_object_db(path)}") from exc
        try:
            if db.execute("SELECT version FROM schema_version").fetchall() != [(1,)]:
                raise ValueError("unsupported snapshot database schema")
            return _decode(document["root"], None, db, set())
        finally:
            db.close()
    if codec == _LEGACY_CODEC:
        return _decode(document["root"], path.parent.parent / "snapshot_objects", None, set())
    raise ValueError("unknown snapshot codec")
