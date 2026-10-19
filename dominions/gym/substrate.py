#!/usr/bin/env python3
"""Provenance for a self-play starting position ("substrate").

Plain-English intent: a generated dataset is only worth trusting if you can say
EXACTLY which starting save and which engine binary produced it. This file computes
two small, stable facts and writes them next to a dataset:

- `substrate_hash(dir)` -- a content hash over every file in a substrate directory
  (the `mid_<nation>.trn/.2h/ftherlnd/...` set `DominionsGymEnv` copies on `reset()`),
  so two copies of the same starting state hash identically regardless of when or
  where they were copied.
- `manifest(dir, engine_binary)` -- that hash, plus the engine binary's own SHA-256
  (so a dataset is tied to the exact engine that hosted it) and a created-at
  timestamp, ready to write as a small JSON file alongside a generated dataset.

This is deliberately small: `documents/architecture-review.md` finding #4 asks for a
substrate hash + engine SHA + created-at now, and calls a full `dvc add` of every
substrate a follow-up, not part of this change.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path


def substrate_hash(directory: Path) -> str:
    """A stable SHA-256 over every file in `directory`: each file's path (relative to
    `directory`, POSIX-separated) and bytes are hashed in sorted-path order, so the
    result depends only on the substrate's actual content -- never on copy order,
    mtimes, or which OS made the copy."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"substrate directory not found: {directory}")
    digest = hashlib.sha256()
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"substrate directory has no files to hash: {directory}")
    for path in files:
        rel = path.relative_to(directory).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def engine_binary_sha256(binary_path: Path | None) -> str | None:
    """SHA-256 of the engine binary a run hosted with, or `None` -- not an error --
    when no binary path is known (a fake/test engine) or the file is not on disk
    (e.g. this process only has the package install, not the deploy box's binaries).
    A dataset without this field is honest about not knowing its engine's identity,
    rather than guessing."""
    if binary_path is None:
        return None
    binary_path = Path(binary_path)
    if not binary_path.exists():
        return None
    return hashlib.sha256(binary_path.read_bytes()).hexdigest()


def manifest(directory: Path, engine_binary: Path | None = None) -> dict:
    """The provenance record for one substrate + engine pairing: substrate content
    hash, engine binary SHA-256 (or `None`), substrate path, and a UTC created-at
    timestamp. Written next to a generated dataset (see `selfplay.SelfPlayRun.run`)
    so the dataset names exactly which starting state + engine produced it."""
    return {
        "substrate_dir": str(Path(directory)),
        "substrate_hash": substrate_hash(directory),
        "engine_binary": str(engine_binary) if engine_binary is not None else None,
        "engine_binary_sha256": engine_binary_sha256(engine_binary),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
