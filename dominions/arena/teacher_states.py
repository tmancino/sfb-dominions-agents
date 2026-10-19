"""Retain learner states for later teacher queries, outside player review inputs."""

import hashlib
import json
import shutil
from pathlib import Path

from dominions.formats.decode_2h import read_header


def retain(game, destination, nation_file):
    game, destination = Path(game), Path(destination)
    master = read_header((game / "ftherlnd").read_bytes())
    player = read_header((game / (nation_file + ".trn")).read_bytes())
    if (master.turn, master.game_id) != (player.turn, player.game_id) or master.game_id is None:
        raise ValueError("teacher snapshot requires matching resolver and player turn")
    destination.mkdir(parents=True, exist_ok=False)
    sources = {}
    for source in sorted(game.iterdir()):
        if source.is_file() and (
            source.name == "ftherlnd" or source.suffix in (".trn", ".2h", ".map")
        ):
            target = destination / source.name
            shutil.copy2(source, target)  # mutable engine files must not be hard-linked
            sources[source.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest = {
        "visibility": "teacher_only",
        "turn": master.turn,
        "game_id": master.game_id,
        "sources": sources,
    }
    (destination / "teacher-state.json").write_text(json.dumps(manifest, indent=2))
    return manifest
