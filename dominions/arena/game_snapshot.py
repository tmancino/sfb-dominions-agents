"""Durable, client-loadable copies of a training game's REAL native save, taken mid-game.

A training game runs in a throwaway engine directory (`dominions_gymenv_*` under the OS temp
root) that nothing preserves turn by turn, so the only way a person could ever look at a game
the way a player sees it was to find that directory by luck before it was reused. This module
copies the live save out, every N turns, into `<work>/snapshots/turn_NNN/`, which a
`dom6 --tcpserver` can host and the user's own Dominions client can then join and render.

The file set is the one `arena/source_game.enter` already proved sufficient to open and
continue a seat: `ftherlnd` (the resolver's master state) and the seat's `.trn`, with the
seat's `.2h` beside them. The board's own files (`*.map`, and the engine-generated cavern
plane `__under_*.map`/`.d6m`) are immutable for the life of a game, so they are HARD LINKED
rather than copied -- the same trick the `--keep-turns` review copies use for map artwork --
which keeps a snapshot at about the size of `ftherlnd` (~2 MB measured) instead of ~45 MB.
The mutable engine files are always real copies: the next host overwrites them in place.

To look at one (verified 2026-09-17 on a snapshot at turn 4: the server reported
`turn_004, Connections 0, No timer` with `Ul+ (Ba) (shi) (Mi)` and listened on the port):

    cp -R <work>/g000/snapshots/turn_020 /tmp/review/turn_020   # the server writes; keep the original
    DOM6_SAVE=/tmp/review dom6_mac --textonly --nosteam --nowarnend --noquickhost \\
        --tcpserver --port 17123 --masterpass <pass> turn_020

then connect the Dominions client with Network -> Connect to the server address
on that port. `--noquickhost` and no timer mean the server never hosts on its
own, so looking at the turn cannot advance it (arena/live_play.SERVER_FLAGS, 2026-09-05).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from dominions.formats.decode_2h import read_header

#: Rewritten by every host: these must be copied, never linked.
MUTABLE = ("ftherlnd",)
#: Written once when the board is made and never again: safe to hard link.
IMMUTABLE_SUFFIXES = (".map", ".d6m", ".tga", ".rgb")


def due(turn: int, interval: int) -> bool:
    """Is `turn` a snapshot turn? Interval 0 is off; turn 20, 40, ... at the default 20."""
    if interval < 0:
        raise ValueError("snapshot interval must be a nonnegative integer")
    return interval > 0 and turn > 0 and turn % interval == 0


def retain(game_dir, destination, nation_file) -> dict:
    """Copy the live save at its current turn into `destination`; return its manifest."""
    game_dir, destination = Path(game_dir), Path(destination)
    master = read_header((game_dir / "ftherlnd").read_bytes())
    player = read_header((game_dir / f"{nation_file}.trn").read_bytes())
    if (master.turn, master.game_id) != (player.turn, player.game_id) or master.game_id is None:
        raise ValueError("snapshot requires a matching resolver and player turn")
    destination.mkdir(parents=True, exist_ok=False)
    copied, linked = {}, []
    for source in sorted(game_dir.iterdir()):
        if not source.is_file():
            continue
        is_save = source.name in MUTABLE or source.name in (
            f"{nation_file}.trn",
            f"{nation_file}.2h",
        )
        if is_save:
            shutil.copy2(source, destination / source.name)
            copied[source.name] = hashlib.sha256(
                (destination / source.name).read_bytes()
            ).hexdigest()
        elif source.suffix in IMMUTABLE_SUFFIXES:
            target = destination / source.name
            try:
                os.link(source, target)
            except OSError:  # a different filesystem: correctness before disk
                shutil.copy2(source, target)
            linked.append(source.name)
    manifest = {
        "visibility": "player_review",
        "turn": master.turn,
        "game_id": master.game_id,
        "nation_file": nation_file,
        "save_files": copied,
        "board_files": sorted(linked),
        "source_game_dir": str(game_dir),
        "how_to_open": (
            "host this directory with `dom6 --tcpserver --port <p> <dir name>` "
            "(DOM6_SAVE=<parent>) and connect the Dominions client to that port"
        ),
    }
    (destination / "snapshot.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def prune(root, keep: int) -> list[str]:
    """Keep the `keep` newest `turn_NNN` snapshots under `root`; delete older ones.

    `keep` 0 keeps everything (the default: a snapshot costs ~2 MB, so a 400-turn game at
    the default interval holds about 40 MB).
    """
    root = Path(root)
    if keep <= 0 or not root.is_dir():
        return []
    saved = sorted(p for p in root.glob("turn_*") if p.is_dir())
    removed = []
    for old in saved[: max(0, len(saved) - keep)]:
        shutil.rmtree(old)
        removed.append(old.name)
    return removed
