#!/usr/bin/env python3
"""Resume ONE game that `harness_play.py` truncated at its `--turns` cap.

`harness_play.play_game` can already start from a preserved human seat
(`source_game=`) and restore the coordinator's lane memory
(`resume_memory=`), but neither is reachable from `harness_play`'s CLI, so a
game that hit the cap while it was still winnable had no way back. That is
what this tool is: the same `play_game` call, with the two resume inputs
exposed, and the GameSpec rebuilt from the ORIGINAL run's `run_manifest.json`
rather than re-derived from benchmark sampling (the manifest is the record of
what was really played; re-rolling opponents would risk a different board).

The source game directory is never written to: `arena/source_game.enter`
copies it into `<work>/source-copy` and refuses a destination inside it.

    python arena/resume_game.py \
        --source-game <native save dir with ftherlnd + mid_ulm.trn> \
        --manifest <original g001/run_manifest.json> \
        --resume-memory <original g001/resume_memory.json> \
        --work <NEW work dir> --cache-root <shared cache> --turns 400
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repo root, for `scripts.te_mlflow`

from dominions.arena import game_factory as gf  # noqa: E402
from dominions.arena.harness_play import GAMEDATA, execution_options, play_game  # noqa: E402


def game_spec_from_manifest(manifest: Path, map_file: Path | None) -> gf.GameSpec:
    """The GameSpec the original run recorded, with its map resolved on this box.

    The manifest stores `map_file` as a bare name (provenance writes the name,
    not the path), so the real `.map` comes from `--map` or the pinned
    benchmark asset, and its name must match what was played.
    """
    spec = json.loads(Path(manifest).read_text())["game_spec"]
    if map_file is None:
        from dominions.arena import benchmark

        map_file = benchmark.map_path()
    map_file = Path(map_file)
    if map_file.name != Path(spec["map_file"]).name:
        raise ValueError(
            f"map {map_file.name} is not the board this game was played on ({spec['map_file']})"
        )
    return gf.GameSpec(
        map_file=map_file,
        seat_nation=spec["seat_nation"],
        opponents=tuple(tuple(o) for o in spec["opponents"]),
        indepstr=spec["indepstr"],
        magicsites=spec["magicsites"],
        era=spec["era"],
        name=spec["name"],
        extra_args=tuple(spec["extra_args"]),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-game", type=Path, required=True,
                    help="the native save directory to continue (ftherlnd + <seat>.trn)")
    ap.add_argument("--manifest", type=Path, required=True,
                    help="the ORIGINAL run's run_manifest.json; its game_spec is replayed verbatim")
    ap.add_argument("--resume-memory", type=Path, default=None,
                    help="the original run's resume_memory.json (default: one inside the source game)")
    ap.add_argument("--work", type=Path, required=True,
                    help="a NEW work directory; must not be inside the source game")
    ap.add_argument("--turns", type=int, default=200, help="further turns to play from the source turn")
    ap.add_argument("--coordinate", default=None, help="default: the coordinate in the manifest")
    ap.add_argument("--cache-root", type=Path, default=None, help="default <work>/cache; unused when resuming")
    ap.add_argument("--gamedata", type=Path, default=GAMEDATA)
    ap.add_argument("--engine", type=Path, default=gf.DEFAULT_ENGINE_BINARY)
    ap.add_argument("--host-engine", choices=("docker", "native"), default="docker")
    ap.add_argument("--map", type=Path, default=None)
    ap.add_argument("--port", type=int, default=16800)
    # A RESUMED GAME CAN HIT ITS CAP TOO. Without a periodic save this tool consumes the
    # snapshot it resumed from and leaves none of its own, so a game that is still winnable
    # at the new cap has no way back a second time -- the exact hole this tool exists to close.
    ap.add_argument("--snapshot-interval", type=int, default=0,
                    help="save the real native save every N turns into <work>/snapshots/turn_NNN, "
                         "so this resumed game can itself be resumed; 0 disables it")
    ap.add_argument("--snapshot-keep", type=int, default=0,
                    help="with --snapshot-interval: keep only the N newest snapshots; 0 keeps all")
    ap.add_argument("--tracking", choices=("local", "mlflow"), default="mlflow")
    ap.add_argument("--run-name", default=None)
    a = ap.parse_args(argv)

    manifest = json.loads(a.manifest.read_text())
    coordinate = a.coordinate or manifest["coordinate"]
    game = game_spec_from_manifest(a.manifest, a.map)
    a.work.mkdir(parents=True, exist_ok=True)
    options = execution_options("training")

    from dominions.arena.diagnostics import worker_stacks
    from dominions.arena.tracking import start_run

    with start_run(
        a.work,
        tracking=a.tracking,
        experiment="dominions-harness",
        run_name=a.run_name or f"resume_{game.name}_{coordinate}",
        params={
            "coordinate": coordinate,
            "turns": a.turns,
            "map": game.map_file.name,
            "mode": "training",
            "resumed_from": str(a.source_game),
            "source_turn_cap": manifest.get("turn_cap"),
            "host_engine": a.host_engine,
            "snapshot_interval": a.snapshot_interval,
            "snapshot_keep": a.snapshot_keep,
            **options,
        },
        tags={"division": "dominions", "stage": "harness-resume", "mode": "training"},
    ) as run:
        with worker_stacks(a.work):
            result = play_game(
                coordinate,
                game,
                work=a.work,
                cache_root=a.cache_root or (a.work / "cache"),
                gamedata_db=a.gamedata,
                turns=a.turns,
                port=a.port,
                engine=a.engine,
                host_engine=a.host_engine,
                source_game=a.source_game,
                resume_memory=a.resume_memory,
                snapshot_interval=a.snapshot_interval,
                snapshot_keep=a.snapshot_keep,
                **options,
            )
        (a.work / "results.json").write_text(json.dumps([result], indent=1))
        run.log_artifact(str(a.work / "results.json"))
    print(json.dumps({k: result.get(k) for k in ("coordinate", "turns", "won", "why", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
