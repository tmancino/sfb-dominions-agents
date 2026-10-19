#!/usr/bin/env python3
"""Batch-host many Dominions games in parallel, and measure headless throughput.

The RL loop's only slow step is hosting a turn (`env.step`); everything else
(observe, the order writers, seal) is fast pure-Python. Games are independent — one
save directory each, no shared state — so throughput scales by running N games at
once, ONE PER CORE.

This module does two things:

- `run_forward(engine, game_dir, turns, nation_file)` advances one game N turns.
- `measure(substrate, workers, turns_each, ...)` copies the substrate into `workers`
  fresh directories and runs them forward IN PARALLEL, then reports wall-time,
  turns/second (aggregate and per worker), and an estimated games/hour.

On the deploy box use `NativeEngine(nothread=True)` (binary="dom6_mac" on
Apple Silicon, "dom6_amd64" on linux): the native binary runs at full
speed and `--nothread` keeps each host single-core (workers = cores). `DockerEngine`
works but is contention-bound (concurrent hosts slow each other and can appear to
hang). See documents/rl-batching.md.

    # from the game directory root:
    python3 batch.py --substrate ~/dom_substrate --workers 30 --turns 5

The substrate is any valid game directory (a `mid_<nation>.trn/.2h/ftherlnd` set);
copies are hosted, the original is never touched.
"""
from __future__ import annotations

import argparse
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from dominions.gym import env as dom_env


def run_forward(engine, game_dir: Path, turns: int, nation_file: str = "mid_ulm") -> int:
    """Host `game_dir` forward `turns` times (a hold each turn — no orders needed for a
    throughput measurement). Returns the number of turns that actually hosted; stops
    early and returns the count so far if a host fails, rather than raising, so one bad
    worker cannot abort the whole batch measurement."""
    done = 0
    for _ in range(turns):
        try:
            engine.host(Path(game_dir))
        except Exception:  # noqa: BLE001 -- a failed worker is data, not a crash
            break
        done += 1
    return done


@dataclass
class Report:
    workers: int
    turns_each: int
    turns_done: int
    wall_seconds: float

    @property
    def turns_per_second(self) -> float:
        return self.turns_done / self.wall_seconds if self.wall_seconds else 0.0

    @property
    def seconds_per_turn_per_worker(self) -> float:
        # average wall-clock a single worker spent per turn (parallel workers overlap)
        return (self.wall_seconds * self.workers / self.turns_done) if self.turns_done else 0.0

    def games_per_hour(self, turns_per_game: int) -> float:
        return self.turns_per_second * 3600.0 / turns_per_game if turns_per_game else 0.0

    def render(self, turns_per_game=(40, 60)) -> str:
        lines = [
            f"workers (parallel games) : {self.workers}",
            f"turns hosted             : {self.turns_done} / {self.workers * self.turns_each} attempted",
            f"wall time                : {self.wall_seconds:.1f}s",
            f"throughput               : {self.turns_per_second:.2f} turns/sec "
            f"({self.turns_per_second * 3600:,.0f} turns/hour)",
            f"per-worker turn cost     : {self.seconds_per_turn_per_worker:.2f}s/turn",
        ]
        for tpg in turns_per_game:
            lines.append(
                f"est. games/hour @ {tpg} turns/game : {self.games_per_hour(tpg):,.0f}")
        return "\n".join(lines)


def measure(substrate: Path, workers: int, turns_each: int, engine=None,
            nation_file: str = "mid_ulm", workroot: Path | None = None) -> Report:
    """Copy `substrate` into `workers` dirs and host each forward `turns_each` turns in
    parallel. Returns a `Report`. `engine` defaults to `NativeEngine()`;
    pass a `DockerEngine` (or a fake, in tests) to override."""
    substrate = Path(substrate)
    if engine is None:
        engine = dom_env.NativeEngine()
    workroot = Path(workroot) if workroot else substrate.parent / f"_batch_{int(time.time_ns())}"
    workroot.mkdir(parents=True, exist_ok=True)

    games = []
    for i in range(workers):
        g = workroot / f"g{i:03d}"
        if g.exists():
            shutil.rmtree(g)
        shutil.copytree(substrate, g)
        games.append(g)

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        counts = list(pool.map(lambda g: run_forward(engine, g, turns_each, nation_file), games))
    wall = time.perf_counter() - start

    for g in games:  # a measurement leaves no game state behind
        shutil.rmtree(g, ignore_errors=True)
    try:
        workroot.rmdir()
    except OSError:
        pass
    return Report(workers=workers, turns_each=turns_each,
                  turns_done=sum(counts), wall_seconds=wall)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure headless Dominions hosting throughput.")
    ap.add_argument("--substrate", required=True, type=Path, help="a valid game directory to clone")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel games (default: CPU count, the one-per-core packing)")
    ap.add_argument("--turns", type=int, default=5, help="turns to host per worker")
    ap.add_argument("--nation-file", default="mid_ulm")
    ap.add_argument("--docker", action="store_true",
                    help="use DockerEngine instead of the native binary (Mac / no native install)")
    ap.add_argument("--threaded", action="store_true",
                    help="let each host multi-thread (drop --nothread) — fewer concurrent games")
    ap.add_argument("--install-dir", type=Path, default=None, help="game install dir for the engine")
    ap.add_argument("--binary", default=None,
                    help="engine binary name (native path): dom6_mac on Apple Silicon, "
                         "dom6_amd64 on a linux box (default)")
    args = ap.parse_args(argv)

    import os
    workers = args.workers or os.cpu_count() or 1
    if args.docker:
        engine = (dom_env.DockerEngine(install_dir=args.install_dir) if args.install_dir
                  else dom_env.DockerEngine())
    else:
        kw = {"nothread": not args.threaded}
        if args.install_dir:
            kw["install_dir"] = args.install_dir
        if args.binary:
            kw["binary"] = args.binary
        engine = dom_env.NativeEngine(**kw)

    print(f"substrate={args.substrate}  engine={type(engine).__name__}  "
          f"nothread={getattr(engine, 'nothread', 'n/a')}  workers={workers}  turns={args.turns}\n")
    report = measure(args.substrate, workers, args.turns, engine=engine, nation_file=args.nation_file)
    print(report.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
