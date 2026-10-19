#!/usr/bin/env python3
"""The portable run package: one JSON job in, N games hosted in parallel, one
results file + an MLflow run out. Runs the same on a development host and on a
rented Linux box (`arena/Dockerfile.host`).

Plain-English intent: a pretender search (or any eval) needs to play the same
setup many times and read a score per turn. The expensive part, building the
starting game, happens ONCE (`game_factory.warm_game`, ~18 s); every game is
then a copy (`clone_game`, milliseconds) hosted forward T turns by the engine,
one process per core (`gym.env.NativeEngine`, `--nothread`: measured
single-threaded, ~0.5 GB, 0.2-0.6 s per turn; 16 concurrent hosts scale
near-linearly). Our seat merely HOLDS (no orders) -- the engine plays the AI
seats -- so what a job measures is the starting setup: map, opponents,
difficulty and, above all, the pretender. With `seat_ai` + `referee` the roles
swap: the engine's AI plays OUR seat with the god we wrote (two bytes in the
nation record, `formats.make_human_seat.flip_to_ai`) and the referee opponent
becomes the holding human seat -- an all-AI game whose OUTCOME (`winner`,
`decided`) is the fitness a pretender search reads.

Scores are the engine's own god-view dump (`--scoredump` -> `scores.html`,
`formats.state_reader.read_scores`): per turn, per game, our nation's value on
every scored section (Provinces, Forts, Income, Gem Income, Research, Dominion,
Army Size, Victory Points). God-view is legal here because nothing here is a
policy (plan section 1): this is reward/eval.

Job file (JSON):
    {
      "name": "ma_ulm_alchemist_x8",
      "game": {"map_file": "...", "seat_nation": "mid_ulm",
               "opponents": [["mid_marignon", "normal"]], "indepstr": 5,
               "magicsites": 40, "era": 2, "name": "g"},
      "pretender_spec": "path/to/spec.json",     # a PretenderSpec, rendered at run time...
      "template": "path/to/newlords_capture.2h", # ...onto this capture (arena/pretender.render)
      "pretender_file": "path/to/god.2h",        # ...OR a ready-made god file; omit both for the engine's own god
      "gamedata_db": "path/to/gamedata.sqlite3", # needed to render / verify (default: the package's)
      "games": 8, "turns": 30, "workers": 8,
      "metrics": ["Provinces", "Income", "Research"],
      "seat_ai": "normal",                       # hand OUR seat to the engine's AI at this level (its god stays)...
      "referee": "mid_phlegra",                  # ...and let this opponent be the human seat that holds (an island seat)
      "keep_games": false,                       # default: delete the cloned game dirs once scored
      "capture": true,                           # per-turn god-view capture -> games/gameNNNN.*.parquet (observe_ai)
      "engine": {"install_dir": "~/AI/dominions6", "binary": "dom6_mac"},
      "mlflow_experiment": "dominions-pretender-eval"   # optional
    }
Outputs under `<work>/<name>/`: `results.jsonl` (one row per game per turn),
`summary.json` (mean/min/max of each metric at the final turn + timing), the
rendered god + its spec, the warm game's manifest, and per game its final
`statusdump.txt` (a few hundred bytes). The cloned game directories -- tens of
MB each, and everything a search needs from them is already in those files --
are DELETED once scored unless `keep_games` is true (debugging a bad game); the summary is also logged to MLflow when the lab
helper is enabled (`TE_MLFLOW`, `scripts/te_mlflow.py` -- mandatory for an
eval run; inert under pytest).

CLI:  python3 -m dominions.arena.runner job.json --work /work --cache /assets/cache
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from dominions.arena import game_factory as gf
from dominions.formats.state_reader import SCORE_SECTIONS, read_scores
from dominions.gym import env as dom_env


class InvalidJob(ValueError):
    """The job file breaks a checkable rule."""


@dataclass(frozen=True)
class JobSpec:
    name: str
    game: gf.GameSpec
    pretender_file: Path | None
    pretender_spec: Path | None
    template: Path | None
    gamedata_db: Path
    games: int
    turns: int
    workers: int
    metrics: tuple[str, ...] = ("Provinces",)
    engine_install_dir: Path = Path("~/AI/dominions6")
    engine_binary: str = "dom6_mac"
    mlflow_experiment: str | None = None
    keep_games: bool = False
    capture: bool = False
    seat_ai: str | None = None      #: AI level for our seat; needs `referee`
    referee: str | None = None      #: the opponent that becomes the holding human seat

    @classmethod
    def from_dict(cls, d: dict, base: Path | None = None) -> JobSpec:
        base = Path(base) if base else Path.cwd()

        def path(p):
            p = Path(os.path.expanduser(str(p)))
            return p if p.is_absolute() else base / p

        g = dict(d["game"])
        g["map_file"] = path(g["map_file"])
        g["opponents"] = tuple((n, lvl) for n, lvl in g["opponents"])
        engine = d.get("engine", {})
        spec = cls(
            name=str(d["name"]), game=gf.GameSpec(**g),
            pretender_file=path(d["pretender_file"]) if d.get("pretender_file") else None,
            pretender_spec=path(d["pretender_spec"]) if d.get("pretender_spec") else None,
            template=path(d["template"]) if d.get("template") else None,
            gamedata_db=path(d["gamedata_db"]) if d.get("gamedata_db") else gf._gamedata_db(),
            games=int(d.get("games", 1)), turns=int(d.get("turns", 1)),
            workers=int(d.get("workers", os.cpu_count() or 1)),
            metrics=tuple(d.get("metrics", ("Provinces",))),
            engine_install_dir=path(engine.get("install_dir", "~/AI/dominions6")),
            engine_binary=str(engine.get("binary", "dom6_mac")),
            mlflow_experiment=d.get("mlflow_experiment"),
            keep_games=bool(d.get("keep_games", False)),
            capture=bool(d.get("capture", False)),
            seat_ai=d.get("seat_ai"), referee=d.get("referee"),
        )
        problems = []
        if (spec.seat_ai is None) != (spec.referee is None):
            problems.append("seat_ai and referee go together: an AI seat needs a human seat that holds")
        if spec.seat_ai is not None and spec.seat_ai not in gf.DIFFICULTY_FLAGS:
            problems.append(f"unknown seat_ai level {spec.seat_ai!r} (one of {sorted(gf.DIFFICULTY_FLAGS)})")
        if spec.referee is not None and spec.referee not in [n for n, _ in spec.game.opponents]:
            problems.append(f"referee {spec.referee!r} must be one of the opponents")
        if spec.games < 1 or spec.turns < 1 or spec.workers < 1:
            problems.append("games, turns and workers must be >= 1")
        for m in spec.metrics:
            if m not in SCORE_SECTIONS:
                problems.append(f"unknown metric {m!r} (scoredump sections: {SCORE_SECTIONS})")
        if spec.pretender_file is not None and not spec.pretender_file.exists():
            problems.append(f"pretender file not found: {spec.pretender_file}")
        if spec.pretender_spec is not None:
            if spec.pretender_file is not None:
                problems.append("give pretender_spec OR pretender_file, not both")
            if spec.template is None or not spec.template.exists():
                problems.append("pretender_spec needs a template capture that exists")
            if not spec.pretender_spec.exists():
                problems.append(f"pretender spec not found: {spec.pretender_spec}")
        if not spec.name.strip() or "/" in spec.name:
            problems.append("name must be a plain non-empty label")
        if problems:
            raise InvalidJob("; ".join(problems))
        return spec

    @classmethod
    def load(cls, path: Path) -> JobSpec:
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text()), base=path.parent)


@dataclass
class GameResult:
    game: int
    rows: list[dict] = field(default_factory=list)     #: one per hosted turn
    hosted_turns: int = 0
    error: str | None = None
    stopped: str | None = None    #: "stalled" when the engine stopped advancing (no live human seat left)
    winner: int | None = None     #: nation id left standing when the engine decided the game


def _standing(game_dir: Path, holding: str) -> tuple[list[int], dict[int, int]]:
    """Nations still in the game other than the holding human seat, and all statuses."""
    from dominions.arena import observe_ai
    statuses = observe_ai._statuses(game_dir)
    holding_id = gf._nation_id(holding)
    return [n for n, st in statuses.items() if st > 0 and n != holding_id], statuses


def _why_stopped(game_dir: Path, engine_turn: int, hosts: int, holding: str) -> tuple[str, int | None]:
    """("finished: winner <nation>", id) when exactly one nation other than the
    holding human seat is still standing (the engine ends a decided game), else
    ("stalled", None) (the holding seat itself is gone and nothing can host)."""
    standing, statuses = _standing(game_dir, holding)
    holding_id = gf._nation_id(holding)
    if len(standing) == 1:
        return (f"finished at engine turn {engine_turn} after {hosts} hosts: winner nation {standing[0]}",
                standing[0])
    return f"stalled at engine turn {engine_turn} after {hosts} hosts (seat status {statuses.get(holding_id)})", None


def _terminal_outcome(game_dir: Path, expected_nations: list[int], referee: str | None):
    """Corroborate a terminal signal; incomplete or multi-survivor dumps cannot name a winner."""
    from dominions.arena.observe_ai import _statuses

    statuses = _statuses(game_dir)
    if not set(expected_nations).issubset(statuses):
        return "engine announced Game Over; winner unverified", None
    holding = gf._nation_id(referee) if referee else None
    standing = [n for n, status in statuses.items() if status > 0 and n != holding]
    if len(standing) == 1 and standing[0] in expected_nations:
        return f"engine announced Game Over; sole surviving competitor nation {standing[0]}", standing[0]
    return "engine announced Game Over; multiple or no surviving competitors, outcome censored", None


def _apply_control(game_dir: Path, job: JobSpec) -> None:
    """The seat/referee swap on ONE cloned game (never on the cached base)."""
    if job.seat_ai is None:
        return
    from dominions.formats.make_human_seat import flip_to_ai, flip_to_human
    master = game_dir / "ftherlnd"
    flip_to_human(master, gf._nation_id(job.referee))
    flip_to_ai(master, gf._nation_id(job.game.seat_nation), job.seat_ai)


def _engine_turn(game_dir: Path) -> int | None:
    """Current master turn; status dump is a fallback when no master exists."""
    master = game_dir / "ftherlnd"
    if master.exists():
        from dominions.formats.decode_2h import read_header

        return read_header(master.read_bytes()).turn
    path = game_dir / "statusdump.txt"
    if not path.exists():
        return None
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("turn "):
            try:
                return int(line.split(",")[0].split()[1])
            except (IndexError, ValueError):
                return None
    return None


def _our_scores(game_dir: Path, nation_file: str, metrics: tuple[str, ...]) -> dict[str, int | None]:
    scores_file = game_dir / "scores.html"
    if not scores_file.exists():
        return {m: None for m in metrics}
    scores = read_scores(scores_file)
    name = dom_env._nation_display_name(nation_file)
    return {m: scores.get(m, {}).get(name) for m in metrics}


def play_game(engine, game_dir: Path, job: JobSpec, index: int,
              capture_dir: Path | None = None, hp_by_type: dict | None = None) -> GameResult:
    """Host one cloned game forward `job.turns` turns, recording our seat's
    god-view scores after every host -- and, when `capture_dir` is given, the
    whole turn's god-view tables (`observe_ai.snapshot`) plus the labelled
    transitions at the end. A host failure ends the game early and is
    recorded -- data, not a crash of the whole job."""
    from dominions.arena import observe_ai
    result = GameResult(game=index)
    writer = observe_ai.CaptureWriter(capture_dir, f"game{index:04d}") if capture_dir else None
    nation_ids = [gf._nation_id(job.game.seat_nation)] + [gf._nation_id(n) for n, _ in job.game.opponents]
    snaps: list[observe_ai.Snapshot] = []
    last_engine_turn = _engine_turn(game_dir)
    stale = 0

    def capture_turn(native_turn, *, host_debug=False):
        from dominions.arena.capture_source import retain_master

        retain_master(game_dir, Path(capture_dir) / f"game{index:04d}.sources", native_turn, host_debug=host_debug)
        snap = observe_ai.snapshot(game_dir, native_turn, nation_ids, hp_by_type or {})
        writer.add(snap)
        snaps.append(snap)

    try:
        if writer is not None:
            if last_engine_turn is None:
                result.error = "initial capture requires a decoded native engine turn"
                return result
            capture_turn(last_engine_turn)
        while result.hosted_turns < job.turns:
            turn = result.hosted_turns + 1
            t0 = time.perf_counter()
            try:
                engine.host(game_dir)
            except dom_env.GameFinished:
                # Corroborate with the complete status roster; no invented hosted turn.
                result.stopped, result.winner = _terminal_outcome(game_dir, nation_ids, job.referee)
                break
            except Exception as exc:  # noqa: BLE001 -- recorded per game, job continues
                result.error = f"turn {turn}: {type(exc).__name__}: {exc}"
                break
            engine_turn = _engine_turn(game_dir)
            if engine_turn is not None and last_engine_turn is not None and engine_turn <= last_engine_turn:
                # Measured 2026-09-02: the FIRST host of a lobby-built (fast-door) game
                # re-hosts turn 1 without advancing; after that the engine hosts nothing
                # more once the game is decided (one nation left standing) or once no
                # living human seat remains. One stale host is the start-up; two in a
                # row is the end. Never write the same turn twice.
                stale += 1
                if stale >= 2:
                    result.stopped, result.winner = _why_stopped(
                        game_dir, engine_turn, turn - 1, job.referee or job.game.seat_nation)
                    break
                continue
            stale = 0
            last_engine_turn = engine_turn
            row = {"game": index, "turn": turn, "engine_turn": engine_turn,
                   "host_seconds": round(time.perf_counter() - t0, 3)}
            row.update(_our_scores(game_dir, job.game.seat_nation, job.metrics))
            result.rows.append(row)
            result.hosted_turns = turn
            if writer is not None:
                if engine_turn is None:
                    result.error = "capture requires a decoded native engine turn"
                    break
                capture_turn(engine_turn, host_debug=bool(getattr(engine, "debug_level", 0)))
    finally:
        if writer is not None:
            writer.close()
    if writer is not None and len(snaps) > 1:
        events = (observe_ai.label_transitions(snaps) + observe_ai.label_owner_changes(snaps)
                  + observe_ai.label_moves(snaps) + observe_ai.label_battles(snaps))
        with open(Path(capture_dir) / f"game{index:04d}.events.jsonl", "w") as fh:
            for e in events:
                fh.write(json.dumps(e) + "\n")
        if result.rows:
            result.rows[-1]["events_labelled"] = len(events)
    return result


def run_job(job: JobSpec, work_root: Path, cache_root: Path, *, engine=None,
            build_port: int = 16640) -> dict:
    """Warm-build (or fetch from `cache_root`), clone `job.games` times under
    `work_root/<job.name>/`, host them in parallel, write results + summary,
    log to MLflow. Returns the summary dict."""
    work = Path(work_root) / job.name
    if work.exists():
        raise InvalidJob(f"work dir already exists (a job never overwrites results): {work}")
    work.mkdir(parents=True)
    if engine is None:
        engine = dom_env.NativeEngine(install_dir=Path(os.path.expanduser(str(job.engine_install_dir))),
                                      binary=job.engine_binary)
    pretender_file = job.pretender_file
    if job.pretender_spec is not None:
        from dominions.arena import pretender as pr
        spec = pr.PretenderSpec.load(job.pretender_spec)
        pr.validate(spec, job.gamedata_db)
        god = pr.render(spec, job.template.read_bytes(), job.gamedata_db)
        pretender_file = work / "pretender.2h"
        pretender_file.write_bytes(god)
        (work / "pretender.json").write_text(spec.to_json())
    t_build = time.perf_counter()
    engine_binary = Path(os.path.expanduser(str(job.engine_install_dir))) / job.engine_binary
    base = gf.warm_game(job.game, cache_root, pretender_file, port=build_port, engine=engine_binary,
                        **({"gamedata_db": job.gamedata_db} if pretender_file else {}))
    build_seconds = time.perf_counter() - t_build
    manifest_src = base.parent / f"{job.game.name}.manifest.json"
    if manifest_src.exists():
        (work / "game.manifest.json").write_bytes(manifest_src.read_bytes())
    clones = [gf.clone_game(base, work / f"game{i:04d}") for i in range(job.games)]
    for clone in clones:
        _apply_control(clone, job)

    capture_dir = (work / "games") if job.capture else None
    hp_by_type = None
    if job.capture:
        from dominions.formats import decode_2h
        (work / "games").mkdir(exist_ok=True)
        hp_by_type = decode_2h.hp_by_type_from_db(Path(job.gamedata_db))
    t_play = time.perf_counter()
    # MEMORY GUARD (memory-reset incident, `harness_play.MemoryHeadroomError`):
    # a job file names its own `workers` with no idea what else is already resident on the
    # box, which is exactly how the box was sized into a forced reset. Route the job's
    # request through the same check the harness uses -- it raises rather than clamp, so a
    # job that asks for more than the box can hold fails loud before a single host starts.
    from dominions.arena.harness_play import training_workers

    workers = training_workers(job.games, job.workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(
            lambda ic: play_game(engine, ic[1], job, ic[0], capture_dir, hp_by_type), enumerate(clones)))
    play_seconds = time.perf_counter() - t_play

    with open(work / "results.jsonl", "w") as fh:
        for r in results:
            for row in r.rows:
                fh.write(json.dumps(row) + "\n")
    extracted = work / "games"
    extracted.mkdir(exist_ok=True)
    for r, clone in zip(results, clones):
        status = clone / "statusdump.txt"
        if status.exists():
            (extracted / f"game{r.game:04d}.statusdump.txt").write_bytes(status.read_bytes())
        if not job.keep_games:
            shutil.rmtree(clone.parent, ignore_errors=True)   # the clone's own save root
    final = [r.rows[-1] for r in results if r.rows]
    summary = {
        "job": job.name, "games": job.games, "turns": job.turns, "workers": workers,
        "completed_games": sum(1 for r in results if r.hosted_turns == job.turns),
        "errors": [r.error for r in results if r.error],
        "stopped": [f"game {r.game}: {r.stopped}" for r in results if r.stopped],
        "build_seconds": round(build_seconds, 1), "play_seconds": round(play_seconds, 1),
        "turns_hosted": sum(r.hosted_turns for r in results),
        "games_kept": job.keep_games, "captured": job.capture,
        "seat_ai": job.seat_ai, "referee": job.referee,
        "outcomes": [{"game": r.game, "hosted_turns": r.hosted_turns, "decided": r.winner is not None,
                      "winner": r.winner, "won": r.winner == gf._nation_id(job.game.seat_nation)}
                     for r in results],
        "wins": sum(1 for r in results if r.winner == gf._nation_id(job.game.seat_nation)),
        "decided": sum(1 for r in results if r.winner is not None),
        "final": {},
        "pretender_sha256": json.loads((work / "game.manifest.json").read_text()).get("pretender", {}).get("sha256")
        if (work / "game.manifest.json").exists() else None,
    }
    for m in job.metrics:
        values = [row[m] for row in final if row.get(m) is not None]
        summary["final"][m] = {
            "n": len(values), "mean": round(statistics.fmean(values), 3) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None,
        }
    (work / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    _log_mlflow(job, summary, work)
    return summary


def _log_mlflow(job: JobSpec, summary: dict, work: Path) -> None:
    """The lab's mandatory run record (`scripts/te_mlflow.py`); inert when the
    helper is disabled or absent (a rented box without the scripts tree)."""
    if not job.mlflow_experiment:
        return
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # repo root -> scripts.te_mlflow
        from scripts import te_mlflow
    except Exception:  # noqa: BLE001 -- no helper on this box: say so, run is still on disk
        print("te_mlflow unavailable -- results are on disk only", file=sys.stderr)
        return
    with te_mlflow.start_run(job.mlflow_experiment, job.name, params={
        "games": job.games, "turns": job.turns, "workers": job.workers,
        "seat": job.game.seat_nation, "opponents": json.dumps(list(job.game.opponents)),
        "map": job.game.map_file.name, "pretender_sha256": summary.get("pretender_sha256"),
        "seat_ai": job.seat_ai, "referee": job.referee,
    }) as run:
        run.log_metrics({"wins": summary["wins"], "decided": summary["decided"]})
        for m, s in summary["final"].items():
            if s["mean"] is not None:
                run.log_metrics({f"final_{m}_mean": s["mean"], f"final_{m}_min": s["min"],
                                 f"final_{m}_max": s["max"]})
        run.log_metrics({"build_seconds": summary["build_seconds"], "play_seconds": summary["play_seconds"],
                         "turns_hosted": summary["turns_hosted"]})
        run.log_artifact(str(work / "summary.json"))
        run.log_artifact(str(work / "results.jsonl"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Run one Dominions eval job: warm-build, clone, host in parallel.")
    p.add_argument("job", type=Path)
    p.add_argument("--work", type=Path, required=True, help="results root (one subdir per job)")
    p.add_argument("--cache", type=Path, required=True, help="warm-game cache root")
    p.add_argument("--port", type=int, default=16640, help="lobby port if a build is needed")
    a = p.parse_args(argv)
    summary = run_job(JobSpec.load(a.job), a.work, a.cache, build_port=a.port)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not summary["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
