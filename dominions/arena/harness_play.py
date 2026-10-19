#!/usr/bin/env python3
"""Play a whole game with a dot in the seat: Loop A (`agent.lobby.enter`) then Loop B
(`Coordinator.play_turn` every turn) through the real engine, headless-sealed orders,
until the engine decides the game or the turn cap. The measurement the harness exists
for (documents/agent-harness-loops.md): does the composed agent win more than "hold"?

`play_game` returns a summary (turns played, our score row per turn, the winner by the
engine's status dump, seconds) and leaves the belief store beside the game files.
`main` runs N games for one coordinate in parallel and journals locally, with optional synchronous MLflow mirroring.
"""

from __future__ import annotations

import os

# PIN EVERY THREAD POOL TO ONE THREAD, BEFORE numpy/sklearn are imported (the lab's standing rule,
# `feedback_pin_torch_threads_per_worker`). Measured 2026-09-04: four training workers ran at
# 700-775% CPU each -- 34 threads apiece, the attack-odds model's OpenMP pool grabbing every core
# in every process -- and the host's load average hit 104 on 32 cores, starving the real-engine
# tests, MLflow and Hermes alongside. A game worker is single-threaded work; the parallelism is
# the WORKER COUNT, never a pool inside each worker.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from dominions.agent import dot as dotmod
from dominions.arena import game_snapshot
from dominions.gym import env as env_mod

#: THE THREE WAYS TO PLAY (user direction 2026-09-04). One switch, not a pile of flags whose
#: combinations nobody checks.
#:   training  -- headless, NO language model, many games in parallel. The RL and mass-testing
#:                path; fast mode refuses a networked decider outright.
#:   observed  -- the model advises, and the harness PAUSES before sealing every turn so a
#:                person reads the orders and the thinking, then submits or stops.
#:   review    -- the model advises, the game runs through, and every turn's unsealed orders,
#:                turn file and gate verdict are copied out for review afterwards.
MODES: dict[str, dict] = {
    "training": {"advised": False, "keep_turns": False, "pause": False},
    "observed": {"advised": True, "keep_turns": True, "pause": True},
    "review": {"advised": True, "keep_turns": True, "pause": False},
}


def runs_in_process(mode: str) -> bool:
    """A paused mode must run in THIS process: a Pool worker's stdin is EOF, so the review
    prompt could never be answered (2026-09-13: three turns 'reviewed' and sent with nobody
    there). Training and review batches keep the worker pool."""
    return bool(MODES[mode]["pause"])
from dominions.agent import lobby
from dominions.agent.coordinator import TurnNotSubmitted
from dominions.arena import game_factory as gf
from dominions.arena.observed_play import NoReviewer
from dominions.arena.runner import _why_stopped


def _resume_memory_json(memory, turn):
    """Serialize lane memory with an explicit source-turn watermark."""
    from dominions.arena.diary import plain

    return {"schema_version": 1, "turn": int(turn), "memory": plain(memory)}


def _write_resume_memory(path, memory, turn):
    """Persist coordinator memory atomically for an explicitly resumed checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(_resume_memory_json(memory, turn), indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _load_resume_memory(path, *, source_turn):
    """Load memory only when its watermark is not newer than the native source turn."""
    from dominions.agent.types import Lane

    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("schema_version") != 1
            or type(record.get("turn")) is not int or record.get("turn") > source_turn
            or not isinstance(record.get("memory"), dict)):
        raise ValueError("resume memory is malformed or newer than the native source turn")
    result = {}
    for key, value in record["memory"].items():
        try:
            lane = key if key == "defensive_recoveries" else Lane(key)
        except (ValueError, TypeError):
            raise ValueError(f"resume memory contains unknown lane: {key!r}") from None
        if not isinstance(value, dict):
            raise ValueError(f"resume memory for {key!r} is not an object")
        value = dict(value)
        for map_key in ("claimed_throne_sites", "unconquered_throne_forts"):
            if isinstance(value.get(map_key), dict):
                try:
                    value[map_key] = {int(k): v for k, v in value[map_key].items()}
                except (TypeError, ValueError):
                    raise ValueError(f"resume memory has malformed {map_key}") from None
        result[lane] = value
    return result, record["turn"]


def install_game_settings(env, game) -> dict:
    """Attach immutable GameSpec settings to the live environment."""
    from dominions.arena.game_settings import from_engine_args

    settings = from_engine_args(game.extra_args)
    env._env.game_settings = settings
    return settings
from dominions.gym import gym_env as dom_gym_env

GAMEDATA = Path(__file__).resolve().parents[1] / "gamedata" / "gamedata.sqlite3"


def retain_native_debug(game_dir, review_dir):
    """Archive host evidence outside policy observation/diary inputs."""
    from dominions.arena.teacher_actions import archive_sources

    log = Path(game_dir) / "teacher_engine_debug.txt"
    if not log.is_file():
        return None
    root = Path(review_dir) / "teacher_evidence"
    manifest = archive_sources(root, {"native_host_debug": log})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def execution_options(mode, keep_turns=False, native_debug_level=None):
    """Resolve worker and journal settings through the same defaults."""
    options = dict(MODES[mode])
    options["keep_turns"] = options["keep_turns"] or keep_turns
    if native_debug_level is not None and (
        type(native_debug_level) is not int or not 0 <= native_debug_level <= 3
    ):
        raise ValueError("native_debug_level must be an integer from 0 to 3")
    options["native_debug_level"] = (
        (3 if options["keep_turns"] else 0) if native_debug_level is None else native_debug_level
    )
    return options



class MemoryHeadroomError(RuntimeError):
    """Raised when the requested worker count would run the box out of memory.

    Prior incident: a forced power-button reset occurred when multiple
    Python processes (12-29 GB resident each) alongside Docker and two
    local-LLM servers exhausted available memory. training_workers() had
    no memory awareness at all -- only a CPU-count clamp -- so nothing
    stopped a batch launch from being sized without regard to what else
    was already resident.
    """


#: Free memory a launch must leave for the OS, Docker, local-LLM servers, etc.
#: Matches the scale of non-Dominions residents observed in the incident
#: (OrbStack 27.6 GB, two llama-server processes at 15-16 GB each).
MEMORY_RESERVE_BYTES = 16 * 1024**3

#: Rough per-worker footprint for one native full-game play_game() worker.
#: Deliberately conservative -- not a measured profile. Override with
#: DOMINIONS_WORKER_MEMORY_BYTES if a real measurement becomes available.
ASSUMED_WORKER_MEMORY_BYTES = 6 * 1024**3


def _available_memory_bytes():
    """Best-effort free+reclaimable memory in bytes; None if it can't be read.

    None means "unknown", not "unlimited" -- callers must treat it as
    advisory-only and must not silently treat unknown as safe to proceed
    at full requested concurrency without saying so.
    """
    try:
        if sys.platform == "darwin":
            import re
            import subprocess

            out = subprocess.check_output(["vm_stat"], text=True, timeout=5)
            page_size = 4096
            m = re.search(r"page size of (\d+) bytes", out)
            if m:
                page_size = int(m.group(1))
            free_pages = 0
            for key in ("Pages free", "Pages inactive", "Pages speculative"):
                m2 = re.search(rf"{re.escape(key)}:\s+(\d+)\.", out)
                if m2:
                    free_pages += int(m2.group(1))
            return free_pages * page_size
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        return None
    return None


#: Sentinel distinguishing "caller didn't pass available_memory_bytes" (probe the
#: real machine) from "caller explicitly passed None" (skip the memory check).
_MEMORY_UNSET = object()


def training_workers(games, requested=None, *, cpu_count=None, available_memory_bytes=_MEMORY_UNSET):
    """Bound default concurrency; explicit limits remain under operator control.

    Also refuses (raises MemoryHeadroomError) to launch more workers than
    the box's currently-free memory can plausibly hold, reserving
    MEMORY_RESERVE_BYTES for everything else already resident. This is a
    heuristic, not a measured guarantee -- see MemoryHeadroomError's
    docstring for the incident that motivated it. Pass
    available_memory_bytes=None explicitly to skip the memory check
    (e.g. in a sandboxed test environment where memory can't be read).
    """
    if type(games) is not int or games < 1:
        raise ValueError('games must be a positive integer')
    if requested is not None:
        if type(requested) is not int or requested < 1:
            raise ValueError('workers must be a positive integer')
        workers = min(games, requested)
    else:
        available = cpu_count if cpu_count is not None else os.cpu_count()
        workers = min(games, 8, max(1, available or 1))

    mem = (
        _available_memory_bytes()
        if available_memory_bytes is _MEMORY_UNSET
        else available_memory_bytes
    )
    if mem is not None:
        usable = mem - MEMORY_RESERVE_BYTES
        max_workers = max(0, usable // ASSUMED_WORKER_MEMORY_BYTES)
        if workers > max_workers:
            raise MemoryHeadroomError(
                f"refusing to launch {workers} worker(s): {mem / 1e9:.1f} GB free, "
                f"reserving {MEMORY_RESERVE_BYTES / 1e9:.0f} GB for the OS/Docker/other "
                f"jobs already resident leaves headroom for at most {max_workers} worker(s) "
                f"at an assumed {ASSUMED_WORKER_MEMORY_BYTES / 1e9:.0f} GB each. "
                f"Pass --workers {max_workers} or lower, free memory first, or (only if you "
                f"have measured this is safe) pass available_memory_bytes explicitly."
            )
    return workers


def retain_teacher_turn(turn, interval):
    """Teacher capture schedule; interval zero disables resolver retention."""
    if type(interval) is not int or interval < 0:
        raise ValueError('teacher interval must be a nonnegative integer')
    return interval > 0 and (turn == 1 or turn % interval == 0)


def play_game(
    coordinate: str,
    game: gf.GameSpec,
    *,
    work: Path,
    cache_root: Path,
    gamedata_db: Path,
    engine: Path = gf.DEFAULT_ENGINE_BINARY,
    turns: int = 60,
    port: int = 16640,
    advised: bool = False,
    keep_turns: bool = False,
    teacher_interval: int = 5,
    native_debug_level: int | None = None,
    pause: bool = False,
    host_engine: str = "docker",
    province_priors: Path | None = None,
    source_game: Path | None = None,
    resume_memory: Path | None = None,
    snapshot_interval: int = 0,
    snapshot_keep: int = 0,
    strategy_experiment: dict | None = None,
    adviser_config: dict | None = None,
) -> dict:
    retain_teacher_turn(1, teacher_interval)
    t0 = time.perf_counter()
    d = dotmod.load(coordinate)
    from dominions.agent.beliefs import BeliefStore

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    store = BeliefStore(work / "beliefs.sqlite3")
    birth = {
        "install_dir": engine.parent,
        "save_root": work / "client",
        "map_dir": game.map_file.parent,
        "shots": work / "shots",
    }
    from dominions.formats.map_file import stage_assets

    stage_assets(game.map_file, work / "map")
    import shutil

    for preview in game.map_file.parent.glob("*.png"):
        shutil.copy2(preview, work / "map" / preview.name)
    if source_game is None:
        r = lobby.enter(
            d,
            game,
            work=work / "lobby",
            cache_root=cache_root,
            gamedata_db=gamedata_db,
            engine=engine,
            store=store,
            port=port,
            birth=birth,
        )
    else:
        from dominions.arena.source_game import enter as enter_source
        r = enter_source(source_game, nation_file=game.seat_nation,
                         destination=work / "source-copy", gamedata_db=gamedata_db)
        store.set_meta("lobby", {"coordinate": d.coordinate, "nation_file": r.seat.nation_file,
                                "nation_id": r.seat.nation_id, "era": r.seat.era,
                                "source_game": str(source_game), "game_dir": str(r.game_dir)})
    source_turn = None
    if source_game is not None:
        from dominions.formats.decode_2h import read_header

        source_turn = read_header(
            (Path(r.game_dir) / f"{r.seat.nation_file}.trn").read_bytes()
        ).turn
    stage_assets(game.map_file, r.game_dir)
    from dominions.arena.provenance import manifest

    provenance = manifest(
        d,
        r.game_dir,
        engine,
        gamedata_db,
        game.map_file,
        turns=turns,
        mode="deliberate" if advised else "fast",
    )
    if strategy_experiment is not None:
        encoded = json.dumps(strategy_experiment, sort_keys=True, separators=(",", ":"))
        provenance["strategy_experiment"] = {
            "id": strategy_experiment["experiment_id"],
            "arm": strategy_experiment["arm"],
            "sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        }
    if adviser_config is not None:
        provenance["adviser_config"] = dict(adviser_config)
    if source_game is not None:
        provenance["source_game"] = {"path": str(source_game), "hashes": r.source_hashes,
                                     "controller": "harness", "pretender": "preserved from source"}
    priors = None
    if province_priors is not None:
        from dominions.arena.province_prior_config import load as load_priors

        priors, prior_provenance = load_priors(province_priors, provenance["board_id"])
        provenance["province_priors"] = prior_provenance
        for name, prior in priors.items():
            (work / f"{name}_prior.json").write_text(json.dumps(prior, indent=2))
    from dataclasses import asdict

    provenance["game_spec"] = {**asdict(game), "map_file": game.map_file.name}
    provenance['teacher_interval'] = teacher_interval if keep_turns else 0
    (work / "run_manifest.json").write_text(json.dumps(provenance, indent=2))
    # HEADLESS, no Steam: the LINUX binary in a throwaway container. The mac binary links the
    # Steam API and exits non-zero the moment Steam is not running -- which killed two
    # fourteen-turn games on 2026-09-03 ("SteamAPI_Init() failed ... did not locate a running
    # instance of Steam"). The container hosts the same turn in ~2s with no GUI app involved.
    _env_mod = __import__("dominions.gym.env", fromlist=["DockerEngine", "NativeEngine"])
    # `native`: the box's own binary (`--nosteam` for dom6_mac) -- some pool hosts have no
    # Docker. `docker` stays the default where available.
    hosting = (
        _env_mod.NativeEngine(
            install_dir=engine.parent,
            binary=engine.name,
            debug_level=execution_options("training", keep_turns, native_debug_level)[
                "native_debug_level"
            ],
        )
        if host_engine == "native"
        else _env_mod.DockerEngine(install_dir=engine.parent)
    )
    env = dom_gym_env.DominionsGymEnv(
        r.game_dir,
        nation_file=r.seat.nation_file,
        max_turns=turns,
        engine=hosting,
        gamedata_db=gamedata_db,
    )
    env.reset(seed=1)
    # Preserve the setup threshold as explicit provenance for player perception;
    # it is absent from the fog-limited .trn itself.
    install_game_settings(env, game)
    co = dotmod.compose(
        d, env, store_path=work / "beliefs.sqlite3", gamedata_db=gamedata_db,
        advised=advised, adviser_config=adviser_config,
    )
    co.strategy_experiment = dict(strategy_experiment) if strategy_experiment else None
    restored_memory = None
    if source_turn is not None:
        candidate = Path(resume_memory) if resume_memory is not None else Path(r.game_dir) / "resume_memory.json"
        if candidate.exists():
            restored_memory, restored_turn = _load_resume_memory(candidate, source_turn=source_turn)
            co.memory.update(restored_memory)
            provenance["resume_memory"] = {
                "path": str(candidate), "turn": restored_turn,
                "basis": "explicit coordinator memory checkpoint at or before native source turn",
            }
        elif resume_memory is not None:
            raise FileNotFoundError(f"resume memory checkpoint not found: {candidate}")
        # The initial manifest is written before the source copy is opened; persist
        # the validated resume provenance after loading it as well.
        (work / "run_manifest.json").write_text(json.dumps(provenance, indent=2))
    if priors is not None:
        from dominions.arena.province_prior_config import install as install_priors

        install_priors(co.staff, priors, provenance["board_id"])
    rows, orders, turn_seconds = [], [], []
    # REVIEW COPIES (user direction 2026-09-04): with `keep_turns`, every turn's UNSEALED
    # orders file and the turn file it answered are copied out BEFORE sealing and hosting, into
    # `<work>/review/turn_NN/`. The sealed copy the engine consumed is overwritten next host;
    # the unsealed one is what a person reviews, because it is what the harness actually wrote.
    review_dir = work / "review"
    snapshot = None
    if keep_turns:
        import shutil

        def snapshot(observation, ctx, synthesis_result):
            # Teacher-only resolver snapshots never enter the player diary/review.
            if retain_teacher_turn(observation.turn, teacher_interval):
                from dominions.arena.teacher_states import retain

                retain(
                    real_env.game_dir,
                    work / "teacher_states" / f"turn_{observation.turn:03d}",
                    real_env.nation_file,
                )
            dest = review_dir / f"turn_{observation.turn:03d}"
            dest.mkdir(parents=True, exist_ok=True)
            # Hard-link immutable map assets within this run to keep every saved
            # turn self-contained without copying 27MB of artwork per turn.
            import os

            for asset in (work / "map").rglob("*"):
                if not asset.is_file():
                    continue
                target = dest / asset.relative_to(work / "map")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    os.link(asset, target)
            for suffix in (".2h", ".trn"):
                src = Path(real_env.game_dir) / f"{real_env.nation_file}{suffix}"
                if src.exists():
                    shutil.copy2(src, dest / src.name)
            (dest / "synthesis.json").write_text(
                json.dumps(
                    {
                        "applied": [
                            {"method": o.method, "commander": o.commander_iid, "args": o.args}
                            for o in synthesis_result.applied
                        ],
                        "rejected": [
                            {"method": o.method, "commander": o.commander_iid, "why": why}
                            for o, why in synthesis_result.rejected
                        ],
                    },
                    indent=1,
                    default=str,
                )
            )
            from dominions.arena.diary import write_decision

            write_decision(dest, observation, ctx, synthesis_result)
            if not pause:
                return True  # review mode: a copy, not a pause
            # OBSERVED MODE: the same page observed_play shows, then wait for a person.
            from dominions.arena.observed_play import review_text, reviewer_verdict

            text = review_text(observation, ctx, synthesis_result, co.store)
            (dest / "review.md").write_text(text)
            print(text, flush=True)
            return reviewer_verdict()   # fails closed without a person at the terminal

    real_env = env._env
    terminated = truncated = False
    stopped_by_reviewer = None
    while not (terminated or truncated):
        t1 = time.perf_counter()
        try:
            _, reward, terminated, truncated, info = co.play_turn(before_submit=snapshot)
        except (TurnNotSubmitted, NoReviewer) as exc:
            # THE REVIEWER SAID NO (or was not there). Save the turn marked UNFINISHED -- every
            # order present, seal valid, not offered as complete -- and stop. Not a failure.
            from dominions.formats import seal_2h
            orders_path = Path(real_env.game_dir) / f"{real_env.nation_file}.2h"
            if orders_path.exists():
                orders_path.write_bytes(seal_2h.mark_unfinished(orders_path.read_bytes()))
            stopped_by_reviewer = f"{type(exc).__name__}: {exc}"
            print(f"stopped: {stopped_by_reviewer}; orders saved unfinished in {orders_path}", flush=True)
            break
        except Exception as exc:  # noqa: BLE001 -- saved, then re-raised: a failure without its inputs cannot be fixed
            _save_failure(real_env, work, exc)
            raise
        turn_seconds.append(time.perf_counter() - t1)
        ctx = info["turn_context"]
        syn = info["synthesis"]
        _write_resume_memory(work / "resume_memory.json", co.memory, co.history[-1].turn)
        applied_actions = [
            {"method": order.method, "commander_iid": order.commander_iid,
             "args": order.args} for order in syn.applied
        ]
        action_hash = hashlib.sha256(json.dumps(
            applied_actions, sort_keys=True, separators=(",", ":"), default=str
        ).encode()).hexdigest()
        orders.append(
            {
                "applied": len(syn.applied),
                "rejected": len(syn.rejected),
                "action_sha256": action_hash,
                "route": ctx.features.get("trajectory", {}).get("route"),
                "military": next(
                    (
                        lr.stance
                        for lane, lr in ctx.lane_results.items()
                        if lane.value == "military"
                    ),
                    None,
                ),
            }
        )
        obs = env._env.observe()
        if keep_turns:
            from dominions.agent.perception import perceive
            from dominions.arena.diary import attach_outcome

            policy_obs = perceive(
                Path(real_env.game_dir) / f"{real_env.nation_file}.trn",
                gamedata_db,
                r.seat.nation_id,
                r.seat.nation_file,
                game_settings=getattr(real_env, "game_settings", None),
            )
            saved = sorted(review_dir.glob("turn_*/diary.json"))
            if saved:
                retain_native_debug(real_env.game_dir, saved[-1].parent)
                from dominions.arena.battle_setup import retain
                from dominions.formats.decode_2h import hp_by_type_from_db

                # Compare the exact host input with the player's returned report.
                submitted = Path(real_env.game_dir) / "host_input" / f"{real_env.nation_file}.2h"
                setup = retain(
                    saved[-1].parent,
                    submitted,
                    Path(real_env.game_dir) / f"{real_env.nation_file}.trn",
                    hp_by_type_from_db(Path(gamedata_db)),
                    r.seat.nation_id,
                )
                attach_outcome(
                    saved[-1].parent,
                    policy_obs,
                    terminated=terminated,
                    truncated=truncated,
                    reward=reward,
                    battle_setup=setup,
                )
        if game_snapshot.due(obs.turn, snapshot_interval):
            # A PLAYABLE COPY EVERY N TURNS (user direction 2026-09-16: "save snapshots of the
            # game so I can review them in the game as a user"). The live save lives in a
            # throwaway temp directory; this is the durable copy a real client can host.
            snap = work / "snapshots" / f"turn_{obs.turn:03d}"
            if not snap.exists():
                game_snapshot.retain(real_env.game_dir, snap, real_env.nation_file)
                game_snapshot.prune(work / "snapshots", snapshot_keep)
        mine = co.store.latest("belief_provinces", nation=r.seat.nation_id)
        rows.append(
            {
                "turn": obs.turn,
                "provinces_known": mine["count_known"] if mine else None,
                "reward": reward,
                # OUR nation's numbers off the score page (it lists every nation): the turn-12 goal
                # (forts) and the teacher distance (arena/teacher) read these
                "forts": _our_scores(obs.scores, r.seat.nation_file).get("forts"),
                "scores": _our_scores(obs.scores, r.seat.nation_file),
                "all_nation_scores": all_nation_scores(obs.scores),
                "rejected_why": [why for _, why in syn.rejected][:3],
            }
        )
    game_dir = Path(env._work_dir)
    last = env._env.observe()
    from dominions.agent.perception import perceive

    # The turn file's score rows are a SNAPSHOT (turn_index 0-1 at engine turn 8, measured
    # 2026-09-04) and reported an army of 26 for a nation the god view showed extinguished.
    # A game's final standing is the EVALUATOR's label, and the evaluator reads the score dump.
    god = last.scores or {}
    display = env_mod._nation_display_name(r.seat.nation_file)
    if god:
        final = {
            key.lower().replace(" ", "_"): (table or {}).get(display) for key, table in god.items()
        }
        final["source"] = "scoredump"
    else:
        final = dict(
            perceive(
                game_dir / f"{r.seat.nation_file}.trn", gamedata_db, r.seat.nation_id,
                game_settings=getattr(real_env, "game_settings", None),
            ).nation_scores.get(r.seat.nation_id, {})
        )
        final["source"] = "trn_rows_stale"
    # OUR army in gold, EXACT: every unit of ours in the final turn file at its composite cost
    # (gold + resources + recruit points + gems + a commander point) -- the score graph's army
    # line counts heads, and heads are only an average (agent/value.GOLD_PER['army_size'])
    try:
        from dominions.agent.recruit_mix import army_value, unit_costs

        obs_final = perceive(game_dir / f"{r.seat.nation_file}.trn", gamedata_db, r.seat.nation_id)
        counts: dict[int, int] = {}
        for u in obs_final.units:
            if u.get("nation") == r.seat.nation_id:
                counts[u["type_id"]] = counts.get(u["type_id"], 0) + 1
        final["army_gold"] = round(army_value(counts, unit_costs(gamedata_db)), 1)
    except Exception as exc:  # noqa: BLE001 -- a label, never a reason to lose the game's summary
        final["army_gold_error"] = str(exc)[:120]
    winner_evidence = None
    winner_evidence_error = None
    if keep_turns and rows and (terminated or truncated):
        try:
            from dominions.arena.terminal_winner import for_game

            winner_evidence = for_game(
                review_dir,
                game_dir / f"{r.seat.nation_file}.trn",
                expected_turn=rows[-1]["turn"],
                game=game,
                gamedata_db=gamedata_db,
            )
        except Exception as exc:  # noqa: BLE001 -- retain the original terminal verdict on evidence failure
            winner_evidence_error = str(exc)[:240]
    if winner_evidence is not None:
        # An authenticated resolver victory supersedes simultaneous turn-cap flags.
        terminated, truncated = True, False
    why, winner = end_reason(
        terminated,
        truncated,
        final,
        r.seat.nation_id,
        game_dir,
        rows[-1]["turn"] if rows else 0,
        len(rows),
        r.seat.nation_file,
        game_over=getattr(real_env, "game_over", False),
        eliminated=real_env._eliminated(),
    )
    if winner_evidence is not None:
        winner = winner_evidence["winner"]
        why = (
            f"native resolver declared nation {winner} ({winner_evidence['native_name']}) "
            f"winner at engine turn {winner_evidence['final_turn']} after {len(rows)} hosts"
        )
    outcome_status = classify_outcome(
        terminated=terminated,
        truncated=truncated,
        winner=winner,
        nation=r.seat.nation_id,
        eliminated=real_env._eliminated()
        if winner_evidence is None
        else winner != r.seat.nation_id,
    )
    summary = {
        "coordinate": coordinate,
        "board_id": provenance["board_id"],
        "provenance": provenance,
        "turns": len(rows),
        "terminated": terminated,
        "truncated": truncated,
        "why": f"stopped by the reviewer: {stopped_by_reviewer}" if stopped_by_reviewer else why,
        "stopped_by_reviewer": stopped_by_reviewer,
        "winner": winner,
        "winner_evidence": winner_evidence,
        "winner_evidence_error": winner_evidence_error,
        "won": outcome_status == "win",
        "outcome_status": outcome_status,
        "outcome_label_valid": outcome_status in ("win", "loss"),
        "final_scores": final,
        "provinces_by_turn": [x["provinces_known"] for x in rows],
        "forts_by_turn": [x.get("forts") for x in rows],
        "scores_by_turn": [x.get("scores") for x in rows],
        "all_nation_scores_by_turn": [
            {"turn": x["turn"], "nations": x["all_nation_scores"]} for x in rows
        ],
        "all_nation_scores_visibility": "evaluator-only scoredump; never current policy input",
        "orders": orders,
        "seconds": round(time.perf_counter() - t0, 1),
        "turn_seconds_mean": round(sum(turn_seconds) / max(1, len(turn_seconds)), 2),
        "game_dir": str(game_dir),
        "final_turn": last.turn,
        "work": str(work),
    }
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    # the game as a document another model can read: what was seen, believed, decided and why
    from dominions.arena import transcript as _transcript

    played = _transcript.turns(work / "beliefs.sqlite3")
    (work / "transcript.md").write_text(
        _transcript.to_markdown(played, title=f"{coordinate} on {game.name}")
    )
    (work / "transcript.jsonl").write_text("\n".join(json.dumps(t, default=str) for t in played))
    env._cleanup_work_dir = lambda: None  # keep the game dir for the post-game grader
    env.close()  # the working copy: 9,700 of them sat in /tmp (2026-09-05)
    return summary


def outcome_metrics(results):
    """Win rate uses authoritative labels only; absent labels are not losses."""
    labeled = [
        r
        for r in results
        if r.get("outcome_label_valid") is True and r.get("outcome_status") in ("win", "loss")
    ]
    wins = sum(r["outcome_status"] == "win" for r in labeled)
    metrics = {
        "games_labeled": len(labeled),
        "wins_labeled": wins,
        "losses_labeled": len(labeled) - wins,
    }
    if labeled:
        metrics["win_rate"] = wins / len(labeled)
    return metrics


def classify_outcome(*, terminated, truncated, winner, nation, eliminated):
    """Only authoritative terminal evidence supplies a supervised win/loss label."""
    if terminated and eliminated:
        return "loss"
    if truncated:
        return "truncated"
    if terminated and winner is not None:
        return "win" if winner == nation else "loss"
    return "winner_unknown" if terminated else "incomplete"


def end_reason(
    terminated: bool,
    truncated: bool,
    final: dict,
    nation_id: int,
    game_dir: Path,
    engine_turn: int,
    hosts: int,
    nation_file: str,
    game_over: bool = False,
    eliminated: bool = False,
) -> tuple[str, int | None]:
    """Why the game ended, from the gym's OWN verdict first.

    Measured 2026-09-04: six training games ended by the gym's elimination check (zero
    provinces) or the turn cap, and every one was reported as "stalled (seat status 1)"
    because the runner asked a statusdump written at game creation. A lost game and a
    stuck engine are different findings -- one is play quality, the other is a harness
    fault -- and the label is the only thing a batch summary carries.
    """
    provinces = (final or {}).get("provinces")
    if terminated:
        if eliminated:
            return (
                f"eliminated at engine turn {engine_turn} after {hosts} hosts (status dump: out of the game)",
                None,
            )
        if game_over:
            # the engine declared the game over (the Cataclysm's winner) with us still standing:
            # we survived it, and the winner is whoever holds the thrones -- not decoded from the
            # score dump yet, so no winner is claimed (stated, not guessed)
            return (
                f"game over at engine turn {engine_turn} after {hosts} hosts: the engine stopped hosting, we were standing",
                None,
            )
        from dominions.formats.state_reader import read_statusdump

        status_path = Path(game_dir) / "statusdump.txt"
        if status_path.exists():
            status = read_statusdump(status_path)
            nations = status.get("nations", [])
            alive = [n["id"] for n in nations if n.get("player_kind", 0) > 0]
            # the status sign alone is not elimination: it goes negative for our seat in any
            # finished game, a rival's throne victory included (gym.env.eliminated_in_dumps)
            from dominions.gym.env import eliminated_in_dumps

            if eliminated_in_dumps(Path(game_dir), nation_id, nation_file):
                return f"eliminated at engine turn {engine_turn} (status dump)", None
            # A dump retained from setup cannot establish a terminal winner.
            # No assumed pre/post-host calendar offset supplies positive labels.
            if alive == [nation_id] and status.get("turn") == engine_turn:
                return (
                    f"finished at engine turn {engine_turn} after {hosts} hosts: sole survivor",
                    nation_id,
                )
        return f"terminated at engine turn {engine_turn}: winner unverified", None
    if truncated:
        return (
            f"truncated at the turn cap ({hosts} hosts, engine turn {engine_turn}, {provinces} provinces)",
            None,
        )
    return _why_stopped(game_dir, engine_turn, hosts, nation_file)


def pin_threads() -> int:
    """Limit every native thread pool already loaded in this process to one thread.

    The environment variables above only govern pools created AFTER they are set; a forked
    worker inherits pools the parent already opened. `threadpoolctl` reaches those. Returns the
    number of pools it limited, so a test can prove it did something."""
    import resource

    from threadpoolctl import threadpool_info, threadpool_limits

    # Long native-game workers inherit a low macOS soft limit (often 256).
    # Reserve bounded descriptor headroom without lowering an existing limit.
    # This mitigates exhaustion; it does not establish that all handles close.
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = 4096 if hard == resource.RLIM_INFINITY else min(4096, hard)
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (OSError, ValueError):
        pass

    threadpool_limits(limits=1)
    return len(threadpool_info())


def all_nation_scores(raw):
    """Transpose evaluator score tables without dropping opponents or inventing zeros."""
    nations = {}
    for metric, values in (raw or {}).items():
        key = metric.lower().replace(" ", "_")
        for nation, value in (values or {}).items():
            nations.setdefault(nation, {})[key] = value
    return nations


def _our_scores(raw: dict | None, nation_file: str) -> dict:
    from dominions.arena.teacher import our_scores
    from dominions.gym.env import _nation_display_name

    return our_scores(raw or {}, _nation_display_name(nation_file))


def _save_failure(real_env, work: Path, exc: Exception) -> Path:
    """Copy the game's files (orders as submitted, turn file, god view, dumps) beside the
    ledger so a host failure can be REPRODUCED. Measured 2026-09-04: five of twenty-four
    games died on an engine dialog and the temp game dir was gone before anyone could look."""
    import shutil

    try:
        turn = real_env.observe().turn
    except Exception:  # noqa: BLE001
        turn = 0
    dest = Path(work) / f"failure_turn_{turn:03d}"
    dest.mkdir(parents=True, exist_ok=True)
    src = Path(real_env.game_dir)
    for name in (
        f"{real_env.nation_file}.2h",
        f"{real_env.nation_file}.trn",
        "ftherlnd",
        "ftherlnd.prehost",
        "statusdump.txt",
        "scores.html",
    ):
        if (src / name).exists():
            shutil.copy2(src / name, dest / name)
    for snapshot in ("host_input", "host_attempts", "rebuild_input"):
        if (src / snapshot).is_dir():
            shutil.copytree(src / snapshot, dest / snapshot, dirs_exist_ok=True)
    for asset in (Path(work) / "map").rglob("*"):
        if asset.is_file():
            target = dest / asset.relative_to(Path(work) / "map")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(asset, target)
    (dest / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
    return dest


def _one(args):
    pin_threads()
    coord, game_kw, work, cache, gamedata, turns, port, mode, engine, host_engine, *extra = args
    options = execution_options(
        mode, bool(extra and extra[0]), extra[2] if len(extra) > 2 else None
    )
    options["province_priors"] = Path(extra[1]) if len(extra) > 1 and extra[1] else None
    options['teacher_interval'] = extra[3] if len(extra) > 3 else 5
    options['snapshot_interval'] = extra[5] if len(extra) > 5 else 0
    options['snapshot_keep'] = extra[6] if len(extra) > 6 else 0
    options['strategy_experiment'] = extra[7] if len(extra) > 7 else None
    options['adviser_config'] = extra[8] if len(extra) > 8 else None
    game = gf.GameSpec(**game_kw)
    try:
        from dominions.arena.diagnostics import worker_stacks
        from dominions.arena.provenance import require_runtime, runtime_id
        runtime_root = Path(__file__).resolve().parents[1]
        expected_runtime = extra[4] if len(extra) > 4 else None
        if expected_runtime is not None:
            require_runtime(runtime_root, expected_runtime)

        with worker_stacks(work):
            result = play_game(
                coord,
                game,
                work=Path(work),
                cache_root=Path(cache),
                gamedata_db=Path(gamedata),
                turns=turns,
                port=port,
                engine=Path(engine),
                host_engine=host_engine,
                **options,
            )
        if expected_runtime is not None:
            result['campaign_runtime_expected'] = expected_runtime
            result['campaign_runtime_final'] = runtime_id(runtime_root)
            result['campaign_runtime_stable'] = result['campaign_runtime_final'] == expected_runtime
            Path(work).mkdir(parents=True, exist_ok=True)
            (Path(work) / 'campaign_runtime.json').write_text(json.dumps(
                {k: result[k] for k in ('campaign_runtime_expected', 'campaign_runtime_final',
                                       'campaign_runtime_stable')}, indent=2))
        return result
    except Exception as e:  # noqa: BLE001 -- one game's failure is a row, the campaign continues loudly
        import traceback

        from dominions.arena.provenance import setup_id

        work = Path(work)
        work.mkdir(parents=True, exist_ok=True)
        (work / "traceback.txt").write_text(traceback.format_exc())
        path = work / "run_manifest.json"
        provenance = json.loads(path.read_text()) if path.exists() else {}
        return {
            "coordinate": coord,
            "failed": repr(e),
            "work": str(work),
            "won": False,
            "terminated": False,
            "outcome_status": "error",
            "outcome_label_valid": False,
            "board_id": provenance.get("board_id") or setup_id(game_kw),
            "provenance": provenance,
        }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--province-priors",
        type=Path,
        help="directory with income.json and sites.json; training-board overlap is refused",
    )
    ap.add_argument(
        "--coordinate",
        default=None,
        help="a dot coordinate; default = the latest composable dot (agent/dot.latest)",
    )
    ap.add_argument(
        "--ai-difficulty",
        choices=sorted(gf.DIFFICULTY_FLAGS),
        default=None,
        help="override all benchmark AI strengths; default preserves pinned settings",
    )
    ap.add_argument("--opponent-selection", choices=("random", "fixed"), default="random",
                    help="random lineups for broad evaluations/training; fixed for benchmark diagnostics")
    ap.add_argument("--lineup-seed", type=int, default=0,
                    help="reproducible opponent sampling only; does not seed native combat")
    ap.add_argument("--sampling-split", choices=("train", "validation", "test"), default="train")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--turns", type=int, default=200)
    # Training defaults to no cataclysm; timed games require an explicit opt-in.
    ap.add_argument(
        "--cataclysm",
        type=int,
        default=0,
        help="cataclysm start turn; 0 disables it (training default)",
    )
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel games (default: up to 8, bounded by CPUs and game count)")
    ap.add_argument(
        "--map", type=Path, default=None, help="override the pinned Biddyn four-player benchmark"
    )
    ap.add_argument(
        "--keep-turns", action="store_true", help="save reviewable turns without enabling the LLM"
    )
    # A PLAYABLE COPY OF THE GAME, PERIODICALLY (user direction 2026-09-16). Default 0: a
    # training batch's behaviour and speed are unchanged unless the copies are asked for.
    ap.add_argument('--snapshot-interval', type=int, default=0,
                    help='save the real native save every N turns into <work>/g<NNN>/snapshots/'
                         'turn_NNN, for a tcpserver + the Dominions client to open; 0 disables it')
    ap.add_argument('--snapshot-keep', type=int, default=0,
                    help='with --snapshot-interval: keep only the N newest snapshots; 0 keeps all '
                         '(a snapshot is about 2MB: the board files are hard links)')
    ap.add_argument('--teacher-interval', type=int, default=5,
                    help='with --keep-turns: teacher resolver snapshot interval; 1 every turn, 0 disabled')
    ap.add_argument(
        "--native-debug-level",
        type=int,
        choices=range(4),
        default=None,
        help="native host logging, independent of turn archives; default 3 with archives, otherwise 0",
    )
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--strategy-experiment", type=Path,
                    help="JSON experiment arm injected into each turn's strategy portfolio")
    ap.add_argument("--strategy-finding", type=Path,
                    help="confirmed study finding for this pinned dot coordinate")
    ap.add_argument("--adviser-config", type=Path,
                    help="JSON model endpoint/model/timeout used only in review or observed mode")
    ap.add_argument("--gamedata", type=Path, default=GAMEDATA)
    ap.add_argument("--run-name", default=None)
    ap.add_argument(
        "--tracking",
        choices=("local", "mlflow"),
        default="local",
        help="local: durable journal without network; mlflow: also mirror synchronously to the tracker",
    )
    ap.add_argument(
        "--engine",
        type=Path,
        default=gf.DEFAULT_ENGINE_BINARY,
        help="the engine binary (creates games; hosts them when --host-engine native)",
    )
    ap.add_argument("--host-engine", choices=("docker", "native"), default="docker")
    ap.add_argument(
        "--cache-root",
        type=Path,
        default=None,
        help="where warm boards live (default <work>/cache). SHARE IT across batches: board creation is NOT "
        "deterministic (two caches gave two different h000, measured 2026-09-05), so parent, child, "
        "confirmation and teacher must draw the same board from the same cache",
    )
    ap.add_argument(
        "--game-offset",
        type=int,
        default=0,
        help="first board index: game i plays board h{offset+i}. Lets one batch of boards be split across "
        "the pool and merged, so a trial is bound by the pool, not one box",
    )
    ap.add_argument(
        "--port-base",
        type=int,
        default=16800,
        help="lobby port for game 0; game i uses port-base+i. Two batches on one box need two ranges "
        "(three A/B batches on the default range all died with 'bind: Address already in use', 2026-09-04)",
    )
    # TWO WAYS TO RUN. Default OFF: fast mode is the RL and mass-testing path and must make no
    # network call. `--advised` is one game at a time with the local model advising strategy.
    ap.add_argument(
        "--mode",
        choices=sorted(MODES),
        default="training",
        help="training: headless, no language model, parallel (the RL path). "
        "observed: model advises, pause before sealing every turn. "
        "review: model advises, play through, keep every unsealed turn for review.",
    )
    a = ap.parse_args(argv)
    if a.strategy_experiment is not None and a.strategy_finding is not None:
        ap.error("choose either an experimental arm or a confirmed strategy finding")
    strategy_experiment = None
    if a.strategy_experiment is not None:
        from dominions.agent.strategy_portfolio import ResearchBinding
        strategy_experiment = json.loads(a.strategy_experiment.read_text())
        # Turn is bound to the observed native turn by Coordinator, not the file.
        binding = ResearchBinding.from_mapping({**strategy_experiment, "turn": 0}, turn=0)
        strategy_experiment = {
            **{key: value for key, value in strategy_experiment.items()
               if key not in {"turn", "id"}},
            "experiment_id": binding.experiment_id,
        }
    if a.strategy_finding is not None:
        if a.coordinate is None:
            ap.error("--strategy-finding requires an explicit pinned --coordinate")
        from dominions.arena.strategy_research import load_confirmed_finding
        strategy_experiment = load_confirmed_finding(
            a.strategy_finding, coordinate=a.coordinate)
    adviser_config = None
    if a.adviser_config is not None:
        adviser_config = json.loads(a.adviser_config.read_text())
        if a.mode == "training":
            ap.error("--adviser-config requires review or observed mode")
        if (not isinstance(adviser_config, dict)
                or set(adviser_config) - {"url", "model", "timeout"}):
            ap.error("adviser config permits only url, model and timeout")
    try:
        a.workers = training_workers(a.games, a.workers)
    except ValueError as exc:
        ap.error(str(exc))
    if a.coordinate is None:
        a.coordinate = dotmod.latest().coordinate
        print(f"  --coordinate not given: running the latest composable dot, {a.coordinate}")
    # ONE GAME AT A TIME WHEN ADVISED. The local model serves one request at a time; eight
    # workers would queue behind each other and each turn would wait on the queue, not on the
    # game. This is also the honest shape of deliberate mode: a live seat, not a batch.
    if MODES[a.mode]["advised"] and a.workers != 1:
        print(
            f"  --mode {a.mode}: forcing workers 1 (was {a.workers}); the local model serves one call at a time"
        )
        a.workers = 1
    if MODES[a.mode]["pause"] and a.games != 1:
        print(
            f"  --mode observed: forcing games 1 (was {a.games}); a person reviews one game at a time"
        )
        a.games = 1
    from dominions.arena import benchmark

    a.map = a.map or benchmark.map_path()
    opponents = benchmark.opponents(a.ai_difficulty)
    from dominions.arena.provenance import runtime_id
    expected_runtime = runtime_id(Path(__file__).resolve().parents[1])
    cache_root = a.cache_root or (a.work / "cache")
    if a.opponent_selection == "random":
        cache_root = cache_root / "random-ma-v1" / a.sampling_split / str(a.lineup_seed)
    a.work.mkdir(parents=True, exist_ok=True)
    (a.work / "sampling.json").write_text(json.dumps({
        "selection": a.opponent_selection, "seed": a.lineup_seed, "split": a.sampling_split,
        "game_offset": a.game_offset, "games": a.games, "cache_root": str(cache_root),
        "scope": "opponent lineup schedule; native hosting randomness is not seeded",
    }, indent=2))
    jobs = []
    for j in range(a.games):
        i = a.game_offset + j
        selected = (benchmark.random_opponents(a.ai_difficulty or "easy", seed=a.lineup_seed,
                    game_index=i, split=a.sampling_split)
                    if a.opponent_selection == "random" else opponents)
        kw = {
            "map_file": a.map,
            "seat_nation": "mid_ulm",
            "opponents": selected,
            "era": 2,
            "name": f"h{i:03d}",
            "extra_args": benchmark.engine_args(a.cataclysm),
        }
        jobs.append(
            (
                a.coordinate,
                kw,
                a.work / f"g{i:03d}",
                cache_root,
                a.gamedata,
                a.turns,
                a.port_base + i,
                a.mode,
                str(a.engine),
                a.host_engine,
                a.keep_turns,
                str(a.province_priors) if a.province_priors else None,
                a.native_debug_level,
                a.teacher_interval,
                expected_runtime,
                a.snapshot_interval,
                a.snapshot_keep,
                strategy_experiment,
                adviser_config,
            )
        )
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from dominions.arena.tracking import start_run

    results = []
    with start_run(
        a.work,
        tracking=a.tracking,
        experiment="dominions-harness",
        run_name=a.run_name or f"harness_{a.coordinate}",
        params={
            "coordinate": a.coordinate,
            "games": a.games,
            "workers": a.workers,
            "turns": a.turns,
            "map": a.map.name,
            "ai_difficulty": a.ai_difficulty or ("easy" if a.opponent_selection == "random" else "benchmark"),
            "opponent_selection": a.opponent_selection,
            "lineup_seed": a.lineup_seed,
            "sampling_split": a.sampling_split,
            "mode": a.mode,
            **execution_options(a.mode, a.keep_turns, a.native_debug_level),
            "host_engine": a.host_engine,
            "teacher_interval": a.teacher_interval,
            "snapshot_interval": a.snapshot_interval,
            "snapshot_keep": a.snapshot_keep,
            "strategy_experiment": (strategy_experiment or {}).get("experiment_id"),
            "adviser_model": (adviser_config or {}).get("model"),
        },
        tags={"division": "dominions", "stage": "harness-play", "mode": a.mode},
    ) as run:
        from contextlib import nullcontext

        pool_cm = nullcontext() if runs_in_process(a.mode) else Pool(a.workers, initializer=pin_threads)
        with pool_cm as pool:
            stream = map(_one, jobs) if pool is None else pool.imap_unordered(_one, jobs)
            for i, s in enumerate(stream):
                results.append(s)
                a.work.mkdir(parents=True, exist_ok=True)
                partial = a.work / "results.partial.json"
                partial.write_text(json.dumps(results, indent=1))
                partial.replace(a.work / "results.json")
                done = [x for x in results if "failed" not in x]
                if done:
                    run.log_metrics(
                        {
                            "games_done": len(results),
                            "failed": len(results) - len(done),
                            **outcome_metrics(results),
                            "completion_rate": len(done) / len(results),
                            "provinces_final_mean": sum(
                                (x["final_scores"].get("provinces") or 0) for x in done
                            )
                            / len(done),
                            "turn_seconds_mean": sum(x["turn_seconds_mean"] for x in done)
                            / len(done),
                        },
                        step=i,
                    )
                print(
                    json.dumps(
                        {
                            k: s.get(k)
                            for k in ("coordinate", "turns", "won", "why", "seconds", "failed")
                        }
                    ),
                    flush=True,
                )
        results.sort(key=lambda r: (r.get("board_id", ""), r.get("work", "")))
        a.work.mkdir(parents=True, exist_ok=True)
        (a.work / "results.json").write_text(json.dumps(results, indent=1))
        run.log_artifact(str(a.work / "results.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
