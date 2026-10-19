#!/usr/bin/env python3
"""The self-play data-generation loop: play many Dominions 6 games in parallel and
write every turn to a columnar dataset, tracked in MLflow.

Plain-English intent. One game is `DominionsGymEnv` driven turn by turn by a
`Policy` (`gym/policy.py`) until it ends. This file adds three things on top:

- **one episode** (`generate_episode`) -- reset, then policy -> step in a loop,
  collecting a `Transition` per turn.
- **many episodes, in parallel** (`SelfPlayRun`) -- reuses `gym/batch.py`'s proven
  packing (one hosted game per worker, a thread pool, because hosting is a
  subprocess call that releases the GIL) to run many episodes at once and stream
  their transitions straight to a parquet file, so a long run's memory stays bounded
  by one episode's transitions, not the whole dataset.
- **provenance and tracking** -- every run's dataset is paired with a
  `gym/substrate.py` manifest (substrate hash + engine SHA), and the whole run is
  logged through the lab's shared `scripts/te_mlflow.py` helper (mandatory per
  `documents/architecture-review.md` finding #3), gated off automatically under
  pytest / `TE_MLFLOW=off` so tests never touch the network.

Reproducibility (documents/architecture-review.md 4.7-4.8): an episode's engine-side
turn resolution is real-engine-stochastic and NOT captured here (a documented,
known limitation -- finding #5). What IS fully reproducible is the POLICY's half of
the interaction: every episode gets its own deterministically-seeded policy
instance, derived as `base_seed + episode_index`, independent of how many worker
threads run concurrently or in what order they finish. Against a deterministic
engine (the real one, replayed with the same seed, or the fake engine tests use)
this makes a whole run's dataset byte-identical run to run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from dominions.gym import env as env_mod
from dominions.gym import gym_env
from dominions.gym import substrate as substrate_mod
from dominions.gym.policy import Policy, RandomPolicy

# -- transitions --------------------------------------------------------------------


@dataclass
class Transition:
    """One turn: the observation the policy saw, the action it took, and what came
    of it. `obs`/`next_obs` are the fixed-shape encoded tensors `gym.encode.encode`
    produces (not the raw dict) -- what a training pipeline actually consumes."""

    episode_id: str
    turn: int
    obs: dict
    action: dict
    reward: float
    next_obs: dict
    terminated: bool
    truncated: bool
    info: dict = field(default_factory=dict)


def generate_episode(env: "gym_env.DominionsGymEnv", policy: Policy,
                      max_turns: int | None = None, episode_id: str | None = None,
                      seed: int | None = None) -> list[Transition]:
    """Play one game start to finish: `reset()`, then policy -> `step()` in a loop,
    collecting one `Transition` per turn, until the env reports `terminated` or
    `truncated` -- or, as a hard backstop independent of the env's own `max_turns`,
    `max_turns` steps have been taken here.

    Records the episode's seed and substrate (from `reset()`'s info dict) onto every
    transition, and -- on the transition that ends the episode by TERMINATION (not
    truncation) -- whether this nation was the sole survivor (`"won"`), so a
    downstream reader can compute a win rate without re-deriving it from raw scores.
    """
    episode_id = episode_id or uuid.uuid4().hex
    encoded_obs, info = env.reset(seed=seed)
    substrate_str = info.get("substrate")
    seed_val = info.get("seed")

    transitions: list[Transition] = []
    turn = 0
    terminated = truncated = False
    while not (terminated or truncated) and (max_turns is None or turn < max_turns):
        action_mask = info["action_mask"]
        raw_obs = info["raw_observation"]
        if isinstance(policy, RandomPolicy):
            action = policy(raw_obs, action_mask, build_candidates=env.build_candidates())
        else:
            action = policy(raw_obs, action_mask)

        next_encoded, reward, terminated, truncated, next_info = env.step(action)

        won = _is_win(env) if terminated else None
        transitions.append(Transition(
            episode_id=episode_id, turn=turn, obs=encoded_obs, action=dict(action),
            reward=float(reward), next_obs=next_encoded, terminated=bool(terminated),
            truncated=bool(truncated),
            info={"substrate": substrate_str, "seed": seed_val, "won": won},
        ))
        encoded_obs, info = next_encoded, next_info
        turn += 1
    return transitions


def _is_win(env: "gym_env.DominionsGymEnv", raw_obs=None) -> bool | None:
    """True only when the episode ended because this nation is the SOLE SURVIVOR,
    distinguishing that from the other way an episode terminates -- elimination.
    Mirrors `DominionsGymEnv._terminated`'s own definition of the two cases.

    Reads the engine status dump through the ENV, never through the policy's observation.
    A negative ``player_kind`` is an engine-confirmed elimination; exactly one positive
    player is an engine-confirmed win. Missing or contradictory status evidence is
    explicitly unresolved rather than inferred from the province score, which can remain
    positive after elimination while stale state is still visible to the evaluator.
    """
    status = getattr(env._env.observe(), "status", None)
    nations = status.get("nations") if isinstance(status, dict) else None
    if not isinstance(nations, list):
        return None
    ours = next((row for row in nations
                 if isinstance(row, dict) and row.get("id") == env._env.nation_id), None)
    if ours is None or type(ours.get("player_kind")) is not int:
        return None
    if ours["player_kind"] < 0:
        return False
    # Unknown or duplicate opponent records cannot establish sole survival.
    if (any(not isinstance(row, dict) or type(row.get('id')) is not int
            or type(row.get('player_kind')) is not int for row in nations)
            or len({row['id'] for row in nations}) != len(nations)):
        return None
    alive = [row for row in nations
             if isinstance(row, dict) and type(row.get("player_kind")) is int
             and row["player_kind"] > 0]
    return True if len(alive) == 1 and ours["player_kind"] > 0 else None


# -- one worker's episode -----------------------------------------------------------


@dataclass
class EpisodeSummary:
    episode_id: str
    turns: int
    total_reward: float
    win: bool | None
    terminated: bool
    truncated: bool


def _run_one_episode(index: int, substrate: Path, nation_file: str, engine,
                      gamedata_db: Path | None, obs_version: int, max_turns: int,
                      policy: Policy, base_seed: int) -> tuple[list[Transition], EpisodeSummary]:
    """Build one fresh `DominionsGymEnv` and play one episode. Called from a worker
    thread in `SelfPlayRun.run` -- everything it touches (the env instance, the
    per-episode policy) is local to this call, so concurrent workers share no
    mutable state except `engine` (stateless: it only runs a subprocess per call)."""
    episode_id = f"ep{index:06d}"
    episode_seed = base_seed + index
    episode_policy = policy.seeded(episode_seed) if hasattr(policy, "seeded") else policy

    env = gym_env.DominionsGymEnv(
        substrate, nation_file=nation_file, max_turns=max_turns, engine=engine,
        obs_version=obs_version, gamedata_db=gamedata_db)
    try:
        transitions = generate_episode(
            env, episode_policy, max_turns=max_turns, episode_id=episode_id, seed=episode_seed)
    finally:
        env.close()

    total_reward = sum(t.reward for t in transitions)
    last = transitions[-1] if transitions else None
    summary = EpisodeSummary(
        episode_id=episode_id, turns=len(transitions), total_reward=total_reward,
        win=last.info.get("won") if last else None,
        terminated=bool(last.terminated) if last else False,
        truncated=bool(last.truncated) if last else False,
    )
    return transitions, summary


# -- the parquet dataset schema ------------------------------------------------------

#: One row per turn. `obs_*`/`next_obs_*` are the flattened `gym.encode.encode`
#: tensors -- `obs_units` is `MAX_UNITS * len(UNIT_FEATURES)` float32s in row-major
#: order (a fixed length for a given `obs_version`, so a reader can `reshape` it back
#: with no extra bookkeeping). `done` is the convenience OR of `terminated`/`truncated`.
_SCHEMA = pa.schema([
    ("episode_id", pa.string()),
    ("turn", pa.int32()),
    ("action_verb", pa.int32()),
    ("action_commander", pa.int32()),
    ("action_arg", pa.int32()),
    ("reward", pa.float32()),
    ("terminated", pa.bool_()),
    ("truncated", pa.bool_()),
    ("done", pa.bool_()),
    ("obs_units", pa.list_(pa.float32())),
    ("obs_unit_mask", pa.list_(pa.int8())),
    ("obs_nation", pa.list_(pa.float32())),
    ("obs_turn", pa.float32()),
    ("next_obs_units", pa.list_(pa.float32())),
    ("next_obs_unit_mask", pa.list_(pa.int8())),
    ("next_obs_nation", pa.list_(pa.float32())),
    ("next_obs_turn", pa.float32()),
    ("substrate", pa.string()),
    ("seed", pa.int64()),
    ("won", pa.bool_()),
])


def _flat(x) -> list:
    return np.asarray(x).reshape(-1).tolist()


def _scalar(x) -> float:
    return float(np.asarray(x).reshape(-1)[0])


def _transitions_to_table(transitions: list[Transition]) -> pa.Table:
    """One `Transition` list (typically one episode) -> one `_SCHEMA`-shaped table."""
    cols: dict[str, list] = {name: [] for name in _SCHEMA.names}
    for t in transitions:
        cols["episode_id"].append(t.episode_id)
        cols["turn"].append(t.turn)
        cols["action_verb"].append(int(t.action["verb"]))
        cols["action_commander"].append(int(t.action["commander"]))
        cols["action_arg"].append(int(t.action["arg"]))
        cols["reward"].append(t.reward)
        cols["terminated"].append(t.terminated)
        cols["truncated"].append(t.truncated)
        cols["done"].append(t.terminated or t.truncated)
        cols["obs_units"].append(_flat(t.obs["units"]))
        cols["obs_unit_mask"].append(_flat(t.obs["unit_mask"]))
        cols["obs_nation"].append(_flat(t.obs["nation"]))
        cols["obs_turn"].append(_scalar(t.obs["turn"]))
        cols["next_obs_units"].append(_flat(t.next_obs["units"]))
        cols["next_obs_unit_mask"].append(_flat(t.next_obs["unit_mask"]))
        cols["next_obs_nation"].append(_flat(t.next_obs["nation"]))
        cols["next_obs_turn"].append(_scalar(t.next_obs["turn"]))
        cols["substrate"].append(t.info.get("substrate"))
        cols["seed"].append(t.info.get("seed"))
        cols["won"].append(t.info.get("won"))
    arrays = [pa.array(cols[f.name], type=f.type) for f in _SCHEMA]
    return pa.Table.from_arrays(arrays, schema=_SCHEMA)


# -- MLflow (mandatory, self-gating) -------------------------------------------------


class _InertRun:
    """A no-op stand-in for `te_mlflow.Run`, used whenever MLflow is disabled, absent,
    or unreachable -- so `SelfPlayRun.run` calls `log_metrics`/`log_artifact`
    unconditionally and never branches on whether logging is actually live."""

    active = False
    url = None

    def log_metrics(self, *args, **kwargs) -> None:
        return None

    def log_params(self, *args, **kwargs) -> None:
        return None

    def log_artifact(self, *args, **kwargs) -> None:
        return None

    def set_tags(self, *args, **kwargs) -> None:
        return None


def _locate_te_mlflow():
    """Find and import the lab's shared `scripts/te_mlflow.py` helper, or return
    `None` if it cannot be found or imported -- NEVER raises. A missing tracker must
    not crash a self-play run (this mirrors `te_mlflow`'s own graceful-degradation
    contract, one layer out).

    Why a directory WALK rather than a `__file__`-relative lookup: `dominions` is
    installed via `pip`/`uv` from `DIVISIONS/VIDEO-GAMES/DOMINIONS`'s `pyproject.toml`,
    which BUILDS AND COPIES the package files rather than installing them editable --
    so `Path(__file__)` inside this file can resolve to a throwaway build cache, not
    the repo checkout, and a `__file__`-relative walk up to `scripts/` would silently
    miss it. The current working directory does not have that problem: both pytest
    and this file's own CLI are always invoked from inside the repo checkout.
    """
    if "te_mlflow" in sys.modules:
        return sys.modules["te_mlflow"]
    start = Path(os.environ.get("TE_REPO_ROOT", Path.cwd())).resolve()
    for candidate in (start, *start.parents):
        marker = candidate / "scripts" / "te_mlflow.py"
        if marker.exists():
            scripts_dir = str(candidate / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            try:
                import te_mlflow  # noqa: PLC0415
                return te_mlflow
            except Exception:  # noqa: BLE001 -- import failure degrades, never crashes
                return None
    return None


@contextmanager
def _mlflow_run(experiment: str, run_name: str, *, params: dict):
    """Open a run through `te_mlflow.start_run` -- or yield an inert stand-in when
    the helper cannot be found, or when it (or its own `TE_MLFLOW`/pytest gating)
    says logging is off. Either way the body inside the `with` always runs; only
    whether it is TRACKED differs."""
    te_mlflow = _locate_te_mlflow()
    if te_mlflow is None or not te_mlflow.mlflow_enabled():
        yield _InertRun()
        return
    with te_mlflow.start_run(
            experiment=experiment, run_name=run_name, params=params, coordinate=run_name) as run:
        yield run


# -- the run --------------------------------------------------------------------


@dataclass
class RunSummary:
    episodes_done: int
    transitions: int
    wins: int
    win_rate: float
    turns_per_sec: float
    mean_episode_reward: float
    wall_seconds: float
    dataset_path: str
    manifest_path: str
    mlflow_url: str | None = None


def _engine_binary_path(engine) -> Path | None:
    install_dir = getattr(engine, "install_dir", None)
    binary = getattr(engine, "binary", None)
    if install_dir and binary:
        return Path(install_dir) / binary
    return None


@dataclass
class SelfPlayRun:
    """Generate a self-play dataset: `games` episodes, `workers` running in parallel,
    written incrementally to a parquet file at `out_path`, tracked in MLflow.

    Reuses `gym/batch.py`'s proven packing -- a `ThreadPoolExecutor` sized to
    `workers`, one hosted game per worker at a time, because hosting a turn is a
    subprocess call (`Engine.host`) that releases the GIL, exactly the shape
    `documents/rl-batching.md` measured at ~2,000 games/hour.

    `engine` defaults to `NativeEngine()` (the fast, verified, headless path --
    `NativeEngine(binary="dom6_mac")` on Apple Silicon, the plain default on linux);
    pass a `DockerEngine()` for the Mac-dev/emulated path, or a fake `Engine` in
    tests. One `engine` instance is shared read-only across all workers -- it carries
    only configuration, no per-game state.
    """

    substrate: Path
    games: int
    workers: int = 1
    policy: Policy = field(default_factory=lambda: RandomPolicy())
    out_path: Path = Path("selfplay.parquet")
    engine: object = None
    seed: int = 0
    nation_file: str = "mid_ulm"
    max_turns: int = 50
    gamedata_db: Path | None = None
    obs_version: int = 1
    mlflow_experiment: str = "dominions-selfplay"
    mlflow_run_name: str | None = None

    def run(self) -> RunSummary:
        substrate = Path(self.substrate)
        if not substrate.exists():
            raise FileNotFoundError(f"substrate not found: {substrate}")
        engine = self.engine if self.engine is not None else env_mod.NativeEngine()
        gamedata_db = Path(self.gamedata_db) if self.gamedata_db is not None else None
        out_path = Path(self.out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        manifest_data = substrate_mod.manifest(substrate, engine_binary=_engine_binary_path(engine))
        manifest_path = out_path.with_name(out_path.name + ".manifest.json")
        manifest_path.write_text(json.dumps(manifest_data, indent=2))

        params = {
            "substrate": str(substrate),
            "substrate_hash": manifest_data["substrate_hash"],
            "engine": type(engine).__name__,
            "engine_binary_sha256": manifest_data.get("engine_binary_sha256"),
            "nation_file": self.nation_file,
            "seed": self.seed,
            "games": self.games,
            "workers": self.workers,
            "max_turns": self.max_turns,
            "obs_version": self.obs_version,
            "act_version": 1,
        }
        run_name = self.mlflow_run_name or f"selfplay-{substrate.name}-{self.seed}"

        with _mlflow_run(self.mlflow_experiment, run_name, params=params) as mlrun:
            start = time.perf_counter()
            episodes_done = 0
            transitions_count = 0
            wins = 0
            reward_sum = 0.0
            writer: pq.ParquetWriter | None = None
            try:
                workers = max(1, self.workers)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [
                        pool.submit(_run_one_episode, i, substrate, self.nation_file, engine,
                                    gamedata_db, self.obs_version, self.max_turns, self.policy,
                                    self.seed)
                        for i in range(self.games)
                    ]
                    for fut in as_completed(futures):
                        transitions, summary = fut.result()
                        table = _transitions_to_table(transitions)
                        if writer is None:
                            writer = pq.ParquetWriter(str(out_path), _SCHEMA)
                        writer.write_table(table)

                        episodes_done += 1
                        transitions_count += len(transitions)
                        wins += int(summary.win is True)
                        reward_sum += summary.total_reward
                        elapsed = time.perf_counter() - start
                        mlrun.log_metrics({
                            "episodes_done": episodes_done,
                            "transitions": transitions_count,
                            "win_rate": wins / episodes_done,
                            "turns_per_sec": transitions_count / elapsed if elapsed else 0.0,
                            "mean_episode_reward": reward_sum / episodes_done,
                        }, step=episodes_done)
            finally:
                if writer is None:
                    # No episode produced any transitions (games=0, or every episode
                    # was empty) -- still write a valid, empty, schema-matching file
                    # rather than leaving no dataset at all.
                    writer = pq.ParquetWriter(str(out_path), _SCHEMA)
                writer.close()

            wall = time.perf_counter() - start
            mlrun.log_artifact(str(out_path))
            mlrun.log_artifact(str(manifest_path))
            mlflow_url = getattr(mlrun, "url", None)

        return RunSummary(
            episodes_done=episodes_done,
            transitions=transitions_count,
            wins=wins,
            win_rate=(wins / episodes_done) if episodes_done else 0.0,
            turns_per_sec=(transitions_count / wall) if wall else 0.0,
            mean_episode_reward=(reward_sum / episodes_done) if episodes_done else 0.0,
            wall_seconds=wall,
            dataset_path=str(out_path),
            manifest_path=str(manifest_path),
            mlflow_url=mlflow_url,
        )


# -- CLI ------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate a self-play dataset of hosted Dominions 6 games.")
    ap.add_argument("--substrate", required=True, type=Path, help="a valid game directory to clone")
    ap.add_argument("--games", type=int, required=True, help="number of episodes to generate")
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel episodes (default: CPU count)")
    ap.add_argument("--out", required=True, type=Path, help="output parquet file")
    ap.add_argument("--nation-file", default="mid_ulm")
    ap.add_argument("--max-turns", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--binary", default=None,
                    help="native engine binary name: dom6_mac on Apple Silicon, dom6_amd64 (default) on linux")
    ap.add_argument("--docker", action="store_true", help="use DockerEngine instead of the native binary")
    ap.add_argument("--install-dir", type=Path, default=None, help="game install dir for the engine")
    ap.add_argument("--gamedata-db", type=Path, default=None)
    ap.add_argument("--obs-version", type=int, default=1)
    ap.add_argument("--mlflow-experiment", default="dominions-selfplay")
    args = ap.parse_args(argv)

    workers = args.workers or os.cpu_count() or 1
    if args.docker:
        engine = (env_mod.DockerEngine(install_dir=args.install_dir) if args.install_dir
                  else env_mod.DockerEngine())
    else:
        kw = {}
        if args.install_dir:
            kw["install_dir"] = args.install_dir
        if args.binary:
            kw["binary"] = args.binary
        engine = env_mod.NativeEngine(**kw)

    run = SelfPlayRun(
        substrate=args.substrate, games=args.games, workers=workers,
        policy=RandomPolicy(seed=args.seed), out_path=args.out, engine=engine,
        seed=args.seed, nation_file=args.nation_file, max_turns=args.max_turns,
        gamedata_db=args.gamedata_db, obs_version=args.obs_version,
        mlflow_experiment=args.mlflow_experiment)
    summary = run.run()

    print(f"episodes_done={summary.episodes_done}  transitions={summary.transitions}  "
          f"win_rate={summary.win_rate:.3f}  turns_per_sec={summary.turns_per_sec:.2f}  "
          f"mean_episode_reward={summary.mean_episode_reward:.3f}")
    print(f"dataset  -> {summary.dataset_path}")
    print(f"manifest -> {summary.manifest_path}")
    if summary.mlflow_url:
        print(f"mlflow   -> {summary.mlflow_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
