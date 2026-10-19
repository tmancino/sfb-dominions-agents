#!/usr/bin/env python3
"""A standard Gymnasium environment over the real, tested `DominionsEnv` driver.

Plain-English intent: `gym.env.DominionsEnv` already knows how to read a turn, write
every decoded order, seal a `.2h`, and host a turn for real -- it is the proven,
tested driver (fixes #1-#9 in `documents/architecture-review.md` made it a real
package; this file is fix #2, the missing standard RL shape). This file does NOT
reimplement any of that. It is a thin `gymnasium.Env` WRAPPER: it copies a starting
save ("substrate") into a fresh work directory each episode, turns a numeric action
into the matching `DominionsEnv` method call, and turns the raw observation dict
into the fixed tensors `gym.encode` builds.

Defaults, and why they differ from `DominionsEnv`'s own defaults (do not change
those -- other tests depend on them; this wrapper sets its own, per finding #7):

- **sealer** is always `HeadlessSealer()` -- the proven, fully headless, no-GUI
  seal path (`gym/env.py`'s `NullSealer` default there is hold-only and would make
  every wrapped step a no-op).
- **engine** defaults to `NativeEngine()` if none is injected -- the fast, native
  path for the deploy box (`dom6_mac` on Apple Silicon, `dom6_amd64` on Linux; the
  caller picks the binary via `NativeEngine(binary=...)`). `DockerEngine()` is the
  Mac-dev fallback when no native binary is installed. Tests inject a fake engine
  through the same `Engine` Protocol `DominionsEnv` itself uses.

Nation scope: the per-turn `.2h` rebuild (`DominionsEnv.begin_turn`) is proven for
Ulm (nation 60) only today (finding #6) -- a different nation raises `RebuildFailed`
from `DominionsEnv`, unchanged here, rather than silently hosting a stale order file.
"""
from __future__ import annotations

import shutil
import sqlite3
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
from dominions.gym import encode
from dominions.gym import env as env_mod
from gymnasium import spaces

_HERE = Path(__file__).resolve().parent
_DEFAULT_GAMEDATA_DB = _HERE.parent / "gamedata" / "gamedata.sqlite3"

#: nation_file -> the numeric nation id `DominionsEnv`/`reconstruct_2h` need. Only
#: nations we have real substrates for are listed; an unlisted nation_file falls
#: back to 60 (Ulm), matching `DominionsEnv`'s own default -- and, since the rebuild
#: is Ulm-only today anyway, an unsupported nation fails loud with `RebuildFailed`
#: rather than silently misbehaving.
NATION_IDS = {"mid_ulm": 60, "mid_pythium": 56}


class MalformedAction(ValueError):
    """`step()` was given an action outside `action_space`'s shape or bounds, or one
    that names a commander slot that does not exist this turn. Raised rather than
    clamped or ignored -- a malformed action is a bug in the caller, not a hold."""


#: The wrapper's action verbs -- a deliberately small v1 slice of `env.ACTION_SPACE`
#: (move / build / recruit / cast / forge / research, plus a no-op hold), each
#: driven by one scalar `arg`. A full per-verb argument space (quantity, target
#: province for recruit, ...) is future work (documents/architecture-review.md,
#: 4.4): v1 covers the id/index every verb actually needs to do something.
#: `needs_commander` + `capability` feed `action_mask`.
VERBS = (
    {"name": "hold", "needs_commander": False, "capability": None},
    {"name": "move", "needs_commander": True, "capability": None},
    {"name": "build", "needs_commander": True, "capability": None},
    {"name": "recruit", "needs_commander": False, "capability": None},
    {"name": "cast_ritual", "needs_commander": True, "capability": "mage"},
    {"name": "forge_item", "needs_commander": True, "capability": "mage"},
    {"name": "set_research_priority", "needs_commander": False, "capability": None},
)
VERB_NAMES = tuple(v["name"] for v in VERBS)
_BUILDINGS = ("fort", "lab", "temple")
_N_SCHOOLS = 7  # Conjuration .. Blood, per DominionsEnv.set_research_priority's docstring

#: Bounds for the wrapper's fixed action shape. `commander` indexes into
#: `DominionsEnv.commanders()` for THIS turn (order is whatever `find_commanders`
#: returns); `arg` is the one scalar id/index argument a verb needs (destination
#: province for move, a BaseU id for recruit, a spell/item id for cast/forge, a
#: school index for research) -- interpreted mod its verb's real range so every
#: sampled action is well-formed, never a range error.
MAX_COMMANDERS = 16
MAX_ARG = 4096


def _as_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _load_capabilities(gamedata_db: Path) -> dict[str, set[int]]:
    """Unit-type ids (`BaseU.id`) that can cast/forge (any magic path > 0) or move
    unseen (`stealthy`), for `action_mask`. Returns `{}` -- not an error -- when the
    database is absent or is an unpopulated DVC stub (matches the gamedata-missing
    convention `tests/dominions/test_gym_env.py::_gamedata_missing` uses): a verb
    needing a capability we cannot check falls back to "any commander may attempt
    it", which is safe because an illegal order is a documented engine no-op
    (documents/order-legality.md), never a crash.
    """
    path = Path(gamedata_db)
    if not path.exists() or path.stat().st_size < 100_000:
        return {}
    con = sqlite3.connect(str(path))
    try:
        cols = {row[1] for row in con.execute("PRAGMA table_info(BaseU)")}
        if "id" not in cols:
            return {}
        caps: dict[str, set[int]] = {}
        magic_cols = [c for c in ("F", "A", "W", "E", "S", "D", "N", "B", "G") if c in cols]
        if magic_cols:
            select = ", ".join(magic_cols)
            caps["mage"] = {
                _as_int(row[0]) for row in con.execute(f"SELECT id, {select} FROM BaseU")
                if any(_as_int(v) > 0 for v in row[1:])
            }
        if "H" in cols:
            caps["priest"] = {
                _as_int(uid) for uid, holy in con.execute("SELECT id, H FROM BaseU")
                if _as_int(holy) > 0
            }
        if "stealthy" in cols:
            caps["stealth"] = {
                _as_int(uid) for uid, stealthy in con.execute("SELECT id, stealthy FROM BaseU")
                if _as_int(stealthy) != 0
            }
        return caps
    finally:
        con.close()


class DominionsGymEnv(gym.Env):
    """A Gymnasium `Env` over one nation in one Dominions 6 game.

    `substrate` is a starting save directory (`mid_<nation>.trn/.2h/ftherlnd/...`);
    it is copied into a fresh work directory on every `reset()` and never hosted
    directly, so the same substrate can back many episodes and many parallel envs.
    """

    metadata = {"render_modes": []}

    def __init__(self, substrate, nation_file: str = "mid_ulm", max_turns: int = 50,
                 engine=None, seed: int | None = None, obs_version: int = 1,
                 gamedata_db=None, in_place: bool = False):
        super().__init__()
        self.substrate = Path(substrate)
        #: LIVE play (arena/live_play.py): the game folder belongs to a running server, so the env
        #: works IN it -- no working copy, and never a cleanup that would delete the server's game.
        self.in_place = in_place
        if not (self.substrate / f"{nation_file}.trn").exists():
            raise FileNotFoundError(
                f"substrate {self.substrate} has no {nation_file}.trn -- not a valid "
                "starting save directory")
        self.nation_file = nation_file
        self.max_turns = max_turns
        self.engine = engine if engine is not None else env_mod.NativeEngine()
        self.obs_version = obs_version
        self.gamedata_db = Path(gamedata_db) if gamedata_db is not None else _DEFAULT_GAMEDATA_DB
        self._nation_id = NATION_IDS.get(nation_file, 60)
        self._seed = seed

        self.observation_space = encode.observation_space(obs_version)
        self.action_space = spaces.Dict({
            "verb": spaces.Discrete(len(VERBS)),
            "commander": spaces.Discrete(MAX_COMMANDERS),
            "arg": spaces.Discrete(MAX_ARG),
        })

        self._env: env_mod.DominionsEnv | None = None
        self._work_dir: Path | None = None
        self._turns = 0
        self._capabilities: dict[str, set[int]] | None = None

    # -- lifecycle ----------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
        self._cleanup_work_dir()
        # The game keeps its NAME: the engine writes the directory name into every hosted
        # .trn and refuses an orders file whose header names another game ("rfh: bad
        # CHECK", measured 2026-09-03 when a game was hosted from a renamed copy). So the
        # working copy lives under a temp parent, in a directory named like the substrate.
        if self.in_place:
            self._work_parent = self._work_dir = self.substrate
        else:
            self._work_parent = Path(tempfile.mkdtemp(prefix="dominions_gymenv_"))
            self._work_dir = self._work_parent / self.substrate.name
            shutil.copytree(self.substrate, self._work_dir, dirs_exist_ok=True)

        self._env = env_mod.DominionsEnv(
            game_dir=self._work_dir, gamedata_db=self.gamedata_db,
            nation_file=self.nation_file, engine=self.engine,
            sealer=env_mod.HeadlessSealer(), nation_id=self._nation_id,
            rebuild_each_turn=True)
        self._turns = 0

        obs = self._env.observe()
        seen = self._fog_limited(obs)
        encoded = encode.encode(seen, version=self.obs_version)
        info = {
            "raw_observation": seen,
            "action_mask": self.action_mask(),
            "substrate": str(self.substrate),
            "seed": self._seed,
            "work_dir": str(self._work_dir),
        }
        return encoded, info

    def close(self) -> None:
        self._cleanup_work_dir()

    def _cleanup_work_dir(self) -> None:
        if self._work_dir is not None and not self.in_place:
            shutil.rmtree(getattr(self, "_work_parent", self._work_dir), ignore_errors=True)
            self._work_dir = None

    # -- stepping -------------------------------------------------------------

    def step(self, action):
        if self._env is None:
            raise RuntimeError("call reset() before step()")
        verb, commander_idx, arg = self._decode_action(action)
        self._apply(verb, commander_idx, arg)

        obs = self._env.step()  # seal + host + observe (fails loud: SealFailed/HostFailed)
        self._turns += 1

        seen = self._fog_limited(obs)
        encoded = encode.encode(seen, version=self.obs_version)
        reward = self._env.reward()
        terminated = self._terminated(obs)
        truncated = self._turns >= self.max_turns
        info = {
            "raw_observation": seen,
            "action_mask": self.action_mask(),
            "turn": obs.turn,
        }
        return encoded, reward, terminated, truncated, info

    def _fog_limited(self, obs):
        """What a PLAYER can see this turn: the perception Observation read from this
        nation's own `.trn`. The engine's `Observation` also carries `.scores`/`.status`,
        the score-dump god view -- handing those to a policy trains it on numbers no player
        has, which is what the self-play path did until 2026-09-03. Falls back to the
        isolation filter when perception cannot read the file (a synthetic test fixture)."""
        from dominions.agent import isolation
        from dominions.agent.perception import perceive
        try:
            return perceive(Path(self._env.game_dir) / f"{self._env.nation_file}.trn",
                            Path(self._env.gamedata_db), self._env.nation_id, self._env.nation_file)
        except Exception:                                    # noqa: BLE001 -- any read failure
            return isolation.fog_limited(obs)

    def _decode_action(self, action) -> tuple[dict, int, int]:
        if not isinstance(action, dict) or not {"verb", "commander", "arg"} <= action.keys():
            raise MalformedAction(
                f"action must be a dict with 'verb'/'commander'/'arg' keys, got {action!r}")
        verb_idx, commander_idx, arg = (
            _as_int(action["verb"]), _as_int(action["commander"]), _as_int(action["arg"]))
        if not (0 <= verb_idx < len(VERBS)):
            raise MalformedAction(f"verb {verb_idx} outside 0..{len(VERBS) - 1}")
        if not (0 <= commander_idx < MAX_COMMANDERS):
            raise MalformedAction(f"commander {commander_idx} outside 0..{MAX_COMMANDERS - 1}")
        if not (0 <= arg < MAX_ARG):
            raise MalformedAction(f"arg {arg} outside 0..{MAX_ARG - 1}")
        return VERBS[verb_idx], commander_idx, arg

    def _commander(self, commander_idx: int):
        commanders = self._env.commanders()
        if not commanders:
            raise MalformedAction("no orderable commander exists this turn")
        if commander_idx >= len(commanders):
            raise MalformedAction(
                f"commander index {commander_idx} out of range (only "
                f"{len(commanders)} orderable this turn)")
        return commanders[commander_idx]

    def _apply(self, verb: dict, commander_idx: int, arg: int) -> None:
        name = verb["name"]
        env = self._env
        if name == "hold":
            return  # a rebuilt-but-unedited base already hosts as a pure hold
        if name == "move":
            env.move(self._commander(commander_idx), arg)
        elif name == "build":
            env.build(self._commander(commander_idx), _BUILDINGS[arg % len(_BUILDINGS)])
        elif name == "recruit":
            env.recruit(arg, quantity=1)
        elif name == "cast_ritual":
            env.cast_ritual(self._commander(commander_idx), arg)
        elif name == "forge_item":
            env.forge_item(self._commander(commander_idx), arg)
        elif name == "set_research_priority":
            env.set_research_priority(arg % _N_SCHOOLS)
        else:  # pragma: no cover -- VERBS is closed, this can't happen
            raise MalformedAction(f"unknown verb {name!r}")

    def _terminated(self, obs) -> bool:
        """Eliminated, or the sole survivor -- by the ENGINE's word when it is available.

        The status dump's player-kind column reads 1 (human) / 2 (AI) while a nation is in the
        game and NEGATIVE once the engine has put it out. "Zero provinces" is not the test on
        its own: a nation shut inside its capital under siege owns zero provinces and is very
        much alive. Measured 2026-09-04: three of eight training games were ended as
        "eliminated" with 170 troops standing in the capital and 26 Marignon besiegers in the
        same province -- the harness gave up mid-siege. Without a status dump (a synthetic
        fixture) the score-dump rule stands: zero provinces, or the only nation with any.

        The sign is not the test on its own either: it also goes negative for our seat when a
        RIVAL ends the game (v12-round5 g000, engine turn 73 -- see gym.env.eliminated_in_dumps).
        The two witnesses agree or the game is not ours to call ended here; the engine's own
        `Game Over!` (`game_over`) already stops such a game one line above.
        """
        if getattr(self._env, "game_over", False):
            return True                                   # the engine stopped hosting: decided
        nations = (obs.status or {}).get("nations") or []
        if nations:
            kinds = {n["id"]: n.get("player_kind", 0) for n in nations}
            ours = kinds.get(self._env.nation_id)
            if ours is not None:
                held = (obs.scores.get("Provinces") or {}).get(
                    env_mod._nation_display_name(self.nation_file))
                if ours < 0:
                    return not held
                alive = [k for k in kinds.values() if k > 0]
                return len(alive) == 1
        provinces = obs.scores.get("Provinces", {})
        name = env_mod._nation_display_name(self.nation_file)
        ours = provinces.get(name)
        if ours is None:
            return False
        if ours <= 0:
            return True
        alive = [v for v in provinces.values() if v and v > 0]
        return len(alive) == 1

    # -- action masking -------------------------------------------------------

    def _capability_sets(self) -> dict[str, set[int]]:
        if self._capabilities is None:
            self._capabilities = _load_capabilities(self.gamedata_db)
        return self._capabilities

    def _research_queue_locatable(self) -> bool:
        """Whether this turn's `.2h` carries a findable research queue
        (`nation_orders.research_queue_offset`, anchored on the unit block)."""
        from dominions.formats import decode_2h as _d
        from dominions.formats import nation_orders as _n
        try:
            data = (Path(self._env.game_dir) / f"{self._env.nation_file}.2h").read_bytes()
            _n.research_queue_offset(data, set(_d.hp_by_type_from_db(Path(self._env.gamedata_db))),
                                     self._env.nation_id)
        except (OSError, ValueError):
            return False
        return True

    def build_candidates(self) -> list[tuple[int, int]]:
        """Current builder/argument pairs that pass read-only order preparation.

        This checks writer eligibility and observed ownership, not strategic value
        or affordability. Recomputed on every call; never reuses a prior turn.
        """
        from dominions.formats import province_orders, trn_provinces

        if self._env is None:
            raise RuntimeError("call reset() before build_candidates()")
        env = self._env
        commanders = env.commanders()
        path = Path(env.game_dir) / f"{env.nation_file}.2h"
        if not path.exists():
            return []
        data = path.read_bytes()
        trn = (Path(env.game_dir) / f"{env.nation_file}.trn").read_bytes()
        provinces = {p.province_id: p for p in trn_provinces.read_provinces(trn)}
        units = {u.instance_id: u for u in env.records()}
        caps = self._capability_sets()
        candidates = []
        for index, commander in enumerate(commanders[:MAX_COMMANDERS]):
            unit = units.get(commander.instance_id)
            province = provinces.get(unit.province) if unit is not None else None
            if province is None or province.owner != env.nation_id:
                continue
            for arg, building in enumerate(_BUILDINGS):
                if building == "lab" and unit.type_id not in (caps.get("mage") or set()):
                    continue
                if building == "temple" and unit.type_id not in (caps.get("priest") or set()):
                    continue
                try:
                    prepared = province_orders.write_build_order(data, commander, building)
                    if building == "fort":
                        province_orders.set_fort_construction(prepared, unit.province)
                except (ValueError, province_orders.UnsupportedProvince):
                    continue
                candidates.append((index, arg))
        return candidates

    def action_mask(self) -> np.ndarray:
        """`int8[len(VERBS)]`, 1 where at least one currently orderable commander
        (or no commander is needed) could plausibly take that verb this turn.

        This masks the VERB only, not `commander`/`arg` -- a caller that samples a
        masked verb still needs a valid `commander` index (see `_commander`, which
        fails loud rather than silently clamping) and a valid `arg`. An illegal but
        well-formed order is a safe engine no-op either way
        (documents/order-legality.md); this mask exists so a policy is not wasting a
        whole turn training against something it can never legally do this turn.
        """
        if self._env is None:
            raise RuntimeError("call reset() before action_mask()")
        commanders = self._env.commanders()
        if not (Path(self._env.game_dir) / f"{self._env.nation_file}.2h").exists():
            return np.array([int(v["name"] == "hold") for v in VERBS], dtype=np.int8)
        records = self._env.records()
        type_by_iid = {r.instance_id: r.type_id for r in records if r.squad_id is None}
        commander_types = [type_by_iid.get(c.instance_id) for c in commanders]
        caps = self._capability_sets()

        mask = np.zeros((len(VERBS),), dtype=np.int8)
        for i, verb in enumerate(VERBS):
            # Compact actions carry only an item ID, not a paid snapshot-bound
            # quote. Expose forging after a current quote resolver is integrated.
            if verb["name"] == "forge_item":
                continue
            if not verb["needs_commander"]:
                # a verb whose WRITER cannot locate its target on this file is not
                # available this turn: masking it is honest, where letting the policy
                # sample it would either crash the episode or (before the queue was
                # anchored, 2026-09-03) write a school id into unrelated bytes
                if verb["name"] == "set_research_priority" and not self._research_queue_locatable():
                    continue
                mask[i] = 1
                continue
            if not commanders:
                continue
            capability = verb["capability"]
            if capability is None:
                mask[i] = 1
                continue
            allowed = caps.get(capability)
            if allowed is None:  # no gamedata to check against -- permissive fallback
                mask[i] = 1
            elif any(t in allowed for t in commander_types if t is not None):
                mask[i] = 1
        return mask
