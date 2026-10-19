#!/usr/bin/env python3
"""A pluggable policy interface for self-play, and a trivial default policy.

Plain-English intent: something has to decide what a Dominions nation does each
turn. `DominionsGymEnv` never decides for you (see `gym/env.py`'s module docstring)
-- a POLICY does. This file is the seam: any callable matching `Policy`'s shape can
drive `gym/selfplay.py`'s episode loop, from today's `RandomPolicy` up to a trained
network later. Swapping one in is a one-line change in the caller -- nothing in
`selfplay.py` or `gym_env.py` needs to know which policy it's driving.

`RandomPolicy` is the default: it samples a LEGAL verb (never one `action_mask` has
zeroed out), a real, in-range commander index, and -- for the three verbs whose
`arg` is a real database id, not a free-form number -- a real id, so a self-play
game generated with it is made of well-formed, at-least-plausible orders, not a
stream of no-ops or crashes.

Why some verbs need a REAL id, not any number in range: `documents/order-legality.md`
says an illegal MAP order (a bad province, an unresearched spell school) is a safe
engine no-op. That is true for the order CODE, but three of `gym_env.VERBS`' writers
validate their `arg` against `gamedata_db` at WRITE time and raise a typed exception
for an id that is not a real row -- `cast_ritual` (`spells`), `forge_item` (`BaseI`),
and `recruit` (`BaseU`); see `formats/decode_2h.UnknownSpell`/`UnknownItem` and
`formats/province_orders.UnknownUnitId`. A policy that fires those verbs with an
arbitrary integer will crash a self-play episode, not generate a harmless hold. So
`RandomPolicy` draws `arg` for those three verbs from the REAL id set it loads from
`gamedata_db`, and -- when no `gamedata_db` is given, or it is not the real,
populated database -- drops those three verbs from its candidate legal set entirely,
falling back to whatever else `action_mask` allows (`hold` always is).
"""
from __future__ import annotations

import random
import sqlite3
from pathlib import Path
from typing import Protocol

import numpy as np
from dominions.gym.gym_env import MAX_ARG, MAX_COMMANDERS, VERB_NAMES

#: verb name -> the `gamedata_db` table its `arg` must be a real row id in. Only
#: these three of `VERB_NAMES` are id-validated at write time (see module docstring);
#: every other verb's `arg` is a free-form number the engine safely no-ops on if it
#: does not resolve to anything real.
_ID_TABLE_BY_VERB = {"cast_ritual": "spells", "forge_item": "BaseI", "recruit": "BaseU"}

#: A `gamedata_db` smaller than this is the unpopulated DVC stub, not the real
#: database -- same convention `gym_env._load_capabilities` uses.
_MIN_POPULATED_SIZE = 100_000


def _load_id_pool(gamedata_db: Path, table: str) -> list[int]:
    """Every real id in `table`, or `[]` -- not an error -- when `gamedata_db` is
    absent, an unpopulated stub, or does not have that table. An empty pool is what
    tells `RandomPolicy` to stop offering the verb that needs it (see `__call__`)."""
    path = Path(gamedata_db)
    if not path.exists() or path.stat().st_size < _MIN_POPULATED_SIZE:
        return []
    con = sqlite3.connect(str(path))
    try:
        return [int(row[0]) for row in con.execute(f"SELECT id FROM {table}")]
    except sqlite3.OperationalError:
        return []
    finally:
        con.close()


class Policy(Protocol):
    """Turns one turn's observation and its verb-legality mask into one
    `DominionsGymEnv` action: `{"verb": int, "commander": int, "arg": int}`.

    `obs` is the raw `gym.env.Observation` for this turn (not the encoded tensors --
    a policy that wants the encoded form can call `gym.encode.encode` itself; the raw
    form carries `.commanders`, which is what a policy needs to pick a real commander
    index). `action_mask` is `gym_env.DominionsGymEnv.action_mask()`'s output: 1 where
    at least one orderable commander (or none needed) could plausibly take that verb.

    A STOCHASTIC policy should also implement `seeded(seed: int) -> Policy`, returning
    an independent, deterministically-seeded instance -- `RandomPolicy` does. This is
    what lets `selfplay.SelfPlayRun` give every episode its own reproducible draw
    stream even when episodes run concurrently across worker threads (see
    `selfplay.py`'s reproducibility note): sharing ONE mutable RNG across threads would
    make the action sequence depend on thread-scheduling order, not just the seed.
    """

    def __call__(self, obs, action_mask: np.ndarray) -> dict: ...


class RandomPolicy:
    """The trivial default: uniformly samples a legal verb, a real commander index,
    and a well-formed `arg`.

    - **verb** is drawn only from the indices `action_mask` marks legal, further
      narrowed to drop `cast_ritual`/`forge_item`/`recruit` when this instance has no
      real id pool to draw their `arg` from (see module docstring) -- never a verb
      that would crash the episode.
    - **build** uses only current `(commander, argument)` pairs supplied by the
      environment after read-only writer checks. Without candidates it is omitted.
      These checks establish order eligibility, not affordability or strategic value.
    - **commander** for other verbs is drawn from `0 .. len(obs.commanders)-1` -- the ACTUAL number of
      orderable commanders this turn, never `gym_env.MAX_COMMANDERS`'s full range.
      `DominionsGymEnv` refuses an out-of-range commander index as `MalformedAction`
      (fail-loud, not a silent clamp -- see `gym_env.py`), so sampling inside the real
      range is what keeps a random game from crashing mid-episode.
    - **arg** is a real id from `gamedata_db` for the three id-validated verbs, and
      uniform over the full `MAX_ARG` range for other non-build verbs -- its in-game
      legality (a reachable province, an affordable spell) is the engine's problem,
      not the action space's: an illegal-but-well-formed order there is a documented,
      safe no-op (`documents/order-legality.md`), never a crash.

    Deterministic from `seed`: the same seed reproduces the same sequence of actions
    against the same sequence of `(obs, action_mask)` inputs.
    """

    def __init__(self, seed: int | None = None, gamedata_db: Path | None = None):
        self._rng = random.Random(seed)
        self._gamedata_db = gamedata_db
        self._id_pools: dict[str, list[int]] = (
            {verb: _load_id_pool(gamedata_db, table) for verb, table in _ID_TABLE_BY_VERB.items()}
            if gamedata_db is not None else {})

    def seeded(self, seed: int) -> "RandomPolicy":
        """A fresh, independently-seeded `RandomPolicy` over the SAME `gamedata_db` --
        does not touch `self`."""
        return RandomPolicy(seed=seed, gamedata_db=self._gamedata_db)

    def _has_a_usable_id_pool(self, verb_name: str) -> bool:
        """True when `verb_name` needs no real-id `arg` at all, OR this instance has
        a non-empty real id pool for it. False when it needs one (`_ID_TABLE_BY_VERB`)
        and none was loaded -- no `gamedata_db`, an unpopulated stub, or a missing
        table -- which is exactly the case a random id would crash the episode."""
        if verb_name not in _ID_TABLE_BY_VERB:
            return True
        return bool(self._id_pools.get(verb_name))

    def __call__(self, obs, action_mask: np.ndarray, *, build_candidates=()) -> dict:
        legal = [
            i for i, m in enumerate(action_mask)
            if m and self._has_a_usable_id_pool(VERB_NAMES[i])
            and (VERB_NAMES[i] != "build" or build_candidates)
        ]
        if not legal:
            # Never happens today -- "hold" (verb 0) is unmasked in every
            # DominionsGymEnv.action_mask() case and needs no id pool -- but a
            # policy must fail loud rather than silently guess if that ever changed.
            raise ValueError("action_mask has no legal verb this policy can safely take")
        verb = self._rng.choice(legal)
        verb_name = VERB_NAMES[verb]

        if verb_name == "build":
            commander, arg = self._rng.choice(build_candidates)
            return {"verb": int(verb), "commander": int(commander), "arg": int(arg)}

        commanders = getattr(obs, "commanders", None) or []
        n_commanders = min(len(commanders), MAX_COMMANDERS)
        commander = self._rng.randrange(n_commanders) if n_commanders else 0

        pool = self._id_pools.get(verb_name)
        arg = self._rng.choice(pool) if pool else self._rng.randrange(MAX_ARG)
        return {"verb": int(verb), "commander": int(commander), "arg": int(arg)}
