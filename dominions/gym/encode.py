#!/usr/bin/env python3
"""Turn a `gym.env.Observation` (a dict-of-dicts) into fixed-shape tensors.

Plain-English intent: a policy network needs numbers of a FIXED size every turn --
the same shapes whether the nation has 3 units or 300. This module is the one place
that turns the honest, variable-length observation dict into that fixed shape, by
padding short unit lists with zero rows and truncating long ones (oldest-dropped-
last, by array order -- `formats/state_reader.read_trn_units`'s own order).

The encoding is VERSIONED (`obs_version`): a change to the feature layout is a new
version number, so a change is visible in an MLflow run's logged params rather than
silently reshaping old data.

Version 1 layout:
- ``units``     float32[MAX_UNITS, N_UNIT_FEATURES] -- one row per unit, zero-padded.
- ``unit_mask`` int8[MAX_UNITS]                      -- 1 for a real row, 0 for padding.
- ``nation``    float32[N_NATION_FEATURES]           -- this nation's score-dump row.
- ``turn``      float32[1]                           -- the current turn number.

See `observation_space(version)` for the matching Gymnasium space.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

#: Unit rows are capped/padded to this many. Chosen generously against the largest
#: capture-game armies seen so far; a nation with more units than this loses the
#: overflow (documented truncation, not a silent shape change).
MAX_UNITS = 256

#: Per-unit feature order for `obs_version=1`. `squad_id` is encoded as -1 for a
#: commander (state_reader/decode_2h leave it None for a commander, per
#: `Observation.commanders`).
UNIT_FEATURES = ("type_id", "current_hp", "full_hp", "province", "squad_id", "is_commander")

#: Nation-scalar feature order for `obs_version=1`, matching
#: `formats/state_reader.SCORE_SECTIONS` exactly so a change there is a visible diff
#: here too.
NATION_FEATURES = (
    "Provinces", "Forts", "Income", "Gem Income", "Research",
    "Dominion", "Army Size", "Victory Points",
)


def _nation_display_name(nation_file: str) -> str:
    """`mid_ulm` -> `Ulm` -- mirrors `gym.env._nation_display_name`."""
    return nation_file.split("_", 1)[-1].capitalize()


def _encode_units(units: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    table = np.zeros((MAX_UNITS, len(UNIT_FEATURES)), dtype=np.float32)
    mask = np.zeros((MAX_UNITS,), dtype=np.int8)
    for row, unit in enumerate(units[:MAX_UNITS]):
        squad_id = unit.get("squad_id")
        table[row] = (
            float(unit.get("type_id", 0) or 0),
            float(unit.get("current_hp", 0) or 0),
            float(unit.get("full_hp", 0) or 0),
            float(unit.get("province", 0) or 0),
            float(squad_id if squad_id is not None else -1),
            1.0 if squad_id is None else 0.0,
        )
        mask[row] = 1
    return table, mask


#: `nation_state` (agent.perception, read from this nation's OWN .trn) keyed by the feature
#: names above. "Forts" is counted from our own province records; "Army Size" and "Victory
#: Points" have no fog-limited source yet and stay 0 rather than being filled from the dump.
_STATE_BY_FEATURE = {"Provinces": "provinces", "Income": "income", "Gem Income": "gem_income",
                     "Research": "research", "Dominion": "dominion"}


class GodViewInObservation(ValueError):
    """`encode` was handed an observation carrying the engine's score dump and nothing
    fog-limited to use instead. Refused rather than encoded: a policy trained on those
    numbers is trained on what a player cannot see (the isolation spine)."""


def encode_nation_from_state(nation_state: dict, provinces: list | None = None,
                             nation_id: int | None = None) -> np.ndarray:
    """The nation vector from the `.trn`-derived state, not the score dump."""
    vec = np.zeros((len(NATION_FEATURES),), dtype=np.float32)
    for i, feature in enumerate(NATION_FEATURES):
        key = _STATE_BY_FEATURE.get(feature)
        if key is not None and nation_state.get(key) is not None:
            vec[i] = float(nation_state[key])
    if provinces is not None and "Forts" in NATION_FEATURES:
        vec[NATION_FEATURES.index("Forts")] = float(sum(
            1 for p in provinces if p.get("has_fort") and (nation_id is None or p.get("owner") == nation_id)))
    return vec


def _encode_nation(scores: dict, nation_file: str) -> np.ndarray:
    name = _nation_display_name(nation_file)
    vec = np.zeros((len(NATION_FEATURES),), dtype=np.float32)
    for i, section in enumerate(NATION_FEATURES):
        value = scores.get(section, {}).get(name)
        if value is not None:
            vec[i] = float(value)
    return vec


def observation_space(version: int = 1) -> spaces.Dict:
    """The Gymnasium space matching `encode(..., version=version)`'s output shape."""
    if version != 1:
        raise ValueError(f"unknown obs_version {version} (only version 1 exists today)")
    return spaces.Dict({
        # high is generous: squad_id is the raw 32-bit id `decode_2h` stores, not a
        # small index, so this bound must clear 2**32, not just plausible hp/province.
        "units": spaces.Box(low=-1.0, high=float(2**32),
                             shape=(MAX_UNITS, len(UNIT_FEATURES)), dtype=np.float32),
        "unit_mask": spaces.Box(low=0, high=1, shape=(MAX_UNITS,), dtype=np.int8),
        "nation": spaces.Box(low=-1_000_000.0, high=1_000_000.0,
                              shape=(len(NATION_FEATURES),), dtype=np.float32),
        "turn": spaces.Box(low=0.0, high=1_000_000.0, shape=(1,), dtype=np.float32),
    })


def encode(observation, version: int = 1) -> dict[str, np.ndarray]:
    """Encode a `gym.env.Observation` into the fixed-shape dict `observation_space`
    describes. Padding/truncation to `MAX_UNITS` makes the shape independent of how
    many units the nation actually has this turn."""
    if version != 1:
        raise ValueError(f"unknown obs_version {version} (only version 1 exists today)")
    units, mask = _encode_units(observation.units)
    state = getattr(observation, "nation_state", None)
    if state:
        nation = encode_nation_from_state(state, getattr(observation, "provinces", None),
                                          getattr(observation, "nation_id", None))
    else:
        # A fog-limited Observation RAISES on `.scores` (that is the isolation guard doing its
        # job), so ask carefully: a raise means there is no god view here and the vector is
        # simply empty; a real score dump means someone tried to encode the engine's own numbers.
        try:
            scores = observation.scores
        except Exception:                       # noqa: BLE001 -- the isolation guard, or no such field
            scores = None
        if scores:
            raise GodViewInObservation(
                "this observation carries the engine's score dump and no fog-limited nation_state; "
                "encode it from agent.perception.perceive output instead (gym_env does)")
        nation = np.zeros((len(NATION_FEATURES),), dtype=np.float32)
    turn = np.array([float(observation.turn if observation.turn is not None else 0)],
                     dtype=np.float32)
    return {"units": units, "unit_mask": mask, "nation": nation, "turn": turn}
