#!/usr/bin/env python3
"""The isolation spine: the ONE anti-cheat guarantee `documents/ml-architecture-
plan.md` section 1 makes structural rather than a promise.

A Dominions save has two faces: the `.trn` (fog-limited -- only what this nation
legally sees) and the engine's own dumps (`scores.html`/`statusdump.txt`, god-view
-- every nation's true state). A decider must receive ONLY the fog-limited face.
This module is the choke point: `fog_limited()` builds the one `Observation` a
decider is ever handed (dropping god-view fields, not merely hiding them), and
`assert_fog_limited()` is what `coordinator.Coordinator` calls immediately before
every `decide()` call, so a leak is caught at the one place every decider call
passes through, not hoped never to happen.
"""
from __future__ import annotations

from dominions.agent import types


class IsolationError(RuntimeError):
    """A decider (or code acting on its behalf) reached for a god-view field.

    Raised rather than returning stale/zero/empty data: a policy trained on
    leaked information learns a fiction (the search-world-fidelity lesson), so a
    leak must fail loud and immediately, not silently degrade a run.
    """


#: Field names that belong to the engine's god-view dumps (`scores.html` ->
#: `dominions.gym.env.Observation.scores`, `statusdump.txt` -> `.status`) rather
#: than the fog-limited `.trn`. `types.Observation` never stores these -- this set
#: is what lets `assert_fog_limited` and `types.Observation.__getattr__` both
#: recognise an attempt to reach one, from either direction.
GOD_VIEW_KEYS = frozenset({"scores", "status"})


def assert_fog_limited(observation: types.Observation) -> None:
    """Fail loud if `observation` carries any god-view key.

    Defense in depth: `types.Observation` cannot HOLD a god-view field by
    construction (see `fog_limited`), so this only fires if something upstream
    handed the Coordinator a different, wrongly-shaped object -- exactly the kind
    of mistake that must never reach a decider silently.
    """
    present = GOD_VIEW_KEYS & set(vars(observation))
    if present:
        raise IsolationError(
            f"observation carries god-view field(s) {sorted(present)} -- a "
            "decider must never see them (documents/ml-architecture-plan.md "
            "section 1)")


def fog_limited(env_observation) -> types.Observation:
    """Build the ONE `Observation` every decider is given, from a raw
    `dominions.gym.env.Observation` (which also carries `.scores`/`.status` --
    god-view, read straight from the engine's own dumps).

    Only the `.trn`-derived fields (`turn`, `nation_file`, `units`) cross this
    boundary. `.scores`/`.status` are DROPPED here, not merely omitted from view
    -- the returned object has no way to reconstruct them.
    """
    observation = types.Observation(
        turn=env_observation.turn,
        nation_file=env_observation.nation_file,
        units=list(env_observation.units),
    )
    assert_fog_limited(observation)
    return observation
