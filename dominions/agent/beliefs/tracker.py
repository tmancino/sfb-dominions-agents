#!/usr/bin/env python3
"""The contract every intelligence sub-agent implements, and the `Staff` that composes
any set of them (documents/agent-harness-loops.md, section 4).

A `Tracker` is atomic: it declares its tables, it reads the Observation and the store,
it writes its own tables, and it never calls another tracker. `update` is a pure
function of (observation, store contents); nothing lives on the object between turns,
so a crash resumes from the store. `Staff` runs trackers in the order given, each in
its own transaction; a tracker that raises stops the turn loud (a half-updated staff
is worse than none). Presence in the staff = on; absence = off; a decider that reads a
table no tracker wrote gets "no belief", never "safe".
"""
from __future__ import annotations

from enum import Enum
from typing import Protocol, runtime_checkable

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.isolation import assert_fog_limited
from dominions.agent.types import Observation


class Volatility(str, Enum):
    """How a fact's confidence behaves after its sighting (section 4.1)."""
    FIXED = "fixed"      # terrain, neighbours, thrones, identified sites: no decay until contradicted
    SLOW = "slow"        # owner, forts, PD, dominion, research: slow, moved by witnessed events
    FAST = "fast"        # armies, commanders: fast, projected rather than merely decayed


@runtime_checkable
class Tracker(Protocol):
    name: str
    tables: tuple[TableSpec, ...]

    def update(self, obs: Observation, store: BeliefStore) -> None: ...


class Staff:
    """A composition of trackers. Registers every tracker's tables on the store and runs
    them in order each turn; duplicate names are refused."""

    def __init__(self, trackers: list[Tracker]):
        for t in trackers:
            if not isinstance(t, Tracker):
                raise TypeError(f"{t!r} does not satisfy the Tracker contract")
        names = [t.name for t in trackers]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate tracker names: {names}")
        self.trackers = list(trackers)

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.trackers]

    def attach(self, store: BeliefStore) -> None:
        for t in self.trackers:
            for spec in t.tables:
                store.register(spec)
        hook = getattr(self, "attach_odds_model", None)
        if hook is not None:
            hook(store)              # let CampaignPlan size stacks with the composed odds model
        store.set_meta("staff", self.names)
        store.set_meta("staff_versions", {t.name: getattr(t, "version", 0) for t in self.trackers})

    def update(self, obs: Observation, store: BeliefStore) -> None:
        assert_fog_limited(obs)
        for t in self.trackers:
            with store.db:
                t.update(obs, store)
