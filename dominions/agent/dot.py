#!/usr/bin/env python3
"""The Dominions harness DOT: one folder IS the agent -- its identity, its
composition, and the only place its runtime configuration lives.

Plain-English intent (user rulings 2026-07-13/19 for Gambit, 2026-09-03 for
Dominions): the coordinate `dominions_ulm_ma.0`, `dominions_ulm_ma.1`, ... is the agent's name
everywhere -- when it is run, evaluated, trained from, promoted or compared. Its
folder holds a `manifest.toml` (the same schema as Gambit's `agent_dir.py`:
coordinate, parent, tier, composition_hash, and one `[components.<name>]` per
artefact with role, kind, pointer, fingerprint) and a `harness.toml`, the ONE
runtime configuration: which decider runs each lane, the mode and budget, which
tool/skill packs are on, which captured pretender rules and which pretender it
plays, which pool it may use. **Anything in the folder is on; anything not in the
folder is off.** No environment variables, no profiles, no resolution ladder.

The loader VERIFIES every component's fingerprint against the file before
composing anything and refuses drift (the bundle-drift guard doctrine); the
composition hash is sha256 over the sorted `role:fp` lines, as in Gambit, so two
folders with the same bytes are the same agent. Adding a feature to the harness
means: add its artefact or switch to the folder, re-hash, and the coordinate
increments (`dominions_ulm_ma.1`); never a hidden flag.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dominions.agent.coordinator import Coordinator
from dominions.agent.types import DELIBERATE, FAST, Budget, Lane

DOTS_ROOT = Path(__file__).resolve().parents[1] / "agents" / "dots"


class DotError(ValueError):
    """The folder is not a valid, unchanged agent."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dvc_md5(pointer: Path) -> str:
    doc = pointer.read_text()
    for line in doc.splitlines():
        line = line.strip()
        if line.startswith("- md5:") or line.startswith("md5:"):
            return line.split(":", 1)[1].strip()
    raise DotError(f"no md5 in DVC pointer {pointer}")


def fingerprint(kind: str, path: Path) -> str:
    return _dvc_md5(path) if kind == "dvc" else _sha256(path)


def composition_hash(components: dict[str, dict]) -> str:
    """sha256 over sorted `role:fp` -- the cache/gate/identity key (Gambit's convention)."""
    lines = sorted(f"{c['role']}:{c['fp']}" for c in components.values())
    return "sha256:" + hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Dot:
    coordinate: str
    path: Path
    manifest: dict
    harness: dict
    components: dict[str, dict] = field(default_factory=dict)

    def component(self, name: str) -> Path | None:
        """The verified file behind a component, or None when the folder has no
        such component -- which MEANS that feature is off."""
        c = self.components.get(name)
        return self.path / c["pointer"] if c else None


def load(coordinate_or_path: str | Path, *, dots_root: Path = DOTS_ROOT) -> Dot:
    path = Path(coordinate_or_path)
    if not path.exists():
        path = Path(dots_root) / str(coordinate_or_path)
    manifest_path, harness_path = path / "manifest.toml", path / "harness.toml"
    if not manifest_path.exists() or not harness_path.exists():
        raise DotError(f"{path} is not a dot: manifest.toml and harness.toml are required")
    manifest = tomllib.loads(manifest_path.read_text())
    harness = tomllib.loads(harness_path.read_text())
    agent = manifest.get("agent", {})
    if agent.get("coordinate") != path.name:
        raise DotError(f"manifest coordinate {agent.get('coordinate')!r} != folder {path.name!r}")
    components = dict(manifest.get("components", {}))
    for name, c in components.items():
        target = path / c["pointer"]
        if not target.exists():
            raise DotError(f"{path.name}: component {name!r} points at a missing file {c['pointer']}")
        fp = fingerprint(c.get("kind", "file"), target)
        if fp != c["fp"]:
            raise DotError(f"{path.name}: component {name!r} ({c['pointer']}) changed since it was hashed: "
                           f"manifest {c['fp'][:16]}.. file {fp[:16]}.. -- re-hash into a NEW coordinate")
    # harness.toml is itself a component (its fp pins the runtime config); refuse if unlisted
    if "harness" not in components:
        raise DotError(f"{path.name}: harness.toml must be listed as component 'harness' so its bytes are pinned")
    expected = composition_hash(components)
    if agent.get("composition_hash") != expected:
        raise DotError(f"{path.name}: composition_hash {agent.get('composition_hash')} != {expected} (re-hash)")
    return Dot(coordinate=path.name, path=path, manifest=manifest, harness=harness, components=components)


def composable(dot: Dot) -> str | None:
    """Why this dot would NOT compose, or None if it would. A lane the Coordinator requires
    that the folder does not name is the one reason today."""
    lanes = dot.harness.get("lanes", {})
    missing = [lane.value for lane in Coordinator.LANE_ORDER if lane.value not in lanes]
    return f"names no decider for lane(s) {missing}" if missing else None


def latest(stem: str = "dominions_ulm_ma", *, dots_root: Path = DOTS_ROOT) -> Dot:
    """The newest coordinate `<stem>.<n>` that loads AND composes.

    User direction 2026-09-04: never hard-code a coordinate; run the latest composable dot.
    When a lane is added to the Coordinator, every older coordinate stops composing by design
    (a required lane cannot be OFF), and this is what keeps tests and runners on the one that
    does -- with each skipped coordinate's reason kept, so "why did it pick .3" is answerable.
    """
    found = []
    for path in Path(dots_root).glob(f"{stem}.*"):
        n = path.name.rsplit(".", 1)[-1]
        if path.is_dir() and n.isdigit():
            found.append((int(n), path))
    skipped = []
    for _, path in sorted(found, reverse=True):
        try:
            d = load(path, dots_root=dots_root)
        except DotError as exc:
            skipped.append(f"{path.name}: {exc}")
            continue
        why = composable(d)
        tier = d.manifest.get("agent", {}).get("tier")
        if why is None and tier == "rejected":
            why = "tier rejected: it lost its A/B against its parent (autoresearch gate)"
        if why is None and tier == "trial":
            why = "tier trial: minted by a proposal, not yet through the gate"
        if why is None:
            return d
        skipped.append(f"{path.name}: {why}")
    raise DotError(f"no composable dot for {stem!r} under {dots_root}; skipped: {skipped}")


def _import(dotted: str):
    mod, _, attr = dotted.rpartition(".")
    return getattr(importlib.import_module(mod), attr)


def compose(dot: Dot, env, *, deliberator=None, log_path: Path | None = None,
            store_path: Path | None = None, gamedata_db: Path | None = None,
            advised: bool = False, research_policy_config=None,
            adviser_config=None) -> Coordinator:
    """The Coordinator this folder describes: one decider per lane from
    `[lanes]` (dotted class paths; a lane missing from the folder is an
    error, never a silent default), mode/budget/selection from `[coordinator]`,
    and, when the folder has an `[intel]` section, its intelligence staff over a
    belief store at `store_path` (default: `beliefs.sqlite3` beside the game files)."""
    # the scoring contract's rates, tunable per dot (agent/value.py: [value] params)
    from dominions.agent import value as _value
    _value.configure(dict((dot.harness.get("value") or {}).get("params", {})))
    lanes = dot.harness.get("lanes", {})
    deciders = {}
    for lane in Coordinator.LANE_ORDER:                 # the decider lanes; synthesis is the gate, not a lane
        spec = lanes.get(lane.value)
        if spec is None:
            raise DotError(f"{dot.coordinate}: harness.toml names no decider for lane {lane.value!r}")
        cls = _import(spec["decider"])
        _check_needs(cls, spec["decider"])
        kwargs = dict(spec.get("params", {}))
        if lane == Lane.STRATEGY and "expansion_threshold" in inspect.signature(cls).parameters:
            from dominions.agent.lanes.military import DEFAULT_THRESHOLD
            kwargs["expansion_threshold"] = lanes.get("military", {}).get("params", {}).get("threshold", DEFAULT_THRESHOLD)
        kwargs.update(_resolve_components(dot, spec.get("components", {}), spec["decider"]))
        # a decider that takes `gamedata_db` gets the same oracle the intel staff uses
        # ([intel].gamedata, repo-relative), so a lane never hard-codes a path
        if "gamedata_db" not in kwargs and "gamedata_db" in inspect.signature(cls).parameters:
            intel = dot.harness.get("intel", {})
            db = gamedata_db or (Path(__file__).resolve().parents[1] / intel["gamedata"] if intel.get("gamedata") else None)
            if db is None:
                raise DotError(f"{dot.coordinate}: {spec['decider']} needs gamedata_db and the folder has no [intel].gamedata")
            kwargs["gamedata_db"] = Path(db)
        deciders[lane] = cls(**kwargs)
    # TWO WAYS TO RUN THE SAME GAME. `advised=True` swaps ONE decider -- the strategy lane --
    # for the version that asks the local model, and forces deliberate mode, because fast mode
    # refuses a networked decider outright (it is the RL and mass-testing path). Everything
    # else is byte-identical, so an A/B is the same game with one thing changed.
    if advised:
        from dominions.agent.lanes.strategy import TrajectoryDecider
        from dominions.agent.lanes.strategy_llm import AdvisedTrajectoryDecider
        rules = deciders[Lane.STRATEGY]
        if not isinstance(rules, TrajectoryDecider):
            raise DotError(f"{dot.coordinate}: --advised needs the strategy lane on "
                           f"TrajectoryDecider, but it is {type(rules).__name__}")
        adviser_config = dict(adviser_config or {})
        if set(adviser_config) - {"url", "model", "timeout"}:
            raise DotError("adviser_config has unknown keys")
        deciders[Lane.STRATEGY] = AdvisedTrajectoryDecider(
            expand_until=rules.expand_until, conquer_ratio=rules.conquer_ratio,
            defend_ratio=rules.defend_ratio, skills=rules.skills,
            skill_passages=rules.skill_passages, **adviser_config)
        if deliberator is None:
            # Deliberate mode needs a deliberator, and the advised path needs the one policy
            # that lets an adviser's alternative actually be chosen: best score per lane.
            from dominions.agent.lanes.strategy_llm import ScoreDeliberator
            deliberator = ScoreDeliberator()
    elif adviser_config:
        raise DotError("adviser_config requires advised mode")
    co = dot.harness.get("coordinator", {})
    mode = DELIBERATE if advised else co.get("mode", FAST)
    if mode not in (FAST, DELIBERATE):
        raise DotError(f"{dot.coordinate}: coordinator.mode must be {FAST!r} or {DELIBERATE!r}")
    b = co.get("budget")
    budget = Budget(**b) if b else None
    staff = store = None
    if "intel" in dot.harness:
        from dominions.agent.beliefs import BeliefStore
        staff = compose_staff(dot, gamedata_db=gamedata_db)
        real_env = getattr(env, "_env", None)
        if store_path is None:
            if real_env is None or getattr(real_env, "game_dir", None) is None:
                raise DotError(f"{dot.coordinate}: [intel] needs a store_path, or an env with a game_dir (call env.reset() first)")
            store_path = Path(real_env.game_dir) / "beliefs.sqlite3"
        store = BeliefStore(store_path)
        staff.attach(store)
        store.set_meta("coordinate", dot.coordinate)
    research_policy = None
    if research_policy_config is not None:
        if advised or deliberator is not None:
            raise DotError("research policy cannot be combined with advised mode or a deliberator")
        from dominions.agent.research_policy import from_config
        research_policy = from_config(research_policy_config)
        mode = "deliberate" if research_policy.needs_network else "fast"
    return Coordinator(env, deciders, mode=mode, deliberator=deliberator, log_path=log_path, budget=budget,
                       selection=co.get("selection", "first"), temperature=float(co.get("temperature", 1.0)),
                       seed=co.get("seed"), staff=staff, store=store, research_policy=research_policy)


def _resolve_components(dot: Dot, components: dict[str, str], who: str) -> dict[str, Path]:
    """A `components` map (constructor argument -> manifest component name) to the VERIFIED
    files; a DVC pointer resolves to the data file beside it, refused when not pulled."""
    out: dict[str, Path] = {}
    for arg, comp in components.items():
        target = dot.component(comp)
        if target is None:
            raise DotError(f"{dot.coordinate}: {who} needs component {comp!r}, not in the manifest")
        if dot.components[comp].get("kind") == "dvc":
            target = target.with_suffix("")           # the pointer `x.dvc` pins the data file `x` beside it
            if not target.exists():
                raise DotError(f"{dot.coordinate}: DVC component {comp!r} is not pulled ({target})")
        out[arg] = target
    return out


def _check_needs(cls, who: str) -> None:
    """A specialist's declared `needs` (registry observable names) must all be wired, or the
    folder does not compose (agent/obs_registry.py check_needs)."""
    needs = getattr(cls, "needs", ())
    if needs:
        from dominions.agent.obs_registry import RegistryError, check_needs
        try:
            check_needs(who, needs)
        except RegistryError as e:
            raise DotError(str(e)) from e


def compose_staff(dot: Dot, *, gamedata_db: Path | None = None):
    """The intelligence `Staff` this folder describes (`[intel]`, documents/agent-harness-
    loops.md section 4): one tracker per `[[intel.staff]]` entry, in order. Each entry's
    `components` map (constructor argument -> component name) resolves to the VERIFIED
    file behind that component; a name the manifest does not carry is an error, never a
    default. A tracker whose constructor takes `gamedata_db` receives `[intel].gamedata`
    (or the `gamedata_db` override); an unpulled placeholder is refused, not read."""
    from dominions.agent.beliefs import Staff
    intel = dot.harness.get("intel")
    if intel is None:
        raise DotError(f"{dot.coordinate}: harness.toml has no [intel] section (no intelligence staff)")
    division_root = Path(__file__).resolve().parents[1]
    gamedata = gamedata_db or (division_root / intel["gamedata"] if intel.get("gamedata") else None)
    if gamedata is not None and (not gamedata.exists() or gamedata.stat().st_size == 0):
        raise DotError(f"{dot.coordinate}: [intel].gamedata {gamedata} is absent or an unpulled DVC placeholder (dvc pull)")
    trackers = []
    attach_odds = []
    for entry in intel.get("staff", []):
        cls = _import(entry["tracker"])
        _check_needs(cls, entry["tracker"])
        kwargs = dict(entry.get("params", {}))
        kwargs.update(_resolve_components(dot, entry.get("components", {}), f"staff entry {entry['tracker']}"))
        if gamedata is not None and "gamedata_db" in inspect.signature(cls).parameters and "gamedata_db" not in kwargs:
            kwargs["gamedata_db"] = gamedata
        tracker = cls(**kwargs)
        trackers.append(tracker)
        if type(tracker).__name__ == "AttackOdds":
            attach_odds.append(tracker)
    staff = Staff(trackers)
    if attach_odds:
        # let CampaignPlan size stacks with the SAME model AttackOdds prices with, instead of
        # loading a second copy or guessing (agent/beliefs/campaign.py)
        from dominions.agent.beliefs.campaign import CampaignPlan as _Campaign
        staff.attach_odds_model = lambda store: _Campaign.attach_odds_model(store, attach_odds[0])
    return staff


def set_tier(dot: Dot, tier: str) -> dict:
    """Re-write the manifest with a new tier -- the ONLY field a verdict changes. The
    components and their hashes are untouched, so the coordinate keeps its identity; `latest`
    skips a `rejected` dot, which is how a child that lost its A/B never becomes the default."""
    agent = dot.manifest["agent"]
    comps = {k: {"role": c["role"], "kind": c.get("kind", "file"), "pointer": c["pointer"],
                 "source": c.get("source", c["pointer"])} for k, c in dot.manifest["components"].items()}
    return write_manifest(dot.path, coordinate=agent["coordinate"], parent=agent.get("parent") or None,
                          tier=tier, components=comps)


def write_manifest(path: Path, *, coordinate: str, parent: str | None, tier: str, components: dict[str, dict]) -> dict:
    """Hash every component and write manifest.toml (Gambit's schema 1)."""
    path = Path(path)
    comps = {}
    for name, c in components.items():
        target = path / c["pointer"]
        comps[name] = {"role": c["role"], "kind": c.get("kind", "file"), "pointer": c["pointer"],
                       "fp": fingerprint(c.get("kind", "file"), target), "source": c.get("source", c["pointer"])}
    doc = {"agent": {"coordinate": coordinate, "parent": parent or "", "tier": tier, "schema": 1,
                     "composition_hash": composition_hash(comps)}, "components": comps}
    lines = ["# agent manifest -- the Dominions harness dot (agent/dot.py). DO NOT rename this dir.", "", "[agent]"]
    for k, v in doc["agent"].items():
        lines.append(f'{k} = {v}' if isinstance(v, int) else f'{k} = "{v}"')
    for name, c in comps.items():
        lines += ["", f"[components.{name}]"] + [f'{k} = "{v}"' for k, v in c.items()]
    (path / "manifest.toml").write_text("\n".join(lines) + "\n")
    return doc
