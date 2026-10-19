#!/usr/bin/env python3
"""Genetic search over pretender designs, scored by AI-vs-AI games.

Plain-English intent: a pretender is the one big decision made before turn 1.
This module breeds designs (`arena.pretender.PretenderSpec`) and lets the
ENGINE'S OWN AI play each one for our nation against AI opponents (the runner's
`seat_ai` + `referee` mode), so what the search measures is "how well does this
god do under the in-game AI's play" -- a first, cheap RL-shaped task whose
answer is a reproducible spec, not a memory of one game. The in-game AI is not
an optimal player, so a winner here is a winner FOR THAT POLICY; the same
search reruns unchanged once our own agent plays the seat.

Fitness is pluggable (`SCORERS`), and the choice of scorer decides whether the
search can search at all:

* `win_loss` -- the original ruling: the share of games the engine decided in
  our favour. It is a SATURATING score on a `games_per_design`-step ladder: at
  four games it takes five values and its ceiling, 1.0, is reachable by luck.
  Measured 2026-09-15: the design this search shipped (`ga:t200_pool run
  68fd2561 gen 0 fitness 1.0`) wins 5 of 8, not 8 of 8, when replayed -- a
  generation-0 random seed whose 4/4 was noise, and once a member sits on the
  ceiling no later generation can beat it (`best` only moves on a strict
  improvement) and every elite ties. The search ran; it had nothing left to
  climb. Keep this scorer only to reproduce that history.
* `win_margin` -- the SAME win count, kept as the primary axis, plus one
  sub-win tiebreaker worth strictly less than a win (sooner wins, longer
  stands), and a top strictly below 1.0 that no design can reach. No path or
  strategy knowledge whatever: this is the unbiased fix.
* `win_margin_catalogue` -- `win_margin` modulated by how much of the empire's
  OWN declared ritual catalogue (`configs/magic_strategy_graphs.yaml`) this
  god can cast, counting a profile it reaches only by wearing boosters it can
  FORGE ITSELF (`booster_reach`) at half weight.
* `win_margin_golem` -- the same, pointed at the ONE ritual the user named:
  Golem, Astral 3 + Earth 2 on a single caster. A scorer aimed at one ritual is
  a stated bias; it is for the case where the whole-catalogue search does not
  reach the target, and stating it is the point. Play strength stays primary (a design that never wins
  scores zero however many paths it holds); coverage only breaks the tie the
  outcome cannot break. This exists because the arena hands OUR seat to the
  ENGINE's AI, which does not cast our summon catalogue -- so an outcome-only
  score cannot price the path access our own harness needs. Measured
  2026-09-15, 8 games each: a catalogue-covering rainbow (Earth 5 / Astral 3,
  100% of the catalogue) wins 3 where the shipped god, which reaches 2 of 11
  profiles, wins 5 -- Fisher p = 0.62, i.e. the outcome score cannot tell the
  two apart AT ALL. It does not merely undervalue path access; at this sample
  size it carries no information about it, so between such designs an
  outcome-only search chooses on noise. Coverage is the tiebreaker that noise
  would otherwise decide.

A search that never improves on its generation-0 population did not search; the
result records that verdict and the CLI exits non-zero on it, and the finalist
is always REPLAYED over `confirm_games` fresh games before it is believed.

Genome = the spec's design fields: chassis (the forms the client offers this
nation), awakening, dominion, six scales (each within the client's own range
for this nation), eight paths. Bless stays empty (two effect ids decoded) and
is a known gap, not a choice. Every child is REPAIRED to the point budget with
the CAPTURED cost model (`arena.pretender.NationRules`, read off the client's
designer) before it is played, because the engine enforces no budget on an
uploaded god (measured 2026-09-02).

Cost and throughput: one design = one warm build (~18 s) + `games` hosted in
parallel (one core each, ~0.5 s/turn); the cached warm game is purged after
scoring. Everything is written under `<work>/<name>/`: `ledger.jsonl` (every
design ever scored: hash, spec, generation, fitness, summary path),
`genNN/population.json`, `best.json`; MLflow gets one parent run with
per-generation metrics and one child run per design (the runner's).

Config (JSON):
    {
      "name": "ga_ma_ulm_winloss",
      "job": { ...a runner job minus name/pretender/games/workers: game, template,
               seat_ai, referee, turns, metrics, engine, mlflow_experiment },
      "chassis": ["Master Alchemist", "Titan of the Forge"],   # default: every form the client offers
      "population": 12, "generations": 5, "elite": 2, "games_per_design": 4,
      "parallel_designs": 6, "mutation_rate": 0.3, "crossover_rate": 0.6,
      "max_path_level": 6, "scorer": "win_margin", "seed": 7, "base_port": 16700,
      "confirm_games": 16,      # fresh games the finalist is replayed over (0 = off)
      "pool": {"hosts": ["studio", "macbook", "mini"]}   # optional: spread designs over the free local boxes
    }
With `pool`, each design is a self-contained runner job (`arena/remote.py`) placed
on whichever pool host has `games_per_design` cores free (`scripts/remote_pool.py`,
reserved cores never touched); `parallel_designs` is then the pool's capacity.
CLI:  python3 -m dominions.arena.pretender_ga config.json --work /work --cache /cache
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from dominions.arena import game_factory as gf
from dominions.arena import pretender as pr
from dominions.arena import runner as rn

#: the catalogue letters (`agent.beliefs.research_rules.PATHS`) a pretender can hold.
#: Glamour ("G") is a mage-only path with no pretender slot, so a profile that
#: needs it is unreachable by ANY god and is left out of the coverage share.
_CATALOGUE_LETTERS = {"F": "fire", "A": "air", "W": "water", "E": "earth",
                      "S": "astral", "D": "death", "N": "nature", "B": "blood"}


def win_loss(summary: dict, spec: pr.PretenderSpec) -> float:
    """The original ruling: wins over games, nothing else. SATURATING -- see the
    module docstring for why that is what froze the shipped search."""
    del spec
    return summary["wins"] / max(1, summary["games"])


def win_margin(summary: dict, spec: pr.PretenderSpec) -> float:
    """The win count, kept whole, plus ONE sub-win tiebreaker: `(wins + margin)
    / (games + 1)` with `margin` in [0, 0.5].

    `margin` is half "how soon the wins landed" (mean `1 - turns/cap` over the
    won games) and half "how long we stood in the losses" (mean `turns/cap`
    over the rest), the pair scaled to at most half a win. Because margin can
    never reach 1, one more win always outranks any margin whatever, so this
    NEVER reorders what `win_loss`
    already separates -- it only orders designs `win_loss` ties. Dividing by
    `games + 1` keeps the top strictly below 1.0, so no design can sit on a
    ceiling and freeze the search.

    Measured 2026-09-15, and the reason this is not a plain per-game mean: a
    per-game blend let eight stalemates (no win, no loss, 200-turn cap)
    outrank two wins and six defeats. Win rate is the user's ruling and stays
    the primary axis; standing longer is worth something only between designs
    that won the same number of games."""
    del spec
    cap = max(1, summary["turns"])
    outcomes = summary["outcomes"]
    if not outcomes:
        return 0.0
    won = [min(1.0, o["hosted_turns"] / cap) for o in outcomes if o["won"]]
    lost = [min(1.0, o["hosted_turns"] / cap) for o in outcomes if not o["won"]]
    speed = (sum(1.0 - s for s in won) / len(won)) if won else 0.0
    stand = (sum(lost) / len(lost)) if lost else 0.0
    margin = 0.25 * speed + 0.25 * stand    # in [0, 0.5]: never worth half a win, so never worth a win
    return (len(won) + margin) / (len(outcomes) + 1)


#: which BaseU slot column each BaseI `type` occupies. Barding is a mount's, not the
#: wearer's, and is never counted. A two-handed weapon takes both hand slots.
_ITEM_SLOT = {"helm": "head", "crown": "head", "armor": "body", "boots": "foot",
              "misc": "misc", "1-h wpn": "hand", "2-h wpn": "hand", "shield": "hand",
              "missile": "hand"}
_SLOT_COLUMNS = ("head", "body", "foot", "misc", "hand")


def _int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def booster_reach(spec: pr.PretenderSpec, gamedata_db: Path, *, max_constlevel: int = 9) -> dict:
    """The path levels this god reaches WEARING boosters it can forge ITSELF.

    Plain English: a pretender does not have to be born with a path level to
    cast at it -- a forged item can carry the last point. But two things gate
    that, and both are per-CHASSIS facts in gamedata, not assumptions carried
    over from an ordinary mage: the item needs a SLOT this chassis actually has
    (`BaseU.head/body/foot/misc/hand` -- a Monolith has one misc slot and
    nothing else; a Great White Stag has no head and no feet), and SOMEONE has
    to forge it. This function takes the strictest reading of "the empire can
    get it on its own": the god forges its own boosters, so an item counts only
    while the god ALREADY meets that item's own forging paths. Nothing here
    depends on empowerment or on another caster.

    Fixpoint, because a booster can unlock the next one. `max_constlevel` is the
    Construction research the empire is assumed to reach.

    Measured 2026-09-15 on this gamedata: Astral 2 + Earth 2 on any chassis with
    a free misc slot forges the Coin of Meteoritic Iron (BaseI 372, Construction
    5, forged at S2/E2, gives S+1) and so casts Golem (Astral 3 + Earth 2)
    without ever buying Astral 3."""
    con = pr._open(Path(gamedata_db))
    try:
        chassis = pr.chassis_data(Path(gamedata_db), spec.chassis)
        row = con.execute(
            f"SELECT {', '.join(_SLOT_COLUMNS)} FROM BaseU WHERE CAST(id AS INTEGER) = ?", (chassis.id,)).fetchone()
        slots = {name: _int(value) for name, value in zip(_SLOT_COLUMNS, row or ())}
        columns = ", ".join(("id", "name", "type", "constlevel", "mainpath", "mainlevel",
                             "secondarypath", "secondarylevel", *_CATALOGUE_LETTERS))
        items = [dict(zip(("id", "name", "type", "constlevel", "mainpath", "mainlevel",
                           "secondarypath", "secondarylevel", *_CATALOGUE_LETTERS), r))
                 for r in con.execute(f"SELECT {columns} FROM BaseI")]
    finally:
        con.close()
    usable = []
    for item in items:
        slot = _ITEM_SLOT.get(str(item["type"]).strip())
        gain = {_CATALOGUE_LETTERS[k]: _int(item[k]) for k in _CATALOGUE_LETTERS if _int(item[k]) > 0}
        if slot is None or not gain or not slots.get(slot):
            continue
        if not 1 <= _int(item["constlevel"]) <= max_constlevel:
            continue
        usable.append({"name": item["name"], "slot": slot,
                       "hands": 2 if str(item["type"]).strip() == "2-h wpn" else 1,
                       "constlevel": _int(item["constlevel"]), "gain": gain,
                       "forge": {_CATALOGUE_LETTERS[p]: _int(lvl)
                                 for p, lvl in ((item["mainpath"], item["mainlevel"]),
                                                (item["secondarypath"], item["secondarylevel"]))
                                 if str(p).strip() in _CATALOGUE_LETTERS and _int(lvl) > 0}})
    paths = {p: spec.paths.get(p, 0) for p in pr.PATHS}
    free = dict(slots)
    worn: list[dict] = []
    while True:
        best = None
        for item in usable:
            cost = item["hands"] if item["slot"] == "hand" else 1
            if item in worn or free.get(item["slot"], 0) < cost:
                continue
            if not all(paths.get(p, 0) >= lvl for p, lvl in item["forge"].items()):
                continue    # the god cannot forge it and nothing else here may be assumed to
            lift = sum(max(0, lvl) for lvl in item["gain"].values())
            if best is None or lift > best[0]:
                best = (lift, cost, item)
        if best is None:
            break
        _, cost, item = best
        free[item["slot"]] -= cost
        worn.append(item)
        for p, lvl in item["gain"].items():
            paths[p] = paths.get(p, 0) + lvl
    return {"paths": paths, "slots": slots, "max_constlevel": max_constlevel,
            "items": [{"name": i["name"], "slot": i["slot"], "constlevel": i["constlevel"],
                       "gain": i["gain"], "forge": i["forge"]} for i in worn]}


#: the one ritual the user named as the concrete target for this design pass:
#: Golem (spell 1097, chassis 471) needs Astral 3 AND Earth 2 on ONE caster,
#: Construction 6, and 35 astral gems a cast. The id is the profile in
#: `configs/magic_strategy_graphs.yaml`, whose requirement is already checked
#: against gamedata by `magic_strategy.validate_ritual_rules`.
GOLEM_PROFILE = "astral_earth_golem_combatant"


def catalogue_coverage(spec: pr.PretenderSpec, config_path: Path | None = None,
                       gamedata_db: Path | None = None,
                       profiles: tuple[str, ...] | None = None) -> dict:
    """What share of the empire's OWN declared ritual catalogue this god can
    cast, straight off `configs/magic_strategy_graphs.yaml` -- the same file the
    summon lane decides from, so no path preference is invented here.

    Three tiers, because they are not the same promise. A profile is `reached`
    when the god's OWN levels meet it on turn one (full credit). It is `boosted`
    when they meet it only while the god wears boosters it can forge itself
    (`booster_reach`) -- real, but it costs Construction research, gems and a
    slot, and it arrives later, so it counts HALF. Everything else is `missed`
    and earns a quarter of `_progress`, how much of the requirement is in hand:
    a requirement that pays nothing until every path lands at once is a step,
    and a step is not something a search can climb.

    Returns the profiles as well as the share, because the share alone hides
    WHICH strategy a design locks out. `profiles` narrows the scoring to named
    profile ids -- used to point a search at ONE verified target instead of the
    whole catalogue; an id that is not in the catalogue is refused, never
    quietly dropped."""
    from dominions.agent import magic_strategy
    config = magic_strategy.load(config_path) if config_path else magic_strategy.load()
    if profiles is not None:
        known = {p["id"] for p in config["profiles"]}
        unknown = sorted(set(profiles) - known)
        if unknown:
            raise InvalidGAConfig(f"catalogue profiles not in the magic graph: {unknown}")
    reach = booster_reach(spec, gamedata_db or pr._default_gamedata())
    reached, boosted, missed, unreachable = [], [], [], []
    credit = 0.0
    for profile in config["profiles"]:
        need = profile.get("paths") or {}
        if not need or (profiles is not None and profile["id"] not in profiles):
            continue
        if not set(need).issubset(_CATALOGUE_LETTERS):
            unreachable.append(profile["id"])   # needs a path no pretender has a slot for
            continue
        if all(spec.paths.get(_CATALOGUE_LETTERS[k], 0) >= v for k, v in need.items()):
            reached.append(profile["id"])
            credit += 1.0
        elif all(reach["paths"].get(_CATALOGUE_LETTERS[k], 0) >= v for k, v in need.items()):
            boosted.append(profile["id"])
            credit += 0.5
        else:
            missed.append(profile["id"])
            credit += 0.25 * _progress(need, spec.paths, reach["paths"])
    priced = len(reached) + len(boosted) + len(missed)
    if not priced:
        raise InvalidGAConfig("the magic catalogue declares no pretender-reachable ritual to score")
    return {"share": credit / priced,
            "reached": sorted(reached), "boosted": sorted(boosted), "missed": sorted(missed),
            "not_pretender_reachable": sorted(unreachable), "booster_reach": reach}


def _progress(need: dict, own: dict, with_items: dict) -> float:
    """How far along a ritual's requirement a god is, in [0, 1).

    Measured 2026-09-15, and this is why it exists: scored as a STEP -- nothing
    until Astral 3 AND Earth 2 land together -- a search pointed at Golem bought
    Astral 3 and left Earth at 0, and five generations paid it exactly nothing
    for doing so. A requirement no partial design is ever paid for is not a
    search signal. Credit is the mean over the required paths of how much of
    each level is in hand (the better of the god's own and its booster reach),
    and it stays strictly below the 0.5 a booster-reached ritual earns, so
    being CLOSE never outranks actually being able to cast."""
    best = 0.0
    for letter, level in need.items():
        path = _CATALOGUE_LETTERS[letter]
        have = max(own.get(path, 0), with_items.get(path, 0))
        best += min(1.0, have / level) if level > 0 else 1.0
    return min(0.999, best / len(need))


def win_margin_catalogue(summary: dict, spec: pr.PretenderSpec) -> float:
    """`win_margin` modulated by catalogue coverage, half weight each way.

    Multiplicative on purpose: a god that never wins scores zero however many
    paths it holds, so play strength stays the primary axis and coverage only
    decides between designs the arena cannot separate. The arena hands our seat
    to the ENGINE's AI, which never casts our catalogue -- so this term is the
    only way the search sees the access our own harness spends the game using."""
    return win_margin(summary, spec) * (0.5 + 0.5 * catalogue_coverage(spec)["share"])


def win_margin_golem(summary: dict, spec: pr.PretenderSpec) -> float:
    """`win_margin` modulated by ONE named, gamedata-verified target instead of
    the whole catalogue: can this god cast Golem (Astral 3 + Earth 2)?

    Use it only when a search on the whole catalogue does not reach the target
    -- a scorer pointed at a single ritual is a stated bias, and stating it is
    the point. Half credit when the god needs a self-forged booster to get
    there, full credit when its own levels already do."""
    return win_margin(summary, spec) * (
        0.5 + 0.5 * catalogue_coverage(spec, profiles=(GOLEM_PROFILE,))["share"])


SCORERS = {
    "win_loss": win_loss,
    "win_margin": win_margin,
    "win_margin_catalogue": win_margin_catalogue,
    "win_margin_golem": win_margin_golem,
}


class InvalidGAConfig(ValueError):
    """The config breaks a checkable rule."""


@dataclass(frozen=True)
class GAConfig:
    name: str
    job: dict
    chassis: tuple[str, ...]
    population: int = 12
    generations: int = 5
    elite: int = 2
    games_per_design: int = 4
    parallel_designs: int = 4
    mutation_rate: float = 0.3
    crossover_rate: float = 0.6
    max_path_level: int = 6
    scorer: str = "win_margin"
    confirm_games: int = 16    #: fresh games the finalist is replayed over before it is believed (0 = off)
    seed: int = 0
    base_port: int = 16700
    awakenings: tuple[str, ...] = ("awake", "dormant", "imprisoned")
    gamedata_db: Path = field(default_factory=gf._gamedata_db)
    rules: pr.NationRules | None = None
    pool_hosts: tuple[str, ...] | None = None    #: None = this box only, in-process; else the named pool hosts
    pool_manifest: Path | None = None    #: the captured rules; loaded from the nation key when None

    def nation_rules(self) -> pr.NationRules:
        return (self.rules if self.rules is not None
                else pr.nation_rules(self.job["game"]["seat_nation"], gamedata_db=self.gamedata_db))

    @classmethod
    def from_dict(cls, d: dict, base: Path | None = None, rules: pr.NationRules | None = None) -> GAConfig:
        base = (Path(base) if base else Path.cwd()).resolve()   # per-design jobs are built elsewhere: paths must be absolute
        job = dict(d["job"])
        for key in ("name", "pretender_spec", "pretender_file", "games", "workers"):
            if key in job:
                raise InvalidGAConfig(f"job.{key} is set by the search, not the config")
        gd = job.get("gamedata_db")
        gd = (Path(os.path.expanduser(gd)) if Path(os.path.expanduser(gd)).is_absolute()
              else base / gd) if gd else gf._gamedata_db()
        job["gamedata_db"] = str(Path(gd).resolve())
        tmpl = job.get("template")
        if tmpl:
            tmpl = Path(os.path.expanduser(str(tmpl)))
            job["template"] = str((tmpl if tmpl.is_absolute() else base / tmpl).resolve())
        game = dict(job.get("game", {}))
        if "map_file" in game:
            m = Path(os.path.expanduser(str(game["map_file"])))
            game["map_file"] = str((m if m.is_absolute() else base / m).resolve())
            job["game"] = game
        cfg = cls(name=str(d["name"]), job=job, chassis=tuple(d.get("chassis", ())),
                  population=int(d.get("population", 12)), generations=int(d.get("generations", 5)),
                  elite=int(d.get("elite", 2)), games_per_design=int(d.get("games_per_design", 4)),
                  parallel_designs=int(d.get("parallel_designs", 4)),
                  mutation_rate=float(d.get("mutation_rate", 0.3)),
                  crossover_rate=float(d.get("crossover_rate", 0.6)),
                  max_path_level=int(d.get("max_path_level", 6)), scorer=str(d.get("scorer", "win_margin")),
                  confirm_games=int(d.get("confirm_games", 16)),
                  seed=int(d.get("seed", 0)), base_port=int(d.get("base_port", 16700)),
                  awakenings=tuple(d.get("awakenings", ("awake", "dormant", "imprisoned"))),
                  gamedata_db=gd, rules=rules,
                  pool_hosts=tuple(d["pool"]["hosts"]) if d.get("pool") else None,
                  pool_manifest=Path(d["pool"]["manifest"]) if d.get("pool", {}).get("manifest") else None)
        problems = []
        if cfg.population < 2 or cfg.generations < 1 or cfg.games_per_design < 1 or cfg.parallel_designs < 1:
            problems.append("population >= 2, generations/games_per_design/parallel_designs >= 1")
        if not 0 <= cfg.elite < cfg.population:
            problems.append("elite must be in 0..population-1")
        if cfg.scorer not in SCORERS:
            problems.append(f"unknown scorer {cfg.scorer!r} (known: {sorted(SCORERS)})")
        if cfg.confirm_games < 0:
            problems.append("confirm_games must be >= 0 (0 turns the finalist replay off)")
        if not job.get("seat_ai") or not job.get("referee"):
            problems.append("job.seat_ai and job.referee are required: the engine's AI must play the seat")
        if not job.get("template") or not Path(job["template"]).exists():
            problems.append("job.template (a captured newlords file to render designs onto) must exist")
        if not 1 <= cfg.max_path_level <= 10:
            problems.append("max_path_level must be in 1..10")
        for a in cfg.awakenings:
            if a not in pr.AWAKENINGS:
                problems.append(f"unknown awakening {a!r}")
        if problems:
            raise InvalidGAConfig("; ".join(problems))
        return cfg

    @classmethod
    def load(cls, path: Path) -> GAConfig:
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text()), base=path.parent)


# --- genome ------------------------------------------------------------------------

def chassis_pool(cfg: GAConfig) -> list[str]:
    """The chassis the search may use: the config's list, else every form the
    client offers this nation (the captured rules) -- either way only forms the
    capture priced AND gamedata describes (innate paths, base dominion), so a
    design can always be priced and rendered."""
    rules = cfg.nation_rules()
    names = list(cfg.chassis) or sorted(rules.chassis)
    pool, left_out = [], []
    for name in names:
        if name not in rules.chassis:
            left_out.append(f"{name} (not offered to {rules.nation})")
            continue
        try:
            ch = pr.chassis_data(cfg.gamedata_db, name)
            for axis in pr.SCALES:
                rules.scale_range(axis, name, ch.scale_shift)      # raises for an unmeasured modifier form
        except pr.InvalidPretenderSpec as exc:
            left_out.append(f"{name} ({str(exc)[:60]})")
            continue
        pool.append(name)
    if not pool:
        raise InvalidGAConfig(f"no usable chassis among {names}: {left_out}")
    if left_out:
        print(f"chassis left out: {left_out}", file=sys.stderr)
    return pool


def _clamp_to_chassis(spec: pr.PretenderSpec, ch: pr.ChassisData, cfg: GAConfig) -> pr.PretenderSpec:
    rules = cfg.nation_rules()
    paths = {p: max(ch.innate.get(p, 0), min(cfg.max_path_level, spec.paths.get(p, ch.innate.get(p, 0))))
             for p in pr.PATHS}
    scales = {}
    for s in pr.SCALES:
        lo, hi = rules.scale_range(s, ch.name, ch.scale_shift)
        scales[s] = max(lo, min(hi, spec.scales.get(s, 0)))
    dominion = max(ch.base_dominion, min(ch.base_dominion + len(rules.dominion_steps), spec.dominion))
    return pr.PretenderSpec(nation=spec.nation, chassis=ch.name, awakening=spec.awakening,
                            dominion=dominion, scales=scales, paths=paths, bless=(), name=spec.name,
                            rationale=spec.rationale)


def _scale_step_down_saves(rules: pr.NationRules, axis: str, value: int, ch: pr.ChassisData) -> bool:
    """One click toward the unfavourable side lowers the total only where the
    capture says so (a click that the client refuses, or that costs, is no sink)."""
    lo, _ = rules.scale_range(axis, ch.name, ch.scale_shift)
    if value <= lo:
        return False
    fav, unfav = rules.scale_cost[axis]
    return (fav + fav[-1:] * 3)[value - 1] > 0 if value > 0 else (unfav + unfav[-1:] * 3)[-value] < 0


def repair(spec: pr.PretenderSpec, cfg: GAConfig, rng: random.Random) -> pr.PretenderSpec:
    """Bring a design within its point budget by taking back random purchases
    (a path level, a dominion candle, a favourable scale click) until the
    manual's cost model says it fits. Terminates: the bare chassis always fits."""
    ch = pr.chassis_data(cfg.gamedata_db, spec.chassis)
    rules = cfg.nation_rules()
    spec = _clamp_to_chassis(spec, ch, cfg)
    for _ in range(10_000):
        c = pr.cost(spec, cfg.gamedata_db, rules)
        if c.remaining >= 0:
            return spec
        sinks = [("path", p) for p in pr.PATHS if spec.paths[p] > ch.innate.get(p, 0)]
        sinks += [("scale", s) for s in pr.SCALES if _scale_step_down_saves(rules, s, spec.scales[s], ch)]
        if spec.dominion > ch.base_dominion:
            sinks.append(("dominion", ""))
        if spec.awakening != "imprisoned":
            sinks.append(("awakening", ""))
        kind, key = rng.choice(sinks)
        paths, scales = dict(spec.paths), dict(spec.scales)
        dominion, awakening = spec.dominion, spec.awakening
        if kind == "path":
            paths[key] -= 1
        elif kind == "scale":
            scales[key] -= 1
        elif kind == "dominion":
            dominion -= 1
        else:
            awakening = "dormant" if awakening == "awake" else "imprisoned"
        spec = pr.PretenderSpec(nation=spec.nation, chassis=spec.chassis, awakening=awakening,
                                dominion=dominion, scales=scales, paths=paths, name=spec.name,
                                rationale=spec.rationale)
    raise RuntimeError("repair did not converge")   # unreachable by construction


def random_spec(cfg: GAConfig, rng: random.Random, pool: list[str]) -> pr.PretenderSpec:
    ch = pr.chassis_data(cfg.gamedata_db, rng.choice(pool))
    paths = {p: ch.innate.get(p, 0) + (rng.randint(0, cfg.max_path_level) if rng.random() < 0.5 else 0)
             for p in pr.PATHS}
    rules = cfg.nation_rules()
    scales = {s: rng.randint(*rules.scale_range(s, ch.name, ch.scale_shift)) for s in pr.SCALES}
    spec = pr.PretenderSpec(nation=cfg.job["game"]["seat_nation"], chassis=ch.name,
                            awakening=rng.choice(cfg.awakenings),
                            dominion=ch.base_dominion + rng.randint(0, 5), scales=scales, paths=paths,
                            name="GA design", rationale=("ga:random",))
    return repair(spec, cfg, rng)


def mutate(spec: pr.PretenderSpec, cfg: GAConfig, rng: random.Random, pool: list[str]) -> pr.PretenderSpec:
    """One gene changes by one step (a chassis swap re-clamps the rest)."""
    gene = rng.choice(["chassis", "awakening", "dominion", "scale", "path"])
    paths, scales = dict(spec.paths), dict(spec.scales)
    chassis, awakening, dominion = spec.chassis, spec.awakening, spec.dominion
    if gene == "chassis" and len(pool) > 1:
        chassis = rng.choice([c for c in pool if c != chassis])
    elif gene == "awakening":
        awakening = rng.choice([a for a in cfg.awakenings if a != awakening] or [awakening])
    elif gene == "dominion":
        dominion += rng.choice((-1, 1))
    elif gene == "scale":
        s = rng.choice(pr.SCALES)
        scales[s] = scales.get(s, 0) + rng.choice((-1, 1))
    else:
        p = rng.choice(pr.PATHS)
        paths[p] = paths.get(p, 0) + rng.choice((-1, 1))
    child = pr.PretenderSpec(nation=spec.nation, chassis=chassis, awakening=awakening, dominion=dominion,
                             scales=scales, paths=paths, name="GA design",
                             rationale=(f"ga:mutate:{gene} of {spec.content_hash()[:8]}",))
    return repair(child, cfg, rng)


def crossover(a: pr.PretenderSpec, b: pr.PretenderSpec, cfg: GAConfig, rng: random.Random) -> pr.PretenderSpec:
    """Uniform crossover: the chassis from one parent, every other gene from either."""
    lead, other = (a, b) if rng.random() < 0.5 else (b, a)
    child = pr.PretenderSpec(
        nation=a.nation, chassis=lead.chassis,
        awakening=rng.choice((a.awakening, b.awakening)),
        dominion=rng.choice((a.dominion, b.dominion)),
        scales={s: rng.choice((a.scales.get(s, 0), b.scales.get(s, 0))) for s in pr.SCALES},
        paths={p: rng.choice((a.paths.get(p, 0), b.paths.get(p, 0))) for p in pr.PATHS},
        name="GA design", rationale=(f"ga:cross {a.content_hash()[:8]} x {b.content_hash()[:8]}",))
    del other
    return repair(child, cfg, rng)


# --- evaluation ---------------------------------------------------------------------

def _design_job(cfg: GAConfig, spec: pr.PretenderSpec, gen_dir: Path, gen: int,
                *, games: int | None = None, label: str | None = None) -> rn.JobSpec:
    h = spec.content_hash()[:12]
    spec_path = gen_dir / f"{h}.json"
    spec_path.write_text(spec.to_json())
    games = cfg.games_per_design if games is None else games
    d = {**cfg.job, "name": label or f"g{gen:02d}_{h}", "pretender_spec": str(spec_path),
         "games": games, "workers": games}
    return rn.JobSpec.from_dict(d, base=gen_dir)


def evaluate(cfg: GAConfig, spec: pr.PretenderSpec, gen: int, slot: int, gen_dir: Path, cache: Path,
             *, run_job=rn.run_job, pool=None, games: int | None = None, label: str | None = None) -> dict:
    """Score one design: render, validate (the only budget gate), play -- on
    this box in-process, or on a pool host as a self-contained job -- purge
    its warm game from the cache, return the runner summary + fitness."""
    v = pr.validate(spec, cfg.gamedata_db, cfg.nation_rules())
    if v.cost.remaining < 0:
        raise RuntimeError(f"a design reached evaluation outside its budget: {spec.to_dict()} -> {v.cost}")
    job = _design_job(cfg, spec, gen_dir, gen, games=games, label=label)
    if pool is None:
        summary = run_job(job, gen_dir, cache, build_port=cfg.base_port + slot)
        slot_dir = Path(cache) / gf.spec_key(job.game, gen_dir / job.name / "pretender.2h")
        shutil.rmtree(slot_dir, ignore_errors=True)
    else:
        summary = _evaluate_on_pool(cfg, job, gen_dir, pool)
    summary["fitness"] = SCORERS[cfg.scorer](summary, spec)
    summary["design_hash"] = spec.content_hash()
    summary["cost"] = v.cost.__dict__
    return summary


def _evaluate_on_pool(cfg: GAConfig, job: rn.JobSpec, gen_dir: Path, pool) -> dict:
    """Render here, ship a self-contained job to a pool host with
    `games_per_design` free cores, run it there, bring the summary back (and
    log it to MLflow from here, since the host has no lab helper)."""
    from dominions.arena import remote
    god = pr.render(pr.PretenderSpec.load(job.pretender_spec), job.template.read_bytes(), job.gamedata_db)
    job_dir = gen_dir / job.name
    job_dir.mkdir(exist_ok=True)
    (job_dir / "pretender.2h").write_bytes(god)
    d = {"name": job.name, "game": {"map_file": str(job.game.map_file), "seat_nation": job.game.seat_nation,
                                    "opponents": [list(o) for o in job.game.opponents], "indepstr": job.game.indepstr,
                                    "magicsites": job.game.magicsites, "era": job.game.era, "name": job.game.name},
         "seat_ai": job.seat_ai, "referee": job.referee, "games": job.games, "turns": job.turns,
         "workers": job.workers, "metrics": list(job.metrics)}
    remote.package_job(d, pretender_file=job_dir / "pretender.2h", map_file=job.game.map_file, out_dir=job_dir)
    with pool.slot(cfg.games_per_design) as s:
        summary = remote.run_on(s, job_dir, port=cfg.base_port + s.index)
        summary["host"] = s.host.name
    (job_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    _log_design(cfg, job, summary)
    return summary


def _log_design(cfg: GAConfig, job: rn.JobSpec, summary: dict) -> None:
    experiment = cfg.job.get("mlflow_experiment")
    if not experiment:
        return
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
        from scripts import te_mlflow
    except Exception:  # noqa: BLE001
        return
    with te_mlflow.start_run(experiment, job.name, params={
        "games": job.games, "turns": job.turns, "seat": job.game.seat_nation, "host": summary.get("host"),
        "pretender_sha256": summary.get("pretender_sha256"), "seat_ai": job.seat_ai, "referee": job.referee,
    }) as run:
        run.log_metrics({"wins": summary["wins"], "decided": summary["decided"],
                         "build_seconds": summary["build_seconds"], "play_seconds": summary["play_seconds"]})


def _select(rng: random.Random, scored: list[tuple[pr.PretenderSpec, float]], k: int = 3) -> pr.PretenderSpec:
    """Tournament of k: the fittest of a random handful."""
    return max(rng.sample(scored, min(k, len(scored))), key=lambda sf: sf[1])[0]


def run_search(cfg: GAConfig, work_root: Path, cache_root: Path, *, run_job=rn.run_job) -> dict:
    work = Path(work_root) / cfg.name
    if work.exists():
        raise InvalidGAConfig(f"work dir already exists (a search never overwrites results): {work}")
    work.mkdir(parents=True)
    rng = random.Random(cfg.seed)
    pool = chassis_pool(cfg)
    hosts = None
    parallel = cfg.parallel_designs
    if cfg.pool_hosts is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
        from scripts.remote_pool import MANIFEST, Pool
        hosts = Pool.load(cfg.pool_manifest or MANIFEST, list(cfg.pool_hosts))
        parallel = max(1, sum(h.usable // cfg.games_per_design for h in hosts.hosts))
        print(f"pool: {parallel} designs in parallel\n{hosts.status()}", file=sys.stderr)
    (work / "config.json").write_text(json.dumps({**cfg.__dict__, "gamedata_db": str(cfg.gamedata_db),
                                                  "chassis_pool": pool}, indent=2, default=str))
    population = [random_spec(cfg, rng, pool) for _ in range(cfg.population)]
    ledger = open(work / "ledger.jsonl", "a")
    known: dict[str, float] = {}
    history, best, best_gen = [], None, -1
    t0 = time.perf_counter()
    for gen in range(cfg.generations):
        gen_dir = work / f"gen{gen:02d}"
        gen_dir.mkdir()
        # one evaluation per DISTINCT design: two children can breed identical (measured:
        # the 200-turn run died on the second one's work dir already existing)
        first: dict[str, int] = {}
        for i, s in enumerate(population):
            first.setdefault(s.content_hash(), i)
        todo = [(i, population[i]) for h, i in first.items() if h not in known]

        def one(item):
            i, spec = item
            return i, evaluate(cfg, spec, gen, i, gen_dir, cache_root, run_job=run_job, pool=hosts)
        with ThreadPoolExecutor(max_workers=parallel) as pool_:
            for i, summary in pool_.map(one, todo):
                spec = population[i]
                known[spec.content_hash()] = summary["fitness"]
                ledger.write(json.dumps({"generation": gen, "hash": spec.content_hash(), "spec": spec.to_dict(),
                                         "fitness": summary["fitness"], "wins": summary["wins"],
                                         "decided": summary["decided"], "games": summary["games"],
                                         "errors": summary["errors"], "job": summary["job"],
                                         "host": summary.get("host", "studio")}) + "\n")
                ledger.flush()
        scored = [(s, known[s.content_hash()]) for s in population]
        scored.sort(key=lambda sf: sf[1], reverse=True)
        fits = [f for _, f in scored]
        gen_best = scored[0]
        if best is None or gen_best[1] > best[1]:
            best, best_gen = gen_best, gen
            (work / "best.json").write_text(json.dumps({"generation": gen, "fitness": best[1],
                                                        "spec": best[0].to_dict()}, indent=2))
        history.append({"generation": gen, "best": fits[0], "mean": sum(fits) / len(fits),
                        # a population whose top score is shared has no gradient left at the top:
                        # this is the number that was 12 of 12 on the run that shipped a gen-0 seed
                        "tied_at_top": sum(1 for f in fits if f == fits[0]),
                        "evaluated": len(todo), "distinct_seen": len(known),
                        "seconds": round(time.perf_counter() - t0, 1)})
        (gen_dir / "population.json").write_text(json.dumps(
            [{"fitness": f, "spec": s.to_dict()} for s, f in scored], indent=2))
        print(json.dumps(history[-1]), flush=True)
        if gen + 1 == cfg.generations:
            break
        # next generation: elites carried, the rest bred
        nxt = [s for s, _ in scored[:cfg.elite]]
        while len(nxt) < cfg.population:
            if rng.random() < cfg.crossover_rate:
                child = crossover(_select(rng, scored), _select(rng, scored), cfg, rng)
            else:
                child = _select(rng, scored)
            if rng.random() < cfg.mutation_rate or child.content_hash() in known:
                child = mutate(child, cfg, rng, pool)
            nxt.append(child)
        population = nxt
    ledger.close()
    winner = _stamp(best[0], cfg, best_gen, best[1])
    result = {"search": cfg.name, "scorer": cfg.scorer, "generations": history,
              "best": {"fitness": best[1], "generation": best_gen, "spec": winner.to_dict()},
              "searched": best_gen > 0,
              "distinct_designs": len(known), "seconds": round(time.perf_counter() - t0, 1)}
    # recorded whatever the scorer was: which declared rituals the winner locks out
    # is a fact about the design, not a property of the score that picked it.
    result["best"]["catalogue"] = catalogue_coverage(winner, gamedata_db=cfg.gamedata_db)
    golem = catalogue_coverage(winner, gamedata_db=cfg.gamedata_db, profiles=(GOLEM_PROFILE,))
    result["best"]["golem"] = {"own_paths": GOLEM_PROFILE in golem["reached"],
                               "with_self_forged_boosters": GOLEM_PROFILE in golem["boosted"],
                               "items": result["best"]["catalogue"]["booster_reach"]["items"]}
    if not result["searched"]:
        result["verdict"] = (f"NO SEARCH: the best design is a generation-0 random seed at fitness {best[1]} and "
                             f"{cfg.generations - 1} later generation(s) never beat it. Its score is a seed's luck, "
                             f"not a result -- check `tied_at_top` per generation and the scorer's ceiling.")
        print(result["verdict"], file=sys.stderr)
    if cfg.confirm_games:
        # the whole defect this search shipped was believing a small-sample score:
        # replay the finalist over fresh games and record BOTH numbers, never one.
        confirm_dir = work / "confirm"
        confirm_dir.mkdir()
        summary = evaluate(cfg, winner, cfg.generations, 0, confirm_dir, cache_root, run_job=run_job,
                           pool=hosts, games=cfg.confirm_games, label="confirm")
        result["confirmed"] = {"games": summary["games"], "wins": summary["wins"],
                               "decided": summary["decided"], "fitness": summary["fitness"],
                               "search_fitness": best[1]}
        print(json.dumps(result["confirmed"]), flush=True)
    (work / "result.json").write_text(json.dumps(result, indent=2))
    (work / "best.json").write_text(json.dumps(result["best"], indent=2))
    (work / "winner.spec.json").write_text(winner.to_json())
    _log_mlflow(cfg, result, work)
    return result


def _stamp(spec: pr.PretenderSpec, cfg: GAConfig, gen: int, fitness: float) -> pr.PretenderSpec:
    """Carry the finalist's provenance INTO the shipped spec: which search, which
    generation, which scorer, over how many games. The design that shipped said
    only 'ga:random' + 'gen 0 fitness 1.0', which read as a result and was a seed."""
    return pr.PretenderSpec(
        nation=spec.nation, chassis=spec.chassis, awakening=spec.awakening, dominion=spec.dominion,
        scales=dict(spec.scales), paths=dict(spec.paths), bless=tuple(spec.bless), name=spec.name,
        rationale=tuple(spec.rationale) + (
            f"ga:{cfg.name} generation {gen} of {cfg.generations}",
            f"ga:scorer {cfg.scorer} = {fitness:.4f} over {cfg.games_per_design} games",
        ))


def _log_mlflow(cfg: GAConfig, result: dict, work: Path) -> None:
    experiment = cfg.job.get("mlflow_experiment")
    if not experiment:
        return
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
        from scripts import te_mlflow
    except Exception:  # noqa: BLE001 -- no helper on this box: say so, run is still on disk
        print("te_mlflow unavailable -- results are on disk only", file=sys.stderr)
        return
    with te_mlflow.start_run(experiment, cfg.name, params={
        "population": cfg.population, "generations": cfg.generations, "games_per_design": cfg.games_per_design,
        "scorer": cfg.scorer, "seed": cfg.seed, "seat_ai": cfg.job.get("seat_ai"),
        "seat": cfg.job["game"]["seat_nation"], "chassis": json.dumps(list(cfg.chassis)),
    }) as run:
        for h in result["generations"]:
            run.log_metrics({"best": h["best"], "mean": h["mean"], "evaluated": h["evaluated"],
                             "tied_at_top": h["tied_at_top"]}, step=h["generation"])
        run.log_metrics({"searched": float(result["searched"]),
                         "best_generation": result["best"]["generation"],
                         "catalogue_share": result["best"]["catalogue"]["share"],
                         "golem_own_paths": float(result["best"]["golem"]["own_paths"]),
                         "golem_with_boosters": float(result["best"]["golem"]["with_self_forged_boosters"])})
        if "confirmed" in result:
            run.log_metrics({"confirm_fitness": result["confirmed"]["fitness"],
                             "confirm_wins": result["confirmed"]["wins"],
                             "confirm_games": result["confirmed"]["games"]})
        run.log_artifact(str(work / "result.json"))
        run.log_artifact(str(work / "ledger.jsonl"))
        run.log_artifact(str(work / "best.json"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Genetic pretender search scored by AI-vs-AI games.")
    p.add_argument("config", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--best-spec", type=Path, help="write the stamped finalist spec here (ready to ship into a dot)")
    a = p.parse_args(argv)
    result = run_search(GAConfig.load(a.config), a.work, a.cache)
    print(json.dumps(result["best"], indent=2))
    if a.best_spec:
        a.best_spec.write_text(json.dumps(result["best"]["spec"], indent=1) + "\n")
    # a search whose winner is a generation-0 seed did not search: the caller must
    # see that in the exit code, not only in a line of output it may not read.
    return 0 if result["searched"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
