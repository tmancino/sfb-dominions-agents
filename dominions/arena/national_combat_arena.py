"""NATIONAL COMBAT training data, staged (not mined from messy campaign logs).

Plain English, and why this exists: this session's root-cause finding is that
`AttackOdds` has no way to price an attack against another living nation's territory --
only against independents -- because the national combat model (`arena/national_outcome.py`)
has never had a real dataset behind it (the original 2026-09-05 attempt used 51 battles and
was explicitly marked experimental/uncalibrated). Mining OUR OWN played games for that data
hit a wall: our own AI never attacks a nation (that is the bug), so its own orders never
name a national target, and the DEFENSIVE battles it does have (rivals attacking us) turned
up zero rows with a verified complete participant match once run through
`combat_pairs.verify_participation` -- multi-commander live-campaign garrisons (province
defence troops with no commander, continued sieges with no fresh move order that turn) are
a real reconstruction gap in that pipeline, not something to paper over.

This sidesteps that gap entirely by STAGING the battle instead of mining it, the same way
`court_envelope.py` and `court_deathstack.py` already do: plant our own troops and a REAL
NATIONAL SEAT (not an independent proxy) in the existing three-province arena, host it
NATIVE, and read the outcome. Every participant is known EXACTLY because we planted it --
there is no verify_participation ambiguity to resolve. Staging a real nation as the
defender (`Stack(nation=...)`) is not new capability in `battle_arena.py`; it is
confirmed, independently, in `documents/gem-stock-witnesses-2026-09-08.md`'s own native
evidence ("fortowner 61, pd 1" for a Marignon-owned target) that a fort forms by the
engine's OWN rule once a province belongs to a real nation seat -- exactly the fort/wall
mechanic this session's `combat_features.FORT_SCHEMA` was built to represent.

WHAT THIS DOES NOT COVER (stated plainly): siege duration (a multi-turn reduction of a
fort's wall before storming pays off) is not staged here -- every fight here is a single
turn's battle at whatever native combat resolves in one host, which is what `AttackOdds`
prices too (it has no siege-duration model either). This measures "will one turn's storm
succeed", not "how many turns of siege first".
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

#: Ulm's line infantry -- a single, well-understood attacker unit type so troop COUNT is
#: the only lever on the attacker side (this session's job is calibrating the defender
#: model; attacker composition variety is a separate, later study).
ATTACKER_TROOP = 67
ATTACKER_LEADER = 114
#: Attacker sizes to test: enough to see the win-rate curve from "loses to everything" to
#: "wins everything" against each defender tier.
ATTACKER_SIZES: tuple[int, ...] = (10, 20, 30, 40, 60, 80)

#: Defender troop family: Knight (22), Heavy Infantry (38), Archer (17) -- the same
#: national-army-scale composition court_envelope.py used, at three scales, now staged
#: under a REAL nation seat rather than an independent proxy.
DEFENDER_FAMILY = {"knight": 22, "heavy_infantry": 38, "archer": 17}
DEFENDER_COMMANDER = 35


@dataclass(frozen=True)
class DefenderTier:
    name: str
    units: tuple[tuple[int, int], ...]
    province_defense: int
    note: str = ""


DEFENDER_TIERS: tuple[DefenderTier, ...] = (
    # PD 0 cannot actually be staged on a nation-owned province -- a real living seat
    # gets a nonzero minimum PD from the engine regardless of what is requested (matches
    # documents/gem-stock-witnesses-2026-09-08.md's own native finding: `#defence 0`
    # still produced "pd 1"); `stage()`'s own `require_staged_defense` check catches and
    # refuses a silent mismatch, which is what surfaced this. 1 is the floor that verifies.
    DefenderTier("small", ((22, 5), (38, 10), (17, 5)), 1, "20 troops, minimal PD"),
    DefenderTier("medium", ((22, 10), (38, 20), (17, 10)), 10, "40 troops, PD 10"),
    DefenderTier("national_scale", ((22, 20), (38, 40), (17, 20)), 20, "80 troops, PD 20"),
)


def _row(attacker_n: int, defender: DefenderTier, source: str, replicate: int,
        result: dict, seconds: float) -> dict:
    """Flatten a staged battle into BOTH a human-readable summary row AND a
    national_outcome-training-ready row -- the training row needs exact per-unit
    status, which only a staged (ground-truth-known) battle can honestly supply."""
    training_row = dict(result["training_row"])
    # combat_evaluation.eligible() dedups on `sources` (built for real capture file
    # hashes); a staged fight has no capture file, so this identity -- which fight,
    # from which independently-built source game -- fills the same role honestly.
    training_row["sources"] = {"fight": f"{defender.name}:{source}:{replicate}:{attacker_n}"}
    # split_group must separate INDEPENDENTLY BUILT source games (`source`, e.g.
    # "small#0" vs "small#1"), not just the defender tier -- national_outcome.train()
    # and combat_evaluation.evaluate() both require >=3 groups, and leave-one-group-out
    # validation needs at least 3 remaining after holding one out. Grouping only by
    # tier (3 tiers = 3 groups total) makes that validation impossible; this repo's own
    # split-group convention is "one entry per independently built source", not per
    # scenario category.
    training_row["split_group"] = f"staged-{source}"
    return {
        "attacker_n": attacker_n, "defender_tier": defender.name,
        "defender_has_fort": result["defender_has_fort"],
        "defender_pd_staged": defender.province_defense,
        "source_game": source, "replicate": replicate,
        "fought": result["fought"], "won": result["won"],
        "attacker_died": result["attacker_died"], "attacker_fought": result["attacker_fought"],
        "defender_died": result["defender_died"], "defender_fought": result["defender_fought"],
        "seconds": round(seconds, 2),
        "training_row": training_row,
    }


def _fight_and_label(game_dir: Path, gamedata_db: Path, engine, attacker_n: int,
                     defender: DefenderTier, evidence_dir: Path) -> dict:
    """Host one battle, then build BOTH the win/loss summary and a ground-truth-labelled
    `national_outcome.train()` row from the SAME staged, fully-known participant set."""
    from dominions.arena.battle_arena import FightSpec, fight
    from dominions.arena.duel import DuelResult

    res: DuelResult = fight(game_dir, gamedata_db, engine,
                            FightSpec(mix=[(ATTACKER_TROOP, attacker_n)], leader_type=ATTACKER_LEADER),
                            evidence_dir=evidence_dir, keep=False)
    attacker_fought = sum(res.our_fought.values())
    attacker_died = sum(res.our_died.values()) + sum(res.our_unknown.values())
    defender_fought = sum(res.enemy_fought.values())
    defender_died = sum(res.enemy_died.values()) + sum(res.enemy_unknown.values())
    # `has_fort` for a nation-owned target: read from the arena_stage manifest is not
    # reliable (that records our REQUEST, not what the engine assigned) -- confirm from
    # the evidence's post-battle province record. Evidence is content-addressed
    # (arena.json maps a logical path to objects/<sha256>), not a literal file path.
    has_fort = None
    arena_manifest = evidence_dir / "arena.json"
    if arena_manifest.exists():
        try:
            from dominions.formats import trn_provinces

            manifest = json.loads(arena_manifest.read_text())
            digest = manifest["post"]["sources"]["post/mid_ulm.trn"]["object"]
            post_trn = (evidence_dir / digest).read_bytes()
            provs = {p.province_id: p for p in trn_provinces.read_provinces(post_trn)}
            target = provs.get(2)
            has_fort = bool(getattr(target, "has_fort", False)) if target is not None else None
        except (ValueError, OSError, KeyError):
            has_fort = None
    won = bool(res.won) if res.won is not None else bool(res.taken)
    # Deployment mirrors exactly what was staged AND fought: the troop mix plus the one
    # leader (`our_fought` confirms both, e.g. {67: 30, 114: 1}, from the smoke test).
    # Casualty counts come from the REAL native result per type (`our_died`+`our_unknown`,
    # the same "no fog over our own army" convention court_envelope.py established) --
    # which SPECIFIC unit died is arbitrary (staged troops are interchangeable), so the
    # first N of a type are marked dead; only the COUNT is asserted as ground truth.
    dead_by_type = {t: res.our_died.get(t, 0) + res.our_unknown.get(t, 0)
                   for t in set(res.our_died) | set(res.our_unknown)}
    deployment_units, casualty_units, iid = [], [], 0
    for type_id, n in ((ATTACKER_TROOP, attacker_n), (ATTACKER_LEADER, 1)):
        dead = dead_by_type.get(type_id, 0)
        for k in range(n):
            deployment_units.append({"instance_id": iid, "type_id": type_id, "current_hp": 1,
                                     "full_hp": 1, "is_commander": type_id == ATTACKER_LEADER})
            casualty_units.append({"instance_id": iid, "nation": 60, "type_id": type_id,
                                   "status": "dead" if k < dead else "alive", "label_mask": True})
            iid += 1
    training_row = {
        "feature_schema": "combat_pre_action_v6_fort_aware",
        "execution_verified": True,
        "participation": {"complete_force_match": True},
        # placeholder: `_row` (which knows the source game and fight identity) sets the
        # real `split_group` and `sources` before this row is used for training.
        "split_group": f"staged-{defender.name}-unassigned",
        "inputs": {
            "role": "attack",
            "turn": 1,
            "target": {"terrain": 0, "has_fort": bool(has_fort), "defense": defender.province_defense,
                      "owner": 61},
            # THE FIX for the overconfidence-at-the-hardest-tier finding
            # (documents/national-combat-model-2026-09-14.md): every prior row left this
            # empty, so the model saw only OUR OWN troop count and nothing about the
            # enemy at all -- it could not tell a weak defender from a strong one, which
            # is exactly why pooling tiers produced a non-monotonic raw score. We KNOW
            # the defender's exact composition because we staged it; reporting it here
            # is not a guess, it is the same ground truth `defender.units` already is.
            "garrison_report": {str(tid): n for tid, n in defender.units},
            "battle_orders": [],
            "deployment": {"units": deployment_units},
        },
        "labels": {
            "winner": {"winner_nation": 60 if won else 61},
            "casualties": {"units": casualty_units},
        },
    }
    return {"fought": res.fought, "won": won, "attacker_fought": attacker_fought,
           "attacker_died": attacker_died, "defender_fought": defender_fought,
           "defender_died": defender_died, "defender_has_fort": has_fort,
           "training_row": training_row}


def run(root: Path, db: Path, binary: Path, *, attacker_sizes=ATTACKER_SIZES,
        defender_tiers=DEFENDER_TIERS, repeats: int = 8, sources_per_tier: int = 2,
        server_port: int = 19000, debug_level: int = 0) -> dict:
    """Stage each defender tier, fight every attacker size against it `repeats` times,
    and emit both a summary table and a ready-to-train rows file.

    `debug_level=0` (default): the post-battle `.trn` (needed for `has_fort`) is written
    regardless of debug level, but the DEBUG-only battle-label extraction is not -- and a
    genuinely separate bug there ("repeated battle events require an explicit start_line",
    hit at debug_level=1 partway through this module's first real batch) crashed the whole
    run over evidence this module does not need. Pass debug_level>0 only to investigate a
    specific fight's native log by hand."""
    from dominions.arena import game_factory as gf

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    maps = root / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    gf.DOM6_MAPS_DIR = maps

    from dominions.arena.battle_arena import Stack, stage
    from dominions.arena.game_factory import NATION_IDS
    from dominions.gym.env import NativeEngine

    defender_nation = NATION_IDS["mid_marignon"]
    engine = NativeEngine(install_dir=Path(binary).parent, binary=Path(binary).name,
                          debug_level=debug_level)
    manifest = {
        "schema": 1,
        "follow_on_of": "national attack model gap; board lease id:2109ab6a",
        "defender_nation": defender_nation,
        "attacker_troop": ATTACKER_TROOP, "attacker_sizes": list(attacker_sizes),
        "defender_tiers": [{"name": d.name, "units": [list(p) for p in d.units],
                           "province_defense": d.province_defense, "note": d.note}
                          for d in defender_tiers],
        "repeats_per_cell": repeats, "sources_per_tier": sources_per_tier,
        "engine_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        "gamedata_sha256": hashlib.sha256(Path(db).read_bytes()).hexdigest(),
        "note": "defender is a REAL national seat (mid_marignon), not an independent proxy "
               "-- has_fort is read back from the post-battle province record, not assumed",
    }
    (root / "scenario-inputs.json").write_text(json.dumps(manifest, indent=2))

    rows: list[dict] = []
    training_rows: list[dict] = []
    staging_retries: list[dict] = []
    port = server_port
    #: A national seat's actual staged PD is not deterministic from one build to the next
    #: (confirmed: the exact same requested level staged fine on five independent retries
    #: after one had failed `require_staged_defense` mid-batch) -- this is engine variance
    #: in a living nation's own setup, not a bug in the request. Retry with a fresh build
    #: rather than crash the whole batch or silently accept a defense level nobody asked for.
    MAX_STAGE_ATTEMPTS = 5
    for defender in defender_tiers:
        for source_index in range(sources_per_tier):
            label = f"{defender.name}#{source_index}"
            menu = {ATTACKER_TROOP: max(attacker_sizes)}
            game = None
            for attempt in range(MAX_STAGE_ATTEMPTS):
                try:
                    game = stage(
                        root / f"src_{defender.name}_{source_index}_try{attempt}",
                        f"natc{abs(hash((label, attempt))) % 10**6}",
                        Stack("attacker menu", sorted(menu.items()), leader=ATTACKER_LEADER),
                        Stack(defender.name, list(defender.units), leader=DEFENDER_COMMANDER,
                             nation=defender_nation, province_defense=defender.province_defense,
                             stationary=True),
                        Path(db), engine=Path(binary), source_server_port=port,
                    )
                    port += 1
                    break
                except ValueError as exc:
                    port += 1
                    staging_retries.append({"defender": label, "attempt": attempt, "error": str(exc)})
                    (root / "staging_retries.json").write_text(json.dumps(staging_retries, indent=2))
            if game is None:
                raise RuntimeError(
                    f"staging {label} failed {MAX_STAGE_ATTEMPTS} times in a row -- "
                    "this is past ordinary engine variance; see staging_retries.json")
            for replicate in range(repeats // sources_per_tier):
                for attacker_n in attacker_sizes:
                    t0 = time.time()
                    evidence_dir = root / f"evidence_{defender.name}_{source_index}_{replicate}_{attacker_n}"
                    result = _fight_and_label(game, Path(db), engine, attacker_n, defender, evidence_dir)
                    row = _row(attacker_n, defender, label, replicate, result, time.time() - t0)
                    rows.append(row)
                    # `row["training_row"]` is `_row`'s ENRICHED copy (real split_group +
                    # sources); `result["training_row"]` is the pre-enrichment placeholder
                    # -- every prior run appended the wrong one, so split_group was always
                    # "...-unassigned" and every row silently collapsed into 3 fake groups
                    # instead of one per real independently-built source game.
                    training_rows.append(row["training_row"])
                    (root / "results.json").write_text(json.dumps(rows, indent=2))
                    (root / "training_rows.json").write_text(json.dumps(training_rows, indent=2))
    return {"manifest": manifest, "rows": rows, "training_rows": training_rows}


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--gamedata", required=True, type=Path)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--sources", type=int, default=2)
    p.add_argument("--port", type=int, default=19000)
    args = p.parse_args(argv)
    out = run(args.root, args.gamedata, args.engine, repeats=args.repeats,
              sources_per_tier=args.sources, server_port=args.port)
    print(json.dumps({"fights": len(out["rows"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
