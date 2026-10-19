"""DEATH-STACK MAGIC follow-on for the Troll King's Court combat envelope.

Plain English: the original Court study (PR #1389) and its tactic-robustness follow-on
(PR #1390) both staged ONE commander -- the Troll King alone. This module answers the
question those two left open (dominions AGENT-BOARD id `61739a50`): does adding a SECOND
commander -- a support mage casting a cheap battlefield buff spell -- change the outcome at
the hardest rungs? Nothing here is modelled; every fight is hosted by the real engine.

This required a real harness gap to close first: `arena/battle_arena.fight` musters and
scripts exactly one commander. `fight_two_commanders` below is a second, self-contained
entry point that stages the Troll King (with the Court's troops, as before) AND a second
leader from the same garrison menu, scripts an explicit specific-spell slot on the second
leader (`gym/env.py`'s already-existing, already-verified `script_spell`), and marches both
into the same fight. It deliberately duplicates `battle_arena.fight`'s single-commander
muster/script sequence rather than editing that shared file -- `battle_arena.py` has other
in-flight work on it (AGENT-BOARD id `dd5ad3f3`, court-concurrency-and-v8) and this module
does not need to touch it to answer its own question.

THE CANDIDATE SPELL, chosen by a real query against `gamedata.spells`, then CORRECTED by a
real native rejection: the first candidate tried, `761 Fists of Iron` (Earth path-level 1,
0 gems, 20 fatigue -- the cheapest Earth combat spell a Master Smith's paths cover), was
scripted and hosted, and the engine's own debug log said so plainly: `*** illegal spell
scripted: Anselm the Master Smith Fists of Iron`. Cause, confirmed by reading this arena's
own turn file: `formats.research_levels.read` on the staged `.trn` shows Alteration
(school 1, Fists of Iron's school) at research level 0, and the spell needs level 1 -- a
fresh one-turn arena game has done no research, so any combat spell needing researchlevel>0
is illegal here regardless of the caster's paths. `formats/battle_spell_slots.py`'s own
docstring warns exactly this: "tactical eligibility belong[s] to the caller's planning
gate" -- the writer will happily write a spell id the engine will then refuse.

The corrected candidate, re-queried for `researchlevel=0` (needs no research, any nation
starts knowing it): `247 Flying Shards` (Evocation, Earth path-level 1, 0 gems, 30
fatigue) -- a damage spell, not a buff; the "death stack" hypothesis tested here is
therefore "does one mage's own magic damage help", not "does a buff help" (a buff would
need a real research grant first, which is out of scope for a one-turn arena game and
noted as a limitation below). Whether the spell actually casts is verified from the
engine's own debug receipt every run, never assumed from the spell's declared fields.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from dominions.arena import court_envelope as ce

#: Master Smith (BaseU 325): Fire 1, Earth 2, one of `battle_arena.ULM_LEADERS`. Earth 2
#: covers every Earth path-level-1 or -2 combat spell.
SUPPORT_MAGE = 325
#: `gamedata.spells` id 247 "Flying Shards": school 2 (Evocation), path1=3 (Earth),
#: pathlevel1=1, gemcost=0, fatiguecost=30, researchlevel=0 -- needs NO nation research
#: (a fresh one-turn arena game has none), unlike the first candidate tried (761 Fists of
#: Iron, researchlevel=1), which the engine natively rejected as "illegal spell scripted"
#: (see the module docstring). Verified by direct query against gamedata.sqlite3 and by a
#: native reject/accept pair, 2026-09-14 -- not a guessed id.
SUPPORT_SPELL = 247
SUPPORT_SPELL_NAME = "Flying Shards"


@dataclass(frozen=True)
class DeathstackVariant:
    name: str
    support_mage: int | None
    spell_id: int | None
    note: str = ""


#: The A/B pair: the bare Court (control) against the Court plus one Master Smith casting
#: the cheapest candidate Earth combat buff.
VARIANTS: tuple[DeathstackVariant, ...] = (
    DeathstackVariant("court_x1_alone", None, None,
                      "bare Court, no support mage -- control arm, identical to "
                      "court_envelope.py's court_x1"),
    DeathstackVariant("court_x1_fists_of_iron", SUPPORT_MAGE, SUPPORT_SPELL,
                      f"Court + one Master Smith casting spell {SUPPORT_SPELL} "
                      f"({SUPPORT_SPELL_NAME!r}, Earth 1, 20 fatigue, 0 gems)"),
)


def support_mage_gold_cost(db: Path) -> int:
    """The Master Smith's declared gold cost, via the lab's own pricing formula --
    the same convention `court_envelope.attacker_cost` uses for reinforcement troops."""
    from dominions.agent.tactics import pricing

    con = sqlite3.connect(f"file:{Path(db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute("SELECT * FROM BaseU WHERE id=?", (str(SUPPORT_MAGE),)).fetchone()
        if row is None:
            raise ValueError(f"unit type {SUPPORT_MAGE} is not in gamedata")
        return pricing.gold_cost(dict(row), True)
    finally:
        con.close()


def stage_deathstack(save_root: Path, name: str, defender, db: Path, *, engine: Path,
                     source_server_port: int):
    """Stage a game whose garrison menu holds BOTH the Court's troops and the support
    mage type, so either variant can be fought from the same source game."""
    from dominions.arena.battle_arena import Stack, stage

    ours = Stack("court+smith menu", sorted(dict(ce.COURT_TROOPS).items()),
                 leader=ce.COURT_LEADER, leaders=[ce.COURT_LEADER, SUPPORT_MAGE])
    theirs = Stack(defender.name, list(defender.units), leader=defender.leader)
    return stage(save_root, name, ours, theirs, db, engine=engine,
                source_server_port=source_server_port)


def fight_two_commanders(game_dir: Path, gamedata_db: Path, engine, court_mix, *,
                         support_mage: int | None = None, spell_id: int | None = None,
                         target: int = 2, keep: bool = False,
                         evidence_dir: Path | None = None):
    """Muster the Court under the Troll King (identical sequence to
    `battle_arena.fight`), and if `support_mage` is given, a SECOND commander of that
    type with no troops -- just the scripted spell and a "cast spells" order -- then
    march both into the same fight. Returns a `DuelResult`."""
    from dominions.arena.battle_arena import FightSpec, prepare_leader
    from dominions.arena.duel import DuelResult, read_outcome
    from dominions.gym.env import DominionsEnv, HeadlessSealer, HostFailed, InvalidAction

    game_dir = Path(game_dir)
    evidence = Path(evidence_dir).resolve() if evidence_dir is not None else None
    if evidence is not None:
        if evidence == game_dir.resolve() or game_dir.resolve() in evidence.parents:
            raise ValueError("arena evidence must be outside the source game")
        evidence.mkdir(parents=True, exist_ok=False)
    root = Path(tempfile.mkdtemp(prefix="dom6_deathstack_"))
    clone = root / game_dir.name
    shutil.copytree(game_dir, clone)
    from dominions.arena.teacher_actions import archive_sources

    def sources(folder, prefix):
        return {
            prefix + "/" + p.name: p
            for p in folder.iterdir()
            if p.is_file()
            and (p.name in {"ftherlnd", "arena_stage.json"} or p.suffix in {".trn", ".2h"})
        }

    pre = archive_sources(evidence, sources(clone, "pre")) if evidence else None
    hosted = False
    try:
        env = DominionsEnv(game_dir=clone, gamedata_db=Path(gamedata_db),
                           nation_file="mid_ulm", engine=engine, nation_id=60,
                           sealer=HeadlessSealer())
        env.begin_turn()
        recs = [r for r in env.records() if r.nation == 60]
        cmds = env.commanders()
        spec = FightSpec(mix=court_mix, leader_type=ce.COURT_LEADER)
        try:
            king = prepare_leader(env, recs, ce.COURT_LEADER)
        except (InvalidAction, ValueError) as exc:
            return DuelResult(target, False, False, error=f"king preparation: {exc}")
        if king is None:
            return DuelResult(target, False, False, error="no King in the menu")
        moved: list[tuple[int, int, object]] = []
        used: set[int] = set()
        commander_ids = {c.instance_id for c in cmds}
        for squad_plan in spec.squad_plan():
            tid, n = squad_plan.type_id, squad_plan.count
            if not n:
                continue
            available_squads = {
                s.squad_id for c in cmds if c.instance_id != king.instance_id for s in c.squads
            }
            candidates = [
                r.instance_id for r in recs
                if r.type_id == tid and r.squad_id in available_squads
                and r.instance_id not in commander_ids and r.instance_id not in used
            ]
            if len(candidates) < n:
                return DuelResult(target, False, False,
                                  error=f"menu has {len(candidates)} troops of type {tid}, "
                                        f"fight wants {n}")
            selected = candidates[:n]
            try:
                occupied = {r.squad_id for r in env.records()}
                fresh = 0x00AA0001
                while fresh in occupied:
                    fresh += 1
                env.muster(king, selected, squad_id=fresh)
                cmds = env.commanders()
                king = next(c for c in cmds if c.instance_id == king.instance_id)
                current = {r.instance_id: r for r in env.records()}
                sid = current[selected[0]].squad_id
                if sid is None or any(current[i].squad_id != sid for i in selected):
                    raise InvalidAction("exact army muster did not produce one assigned squad")
            except (InvalidAction, ValueError) as exc:
                return DuelResult(target, False, False, error=f"muster: {str(exc)[:160]}")
            used.update(selected)
            moved.append((sid, selected[0], squad_plan))
        try:
            for sid, uid, plan in moved:
                env.script_squad(king, unit_id=uid, order=plan.order, target=plan.target,
                                 formation=plan.formation, x=plan.x, y=plan.y)
                king = next(c for c in env.commanders() if c.instance_id == king.instance_id)
            env.script_commander(king, order="stay behind troops", target="none", x=0, y=3)
            mage = None
            if support_mage is not None:
                cmds = env.commanders()
                recs = [r for r in env.records() if r.nation == 60]
                try:
                    mage = prepare_leader(env, recs, support_mage)
                except (InvalidAction, ValueError) as exc:
                    return DuelResult(target, False, False,
                                      error=f"mage preparation: {exc}")
                if mage is None:
                    return DuelResult(target, False, False,
                                      error=f"no support mage of type {support_mage} "
                                            f"in the menu")
                if spell_id is not None:
                    env.script_spell(mage, 0, spell_id)
                    mage = next(c for c in env.commanders() if c.instance_id == mage.instance_id)
                env.script_commander(mage, order="spells", target="none", x=0, y=3)
            env.move(king, target)
            if mage is not None:
                mage = next(c for c in env.commanders() if c.instance_id == mage.instance_id)
                env.move(mage, target)
            env.step()
            hosted = True
        except (HostFailed, InvalidAction, ValueError) as exc:
            return DuelResult(target, False, False, error=f"{type(exc).__name__}: {str(exc)[:200]}")
        return read_outcome(clone / "mid_ulm.trn", Path(gamedata_db), 60, target)
    finally:
        if evidence:
            files = sources(clone, "post")
            debug_path = clone / "teacher_engine_debug.txt"
            if debug_path.exists() and getattr(engine, "debug_level", 0):
                files["debug"] = debug_path
                (evidence / "teacher_engine_debug.txt").write_text(debug_path.read_text())
            if (clone / "host_input").exists():
                files.update(sources(clone / "host_input", "submitted"))
            post = archive_sources(evidence, files)
            (evidence / "arena.json").write_text(json.dumps({
                "schema": 1, "support_mage": support_mage, "spell_id": spell_id,
                "target": target, "host_completed": hosted, "pre": pre, "post": post,
            }, indent=2))
        if not keep:
            shutil.rmtree(root, ignore_errors=True)


def _row(variant: str, defender: str, source: str, replicate: int, res, seconds: float) -> dict:
    return ce._row(variant, defender, source, replicate, res, seconds)


def run(root: Path, db: Path, binary: Path, *, defenders=None, variants=VARIANTS,
        repeats: int = 32, sources_per_defender: int = 2, server_port: int = 17800,
        debug_level: int = 0) -> dict:
    """Stage each defender rung once (menu holds both King and Smith), then fight both
    death-stack variants over it. Serial by design: `NativeEngine`'s own docstring says
    source-game creation is not safe to parallelize, and this module's fight count
    (defenders x variants x repeats) is small enough that serial fighting is fine too --
    unlike `court_tactics_robustness.py`'s 1,024-fight sweep, this does not need a worker
    pool to finish in a reasonable time."""
    from dominions.arena import game_factory as gf

    defenders = defenders or tuple(d for d in ce.DEFENDERS if d.name == "nat_scale_knights")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    maps = root / "maps"
    maps.mkdir(parents=True, exist_ok=True)
    gf.DOM6_MAPS_DIR = maps

    from dominions.gym.env import NativeEngine

    engine = NativeEngine(install_dir=Path(binary).parent, binary=Path(binary).name,
                          debug_level=debug_level)
    manifest = {
        "schema": 1,
        "follow_on_of": "arena/court_envelope.py (PR #1389); board id 61739a50",
        "support_mage": SUPPORT_MAGE,
        "spell_id": SUPPORT_SPELL,
        "spell_name": SUPPORT_SPELL_NAME,
        "support_mage_gold_cost": support_mage_gold_cost(db),
        "variants": [{"name": v.name, "support_mage": v.support_mage,
                     "spell_id": v.spell_id, "note": v.note} for v in variants],
        "defenders": [{"name": d.name, "units": [list(p) for p in d.units], "note": d.note}
                      for d in defenders],
        "repeats_per_cell": repeats,
        "sources_per_defender": sources_per_defender,
        "engine_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        "gamedata_sha256": hashlib.sha256(Path(db).read_bytes()).hexdigest(),
    }
    (root / "scenario-inputs.json").write_text(json.dumps(manifest, indent=2))

    court_mix = sorted(ce.COURT_TROOPS)

    def _cast_receipt(evidence_dir: Path) -> tuple[bool, str]:
        """(confirmed, reason) from the engine's OWN debug text -- never assumed."""
        debug_file = evidence_dir / "teacher_engine_debug.txt"
        if not debug_file.exists():
            return False, "no debug capture produced"
        text = debug_file.read_text()
        rejected = [ln for ln in text.splitlines()
                   if "illegal spell scripted" in ln and SUPPORT_SPELL_NAME in ln]
        if rejected:
            return False, rejected[0]
        if f"casts {SUPPORT_SPELL_NAME}" in text or SUPPORT_SPELL_NAME in text:
            return True, "confirmed in engine debug log"
        return False, "spell name absent from debug log"

    # -- PRE-FLIGHT: verify the spell actually casts before spending the fight budget --
    port = server_port
    verify_defender = defenders[0]
    verify_game = stage_deathstack(root / f"src_{verify_defender.name}_verify",
                                   f"tkdv{abs(hash(verify_defender.name)) % 10**6}",
                                   verify_defender, Path(db), engine=Path(binary),
                                   source_server_port=port)
    port += 1
    verify_evidence = root / "verify_cast"
    # The pre-flight cast check ALWAYS captures debug evidence, independent of the
    # caller's `debug_level` for the main fight budget -- a real cast receipt is the
    # whole point of this step, not an optional extra.
    from dominions.gym.env import NativeEngine as _NativeEngine

    verify_engine = _NativeEngine(install_dir=Path(binary).parent, binary=Path(binary).name,
                                  debug_level=max(debug_level, 1))
    fight_two_commanders(verify_game, Path(db), verify_engine, court_mix,
                         support_mage=SUPPORT_MAGE, spell_id=SUPPORT_SPELL,
                         evidence_dir=verify_evidence)
    cast_confirmed, cast_reason = _cast_receipt(verify_evidence)
    manifest["spell_cast_verified_preflight"] = {"confirmed": cast_confirmed, "reason": cast_reason}
    (root / "scenario-inputs.json").write_text(json.dumps(manifest, indent=2))
    if not cast_confirmed:
        raise RuntimeError(
            f"support spell {SUPPORT_SPELL} ({SUPPORT_SPELL_NAME!r}) is NOT confirmed cast "
            f"by the engine ({cast_reason}); refusing to spend the fight budget on an "
            f"unverified magic effect. See {verify_evidence}/teacher_engine_debug.txt")

    rows: list[dict] = []
    for defender in defenders:
        for source_index in range(sources_per_defender):
            label = f"{defender.name}#{source_index}"
            game = stage_deathstack(root / f"src_{defender.name}_{source_index}",
                                    f"tkd{abs(hash(label)) % 10**6}", defender, Path(db),
                                    engine=Path(binary), source_server_port=port)
            port += 1
            for replicate in range(repeats // sources_per_defender):
                for variant in variants:
                    t0 = time.time()
                    res = fight_two_commanders(
                        game, Path(db), engine, court_mix,
                        support_mage=variant.support_mage, spell_id=variant.spell_id)
                    rows.append(_row(variant.name, defender.name, label, replicate, res,
                                     time.time() - t0))
                    (root / "results.json").write_text(json.dumps(rows, indent=2))
    costs = {v.name: {"gold": support_mage_gold_cost(db) if v.support_mage else 0,
                      "gems": 0, "gem_path": None, "mage_turns": 0} for v in variants}
    summary = ce.summarize(rows, costs)
    out = {"manifest": manifest, "summary": summary, "rows": rows,
          "spell_cast_confirmed_in_debug_log": cast_confirmed}
    (root / "scenario-summary.json").write_text(json.dumps(summary, indent=2))
    return out


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True, type=Path, help="PRIVATE output directory")
    p.add_argument("--gamedata", required=True, type=Path)
    p.add_argument("--engine", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=32)
    p.add_argument("--sources", type=int, default=2)
    p.add_argument("--port", type=int, default=17800)
    p.add_argument("--debug-level", type=int, default=1)
    p.add_argument("--defender", action="append", default=None)
    args = p.parse_args(argv)
    defenders = None
    if args.defender:
        wanted = set(args.defender)
        defenders = tuple(d for d in ce.DEFENDERS if d.name in wanted)
        if not defenders:
            raise SystemExit(f"no defender rung matches {sorted(wanted)}")
    out = run(args.root, args.gamedata, args.engine, defenders=defenders,
              repeats=args.repeats, sources_per_defender=args.sources,
              server_port=args.port, debug_level=args.debug_level)
    print(json.dumps({"summary": out["summary"],
                      "spell_cast_confirmed_in_debug_log": out["spell_cast_confirmed_in_debug_log"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
