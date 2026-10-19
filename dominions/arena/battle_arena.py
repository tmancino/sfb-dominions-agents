"""THE BATTLE ARENA: staged fights on demand, priced in the contract's currency.

User 2026-09-05: "Run the arena and begin to collect data on optimal army composition, magic
etc. for maximal cost-effectiveness (enemy units killed by their effective cost -- gems,
recruiting gold etc.)"; "common sized battles against nations' units and summons"; "look for
favourable and unfavourable matchups across positioning".

How a fight is staged (Map Making Manual p.6, p.9): a three-province map -- our start (1), the
target (2) next to it, and a far island (3) for one AI nation the engine needs. `#setland 1`
plants a GARRISON MENU of our unit types and leaders in our start without killing the god;
`#land 2` fills the target with independents of ANY unit type -- another nation's troops, a
summoned monster, a poptype -- under a commander of our choice. One game build per enemy
stack (~15 s), then every fight is a clone: muster the mix under the leader, set the squad's
formation, placement and order and the leader's own, march, host (~1.5 s), read who died.
Every death is priced by `recruit_mix.composite` (gold + resources + recruit points + gems),
so a fight's EXCHANGE is enemy value killed per our value lost.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dominions.arena import game_factory as gf
from dominions.arena.duel import DuelResult, read_outcome
from dominions.arena.tga import PROVINCE_WHITE, write_tga

#: Ulm's leaders for the arena (BaseU ids): a plain commander, a heavy one, the mage, the priest.
ULM_LEADERS = {"commander": 114, "black_lord": 70, "master_smith": 325, "acolyte": 1974}
#: Ulm's fort troops: id -> short name (fort_troop_types_by_nation, 2026-09-05).
ULM_TROOPS = {
    67: "infantry",
    71: "infantry_b",
    75: "infantry_c",
    68: "plate",
    72: "plate_b",
    76: "plate_c",
    79: "pikeneer",
    80: "plate_pikeneer",
    417: "crossbow",
    69: "black_knight",
    749: "sapper",
    2153: "war_dog",
}
#: An independent commander to lead the target's stack (a plain human commander).
INDEP_COMMANDER = 35
#: The menu is planted in squads of this many, so a mix is whole squads moved under one leader.
SQUAD = 10
#: Ranged types fire from behind the line (crossbows, sappers); the offset is a positioning lever.
RANGED = {417, 749}
RANGED_BACK = 3


@dataclass
class Stack:
    """A stack of units: [(type_id, n), ...] and the leader type that holds them."""

    name: str
    units: list[tuple[int, int]]
    leader: int = INDEP_COMMANDER
    magic: dict[str, int] = field(
        default_factory=dict
    )  #: e.g. {"fire": 2} -- map #mag_<path> on the leader
    leaders: list[int] | None = (
        None  #: our menu: every leader type to plant (the troops go under the last)
    )

    nation: int | None = None  #: None: independent proxy; otherwise active defender nation
    population_type: int | None = None  # explicit map poptype; native PD effect requires verification
    province_defense: int | None = None  # explicit national PD; None retains engine default
    controlled_script: bool = False  # explicit line attack baseline for stationary defenders
    stationary: bool = False  # offline experiment: disable opponent AI decisions after staging
    assemble_defender: bool = False
    defender_groups: list[dict] | None = None  # explicit leader_type and mix per defender
    leader_items: dict[int, list[str]] = field(default_factory=dict)


def item_commands(stack, leader):
    """Native map provisioning by exact item name (map manual p.9), not forging."""
    names = stack.leader_items.get(leader, [])
    if not isinstance(names, list) or any(
        not isinstance(name, str) or not name or any(c in name for c in '\"\r\n')
        for name in names
    ):
        raise ValueError('item loadouts require exact single-line item names')
    return [f'#additem "{name}"' for name in names]


def validate_item_names(stack, db):
    """Refuse silent native misspellings before source creation."""
    if not stack.leader_items:
        return
    with sqlite3.connect(str(db)) as conn:
        for leader in stack.leader_items:
            item_commands(stack, leader)
            for name in stack.leader_items[leader]:
                matches = conn.execute('SELECT id FROM BaseI WHERE name=?', (name,)).fetchall()
                if len(matches) != 1:
                    raise ValueError(f'item name does not resolve uniquely: {name!r}')


def defender_groups(stack):
    """Validate explicit defender groups against the declared total composition."""
    from collections import Counter

    groups = stack.defender_groups
    if groups is None:
        # Legacy/native map previews may leave the opponent roster implicit;
        # only explicit national groups require stationary-script validation.
        return [{'leader_type': stack.leader, 'mix': stack.units}]
    if groups == [] and (stack.units or stack.nation is None or not stack.province_defense):
        raise ValueError('empty defender groups require national PD and no standing troops')
    if stack.nation is not None and not stack.stationary:
        raise ValueError('national defender groups require stationary defenders')
    # An explicit national PD-only stack has no local commander to script.
    # National stacks with any standing troops still require the controlled
    # stationary baseline below; this exception is deliberately narrow.
    if groups and stack.nation is not None and not stack.controlled_script:
        raise ValueError('national defender groups require controlled stationary defenders')
    total = Counter()
    for group in groups:
        if type(group['leader_type']) is not int or group['leader_type'] <= 0:
            raise ValueError('invalid defender commander type')
        for tid, count in group['mix']:
            if type(tid) is not int or tid <= 0 or type(count) is not int or count <= 0:
                raise ValueError('invalid defender troop composition')
            total[tid] += count
    declared = Counter()
    for tid, count in stack.units:
        declared[tid] += count
    if total != declared:
        raise ValueError('defender groups differ from declared composition')
    return groups


def arena_map(
    out_dir: Path, name: str, ours: Stack, theirs: Stack, *, seat: int = 60, far_nation: int = 61,
    target_terrain: int = 0
) -> Path:
    if type(target_terrain) is not int or target_terrain < 0:
        raise ValueError("target terrain must be a nonnegative integer mask")
    groups = defender_groups(theirs)
    if set(ours.leader_items) - set(ours.leaders or [ours.leader]):
        raise ValueError('item loadout names an unstaged attacking leader')
    if set(theirs.leader_items) - {g['leader_type'] for g in groups}:
        raise ValueError('item loadout names an unstaged defending leader')
    for stack in (ours, theirs):
        for leader in stack.leader_items:
            item_commands(stack, leader)
    if theirs.population_type is not None and (type(theirs.population_type) is not int or theirs.population_type < 0):
        raise ValueError("population type must be a nonnegative integer")
    if theirs.assemble_defender and not (theirs.controlled_script and theirs.stationary):
        raise ValueError('assembled defender requires controlled stationary mode')
    if theirs.controlled_script and (not theirs.stationary or theirs.nation is None):
        raise ValueError("controlled defender script requires stationary national seat")
    if theirs.province_defense is not None:
        if theirs.nation is None or type(theirs.province_defense) is not int or not 0 <= theirs.province_defense <= 125:
            raise ValueError("explicit province defense requires a national defender and integer level 0..125")
    if theirs.stationary and theirs.nation is None:
        raise ValueError("stationary control requires a national defender")
    if theirs.nation is not None:
        if theirs.nation == seat or theirs.nation not in gf.NATION_IDS.values():
            raise ValueError("defender must be a distinct playable nation")
        far_nation = theirs.nation
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tga = out_dir / f"{name}.tga"
    write_tga(
        tga,
        400,
        300,
        {(80, 150): PROVINCE_WHITE, (200, 150): PROVINCE_WHITE, (340, 150): PROVINCE_WHITE},
    )
    lines = [
        f'#dom2title "{name}"',
        f"#imagefile {tga.name}",
        "#mapsize 400 300",
        "#domversion 600",
        "",
        "#neighbour 1 2",
        "#terrain 1 0",
        f"#terrain 2 {target_terrain}",
        "#terrain 3 0",
        "",
        f"#allowedplayer {seat}",
        f"#specstart {seat} 1",
        f"#allowedplayer {far_nation}",
        f"#specstart {far_nation} 3",
        "",
        "#setland 1",
    ]
    # our garrison menu: each troop type under its own plain commander (a block of ~130 units
    # under one leader was truncated, 2026-09-05), then every leader type squadless -- the
    # fight musters from the garrison under a leader that leads nothing
    for tid, n in ours.units:
        if n < 0:
            raise ValueError("army counts must be nonnegative")
        for start in range(0, n, SQUAD):
            lines += [
                f"#commander {ULM_LEADERS['commander']}",
                f"#units {min(SQUAD, n - start)} {tid}",
            ]
    for lid in ours.leaders or [ours.leader]:
        lines.append(f"#commander {lid}")
        lines.extend(item_commands(ours, lid))
        for path, level in ours.magic.items():
            lines.append(f"#mag_{path} {level}")
    lines += ["", "#land 2"]
    if theirs.population_type is not None:
        lines.append(f"#poptype {theirs.population_type}")
    if theirs.nation is not None:
        lines.append(f"#owner {theirs.nation}")
        if theirs.province_defense is not None:
            lines.append(f"#defence {theirs.province_defense}")
    if theirs.assemble_defender:
        lines.append('#neighbour 2 3')
        for tid, n in theirs.units:
            for start in range(0, n, SQUAD):
                lines += ['#commander 114', f'#units {min(SQUAD,n-start)} {tid}']
    for group in groups:
        lines.append(f"#commander {group['leader_type']}")
        lines.extend(item_commands(theirs, group['leader_type']))
        for path, level in theirs.magic.items():
            lines.append(f"#mag_{path} {level}")
        for tid, n in ([] if theirs.assemble_defender else group['mix']):
            lines.append(f"#units {n} {tid}")
    path = out_dir / f"{name}.map"
    path.write_text("\n".join(lines) + "\n")
    return path


def stage(
    save_root: Path,
    name: str,
    ours: Stack,
    theirs: Stack,
    gamedata_db: Path,
    *,
    engine: Path | None = None,
    target_terrain: int = 0,
    source_host_wait: float = 20,
    source_server_port: int = 16600,
) -> Path:
    """Build the arena game to turn 1 with the two stacks in place; seed our first orders file."""
    from dominions.formats import birth_2h

    gf.validate_source_startup(source_host_wait, source_server_port)
    validate_item_names(ours, gamedata_db)
    validate_item_names(theirs, gamedata_db)
    if theirs.controlled_script:
        from dominions.arena.multi_force import leadership_preflight

        leadership_preflight([{'leader_type': group['leader_type'],
                               'squads': [{'mix': group['mix']}]}
                              for group in defender_groups(theirs)], gamedata_db)
    map_path = arena_map(gf.DOM6_MAPS_DIR / name, name, ours, theirs, target_terrain=target_terrain)
    opponent = (
        "mid_marignon"
        if theirs.nation is None
        else next(
            (
                key
                for key, nid in gf.NATION_IDS.items()
                if nid == theirs.nation and key.startswith("mid_")
            ),
            None,
        )
    )
    if opponent is None:
        raise ValueError("Ulm arena requires a Middle Age opponent")
    spec = gf.GameSpec(
        map_file=map_path,
        seat_nation="mid_ulm",
        opponents=((opponent, "normal"),),
        era=2,
        name=name,
    )
    game = gf.make_game(spec, Path(save_root), engine=engine,
                        host_wait=source_host_wait, server_port=source_server_port,
                        stationary_opponents=(opponent,) if theirs.stationary else ())
    if theirs.province_defense is not None and theirs.stationary:
        from dominions.agent.perception import perceive

        staged = perceive(game / f"{opponent}.trn", gamedata_db, theirs.nation, opponent)
        require_staged_defense(staged, theirs.province_defense)
    preparation = None
    if theirs.controlled_script:
        from dominions.arena.defender_script import prepare

        requested = None
        if theirs.assemble_defender:
            from dominions.arena.discipline_squads import build as discipline_recipes

            requested = discipline_recipes(defender_groups(theirs), gamedata_db)
        preparation = prepare(game, gamedata_db, opponent, theirs.nation, requested=requested)
    (game / "mid_ulm.2h").write_bytes(
        birth_2h.first_orders_file(game / "mid_ulm.trn", gamedata_db, 60, "Ulm")
    )
    (game / "arena_stage.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "ours": asdict(ours),
                "theirs": asdict(theirs),
                "defender_preparation": preparation,
                "defender_control": "stationary human seat"
                if theirs.stationary
                else "AI"
                if theirs.nation is not None
                else "independent",
                "scope": "offline staged experiment; initial PD still requires observation",
            },
            indent=2,
        )
    )
    return game


@dataclass
class SquadSpec:
    type_id: int
    count: int
    order: str = "attack"
    target: str = "closest enemy"
    formation: str = "line"
    x: int = 0
    y: int = 0


@dataclass
class FightSpec:
    mix: list[tuple[int, int]]  #: [(type_id, n)] to muster from the menu
    leader_type: int = 114
    order: str = "attack"
    target: str = "closest enemy"
    formation: str = "line"
    x: int = 0
    y: int = 0
    leader_order: str = "stay behind troops"
    leader_y: int = 3
    squads: list[SquadSpec] | None = None

    def squad_plan(self):
        if self.leader_order == "hold and attack":
            raise ValueError("commander hold and attack is not engine-verified; reported as none")
        from collections import Counter

        if any(type(n) is not int or n < 0 for _, n in self.mix):
            raise ValueError("army counts must be nonnegative integers")
        squads = self.squads
        if squads is None:
            squads = [
                SquadSpec(
                    t,
                    n,
                    "fire" if t in RANGED else self.order,
                    self.target,
                    self.formation,
                    self.x - RANGED_BACK if t in RANGED else self.x,
                    self.y,
                )
                for t, n in self.mix
                if n
            ]
        expected, actual = Counter(), Counter()
        for tid, n in self.mix:
            expected[tid] += n
        for squad in squads:
            if type(squad.count) is not int or squad.count <= 0:
                raise ValueError("explicit squad counts must be positive")
            actual[squad.type_id] += squad.count
        if len(squads) > 5 or actual != expected:
            raise ValueError("squads must partition the requested army in at most five slots")
        return squads


def _mounts(gamedata_db: Path) -> set[int]:
    from dominions.formats import decode_2h

    return set(decode_2h.mount_types_from_db(Path(gamedata_db)))


def prepare_leader(env, records, leader_type):
    """Clear a selected arena leader while preserving the stationary reserve."""
    from dominions.gym.env import InvalidAction

    by_id = {r.instance_id: r for r in records}
    candidates = [
        c
        for c in env.commanders()
        if c.instance_id in by_id and by_id[c.instance_id].type_id == leader_type
    ]
    if not candidates:
        return None
    chosen = min(candidates, key=lambda c: (len(c.squads), c.instance_id))
    iid = chosen.instance_id
    for squad in tuple(chosen.squads):
        transferred = False
        for receiver in env.commanders():
            if (
                receiver.instance_id == iid
                or receiver.instance_id not in by_id
                or by_id[receiver.instance_id].province != by_id[iid].province
            ):
                continue
            try:
                env.transfer_squad(squad.squad_id, chosen, receiver)
                transferred = True
                chosen = next(c for c in env.commanders() if c.instance_id == iid)
                break
            except (InvalidAction, ValueError):
                continue
        if not transferred:
            raise InvalidAction("cannot clear arena leader's existing squad into a reserve")
    return chosen


def fight(
    game_dir: Path,
    gamedata_db: Path,
    engine,
    spec: FightSpec,
    *,
    target: int = 2,
    keep: bool = False,
    evidence_dir: Path | None = None,
) -> DuelResult:
    from dominions.gym.env import DominionsEnv, HeadlessSealer, HostFailed, InvalidAction

    game_dir = Path(game_dir)
    evidence = Path(evidence_dir).resolve() if evidence_dir is not None else None
    if evidence is not None:
        if evidence == game_dir.resolve() or game_dir.resolve() in evidence.parents:
            raise ValueError("arena evidence must be outside the source game")
        evidence.mkdir(parents=True, exist_ok=False)
    root = Path(tempfile.mkdtemp(prefix="dom6_arena_"))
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
        env = DominionsEnv(
            game_dir=clone,
            gamedata_db=Path(gamedata_db),
            nation_file="mid_ulm",
            engine=engine,
            nation_id=60,
            sealer=HeadlessSealer(),
        )
        env.begin_turn()
        recs = [r for r in env.records() if r.nation == 60]
        cmds = env.commanders()
        try:
            cmd = prepare_leader(env, recs, spec.leader_type)
        except (InvalidAction, ValueError) as exc:
            return DuelResult(target, False, False, error=f"leader preparation: {exc}")
        if cmd is None:
            return DuelResult(
                target, False, False, error=f"no leader of type {spec.leader_type} in the menu"
            )
        # Select exact troop identities and regroup them under the fight leader.
        moved: list[tuple[int, int]] = []
        used = set()
        commander_ids = {c.instance_id for c in cmds}
        for squad_plan in spec.squad_plan():
            tid, n = squad_plan.type_id, squad_plan.count
            if n < 0:
                return DuelResult(target, False, False, error="army counts must be nonnegative")
            if not n:
                continue
            mounts = set(_mounts(gamedata_db))
            if tid in mounts:
                return DuelResult(
                    target, False, False, error="request riders, not standalone mounts"
                )
            available_squads = {
                s.squad_id for c in cmds if c.instance_id != cmd.instance_id for s in c.squads
            }
            candidates = [
                r.instance_id
                for r in recs
                if r.type_id == tid
                and r.squad_id in available_squads
                and r.instance_id not in commander_ids
                and r.instance_id not in used
            ]
            if len(candidates) < n:
                return DuelResult(
                    target,
                    False,
                    False,
                    error=f"menu has {len(candidates)} troops of type {tid}, fight wants {n}",
                )
            selected = candidates[:n]
            try:
                # Every planned squad needs its own slot: an implicit muster
                # joins the largest existing squad and later scripts overwrite it.
                occupied = {r.squad_id for r in env.records()}
                fresh = 0x00AA0001
                while fresh in occupied:
                    fresh += 1
                env.muster(cmd, selected, squad_id=fresh)
                cmds = env.commanders()
                cmd = next(c for c in cmds if c.instance_id == cmd.instance_id)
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
                env.script_squad(
                    cmd,
                    unit_id=uid,
                    order=plan.order,
                    target=plan.target,
                    formation=plan.formation,
                    x=plan.x,
                    y=plan.y,
                )
                cmd = next(c for c in env.commanders() if c.instance_id == cmd.instance_id)
            env.script_commander(cmd, order=spec.leader_order, target="none", x=0, y=spec.leader_y)
            env.move(cmd, target)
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
                from dominions.arena.battle_labels import (
                    attributed_death_events,
                    extract,
                    spell_events,
                )

                debug = debug_path.read_text()
                labels = {
                    "visibility": "teacher_only",
                    "training_ready": False,
                    "winners": extract(debug),
                    "spell_events": spell_events(debug),
                    "death_events": attributed_death_events(debug),
                }
                if hosted:
                    from dominions.arena.battle_labels import (
                        persistent_death_candidates,
                        reconcile_persistent_casualties,
                    )
                    from dominions.formats import decode_2h, trn_battles

                    hp = decode_2h.hp_by_type_from_db(Path(gamedata_db))
                    battles = trn_battles.find_battles((clone / "mid_ulm.trn").read_bytes(), hp)
                    with sqlite3.connect(gamedata_db) as con:
                        names = {
                            int(uid): name
                            for uid, name in con.execute("SELECT id, name FROM BaseU")
                        }
                    labels["spell_events"] = spell_events(debug, battles=battles, unit_names=names)
                    candidates = persistent_death_candidates(debug, battles, names)
                    live_after = decode_2h.unit_records((clone / "ftherlnd").read_bytes(), hp)
                    labels["death_events"] = candidates
                    labels["persistent_casualties"] = [
                        reconcile_persistent_casualties(battle, candidates, live_after)
                        for battle in battles
                    ]
                (evidence / "teacher_battle_labels.json").write_text(json.dumps(labels, indent=2))
            if (clone / "host_input").exists():
                files.update(sources(clone / "host_input", "submitted"))
            post = archive_sources(evidence, files)
            if hosted and (clone / "host_input/mid_ulm.2h").exists():
                from dominions.arena.battle_setup import extract
                from dominions.formats.decode_2h import hp_by_type_from_db

                setup = extract(
                    (clone / "host_input/mid_ulm.2h").read_bytes(),
                    (clone / "mid_ulm.trn").read_bytes(),
                    hp_by_type_from_db(Path(gamedata_db)),
                )
                (evidence / "battle_setup.json").write_text(json.dumps(setup, indent=2))
            (evidence / "arena.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "spec": asdict(spec),
                        "target": target,
                        "host_completed": hosted,
                        "pre": pre,
                        "post": post,
                        "training_ready": False,
                        "limitations": [
                            "defender ownership must be verified from battle participants",
                            "casualty coverage requires validation",
                        ],
                    },
                    indent=2,
                )
            )
        if not keep:
            shutil.rmtree(root, ignore_errors=True)


# -- the ledger --------------------------------------------------------------------------------
SCHEMA = """CREATE TABLE IF NOT EXISTS fights (
  id INTEGER PRIMARY KEY, at TEXT, enemy TEXT, enemy_units TEXT, mix TEXT, leader INTEGER, order_ TEXT, target TEXT,
  formation TEXT, x INTEGER, y INTEGER, leader_order TEXT, taken INTEGER, fought INTEGER,
  our_fought INTEGER, our_died INTEGER, enemy_fought INTEGER, enemy_died INTEGER,
  our_value REAL, our_lost REAL, enemy_value REAL, enemy_lost REAL, exchange REAL, error TEXT, detail TEXT)"""


def price(counts: dict[int, int], costs: dict) -> float:
    from dominions.agent.recruit_mix import composite

    return round(sum(composite(costs[t]) * n for t, n in counts.items() if t in costs), 1)


def record(db: Path, enemy: Stack, spec: FightSpec, res: DuelResult, costs: dict) -> dict:
    con = sqlite3.connect(db)
    con.execute(SCHEMA)
    our_value = price(dict(spec.mix), costs)
    our_lost = None if res.error or res.our_unknown else price(res.our_died, costs)
    enemy_value = price(dict(enemy.units), costs)
    enemy_lost = None if res.error or res.enemy_unknown else price(res.enemy_died, costs)
    exchange = None
    if our_lost is not None and enemy_lost is not None:
        exchange = (
            (enemy_lost / our_lost) if our_lost > 0 else (float("inf") if enemy_lost > 0 else 0.0)
        )
    row = {
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "enemy": enemy.name,
        "enemy_units": json.dumps(enemy.units),
        "mix": json.dumps(spec.mix),
        "leader": spec.leader_type,
        "order_": spec.order,
        "target": spec.target,
        "formation": spec.formation,
        "x": spec.x,
        "y": spec.y,
        "leader_order": spec.leader_order,
        "taken": int(res.taken),
        "fought": int(res.fought),
        "our_fought": sum(res.our_fought.values()),
        "our_died": sum(res.our_died.values()),
        "enemy_fought": sum(res.enemy_fought.values()),
        "enemy_died": sum(res.enemy_died.values()),
        "our_value": our_value,
        "our_lost": our_lost,
        "enemy_value": enemy_value,
        "enemy_lost": enemy_lost,
        "exchange": None if exchange is None or exchange == float("inf") else round(exchange, 3),
        "error": res.error,
        "detail": json.dumps(
            {
                "our_died": res.our_died,
                "enemy_died": res.enemy_died,
                "our_fought": res.our_fought,
                "enemy_fought": res.enemy_fought,
                "our_unknown": res.our_unknown,
                "enemy_unknown": res.enemy_unknown,
            }
        ),
    }
    con.execute(
        f"INSERT INTO fights ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
        list(row.values()),
    )
    con.commit()
    con.close()
    return row


def require_staged_defense(observation, requested, *, province=2):
    """Map directives are requests; reject observed setup drift before trials."""
    matches = [p for p in observation.provinces if p['province_id'] == province]
    if (len(matches) != 1 or matches[0].get('owner') != observation.nation_id
            or type(matches[0].get('defense')) is not int
            or matches[0]['defense'] != requested):
        raise ValueError(f'staged province {province} defense does not match requested {requested}')
