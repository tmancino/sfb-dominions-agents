#!/usr/bin/env python3
"""Loop A of documents/agent-harness-loops.md: the lobby, once per game.

A1 identify the seat we are GIVEN (never assumed from the dot): the nation file the
   game names us by (`mid_ulm.trn` / `mid_ulm`) resolves through gamedata to
   `(nation_id, era)`; a name gamedata does not know is refused.
A2 the legality rules for that `(era, nation)` from the dot's captured rule components;
   a pair the dot carries no capture for is refused (never a manual's numbers).
A3 the pretender: the dot's spec for this seat (a library keyed by seat and opponents is
   the next step; today one spec, refused if it is for another nation) rendered onto the
   dot's captured template and validated against the rules.
A4 take the seat through the fast door (`game_factory.warm_game` with the god file placed
   before the lobby server) and return the turn-1 `.trn`.

`enter` runs A1-A4 and writes the lobby row into the belief store's meta.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from dominions.agent.dot import Dot, DotError
from dominions.arena import game_factory as gf
from dominions.arena import pretender as pr


class LobbyError(RuntimeError):
    """The seat cannot be taken as asked: unknown nation, no rules, wrong pretender."""


@dataclass(frozen=True)
class Seat:
    nation_file: str      # "mid_ulm"
    nation_id: int        # 60
    nation_name: str      # "Ulm"
    era: int              # 2


@dataclass(frozen=True)
class LobbyResult:
    seat: Seat
    rules_source: str
    pretender_spec: Path
    pretender_file: Path
    game_dir: Path
    trn_path: Path


def identify_seat(given: str | Path, gamedata_db: Path) -> Seat:
    """A1. `given` is the nation file name the game addresses us by, with or without
    `.trn`/`.2h`, or a path to that file."""
    stem = Path(str(given)).name
    for suffix in (".trn", ".2h"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    row = sqlite3.connect(str(gamedata_db)).execute(
        "select id, name, era from nations where file_name_base = ?", (stem,)).fetchone()
    if row is None:
        raise LobbyError(f"the game names our seat {stem!r}, which gamedata does not know as a nation")
    return Seat(nation_file=stem, nation_id=int(row[0]), nation_name=row[1], era=int(row[2]))


def rules_for(seat: Seat, dot: Dot, gamedata_db: Path) -> pr.NationRules:
    """A2. The captured rules the dot carries for this seat's (era, nation), else refuse."""
    wanted = f"era{seat.era}_{seat.nation_file}.json"
    for rel in dot.harness.get("pretender", {}).get("rules", []):
        if Path(rel).name == wanted:
            path = dot.path / rel
            if not path.exists():
                raise DotError(f"{dot.coordinate}: rules {rel} listed but missing")
            return pr.rules_from_capture(json.loads(path.read_text()), gamedata_db)
    raise LobbyError(f"{dot.coordinate} carries no captured pretender rules for era {seat.era} {seat.nation_file}: "
                     f"capture them with client/capture_pretender_costs.py before this seat can be played")


def choose_pretender(seat: Seat, dot: Dot, opponents: tuple[tuple[str, str], ...] = ()) -> tuple[Path, Path]:
    """A3. The spec and the template to render it on. One spec per dot today; a spec for
    another nation is refused, never re-targeted."""
    pt = dot.harness.get("pretender", {})
    if "spec" not in pt or "template" not in pt:
        raise DotError(f"{dot.coordinate}: [pretender] needs `spec` and `template`")
    spec_path = dot.path / pt["spec"]
    spec = pr.PretenderSpec.load(spec_path)
    if spec.nation != seat.nation_file:
        raise LobbyError(f"{dot.coordinate}'s pretender {pt['spec']} is for {spec.nation}, but our seat is {seat.nation_file}")
    template = dot.component(pt["template"])
    if template is None:
        raise DotError(f"{dot.coordinate}: [pretender].template names component {pt['template']!r}, not in the manifest")
    if dot.components[pt["template"]].get("kind") == "dvc":
        template = template.with_suffix("")
        if not template.exists():
            raise DotError(f"{dot.coordinate}: template component is not pulled ({template})")
    return spec_path, template


def take_seat(seat: Seat, spec_path: Path, template: Path, rules: pr.NationRules, game: gf.GameSpec, *,
              work: Path, cache_root: Path, gamedata_db: Path, engine: Path, port: int = 16640) -> LobbyResult:
    """A4. Render and validate the god, place it through the fast door, return the turn-1 .trn."""
    if game.seat_nation != seat.nation_file or game.era != seat.era:
        raise LobbyError(f"game seat {game.seat_nation} era {game.era} != identified seat {seat.nation_file} era {seat.era}")
    spec = pr.PretenderSpec.load(spec_path)
    pr.validate(spec, gamedata_db, rules)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    god = pr.render(spec, Path(template).read_bytes(), gamedata_db)
    pretender_file = work / "pretender.2h"
    pretender_file.write_bytes(god)
    game_dir = gf.warm_game(game, cache_root, pretender_file, port=port, engine=engine, gamedata_db=gamedata_db)
    trn = game_dir / f"{seat.nation_file}.trn"
    if not trn.exists():
        raise LobbyError(f"the seat was taken but no turn-1 {trn.name} appeared in {game_dir}")
    return LobbyResult(seat=seat, rules_source=rules.source, pretender_spec=spec_path, pretender_file=pretender_file,
                       game_dir=game_dir, trn_path=trn)


def _nation_display_name(gamedata_db, nation_id: int) -> str:
    """`nations.name` -- the name that opens this nation's own record in the files."""
    import sqlite3
    con = sqlite3.connect(str(gamedata_db))
    try:
        row = con.execute("SELECT name FROM nations WHERE id = ?", (str(nation_id),)).fetchone()
    finally:
        con.close()
    if row is None:
        raise ValueError(f"nation {nation_id} is not in the gamedata nations table")
    return str(row[0])


def enter(dot: Dot, game: gf.GameSpec, *, work: Path, cache_root: Path, gamedata_db: Path, engine: Path,
          store=None, port: int = 16640, birth: dict | None = None) -> LobbyResult:
    """A1-A4 in order, from the seat the GAME names, then the lobby row into the store.

    `birth`, when given, is A4b: the sighted client opens the built game once and ends a
    turn, so the seat has a client-born `.2h` for `reconstruct_2h` to rebuild every later
    turn's orders from (documents/2h-format.md; client/birth.py). Keys: `install_dir`,
    `save_root`, `map_dir`, `shots`. The game is COPIED out of the cache first (a birth
    advances it to turn 2 and the cache must stay a turn-1 setup); the result's
    `game_dir`/`trn_path` point at the born copy."""
    seat = identify_seat(game.seat_nation, gamedata_db)
    rules = rules_for(seat, dot, gamedata_db)
    spec_path, template = choose_pretender(seat, dot, game.opponents)
    result = take_seat(seat, spec_path, template, rules, game, work=work, cache_root=cache_root,
                       gamedata_db=gamedata_db, engine=engine, port=port)
    if birth is not None and birth.get("headless", True):
        # HEADLESS BIRTH: the game's first orders file is built from its own .trn
        # (formats/birth_2h), so a training run never opens a window. The graphical client is
        # only used when a caller explicitly asks for it with headless=False.
        from dominions.formats import birth_2h
        first = birth_2h.first_orders_file(result.trn_path, gamedata_db, seat.nation_id,
                                           _nation_display_name(gamedata_db, seat.nation_id))
        (result.game_dir / f"{seat.nation_file}.2h").write_bytes(first)
        if store is not None:
            store.set_meta("birth", {"kind": "headless", "bytes": len(first)})
    elif birth is not None:
        import shutil

        from dominions.client.birth import birth as client_birth
        born = Path(work) / "born" / result.game_dir.name          # the directory keeps the game's NAME (the engine checks it)
        shutil.rmtree(born.parent, ignore_errors=True)
        shutil.copytree(result.game_dir, born)
        report = client_birth(born, nation_file=seat.nation_file, install_dir=Path(birth["install_dir"]),
                              save_root=Path(birth["save_root"]), map_dir=Path(birth["map_dir"]), shots=Path(birth["shots"]),
                              game_name=result.game_dir.name)
        result = LobbyResult(seat=seat, rules_source=result.rules_source, pretender_spec=result.pretender_spec,
                             pretender_file=result.pretender_file, game_dir=born, trn_path=born / f"{seat.nation_file}.trn")
        if store is not None:
            store.set_meta("birth", {"steps": report.steps, "turn_after": report.turn_after})
    if store is not None:
        lobby_row = {"coordinate": dot.coordinate, "nation_file": seat.nation_file, "nation_id": seat.nation_id,
                     "era": seat.era, "rules": rules.source, "pretender_spec": str(spec_path.name),
                     "opponents": [list(o) for o in game.opponents], "map": str(game.map_file), "game_dir": str(result.game_dir)}
        store.set_meta("lobby", lobby_row)
        # the per-game observation catalogue: what THIS game exposes, from the registry and turn 1
        from dominions.agent.obs_registry import catalogue
        from dominions.agent.perception import perceive
        obs = perceive(result.trn_path, gamedata_db, seat.nation_id, seat.nation_file)
        store.set_meta("obs_catalogue", catalogue(obs, game=lobby_row))
    return result
