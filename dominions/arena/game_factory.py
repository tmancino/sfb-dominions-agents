"""The Game Factory: build a reproducible, versioned Dominions 6 starting game.

Plain-English intent: every eval or self-play run needs to start every game from the
SAME "board setup" -- same map, same opposing nations, same AI strength -- so that a
difference measured later is a difference in AGENT play, not a lucky or unlucky
starting position. This module is the one place that turns a small declarative spec
(`GameSpec`) into the exact engine command line (`command`), and into an actual
hosted turn-1 game directory with a provenance manifest recorded next to it
(`make_game`). `EvalSlate` names a fixed, checked-in configuration that eval and
self-play runs draw games from, so "the same slate" always means the same thing.

Recipe (generalises `formats/make_human_seat.make`, proven 2026-08-30): create an
ALL-AI game on a FIXED map (`--mapfile`, NEVER `--randmap`) -> host to turn 1 (every
god and capital is auto-designed) -> flip the seat nation's 4 control bytes AI->human
in `ftherlnd` -> host again, which writes the seat's real turn-1 `.trn`.

Determinism caveat, stated honestly (see `documents/ml-architecture-plan.md` R1): the
engine exposes NO turn-RNG seed flag. Events and battles are randomised on every
host, so per-game OUTCOMES are never reproducible -- only the SETUP is (map, seat,
opponents, difficulty, world knobs). Comparability across runs comes from running
enough games on an identical slate, or from running competing agents on the SAME set
of factory-built starting games -- never from a hidden seed, because there is none.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from dominions.formats.make_human_seat import flip_to_human
from dominions.gym import substrate

from .tga import PROVINCE_WHITE, write_tga

#: The six named AI-strength levels the engine exposes, in the order the engine
#: documents them (1..6), and the flag that selects each one for one nation. VERIFIED
#: against the installed `dom6_amd64`/`dom6_mac` binaries and `.claude/skills/
#: dominions-arena/SKILL.md`: "the difficulty IS the flag name; there is no generic
#: --ai flag". A map's own `#computerplayer` line does NOT open an AI slot (measured:
#: two of them gave `ais 0`) -- only these command-line flags do.
DIFFICULTY_FLAGS = {
    "easy": "--easyai",
    "normal": "--normai",
    "difficult": "--diffai",
    "mighty": "--mightyai",
    "master": "--masterai",
    "impossible": "--impai",
}

#: The VERIFIED map from the nation-file key used throughout this package (gamedata's
#: `file_name_base`: `early_` / `mid_` / `late_` + name; see `gym/env.py::_nation_display_name`)
#: to the engine's own numeric nation id -- ALL 103 nations of all three eras. Captured
#: from `dom6_mac --textonly --nosteam --listnations` (build 6.36, 2026-09-03) and joined
#: to gamedata's `nations` table by id, names cross-checked (a test holds the table to
#: gamedata; gamedata's 27 other rows are era-0 placeholders `nation_NN`, not nations). Extend or
#: refresh it the same way -- never by guessing an id: a wrong id silently opens or closes
#: the wrong nation.
NATION_IDS = {
    # ----- Era 1 -----
    "early_arcoscephale": 5,  # Arcoscephale, Golden Era
    "early_mekone": 6,  # Mekone, Brazen Giants
    "early_pangaea": 7,  # Pangaea, Age of Revelry
    "early_ermor": 8,  # Ermor, New Faith
    "early_sauromatia": 9,  # Sauromatia, Amazon Queens
    "early_fomoria": 10,  # Fomoria, The Cursed Ones
    "early_tirnanog": 11,  # Tir na n'Og, Land of the Ever Young
    "early_marverni": 12,  # Marverni, Time of Druids
    "early_ulm": 13,  # Ulm, Enigma of Steel
    "early_pyrene": 14,  # Pyrène, Kingdom of the Bekrydes
    "early_agartha": 15,  # Agartha, Pale Ones
    "early_abysia": 16,  # Abysia, Children of Flame
    "early_gath": 17,  # Hinnom, Sons of the Fallen
    "early_ubar": 18,  # Ubar, Kingdom of the Unseen
    "early_ur": 19,  # Ur, The First City
    "early_kailasa": 20,  # Kailasa, Rise of the Ape Kings
    "early_lanka": 21,  # Lanka, Land of Demons
    "early_tienchi": 22,  # T'ien Ch'i, Spring and Autumn
    "early_yomi": 23,  # Yomi, Oni Kings
    "early_caelum": 24,  # Caelum, Eagle Kings
    "early_mictlan": 25,  # Mictlan, Reign of Blood
    "early_xibalba": 26,  # Xibalba, Vigil of the Sun
    "early_ctis": 27,  # C'tis, Lizard Kings
    "early_machaka": 28,  # Machaka, Lion Kings
    "early_berytos": 29,  # Berytos, The Phoenix Empire
    "early_vanheim": 30,  # Vanheim, Age of Vanir
    "early_helheim": 31,  # Helheim, Dusk and Death
    "early_bogarus": 32,  # Rus, Sons of Heaven
    "early_niefelheim": 33,  # Niefelheim, Sons of Winter
    "early_muspelheim": 34,  # Muspelheim, Sons of Fire
    "early_pelagia": 40,  # Pelagia, Pearl Kings
    "early_oceania": 41,  # Oceania, Coming of the Capricorns
    "early_therodos": 42,  # Therodos, Telkhine Spectre
    "early_atlantis": 43,  # Atlantis, Emergence of the Deep Ones
    "early_rlyeh": 44,  # R'lyeh, Time of Aboleths
    # ----- Era 2 -----
    "mid_arcoscephale": 50,  # Arcoscephale, The Old Kingdom
    "mid_phlegra": 51,  # Phlegra, Deformed Giants
    "mid_pangaea": 52,  # Pangaea, Age of Bronze
    "mid_asphodel": 53,  # Asphodel, Carrion Woods
    "mid_ermor": 54,  # Ermor, Ashen Empire
    "mid_sceleria": 55,  # Sceleria, The Reformed Empire
    "mid_pythium": 56,  # Pythium, Emerald Empire
    "mid_man": 57,  # Man, Tower of Avalon
    "mid_eriu": 58,  # Eriu, Last of the Tuatha
    "mid_agartha": 59,  # Agartha, Golem Cult
    "mid_ulm": 60,  # Ulm, Forges of Ulm
    "mid_marignon": 61,  # Marignon, Fiery Justice
    "mid_pyrene": 62,  # Pyrène, Time of the Akelarre
    "mid_abysia": 63,  # Abysia, Blood and Fire
    "mid_gath": 64,  # Ashdod, Reign of the Anakim
    "mid_naba": 65,  # Na'Ba, Queens of the Desert
    "mid_ur": 66,  # Uruk, City States
    "mid_ind": 67,  # Ind, Magnificent Kingdom of Exalted Virtue
    "mid_bandarlog": 68,  # Bandar Log, Land of the Apes
    "mid_tienchi": 69,  # T'ien Ch'i, Imperial Bureaucracy
    "mid_bakemono": 70,  # Shinuyama, Land of the Bakemono
    "mid_caelum": 71,  # Caelum, Reign of the Seraphim
    "mid_nazca": 72,  # Nazca, Kingdom of the Sun
    "mid_mictlan": 73,  # Mictlan, Reign of the Lawgiver
    "mid_xibalba": 74,  # Xibalba, Flooded Caves
    "mid_ctis": 75,  # C'tis, Miasma
    "mid_machaka": 76,  # Machaka, Reign of Sorcerors
    "mid_phaeacia": 77,  # Phaeacia, Isle of the Dark Ships
    "mid_vanheim": 78,  # Vanheim, Arrival of Man
    "mid_rus": 79,  # Vanarus, Land of the Chuds
    "mid_jotunheim": 80,  # Jotunheim, Iron Woods
    "mid_nid": 81,  # Nidavangr, Bear, Wolf and Crow
    "mid_ys": 85,  # Ys, Morgen Queens
    "mid_pelagia": 86,  # Pelagia, Triton Kings
    "mid_oceania": 87,  # Oceania, Mermidons
    "mid_atlantis": 88,  # Atlantis, Kings of the Deep
    "mid_rlyeh": 89,  # R'lyeh, Fallen Star
    # ----- Era 3 -----
    "late_arcoscephale": 95,  # Arcoscephale, Sibylline Guidance
    "late_phlegra": 96,  # Phlegra, Sleeping Giants
    "late_pangaea": 97,  # Pangaea, New Era
    "late_pythium": 98,  # Pythium, Serpent Cult
    "late_lemur": 99,  # Lemuria, Soul Gates
    "late_chelms": 100,  # Man, Towers of Chelms
    "late_ulm": 101,  # Ulm, Black Forest
    "late_agartha": 102,  # Agartha, Ktonian Dead
    "late_marignon": 103,  # Marignon, Conquerors of the Sea
    "late_abysia": 104,  # Abysia, Blood of Humans
    "late_ragha": 105,  # Ragha, Dual Kingdom
    "late_caelum": 106,  # Caelum, Return of the Raptors
    "late_gath": 107,  # Gath, Last of the Giants
    "late_patala": 108,  # Patala, Reign of the Nagas
    "late_tienchi": 109,  # T'ien Ch'i, Barbarian Kings
    "late_jomon": 110,  # Jomon, Human Daimyos
    "late_mictlan": 111,  # Mictlan, Blood and Rain
    "late_xibalba": 112,  # Xibalba, Return of the Zotz
    "late_ctis": 113,  # C'tis, Desert Tombs
    "late_midgard": 115,  # Midgård, Age of Men
    "late_rus": 116,  # Bogarus, Age of Heroes
    "late_utgard": 117,  # Utgård, Well of Urd
    "late_vaetti": 118,  # Vaettiheim, Wolf Kin Jarldom
    "late_feminie": 119,  # Feminie, Sage-Queens
    "late_piconye": 120,  # Piconye, Legacy of the Prester King
    "late_andramania": 121,  # Andramania, Dog Republic
    "late_pyrene": 123,  # Pyrène, Cambion Kings
    "late_zemaitia": 124,  # Zemaitia, Sylvan Knights
    "late_erytheia": 125,  # Erytheia, Kingdom of Two Worlds
    "late_atlantis": 126,  # Atlantis, Frozen Sea
    "late_rlyeh": 127,  # R'lyeh, Dreamlands
}

#: Where the local engine install and its map/config directories live. Matches
#: `formats/make_human_seat.py`'s `DOM`/`ENV` constants -- the same box, the same
#: proven recipe.
DOM6_INSTALL_DIR = Path(os.path.expanduser("~/AI/dominions6"))
DOM6_CONF_DIR = Path(os.path.expanduser("~/.dominions6"))
#: MEASURED, not assumed (2026-09): `DOM6_LOCALMAPS` pointing at an arbitrary
#: directory does NOT work on this install -- a map copied into a fresh directory
#: and pointed at with `DOM6_LOCALMAPS` still fails "Map specified by --mapfile was
#: not found", even though the identical file loads fine from
#: `~/.dominions6/maps`. Only that one directory was proven to work. So
#: `make_game` stages (copies) the spec's map + image into it before every run,
#: rather than trusting an arbitrary `DOM6_LOCALMAPS` value.
DOM6_MAPS_DIR = DOM6_CONF_DIR / "maps"
DEFAULT_ENGINE_BINARY = DOM6_INSTALL_DIR / "dom6_mac"


class InvalidGameSpec(ValueError):
    """A `GameSpec` was invalid -- fail loud rather than build a bad game from it."""


class GameCreationFailed(RuntimeError):
    """The engine did not produce the expected files for a game we tried to build."""


def _nation_id(nation: str) -> int:
    """Resolve a `mid_<name>` nation key to its numeric engine id, or fail loud."""
    try:
        return NATION_IDS[nation]
    except KeyError:
        raise InvalidGameSpec(
            f"unknown nation {nation!r}; not in NATION_IDS -- extend it by running "
            f"--listnations against the installed engine, never by guessing"
        ) from None


@dataclass(frozen=True)
class GameSpec:
    """A reproducible game setup: a fixed map, our seat, and named AI opponents.

    map_file      path to a `.map` file that already exists on disk (never a
                   `--randmap` roll -- the whole point is the SAME board every time).
    seat_nation   the `mid_<name>` nation our agent will play, e.g. "mid_ulm".
    opponents     `((nation, difficulty), ...)` -- each a `mid_<name>` key and one of
                   the six named AI-strength levels (see `DIFFICULTY_FLAGS`).
    indepstr      independent (unowned-province) garrison strength.
    magicsites    magic-site frequency.
    era           1 (Early), 2 (Middle), or 3 (Late).
    name          the save name the engine creates the game under.
    """

    map_file: Path
    seat_nation: str
    opponents: tuple[tuple[str, str], ...]
    indepstr: int = 5
    magicsites: int = 40
    era: int = 2
    name: str = "factory_game"
    extra_args: tuple[str, ...] = ()   #: further engine switches, e.g. ("--thrones", "2", "1", "0", "--requiredap", "3")

    def __post_init__(self) -> None:
        object.__setattr__(self, "map_file", Path(self.map_file))
        object.__setattr__(
            self, "opponents", tuple((n, d) for n, d in self.opponents)
        )
        if not self.map_file.exists():
            raise InvalidGameSpec(f"map file not found: {self.map_file}")
        _nation_id(self.seat_nation)  # raises InvalidGameSpec if unknown
        if not self.opponents:
            raise InvalidGameSpec("at least one AI opponent is required")
        for nation, difficulty in self.opponents:
            _nation_id(nation)
            if difficulty not in DIFFICULTY_FLAGS:
                raise InvalidGameSpec(
                    f"unknown AI difficulty {difficulty!r} for {nation!r}; must be "
                    f"one of {sorted(DIFFICULTY_FLAGS)}"
                )
        opponent_nations = [n for n, _ in self.opponents]
        if self.seat_nation in opponent_nations:
            raise InvalidGameSpec(
                f"seat nation {self.seat_nation!r} is also listed as an opponent"
            )
        if len(opponent_nations) != len(set(opponent_nations)):
            raise InvalidGameSpec(f"duplicate opponent nation in {opponent_nations}")
        if self.era not in (1, 2, 3):
            raise InvalidGameSpec(f"era must be 1, 2, or 3, got {self.era}")
        if self.indepstr < 0:
            raise InvalidGameSpec(f"indepstr must be >= 0, got {self.indepstr}")
        if self.magicsites < 0:
            raise InvalidGameSpec(f"magicsites must be >= 0, got {self.magicsites}")
        if not self.name or not self.name.strip():
            raise InvalidGameSpec("name must not be empty")


def command(spec: GameSpec) -> list[str]:
    """The exact engine argv `spec` produces to CREATE the game.

    Pure and offline -- no engine call, no filesystem write beyond what `GameSpec`
    already validated exists. The seat nation is opened as an ordinary "normal" AI
    slot too (so the engine auto-designs its god and capital along with everyone
    else's on the turn-1 host); `make_game` flips it to human AFTER that host, so its
    auto-design difficulty here does not affect the final game.
    """
    args = [
        "--textonly", "--nosteam", "--newgame",
        "--era", str(spec.era),
        "--mapfile", spec.map_file.name,
        DIFFICULTY_FLAGS["normal"], str(_nation_id(spec.seat_nation)),
    ]
    for nation, difficulty in spec.opponents:
        args += [DIFFICULTY_FLAGS[difficulty], str(_nation_id(nation))]
    args += [
        # SCORE GRAPHS ON. Measured 2026-09-04: without this the .trn's score-history block
        # stopped growing after turn 2, every score-derived tracker read the opening turns for
        # the whole game, and a nation was extinguished by dominion pressure with its dominion
        # belief reading "17 candles, flat". The engine's AI sees the graphs regardless; a
        # training seat that cannot is blind by choice. A real multiplayer game may keep them
        # off, and then the trackers honestly read unknown (`DominionTracker`).
        "--scoregraphs",
        "--indepstr", str(spec.indepstr),
        "--magicsites", str(spec.magicsites),
        *spec.extra_args,
        "--masterpass", "tst", spec.name,
    ]
    return args


def _stage_map(spec: GameSpec, *, maps_dir: Path | None = None) -> None:
    """Copy map assets into the selected catalog, defaulting to DOM6_MAPS_DIR.

    Factory sources pass their private catalog to avoid the engine map limit.
    Preserve the ONE-FOLDER-PER-MAP layout the engine
    scans: measured 2026-09-02 with the engine's own `-ddd` trace, the Linux build
    lists the SUBFOLDERS of `DOM6_LOCALMAPS` ("findmapsinfolder") and reports
    "0 maps" for files at the top level, failing the game start with the
    illegible "Map specified by --mapfile was not found"; the mac build accepts
    both, so the subfolder is the portable form. A no-op if the map is already
    there and unchanged; fails loud if the map's own `#imagefile` cannot be found
    next to it, since a staged map with no image fails the same way."""
    from dominions.formats.map_file import stage_assets
    try:
        stage_assets(spec.map_file, (maps_dir if maps_dir is not None else DOM6_MAPS_DIR) / spec.map_file.stem)
    except ValueError as exc:
        raise GameCreationFailed(str(exc)) from exc


def _run(engine: Path, args: list[str], save: Path, *, wait: float | None = None, maps_dir: Path | None = None) -> None:
    """Run the engine binary once, matching `make_human_seat.run`'s two modes: a
    plain blocking call, or a background `--tcpserver` killed after `wait` seconds
    (the proven way to host a turn headlessly with no client attached).
    """
    env = {
        **os.environ,
        "DOM6_SAVE": str(save),
        "DOM6_LOCALMAPS": str(maps_dir if maps_dir is not None else DOM6_MAPS_DIR),
        "DOM6_CONF": str(DOM6_CONF_DIR),
    }
    import tempfile

    evidence_dir = Path(save) / '.factory-runs'
    evidence_dir.mkdir(parents=True, exist_ok=True)
    record = {'command': [str(engine), *args], 'wait_seconds': wait,
              'terminated_after_wait': False, 'returncode': None}
    with tempfile.NamedTemporaryFile(mode='w', prefix='engine-', suffix='.log',
                                     dir=evidence_dir, delete=False) as output:
        log_path = Path(output.name)
        try:
            if wait:
                proc = subprocess.Popen([str(engine), *args], env=env,
                                        stdout=output, stderr=subprocess.STDOUT)
                time.sleep(wait)
                if proc.poll() is None:
                    try:
                        proc.send_signal(signal.SIGKILL)
                        record['terminated_after_wait'] = True
                    except ProcessLookupError:
                        pass
                record['returncode'] = proc.wait()
            else:
                result = subprocess.run([str(engine), *args], env=env,
                                        stdout=output, stderr=subprocess.STDOUT, timeout=180)
                record['returncode'] = result.returncode
        except Exception as error:
            record['error'] = repr(error)
            raise
        finally:
            log_path.with_suffix('.json').write_text(json.dumps(record, indent=2))
    if record['returncode'] != 0 and not (
            record['terminated_after_wait'] and record['returncode'] == -signal.SIGKILL):
        raise GameCreationFailed(f"engine exit {record['returncode']}; evidence: {log_path}")


def validate_source_startup(host_wait, server_port):
    """Reject invalid startup options before creating maps, saves or processes."""
    if type(server_port) is not int or not 1 <= server_port <= 65535:
        raise ValueError("server port must be an integer in 1..65535")
    if (type(host_wait) not in (int, float)
            or not math.isfinite(host_wait) or host_wait <= 0):
        raise ValueError("host wait must be finite and positive")


def make_game(
    spec: GameSpec,
    save_root: Path,
    engine: Path | None = None,
    *,
    host_wait: float = 20,
    server_port: int = 16600,
    stationary_opponents: tuple[str, ...] = (),
) -> Path:
    """Headlessly build `spec` into a real turn-1 game directory and return its path.

    Steps (see the module docstring for why): create all-AI -> host to turn 1 (auto-
    designs every god) -> flip the seat nation AI->human -> host again (writes the
    seat's real `.trn`). Then writes a `<name>.manifest.json` provenance file next to
    the game directory: `gym/substrate.manifest` over the game dir plus the engine
    binary's own SHA-256, so the starting state is versioned and auditable, and the
    full `GameSpec` that produced it.

    `engine` defaults to the local `dom6_mac` binary (native, no emulation, matching
    the proven `make_human_seat` recipe); pass a different binary path (e.g. the
    Linux `dom6_amd64`, run inside Docker by a caller) to use another install.
    """
    validate_source_startup(host_wait, server_port)
    engine = Path(engine) if engine is not None else DEFAULT_ENGINE_BINARY
    if not engine.exists():
        raise GameCreationFailed(f"engine binary not found: {engine}")

    if set(stationary_opponents) - {nation for nation, _ in spec.opponents}:
        raise InvalidGameSpec("stationary opponents must be configured opponent seats")

    save_root = Path(save_root)
    shutil.rmtree(save_root, ignore_errors=True)
    save_root.mkdir(parents=True)

    maps_dir = save_root / ".maps"
    _stage_map(spec, maps_dir=maps_dir)
    _run(engine, command(spec), save_root, maps_dir=maps_dir)  # create
    _run(
        engine,
        ["--textonly", "--nosteam", "--nowarnend", "--tcpserver", "--port", str(server_port),
         "--statusdump", spec.name],
        save_root, wait=host_wait, maps_dir=maps_dir,
    )  # host -> turn 1, every god auto-designed

    game_dir = save_root / spec.name
    ftherlnd = game_dir / "ftherlnd"
    if not ftherlnd.exists():
        raise GameCreationFailed(
            f"no ftherlnd after the first host -- the engine did not create "
            f"{game_dir}: {sorted(p.name for p in save_root.glob('*'))}"
        )
    flip_to_human(ftherlnd, _nation_id(spec.seat_nation))
    for nation in stationary_opponents:
        flip_to_human(ftherlnd, _nation_id(nation))

    _run(
        engine,
        ["--textonly", "--nosteam", "--nowarnend", "--host", spec.name],
        save_root, maps_dir=maps_dir,
    )  # write the seat's real turn-1 .trn

    seat_trn = game_dir / f"{spec.seat_nation}.trn"
    if not seat_trn.exists():
        raise GameCreationFailed(
            f"no {seat_trn.name} after the seat-flip host -- the seat was not "
            f"produced: {sorted(p.name for p in game_dir.glob('*.trn'))}"
        )

    record = substrate.manifest(game_dir, engine_binary=engine)
    record["source_maps_dir"] = str(maps_dir)
    record["source_server_port"] = server_port
    record["host_wait_seconds"] = host_wait
    record["stationary_opponents"] = list(stationary_opponents)
    record["game_spec"] = {
        "map_file": str(spec.map_file),
        "seat_nation": spec.seat_nation,
        "opponents": [list(o) for o in spec.opponents],
        "indepstr": spec.indepstr,
        "magicsites": spec.magicsites,
        "era": spec.era,
        "name": spec.name,
    }
    manifest_path = save_root / f"{spec.name}.manifest.json"
    manifest_path.write_text(json.dumps(record, indent=2, sort_keys=True))

    return game_dir


def lobby_command(spec: GameSpec, port: int) -> list[str]:
    """The exact engine argv that opens `spec` as a WAITING lobby server: every
    opponent an AI at its difficulty, our seat left open for a pretender
    upload, and `--uploadmaxp 1` so the game starts itself on that upload.
    Pure and offline. (The create-then-flip flow `command`/`make_game` use
    cannot carry a designed god: its create step already rolls every god, and
    the engine never reads a god file placed in a game directory -- measured
    2026-09-02, plan revision 3.)"""
    args = [
        "--textonly", "--nosteam", "--nowarnend",
        "--tcpserver", "--port", str(port),
        "--newgame", "--era", str(spec.era),
        "--mapfile", spec.map_file.name,
    ]
    for nation, difficulty in spec.opponents:
        args += [DIFFICULTY_FLAGS[difficulty], str(_nation_id(nation))]
    args += [
        # SCORE GRAPHS ON. Measured 2026-09-04: without this the .trn's score-history block
        # stopped growing after turn 2, every score-derived tracker read the opening turns for
        # the whole game, and a nation was extinguished by dominion pressure with its dominion
        # belief reading "17 candles, flat". The engine's AI sees the graphs regardless; a
        # training seat that cannot is blind by choice. A real multiplayer game may keep them
        # off, and then the trackers honestly read unknown (`DominionTracker`).
        "--scoregraphs",
        "--indepstr", str(spec.indepstr),
        "--magicsites", str(spec.magicsites),
        # THE SPEC'S OWN SWITCHES. This path dropped them silently until 2026-09-04, so a spec
        # asking for `--nodiplo` or `--thrones` got the defaults and the game looked fine --
        # the worst kind of bug, because the setting it hides is one the whole run depends on.
        *spec.extra_args,
        "--masterpass", "tst", "--uploadmaxp", "1", "--statusdump", spec.name,
    ]
    return args


def _nation_label(nation: str) -> str:
    """`mid_ulm` -> "Ulm": the name the client's lobby lists."""
    return nation.split("_", 1)[-1].capitalize()


def make_game_with_pretender(
    spec: GameSpec, pretender_file: Path, save_root: Path, *, engine: Path | None = None,
    port: int = 16640, start_timeout: float = 180.0, validate_with_client: bool = False,
    client_game_dir: Path | None = None, shots_dir: Path | None = None,
    gamedata_db: Path | None = None,
) -> Path:
    """Build a reproducible starting game whose seat god is `pretender_file`
    (a newlords file `arena/pretender.render` built).

    Fast door (default, no client -- measured 2026-09-02): the god file is
    PLACED as `<save>/<name>/<seat>.2h` BEFORE the lobby server starts; the
    server counts it as that seat's upload and, with `--uploadmaxp 1`, starts
    the game itself (16 s on the 30-province map, the Master Alchemist on the
    turn-1 map). This is the door a search over thousands of gods can afford.
    (The earlier "file drop is never read" finding holds only for the
    create-then-flip flow, where the game already existed.)

    `validate_with_client=True` takes the slow door instead: the real client
    uploads the same file through its own screens (`client/upload_pretender.py`,
    screenshot-read clicks) -- the validator for a sampled god, never the
    per-candidate path. Either way the seat's turn-1 `.trn` is VERIFIED to
    carry the file's chassis before the manifest is written (substrate hash +
    engine SHA + GameSpec + the pretender's SHA-256, read-back and which door).
    Raises `GameCreationFailed` on any step that did not happen -- never a
    game with a different god.
    """
    from dominions.formats import pretender_design as pd
    from dominions.formats.state_reader import read_trn_units

    engine = Path(engine) if engine is not None else DEFAULT_ENGINE_BINARY
    if not engine.exists():
        raise GameCreationFailed(f"engine binary not found: {engine}")
    pretender_file = Path(pretender_file)
    god = pretender_file.read_bytes()
    _stage_map(spec)
    save_root = Path(save_root)
    shutil.rmtree(save_root, ignore_errors=True)
    game_dir = save_root / spec.name
    game_dir.mkdir(parents=True)
    uploaded = game_dir / f"{spec.seat_nation}.2h"
    if not validate_with_client:
        uploaded.write_bytes(god)  # the fast door: in place before the server looks
    log_path = save_root / f"{spec.name}.server.log"
    env = {**os.environ, "DOM6_SAVE": str(save_root), "DOM6_LOCALMAPS": str(DOM6_MAPS_DIR),
           "DOM6_CONF": str(DOM6_CONF_DIR)}
    with open(log_path, "w") as log:
        server = subprocess.Popen([str(engine), *lobby_command(spec, port)], env=env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    seat_trn = game_dir / f"{spec.seat_nation}.trn"
    steps: list[str] = ["god file placed before the lobby server started"]
    try:
        if validate_with_client:
            from dominions.client import upload_pretender
            deadline = time.time() + 60
            while "Setup port" not in log_path.read_text(errors="replace"):
                if server.poll() is not None or time.time() > deadline:
                    raise GameCreationFailed(
                        f"lobby server did not open port {port}: "
                        f"{log_path.read_text(errors='replace')[-600:]}")
                time.sleep(1)
            steps = upload_pretender.upload(
                pretender_file, port=port, nation_label=_nation_label(spec.seat_nation),
                nation_key=spec.seat_nation, game_dir=client_game_dir or DOM6_INSTALL_DIR,
                shots_dir=shots_dir).steps
        deadline = time.time() + start_timeout
        while not seat_trn.exists():
            if server.poll() is not None or time.time() > deadline:
                raise GameCreationFailed(
                    f"the server did not start the game ({steps}); "
                    f"log: {log_path.read_text(errors='replace')[-600:]}")
            time.sleep(1)
        time.sleep(2)  # let the turn-1 write settle before the seat file is read
    finally:
        server.kill()  # ours, by handle -- never by port
        server.wait()
    uploaded = game_dir / f"{spec.seat_nation}.2h"
    if not uploaded.exists() or uploaded.read_bytes() != god:
        raise GameCreationFailed("the server's copy of the uploaded god is missing or differs")
    chassis = pd.read_chassis_fields(god)["type_id"]
    units = read_trn_units(seat_trn, Path(gamedata_db) if gamedata_db else _gamedata_db())
    commanders = {u["type_id"] for u in units if u.get("squad_id") is None}
    awakening = pd.read_awakening_v2(god)
    if awakening == "awake" and chassis not in commanders:
        raise GameCreationFailed(
            f"turn-1 {seat_trn.name} has no commander of chassis {chassis}: {sorted(commanders)}")
    record = substrate.manifest(game_dir, engine_binary=engine)
    record["game_spec"] = {
        "map_file": str(spec.map_file), "seat_nation": spec.seat_nation,
        "opponents": [list(o) for o in spec.opponents], "indepstr": spec.indepstr,
        "magicsites": spec.magicsites, "era": spec.era, "name": spec.name,
    }
    record["pretender"] = {
        "sha256": hashlib.sha256(god).hexdigest(), "chassis": chassis, "awakening": awakening,
        "name": pd.read_name_v2(god), "dominion": pd.read_dominion_v2(god),
        "paths": {k: v for k, v in pd.read_magic_paths(god).items() if v},
        "verified_on_map": chassis in commanders,
        "injection": "client" if validate_with_client else "file", "steps": steps,
    }
    (save_root / f"{spec.name}.manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True))
    return game_dir


def _gamedata_db() -> Path:
    return Path(__file__).resolve().parents[1] / "gamedata" / "gamedata.sqlite3"


# --- warm start: build once, clone many; host clones in parallel ----------------------
#
# Measured with native `dom6_mac` (separate save roots):
# hosting N cloned games concurrently scales almost linearly -- 1/4/8/16 hosts
# in 0.20/0.23/0.26/0.30 s wall (54 hosts/s at 16), every clone advancing to the
# next turn; 8 clones x 10 turns concurrently in 6.2 s vs ~16 s serial. The old
# "one host at a time on the Mac" rule was a DOCKER-contention artefact and does
# not apply to the native binary. A search that needs thousands of games from
# the SAME setup (map, opponents, pretender) therefore builds the starting game
# ONCE (`warm_game`, ~16-19 s through the fast door) and copies the directory
# for every run (`clone_game`, milliseconds) -- the clones host identically
# (turn 1 -> 2 verified on every clone) and each carries the same manifest.


def spec_key(spec: GameSpec, pretender_file: Path | None = None) -> str:
    """Content key of a starting-game SETUP: every GameSpec field, the map
    file's bytes and, if given, the pretender file's bytes. Two setups with the
    same key build the same game (up to the engine's own randomness)."""
    h = hashlib.sha256()
    h.update(json.dumps({
        "seat_nation": spec.seat_nation, "opponents": [list(o) for o in spec.opponents],
        "indepstr": spec.indepstr, "magicsites": spec.magicsites, "era": spec.era,
        "name": spec.name, "map_name": spec.map_file.name, "extra_args": list(spec.extra_args),
    }, sort_keys=True).encode())
    h.update(spec.map_file.read_bytes())
    if pretender_file is not None:
        h.update(Path(pretender_file).read_bytes())
    return h.hexdigest()[:16]


def clone_game(game_dir: Path, dest_root: Path) -> Path:
    """Copy a built game directory (and its manifest, if beside it) under
    `dest_root`, which becomes that clone's own `DOM6_SAVE` root. Returns the
    clone's game directory. The clone is independent: hosting it never touches
    the source."""
    game_dir = Path(game_dir)
    dest_root = Path(dest_root)
    dest = dest_root / game_dir.name
    if dest.exists():
        raise GameCreationFailed(f"clone target already exists: {dest}")
    dest_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(game_dir, dest)
    manifest = game_dir.parent / f"{game_dir.name}.manifest.json"
    if manifest.exists():
        shutil.copy(manifest, dest_root / manifest.name)
    return dest


def warm_game(spec: GameSpec, cache_root: Path, pretender_file: Path | None = None, *,
              port: int = 16640, **build_kw) -> Path:
    """The built starting game for this setup, from `cache_root` if it is
    already there (keyed by `spec_key`), else built now and cached. Callers
    `clone_game` it per run; they never host the cached copy itself."""
    cache_root = Path(cache_root)
    slot = cache_root / spec_key(spec, pretender_file)
    game_dir = slot / spec.name
    manifest = slot / f"{spec.name}.manifest.json"
    if game_dir.exists() and manifest.exists() and (game_dir / f"{spec.seat_nation}.trn").exists():
        return game_dir
    shutil.rmtree(slot, ignore_errors=True)
    if pretender_file is None:
        return make_game(spec, slot, **build_kw)
    return make_game_with_pretender(spec, pretender_file, slot, port=port, **build_kw)


@dataclass(frozen=True)
class EvalSlate:
    """A named, checked-in configuration eval and self-play draw games from.

    `spec` fixes the map + seat + opponents + difficulty; `games` is how many
    independently-built games (same slate, different random host outcomes -- see the
    module docstring's determinism caveat) make up one report. A slate is DATA, not
    logic: it exists so "run the ulm_vs_normal_x3 slate" means the same thing on
    every machine and every run, now and later.
    """

    name: str
    spec: GameSpec
    games: int = 1

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise InvalidGameSpec("EvalSlate name must not be empty")
        if self.games < 1:
            raise InvalidGameSpec(f"EvalSlate games must be >= 1, got {self.games}")

    def save_dirs(self, save_root: Path) -> list[Path]:
        """One save directory per game in the slate, under `save_root/<slate>/<k>`."""
        base = Path(save_root) / self.name
        return [base / str(k) for k in range(self.games)]


#: The 4 nations the example slates below build on, each pinned to its own start
#: province (1..4) by `#specstart` -- Ulm the seat, the rest opponents.
_EXAMPLE_MAP_NATIONS = (("mid_ulm", 1), ("mid_marignon", 2), ("mid_arcoscephale", 3),
                        ("mid_phlegra", 4))


def _build_example_map(out_dir: Path) -> Path:
    """Write (or reuse) a small 4-nation `.map` + `.tga` under `out_dir` and return
    the `.map` path. Generated from CODE, not a checked-in binary fixture: `pyproject
    .toml`'s minimal `packages=[...]` list does not ship non-`.py` package data, so a
    committed `.tga` would silently vanish from an installed build (as opposed to a
    repo checkout) and every example slate below would fail to construct. Regenerating
    from `arena/tga.py` on demand is deterministic (same bytes every time) and needs
    no packaging change.

    Every directive is from the Map Making Manual (ver 6.26), matching
    `arena/generator.py`'s own citations: `#dom2title` first, `#imagefile`/
    `#mapsize`/`#domversion` required, provinces are the white pixels in the image
    (one `#specstart` each). No `#commander`/`#units` placement -- the engine designs
    each nation's own capital and starting army from its auto-generated pretender,
    same as any ordinary game start; only `#neighbour` and `#specstart` matter here.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    map_path = out_dir / "factory_slate.map"
    tga_path = out_dir / "factory_slate.tga"

    positions = ((100, 100), (400, 100), (100, 400), (400, 400))
    write_tga(tga_path, 512, 512, {pos: PROVINCE_WHITE for pos in positions})

    lines = [
        '#dom2title "TE Dominions Game Factory example slate"',
        f"#imagefile {tga_path.name}",
        "#mapsize 512 512",
        "#domversion 600",
        '#description "Fixed 4-nation start map for game_factory.py example EvalSlates."',
        "",
        "#neighbour 1 2", "#neighbour 1 3", "#neighbour 1 4",
        "#neighbour 2 3", "#neighbour 2 4", "#neighbour 3 4",
    ]
    for nation, province in _EXAMPLE_MAP_NATIONS:
        lines += ["", f"#allowedplayer {_nation_id(nation)}",
                  f"#specstart {_nation_id(nation)} {province}"]
    map_path.write_text("\n".join(lines) + "\n")
    return map_path


#: The terrain the factory deals to a neutral province (weights): the mix a play-worthy map
#: shows. Capitals and the referee island are plains, so every start is alike.
TERRAIN_DEAL = (("plains", 40), ("forest", 25), ("highlands", 15), ("waste", 10), ("farm", 10))


def _deal_terrain(name: str, province: int) -> int:
    """A deterministic terrain mask for one province: the map's name and the province id seed
    it, so the same map builds the same way on every box (formats/map_file.TERRAIN_BITS)."""
    from dominions.formats.map_file import TERRAIN_BITS
    roll = int(hashlib.sha256(f"{name}:{province}".encode()).hexdigest()[:8], 16) % sum(w for _, w in TERRAIN_DEAL)
    for kind, weight in TERRAIN_DEAL:
        if roll < weight:
            return TERRAIN_BITS.get(kind, 0)
        roll -= weight
    return 0


def build_arena_map(out_dir: Path, name: str, nations: list[str], *, neutral: int = 12,
                    referee: str | None = None, columns: int = 5, declare_terrain: bool = True) -> Path:
    """Write a generated `.map` + `.tga`: one capital per nation plus `neutral`
    independent provinces, all laid out on a grid with 4-neighbour adjacency, and
    -- when `referee` is given -- ONE EXTRA province with NO `#neighbour` line at
    all, assigned to the referee nation.

    Why the island: the engine hosts nothing once no living human seat remains
    (measured 2026-09-02), so an all-AI game needs a human seat that merely
    holds. On an ordinary map that seat is a capital with one province and the
    AI nations overrun it early (measured: stalls at turns 16-40 on the
    30-province map). A province nobody can reach cannot be taken, so the
    referee lives to the game's end and takes no part in it. Land movement
    needs adjacency, so no `#neighbour` = unreachable.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(nations) + neutral
    positions: dict[int, tuple[int, int]] = {}
    for i in range(total):
        row, col = divmod(i, columns)
        positions[i + 1] = (80 + 120 * col, 80 + 120 * row)
    rows = (total + columns - 1) // columns
    height = 80 + 120 * rows + 140
    width = 80 + 120 * columns
    if referee is not None:
        positions[total + 1] = (width // 2, height - 70)      # off the grid, its own row
    tga_path = out_dir / f"{name}.tga"
    write_tga(tga_path, width, height, {pos: PROVINCE_WHITE for pos in positions.values()})
    lines = [f'#dom2title "{name}"', f"#imagefile {tga_path.name}",
             f"#mapsize {width} {height}", "#domversion 600", ""]
    for i in range(1, total + 1):
        row, col = divmod(i - 1, columns)
        if col + 1 < columns and i + 1 <= total:
            lines.append(f"#neighbour {i} {i + 1}")
        if i + columns <= total:
            lines.append(f"#neighbour {i} {i + columns}")
    # capitals spread across the grid: first, last, then evenly between
    slots = [round(1 + k * (total - 1) / max(1, len(nations) - 1)) for k in range(len(nations))] \
        if len(nations) > 1 else [1]
    if declare_terrain:
        # TERRAIN DECLARED (user 2026-09-05): the turn file does not carry terrain, so the map
        # says it and perception reads it back (formats/map_file); capitals and the island plains
        lines.append("")
        for i in range(1, total + (2 if referee is not None else 1)):
            mask = 0 if (i in slots or i == total + 1) else _deal_terrain(name, i)
            lines.append(f"#terrain {i} {mask}")
    for nation, province in zip(nations, slots):
        lines += ["", f"#allowedplayer {_nation_id(nation)}", f"#specstart {_nation_id(nation)} {province}"]
    if referee is not None:
        lines += ["", f"#allowedplayer {_nation_id(referee)}",
                  f"#specstart {_nation_id(referee)} {total + 1}",
                  f"#landname {total + 1} \"Referee Island\""]
    map_path = out_dir / f"{name}.map"
    map_path.write_text("\n".join(lines) + "\n")
    return map_path


#: The map the example slates below build on: generated once into a stable cache
#: directory (not a path on the local machine's engine install) so the examples
#: construct identically on every box and in CI, with no engine required.
EXAMPLE_MAP = _build_example_map(Path(tempfile.gettempdir()) / "te_dominions_game_factory_fixtures")

#: Ulm vs. three Standard-difficulty opponents, three games -- the baseline slate a
#: first eval report runs against.
ULM_VS_NORMAL_X3 = EvalSlate(
    name="ulm_vs_normal_x3",
    spec=GameSpec(
        map_file=EXAMPLE_MAP,
        seat_nation="mid_ulm",
        opponents=(
            ("mid_marignon", "normal"),
            ("mid_arcoscephale", "normal"),
            ("mid_phlegra", "normal"),
        ),
        name="ulm_vs_normal_x3",
    ),
    games=3,
)

#: Ulm vs. one opponent, difficulty ramped from Easy to Impossible -- for
#: characterising an agent version across the AI-strength range (R1: sweep D).
ULM_DIFFICULTY_RAMP = tuple(
    EvalSlate(
        name=f"ulm_difficulty_ramp_{difficulty}",
        spec=GameSpec(
            map_file=EXAMPLE_MAP,
            seat_nation="mid_ulm",
            opponents=(("mid_marignon", difficulty),),
            name=f"ulm_difficulty_ramp_{difficulty}",
        ),
        games=1,
    )
    for difficulty in DIFFICULTY_FLAGS
)
