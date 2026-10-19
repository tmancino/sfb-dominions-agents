"""Generate a Dominions 6 arena map: a controlled battle between specified armies.

WHAT THIS IS FOR
    An RL measurement rig needs a way to ask "does army A beat army B" thousands of times and
    get a truthful answer. Dominions already contains the only faithful referee there is --
    its own engine -- so the job is not to simulate combat, it is to SET UP a battle the engine
    will resolve. That is what a map file does: place armies, mark both sides computer-
    controlled, host one turn, read the result.

WHAT IT DELIBERATELY DOES NOT DO
    It cannot script tactics. Game Manual p.45: "Up to five specific orders can be scripted for
    a single commander. If a commander receives no orders, the AI will assign them." Orders
    live in the .2h turn file, whose format Illwinter does not publish (the File Formats manual
    covers only .d6m). So the engine's battle AI drives the fighting.

    That makes this an instrument for measuring army COMPOSITION, not tactical decision-making.
    Said plainly here so nobody reads a composition result as a policy result.

EVERY DIRECTIVE BELOW IS FROM THE MAP MAKING MANUAL (ver 6.26), NOT INFERRED
    #dom2title      required, must be the FIRST command
    #imagefile      required, .tga, >=256x256, 24 or 32 bit
    #mapsize w h    required
    #domversion     600 for Dominions 6
    #neighbour a b  movement between two provinces, both directions
    #terrain p mask bitmask; 0 is plain land. 512 = cannot be a start location
    #land p         sets the active province AND KILLS EVERYONE IN IT -- the clean slate
    #commander "t"  puts a commander in the active province; becomes the active commander
    #units n "t"    gives a squad to the active commander
    #specstart n p  assign nation n to start province p
    #allowedplayer  must be repeated per nation or the map hosts only one player
    #computerplayer n d   nation is ALWAYS computer controlled, d = 1..5 (Easy..Impossible)

    Provinces themselves are defined by WHITE PIXELS in the image, one pixel each -- not by
    #pb. #pb only paints the dominion overlay area and the manual says it "really cannot be
    entered without using the map editor", so this generator does not emit it. A map without
    #pb plays; it just has no painted province shading.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .tga import PROVINCE_WHITE, write_tga

# #computerplayer difficulty, from the manual: "Difficulty ranges from one to five. One is Easy
# AI. Two is Standard difficulty, followed by Difficult (3), Mighty (4) and Impossible (5)."
#
# CALIBRATION WARNING, from Game Manual p.30: these levels are a HANDICAP, not a skill ladder.
# The AI "play[s] using the same rules as human players, except for any possible resource
# bonuses" -- Easy -30%, Standard 0, Difficult +30%, Mighty +60%, Impossible +150% to money,
# resources, recruitment points and magic. In an arena battle the armies are placed directly,
# so an income bonus has nothing to act on: for a pure battle these levels are close to
# meaningless. Use them for multi-turn scenarios, not for one-shot fights.
AI_LEVELS = {"easy": 1, "standard": 2, "difficult": 3, "mighty": 4, "impossible": 5}

TERRAIN_PLAINS = 0
TERRAIN_NOSTART = 512   # manual: "Tags a province as nonstartable ... adds 512 to the mask"


@dataclass(frozen=True)
class Squad:
    """`#units <nbr> "<type>"` — a block of troops under the active commander."""
    count: int
    unit: str | int

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError(f"squad count must be >= 1, got {self.count}")
        if isinstance(self.unit, str) and not self.unit.strip():
            raise ValueError("squad unit type must not be empty")


@dataclass
class Commander:
    """`#commander "<type>"` plus its squads. Troops need a leader; see Game Manual p.70."""
    unit: str | int
    squads: list[Squad] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.unit, str) and not self.unit.strip():
            raise ValueError("commander type must not be empty")


@dataclass
class Combatant:
    """One side of the fight: a nation, its province, and what it brings."""
    nation: int
    commanders: list[Commander]
    ai_level: str | None = "standard"

    def __post_init__(self) -> None:
        # The manual's own range for nation numbers in the hosting flags is 5-499.
        if not 5 <= self.nation <= 499:
            raise ValueError(f"nation number out of range 5..499: {self.nation}")
        # An EMPTY commanders list is legal and means "this nation starts normally, with
        # whatever the engine gives it". Two real uses: a plain nation-vs-nation matchup, and
        # the OBSERVER SEAT — Dominions refuses to start a game with no human player, so one
        # seat must be human, and it is given no army and never submits orders.
        #
        # There is deliberately NO "troops without a commander" check here: a Squad only exists
        # INSIDE a Commander, so the state is unrepresentable. An earlier version of this class
        # carried such a guard; it could never fire, which is worse than no guard because it
        # reads as protection that is not there.
        if self.ai_level is not None and self.ai_level not in AI_LEVELS:
            raise ValueError(
                f"ai_level must be one of {sorted(AI_LEVELS)} or None, got {self.ai_level!r}"
            )


@dataclass
class ArenaSpec:
    title: str
    combatants: list[Combatant]
    width: int = 512
    height: int = 512

    def __post_init__(self) -> None:
        if len(self.combatants) < 2:
            raise ValueError("an arena needs at least two combatants")
        nations = [c.nation for c in self.combatants]
        if len(set(nations)) != len(nations):
            raise ValueError(f"each combatant needs a distinct nation; got {nations}")
        if not self.title.strip():
            raise ValueError("title must not be empty")


def _province_pixels(n: int, width: int, height: int) -> list[tuple[int, int]]:
    """One white pixel per province, spread evenly with a margin.

    Spacing is cosmetic -- adjacency comes from #neighbour, not from distance -- but keeping
    them apart stops two province pixels touching, which would be ambiguous to the editor.
    """
    margin = max(24, width // 8)
    span = width - 2 * margin
    if n > 1 and span // (n - 1) < 8:
        raise ValueError(f"image {width}px is too narrow to separate {n} provinces")
    y = height // 2
    if n == 1:
        return [(width // 2, y)]
    return [(margin + (span * i) // (n - 1), y) for i in range(n)]


def build_map(spec: ArenaSpec, image_name: str) -> str:
    """Return the .map file text. Pure — no I/O, so it is cheap to assert on."""
    n = len(spec.combatants)
    L: list[str] = []
    # #dom2title MUST be first (manual: "This must be the first command for every map").
    L.append(f'#dom2title "{spec.title}"')
    L.append(f"#imagefile {image_name}")
    L.append(f"#mapsize {spec.width} {spec.height}")
    L.append("#domversion 600")
    L.append(f'#description "Generated arena — {n} combatants. Composition test, not tactics."')
    # No fog: we want to read the whole board out of the statusdump.
    L.append("#mapnohide")
    # No cave plane. The manual says nodeepchoice should accompany nodeepcaves or the setup
    # screen still offers an underground that will not exist.
    L.append("#nodeepcaves")
    L.append("#nodeepchoice")
    L.append("")

    for i in range(1, n + 1):
        L.append(f"#terrain {i} {TERRAIN_PLAINS}")
    L.append("")

    # Fully connected: every combatant can reach every other, so nobody is stranded by
    # geography. Adjacency is what lets an attack happen at all.
    for a in range(1, n + 1):
        for b in range(a + 1, n + 1):
            L.append(f"#neighbour {a} {b}")
    L.append("")

    for idx, c in enumerate(spec.combatants, start=1):
        L.append(f"-- nation {c.nation} in province {idx}")
        L.append(f"#allowedplayer {c.nation}")
        L.append(f"#specstart {c.nation} {idx}")
        if c.ai_level is not None:
            L.append(f"#computerplayer {c.nation} {AI_LEVELS[c.ai_level]}")
        # #land clears the province of its random inhabitants before we place anything.
        L.append(f"#land {idx}")
        for cmd in c.commanders:
            L.append(f"#commander {_ref(cmd.unit)}")
            for sq in cmd.squads:
                L.append(f"#units {sq.count} {_ref(sq.unit)}")
        L.append("")
    return "\n".join(L).rstrip() + "\n"


def _ref(unit: str | int) -> str:
    """Units may be named or numbered; a name must be quoted, an id must not be."""
    return str(unit) if isinstance(unit, int) else f'"{unit}"'


def write_arena(spec: ArenaSpec, out_dir: Path, stem: str) -> tuple[Path, Path]:
    """Write <stem>.map and <stem>.tga into out_dir. Returns both paths."""
    # The manual is explicit: "Valid characters are a-z, A-Z, underscore and of course a dot for
    # the extension. Illegal file names might work for single player, but will not work in
    # multiplayer." Fail here rather than produce a map that breaks only when hosted.
    if not stem or not all(ch.isascii() and (ch.isalnum() or ch == "_") for ch in stem):
        raise ValueError(
            f"map name {stem!r} must be a-z A-Z 0-9 underscore only "
            "(manual: Legal File Names) — spaces and punctuation break multiplayer"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    pixels = {
        p: PROVINCE_WHITE
        for p in _province_pixels(len(spec.combatants), spec.width, spec.height)
    }
    tga_path = out_dir / f"{stem}.tga"
    map_path = out_dir / f"{stem}.map"
    write_tga(tga_path, spec.width, spec.height, pixels)
    map_path.write_text(build_map(spec, tga_path.name), encoding="utf-8")
    return map_path, tga_path
