"""The `.map` file as a source of truth the turn file does not carry: terrain.

Terrain is not a decodable field in the `.trn` or `ftherlnd` (documents/province-orders.md,
2026-09-05), but a map may DECLARE it (`#terrain <province> <mask>`, Map Making Manual p.4),
and the turn file names its map (an obfuscated `<stem>.map` string in the header). So: the
factory declares a terrain for every province it lays out, and perception reads it back
from the named map. A map with no `#terrain` lines leaves terrain unknown, never guessed.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

#: Map Making Manual p.4 (the common masks).
TERRAIN_BITS = {
    "small": 1, "large": 2, "sea": 4, "freshwater": 8, "highlands": 16, "swamp": 32, "waste": 64,
    "forest": 128, "farm": 256, "nostart": 512, "manysites": 1024, "deep": 2048, "cave": 4096,
    "mountains": 8388608, "warmer": 16777216, "colder": 33554432,
}
_NAMED = ("sea", "swamp", "waste", "forest", "farm", "highlands", "mountains", "cave")


def terrain_name(mask: int) -> str:
    """The word the client shows for a mask: the first named kind present, else plains."""
    for kind in _NAMED:
        if mask & TERRAIN_BITS[kind]:
            return kind
    return "plains"


def read_terrain(map_path: Path) -> dict[int, int]:
    """{province: mask} for every `#terrain` line; empty when the map declares none."""
    out: dict[int, int] = {}
    for line in Path(map_path).read_text(errors="replace").splitlines():
        m = re.match(r"\s*#terrain\s+(\d+)\s+(\d+)", line)
        if m:
            out[int(m.group(1))] = int(m.group(2))
    return out


def map_name_in(trn: bytes) -> str | None:
    """The `<stem>.map` the turn file names in its header (the first obfuscated `.map` string
    in the header that is neither the engine's `nexus.map` placeholder nor the cavern plane's)."""
    head = bytes(b ^ 0x4F for b in trn[:600])
    names = [m.group().decode() for m in re.finditer(rb"[A-Za-z0-9_.\-]{3,}\.map", head)]
    # the engine's `nexus.map` placeholder and the cavern plane's `__under_<game>.map` are named
    # too; the surface map is the first other name
    for n in names:
        if n != "nexus.map" and not n.startswith("__under_"):
            return n
    return None


def find_map(name: str, game_dir: Path | None = None) -> Path | None:
    """Where the named map lives: beside the game, or in the engine's maps directory (the
    one-folder-per-map layout the factory stages into), or flat in it."""
    stem = Path(name).stem
    roots = [Path(game_dir)] if game_dir else []
    maps = Path(os.environ.get("DOM6_LOCALMAPS") or (Path.home() / ".dominions6" / "maps"))
    roots += [maps / stem, maps]
    for root in roots:
        p = root / name
        if p.exists():
            return p
    return None


def terrain_for(trn: bytes, game_dir: Path | None = None) -> dict[int, int]:
    """The declared terrain of the map this turn file names, or {} when unknown."""
    name = map_name_in(trn)
    if not name:
        return {}
    path = find_map(name, game_dir)
    return read_terrain(path) if path else {}


def assets(map_path: Path) -> list[Path]:
    """Resolve a map's artwork, including the conventional winter companion.

    Return only local companions. Missing declared assets are an invalid map,
    never a silent fallback to a blank review image.
    """
    import shlex
    map_path = Path(map_path)
    root = map_path.parent.resolve()
    paths = [map_path]
    images = []
    for line in map_path.read_text(errors="replace").splitlines():
        if not re.match(r"\s*#(?:winterimagefile|imagefile)\s", line):
            continue
        words = shlex.split(line, comments=False)
        if len(words) < 2:
            raise ValueError(f"invalid image directive in {map_path}")
        path = (root / words[1]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"map image missing or outside its directory: {words[1]}")
        images.append(path)
    if not images:
        raise ValueError(f"{map_path} has no #imagefile")
    for path in images:
        paths.append(path)
        winter = path.with_name(path.stem + "_winter" + path.suffix)
        if winter.exists():
            paths.append(winter)
    return list(dict.fromkeys(paths))


def stage_assets(map_path: Path, destination: Path) -> list[Path]:
    """Copy complete assets, reusing identical installed files without writing."""
    import shutil
    source = Path(map_path)
    out = []
    for path in assets(source):
        target = Path(destination) / path.resolve().relative_to(source.parent.resolve())
        if target.resolve() != path.resolve():
            # Compare contents, not timestamps: independent campaign maps may
            # share a name and size. Avoid needless writes to shared assets.
            identical = (target.is_file() and target.stat().st_size == path.stat().st_size
                         and target.read_bytes() == path.read_bytes())
            if not identical:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        out.append(target)
    return out


def read_borders(map_path: Path) -> dict[int, dict[int, int]]:
    """Public special borders, symmetric like #neighbour (Map Making Manual)."""
    borders = {}
    for line in Path(map_path).read_text(errors="replace").splitlines():
        match = re.match(r"\s*#neighbourspec\s+(\d+)\s+(\d+)\s+(\d+)", line)
        if match:
            a, b, kind = map(int, match.groups())
            borders.setdefault(a, {})[b] = kind
            borders.setdefault(b, {})[a] = kind
    return borders


def read_neighbours(map_path: Path) -> dict[int, set[int]]:
    """Ordinary public links; special borders alone do not establish adjacency."""
    links = {}
    for line in Path(map_path).read_text(errors='replace').splitlines():
        match = re.match(r'^\s*#neighbour\s+(\d+)\s+(\d+)(?:\s|$)', line)
        if match:
            a, b = map(int, match.groups())
            if a > 0 and b > 0 and a != b:
                links.setdefault(a, set()).add(b)
                links.setdefault(b, set()).add(a)
    return links


def read_size(map_path: Path) -> tuple[int, int] | None:
    """Declared map pixel dimensions, when a valid ``#mapsize`` is present."""
    matches = []
    for line in Path(map_path).read_text(errors='replace').splitlines():
        match = re.match(r'^\s*#mapsize\s+(\d+)\s+(\d+)(?:\s|$)', line)
        if match:
            matches.append(tuple(map(int, match.groups())))
    if len(matches) != 1 or any(value <= 0 for value in matches[0]):
        return None
    return matches[0]
