"""Find candidate turns for national-combat training data in ALREADY-PLAYED games.

Plain English: `teacher_capture.capture()` can re-host any saved turn (it forces debug
output itself, regardless of how the original game was run) to get properly labelled
battle evidence for `combat_pairs.build()`. What it needs is a LIST of which saved turns
are worth re-hosting -- most turns have no battle at all, so scanning every kept turn of
every game for "did a battle here involve our nation AND another living nation" turns
hours of blind re-hosting into a short, targeted list.

WHY THIS SCANS FOR BATTLES, NOT OUR OWN ATTACK ORDERS: the diagnosed gap is that
AttackOdds has no national combat model, so the military lane's own `p_win is None` gate
drops every option to attack a nation-owned province BEFORE an order is ever written --
our own `.2h` files contain essentially zero attacks on national targets, precisely
because of the bug this data is meant to fix. Scanning our own orders for this would find
nothing. What the saved `.trn` files DO contain, regardless of who attacked whom, is the
native battle report: `formats.trn_battles.find_battles` decodes every fight from the turn
file directly, and `Battle.sides` names every nation that had units in it. A fight where a
rival nation attacked and took one of OUR provinces is exactly as informative for "what
does a fight against a national army look like" as a fight we started would be -- the
combat physics do not care who marched first.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Candidate:
    game_dir: str
    turn_dir: str
    turn: int
    nation_file: str
    province: int
    sides: dict[int, int]
    has_fort_relevance: bool | None


def scan_turn_dir(turn_dir: Path, hp_by_type: dict[int, int], nation_file: str,
                  nation_id: int) -> list[Candidate]:
    """Every battle in this saved turn's `.trn` where our nation fought another living
    (non-zero, non-us) nation. `has_fort_relevance` is None when the province's fort
    status is not present in this snapshot (province records are perception-shaped
    only in some captures)."""
    from dominions.formats import decode_2h as D
    from dominions.formats import trn_battles, trn_provinces

    trn_path = turn_dir / f"{nation_file}.trn"
    if not ((turn_dir / "ftherlnd").exists() and trn_path.exists()):
        return []
    try:
        data = trn_path.read_bytes()
        header = D.read_header(data)
        battles = trn_battles.find_battles(data, hp_by_type)
        provinces = {p.province_id: p for p in trn_provinces.read_provinces(data)}
    except (ValueError, OSError):
        return []
    out = []
    for battle in battles:
        sides = battle.sides
        if nation_id not in sides:
            continue
        rivals = {n for n in sides if n not in (0, nation_id)}
        if not rivals:
            continue
        province = provinces.get(battle.province)
        has_fort = getattr(province, "has_fort", None) if province is not None else None
        out.append(Candidate(
            game_dir="", turn_dir=str(turn_dir), turn=header.turn, nation_file=nation_file,
            province=battle.province, sides=sides, has_fort_relevance=has_fort,
        ))
    return out


def scan_game(game_dir: Path, hp_by_type: dict[int, int], nation_file: str = "mid_ulm",
              nation_id: int = 60) -> list[Candidate]:
    game_dir = Path(game_dir)
    out = []
    for kind in ("teacher_states", "review"):
        base = game_dir / kind
        if not base.exists():
            continue
        for turn_dir in sorted((p for p in base.iterdir() if p.is_dir() and p.name.startswith("turn_"))):
            for candidate in scan_turn_dir(turn_dir, hp_by_type, nation_file, nation_id):
                out.append(Candidate(**{**asdict(candidate), "game_dir": str(game_dir)}))
    return out


def scan_all(game_dirs: list[Path], gamedata_db: Path, nation_file: str = "mid_ulm",
            nation_id: int = 60) -> list[Candidate]:
    from dominions.formats import decode_2h as D

    hp_by_type = D.hp_by_type_from_db(Path(gamedata_db))
    out = []
    for g in game_dirs:
        out.extend(scan_game(g, hp_by_type, nation_file, nation_id))
    return out


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("game_dirs", nargs="+", type=Path)
    p.add_argument("--gamedata", required=True, type=Path)
    p.add_argument("--nation-file", default="mid_ulm")
    p.add_argument("--nation-id", type=int, default=60)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    candidates = scan_all(args.game_dirs, args.gamedata, args.nation_file, args.nation_id)
    payload = [asdict(c) for c in candidates]
    text = json.dumps(payload, indent=2)
    if args.out:
        args.out.write_text(text)
    print(json.dumps({"candidates_found": len(candidates),
                      "games_scanned": len(args.game_dirs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
