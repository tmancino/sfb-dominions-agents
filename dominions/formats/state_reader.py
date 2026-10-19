#!/usr/bin/env python3
"""Read a Dominions 6 game's state into a structured dict, for RL / analysis.

Two kinds of source, deliberately kept separate:

- **The engine's own dumps** (`statusdump.txt`, `scores.html`, `stats.txt`), written when a turn
  is hosted with `--statusdump --scoredump --statfile`. These are GOD-VIEW: every nation's
  provinces, income, army size, and so on. Correct and cheap, but not a fair observation -- use
  them for reward shaping and debugging, not as the agent's input.

- **The per-nation turn file** (`mid_<nation>.trn`), which is FOG-LIMITED to what that nation can
  see. This is the honest observation for an RL agent playing that nation. Unit-level detail is
  read with `decode_2h.unit_records` (the same reader that decoded the `.2h` unit array,
  including its wounded and buffed units).

Nothing here parses undocumented binary beyond `find_units`; the structured fields come from the
engine's own text/HTML output, so they are reliable.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

from dominions.formats import decode_2h

#: Columns the scoredump emits, in order, one HTML section each.
SCORE_SECTIONS = (
    "Provinces", "Forts", "Income", "Gem Income", "Research",
    "Dominion", "Army Size", "Victory Points",
)


def read_statusdump(path: Path) -> dict:
    """Parse `statusdump.txt` into {turn, era, nations: [{id, name, era_tag, fields}]}.

    A Nation row is: `Nation <id> <id2> <f3> <f4> <f5> <tag> <Name> <Title>`. Field 3 is player
    kind (1 human / 2 AI), and the remaining small ints are control/setup flags whose exact
    meaning is only partly pinned (see documents), so they are returned raw rather than guessed.
    """
    turn = era = None
    nations = []
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith("turn "):
            m = re.match(r"turn (\d+), era (\d+)", line)
            if m:
                turn, era = int(m.group(1)), int(m.group(2))
        elif line.startswith("Nation\t"):
            p = line.split("\t")
            if len(p) >= 8:
                nations.append({
                    "id": int(p[1]),
                    "player_kind": int(p[3]),          # 1 = human, 2 = AI
                    "fields": [int(x) for x in p[2:6] if x.lstrip("-").isdigit()],
                    "tag": p[6],
                    "name": p[7],
                })
    return {"turn": turn, "era": era, "nations": nations}


def read_scores(path: Path) -> dict:
    """Parse `scores.html` into {section: {nation_name: value}} for every scored dimension."""
    raw = Path(path).read_text(errors="replace")
    out: dict[str, dict[str, int]] = {}

    def cell_text(value):
        return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())

    sections = re.findall(r"<h4[^>]*>(.*?)</h4>(.*?)(?=<h4|</body>|$)", raw,
                          flags=re.IGNORECASE | re.DOTALL)
    for heading, body in sections:
        metric = cell_text(heading)
        if metric not in SCORE_SECTIONS:
            continue
        nations = {}
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>", body, flags=re.IGNORECASE | re.DOTALL):
            cells = [cell_text(v) for v in re.findall(r"<td[^>]*>(.*?)</td>", row,
                                                    flags=re.IGNORECASE | re.DOTALL)]
            if len(cells) == 2 and cells[1].isdigit():
                nations[cells[0]] = int(cells[1])
        out[metric] = nations
    return out


def _hp_by_type(gamedata_db: Path) -> dict[int, int]:
    """The same table `decode_2h.hp_by_type_from_db` caches -- and the SAME object, so the
    unit-parse cache (keyed on the dict's identity) hits across perception and the env."""
    from dominions.formats import decode_2h
    return decode_2h.hp_by_type_from_db(gamedata_db)


def read_trn_units(trn_path: Path, gamedata_db: Path) -> list[dict]:
    """Units visible in a nation's `.trn` (fog-limited), one dict per unit.

    Uses `unit_records`, not `find_units`. `find_units` is the strict anchor: it matches
    only a unit whose stored hit points equal the base value in the game data, which is
    what makes it trustworthy for locating the array and useless for reading it -- every
    wounded and every buffed unit fails that equality. An observation that quietly omits
    the wounded is worse than no observation, because a mid-game turn is exactly when
    units are wounded and exactly when the agent needs to see them.
    """
    data = Path(trn_path).read_bytes()
    return [
        {
            "offset": record.offset,
            "type_id": record.type_id,
            "instance_id": record.instance_id,
            "current_hp": record.current_hp,
            "province": record.province,
            "full_hp": record.full_hp,
            "squad_id": record.squad_id,
        }
        for record in decode_2h.unit_records(data, _hp_by_type(gamedata_db))
    ]


def read_state(game_dir: Path, gamedata_db: Path, nation_file: str = "mid_ulm") -> dict:
    """Combine every available source for one game directory into one state dict.

    Missing sources (e.g. no scores.html before the first host) are simply absent from the
    result rather than raising -- a caller checks for the keys it needs.
    """
    game_dir = Path(game_dir)
    state: dict = {"game_dir": str(game_dir)}
    sd = game_dir / "statusdump.txt"
    if sd.exists():
        state["status"] = read_statusdump(sd)
    sc = game_dir / "scores.html"
    if sc.exists():
        state["scores"] = read_scores(sc)
    trn = game_dir / f"{nation_file}.trn"
    if trn.exists():
        state["observation"] = {
            "nation_file": nation_file,
            "header": decode_2h.read_header(trn.read_bytes()).__dict__,
            "units": read_trn_units(trn, gamedata_db),
        }
    return state


if __name__ == "__main__":
    import json
    import sys
    gd = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parents[1] / "gamedata" / "gamedata.sqlite3"
    st = read_state(Path(sys.argv[1]), gd)
    # unit list can be long; summarise it in the CLI view
    if "observation" in st:
        u = st["observation"]["units"]
        st["observation"]["units"] = f"<{len(u)} units>"
    print(json.dumps(st, indent=2, default=str))
