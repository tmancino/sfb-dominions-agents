#!/usr/bin/env python3
"""Predict a nation's pretender price table from data, and diff it against
what the client's screens said -- the road to every era and nation.

Plain-English intent: a chassis's price is a property of the PAIR (nation,
chassis). The nation's part is in the game's own data dump: nation attribute
314 ("cheap god 20") and 315 ("cheap god 40") list the chassis ids a nation
gets 20 or 40 points off (MA Ulm: 550, 1230, 1340 -- the Master Alchemist,
Titan of the Forge and Tiwaz of War, exactly the three the screen showed 20
below a generic table). The base price is engine-computed and exists only as a
community member's hand-typed table (`pretender_costs/community/`). This module
combines the two into a PREDICTED table per (era, nation), and diffs it against
a capture (`client/capture_pretender_costs.py`). Checked 2026-09-02: MA Ulm 13
of 14 sampled prices (Draugadrott absent from the table), MA Marignon 62 of 62
offered forms, 0 disagreements.

A predicted table is a plan and a check, NEVER the validator's input:
`arena.pretender.nation_rules` refuses a document marked `predicted`.

Scale-range shifts per nation are attributes 640..645 in the designer's icon
order (order, productivity, heat, growth, luck, magic); 640 (Marignon Order +1),
641 (Ulm Productivity +1) and 645 (Ulm Magic -1) are verified against the
screen, the other three are inferred from that order and flagged as such.

CLI:  python3 -m dominions.arena.pretender_costs_predict predict --nation mid_ulm [--out DIR]
      python3 -m dominions.arena.pretender_costs_predict predict --all --out DIR
      python3 -m dominions.arena.pretender_costs_predict diff --nation mid_ulm --captured arena/pretender_costs/era2_mid_ulm.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dominions.arena import game_factory as gf
from dominions.arena import pretender as pr

COMMUNITY = Path(__file__).with_name("pretender_costs") / "community" / "base_costs_and_pools.json"
CHEAP_GOD = {"314": 20, "315": 40}                 #: nation attribute -> discount (gamedata: #cheapgod20 / #cheapgod40)
SCALE_ATTR = {"640": "order", "641": "productivity", "642": "heat", "643": "growth", "644": "luck",
              "645": "magic"}
SCALE_ATTR_VERIFIED = {"640", "641", "645"}


@dataclass
class Prediction:
    era: int
    nation: str
    nation_id: int
    chassis: list[dict] = field(default_factory=list)      #: {chassis, id, base, discount, form_cost, dominion_group}
    unpriced: list[dict] = field(default_factory=list)     #: pool members the community table does not price
    scale_shift: dict[str, int] = field(default_factory=dict)
    scale_shift_inferred: list[str] = field(default_factory=list)

    def to_doc(self) -> dict:
        return {"era": self.era, "nation": self.nation, "predicted": True,
                "source": "gamedata attributes 314/315 + community base costs (see pretender_costs/community)",
                "chassis": self.chassis, "unpriced": self.unpriced,
                "scale_shift": self.scale_shift, "scale_shift_inferred": self.scale_shift_inferred}


def _nations(con: sqlite3.Connection) -> dict[str, tuple[int, int]]:
    return {r[1]: (int(r[0]), int(r[2])) for r in con.execute("SELECT id, file_name_base, era FROM nations")}


def predict(nation: str, gamedata_db: Path | None = None, community: Path = COMMUNITY) -> Prediction:
    db = Path(gamedata_db) if gamedata_db else gf._gamedata_db()
    com = json.loads(Path(community).read_text())
    con = sqlite3.connect(str(db))
    try:
        nations = _nations(con)
        if nation not in nations:
            raise pr.InvalidPretenderSpec(f"{nation!r} is not a nation key in gamedata (file_name_base)")
        nid, era = nations[nation]
        discounts: dict[int, int] = {}
        shift: dict[str, int] = {}
        for attr, raw in con.execute("SELECT attribute, raw_value FROM attributes_by_nation WHERE nation_number = ?",
                                     (str(nid),)):
            if attr in CHEAP_GOD:
                discounts[int(raw)] = CHEAP_GOD[attr]
            elif attr in SCALE_ATTR:
                shift[SCALE_ATTR[attr]] = int(raw)
        names = {int(r[0]): (r[1], int(r[2] or 0)) for r in con.execute(
            "SELECT id, name, startdom FROM BaseU WHERE startdom<>'' AND startdom<>'0'")}
    finally:
        con.close()
    p = Prediction(era=era, nation=nation, nation_id=nid, scale_shift=shift,
                   scale_shift_inferred=[a for a, ax in SCALE_ATTR.items() if ax in shift and a not in SCALE_ATTR_VERIFIED])
    for mid in com["pools"].get(str(nid), []):
        name, dom = names.get(int(mid), (None, None))
        base = com["base_costs"].get(str(mid), {}).get("pointcost")
        entry = {"chassis": name, "id": int(mid), "dominion_group": dom, "discount": discounts.get(int(mid), 0)}
        if name is None or base is None:
            p.unpriced.append(entry)
            continue
        p.chassis.append({**entry, "base": base, "form_cost": base - entry["discount"]})
    p.chassis.sort(key=lambda c: (-(c["dominion_group"] or 0), c["form_cost"], c["chassis"]))
    return p


@dataclass
class Diff:
    agree: list[str]
    disagree: list[tuple[str, list[int], list[int]]]    #: (chassis, screen prices, predicted prices)
    only_screen: list[str]
    only_predicted: list[str]
    scale_shift_screen: dict[str, tuple[int, int]]
    scale_shift_predicted: dict[str, int]

    def summary(self) -> str:
        lines = [f"agree {len(self.agree)}, disagree {len(self.disagree)}, only on screen {len(self.only_screen)}, "
                 f"only predicted {len(self.only_predicted)}"]
        lines += [f"  DISAGREE {n}: screen {s} predicted {p}" for n, s, p in self.disagree]
        lines += [f"  only on screen: {n}" for n in self.only_screen]
        lines += [f"  only predicted: {n}" for n in self.only_predicted]
        lines.append(f"  scale ranges on screen (plain form): {self.scale_shift_screen}; predicted shifts: "
                     f"{self.scale_shift_predicted}")
        return "\n".join(lines)


def diff(pred: Prediction, captured: dict) -> Diff:
    """Compare by NAME and price set: a name the grid shows at several prices
    (the four Dragons, one discounted) is one entry with several prices."""
    screen: dict[str, set[int]] = {}
    for c in captured["chassis"]:
        screen.setdefault(c["chassis"], set()).add(int(c["form_cost"]))
    predicted: dict[str, set[int]] = {}
    for c in pred.chassis:
        predicted.setdefault(c["chassis"], set()).add(int(c["form_cost"]))
    agree, disagree, only_s, only_p = [], [], [], []
    for name in sorted(set(screen) | set(predicted)):
        s, p = screen.get(name), predicted.get(name)
        if s and p:
            (agree if s == p else disagree).append(name if s == p else (name, sorted(s), sorted(p)))
        elif s:
            only_s.append(name)
        else:
            only_p.append(name)
    rules = captured.get("rules", {}).get("scales", {})
    ranges = {a: (-len(v["unfavourable_click_costs"]), len(v["favourable_click_costs"])) for a, v in rules.items()}
    return Diff(agree, disagree, only_s, only_p, ranges, pred.scale_shift)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Predict pretender price tables from data; diff against captures.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("predict")
    a.add_argument("--nation")
    a.add_argument("--all", action="store_true")
    a.add_argument("--out", type=Path, default=None)
    a.add_argument("--gamedata", type=Path, default=None)
    d = sub.add_parser("diff")
    d.add_argument("--nation", required=True)
    d.add_argument("--captured", type=Path, required=True)
    d.add_argument("--gamedata", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "diff":
        pred = predict(args.nation, args.gamedata)
        print(diff(pred, json.loads(args.captured.read_text())).summary())
        return 0
    if args.all:
        con = sqlite3.connect(str(args.gamedata or gf._gamedata_db()))
        keys = sorted(_nations(con), key=lambda k: (_nations(con)[k][1], k))
        con.close()
    elif args.nation:
        keys = [args.nation]
    else:
        ap.error("predict needs --nation or --all")
    total_unpriced = 0
    for key in keys:
        p = predict(key, args.gamedata)
        total_unpriced += len(p.unpriced)
        print(f"era{p.era} {key:26s} {len(p.chassis):3d} priced, {len(p.unpriced):2d} unpriced, "
              f"{sum(1 for c in p.chassis if c['discount'])} discounted, shifts {p.scale_shift}")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"predicted_era{p.era}_{key}.json").write_text(json.dumps(p.to_doc(), indent=1))
    if len(keys) > 1:
        print(f"{len(keys)} nations; {total_unpriced} pool entries the community table does not price",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
