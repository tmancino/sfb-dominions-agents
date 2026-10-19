"""Deterministic offline compiler for researched combatant packages.

The compiler is a catalog and quote adapter. It does not authorize recruitment,
summoning, forging, or deployment, and it does not assume forge discounts.
"""

from __future__ import annotations

import copy
import sqlite3
from pathlib import Path

import yaml
from dominions.formats.equipment_slots import slots
from dominions.formats.generic_forge_quote import item_rule, quote

CONFIG = Path(__file__).resolve().parents[1] / "configs/combatant_packages.yaml"


_CATALOG_CACHE: dict[tuple, dict] = {}


def load_catalog(path=CONFIG):
    """The package catalog, re-parsed only when the file changes.

    Callers write into the package dicts they get back, so every call still gets
    its own copy -- copying costs 0.021 ms against 2.185 ms to parse the YAML,
    which was 4.5% of all harness worker stack samples (v12-round38).
    """
    resolved = Path(path)
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    packages = _CATALOG_CACHE.get(key)
    if packages is None:
        data = yaml.safe_load(resolved.read_text())
        if data.get("schema") != 1 or not isinstance(data.get("packages"), dict):
            raise ValueError("invalid combatant package catalog")
        _CATALOG_CACHE.clear()
        packages = _CATALOG_CACHE[key] = data["packages"]
    return copy.deepcopy(packages)


def _records(db, package):
    chassis_id = int(package["chassis"]["type_id"])
    with sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        unit = conn.execute("SELECT * FROM BaseU WHERE id=?", (str(chassis_id),)).fetchone()
        if unit is None:
            raise ValueError(f"unknown chassis type {chassis_id}")
        items = []
        for item_id in package.get("items", []):
            row = conn.execute(
                "SELECT id,name,type FROM BaseI WHERE id=?", (str(int(item_id)),)
            ).fetchone()
            if row is None:
                raise ValueError(f"unknown package item {item_id}")
            items.append(dict(row))
    return dict(unit), items


def compile_package(
    package_id,
    *,
    gamedata_db,
    research_levels=None,
    caster_paths=None,
    gem_stock=None,
    owned_items=None,
    nation=None,
    config_path=CONFIG,
    owned_chassis=False,
    summoner_paths=None,
):
    """Compile one package into ordered actions, quotes, blockers and totals."""
    catalog = load_catalog(config_path)
    if package_id not in catalog:
        raise KeyError(package_id)
    package = catalog[package_id]
    unit, item_rows = _records(gamedata_db, package)
    owned = {int(k): int(v) for k, v in (owned_items or {}).items()}
    occupied = {}
    actions = [
        {
            "kind": package["chassis"].get("acquisition", "acquire"),
            "type_id": int(unit["id"]),
            "name": unit.get("name"),
            "role": package["chassis"].get("role"),
            "status": "required",
        }
    ]
    quotes, blockers = [], []
    total_gems = {}
    forge_turns = 0
    summon_turns = 0
    if owned_chassis:
        actions.clear()
    elif package["chassis"].get("acquisition") == "summon":
        with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            spell = conn.execute(
                "SELECT * FROM spells WHERE id=?", (str(package["chassis"]["spell_id"]),)
            ).fetchone()
        if spell is None or int(spell["damage"]) != int(unit["id"]):
            raise ValueError("summon does not produce package chassis")
        school, level = int(spell["school"]), int(spell["researchlevel"])
        if (research_levels or {}).get(school, -1) < level:
            blockers.append(f"summon requires school {school} level {level}")
        for slot in (1, 2):
            required = int(spell[f"pathlevel{slot}"])
            if required > 0:
                path = "FAWESDNGBH"[int(spell[f"path{slot}"])]
                if (summoner_paths or {}).get(path, 0) < required:
                    blockers.append(f"summoner requires {path}{required}")
        path = ("fire", "air", "water", "earth", "astral", "death", "nature", "glamour", "blood")[
            int(spell["path1"])
        ]
        total_gems[path] = int(spell["gemcost"])
        summon_turns = 1
        actions[0].update(spell_id=int(spell["id"]), costs_by_path={path: total_gems[path]})
    for item in item_rows:
        iid = int(item["id"])
        if owned.get(iid, 0):
            owned[iid] -= 1
            action = {"kind": "equip", "item_id": iid, "name": item["name"], "source": "owned"}
            try:
                available = slots(gamedata_db, iid, int(unit["id"]), occupied)
            except ValueError as error:
                available = []
                blockers.append(f"{item['name']}: {error}")
            if available:
                action["slot"] = available[0]
                occupied[available[0]] = iid
            else:
                blockers.append(f"{item['name']}: no verified slot on chassis")
            actions.append(action)
            continue
        rule = item_rule(gamedata_db, iid, nation=nation)
        payment = quote(
            rule,
            research_levels=research_levels or {},
            caster_paths=caster_paths or {},
            gem_stock=gem_stock or {},
        )
        quotes.append(payment)
        forge_turns += 1
        if not payment["eligible"]:
            blockers.extend(f"{item['name']}: {reason}" for reason in payment["blockers"])
            continue
        for path, amount in payment["costs_by_path"].items():
            total_gems[path] = total_gems.get(path, 0) + amount
        actions.append(
            {
                "kind": "forge",
                "item_id": iid,
                "name": item["name"],
                "costs_by_path": payment["costs_by_path"],
                "mage_turns": 1,
            }
        )
        try:
            available = slots(gamedata_db, iid, int(unit["id"]), occupied)
        except ValueError as error:
            available = []
            blockers.append(f"{item['name']}: {error}")
        if available:
            occupied[available[0]] = iid
            actions.append(
                {
                    "kind": "equip",
                    "item_id": iid,
                    "name": item["name"],
                    "slot": available[0],
                    "source": "new_forge",
                }
            )
        else:
            blockers.append(f"{item['name']}: no verified slot on chassis")
    for path, amount in total_gems.items():
        if amount > (gem_stock or {}).get(path, 0):
            blockers.append(f"package requires {amount} {path} gems across all items")
    actions.extend({"kind": "script", "spell": spell} for spell in package.get("scripts", []))
    actions.append({"kind": "deploy", "role": package["chassis"].get("role")})
    return {
        "package_id": package_id,
        "chassis": {"type_id": int(unit["id"]), "name": unit.get("name")},
        "actions": actions,
        "quotes": quotes,
        "costs_by_path": total_gems,
        "mage_turns": forge_turns + summon_turns,
        "forge_turns": forge_turns,
        "summon_turns": summon_turns,
        "blockers": sorted(set(blockers)),
        "eligible": not blockers,
        "basis": "public BaseU/BaseI plus generic forge quote; no discount assumed",
    }
