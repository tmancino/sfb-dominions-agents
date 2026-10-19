"""Shared, bounded value for capturing an observed enemy fort.

The production and denial streams are explicit heuristics.  They are kept out
of ordinary province income/site value, and full capture credit requires a
known capture horizon.  A refused or unknown siege therefore cannot claim the
same fort value again every turn.
"""

from __future__ import annotations

import math
import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from omegaconf import OmegaConf

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "fort_conquest_value.yaml"


def infer_capital_name(
    province: dict, gamedata_db, *, era=None, known_nation_ids=None
) -> dict | None:
    """Return labelled capital evidence from an exact observed name match.

    This is a bounded heuristic for revealed enemy capitals.  Duplicate nation
    names are rejected unless the game era disambiguates them.
    """
    owner = province.get("owner")
    if owner in (None, 0) or not gamedata_db:
        return None
    names = {province.get("name"), province.get("original_name")}
    names = {re.sub(r"\s+", " ", str(n).strip()).casefold() for n in names if n}
    if not names:
        return None
    try:
        with closing(
            sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            rows = db.execute("SELECT id,name,era FROM nations").fetchall()
    except (OSError, sqlite3.Error):
        return None
    if era is not None:
        rows = [r for r in rows if str(r[2]) == str(era)]
    if known_nation_ids is not None:
        known = {int(n) for n in known_nation_ids if str(n).lstrip("-").isdigit()}
        rows = [r for r in rows if int(r[0]) in known]
    matches = {
        (int(r[0]), str(r[1]))
        for r in rows
        if re.sub(r"\s+", " ", str(r[1]).strip()).casefold() in names
    }
    if len(matches) != 1:
        return None
    nation_id, nation_name = next(iter(matches))
    return {
        "is_capital": True,
        "capital_of": nation_id,
        "capital_name": nation_name,
        "provenance": "exact province name match to gamedata nations.name"
        + ("; era-filtered" if era is not None else ""),
    }


@lru_cache(maxsize=1)
def settings() -> dict:
    return OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)


def evaluate(
    province: dict,
    *,
    nation_id: int,
    status: str = "planned",
    horizon: int | float | None = None,
    already_credited: bool = False,
    capital_verified: bool | None = None,
    enemy_controller_verified: bool = False,
    productive_horizon: int | float | None = None,
) -> dict:
    """Return transparent incremental fort-conquest value.

    ``planned`` is a bounded initiation credit.  ``captured``/``projected``
    receive the full asset plus configured production/denial streams only when
    a finite nonnegative horizon is supplied.  ``already_credited`` suppresses
    duplicate storm/field/commander credit.
    """
    cfg = settings()
    owner = province.get("owner")
    if (
        province.get("has_fort") is not True
        or owner in (None, 0)
        or (owner == nation_id and not enemy_controller_verified)
        or already_credited
    ):
        return {
            "value_gold": 0.0,
            "full_value_gold": 0.0,
            "known_horizon": False,
            "eligible": False,
            "basis": "no enemy fort or credit already consumed",
        }
    known = (
        isinstance(horizon, (int, float))
        and not isinstance(horizon, bool)
        and math.isfinite(float(horizon))
        and float(horizon) >= 0
    )
    explicit_capital = (
        province.get("is_capital") is True
        or province.get("capital_of") == owner
        or (province.get("capital_inference") or {}).get("is_capital") is True
    )
    # Explicit capital provenance on the province record wins.  A caller's
    # ``False`` only means it lacks an additional capital signal; it must not
    # erase a revealed opponent-capital marker.
    capital = explicit_capital or capital_verified is True
    base = float(cfg["base_fort_gold"])
    premium = base * float(cfg["capital_premium_fraction"]) if capital else 0.0
    stream = float(cfg["own_production_gold_per_turn"]) + float(cfg["enemy_denial_gold_per_turn"])
    if status in {"refused", "unknown"} or not known:
        value = (base + premium) * float(cfg["planning_fraction"]) if status == "planned" else 0.0
        basis = (
            "bounded initiation prior; capture horizon unknown"
            if value
            else "capture horizon unknown or assault refused"
        )
        return {
            "value_gold": value,
            "full_value_gold": 0.0,
            "known_horizon": False,
            "eligible": True,
            "capital_verified": capital,
            "status": status,
            "horizon": None,
            "basis": basis,
            "capital_basis": (province.get("capital_inference") or {}).get("provenance")
            if capital
            else None,
        }
    delay_turns = float(horizon)
    productive = (
        cfg["productive_horizon_turns"] if productive_horizon is None else productive_horizon
    )
    if (
        not isinstance(productive, (int, float))
        or isinstance(productive, bool)
        or not math.isfinite(float(productive))
        or float(productive) < 0
    ):
        raise ValueError("productive_horizon must be finite and nonnegative")
    full = ((base + premium) + stream * float(productive)) * (float(cfg["discount"]) ** delay_turns)
    return {
        "value_gold": full,
        "full_value_gold": full,
        "known_horizon": True,
        "eligible": True,
        "capital_verified": capital,
        "status": status,
        "horizon": delay_turns,
        "productive_horizon": float(productive),
        "basis": "configured fort asset plus bounded production/denial window discounted by capture delay",
        "base_fort_gold": base + premium,
        "stream_gold_per_turn": stream,
        "capital_basis": (province.get("capital_inference") or {}).get("provenance")
        if capital
        else None,
    }


def incremental_over_existing_fort(
    province: dict,
    *,
    nation_id: int,
    status: str,
    horizon=None,
    already_credited: bool = False,
    capital_verified: bool | None = None,
    existing_credit: float | None = None,
    enemy_controller_verified: bool = False,
    productive_horizon=None,
) -> dict:
    """Value to add after the province row already contains its fort asset."""
    row = evaluate(
        province,
        nation_id=nation_id,
        status=status,
        horizon=horizon,
        already_credited=already_credited,
        capital_verified=capital_verified,
        enemy_controller_verified=enemy_controller_verified,
        productive_horizon=productive_horizon,
    )
    base = float(settings()["base_fort_gold"])
    if row.get("capital_verified"):
        base *= 1.0 + float(settings()["capital_premium_fraction"])
    credit = base if existing_credit is None else float(existing_credit)
    if credit < 0 or not math.isfinite(credit):
        raise ValueError("existing_credit must be finite and nonnegative")
    row["existing_credit_gold"] = credit
    row["incremental_gold"] = max(
        0.0, float(row["value_gold"]) - (credit if row.get("known_horizon") else 0.0)
    )
    return row
