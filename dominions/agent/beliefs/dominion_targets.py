"""User-ordered dominion priorities, not predictions of candle production."""

import math
from pathlib import Path

from omegaconf import OmegaConf

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "dominion_priorities.yaml"


def load_weights(path=CONFIG):
    weights = {
        key: float(value) for key, value in OmegaConf.to_container(OmegaConf.load(path)).items()
    }
    validate_weights(weights)
    return weights


def validate_weights(w):
    if not all(math.isfinite(v) and v >= 0 for v in w.values()):
        raise ValueError("dominion weights must be finite and nonnegative")
    if not (
        w["capital"] > w["owned"] + w["fort_bonus"] + w["lab_bonus"]
        and w["owned"]
        > w["declared_enemy"]
        > w["neutral_or_independent"]
        > w["future_conquest"]
        > w["unknown_owner"]
    ):
        raise ValueError(
            "dominion weights must preserve capital-first defensive and outward priorities"
        )


def rank_targets(obs, *, enemies=(), planned=(), weights=None):
    weights = load_weights() if weights is None else dict(weights)
    validate_weights(weights)
    capital = (obs.nation_state or {}).get("capital_id")
    own = {p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id}
    adjacent = {
        n for p in obs.provinces if p["province_id"] in own for n in p.get("neighbours", [])
    }
    rows = []
    for p in obs.provinces:
        pid, owner = p["province_id"], p.get("owner")
        if pid in own:
            category, weight = (
                ("capital", weights["capital"]) if pid == capital else ("owned", weights["owned"])
            )
            if pid != capital:
                weight += weights["fort_bonus"] * bool(p.get("has_fort")) + weights[
                    "lab_bonus"
                ] * bool(p.get("has_lab"))
        elif pid in adjacent:
            if owner in enemies:
                category, weight = "declared_enemy", weights["declared_enemy"]
            elif pid in planned:
                category, weight = "future_conquest", weights["future_conquest"]
            elif owner is not None:
                category, weight = "neutral_or_independent", weights["neutral_or_independent"]
            else:
                category, weight = "unknown_owner", weights["unknown_owner"]
        else:
            continue
        rows.append(
            {
                "province": pid,
                "category": category,
                "weight": weight,
                "local_dominion": None,
                "target_met": None,
                "basis": "user priority; local dominion sensor unavailable; not expected candle gain",
            }
        )
    return sorted(rows, key=lambda r: (-r["weight"], r["province"]))
