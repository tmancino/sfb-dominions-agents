"""Fair-information PD estimates from visible scouting prose, not resolver values."""

import math
from pathlib import Path

from omegaconf import OmegaConf

CONFIG = Path(__file__).resolve().parents[2] / "configs/province_defense_reports.yaml"


def estimate(description, *, prior=None, observed_turn=None, current_turn=None):
    config = OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)
    text = " ".join((description or "").lower().replace("defense", "defence").split())
    matches = [b for b in config["bands"] if b["phrase"] in text]
    result = dict(
        description=description,
        expected=None,
        lower=None,
        upper=None,
        distribution=None,
        observed_turn=observed_turn,
        age_turns=None,
        bounds_verified_dom6=config["bounds_verified_dom6"],
        source=config["source"],
        scope="reported PD; subsequent purchases and generated bonuses not covered",
    )
    if current_turn is not None and observed_turn is not None:
        if observed_turn > current_turn:
            return {**result, "basis": "invalid future observation"}
        result["age_turns"] = current_turn - observed_turn
    if len(matches) != 1:
        return {**result, "basis": "unrecognized or ambiguous PD description; no zero inferred"}
    low, high = matches[0]["lower"], matches[0]["upper"]
    weights = {}
    seen = set()
    for key, value in (prior or {}).items():
        if not (type(key) is int or (isinstance(key, str) and key.isdecimal())):
            raise ValueError("PD prior levels must be nonnegative integers")
        level, weight = int(key), float(value)
        if level < 0 or level in seen:
            raise ValueError("PD prior levels must be unique nonnegative integers")
        seen.add(level)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("PD prior weights must be finite and nonnegative")
        if low <= level <= high and weight > 0:
            weights[level] = weight
    if weights:
        # Scale before summing so finite large sample weights cannot overflow.
        scale = max(weights.values())
        weights = {k: v / scale for k, v in weights.items()}
        total = sum(weights.values())
        distribution = {k: v / total for k, v in weights.items()}
        expected = sum(k * v for k, v in distribution.items())
        basis = "empirical prior conditioned on description band"
    else:
        expected = (low + high) / 2
        distribution = {level: 1 / (high - low + 1) for level in range(low, high + 1)}
        basis = "uniform within provisional description band; no matching empirical observations"
    return {**result, "expected": expected, "lower": low, "upper": high,
            "distribution": distribution, "basis": basis}


def observe(obs, prior=None):
    rows = []
    for province in obs.provinces:
        row = estimate(
            province.get("defense_description"),
            prior=prior,
            observed_turn=province.get("defense_report_turn"),
            current_turn=obs.turn,
        )
        row["province"] = province["province_id"]
        if province.get("owner") == obs.nation_id and province.get("defense") is not None:
            value = province["defense"]
            row.update(
                expected=value,
                lower=value,
                upper=value,
                distribution={value: 1.0},
                basis="own decoded PD",
                observed_turn=obs.turn,
                age_turns=0,
                bounds_verified_dom6=True,
            )
        rows.append(row)
    return rows
