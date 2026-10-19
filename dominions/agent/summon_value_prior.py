"""Spell-level gross utility prior, separate from actual investment costs."""

import math
from pathlib import Path

from omegaconf import OmegaConf


def estimate(spell, *, quantity=1):
    config = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/summon_value_prior.yaml")
    cost, level = float(spell["gemcost"]), int(spell["researchlevel"])
    if (
        not math.isfinite(cost)
        or cost < 0
        or not 0 <= level <= 9
        or type(quantity) is not int
        or quantity <= 0
    ):
        raise ValueError("valid summon cost, research and batch quantity required")
    batch = cost * float(config.gold_per_gem) * (1 + level * float(config.research_level_premium))
    return {
        "gross_batch_value": batch,
        "gross_unit_value": batch / quantity,
        "quantity": quantity,
        "research_level": level,
        "base_gem_cost": cost,
        "basis": "uncalibrated research-level and gem-cost prior; not measured combat value",
        "uncertainty": "high",
        "actual_costs_included": False,
    }
