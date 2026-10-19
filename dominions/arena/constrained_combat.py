"""Experimental frozen logistic combat model; not a calibrated live default.

Nonpositive visible-enemy coefficients prevent the observed count extrapolation
failure at fixed other features. This is an inductive bias, not a theorem about
Dominions combat interactions. The reader performs no training.
"""

from __future__ import annotations

import math

import numpy as np


class ConstrainedCombatModel:
    def __init__(self, artifact: dict):
        if artifact.get("schema") != "experimental_constrained_combat_v1":
            raise ValueError("unsupported constrained combat schema")
        if artifact.get("feature_schema") != "combat_pre_action_v2":
            raise ValueError("unsupported combat feature schema")
        if (
            artifact.get("calibrated") is not False
            or artifact.get("promotion_allowed") is not False
        ):
            raise ValueError("experimental model must remain uncalibrated and unpromoted")
        self.names = tuple(artifact["feature_names"])
        self.weights = tuple(float(x) for x in artifact["weights"])
        self.scales = tuple(float(x) for x in artifact["scales"])
        self.intercept = float(artifact["intercept"])
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("feature names must be nonempty and unique")
        if len(self.weights) != len(self.names) or len(self.scales) != len(self.names):
            raise ValueError("feature, coefficient and scale lengths differ")
        if not all(math.isfinite(x) for x in (*self.weights, *self.scales, self.intercept)):
            raise ValueError("model contains nonfinite values")
        if any(s <= 0 for s in self.scales):
            raise ValueError("feature scales must be positive")
        if any(
            w > 0
            for n, w in zip(self.names, self.weights, strict=True)
            if n == "visible_enemy_total" or n.startswith("visible_enemy:")
        ):
            raise ValueError("visible enemy coefficients must be nonpositive")

    def supports(self, row: dict) -> bool:
        """Vocabulary coverage only, never a claim of calibrated support."""
        return not self.unsupported_features(row)

    def unsupported_features(self, row: dict) -> list[str]:
        """Expose concrete data-collection gaps without relaxing support checks."""
        known = set(self.names)
        return sorted(
            name
            for name, value in row.items()
            if value and name not in known
            and name.startswith(("own_type:", "visible_enemy:", "terrain:"))
        )

    def predict_proba(self, rows):
        probabilities = []
        for row in rows:
            values = [float(row.get(name, 0)) for name in self.names]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("current combat features must be finite")
            score = self.intercept + sum(
                v * w / s for v, w, s in zip(values, self.weights, self.scales, strict=True)
            )
            if not math.isfinite(score):
                raise ValueError("combat score overflow")
            if score >= 0:
                probability = 1 / (1 + math.exp(-score))
            else:
                exponential = math.exp(score)
                probability = exponential / (1 + exponential)
            probabilities.append((1 - probability, probability))
        return np.asarray(probabilities, dtype=float).reshape(-1, 2)
