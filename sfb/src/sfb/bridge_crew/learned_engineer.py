"""LearnedEngineer — checkpoint-backed Engineer specialist.

First ML swap-in along the bridge-crew specialist arc per the
`feedback_sfb_layer_ml_across_stack` directive. The heuristic Engineer
encodes race-typical power profile + survival priorities; this one
consumes the EAF head's learned posture classification and translates
it deterministically into an EnergyAllocation.

The EAF head architecture (`sfb.agents.tiberius.eaf_pretrain`) is a
5-way classifier:

  0  ALPHA_STRIKE   — max weapons, low shields, moderate speed
  1  BALANCED       — even split across buckets
  2  DEFENSIVE      — max shields, no weapons, low speed
  3  KITER          — max speed, minimal weapons, mid shields
  4  EVASIVE        — max speed, max shields, no weapons

The translation layer here turns that scalar class label into the same
EnergyAllocation shape `HeuristicEngineer.recommend()` produces, so
downstream consumers (Captain brief overlay → PPO obs) don't know or
care which Engineer ran.

When no checkpoint is supplied (the common case until eaf_head_v1.pt
is trained), this class falls back to `HeuristicEngineer.recommend()`
unchanged. That way the integration point is live now; the learned
swap-in flips on the moment training finishes.

Train the checkpoint via:
    python -m sfb.agents.tiberius.eaf_pretrain \\
        --data game-data/eaf_training.jsonl \\
        --output checkpoints/eaf_head_v1.pt
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sfb.bridge_crew.engineer import (
    _RACE_POWER,
    EnergyAllocation,
    HeuristicEngineer,
)
from sfb.bridge_crew.tactical_officer import OpponentPrediction, _canonical_race
from sfb.bridge_crew.weapons_officer import WeaponsRecommendation
from sfb.strategist import MatchupContext

logger = logging.getLogger(__name__)


# Posture class labels — must match sfb.agents.tiberius.eaf_pretrain.
ALPHA_STRIKE = 0
BALANCED = 1
DEFENSIVE = 2
KITER = 3
EVASIVE = 4

_POSTURE_NAMES: dict[int, str] = {
    ALPHA_STRIKE: "ALPHA_STRIKE",
    BALANCED: "BALANCED",
    DEFENSIVE: "DEFENSIVE",
    KITER: "KITER",
    EVASIVE: "EVASIVE",
}


@dataclass(frozen=True)
class PostureAllocation:
    """Bucket-weight ratios for one posture.

    Ratios sum to 1.0. Engineer's recommend() multiplies them by
    available_power and rounds to integers; any leftover funds reserve.
    """
    movement: float
    weapons: float
    shields: float
    battery: float

    def normalize(self) -> "PostureAllocation":
        total = self.movement + self.weapons + self.shields + self.battery
        if total <= 0:
            return PostureAllocation(0.0, 0.0, 0.0, 0.0)
        return PostureAllocation(
            movement=self.movement / total,
            weapons=self.weapons / total,
            shields=self.shields / total,
            battery=self.battery / total,
        )


# Posture → allocation ratios. Tuned to canonical SFB doctrine for each
# posture: ALPHA_STRIKE pushes weapons; DEFENSIVE pushes shields; etc.
# A learned per-race head could later override these; this is the
# baseline translation layer.
_POSTURE_ALLOC: dict[int, PostureAllocation] = {
    ALPHA_STRIKE: PostureAllocation(movement=0.40, weapons=0.40, shields=0.05, battery=0.15),
    BALANCED:     PostureAllocation(movement=0.40, weapons=0.25, shields=0.15, battery=0.20),
    DEFENSIVE:    PostureAllocation(movement=0.30, weapons=0.00, shields=0.45, battery=0.25),
    KITER:        PostureAllocation(movement=0.55, weapons=0.15, shields=0.10, battery=0.20),
    EVASIVE:      PostureAllocation(movement=0.55, weapons=0.00, shields=0.30, battery=0.15),
}


def _posture_label(posture: int) -> str:
    return _POSTURE_NAMES.get(posture, f"posture_{posture}")


def posture_to_allocation(
    posture: int,
    *,
    available_power: int,
    race: str = "federation",
    weapons_label: str | None = None,
) -> EnergyAllocation:
    """Deterministic translation: posture class → EnergyAllocation.

    `available_power` is the ship's total generation after damage (warp +
    impulse + APR + battery draw). The function distributes it across the
    five buckets per the posture's `_POSTURE_ALLOC` ratios and produces
    an `EnergyAllocation` matching the schema the rest of the bridge
    crew consumes.

    `race` is used to pick the heavy-weapon label for `weapons_armed_this_turn`
    when weapons_label isn't passed in.
    """
    alloc_ratios = _POSTURE_ALLOC.get(posture, _POSTURE_ALLOC[BALANCED]).normalize()

    mv = int(round(alloc_ratios.movement * available_power))
    wa = int(round(alloc_ratios.weapons * available_power))
    sr = int(round(alloc_ratios.shields * available_power))
    bc = int(round(alloc_ratios.battery * available_power))
    # Whatever rounding leaves becomes reserve.
    rsv = max(0, available_power - (mv + wa + sr + bc))

    if weapons_label is None:
        profile = _RACE_POWER.get(race)
        weapons_label = profile.heavy_weapons_label if profile else "phaser"

    weapons_armed: tuple[str, ...] = (weapons_label,) if wa > 0 else ()

    return EnergyAllocation(
        available_power=available_power,
        allocate_movement=mv,
        allocate_weapons_arming=wa,
        allocate_shield_reinforcement=sr,
        allocate_battery_charge=bc,
        allocate_reserve=rsv,
        recommended_speed=mv,  # 1 power per hex
        weapons_armed_this_turn=weapons_armed,
        confidence=0.75,
        reasoning=(
            f"learned posture={_posture_label(posture)}: "
            f"mv {mv}/{available_power}, weapons {wa}, shields {sr}, "
            f"bat {bc}, rsv {rsv}"
        ),
        evidence=(f"eaf_head:{_posture_label(posture)}",),
    )


def load_eaf_head(checkpoint_path: Path | str) -> Any | None:
    """Load a TiberiusAgent checkpoint and return the model in eval mode.

    Returns None when the checkpoint is missing, torch is unavailable,
    or loading fails — callers should fall back to the heuristic in any
    of those cases.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        logger.info("EAF head checkpoint not found at %s", path)
        return None
    try:
        import torch

        from sfb.agents.tiberius.policy import TiberiusAgent
    except ImportError as e:
        logger.warning("torch / TiberiusAgent unavailable: %s", e)
        return None
    try:
        checkpoint = torch.load(path, map_location="cpu")
        cfg = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
        obs_dim = cfg.get("obs_dim", 187)
        obs_dim_padded = cfg.get("obs_dim_padded", 192)
        n_eaf = cfg.get("n_posture_classes", 5)
        model = TiberiusAgent(
            obs_dim=obs_dim, obs_dim_padded=obs_dim_padded, n_eaf=n_eaf,
        )
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state, strict=False)
        model.eval()
        return model
    except Exception as e:  # noqa: BLE001
        logger.warning("failed to load EAF head from %s: %s", path, e)
        return None


class LearnedEngineer:
    """Checkpoint-backed Engineer. Falls back to heuristic when uninitialized.

    When `model` is None (no checkpoint loaded), this class delegates
    every call to `HeuristicEngineer.recommend()`. The integration point
    is therefore always live — `run_engineer=True` works whether or not
    a learned head exists.
    """

    def __init__(
        self,
        *,
        model: Any | None = None,
        checkpoint_path: Path | str | None = None,
        fallback: HeuristicEngineer | None = None,
        obs_builder: Any | None = None,
    ):
        if model is None and checkpoint_path is not None:
            model = load_eaf_head(checkpoint_path)
        self.model = model
        self.fallback = fallback or HeuristicEngineer()
        # obs_builder is a callable (context) -> np.ndarray that produces
        # the obs vector the EAF head was trained on. When None, the
        # class falls back to the heuristic because there's no input to
        # feed the model.
        self.obs_builder = obs_builder
        self.last_posture: int | None = None

    @property
    def has_model(self) -> bool:
        return self.model is not None

    def recommend(
        self,
        context: MatchupContext,
        *,
        opponent_prediction: OpponentPrediction | None = None,
        weapons_recommendation: WeaponsRecommendation | None = None,
    ) -> EnergyAllocation:
        if self.model is None or self.obs_builder is None:
            return self.fallback.recommend(
                context,
                opponent_prediction=opponent_prediction,
                weapons_recommendation=weapons_recommendation,
            )

        try:
            obs = self.obs_builder(context)
            posture = self._predict_posture(obs)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "LearnedEngineer prediction failed: %s; using fallback", e,
            )
            return self.fallback.recommend(
                context,
                opponent_prediction=opponent_prediction,
                weapons_recommendation=weapons_recommendation,
            )

        self.last_posture = posture
        race = _canonical_race(context.own_ship)
        # Use the heuristic's available_power calculation so the learned
        # head's posture decision composes with the same generation budget
        # the heuristic would compute.
        damage_factor = max(0.0, 1.0 - context.own_damage_pct)
        profile = _RACE_POWER.get(race)
        if profile is None:
            available = 30
            weapons_label = "phaser"
        else:
            warp = int(round(profile.warp * damage_factor))
            impulse = int(round(profile.impulse * damage_factor))
            apr = int(round(profile.apr * damage_factor))
            battery_draw = min(profile.batteries, 3)
            available = warp + impulse + apr + battery_draw
            weapons_label = profile.heavy_weapons_label

        return posture_to_allocation(
            posture,
            available_power=available,
            race=race,
            weapons_label=weapons_label,
        )

    def _predict_posture(self, obs: Any) -> int:
        """Run the EAF head forward pass and argmax the posture logits."""
        import numpy as np
        import torch

        if isinstance(obs, np.ndarray):
            obs_t = torch.from_numpy(obs).float()
        else:
            obs_t = obs
        if obs_t.dim() == 1:
            obs_t = obs_t.unsqueeze(0)
        # Pad obs to obs_dim_padded if needed.
        if obs_t.shape[-1] < self.model.obs_dim_padded:
            pad = self.model.obs_dim_padded - obs_t.shape[-1]
            obs_t = torch.nn.functional.pad(obs_t, (0, pad))
        elif obs_t.shape[-1] > self.model.obs_dim_padded:
            obs_t = obs_t[..., : self.model.obs_dim_padded]
        with torch.no_grad():
            encoder_out = self.model.shared_encoder(obs_t)
            logits = self.model.eaf_head.policy(encoder_out)
        return int(torch.argmax(logits, dim=-1).item())
