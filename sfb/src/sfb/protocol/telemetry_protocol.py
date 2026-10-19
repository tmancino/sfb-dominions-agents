"""Telemetry event schemas for research observability.

Captures per-decision data varying by player type:
- Human: time_to_decide, UI interactions
- API LLM: full reasoning trace, tokens, cost
- Local Model: activations, attention, logits
- RL Agent: policy logits, value estimate, MCTS visits
"""
from pydantic import BaseModel, Field

from .game_protocol import ActionType, GameClock, PlayerAction


class DecisionRecord(BaseModel):
    """Per-decision telemetry -- varies by player type."""
    game_id: str
    player_id: str
    player_type: str
    decision_point: GameClock
    observation_hash: str = Field(description="Hash of game state at decision time")
    action_chosen: PlayerAction
    legal_actions: list[ActionType]
    wall_time_ms: float
    metadata: dict = Field(default_factory=dict, description="Player-type-specific data")


class CaptainScorecard(BaseModel):
    """Quantitative performance metrics per game. Section Z2.0 ADVICE ON TACTICS."""
    game_id: str
    player_id: str
    power_efficiency: float = Field(description="power_used / power_allocated")
    shield_management: float = Field(description="hull_damage / total_damage_taken (lower=better)")
    weapons_accuracy: float = Field(description="hits / shots * range_factor")
    damage_output: float = Field(description="damage_dealt / weapon_energy")
    tactical_patience: float = Field(description="avg_fire_range vs optimal_range")
    escalation_index: float = Field(description="overloaded_shots / total_shots")
