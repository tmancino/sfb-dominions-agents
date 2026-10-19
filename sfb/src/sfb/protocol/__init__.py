"""SFB Protocol Layer -- public API exports."""

from .game_protocol import (
    ActionType,
    BoxStatus,
    Facing,
    FiringArc,
    GameClock,
    GameEvent,
    GameStateSnapshot,
    HexCoordSnapshot,
    HexMapSnapshot,
    ImpulseSubPhase,
    Observation,
    PlayerAction,
    ScenarioSnapshot,
    ShipSnapshot,
    TurnPhase,
)
from .player_protocol import PlayerInterface
from .telemetry_protocol import CaptainScorecard, DecisionRecord

__all__ = [
    # Enums
    "TurnPhase",
    "ImpulseSubPhase",
    "ActionType",
    "BoxStatus",
    "FiringArc",
    "Facing",
    # Game state models
    "GameClock",
    "HexCoordSnapshot",
    "ShipSnapshot",
    "HexMapSnapshot",
    "ScenarioSnapshot",
    "GameStateSnapshot",
    # Action/event models
    "PlayerAction",
    "GameEvent",
    "Observation",
    # Player interface
    "PlayerInterface",
    # Telemetry
    "DecisionRecord",
    "CaptainScorecard",
]
