"""Tool definitions for Claude GM -- maps engine functions to tool-use format.

The GM calls engine functions as tools rather than resolving rules itself.
This ensures rule consistency while allowing the GM to narrate and interpret.
"""
from __future__ import annotations

from typing import Any

from sfb.engine.action_system import ActionResolver, ActionValidator
from sfb.engine.game_state import GameState
from sfb.hex.coordinates import HexCoord
from sfb.hex.movement import calculate_range
from sfb.protocol.game_protocol import (
    ActionType,
    PlayerAction,
)
from sfb.ship.ship import ShipState
from sfb.telemetry.bridge_report import generate_bridge_report


def get_gm_tools() -> list[dict]:
    """Return tool schemas in Claude tool-use format.

    Each tool has name, description, and input_schema (JSON Schema).
    """
    return [
        {
            "name": "validate_action",
            "description": "Check if a player action is legal in the current game state and phase.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "player_id": {"type": "string", "description": "Player submitting the action"},
                    "ship_id": {"type": "string", "description": "Ship performing the action"},
                    "action_type": {"type": "string", "description": "ActionType enum name (e.g. MOVE_FORWARD, FIRE_WEAPON)"},
                    "params": {"type": "object", "description": "Action-specific parameters"},
                },
                "required": ["player_id", "ship_id", "action_type"],
            },
        },
        {
            "name": "resolve_combat",
            "description": "Resolve a weapons fire action against a target ship.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "player_id": {"type": "string", "description": "Firing player"},
                    "ship_id": {"type": "string", "description": "Firing ship"},
                    "target_ship_id": {"type": "string", "description": "Target ship"},
                    "weapon_id": {"type": "string", "description": "Weapon system to fire"},
                },
                "required": ["player_id", "ship_id", "target_ship_id", "weapon_id"],
            },
        },
        {
            "name": "advance_impulse",
            "description": "Advance the game clock to the next impulse or sub-phase.",
            "input_schema": {
                "type": "object",
                "properties": {},
            },
        },
        {
            "name": "query_weapon_chart",
            "description": "Look up weapon damage at a given range from the weapon charts.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "weapon_type": {"type": "string", "description": "Weapon type ID (e.g. Phaser1, Disr, Photon)"},
                    "range": {"type": "integer", "description": "Range in hexes to the target"},
                },
                "required": ["weapon_type", "range"],
            },
        },
        {
            "name": "calculate_range",
            "description": "Calculate the hex distance between two ships.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "ship_a_id": {"type": "string", "description": "First ship ID"},
                    "ship_b_id": {"type": "string", "description": "Second ship ID"},
                },
                "required": ["ship_a_id", "ship_b_id"],
            },
        },
        {
            "name": "check_victory",
            "description": "Check if any player has achieved victory conditions.",
            "input_schema": {
                "type": "object",
                "properties": {},
            },
        },
        {
            "name": "get_bridge_report",
            "description": "Generate a bridge report for a specific ship, showing status and tactical plot.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "ship_id": {"type": "string", "description": "Ship to generate report for"},
                },
                "required": ["ship_id"],
            },
        },
        {
            "name": "get_legal_actions",
            "description": "Get all legal action types for a ship at the current game clock position.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "ship_id": {"type": "string", "description": "Ship to query legal actions for"},
                },
                "required": ["ship_id"],
            },
        },
    ]


def execute_tool(
    tool_name: str,
    args: dict[str, Any],
    game_state: GameState,
    validator: ActionValidator | None = None,
    resolver: ActionResolver | None = None,
) -> dict[str, Any]:
    """Execute a GM tool call against the game state.

    Args:
        tool_name: Name of the tool to execute.
        args: Tool arguments.
        game_state: Current mutable game state.
        validator: ActionValidator instance (created if None).
        resolver: ActionResolver instance (created if None).

    Returns:
        Dict with tool execution results.
    """
    validator = validator or ActionValidator()
    resolver = resolver or ActionResolver()

    if tool_name == "validate_action":
        return _execute_validate_action(args, game_state, validator)
    if tool_name == "resolve_combat":
        return _execute_resolve_combat(args, game_state, validator, resolver)
    if tool_name == "advance_impulse":
        return _execute_advance_impulse(game_state)
    if tool_name == "query_weapon_chart":
        return _execute_query_weapon_chart(args)
    if tool_name == "calculate_range":
        return _execute_calculate_range(args, game_state)
    if tool_name == "check_victory":
        return _execute_check_victory(game_state)
    if tool_name == "get_bridge_report":
        return _execute_get_bridge_report(args, game_state)
    if tool_name == "get_legal_actions":
        return _execute_get_legal_actions(args, game_state, validator)

    return {"error": f"Unknown tool: {tool_name}"}


def _execute_validate_action(
    args: dict, state: GameState, validator: ActionValidator
) -> dict:
    """Validate a player action."""
    try:
        action_type = ActionType[args["action_type"]]
    except KeyError:
        return {"valid": False, "error": f"Unknown action type: {args['action_type']}"}

    action = PlayerAction(
        player_id=args["player_id"],
        ship_id=args["ship_id"],
        action_type=action_type,
        params=args.get("params", {}),
    )
    valid, error = validator.validate_action(state, action)
    return {"valid": valid, "error": error}


def _execute_resolve_combat(
    args: dict,
    state: GameState,
    validator: ActionValidator,
    resolver: ActionResolver,
) -> dict:
    """Resolve a combat action."""
    action = PlayerAction(
        player_id=args["player_id"],
        ship_id=args["ship_id"],
        action_type=ActionType.FIRE_WEAPON,
        params={
            "target_ship_id": args["target_ship_id"],
            "weapon_id": args["weapon_id"],
        },
    )
    valid, error = validator.validate_action(state, action)
    if not valid:
        return {"resolved": False, "error": error, "events": []}

    events = resolver.resolve_action(state, action)
    return {
        "resolved": True,
        "events": [
            {"event_type": e.event_type, "data": e.data} for e in events
        ],
    }


def _execute_advance_impulse(state: GameState) -> dict:
    """Advance the game clock."""
    old_phase = state.clock.phase.name
    old_impulse = state.clock.impulse
    state.advance_clock()
    return {
        "previous_phase": old_phase,
        "previous_impulse": old_impulse,
        "current_phase": state.clock.phase.name,
        "current_impulse": state.clock.impulse,
        "current_sub_phase": (
            state.clock.sub_phase.name if state.clock.sub_phase else None
        ),
    }


def _execute_query_weapon_chart(args: dict) -> dict:
    """Look up weapon damage at range."""
    from sfb.data.loader import load_weapon_chart

    weapon_type = args["weapon_type"]
    target_range = args["range"]

    chart = load_weapon_chart(weapon_type)
    if chart is None:
        return {"error": f"No weapon chart found for: {weapon_type}"}

    return {
        "weapon_type": weapon_type,
        "range": target_range,
        "title": chart.title,
        "range_headers": chart.range_headers,
        "rows": [
            {"label": row.label, "values": row.values} for row in chart.rows
        ],
        "notes": chart.notes,
    }


def _execute_calculate_range(args: dict, state: GameState) -> dict:
    """Calculate range between two ships."""
    ship_a_id = args["ship_a_id"]
    ship_b_id = args["ship_b_id"]

    ship_a = state.ships.get(ship_a_id)
    ship_b = state.ships.get(ship_b_id)

    if ship_a is None:
        return {"error": f"Ship not found: {ship_a_id}"}
    if ship_b is None:
        return {"error": f"Ship not found: {ship_b_id}"}

    coord_a = HexCoord(ship_a.position.q, ship_a.position.r)
    coord_b = HexCoord(ship_b.position.q, ship_b.position.r)
    distance = calculate_range(coord_a, coord_b)

    return {
        "ship_a": ship_a_id,
        "ship_b": ship_b_id,
        "range": distance,
        "ship_a_position": {"q": ship_a.position.q, "r": ship_a.position.r},
        "ship_b_position": {"q": ship_b.position.q, "r": ship_b.position.r},
    }


def _execute_check_victory(state: GameState) -> dict:
    """Check victory conditions."""
    owners: dict[str, list[bool]] = {}
    for ship in state.ships.values():
        owners.setdefault(ship.owner_id, []).append(ship.is_destroyed)

    survivors = []
    for owner_id, destroyed_list in owners.items():
        if not all(destroyed_list):
            survivors.append(owner_id)

    if len(survivors) == 1:
        return {"game_over": True, "winner": survivors[0]}
    if len(survivors) == 0:
        return {"game_over": True, "winner": None, "note": "All ships destroyed -- draw"}

    return {
        "game_over": False,
        "survivors": survivors,
        "ships_status": {
            sid: {"owner": s.owner_id, "destroyed": s.is_destroyed}
            for sid, s in state.ships.items()
        },
    }


def _execute_get_bridge_report(args: dict, state: GameState) -> dict:
    """Generate bridge report for a ship."""
    ship_id = args["ship_id"]
    snap = state.ships.get(ship_id)
    if snap is None:
        return {"error": f"Ship not found: {ship_id}"}

    ship_state = ShipState(
        ship_id=snap.ship_id,
        owner_id=snap.owner_id,
        ship_class=snap.ship_class,
        position=(snap.position.q, snap.position.r),
        facing=int(snap.facing),
        speed=snap.speed,
    )
    ship_state.shields = list(snap.shields)

    validator = ActionValidator()
    legal = validator.get_legal_action_types(state, ship_id)

    report = generate_bridge_report(ship_state, state.to_snapshot(), legal)
    return {"ship_id": ship_id, "report": report}


def _execute_get_legal_actions(
    args: dict, state: GameState, validator: ActionValidator
) -> dict:
    """Get legal actions for a ship."""
    ship_id = args["ship_id"]
    snap = state.ships.get(ship_id)
    if snap is None:
        return {"error": f"Ship not found: {ship_id}"}

    legal = validator.get_legal_action_types(state, ship_id)
    return {
        "ship_id": ship_id,
        "legal_actions": [a.name for a in legal],
        "phase": state.clock.phase.name,
        "sub_phase": (
            state.clock.sub_phase.name if state.clock.sub_phase else None
        ),
    }
