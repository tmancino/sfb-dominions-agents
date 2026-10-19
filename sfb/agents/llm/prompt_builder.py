"""Prompt construction for LLM agents.

Builds structured prompts combining bridge reports, system context,
and legal action lists for LLM consumption.
"""
from __future__ import annotations

import pathlib
from typing import Optional

from sfb.protocol.game_protocol import ActionType, Observation, TurnPhase

# Action descriptions keyed by ActionType name
_ACTION_DESCRIPTIONS: dict[str, str] = {
    "SUBMIT_EAF": "Submit Energy Allocation Form (B3.0) -- allocate power to systems",
    "MOVE_FORWARD": "Move one hex forward in current facing direction (C1.1)",
    "TURN_LEFT": "Turn ship 60 degrees to port (C3.0)",
    "TURN_RIGHT": "Turn ship 60 degrees to starboard (C3.0)",
    "SIDESLIP_LEFT": "Sideslip one hex to port without changing facing (C4.0)",
    "SIDESLIP_RIGHT": "Sideslip one hex to starboard without changing facing (C4.0)",
    "HIGH_ENERGY_TURN": "High Energy Turn -- immediate 60-degree turn costing extra energy (C6.0)",
    "EMERGENCY_DECEL": "Emergency Deceleration -- reduce speed at cost of engine damage (C8.0)",
    "FIRE_WEAPON": "Fire a direct-fire weapon at a target (E0.0)",
    "HOLD_FIRE": "Hold fire this impulse -- wait for better opportunity",
    "LAUNCH_DRONE": "Launch a drone at a target (FD0.0)",
    "LAUNCH_PLASMA": "Launch a plasma torpedo (FP0.0)",
    "REINFORCE_SHIELD": "Reinforce a shield with extra energy (D3.0)",
    "DROP_SHIELD": "Drop a shield to allow transporter use (D3.0)",
    "RAISE_SHIELD": "Raise a previously dropped shield (D3.0)",
    "ACTIVATE_TRACTOR": "Activate tractor beam on a target (G7.0)",
    "USE_TRANSPORTER": "Use transporter system (G8.0)",
    "SELECT_DAC_HIT": "Select damage allocation hit location (D4.0)",
}

# Default system prompts directory
_DEFAULT_PROMPT_DIR = pathlib.Path(__file__).parent / "system_prompts"

# Phase to prompt file mapping
_PHASE_PROMPT_FILES: dict[TurnPhase, str] = {
    TurnPhase.ENERGY_ALLOCATION: "energy_allocation.md",
    TurnPhase.IMPULSE_PROCEDURE: "movement.md",
}


def build_action_prompt(
    observation: Observation,
    bridge_report: str,
    system_prompt: Optional[str] = None,
) -> str:
    """Build a structured prompt for the LLM from observation and bridge report.

    Args:
        observation: Current game observation for this player.
        bridge_report: Pre-generated bridge report text.
        system_prompt: Optional system-level context prompt.

    Returns:
        Complete prompt string ready for LLM consumption.
    """
    parts: list[str] = []

    if system_prompt:
        parts.append(system_prompt)
        parts.append("")

    parts.append("--- BRIDGE REPORT ---")
    parts.append(bridge_report)
    parts.append("")

    if observation.phase_context:
        parts.append("--- PHASE CONTEXT ---")
        for key, value in observation.phase_context.items():
            parts.append(f"{key}: {value}")
        parts.append("")

    parts.append("--- AVAILABLE ACTIONS ---")
    parts.append(format_legal_actions(observation.legal_actions))
    parts.append("")

    parts.append("--- YOUR ORDERS ---")
    parts.append(
        "Analyze the tactical situation and issue your orders. "
        "Respond with a JSON object in this exact format:"
    )
    parts.append("")
    parts.append('```json')
    parts.append('{')
    parts.append('  "reasoning": "Your tactical reasoning here...",')
    parts.append('  "actions": [')
    parts.append('    {"action": "ACTION_NAME", "params": {}}')
    parts.append('  ]')
    parts.append('}')
    parts.append('```')
    parts.append("")
    parts.append(
        "Choose ONLY from the available actions listed above. "
        "Include tactical reasoning explaining your decision."
    )

    return "\n".join(parts)


def load_system_prompt(
    phase: TurnPhase,
    prompt_dir: Optional[pathlib.Path] = None,
) -> str:
    """Load phase-specific system prompt from disk.

    Falls back to core_rules.md if phase-specific prompt not found.

    Args:
        phase: Current turn phase.
        prompt_dir: Directory containing prompt markdown files.

    Returns:
        System prompt text.
    """
    search_dir = prompt_dir or _DEFAULT_PROMPT_DIR

    # Try phase-specific prompt first
    phase_file = _PHASE_PROMPT_FILES.get(phase)
    if phase_file:
        phase_path = search_dir / phase_file
        if phase_path.exists():
            return phase_path.read_text()

    # Fall back to core rules
    core_path = search_dir / "core_rules.md"
    if core_path.exists():
        return core_path.read_text()

    return ""


def format_legal_actions(legal_actions: list[ActionType]) -> str:
    """Format legal actions as a human-readable list with SFB context.

    Args:
        legal_actions: List of available ActionType values.

    Returns:
        Formatted multi-line string describing each action.
    """
    if not legal_actions:
        return "No actions available this impulse."

    lines: list[str] = []
    for action in legal_actions:
        desc = _ACTION_DESCRIPTIONS.get(action.name, action.name)
        lines.append(f"  - {action.name}: {desc}")

    return "\n".join(lines)
