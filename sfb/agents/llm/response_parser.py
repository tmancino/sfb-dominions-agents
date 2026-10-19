"""Response parsing for LLM agent outputs.

Extracts structured actions from LLM text responses,
handling JSON in markdown code blocks, raw JSON, and mixed formats.
"""
from __future__ import annotations

import json
import re

from sfb.protocol.game_protocol import ActionType, PlayerAction


class LLMResponseError(Exception):
    """Raised when an LLM response cannot be parsed into valid actions."""
    pass


def parse_llm_response(
    response_text: str,
    legal_actions: list[ActionType],
    player_id: str,
    ship_id: str,
) -> tuple[PlayerAction, str]:
    """Parse an LLM response into a PlayerAction and reasoning text.

    Args:
        response_text: Raw text from the LLM.
        legal_actions: List of currently legal actions for validation.
        player_id: Player identifier for the action.
        ship_id: Ship identifier for the action.

    Returns:
        Tuple of (PlayerAction, reasoning_text).

    Raises:
        LLMResponseError: If response cannot be parsed or contains illegal actions.
    """
    parsed = extract_json_from_response(response_text)

    reasoning = parsed.get("reasoning", "")

    actions_list = parsed.get("actions")
    if not actions_list or not isinstance(actions_list, list):
        raise LLMResponseError(
            f"Response missing 'actions' list. Got keys: {list(parsed.keys())}"
        )

    first_action = actions_list[0]
    if not isinstance(first_action, dict) or "action" not in first_action:
        raise LLMResponseError(
            f"Action entry must be a dict with 'action' key. Got: {first_action}"
        )

    action_name = first_action["action"].upper()

    # Validate against ActionType enum
    try:
        action_type = ActionType[action_name]
    except KeyError:
        valid_names = [a.name for a in ActionType]
        raise LLMResponseError(
            f"Unknown action '{action_name}'. Valid actions: {valid_names}"
        )

    # Validate against legal actions
    legal_names = {a.name for a in legal_actions}
    if action_type.name not in legal_names:
        raise LLMResponseError(
            f"Action '{action_type.name}' is not legal this impulse. "
            f"Legal actions: {sorted(legal_names)}"
        )

    params = first_action.get("params", {})

    player_action = PlayerAction(
        player_id=player_id,
        ship_id=ship_id,
        action_type=action_type,
        params=params,
    )

    return player_action, reasoning


def extract_json_from_response(text: str) -> dict:
    """Extract a JSON object from LLM response text.

    Handles multiple formats:
    - ```json ... ``` markdown code blocks
    - Raw JSON objects
    - Mixed text with embedded JSON

    Args:
        text: Raw LLM response text.

    Returns:
        Parsed dictionary.

    Raises:
        LLMResponseError: If no valid JSON can be extracted.
    """
    # Try markdown code block first: ```json ... ```
    code_block_match = re.search(
        r"```(?:json)?\s*\n?(.*?)\n?\s*```",
        text,
        re.DOTALL,
    )
    if code_block_match:
        try:
            return json.loads(code_block_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try raw JSON (find first { ... } block)
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    # Try the whole text as JSON
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    raise LLMResponseError(
        f"Could not extract JSON from LLM response. "
        f"Response starts with: {text[:200]!r}"
    )
