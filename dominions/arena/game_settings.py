"""Game settings carried from the immutable game setup into player perception."""

from __future__ import annotations

from collections.abc import Sequence

#: How many global enchantments the world allows at once when nobody says.  The
#: engine's own ``--help`` states it: "--globals X  Global Enchantment slots 3-9
#: (default 5)".  A documented default is provenance, not an inference, so an argv
#: with no ``--globals`` still yields a known slot count -- which is what lets the
#: global selector refuse a cast when every slot is already taken.
DEFAULT_GLOBAL_SLOTS = 5

#: The range the engine accepts.  A value outside it never reached a real game.
GLOBAL_SLOT_RANGE = (3, 9)


def _flag_value(raw: list, flag: str) -> tuple[str, str | None]:
    """The single value given for ``flag``, as (status, raw text)."""
    positions = [i for i, token in enumerate(raw)
                 if token == flag or str(token).startswith(flag + "=")]
    if len(positions) > 1:
        return "malformed", None
    if not positions:
        return "absent", None
    i = positions[0]
    if "=" in str(raw[i]):
        return "given", str(raw[i]).partition("=")[2]
    if i + 1 >= len(raw):
        return "malformed", None
    return "given", str(raw[i + 1])


def _global_slots(raw: list) -> tuple[int | None, str]:
    status, text = _flag_value(raw, "--globals")
    if status == "malformed":
        return None, "malformed"
    if status == "absent":
        return DEFAULT_GLOBAL_SLOTS, "engine default"
    try:
        value = int(text)
    except (TypeError, ValueError):
        return None, "malformed"
    if not GLOBAL_SLOT_RANGE[0] <= value <= GLOBAL_SLOT_RANGE[1]:
        return None, "malformed"
    return value, "decoded"


def from_engine_args(args: Sequence[str] | None) -> dict:
    """Decode settings that are explicit in the game creation argv.

    The engine's ``.trn`` does not expose the ascension threshold.  Missing or
    malformed arguments remain unknown; no value is inferred from visible
    throne sites or current points.

    ``--globals`` is the exception, and deliberately: the engine DOCUMENTS its
    default (5 slots), so an argv that omits it still names a real number rather
    than leaving the global selector blind to a full world.
    """
    raw = list(args or ())
    slots, slots_status = _global_slots(raw)
    result = {"source": "game_spec.extra_args", "extra_args": raw,
              "thrones_required": None, "thrones_required_status": "absent",
              "global_slots": slots, "global_slots_status": slots_status}
    positions = [i for i, token in enumerate(raw)
                 if token == "--requiredap" or str(token).startswith("--requiredap=")]
    if len(positions) > 1:
        result["thrones_required_status"] = "malformed"
        return result
    if not positions:
        return result
    i = positions[0]
    inline = str(raw[i]).partition("=")[2] if "=" in str(raw[i]) else None
    if inline is not None:
        raw_value = inline
    else:
        if i + 1 >= len(raw):
            result["thrones_required_status"] = "malformed"
            return result
        raw_value = raw[i + 1]
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        result["thrones_required_status"] = "malformed"
        return result
    if value < 1:
        result["thrones_required_status"] = "malformed"
        return result
    result["thrones_required"] = value
    result["thrones_required_status"] = "decoded"
    return result
