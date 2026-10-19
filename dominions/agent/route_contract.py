"""Small, shared contract for trajectory route prefixes.

Strategy owns choosing a route. Downstream lanes must interpret the prefix
without treating a target-bearing route as an unknown/default route.
"""
from __future__ import annotations


def route_kind(route: str | None) -> tuple[str, int | None]:
    """Return ``(kind, nation)`` for a trajectory route.

    Bare routes (``ascend``, ``expand`` and ``defend``) have no nation target.
    Malformed or unknown target-bearing routes remain unknown rather than being
    silently mapped to a war objective.
    """
    text = str(route or "").strip()
    if text in {"expand", "ascend", "default", "defend", "conquer", "deny"}:
        return text, None
    prefix, sep, raw = text.partition(":")
    if not sep or prefix not in {"conquer", "deny", "defend"}:
        return text, None
    try:
        nation = int(raw)
    except (TypeError, ValueError):
        return prefix, None
    return prefix, nation if nation > 0 else None


def route_priority_key(route: str | None) -> str:
    """Map a route to the allocator's route-priority family."""
    kind, _ = route_kind(route)
    return kind if kind in {"expand", "conquer", "deny", "defend", "ascend"} else "default"
