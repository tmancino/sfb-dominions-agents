"""Additional native experiment rejection checks; advancement is insufficient."""

import re


def require_no_resource_anomaly(output: str) -> None:
    """Inventory experiments must not treat native wealth warnings as acceptance."""
    if 'unexplainable increase of wealth' in output.lower():
        raise ValueError('native resource accounting anomaly')


def require_no_order_rejection(output: str) -> None:
    """Reject explicit engine refusals without exposing registration details."""
    lowered = output.lower()
    for marker in (
        "cd key violation",
        "your orders have not been executed",
        "2h file is too old",
        "2h file was too old",
        "is corrupted!",
        "rfh: bad header",
        "illegal spell scripted:",
    ):
        if marker in lowered:
            raise ValueError(f"native orders rejected: {marker}")

    for match in re.finditer(r"get_com\s+cnr\s+\d+\s+unr\s+(\d+)\s*->\s*orig unr\s+(\d+)", lowered):
        if match[1] != match[2]:
            raise ValueError("native orders rejected: commander identity mismatch")
