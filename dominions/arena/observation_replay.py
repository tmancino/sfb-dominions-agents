"""Restore typed observation mappings when replaying a JSON diary."""

from copy import deepcopy

from dominions.agent.types import Observation


def from_dict(payload):
    """Copy the observation and restore integer-addressed public mappings.

    JSON converts dictionary keys to strings. In particular, leaving garrison
    province IDs as strings makes a visible defender report appear unavailable.
    No teacher or engine-private fields are added to the player observation.
    """
    data = deepcopy(payload)
    for name in ("garrisons", "thrones", "nation_scores", "gods"):
        if name in data:
            converted = {int(key): value for key, value in data[name].items()}
            if len(converted) != len(data[name]):
                raise ValueError(f"ambiguous integer keys in {name}")
            data[name] = converted
    if "garrisons" in data:
        for pid, counts in data["garrisons"].items():
            converted = {int(key): value for key, value in counts.items()}
            if len(converted) != len(counts):
                raise ValueError("ambiguous integer unit keys in garrison")
            data["garrisons"][pid] = converted
    return Observation(**data)
