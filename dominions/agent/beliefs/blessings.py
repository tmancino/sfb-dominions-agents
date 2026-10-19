"""Per-turn coverage audit for the player's Pretenders of the World panel.

The binary known-blessing field is not yet decoded. Never substitute god-title
keyword guesses, a pretender design file, or teacher state for confirmation.
"""

from dominions.agent.beliefs.store import TableSpec

TABLE = TableSpec(
    "intel_blessing_check",
    {
        "nation": "INTEGER",
        "status": "TEXT",
        "source": "TEXT",
        "gap": "TEXT",
    },
    key=("nation",),
)


def check_known_blessings(obs, store):
    """Expose missing panel coverage every turn, including newly encountered nations."""
    if store is not None:
        store.register(TABLE)
    nations = set(obs.gods) | set(obs.nation_scores)
    nations.update(s["nation"] for s in obs.sightings)
    if store is not None:
        nations.update(r["nation"] for r in store.read(TABLE.name) if r["turn"] <= obs.turn)
    rows = [
        {
            "turn": obs.turn,
            "turn_seen": obs.turn,
            "confidence": 0.0,
            "basis": "coverage audit; no blessing confirmation decoded",
            "nation": nation,
            "status": "unavailable",
            "source": "Pretenders of the World: known blessing",
            "gap": "Player-visible known-blessing decoder required; unknown is not no bless",
        }
        for nation in sorted(nations)
        if nation != obs.nation_id and nation > 0
    ]
    if store is not None:
        store.write(TABLE.name, rows)
    return rows
