"""Remember observed enemy rear-attack orders; no resolver or inferred assassin facts."""

from dominions.agent.beliefs.store import TableSpec

TABLE = TableSpec(
    "intel_leader_threat",
    {"nation": "INTEGER", "province": "INTEGER", "kind": "TEXT", "source": "TEXT"},
    key=("nation", "province", "kind"),
)


def observe(obs, store):
    if store is not None:
        store.register(TABLE)
    witnessed = set()
    for battle in obs.battles:
        for commander in battle.get("commanders", []):
            nation = commander.get("nation")
            if nation is None or nation <= 0 or nation == obs.nation_id:
                continue
            if any(
                s.get("target") == "rearmost enemies"
                and s.get("order") in ("attack", "hold and attack", "fly attack")
                for s in commander.get("squads", [])
            ):
                witnessed.add((nation, battle["province"], "rear_attack_orders"))
    rows = [
        {
            "nation": n,
            "province": p,
            "kind": k,
            "source": "player battle report squad orders",
            "turn": obs.turn,
            "turn_seen": obs.turn,
            "confidence": 1.0,
            "basis": "observed orders; does not prove leader targeting succeeded",
        }
        for n, p, k in sorted(witnessed)
    ]
    if store is not None:
        store.write(TABLE.name, rows)
    latest = {}
    for row in store.read(TABLE.name) if store is not None else rows:
        if row["turn"] > obs.turn:
            continue
        key = (row["nation"], row["province"], row["kind"])
        if key not in latest or row["turn"] > latest[key]["turn"]:
            latest[key] = row
    return [{**r, "age_turns": obs.turn - r["turn_seen"]} for r in latest.values()]
