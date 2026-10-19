"""Conservative action labels from engine debug decisions, never policy inputs.

Supported actions: explicit named sneak, research, patrol and prophet decisions
within an attributed AI decision block. Other log lines are not silently inferred as orders.
"""

import hashlib
import re

START = re.compile(r"^ai: -- running (.+) \(turn (\d+)\) --$")
NATION = re.compile(r"^AI (\d+),")
COMMANDER = re.compile(r"^rho (.+) the .+ \(unr (\d+), hp \d+, lnr (\d+)\) level \d+$")
PARAMETERLESS = re.compile(r"^(.+) (researching|patrolling|becoming prophet) \(good [-\d]+\)$")
PARAMETERLESS_CODES = {"researching": 4, "patrolling": 3, "becoming prophet": 10}
SNEAK = re.compile(r"^(.+) sneaking to (\d+) \(good [-\d]+\)$")


def extract_actions(log):
    source_hash = hashlib.sha256(log.encode()).hexdigest()
    nation = turn = None
    commanders = {}
    rows = []
    for line_number, line in enumerate(log.splitlines(), 1):
        start = START.match(line)
        if start:
            turn = int(start[2])
            nation = None
            commanders = {}
            continue
        if line.startswith("host:"):
            nation = turn = None
            commanders = {}
        match = NATION.match(line)
        if match and turn is not None:
            next_nation = int(match[1])
            if nation != next_nation:
                commanders = {}
            nation = next_nation
        match = COMMANDER.match(line)
        if match and nation is not None:
            commanders.setdefault(match[1], set()).add((int(match[2]), int(match[3])))
        sneak = SNEAK.match(line)
        stationary = PARAMETERLESS.match(line)
        match = sneak or stationary
        if match and nation is not None and len(commanders.get(match[1], ())) == 1:
            iid, origin = next(iter(commanders[match[1]]))
            method = "sneak" if sneak else "set_map_order"
            args = (
                {"destination": int(match[2])}
                if sneak
                else {"order_code": PARAMETERLESS_CODES[match[2]], "arg": 0}
            )
            rows.append(
                dict(
                    turn=turn,
                    nation=nation,
                    commander_iid=iid,
                    origin=origin,
                    method=method,
                    args=args,
                    label_kind="engine_debug_decision",
                    execution_verified=False,
                    evidence={"sha256": source_hash, "line": line_number, "text": line},
                )
            )
    return rows


def extract_sneaks(log):
    """Compatibility selector for the initial scouting-only dataset."""
    return [action for action in extract_actions(log) if action["method"] == "sneak"]


def pair_with_observation(action, observation):
    """Require matching pre-action seat/time and an own, visible commander."""
    if action["turn"] != observation.turn or action["nation"] != observation.nation_id:
        raise ValueError("teacher action and player observation differ in turn or seat")
    units = [
        u
        for u in observation.units
        if u["instance_id"] == action["commander_iid"]
        and u.get("nation") == observation.nation_id
        and u.get("is_commander")
        and u.get("province") == action["origin"]
    ]
    if len(units) != 1:
        raise ValueError("teacher commander is not uniquely present in the player observation")
    from dominions.arena.diary import plain

    return {
        "observation": plain(observation),
        "action": action,
        "input_visibility": "player",
        "label_visibility": "engine_debug",
        "training_ready": False,
        "missing_validation": ["execution verification", "legal-action mask"],
    }


def verify_execution(pair, post_units, *, post_turn, source_sha256):
    """Annotate evidence without adding post-turn state to policy inputs.

    Non-arrival is inconclusive, not a different action: interception or death
    can prevent a correctly issued move. Keep it out of the verified subset.
    """
    from copy import deepcopy

    result = deepcopy(pair)
    action = result["action"]
    if post_turn != action["turn"] + 1:
        raise ValueError("execution evidence must be from the immediately following turn")
    if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("execution evidence needs a SHA256 source identity")
    if action["method"] != "sneak":
        raise ValueError("arrival verification supports only sneak decisions")
    matches = [u for u in post_units if u.get("instance_id") == action["commander_iid"]]
    corroborated = (
        action["origin"] != action["args"]["destination"]
        and len(matches) == 1
        and matches[0].get("nation") == action["nation"]
        and matches[0].get("province") == action["args"]["destination"]
    )
    action["execution_verified"] = corroborated
    result["execution_evidence"] = {
        "turn": post_turn,
        "sha256": source_sha256,
        "status": "arrival corroborated" if corroborated else "inconclusive",
    }
    if corroborated:
        result["missing_validation"] = [
            v for v in result["missing_validation"] if v != "execution verification"
        ]
    result["training_ready"] = False  # legal-action validation is a separate prerequisite
    return result


def archive_sources(root, sources):
    """Retain exact teacher evidence by content hash before advancing another host.

    Raw resolver/debug artifacts belong to the label store and must never be
    passed as policy observations. Existing content is verified, never replaced.
    """
    from pathlib import Path

    root = Path(root)
    objects = root / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": 1, "visibility": "teacher_evidence_only", "sources": {}}
    for role, source in sorted(sources.items()):
        data = Path(source).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        target = objects / digest
        try:
            with target.open("xb") as stream:
                stream.write(data)
                stream.flush()
                import os

                os.fsync(stream.fileno())
        except FileExistsError:
            if target.read_bytes() != data:
                raise ValueError(f"corrupt evidence object: {digest}")
        manifest["sources"][role] = {
            "sha256": digest,
            "bytes": len(data),
            "object": f"objects/{digest}",
        }
    return manifest
