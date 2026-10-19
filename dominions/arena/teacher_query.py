"""Query engine AI at a human harness state using its existing fair observation.

The copied teacher seat replaces our orders for one host. A referee is held human
in the copy; this intervention is recorded and is not a competitive evaluation.
"""

import argparse
import json
import shutil
from pathlib import Path

from dominions.agent.perception import perceive
from dominions.arena.teacher_actions import archive_sources, pair_with_observation, verify_execution
from dominions.arena.teacher_capture import capture, observation_inventory
from dominions.formats.make_human_seat import flip_to_ai, flip_to_human


def query(game, out, engine, gamedata, *, nation, nation_file, referee):
    game, out = Path(game).resolve(), Path(out).resolve()
    if nation == referee:
        raise ValueError("teacher and referee must be different seats")
    if Path(nation_file).name != nation_file:
        raise ValueError("nation_file must be a filename stem")
    if out == game or game in out.parents:
        raise ValueError("output must be outside source game")
    inventory = {r["file"]: r for r in observation_inventory(game)}
    filename = nation_file + ".trn"
    if not inventory.get(filename, {}).get("eligible"):
        raise ValueError("teacher needs a current same-game player observation")
    observation = perceive(game / filename, Path(gamedata), nation, nation_file)
    out.mkdir(parents=True, exist_ok=False)
    prepared = out / "prepared" / game.name
    shutil.copytree(game, prepared)
    original = archive_sources(out, {"player_turn": game / filename, "resolver": game / "ftherlnd"})
    flip_to_human(prepared / "ftherlnd", referee)
    flip_to_ai(prepared / "ftherlnd", nation)
    (prepared / (nation_file + ".2h")).unlink(missing_ok=True)
    report = capture(prepared, out / "host", engine)
    from dominions.formats import decode_2h

    resolver_source = report["post"]["sources"]["post/ftherlnd"]
    resolver = (out / "host" / resolver_source["object"]).read_bytes()
    post_units = [
        {"instance_id": u.instance_id, "nation": u.nation, "province": u.province}
        for u in decode_2h.unit_records(resolver, decode_2h.hp_by_type_from_db(Path(gamedata)))
        if 0 < u.current_hp < 2000
    ]
    pairs, refused = [], []
    for action in report["actions"]:
        if action["nation"] != nation:
            continue
        try:
            pair = pair_with_observation(action, observation)
            if action["method"] == "sneak":
                pair = verify_execution(
                    pair,
                    post_units,
                    post_turn=report["post_turn"],
                    source_sha256=resolver_source["sha256"],
                )
            pairs.append(pair)
        except ValueError as exc:
            refused.append({"action": action, "reason": str(exc)})
    result = {
        "schema": 1,
        "source": original,
        "teacher_nation": nation,
        "referee_nation": referee,
        "intervention": "one-host teacher query; referee held human, learner orders removed",
        "advanced": report["advanced"],
        "pairs": pairs,
        "refused": refused,
        "training_ready": False,
    }
    (out / "query.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["game", "out", "engine", "gamedata"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--nation", type=int, required=True)
    parser.add_argument("--nation-file", required=True)
    parser.add_argument("--referee", type=int, required=True)
    args = parser.parse_args()
    result = query(**vars(args))
    print(
        json.dumps(
            {
                "advanced": result["advanced"],
                "paired_actions": len(result["pairs"]),
                "refused": len(result["refused"]),
                "training_ready": False,
            }
        )
    )
    return 0 if result["advanced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
