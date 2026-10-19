"""Same-state harness/AI comparison. Harness writes orders but never hosts its fork."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from dominions.arena.teacher_actions import archive_sources


def compare(harness_orders, teacher_pairs):
    """Compare only decoded teacher decisions; missing coverage is not disagreement."""
    rows = []
    for pair in teacher_pairs:
        action = pair["action"]
        iid = action["commander_iid"]
        candidates = [
            o
            for o in harness_orders
            if o.get("commander_iid") == iid
            and o["method"]
            in ("move", "sneak", "set_map_order", "build", "cast_ritual", "forge_item")
        ]
        matches = [
            o for o in candidates if o["method"] == action["method"] and o["args"] == action["args"]
        ]
        rows.append(
            {
                "commander_iid": iid,
                "teacher": action,
                "harness": candidates,
                "agreement": bool(matches),
                "teacher_execution_verified": action.get("execution_verified", False),
                "training_ready": False,
            }
        )
    return {
        "comparisons": rows,
        "coverage": "only explicitly decoded teacher research/sneak/patrol/prophet decisions",
        "unobserved_teacher_actions": "unknown, not hold",
        "training_ready": False,
    }


def run(
    game,
    out,
    engine,
    gamedata,
    coordinate,
    *,
    nation=60,
    nation_file="mid_ulm",
    referee=50,
    beliefs=None,
):
    from dominions.agent import dot
    from dominions.agent.coordinator import TurnNotSubmitted
    from dominions.arena.diary import plain
    from dominions.arena.teacher_query import query
    from dominions.gym.env import NativeEngine
    from dominions.gym.gym_env import DominionsGymEnv

    game = Path(game).resolve()
    out = Path(out).resolve()
    engine = Path(engine).resolve()
    if out == game or game in out.parents:
        raise ValueError("output must be outside source game")
    out.mkdir(parents=True, exist_ok=False)
    source = archive_sources(
        out, {"resolver": game / "ftherlnd", "player_turn": game / f"{nation_file}.trn"}
    )
    learner = out / "learner" / game.name
    shutil.copytree(game, learner)
    store = out / "learner-beliefs.sqlite3"
    if beliefs:
        # SQLite backup includes committed WAL contents without copying a live DB unsafely.
        import sqlite3

        with (
            sqlite3.connect(f"file:{Path(beliefs).resolve()}?mode=ro", uri=True) as src,
            sqlite3.connect(store) as dst,
        ):
            src.backup(dst)
    env = DominionsGymEnv(
        learner,
        nation_file=nation_file,
        gamedata_db=gamedata,
        in_place=True,
        engine=NativeEngine(install_dir=engine.parent, binary=engine.name),
    )
    captured = {}
    try:
        env.reset()
        co = dot.compose(dot.load(coordinate), env, store_path=store, gamedata_db=Path(gamedata))

        def stop(obs, ctx, synthesis):
            captured.update(
                observation=plain(obs),
                orders=plain(synthesis.applied),
                rejected=plain(synthesis.rejected),
            )
            return False

        try:
            co.play_turn(before_submit=stop)
        except TurnNotSubmitted:
            pass
        if not captured:
            raise ValueError("harness did not reach before-host capture")
        if captured["observation"]["nation_id"] != nation:
            raise ValueError("harness and teacher seats differ")
        if (
            hashlib.sha256((learner / "ftherlnd").read_bytes()).hexdigest()
            != source["sources"]["resolver"]["sha256"]
        ):
            raise ValueError("harness resolver changed before comparison")
        evidence = archive_sources(out, {"harness_orders": learner / f"{nation_file}.2h"})
        from dominions.arena.order_snapshot import snapshot
        from dominions.formats.decode_2h import hp_by_type_from_db

        captured["serialized_orders"] = snapshot(
            (learner / f"{nation_file}.2h").read_bytes(),
            hp_by_type_from_db(Path(gamedata)),
            nation=nation,
        )
    finally:
        env.close()
    (out / "harness.json").write_text(json.dumps(captured, indent=2))
    teacher = query(
        game,
        out / "teacher",
        engine,
        Path(gamedata),
        nation=nation,
        nation_file=nation_file,
        referee=referee,
    )
    report = compare(captured["orders"], teacher["pairs"])
    report.update(
        schema=1,
        source=source,
        harness_source=evidence,
        coordinate=coordinate,
        teacher_advanced=teacher["advanced"],
        harness_hosted=False,
        harness_memory="copied belief store" if beliefs else "fresh belief store",
        teacher_intervention=teacher["intervention"],
    )
    for key, file in [("resolver", "ftherlnd"), ("player_turn", f"{nation_file}.trn")]:
        if (
            hashlib.sha256((game / file).read_bytes()).hexdigest()
            != source["sources"][key]["sha256"]
        ):
            raise ValueError("source game changed during paired query")
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("game", "out", "engine", "gamedata", "coordinate"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--nation", type=int, default=60)
    p.add_argument("--nation-file", default="mid_ulm")
    p.add_argument("--referee", type=int, required=True)
    p.add_argument("--beliefs")
    r = run(**vars(p.parse_args()))
    print(
        json.dumps(
            {
                "comparisons": len(r["comparisons"]),
                "harness_hosted": r["harness_hosted"],
                "teacher_advanced": r["teacher_advanced"],
            }
        )
    )


if __name__ == "__main__":
    main()
