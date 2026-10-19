"""The TEACHER: the engine's own AI playing OUR seat, OUR god, on the SAME board -- and the
distance between a harness game and that AI game, which is the behavioural-cloning ruler
(user 2026-09-05: "develop and match dials using behavioral cloning of the in-game AI").

How: `arena/runner` already hands our seat to the AI (`seat_ai`) with the island opponent
as the holding human seat (`referee`), on a clone of the cached warm game -- the very board
the harness played (same spec, same god file -> same cache key). One such game per board
gives the AI's per-turn curve: provinces, forts, income, research, army, dominion. A harness
game on that board is then scored by how far its curve sits from the AI's, turn by turn.
Lower is better; the gate maximises `-distance`.

    python -m dominions.arena.teacher curves --parent-batch <harness work dir> --out teacher_curves.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

METRICS = ("Provinces", "Forts", "Income", "Research", "Army Size", "Dominion")
#: One point of distance per province and per fort; a hundred gold of income, ten research
#: points, twenty soldiers and one candle each count one point -- the same weights the
#: total-score reward uses, so the two rulers speak the same units.
WEIGHTS = {
    "Provinces": 1.0,
    "Forts": 1.0,
    "Income": 0.01,
    "Research": 0.1,
    "Army Size": 0.05,
    "Dominion": 1.0,
}


def _board_key(name: str) -> str:
    return re.sub(r"\D", "", name) or name


def teacher_job(
    board: str,
    game_kw: dict,
    pretender_file: Path,
    gamedata_db: Path,
    turns: int,
    referee: str | None = None,
    level: str = "normal",
    capture: bool = False,
    engine: Path | None = None,
):
    from dominions.arena import game_factory as gf
    from dominions.arena.runner import JobSpec

    engine = Path(engine or gf.DEFAULT_ENGINE_BINARY)
    opponents = [n for n, _ in game_kw["opponents"]]
    # The lowest nation record is untagged and cannot be control-swapped by
    # the current decoder. Choose the highest-id existing opponent.
    referee = referee or max(opponents, key=gf._nation_id)
    if referee not in opponents:
        raise ValueError("teacher referee must be an existing opponent")
    return JobSpec(
        name=f"teacher_{board}",
        game=gf.GameSpec(**{**game_kw, "name": board}),
        pretender_file=Path(pretender_file),
        pretender_spec=None,
        template=None,
        gamedata_db=Path(gamedata_db),
        games=1,
        turns=turns,
        workers=1,
        metrics=METRICS,
        seat_ai=level,
        referee=referee,
        capture=capture,
        keep_games=False,
        engine_install_dir=engine.parent,
        engine_binary=engine.name,
    )


def _one(args):
    (
        board,
        game_kw,
        pretender_file,
        gamedata_db,
        turns,
        work_root,
        cache_root,
        port,
        capture,
        engine,
    ) = args
    from dominions.arena import runner

    job = teacher_job(
        board, game_kw, pretender_file, gamedata_db, turns, capture=capture, engine=Path(engine)
    )
    try:
        runner.run_job(job, Path(work_root), Path(cache_root), build_port=port)
    except Exception as exc:  # noqa: BLE001 -- one board's failure is a row, the batch continues loudly
        return board, {"error": repr(exc)[:300]}
    summary = json.loads((Path(work_root) / job.name / "summary.json").read_text())
    if summary.get("errors") or not summary.get("turns_hosted"):
        return board, {"error": summary.get("errors") or ["teacher produced no hosted turns"]}
    rows = [
        json.loads(line)
        for line in (Path(work_root) / job.name / "results.jsonl").read_text().splitlines()
    ]
    return board, {
        "turns": [{"turn": r.get("turn"), **{m: r.get(m) for m in METRICS}} for r in rows]
    }


def curves(
    parent_batch: Path | None,
    out: Path,
    *,
    turns: int = 200,
    workers: int = 12,
    boards: list[str] | None = None,
    cache_root: Path | None = None,
    pretender: Path | None = None,
    capture: bool = False,
    cataclysm: int = 0,
    engine: Path | None = None,
    opponent_selection: str = "fixed",
    lineup_seed: int = 0,
    sampling_split: str = "train",
    ai_difficulty: str = "easy",
) -> dict:
    """The AI's curve per board. Boards are drawn from `cache_root` (a board absent there is
    BUILT into it, on its own port) -- the SAME shared cache every batch plays from, because
    board creation is not deterministic (2026-09-05). `parent_batch` supplies the cache and
    god file when they are not given."""
    if parent_batch is not None:
        parent_batch = Path(parent_batch)
        cache_root = cache_root or parent_batch / "cache"
        pretender = pretender or next(parent_batch.glob("g*/lobby/pretender.2h"))
    cache_root, pretender = Path(cache_root), Path(pretender)
    if opponent_selection not in ("fixed", "random"):
        raise ValueError("unknown opponent selection")
    if opponent_selection == "random":
        cache_root = cache_root / "random-ma-v1" / sampling_split / str(lineup_seed)
    cache_root.mkdir(parents=True, exist_ok=True)
    keys = [p for p in cache_root.iterdir() if p.is_dir()]
    found = sorted(
        {g.name for k in keys for g in k.iterdir() if g.is_dir() and re.fullmatch(r"h\d+", g.name)}
    )
    boards = boards or found
    from dominions.arena import benchmark, harness_play

    config = benchmark.settings()
    extra = benchmark.engine_args(cataclysm)
    game_kw = {
        "map_file": str(benchmark.map_path()),
        "seat_nation": config["seat"],
        "opponents": tuple(tuple(pair) for pair in config["opponents"]),
        "era": config["era"],
        "indepstr": config["indepstr"],
        "magicsites": config["magicsites"],
        "extra_args": tuple(extra),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".sampling.json").write_text(json.dumps({
        "selection": opponent_selection, "seed": lineup_seed, "split": sampling_split,
        "difficulty": ai_difficulty if opponent_selection == "random" else "benchmark",
        "cache_root": str(cache_root), "boards": boards,
    }, indent=2))
    work_root = out.parent / "teacher_work"
    jobs = [
        (
            b,
            {**game_kw, "opponents": benchmark.random_opponents(ai_difficulty, seed=lineup_seed,
                game_index=int(b.removeprefix("h")), split=sampling_split)}
                if opponent_selection == "random" else game_kw,
            str(pretender),
            str(harness_play.GAMEDATA),
            turns,
            str(work_root),
            str(cache_root),
            17700 + i,
            capture,
            str(engine or harness_play.gf.DEFAULT_ENGINE_BINARY),
        )
        for i, b in enumerate(boards)
    ]
    result = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for board, curve in pool.map(_one, jobs):
            result[_board_key(board)] = curve
            print(
                json.dumps(
                    {
                        "board": board,
                        "turns": len(curve.get("turns", [])),
                        "error": curve.get("error"),
                    }
                ),
                flush=True,
            )
    out.write_text(json.dumps(result, indent=1))
    return result


#: `scores.html` sections -> the flat keys a harness row uses for OUR nation.
SECTION_KEYS = {
    "Provinces": "provinces",
    "Forts": "forts",
    "Income": "income",
    "Gem Income": "gem_income",
    "Research": "research",
    "Dominion": "dominion",
    "Army Size": "army_size",
    "Victory Points": "victory_points",
}


def our_scores(raw: dict, nation_name: str = "Ulm") -> dict:
    """One nation's numbers from a raw score page ({section: {nation: value}}); a row that is
    already flat ({"provinces": ...}) passes through. Measured 2026-09-05: the harness rows
    carried the whole page, so `forts_by_turn` read None all night and the fort half of the
    turn-12 milestone was never scored."""
    if not raw:
        return {}
    if any(k in raw for k in SECTION_KEYS):
        return {flat: (raw.get(sec) or {}).get(nation_name) for sec, flat in SECTION_KEYS.items()}
    return raw


def distance(harness_result: dict, teacher_curve: dict, nation_name: str = "Ulm") -> float | None:
    """Mean per-turn weighted gap between a harness game and the AI's game on the same board.
    Uses every metric the harness row carries per turn (`scores_by_turn`), else provinces and
    forts only. None when the teacher has no curve for the board."""
    tt = teacher_curve.get("turns") if teacher_curve else None
    if not tt:
        return None
    by_turn = {int(r["turn"]): r for r in tt if r.get("turn") is not None}
    sbt = harness_result.get("scores_by_turn")
    pb, fb = (
        harness_result.get("provinces_by_turn") or [],
        harness_result.get("forts_by_turn") or [],
    )
    gaps = []
    n = max(len(pb), len(sbt or []))
    for i in range(n):
        t = i + 1
        teach = by_turn.get(t)
        if teach is None:
            continue
        if sbt and i < len(sbt) and sbt[i]:
            flat = our_scores(sbt[i], nation_name)
            ours = {
                "Provinces": flat.get("provinces"),
                "Forts": flat.get("forts"),
                "Income": flat.get("income"),
                "Research": flat.get("research"),
                "Army Size": flat.get("army_size"),
                "Dominion": flat.get("dominion"),
            }
        else:
            ours = {
                "Provinces": pb[i] if i < len(pb) else None,
                "Forts": fb[i] if i < len(fb) else None,
            }
        gap = 0.0
        for m, w in WEIGHTS.items():
            if ours.get(m) is None or teach.get(m) is None:
                continue
            gap += w * abs(float(ours[m]) - float(teach[m]))
        gaps.append(gap)
    # a game that died before the teacher's last turn keeps paying for the turns it missed
    last = by_turn.get(max(by_turn)) if by_turn else None
    for t in range(n + 1, max(by_turn) + 1 if by_turn else 0):
        teach = by_turn.get(t) or last
        gaps.append(sum(w * float(teach.get(m) or 0) for m, w in WEIGHTS.items()))
    return sum(gaps) / len(gaps) if gaps else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("curves")
    s.add_argument("--parent-batch", type=Path, default=None)
    s.add_argument("--cache-root", type=Path, default=None)
    s.add_argument("--pretender", type=Path, default=None)
    s.add_argument(
        "--boards",
        type=int,
        default=0,
        help="build/play boards h000..h{N-1} (0 = whatever the cache holds)",
    )
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--opponent-selection", choices=("random", "fixed"), default="random")
    s.add_argument("--lineup-seed", type=int, default=0)
    s.add_argument("--sampling-split", choices=("train", "validation", "test"), default="train")
    s.add_argument("--ai-difficulty", choices=("easy", "normal", "difficult", "mighty", "master", "impossible"), default="easy")
    s.add_argument("--turns", type=int, default=200)
    s.add_argument(
        "--cataclysm",
        type=int,
        default=0,
        help="the engine's end-game from this turn (0 = off); the same recipe harness_play builds",
    )
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--engine", type=Path)
    s.add_argument(
        "--capture",
        action="store_true",
        help="keep god-view outcome tables; these are inferred transitions, not issued-action cloning labels",
    )
    a = ap.parse_args(argv)
    if a.cmd == "curves":
        boards = [f"h{i:03d}" for i in range(a.boards)] if a.boards else None
        r = curves(
            a.parent_batch,
            a.out,
            turns=a.turns,
            workers=a.workers,
            boards=boards,
            cataclysm=a.cataclysm,
            cache_root=a.cache_root,
            pretender=a.pretender,
            capture=a.capture,
            engine=a.engine,
            opponent_selection=a.opponent_selection,
            lineup_seed=a.lineup_seed,
            sampling_split=a.sampling_split,
            ai_difficulty=a.ai_difficulty,
        )
        ok = sum(1 for v in r.values() if "turns" in v)
        print(f"teacher curves: {ok}/{len(r)} boards -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
