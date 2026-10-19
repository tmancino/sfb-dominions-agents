#!/usr/bin/env python3
"""OBSERVED mode: one game, one turn at a time, paused for review before anything is sent.

Plain English. The harness normally decides a turn and submits it in the same breath, and you
read what happened afterwards. In observed mode the agent does everything except commit: it
perceives, updates its beliefs, runs every lane, and WRITES the orders into the orders file --
then stops. You see the situation in sentences, what each sub-agent decided and why, and the
exact orders that would be submitted. Press return and the turn is sealed and hosted; press `q`
and nothing is sent, the game stays exactly where it was.

Nothing here is a simulation of the real loop -- it IS the real loop, with a hook between
writing the orders and sealing them (`Coordinator.play_turn(before_submit=...)`). What you
approve is byte-for-byte what the engine receives.

    python arena/observed_play.py --coordinate dominions_ulm_ma.2 --work /tmp/observed

Each turn is also written to `<work>/turn_<NN>.md`, so a review can be read later or handed to
a model; `--auto` runs without pausing and just writes those files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dominions.agent import briefing, lobby
from dominions.agent import dot as dotmod
from dominions.agent.coordinator import TurnNotSubmitted
from dominions.arena import game_factory as gf
from dominions.formats import seal_2h
from dominions.gym import env as env_mod
from dominions.gym import gym_env as dom_gym_env

GAMEDATA = Path(__file__).resolve().parents[1] / "gamedata" / "gamedata.sqlite3"


class NoReviewer(RuntimeError):
    """Observed mode asked a person and nobody was there. The gate FAILS CLOSED: nothing is sent."""


PROMPT = "\n[enter] submit this turn   [q] stop without submitting"


def reviewer_verdict(stdin=None, *, stream=None) -> bool:
    """True = submit, False = stop. Raises NoReviewer when stdin is not an interactive terminal or
    returns EOF -- a review gate that treats "nobody answered" as "yes" is not a gate. Measured
    2026-09-13: harness_play ran observed games in a multiprocessing worker, whose stdin is EOF,
    so `'' != 'q'` submitted every turn without anyone reading it."""
    stdin = sys.stdin if stdin is None else stdin
    if not getattr(stdin, "isatty", lambda: False)():
        raise NoReviewer("observed mode needs an interactive terminal: stdin is not a TTY "
                         "(a background job, a pipe, or a worker process). Nothing was submitted.")
    print(PROMPT, file=stream or sys.stdout, flush=True)
    line = stdin.readline()
    if line == "":
        raise NoReviewer("observed mode: stdin closed (EOF) before an answer. Nothing was submitted.")
    return line.strip().lower() != "q"


def review_text(observation, ctx, synthesis_result, store) -> str:
    """What a reviewer reads before deciding: the situation, the reasoning, the orders."""
    lines = [f"# Turn {observation.turn}", "", briefing.to_prompt(observation, store, observation.turn), ""]
    lines.append("## What each sub-agent decided, and why")
    for lane, result in ctx.lane_results.items():
        if lane.value == "synthesis":
            continue
        top = result.proposal.top if result.proposal else None
        lines.append(f"\n### {lane.value} ({result.decider})")
        if result.proposal and result.proposal.summary:
            lines.append(result.proposal.summary)
        for reason in (top.trace if top else [])[:14]:
            lines.append(f"- **{reason.step}**: {reason.saw} -> {reason.concluded}")
        others = (result.proposal.alternatives[1:] if result.proposal else [])[:3]
        for alternative in others:
            lines.append(f"- (not chosen) {alternative.plan}")
    lines += ["", "## Orders that WILL be submitted", ""]
    if not synthesis_result.applied:
        lines.append("- none: this turn is a hold")
    for order in synthesis_result.applied:
        lines.append(f"- `{order.method}` commander {order.commander_iid} {order.args}")
    if synthesis_result.rejected:
        lines += ["", "## Orders refused by the writers", ""]
        for order, why in synthesis_result.rejected:
            lines.append(f"- `{order.method}` commander {order.commander_iid} {order.args} -- {why}")
    return "\n".join(lines)


def play(coordinate: str, game: gf.GameSpec, *, work: Path, cache_root: Path, gamedata_db: Path,
         engine: Path = gf.DEFAULT_ENGINE_BINARY, turns: int = 60, port: int = 16640,
         auto: bool = False, stream=sys.stdout) -> dict:
    """Play one game in observed mode. Returns a summary like `harness_play.play_game`'s."""
    from dominions.agent.beliefs import BeliefStore
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    dot = dotmod.load(coordinate)
    store = BeliefStore(work / "beliefs.sqlite3")
    entered = lobby.enter(dot, game, work=work / "lobby", cache_root=cache_root, gamedata_db=gamedata_db,
                          engine=engine, store=store, port=port, birth={"headless": True})
    env = dom_gym_env.DominionsGymEnv(
        entered.game_dir, nation_file=entered.seat.nation_file, max_turns=turns,
        engine=env_mod.DockerEngine(install_dir=engine.parent), gamedata_db=gamedata_db)
    env.reset(seed=1)
    coordinator = dotmod.compose(dot, env, store_path=work / "beliefs.sqlite3", gamedata_db=gamedata_db)

    played, stopped = 0, None
    terminated = truncated = False
    while not (terminated or truncated):
        def review(observation, ctx, synthesis_result):
            text = review_text(observation, ctx, synthesis_result, coordinator.store)
            (work / f"turn_{observation.turn:02d}.md").write_text(text)
            print(text, file=stream)
            if auto:
                return True
            return reviewer_verdict(stream=stream)
        try:
            _, _, terminated, truncated, _ = coordinator.play_turn(before_submit=review)
        except TurnNotSubmitted as exc:
            # SAVE THE TURN, MARKED UNFINISHED -- what the client's own
            # Options -> "Save game and quit" writes: every order present, the seal valid, the
            # turn not offered as complete (formats/seal_2h.mark_unfinished).
            orders = Path(env._env.game_dir) / f"{entered.seat.nation_file}.2h"
            orders.write_bytes(seal_2h.mark_unfinished(orders.read_bytes()))
            stopped = (f"turn {exc.turn} was reviewed and NOT submitted; the orders are saved in "
                       f"{orders} and marked unfinished")
            print(stopped, file=stream)
            break
        played += 1
    summary = {"coordinate": coordinate, "turns": played, "stopped": stopped,
               "game_dir": str(env._work_dir), "reviews": sorted(p.name for p in work.glob("turn_*.md"))}
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    env._cleanup_work_dir = lambda: None
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--coordinate", required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--turns", type=int, default=60)
    ap.add_argument("--map", type=Path, default=Path.home() / ".dominions6/maps/te_referee_20t/te_referee_20t.map")
    ap.add_argument("--gamedata", type=Path, default=GAMEDATA)
    ap.add_argument("--auto", action="store_true", help="write the reviews but do not pause")
    a = ap.parse_args(argv)
    game = gf.GameSpec(map_file=a.map, seat_nation="mid_ulm", era=2, name="observed",
                       opponents=(("mid_marignon", "normal"), ("mid_pythium", "normal"),
                                  ("mid_arcoscephale", "normal"), ("mid_phlegra", "normal")))
    summary = play(a.coordinate, game, work=a.work, cache_root=a.work / "cache", gamedata_db=a.gamedata,
                   turns=a.turns, auto=a.auto)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
