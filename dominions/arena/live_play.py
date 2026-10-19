"""LIVE play: the harness plays its nation inside a game a person is ALSO playing from the real
client.

The game folder belongs to a `dom6_mac --tcpserver` started with SERVER_FLAGS: quick host OFF
and no timer, so the server NEVER hosts on its own. With quick host on, a sealed `.2h` counts
as "turn done" and the server auto-hosts. A reviewed game hosts only when the person forces it.
ONE seat, shared: each turn the harness observes, decides, writes and seals Ulm's orders IN the
server's folder (`DominionsGymEnv(in_place=True)`, `ServerEngine`) and appends the turn's review
text (what it saw, decided and why -- `observed_play.review_text`) to `<work>/transcript.md`.
The person then connects from the Steam client as Ulm (Network -> Connect to the server address
and port), opens the turn with the harness's orders already in it, reviews or changes them, and
ends the turn. ENDING THE TURN IS THE CLOCK: `ReviewedEngine` (on `touch <work>/host_now`) stops
the server, hosts the turn once with the same engine (the force-host a person would do with the
master password), restarts the server and the harness writes the next turn. The client shows a
disconnect while the turn hosts; connect again to open the new turn. `--serve` starts the server
itself with those flags; a server started by hand with quick host on is the defect above. The
client's upload is not the trigger: it also fires when the person leaves the turn unfinished.

    python -m dominions.arena.live_play --game-dir ~/.dominions6/savedgames/live1 --work <dir>

`--advised` swaps the strategy lane for the local-model adviser (LIVE play only; never the
training path).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dominions.agent import dot as dotmod
from dominions.agent import human_correction
from dominions.arena import game_factory as gf
from dominions.arena.harness_play import GAMEDATA
from dominions.arena.observed_play import review_text
from dominions.gym import env as env_mod
from dominions.gym import gym_env as dom_gym_env

#: Quick host OFF, no timer: only a forced host (master password from the client) advances the game.
SERVER_FLAGS = ["--textonly", "--nosteam", "--nowarnend", "--noquickhost"]


def start_server(game_dir: Path, port: int, master_password: str, log: Path,
                 engine: Path = gf.DEFAULT_ENGINE_BINARY):
    """Start the engine as the live game's server, from the save root, and return the process."""
    import subprocess
    game_dir = Path(game_dir)
    cmd = [str(engine), *SERVER_FLAGS, "--tcpserver", "--port", str(port), "--masterpass", master_password, game_dir.name]
    return subprocess.Popen(cmd, cwd=game_dir.parents[1], stdout=log.open("ab"), stderr=subprocess.STDOUT)


class ServerControl:
    """The live server as something the runner can stop for a host and start again."""

    def __init__(self, game_dir: Path, port: int, master_password: str, log: Path):
        self.game_dir, self.port, self.master_password, self.log = Path(game_dir), port, master_password, log
        self.process = None

    def start(self) -> None:
        self.process = start_server(self.game_dir, self.port, self.master_password, self.log)

    def stop(self) -> None:
        if self.process is not None:
            self.process.terminate()
            self.process.wait(timeout=30)
            self.process = None


class ReviewedEngine(env_mod.ServerEngine):
    """Force the host when the person ends the turn -- LIVE (observed) play only.

    The harness's sealed orders file is the baseline; the client uploads the person's file over
    it when the turn is ended. Bytes changed = the turn is done: stop the server, host once with
    the engine (`NativeEngine`, the mac binary, in the server's own folder), start the server
    again. A turn the person forces from the client (the `.trn` advances first) still counts."""

    def __init__(self, server: ServerControl, nation_file: str, work: Path, engine: Path = gf.DEFAULT_ENGINE_BINARY):
        self.server, self.nation_file = server, nation_file
        #: `(proposed bytes, submitted bytes) -> None`, set by `play_live` once the belief
        #: store exists: the DAgger capture (`agent/human_correction.py`). Left None the
        #: engine still hosts -- it simply keeps no record of what the person corrected.
        self.on_orders_submitted = None
        #: the person's word (user 2026-09-05: "I just inform you I have submitted and you run the
        #: turn"): `touch <work>/host_now` hosts the turn. The client's upload no longer does --
        #: it also fires when the person leaves the turn unfinished.
        self.trigger = Path(work) / "host_now"
        self.native = env_mod.NativeEngine(install_dir=Path(engine).parent, binary=Path(engine).name)

    def host(self, game_dir: Path, timeout: float | None = None) -> None:
        game_dir = Path(game_dir)
        orders = game_dir / f"{self.nation_file}.2h"
        written = orders.read_bytes() if orders.exists() else b""
        before = env_mod._turns_on_disk(game_dir)
        t0 = time.time()
        self.trigger.unlink(missing_ok=True)                      # a stale word from before this turn
        print(f"[live] orders submitted; waiting for the person's word (touch {self.trigger}) ...", flush=True)
        while time.time() - t0 < (timeout or self.timeout):
            now = env_mod._turns_on_disk(game_dir)
            if any(now.get(k, -1) > v for k, v in before.items()) or (set(now) - set(before)):
                return                                            # forced from the client: done
            if self.trigger.exists():
                self.trigger.unlink(missing_ok=True)
                current = orders.read_bytes() if orders.exists() else b""
                print(f"[live] the person says the turn is submitted (orders file {len(current)} bytes, harness wrote {len(written)}): forcing the host", flush=True)
                if self.on_orders_submitted is not None:
                    # BEFORE the host: this is the only moment both files exist. The DAgger
                    # pair is the person's correction of THIS proposal, and hosting
                    # overwrites it.
                    self.on_orders_submitted(written, current)
                self.server.stop()
                try:
                    self.native.host(game_dir)
                finally:
                    self.server.start()
                print("[live] hosted; the server is up again -- connect the client to open the new turn", flush=True)
                return
            time.sleep(self.poll_seconds)
        raise env_mod.HostFailed(f"no word from the person within {timeout or self.timeout:.0f}s")


def play_live(coordinate: str | None, game_dir: Path, *, work: Path, nation_file: str = "mid_ulm",
              turns: int = 60, advised: bool = False, gamedata_db: Path = GAMEDATA,
              server: ServerControl | None = None) -> dict:
    d = dotmod.load(coordinate) if coordinate else dotmod.latest()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    transcript = work / "transcript.md"
    reviewed = ReviewedEngine(server, nation_file, work) if server else None
    env = dom_gym_env.DominionsGymEnv(Path(game_dir), nation_file=nation_file, max_turns=turns,
                                      engine=reviewed or env_mod.ServerEngine(),
                                      gamedata_db=gamedata_db, in_place=True)
    env.reset(seed=1)
    co = dotmod.compose(d, env, store_path=work / "beliefs.sqlite3", gamedata_db=gamedata_db, advised=advised)
    if reviewed is not None:
        # DAgger capture: what the person changed about the harness's own orders, written
        # to `human_correction` in this game's belief store (agent/human_correction.py).
        def _capture(proposed: bytes, submitted: bytes) -> None:
            n = human_correction.capture(co.store, proposed, submitted, gamedata_db=gamedata_db)
            print(f"[live] human_correction: {n} decision rows written", flush=True)

        reviewed.on_orders_submitted = _capture

    def before_submit(observation, ctx, synthesis_result):
        text = review_text(observation, ctx, synthesis_result, co.store)
        with transcript.open("a") as fh:
            fh.write(f"\n\n# Turn {observation.turn}  ({time.strftime('%H:%M:%S')})\n\n{text}\n")
        print(text, flush=True)
        return True

    rows = []
    terminated = truncated = False
    print(f"[live] {d.coordinate} plays {nation_file} in {game_dir}; transcript {transcript}", flush=True)
    while not (terminated or truncated):
        _, reward, terminated, truncated, info = co.play_turn(before_submit=before_submit)
        syn = info["synthesis"]
        obs = env._env.observe()
        rows.append({"turn": obs.turn, "reward": reward, "applied": len(syn.applied), "rejected": len(syn.rejected)})
        (work / "summary.json").write_text(json.dumps({"coordinate": d.coordinate, "turns": rows}, indent=1))
    return {"coordinate": d.coordinate, "turns": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game-dir", type=Path, required=True, help="the running server's game folder")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--coordinate", default=None, help="dot coordinate (default: the latest promoted)")
    ap.add_argument("--nation-file", default="mid_ulm")
    ap.add_argument("--turns", type=int, default=60)
    ap.add_argument("--advised", action="store_true", help="local-model adviser on the strategy lane (live play only)")
    ap.add_argument("--serve", type=int, default=None, metavar="PORT", help="also start the server on this port (quick host OFF)")
    ap.add_argument("--master-password", default=os.environ.get("DOM6_MASTER_PASSWORD"),
                    help="master password for the server (required; set via DOM6_MASTER_PASSWORD env var or this flag)")
    a = ap.parse_args(argv)
    if a.serve is not None and not a.master_password:
        ap.error("--master-password is required when using --serve (or set DOM6_MASTER_PASSWORD env var)")
    server = ServerControl(a.game_dir, a.serve, a.master_password, a.work / "server.log") if a.serve else None
    if server is not None:
        server.start()
    try:
        play_live(a.coordinate, a.game_dir, work=a.work, nation_file=a.nation_file, turns=a.turns, advised=a.advised,
                  server=server)
    finally:
        if server is not None:
            server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
