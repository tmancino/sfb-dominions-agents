#!/usr/bin/env python3
"""A stepping environment over REAL hosted Dominions 6 turns.

The point of this file is to join four things that already work into one loop an RL
or search agent can drive:

- **observe** — `formats/state_reader.read_state` reads a nation's fog-limited `.trn`
  plus the engine's god-view dumps into one structured dict. Honest and offline.
- **act** — the full decoded order set is exposed as `DominionsEnv` methods (move,
  sneak, cast_ritual, forge_item, build/demolish, recruit-time battle setup, army
  re-grouping, research priority, send gold, equip), plus `set_map_order` reaching
  every code in `decode_2h.MOVE_ORDERS`, and an enumerable `ACTION_SPACE` descriptor
  for a masked policy head. Each writes bytes into the `.2h` exactly as the client
  would; illegal orders are safe no-ops on the engine (documents/order-legality.md).
  Deterministic and offline.
- **seal** — the `.2h` carries a whole-file checksum the host enforces, and only the
  client can currently produce it (documents/2h-format.md). So sealing is the one
  live dependency, and it is injected: the real `ClientSealer` drives the GUI
  container, and a test passes a sealer that does nothing.
- **step** — the engine hosts a turn with `dom6_amd64 --scoredump --statfile --host <game>`, generating the
  AI nations' orders and resolving everything, then writes the next `.trn` and dumps.

Everything except the two engine touches (seal, host) is pure and unit-tested. The
engine touches are `Protocol`s, so the loop runs against fakes in CI and against
Docker in the lab. Nothing here opens a window or needs a GPU.

Design note: this environment does NOT decide moves. It gives an agent an observation
and takes an action; the policy is the caller's. Reward is the change in a god-view
score for the controlled nation between turns — a shaping signal, not a fair
observation, which is exactly what score dumps are for.

Per-turn rebuild — why turn 2's orders used to vanish: every hosted turn writes a NEW
`.trn` carrying the game's current state, but the nation's `.2h` (where orders are
written) is whatever was left on disk from writing the LAST turn's orders — stamped
with LAST turn's turn number and stardate. The host checks that stamp and silently
drops an order file that does not match the game's current turn ("from an alternate
universe"); it does not error, it just holds. So turn 1's orders hosted fine and every
later turn's orders were written, "succeeded", and were then thrown away at host time.
`DominionsEnv.begin_turn()` is the fix: before any order is written it rebuilds a
fresh `.2h` from the CURRENT `.trn` with `formats/reconstruct_2h.reconstruct` (which
refreshes the turn number and stardate) and wipes the order region — reconstruct
otherwise carries the PREVIOUS turn's orders forward unedited — back to a clean hold,
so an untouched rebuild hosts as a pure hold and a policy's orders land on a base the
host will actually honour. It is called lazily and is idempotent per turn.

`reconstruct_2h`'s own stardate copy turned out to be right only on the ONE turn
transition it was validated against: it reads a FIXED absolute offset out of the
`.trn`, but a `.trn`'s header is not fixed length turn to turn (measured: an 8-byte
shift appeared between two real consecutive turns of the capture game, most likely a
variable-length embedded event message) — so on a second rebuilt turn it can copy the
wrong four bytes, which seals fine and passes `--verify` but still gets silently
rejected at host time as "from an alternate universe". `_fix_stardate` (below)
corrects it structurally, without touching `reconstruct_2h.py`: see its docstring.
This is what made the two-turn proof (`test_two_acting_turns_both_execute_on_a_real_host`)
fail before it was found, and pass once it was.

Nation scope: `reconstruct_2h` is Ulm-scoped (nation 60) today — its anchors were
derived and validated only against Ulm captures. `DominionsEnv.nation_id` defaults to
60 to match. A different nation, or a `reconstruct` failure, raises `RebuildFailed`
rather than silently hosting a stale file; `rebuild_each_turn=False` opts back into
the old edit-in-place behaviour for a caller that has its own per-turn rebuild plan
(that mode is stale from turn 2 on — a documented limitation, not a substitute fix).

Known follow-ups, not fixed here: (1) `DockerEngine.host` / `--host` can report
success (exit 0) while doing nothing — the dominions-arena skill notes this; `step()`
does not currently verify the `.trn` turn actually advanced, which would catch a
silent no-op host the way this fix catches a silent no-op order. (2) `reconstruct_2h`
generalising past Ulm to other nations is unstarted.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

from dominions.formats import (
    army_orders,
    decode_2h,
    nation_orders,
    province_orders,
    reconstruct_2h,
    seal_2h,
    state_reader,
    trn_commanders,
    trn_nation,
    trn_roster,
)

_HERE = Path(__file__).resolve().parent


class SealFailed(RuntimeError):
    """The orders file could not be sealed, so it must not be hosted."""


#: What the engine prints when it READ the orders file and threw it away. It exits 0 and
#: hosts the turn as a hold either way, so without this check every order is silently
#: lost -- measured 2026-09-03: fourteen harness turns hosted "fine" with an unsealed
#: file ("2h file for Ulm is corrupted!" at plain verbosity; "too old" for a stale one).
_ORDERS_DROPPED = ("is corrupted!", "2h file is too old", "2h file was too old", "rfh: bad header")


#: Flags every host carries. `--scoregraphs` is a HOST-TIME option ("enable score graphs during
#: play"): passing it only at game creation left the .trn's score-history block frozen at
#: index 1 for the whole game (measured 2026-09-04, batch graphs_on_pinned: belief_dominion
#: rows for turns 1-3 and nothing after). Without it every score-derived belief is blind.
HOST_FLAGS = ("-d", "--textonly", "--scoredump", "--statfile", "--statusdump", "--scoregraphs")


def _turns_on_disk(game_dir: Path) -> dict[str, int]:
    """Every `.trn` in the game dir and the turn its header claims."""
    out = {}
    for trn in sorted(Path(game_dir).glob("*.trn")):
        try:
            out[trn.name] = decode_2h.read_header(trn.read_bytes()).turn
        except Exception:                                    # noqa: BLE001 -- an unreadable file is not a turn
            continue
    return out


def _resolver_state(game_dir: Path) -> dict[str, str]:
    """Fingerprint authoritative state before a host; never supplied to a policy."""
    import hashlib
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(game_dir).iterdir()
            if p.is_file() and (p.name == "ftherlnd" or p.suffix == ".trn")}


def _require_advanced(before: dict[str, int], after: dict[str, int]) -> None:
    """A host that exits 0 has NOT proved anything: the engine hosts a hold on a bad file and
    exits clean, and a silent no-advance would hand a training run a transition that never
    happened. Every turn file present before must be exactly one turn later after."""
    if not before:
        return                                               # nothing to compare (first host)
    # A turn file that VANISHES is a seat handed to the AI (the engine writes turn files for
    # human seats only) -- the teacher run flips our seat to AI and keeps the island referee
    # human (2026-09-05). That is not a stall; a file that survives at the wrong turn is.
    survivors = {name: t for name, t in before.items() if after.get(name) is not None}
    stale = {name: (t, after[name]) for name, t in survivors.items() if after[name] != t + 1}
    if stale:
        raise HostFailed(f"the engine exited 0 but the turn did not advance by exactly one: {stale}")
    if not any(v == t + 1 for name, t in before.items() for v in [after.get(name)]) and \
            not any(v == max(before.values()) + 1 for v in after.values()):
        raise HostFailed(f"the engine exited 0 but no turn file advanced: before {before}, after {after}")


def _check_orders_honoured(output: str) -> None:
    for line in output.splitlines():
        if any(needle in line for needle in _ORDERS_DROPPED):
            raise HostFailed(f"the engine dropped the orders file and hosted a hold: {line.strip()!r}")


class GameFinished(RuntimeError):
    """The engine explicitly announced Game Over; this does not identify a winner."""


def _check_game_finished(output: str, game_dir: Path) -> None:
    if any(line.strip() == "Game Over!" for line in output.splitlines()):
        import json
        (Path(game_dir) / "terminal.json").write_text(json.dumps({
            "source": "engine stdout", "message": "Game Over!", "winner": None}))
        raise GameFinished("engine announced Game Over!")


class HostFailed(RuntimeError):
    """The engine did not host the turn."""


#: How many trailing non-blank stdout lines a host failure reports. Long enough to hold the
#: engine's own "get2h units: getting unit over unr N" naming of dead units (which `step`'s
#: retry parses back out of the message), short enough that a `-ddd` run's 25k lines do not
#: become the exception text.
_HOST_OUTPUT_TAIL = 200


def _host_failure(returncode: int, stdout: str, stderr: str) -> HostFailed:
    """The message for a non-zero host, carrying the EXIT STATUS and where the engine got to.

    The old message was `stderr or stdout`, which threw the exit status away. Measured on the
    h001 turn-83 bundle (v12 round 8): the engine SEGFAULTS (status 139 = 128 + SIGSEGV, or
    -11 natively) and prints nothing about it, while `lsb_release: not found` -- which the
    Linux binary writes to stderr on EVERY run, clean hosts included -- was the whole error
    text. So a crash was reported as a missing distro tool, and two nights of runs died on an
    unreadable message. The status is the signal; the tail of stdout is the parse step it died
    in ("get units" for that bundle), which is what actually locates the bad bytes.
    """
    import signal as _signal
    status = f"exit status {returncode}"
    signo = -returncode if returncode < 0 else (returncode - 128 if 128 < returncode < 192 else 0)
    if signo:
        try:
            status = f"killed by {_signal.Signals(signo).name} (status {returncode})"
        except ValueError:
            status = f"killed by signal {signo} (status {returncode})"
    # The tail must stay long enough to carry the lines that NAME dead units: `step`'s retry
    # reads them back out of this message with `dead_units_from_host_output`. The old message
    # was `stderr or stdout`, and the Linux binary's stderr is never empty (lsb_release), so
    # under `DockerEngine` those names never reached the retry at all.
    tail = [line for line in (stdout or "").splitlines() if line.strip()][-_HOST_OUTPUT_TAIL:]
    return HostFailed(
        f"the engine did not host: {status}; stderr: {(stderr or '').strip() or '(none)'}"
        f"; last engine output:\n" + ("\n".join(tail) or "(none)"))


#: Instance ids never reach this in a game (2,600 by turn 80); a "record" with a larger id is
#: array noise wearing our nation byte.
JUNK_ID = 65536


class RebuildFailed(RuntimeError):
    """A fresh, turn-matched `.2h` base could not be rebuilt for this nation/turn.

    Raised rather than falling back silently: hosting a stale-turn `.2h` does not
    error, it just gets ignored by the engine, which is the exact bug this file
    fixes. A failed rebuild must stop the episode, not quietly resubmit garbage.
    """


class InvalidAction(ValueError):
    """An action referenced an order code we have not decoded. The engine ignores
    illegal orders silently (documents/order-legality.md), so we refuse an unknown
    code here rather than let a policy waste a turn on a byte that means nothing."""


class Sealer(Protocol):
    """Turns an edited (unsealed) `.2h` into one the host will accept."""

    def seal(self, game_dir: Path, nation_file: str) -> None: ...


class Engine(Protocol):
    """Advances a game by one hosted turn, in place."""

    def host(self, game_dir: Path) -> None: ...


@dataclass
class DockerEngine:
    """Host a turn headlessly with `--host` in a throwaway container.

    Independent of the GUI client container: this is a fresh `docker run`, so it is
    safe to use while something else is driving the client. Needs `dom6client:local`
    and a read-only mount of the game install (for the binary and maps).
    """

    image: str = "dom6client:local"
    install_dir: Path = Path.home() / "AI" / "dominions6"
    docker: str = "docker"

    def host(self, game_dir: Path, timeout: float = 180.0) -> None:
        game_dir = Path(game_dir).resolve()
        # A rejected order (a bad parameter) makes the engine stop on a blocking error
        # dialog even under --textonly, so the process never exits. Name the container and
        # force-remove it on timeout, then FAIL LOUD -- a hang is a real signal (the order
        # was malformed), never something to wait out silently.
        name = f"dom6host_{os.getpid()}_{game_dir.name}"
        cmd = [self.docker, "run", "--rm", "--name", name, "--platform", "linux/amd64",
               "-v", f"{self.install_dir}:/game:ro",
               "-v", f"{game_dir.parent}:/saves",
               "-e", "DOM6_LOCALMAPS=/game/maps", "-e", "LIBGL_ALWAYS_SOFTWARE=1",
               self.image, "bash", "-c",
               # --statusdump too: without it the runner read a statusdump written at game CREATION
               # and called a lost game "stalled (seat status 1)" for six games running (2026-09-04).
               f"cd /game && DOM6_SAVE=/saves ./dom6_amd64 {' '.join(HOST_FLAGS)} --host {game_dir.name}"]
        before = _turns_on_disk(game_dir)
        try:
            result = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            subprocess.run([self.docker, "rm", "-f", name], capture_output=True)
            raise HostFailed(
                f"host timed out after {timeout}s -- the engine most likely rejected an order "
                f"and stopped on an error dialog. stdout={(e.stdout or b'')!r}") from e
        if result.returncode != 0:
            raise _host_failure(result.returncode, result.stdout or "", result.stderr or "")
        _check_orders_honoured((result.stdout or "") + (result.stderr or ""))
        _check_game_finished((result.stdout or "") + (result.stderr or ""), game_dir)
        _require_advanced(before, _turns_on_disk(game_dir))


#: On macOS the shipped `dom6_mac` links the Steam API: with Steam not running it prints
#: "SteamAPI_Init() failed ... did not locate a running instance of Steam" and exits non-zero,
#: killing the run (twice on 2026-09-03, mid-game). The LINUX binary has no such dependency,
#: so `DockerEngine` is the headless default for a Mac; `NativeEngine` is the fast path on a
#: Linux box, or on a Mac while Steam happens to be up.
@dataclass
class ServerEngine:
    """Host NOTHING: the game lives under a running `--tcpserver` (a LIVE game a person joins
    from the real client in non-headless mode). The harness writes its sealed orders into the
    server's own game folder; the server hosts once every human seat has ended its turn -- the
    person's turn in the client is the clock. `host` waits for the nation's next `.trn` to appear."""
    poll_seconds: float = 2.0
    timeout: float = 24 * 3600.0

    def host(self, game_dir: Path, timeout: float | None = None) -> None:
        import time
        game_dir = Path(game_dir)
        before = _turns_on_disk(game_dir)
        t0 = time.time()
        printed = False
        while time.time() - t0 < (timeout or self.timeout):
            now = _turns_on_disk(game_dir)
            if any(now.get(k, -1) > v for k, v in before.items()) or (set(now) - set(before)):
                return
            if not printed:
                print("[live] orders submitted; waiting for the server to host (the other human seat ends its turn) ...", flush=True)
                printed = True
            time.sleep(self.poll_seconds)
        raise HostFailed(f"the server did not host within {timeout or self.timeout:.0f}s")


@dataclass
class NativeEngine:
    """Host a turn using the selected native Dominions binary, without a container.

    Select dom6_mac on macOS or dom6_amd64 on compatible Linux. The macOS
    command adds --nosteam. nothread=True passes --nothread so battle hosting
    uses a single thread; callers can isolate separate games for batch work.
    This does not make source-game creation safe to parallelize: its factory
    has separate server-port and filesystem requirements. Debug output is
    opt-in teacher evidence and must never become a policy observation.
    """

    install_dir: Path = Path.home() / "AI" / "dominions6"
    binary: str = "dom6_amd64"
    nothread: bool = True
    softrender: bool = True
    debug_level: int = 0  # opt-in offline evidence; never a policy observation

    def host(self, game_dir: Path, timeout: float = 180.0) -> None:
        game_dir = Path(game_dir).resolve()
        exe = Path(self.install_dir) / self.binary
        if not exe.exists():
            raise HostFailed(f"native engine binary not found: {exe}")
        if not isinstance(self.debug_level, int) or not 0 <= self.debug_level <= 3:
            raise ValueError("debug_level must be an integer from 0 to 3")
        args = [str(exe), *HOST_FLAGS, "--nocrashbox"]
        if self.debug_level:
            args.append("-" + "d" * self.debug_level)
        if "mac" in self.binary:
            args.append("--nosteam")     # the mac binary links the Steam API; without this it exits when Steam is down
        if self.nothread:
            args.append("--nothread")
        args += ["--host", game_dir.name]
        env = dict(os.environ,
                   DOM6_SAVE=str(game_dir.parent),
                   DOM6_LOCALMAPS=str(Path(self.install_dir) / "maps"))
        if self.softrender:
            env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        before = _turns_on_disk(game_dir)
        # Keep the exact input, because a failed host may already have rewritten
        # part of the resolver state. Post-failure files alone cannot reproduce it.
        _snapshot_host_input(game_dir)
        try:
            result = subprocess.run(args, cwd=str(self.install_dir), env=env,
                                    text=True, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise HostFailed(
                f"native host timed out after {timeout}s -- the engine most likely "
                f"rejected an order and stopped on an error dialog. "
                f"stdout={(e.stdout or b'')!r}; stderr={(e.stderr or b'')!r}") from e
        if self.debug_level:
            (game_dir / "teacher_engine_debug.txt").write_text((result.stdout or "") + "\n" + (result.stderr or ""))
        output = (result.stdout or "") + (result.stderr or "")
        if "no fatherland file found" in output.lower():
            raise HostFailed(
                f"native host could not locate ftherlnd for {game_dir.name!r}; "
                "verify the master save and use a short private save-directory name "
                "(long names have caused native lookup failures). Input is preserved in host_input."
            )
        if result.returncode != 0:
            raise _host_failure(result.returncode, result.stdout or "", result.stderr or "")
        _check_orders_honoured((result.stdout or "") + (result.stderr or ""))
        _check_game_finished((result.stdout or "") + (result.stderr or ""), game_dir)
        _require_advanced(before, _turns_on_disk(game_dir))


def _snapshot_host_input(game_dir: Path) -> None:
    """Keep the latest input plus earlier attempts on the same observed turn."""
    import shutil
    inputs = game_dir / "host_input"
    history = game_dir / "host_attempts"
    if inputs.exists():
        current = {p.name: p.read_bytes() for p in game_dir.glob("*.trn")}
        prior = {p.name: p.read_bytes() for p in inputs.glob("*.trn")}
        if current and current == prior:
            history.mkdir(exist_ok=True)
            index = 1
            while (history / f"attempt_{index:03d}").exists():
                index += 1
            shutil.move(str(inputs), str(history / f"attempt_{index:03d}"))
        else:
            shutil.rmtree(inputs)
            if history.exists():
                shutil.rmtree(history)
    inputs.mkdir()
    for p in game_dir.iterdir():
        if p.is_file() and (p.name == "ftherlnd" or p.suffix in {".trn", ".2h"}):
            shutil.copy2(p, inputs / p.name)


@dataclass
class ClientSealer:
    """Seal an edited `.2h` by having the GUI client load and re-submit the turn.

    This is the ONE part of the loop that cannot run headlessly today: the host
    enforces a whole-file checksum only the client can produce (documents/2h-format.md).
    The client loads a turn-matched, hand-edited `.2h`, shows the orders, and writes a
    freshly sealed file when the turn is ended. So this drives `client/dom6_client.py`
    to open the game and end the turn, then waits for the sealed file to reappear.

    It needs the `dom6-client` container and drives a real (virtual) screen, so it is
    the one adapter with no CI coverage — the loop is tested with a fake sealer, and
    this is smoke-tested by hand in the lab. Screen coordinates are intentionally not
    hard-coded here; `client/capture.py` holds the calibrated, screen-verified click
    path, and a lab wiring should reuse it rather than duplicate fragile constants.
    """

    driver: Path = _HERE.parent / "client" / "dom6_client.py"

    def seal(self, game_dir: Path, nation_file: str) -> None:
        # The calibrated click path lives in client/capture.py; this adapter is the
        # seam an operator wires it into. Left unimplemented rather than faked so it
        # fails loud instead of silently hosting an unsealed file.
        raise SealFailed(
            "ClientSealer is the live GUI bridge and is not wired for headless CI. "
            "Drive client/capture.py's screen-verified load+End-Turn path to seal, "
            "or submit a hold (NullSealer). See documents/2h-format.md.")


class HeadlessSealer:
    """Seal an edited `.2h` with the reproduced engine checksum -- no client needed.

    The host enforces a whole-file seal and drops a tampered order; `seal_2h.seal`
    reproduces the engine\'s own checksum so a hand-written orders file is accepted and
    executed. This is what makes real-orders play fully headless (~1.3 s/turn) instead
    of driving the GUI (~40-60 s/turn). Verified end to end.
    """

    def seal(self, game_dir: Path, nation_file: str) -> None:
        path = Path(game_dir) / f"{nation_file}.2h"
        if not path.exists():
            return  # a nation that submitted no orders holds; nothing to seal
        path.write_bytes(seal_2h.seal(path.read_bytes()))


class NullSealer:
    """A sealer that does nothing — for a nation that submits no orders (a hold),
    whose existing `.trn`-derived `.2h` is already valid, and for tests."""

    def seal(self, game_dir: Path, nation_file: str) -> None:  # noqa: D102
        return None


@dataclass
class Observation:
    """One turn as the agent sees it."""

    turn: int
    nation_file: str
    units: list[dict]
    scores: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)

    @property
    def commanders(self) -> list[dict]:
        return [u for u in self.units if u.get("squad_id") is None]


#: THE ONLY RITUALS WHOSE NATIVE TARGET ARGUMENT WE HAVE WITNESSED.  A targeted
#: ritual writes a province into the `.2h`, and the byte that carries it is
#: proven for Astral Projection alone (`agent/astral_scouting.py`).  This is the
#: SINGLE source of that fact: `cast_ritual` below refuses anything else, and
#: every proposer must consult the same set before spending a mage's turn on an
#: order the writer will reject.  Across V12 rounds 24-34 the remote site-search
#: stage proposed Acashic Record/Knowledge 278 times and ALL 278 were refused
#: here -- and because the stage had already removed the mage's research order
#: to make room, those 278 mage-turns did nothing at all.
TARGETED_RITUAL_SPELL_IDS = frozenset({643})


@dataclass
class DominionsEnv:
    """Drive one nation through hosted turns of one game.

    game_dir          the save directory (mid_<nation>.trn, .2h, ftherlnd, dumps)
    gamedata_db       gamedata.sqlite3, for unit HP anchors
    nation_file       which nation this env controls, e.g. "mid_ulm"
    engine            how a turn is hosted (DockerEngine live; a fake in tests)
    sealer            how an edited .2h is sealed (ClientSealer live; NullSealer holds/tests)
    nation_id         the nation's numeric id, for `reconstruct_2h` (60 = Ulm, its only
                       validated nation today)
    rebuild_each_turn if True (default), `begin_turn()` rebuilds a fresh turn-matched
                       `.2h` before any order is written -- the multi-turn fix. If
                       False, the `.2h` is edited in place turn over turn, which is
                       only valid on the first acting turn (documented legacy mode,
                       not a substitute fix, for nations `reconstruct_2h` can't build).
    """

    game_dir: Path
    gamedata_db: Path
    nation_file: str = "mid_ulm"
    engine: Engine = field(default_factory=DockerEngine)
    sealer: Sealer = field(default_factory=NullSealer)
    nation_id: int = 60
    #: When None, derived from `nation_file` through the gamedata `nations` table
    #: (`file_name_base`), so a Pythium game never runs with Ulm's id by default.
    #: Ulm (60) stays the value only for an absent or stub gamedata (the test convention
    #: `_recruitable_units` documents); a populated table that lacks the file is an error.
    nation_name: str | None = None      # gamedata `nations.name`, derived with nation_id; locates the nation header
    game_settings: dict = field(default_factory=dict)  # immutable setup provenance supplied by runner
    rebuild_each_turn: bool = True
    _last_scores: dict = field(default_factory=dict, init=False)
    _prepared_turn: int | None = field(default=None, init=False)
    dead_units: set = field(default_factory=set, init=False)   # ids the engine has refused as "(no one)": dead, never claimed again
    unchained: list = field(default_factory=list, init=False)  # leader-type records with no .trn detail block this turn: not orderable
    stragglers: list = field(default_factory=list, init=False)  # per turn: squads no block led, whose units went back to the garrison
    _order_array_end: int | None = field(default=None, init=False, repr=False)
    _order_layout_key: tuple[int, int] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        path = Path(self.gamedata_db)
        if not path.exists() or path.stat().st_size < 100_000:
            return
        import sqlite3
        con = sqlite3.connect(str(path))
        try:
            if not con.execute("SELECT name FROM sqlite_master WHERE name = 'nations'").fetchone():
                return
            row = con.execute("SELECT id, name FROM nations WHERE file_name_base = ?", (self.nation_file,)).fetchone()
        finally:
            con.close()
        if row is None:
            raise ValueError(f"nation file {self.nation_file!r} is not in the gamedata nations table")
        self.nation_id, self.nation_name = int(row[0]), str(row[1])


    def observe(self) -> Observation:
        state = state_reader.read_state(
            Path(self.game_dir), Path(self.gamedata_db), self.nation_file)
        obs = state.get("observation", {})
        header = obs.get("header", {})
        return Observation(
            turn=header.get("turn", -1),
            nation_file=self.nation_file,
            units=obs.get("units", []),
            scores=state.get("scores", {}),
            status=state.get("status", {}),
        )

    def begin_turn(self) -> None:
        """Make sure this turn's `.2h` is a fresh, turn-matched, orders-cleared base.

        Call this before writing any order. It is called for you, lazily, by
        `set_battle_orders`; call it directly (as `run_episode` does) if you want the
        base ready before deciding what to order. It only does work once per turn —
        tracked by the `.trn`'s own turn number — so calling it again this turn is a
        cheap no-op, and `step()` clears that tracking so next turn rebuilds again.

        See the module docstring for why this exists: without it, only the FIRST
        acting turn's orders are honoured, and every later turn's orders are written
        successfully and then silently dropped by the host as stale.
        """
        trn_path = Path(self.game_dir) / f"{self.nation_file}.trn"
        turn = decode_2h.read_header(trn_path.read_bytes()).turn
        if self._prepared_turn == turn:
            return
        # A different native turn may coincidentally have the same byte length.
        # Drop the prior layout witness before rebuilding or loading its orders.
        self._order_array_end = None
        self._order_layout_key = None
        self.pending_recruitment = {"turn": turn, "sites": {}}
        if self.rebuild_each_turn:
            try:
                self._rebuild_base(trn_path)
            except (ValueError, RebuildFailed) as exc:
                reason = f"{exc} {getattr(exc, '__cause__', '') or ''}"   # RebuildFailed wraps the inner reason
                if "no unit block for the nation" not in reason:
                    raise
                # nothing of ours is listed in the turn file: no army, no orderable commander
                # (the capital fell, or the last leader died). The engine's own answer is a
                # hold; the game runs on to the elimination it is heading for. Recorded, not a
                # harness failure (6 of 12 failures a batch were this, 2026-09-05).
                path = Path(self.game_dir) / f"{self.nation_file}.2h"
                if path.exists():
                    path.unlink()
                self.held_without_units = turn
                self._prepared_turn = turn
                return
        if self.rebuild_each_turn:
            if not (Path(self.game_dir) / f"{self.nation_file}.2h").exists():
                # Reconstruction can deliberately emit a hold without a file.
                self.held_without_units = turn
                self._prepared_turn = turn
                return
            # Re-plan spending from this turn's treasury; copied province
            # records otherwise resurrect last turn's unfilled purchases.
            path = Path(self.game_dir) / f"{self.nation_file}.2h"
            marker = reconstruct_2h.nation_name_marker(self.nation_name) if self.nation_name else None
            from dominions.formats import trn_provinces
            owned = [r.province_id for r in trn_provinces.read_provinces(trn_path.read_bytes())
                     if r.owner == self.nation_id]
            from dominions.formats.recruitment_progress import pending

            self.pending_recruitment = {"turn": turn, "sites": pending(path.read_bytes(), owned, marker)}
            path.write_bytes(province_orders.clear_recruit_queues(path.read_bytes(), marker, provinces=owned))
        self._reconcile_treasury(spent=False)         # a fresh file echoes the whole treasury
        self._prepared_turn = turn

    def _reconcile_treasury(self, *, spent: bool) -> None:
        """THE TREASURY ECHO (province_orders.reconcile_treasury): the gold the client would say
        is left -- the whole treasury on a fresh file, the treasury minus everything the file
        queues before the seal. Without it the host announced the harness's every recruit as
        "an unexplainable increase of wealth ... could be caused by cheating" (2026-09-05)."""
        path = Path(self.game_dir) / f"{self.nation_file}.2h"
        trn_path = Path(self.game_dir) / f"{self.nation_file}.trn"
        if not path.exists() or not trn_path.exists():
            return
        import sqlite3 as _sql3

        from dominions.formats import province_orders as _po
        from dominions.formats import reconstruct_2h as _r
        try:
            name = _po.nation_name(Path(self.gamedata_db), self.nation_id)
        except _sql3.OperationalError:
            name = None                               # a test oracle with no nations table: the default marker
        marker = _r.nation_name_marker(name) if name else None
        hp = decode_2h.hp_by_type_from_db(Path(self.gamedata_db)) if spent else None
        try:
            data, breakdown = _po.reconcile_treasury(path.read_bytes(), trn_path.read_bytes(), self.nation_id, marker,
                                                     hp_by_type=hp, spent=spent)
        except (_po.TreasuryEchoNotFound, ValueError, LookupError, trn_nation.NotANationRecord) as e:
            # not a client-shaped file (a synthetic test file, a nation with no decoded header):
            # nothing to reconcile; recorded, and the seal/host decide the file's fate
            self.treasury_reconcile = {"skipped": str(e)[:160]}
            return
        path.write_bytes(data)
        self.treasury_reconcile = breakdown

    def validate_gold_budget(self) -> None:
        """Check combined encoded recruit/defence/build costs, not lane estimates."""
        self.treasury_reconcile = {}
        self._reconcile_treasury(spent=True)
        costs = self.treasury_reconcile
        if "total" not in costs or "treasury" not in costs:
            raise InvalidAction("cannot prove joint gold budget: " + str(costs.get("skipped", "missing treasury")))
        if costs["total"] > costs["treasury"]:
            raise InvalidAction(f"joint gold budget exceeded: {costs['total']} > {costs['treasury']}")

    def _orders_bytes(self) -> bytes:
        """This turn's orders file, or InvalidAction when the turn is a hold with no file (nothing
        of ours to order): an order then is refused and recorded, never a crashed game."""
        path = Path(self.game_dir) / f"{self.nation_file}.2h"
        if not path.exists():
            raise InvalidAction("no orders file this turn: the nation holds (nothing of ours is listed to order)")
        return path.read_bytes()

    def _snapshot_prehost(self) -> None:
        """Keep the game-state file as it was BEFORE the host: the engine rewrites `ftherlnd`
        while hosting, so a failure bundle taken afterwards no longer holds the inputs that
        failed (g003 turn 81, 2026-09-08: 'u2c: bad unr' in the batch, the saved bundle hosted
        24 of 24 times)."""
        import shutil
        src = Path(self.game_dir) / "ftherlnd"
        if src.exists():
            shutil.copy(src, Path(self.game_dir) / "ftherlnd.prehost")

    def _eliminated(self) -> bool:
        """Out of the game by the engine's own dumps -- see `eliminated_in_dumps`."""
        return eliminated_in_dumps(Path(self.game_dir), self.nation_id, self.nation_file)

    def _rebuild_base(self, trn_path: Path) -> None:
        """Rebuild `<nation_file>.2h` from the current `.trn`, cleared to a hold."""
        path = Path(self.game_dir) / f"{self.nation_file}.2h"
        trn_bytes = trn_path.read_bytes()
        # last turn's .2h supplies the header/order geometry. A HELD turn removes the orders
        # file, so the turn after a hold had no template and died on FileNotFoundError (47 of
        # 48 games, validation round 2, 2026-09-06). The template is kept beside the game as
        # `<nation>.2h.last` every time it is read, and read back from there after a hold.
        kept = Path(self.game_dir) / f"{self.nation_file}.2h.last"
        if path.exists():
            template = path.read_bytes()
            kept.write_bytes(template)
        elif kept.exists():
            template = kept.read_bytes()
        else:
            raise RebuildFailed(f"no template for the rebuild: neither {path.name} nor {kept.name} exists in the game folder")
        # A successful host can mutate the template after the decision diary.
        # Preserve exactly what reconstruction reads, including recovery edits.
        rebuild_input = Path(self.game_dir) / "rebuild_input"
        rebuild_input.mkdir(exist_ok=True)
        (rebuild_input / "input.trn").write_bytes(trn_bytes)
        (rebuild_input / "template.2h").write_bytes(template)
        (rebuild_input / "state.json").write_text(json.dumps({
            "nation_id": self.nation_id, "dead_units": sorted(self.dead_units)}, indent=2))
        hp_by_type = decode_2h.hp_by_type_from_db(Path(self.gamedata_db))
        # Use the same bounded player-snapshot reader as policy perception.
        every = trn_roster.current_records(trn_bytes, hp_by_type)
        detail_all = trn_commanders.commander_numbers(trn_bytes, hp_by_type, records=every) if every else {}
        own_ids = {r.instance_id for r in every if r.nation == self.nation_id}
        known = set(detail_all) & own_ids
        # a BLANK slot reads as id 0 -- but so does a real unit in a game whose numbering starts at
        # 0 (h005 turn 11: a Master Smith, id 0, hp 12, province 1; dropping him made the host
        # refuse the file: "getting unit over unr 0", 2026-09-05). Blank is judged by content.
        # id 0 is a blank slot, never a unit (the h005 smith with id 0 is an open case: keeping it
        # crashed the engine too); an id past JUNK_ID is array noise that happens to carry our
        # nation byte (ids 65537.. on turns where the army was gone, 2026-09-05)
        listed = [r for r in every if r.nation == self.nation_id and 0 <= r.instance_id < JUNK_ID]   # number 0 is a real unit (g005 turn 61: type 78, province 1, the client writes it)
        # the imprisoned god reads as a record at province 65529 with a garbage hit-point value
        # above its maximum; the client writes an EMPTY unit block when nothing else of ours is
        # on the map (h004 turn 16, 4,219 bytes, hosted), so such a turn is a hold for us
        # ... and a dead priest at province 3 read the same way (h016 turn 24): a record is a unit
        # only with sane hit points, the rule the roster reader itself applies
        on_map = [r for r in listed if 0 < r.current_hp < 2000]
        # named dead by the engine this game; the off-map god is unorderable and its record fails
        # the rebuilt file's own validity check (h016 turn 24)
        records = [r for r in on_map if r.instance_id not in self.dead_units]
        own = [trn_bytes[r.offset:r.offset + 173] for r in records]
        # the commanders are the units of a leader TYPE (fort leader or pretender, gamedata)
        # -- NOT every squadless unit: an unassigned recruit has no squad either, stays in
        # the garrison, takes no orders, and a block synthesised for it makes the host refuse
        # the file ("getarray: bad fsize", measured 2026-09-03 with twelve recruited War Dogs)
        leader_types = decode_2h.leader_types_from_db(Path(self.gamedata_db))
        detail = trn_commanders.commander_numbers(trn_bytes, hp_by_type, records=every)
        numbers = {iid: number for iid, (_, number, _led) in detail.items()}
        names = {iid: name for iid, (name, _n, _led) in detail.items() if name}
        squads = {iid: led for iid, (_, _n, led) in detail.items()}
        # A commander is a leader-type record THAT THE ENGINE LISTS AS A COMMANDER -- one with a
        # detail block, hence a commander number to chain its order block by. A leader-type
        # record without one is not orderable (measured 2026-09-04: a Hypaspist Commander record
        # read as ours in province 27 of a 21-province map, no block anywhere); it is skipped and
        # NAMED in `unchained` so the transcript can show it, never chained under 0.
        # ... and the list is the ENGINE's, not gamedata's: a hero by event (Heroine, type 507,
        # g005 turn 61, 2026-09-05), a summoned or hired commander, a captured one -- none is a
        # nation leader type, every one has a detail block, and the client writes each an order
        # block. Nine blocks where the engine expected ten read as "get2h units: getting unit
        # over unr 255 p0". Leader types still name the unchained: a leader record without a block.
        leaders = [r.instance_id for r in records if r.instance_id in numbers or r.type_id in leader_types]
        # a detail entry that is not a real commander -- the imprisoned god read as name '\t' with
        # number 2,571,119 (h042 turn 1, 2026-09-05) -- must not get an order block: its number
        # is packed into the block chain and the engine segfaults on it (rc -11, no message)
        def _real(iid: int) -> bool:
            n, name = numbers.get(iid), names.get(iid, "")
            return n is not None and 0 <= n < 0x10000 and trn_commanders.printable_native_name(name)
        commanders = [iid for iid in leaders if iid in numbers and _real(iid)]
        self.unchained = [iid for iid in leaders if iid not in numbers or not _real(iid)]
        if on_map:
            self._had_units = True
        if not on_map and self._eliminated():
            # the status dump's player-kind column is negative: the engine has put us out of the
            # game (-2, 21 of 48 games in one round read as "could not rebuild", 2026-09-05).
            # The game is over -- decided, not failed, and not held turn after turn
            path.unlink(missing_ok=True)
            self.game_over = self.eliminated = True
            return
        if every and not on_map and getattr(self, "_had_units", False):
            # we HAD units and the turn file now lists none of ours: no army, no orderable commander (the
            # capital fell, or the last leader died). The engine's own answer is a hold; the
            # game runs on to the elimination it is heading for. Recorded, not a failure.
            path.unlink(missing_ok=True)
            self.held_without_units = decode_2h.read_header(trn_bytes).turn
            # keep the inputs: a hold with hundreds of ours in the .trn (perception saw 303
            # units on g002 turn 79, 2026-09-06) is a listing defect, and the game folder
            # is gone by the time anyone looks
            keep = Path(self.game_dir) / f"held_turn_{self.held_without_units:03d}"
            keep.mkdir(exist_ok=True)
            (keep / "input.trn").write_bytes(trn_bytes)
            (keep / "inputs.json").write_text(json.dumps({"nation_id": self.nation_id, "every": len(every), "listed": len(listed),
                                                         "on_map": 0, "known_commanders": sorted(known)}, indent=1))
            return
        if listed and not records:
            # every listed unit is dead: no orders file is a legal hold (measured: the host
            # proceeds and the next .trn drops the dead); a file claiming them breaks the host
            path.unlink(missing_ok=True)
            return
        # THE CHAIN. Every order block is chained by the engine's commander number, read from
        # the .trn detail block (trn_commanders); a block chained under 0 is handed to another
        # nation and every order in it is ignored -- which is why no army ever left the
        # capital before 2026-09-04 while recruits went through. Real names come along too.
        try:
            fresh = reconstruct_2h.reconstruct(
                trn_bytes, template, set(hp_by_type), nation=self.nation_id, unit_records=own,
                commander_ids=commanders, nation_name=self.nation_name, names=names, numbers=numbers, squads=squads)
            from dominions.formats.current_inventory import refresh

            fresh = refresh(fresh, trn_bytes, self.gamedata_db, commanders)
        except ValueError as e:
            # SAVE EXACTLY WHAT THE REBUILD READ. Measured 2026-09-04: a turn-20 failure named
            # a 3,906-byte province section, and every copy saved BEFORE sealing showed 3,967
            # -- the live template was not the one on disk afterwards, so the fault could not
            # be reproduced. A failure that cannot be reproduced cannot be fixed; this bundle
            # is the reproduction.
            bundle = Path(self.game_dir) / f"rebuild_failure_turn_{decode_2h.read_header(trn_bytes).turn:03d}"
            bundle.mkdir(parents=True, exist_ok=True)
            (bundle / "input.trn").write_bytes(trn_bytes)
            (bundle / "template.2h").write_bytes(template)
            (bundle / "inputs.json").write_text(json.dumps({
                "nation_id": self.nation_id, "nation_name": self.nation_name, "error": str(e),
                "listed": len(listed), "records": len(records), "commanders": commanders,
                "dead_units": sorted(self.dead_units), "unchained": self.unchained, "template_bytes": len(template),
                "trn_bytes": len(trn_bytes)}, indent=1, default=str))
            raise RebuildFailed(
                f"could not rebuild a turn-matched .2h for nation {self.nation_id} "
                f"(inputs saved to {bundle}; reason: {e}) -- "
                "reconstruct_2h is validated for Ulm (60) only today. Use "
                "rebuild_each_turn=False for a nation it doesn't support (edit-in-place, "
                "stale from turn 2 on -- a documented limitation, not a fix) until "
                f"reconstruct_2h grows that nation. Underlying error: {e}") from e
        fresh = _fix_stardate(fresh, trn_bytes, template)
        path.write_bytes(_clear_stale_orders(fresh, hp_by_type))

    def set_battle_orders(self, commanders: list) -> None:
        """Write each commander's battle setup into this nation's `.2h`.

        `commanders` are `decode_2h.Commander` objects (typically read with
        `find_commanders`, then modified). Rebuilds this turn's base first (see
        `begin_turn`) if it has not been rebuilt yet. Writing is exact and
        range-checked; the file is left UNSEALED — `step` seals it before hosting.
        """
        self.begin_turn()
        path = Path(self.game_dir) / f"{self.nation_file}.2h"
        data = self._orders_bytes()
        for commander in commanders:
            data = decode_2h.write_battle_setup(data, commander)
        path.write_bytes(data)

    # ---- action space -------------------------------------------------------
    # Every method below writes ONE order into this turn's `.2h`. They all rebuild
    # the turn-matched base first (via begin_turn), stack onto the same file, and
    # leave it UNSEALED -- `step` seals once and hosts. Targets are `decode_2h`
    # Commander/UnitRecord objects from `self.commanders()` / `self.records()`.

    @contextmanager
    def order_transaction(self):
        """Stage writers on a private copy; publish a complete order file atomically.

        Hosting remains outside the transaction. Detect intervening turn/order
        changes before commit so an external host or reviewer cannot be overwritten.
        """
        import copy
        import tempfile
        self.begin_turn()
        root = Path(self.game_dir)
        names = [f"{self.nation_file}.2h", f"{self.nation_file}.trn",
                 f"{self.nation_file}.garrison-memory.json", "verified_troop_menus.json"]
        original = {name: (root / name).read_bytes() if (root / name).exists() else None
                    for name in names}
        with tempfile.TemporaryDirectory(prefix=".turn-plan-", dir=root.parent) as temporary:
            stage = Path(temporary)
            for name, data in original.items():
                if data is not None:
                    (stage / name).write_bytes(data)
            staged = copy.copy(self)
            staged.game_dir = stage
            staged.dead_units = set(self.dead_units)
            staged.unchained = list(self.unchained)
            staged.stragglers = list(self.stragglers)
            # This cache is keyed by game path. Staging must preserve its
            # history, then rebind it to the original game after commit.
            staged._garrison_memory_game = str(stage / names[1])
            staged._garrison_memory = copy.deepcopy(self.__dict__.get("_garrison_memory", {}))
            staged._garrison_lines = copy.deepcopy(self.__dict__.get("_garrison_lines", {}))
            staged._garrison_memory_turn = None
            yield staged
            for name, data in original.items():
                current = (root / name).read_bytes() if (root / name).exists() else None
                if current != data:
                    raise RuntimeError("turn or orders changed during plan validation")
            for name in (names[0], names[2]):
                staged_file = stage / name
                if staged_file.exists():
                    os.replace(staged_file, root / name)
            self._garrison_memory = staged._garrison_memory
            self._garrison_lines = staged._garrison_lines
            self._garrison_memory_game = str(root / names[1])
            self._garrison_memory_turn = None

    def _edit(self, apply) -> None:
        """Rebuild this turn's base if needed, then apply `apply(data)->data`."""
        self.begin_turn()
        path = Path(self.game_dir) / f"{self.nation_file}.2h"
        path.write_bytes(apply(self._orders_bytes()))

    def records(self) -> list:
        """Every unit record in this turn's (rebuilt) `.2h`, for army re-grouping; none when
        the rebuild left no orders file (a held turn -- 38 of 48 games ended as InvalidAction
        here instead of holding, 2026-09-06)."""
        self.begin_turn()
        if not (Path(self.game_dir) / f"{self.nation_file}.2h").exists():
            return []
        data = self._orders_bytes()
        return decode_2h.unit_records(data, decode_2h.hp_by_type_from_db(Path(self.gamedata_db)))

    def commanders(self) -> list:
        """This nation's orderable commanders in the current (rebuilt) `.2h`; none when
        the rebuild left no orders file (every unit fought this turn or is gone)."""
        self.begin_turn()
        if not (Path(self.game_dir) / f"{self.nation_file}.2h").exists():
            return []
        data = self._orders_bytes()
        return decode_2h.find_commanders(data, decode_2h.unit_records(
            data, decode_2h.hp_by_type_from_db(Path(self.gamedata_db))))

    # -- commander map orders --
    def _live(self, commander):
        """Re-resolve `commander` against the file AS IT IS NOW.

        A `Commander` carries a byte OFFSET, and some writers change the file's length --
        `recruit` inserts an id and a cost into the recruit queue, growing it by four bytes per
        unit. Every commander block after that point then moves, so an offset captured before
        the recruit points into the wrong block. Measured 2026-09-03: the economy lane recruits
        before the battle lane musters, so the muster wrote its squad id into a stranger's slot
        -- the units carried the squad, the commander did not lead it, and all thirteen
        `script_squad` orders of the game were refused. Every writer that takes a commander
        resolves it here first.
        """
        self.begin_turn()
        data = self._orders_bytes()
        layout_key = (int(self._prepared_turn), len(data))
        if self._order_layout_key == layout_key and self._order_array_end is not None:
            direct = decode_2h.commander_at(data, self._order_array_end, commander.instance_id)
            if direct is not None:
                return direct
        hp = decode_2h.hp_by_type_from_db(Path(self.gamedata_db))
        records = decode_2h.unit_records(data, hp)
        self._order_array_end = max(
            (r.offset + decode_2h.RECORD_STRIDE for r in records), default=0)
        self._order_layout_key = layout_key
        for live in decode_2h.find_commanders(data, records):
            if live.instance_id == commander.instance_id:
                return live
        # find_commanders resolves blocks through the squad ids their UNITS carry, so a
        # commander whose record the reader cannot see this turn drops out of the list even
        # though its block is present. Its own anchor still finds it.
        direct = decode_2h.commander_at(data, records, commander.instance_id)
        if direct is not None:
            return direct
        raise InvalidAction(f"commander {commander.instance_id} is not in this turn's orders file")

    def _uncommitted_map_commander(self, commander):
        commander = self._live(commander)
        if self._orders_bytes()[commander.offset + 164] == 11:
            raise InvalidAction('cancel paid forge before assigning another map order')
        if self._orders_bytes()[commander.offset + 164] == 9:
            raise InvalidAction('paid ritual already committed this turn')
        if self._orders_bytes()[commander.offset + 164] == 5:
            raise InvalidAction('paid empowerment already committed this turn')
        return commander

    def cancel_forge(self, commander, *, snapshot_sha256: str) -> None:
        """Refund a current forge commitment before reassigning its mage."""
        from dominions.formats.forge_payment import cancel_paid_forge

        commander = self._live(commander)
        owned = [r for r in self.records() if r.instance_id == commander.instance_id]
        if len(owned) != 1 or owned[0].nation != self.nation_id:
            raise InvalidAction('forge cancellation requires a currently owned commander')
        self._edit(lambda d: cancel_paid_forge(
            d, commander, Path(self.gamedata_db), nation=self.nation_id,
            snapshot_sha256=snapshot_sha256))

    def set_map_order(self, commander, order_code: int, arg: int = 0) -> None:
        """General strategic-map order: any code in `decode_2h.MOVE_ORDERS`, with its
        optional library-id/target `arg` in the shared argument field (+116). This is
        the one call that reaches all 67 decoded order verbs; the typed helpers below
        are thin, validated wrappers over the common ones. Illegal-but-formed orders
        are silently ignored by the engine (documents/order-legality.md), so this
        guards decoded codes; empowerment routes through its paid, eligible recipe."""
        if order_code == 5:
            if type(arg) is not int or arg != 4:
                raise InvalidAction('only native-verified Astral empowerment is supported')
            return self.empower_astral(commander)
        if order_code not in decode_2h.MOVE_ORDERS:
            raise InvalidAction(
                f"order code {order_code} is not a decoded order "
                f"(known: {sorted(decode_2h.MOVE_ORDERS)})")
        commander = self._uncommitted_map_commander(commander)
        def apply(data):
            out = bytearray(data)
            out[commander.offset + decode_2h.MOVE_ORDER_TYPE] = order_code
            struct.pack_into("<H", out, commander.offset + decode_2h.MOVE_DEST, arg)
            return bytes(out)
        self._edit(apply)

    def move(self, commander, destination: int) -> None:
        """March to an adjacent province (order 1)."""
        commander = self._uncommitted_map_commander(commander)
        self._edit(lambda d: decode_2h.write_move_order(d, commander, 1, destination))

    def sneak(self, commander, destination: int) -> None:
        """Move hidden into a province (order 2); stealthy commanders only."""
        commander = self._uncommitted_map_commander(commander)
        self._edit(lambda d: decode_2h.write_move_order(d, commander, 2, destination))

    def transfer_gems(self, commander, desired: dict[str, int]) -> None:
        """Set carried resources from an owned laboratory's current treasury.

        Transfers spend the live orders balance, so sequential commanders cannot
        each reuse the same stock. They do not consume a commander map order.
        """
        from dominions.formats import trn_provinces
        from dominions.formats.resource_transfers import transfer_with_structural_treasury

        commander = self._live(commander)
        data = self._orders_bytes()
        records = decode_2h.unit_records(data, decode_2h.hp_by_type_from_db(Path(self.gamedata_db)))
        matching = [r for r in records if r.instance_id == commander.instance_id]
        if len(matching) != 1 or matching[0].nation != self.nation_id:
            raise InvalidAction('gem transfer requires a currently owned commander')
        trn = (Path(self.game_dir) / f'{self.nation_file}.trn').read_bytes()
        provinces = [p for p in trn_provinces.read_provinces(trn)
                     if p.province_id == matching[0].province]
        if (len(provinces) != 1 or provinces[0].owner != self.nation_id
                or not provinces[0].has_lab):
            raise InvalidAction('gem transfer requires a current owned laboratory')
        self._edit(lambda current: transfer_with_structural_treasury(
            current, commander, desired, nation=self.nation_id))

    def alchemise(self, commander, *, source: str, target: str, gems: int) -> None:
        """Convert nation gem stock through the astral hub, as the Convert Gems dialog does.

        Alchemy is an instant transaction, not an order: it writes no order byte
        and leaves this commander free to do something else the same month. What
        it does need is the rulebook's one precondition (p.82) -- a commander of
        ours standing in an owned province with a laboratory -- which is the same
        pair of checks `transfer_gems` already makes, for the same reason.

        The counters it moves are the nation gem treasury in this turn's `.2h`
        (`formats/gem_treasury.convert`), natively captured and host-verified.
        """
        from dominions.formats import trn_provinces
        from dominions.formats.gem_treasury import convert

        commander = self._live(commander)
        data = self._orders_bytes()
        records = decode_2h.unit_records(data, decode_2h.hp_by_type_from_db(Path(self.gamedata_db)))
        matching = [r for r in records if r.instance_id == commander.instance_id]
        if len(matching) != 1 or matching[0].nation != self.nation_id:
            raise InvalidAction('alchemy requires a currently owned commander')
        trn = (Path(self.game_dir) / f'{self.nation_file}.trn').read_bytes()
        provinces = [p for p in trn_provinces.read_provinces(trn)
                     if p.province_id == matching[0].province]
        if (len(provinces) != 1 or provinces[0].owner != self.nation_id
                or not provinces[0].has_lab):
            raise InvalidAction('alchemy requires a current owned laboratory')
        self._edit(lambda current: convert(
            current, self.nation_id, source=source, target=target, gems=gems))

    def empower_astral(self, commander) -> None:
        """Buy a bare Ulm Smith's next native-observed Astral level.

        The quote follows the rulebook price the engine charged in the
        2026-09-15 probe: 50 pearls for the first level in a path the Smith does
        not have, then 15 x the target level.
        """
        from dominions.formats.empowerment import empower_astral

        commander = self._uncommitted_map_commander(commander)
        turn_file = (Path(self.game_dir) / f'{self.nation_file}.trn').read_bytes()
        self._edit(lambda data: empower_astral(
            data, turn_file, Path(self.gamedata_db), nation=self.nation_id,
            commander_id=commander.instance_id))

    def cast_ritual(self, commander, spell_id: int, target_province: int = None) -> None:
        """Submit a currently eligible, native-verified paid ritual transaction."""
        from dominions.formats.ritual_payment import write_paid_ritual
        from dominions.formats.ritual_quote import spell_quote

        commander = self._uncommitted_map_commander(commander)
        if type(spell_id) is not int or not 1 <= spell_id <= 65535:
            raise InvalidAction('ritual requires a valid native spell id')
        if target_province is not None and spell_id not in TARGETED_RITUAL_SPELL_IDS:
            raise InvalidAction('only Astral Projection (643) has native targeted-ritual proof')
        if (target_province is not None
                and (type(target_province) is not int or not 1 <= target_province <= 65535)):
            raise InvalidAction('ritual target requires a valid province id')
        turn_file = (Path(self.game_dir) / f'{self.nation_file}.trn').read_bytes()

        def submit(data):
            quote = spell_quote(data, turn_file, Path(self.gamedata_db),
                                nation=self.nation_id, commander_id=commander.instance_id,
                                spell_id=spell_id)
            return write_paid_ritual(data, commander, spell_id, Path(self.gamedata_db),
                                     nation=self.nation_id, gem_cost=quote['gem_cost'],
                                     snapshot_sha256=quote['snapshot_sha256'],
                                     target_province=target_province)

        self._edit(submit)

    def forge_item(self, commander, item_id: int, *, costs_by_path: dict[str, int] = None,
                   snapshot_sha256: str = None, recipe: str = None) -> None:
        """Forge using an explicit current paid quote; never submit unpaid orders.

        Quote producers must validate research, effective paths and discounts.
        This boundary checks snapshot binding, ownership, lab and funding.
        """
        from dominions.formats import trn_provinces
        from dominions.formats.forge_payment import write_paid_forge

        if recipe is not None:
            if ({'ulm_owl_quill': 322, 'ulm_lightless_lantern': 399}.get(recipe) != item_id
                    or costs_by_path is not None or snapshot_sha256 is not None):
                raise InvalidAction('unsupported or conflicting live forge recipe')
            from dominions.formats.research_forge_quote import research_item

            quote = research_item(self._orders_bytes(),
                              (Path(self.game_dir) / f'{self.nation_file}.trn').read_bytes(),
                              self.gamedata_db, nation=self.nation_id,
                              commander_id=commander.instance_id, item_id=item_id)
            costs_by_path, snapshot_sha256 = quote['costs_by_path'], quote['snapshot_sha256']
        if recipe is None and costs_by_path is None and snapshot_sha256 is None:
            from dominions.formats.generic_forge_quote import current_quote

            quote = current_quote(self._orders_bytes(),
                                  (Path(self.game_dir) / f'{self.nation_file}.trn').read_bytes(),
                                  self.gamedata_db, nation=self.nation_id,
                                  commander_id=commander.instance_id, item_id=item_id)
            costs_by_path, snapshot_sha256 = quote['costs_by_path'], quote['snapshot_sha256']
        if costs_by_path is None or snapshot_sha256 is None:
            raise InvalidAction('forge requires a current paid cost quote')
        commander = self._live(commander)
        records = [r for r in self.records() if r.instance_id == commander.instance_id]
        if len(records) != 1 or records[0].nation != self.nation_id:
            raise InvalidAction('forge requires a currently owned commander')
        trn = (Path(self.game_dir) / f'{self.nation_file}.trn').read_bytes()
        provinces = [p for p in trn_provinces.read_provinces(trn)
                     if p.province_id == records[0].province]
        if (len(provinces) != 1 or provinces[0].owner != self.nation_id
                or not provinces[0].has_lab):
            raise InvalidAction('forge requires a current owned laboratory')
        self._edit(lambda d: write_paid_forge(
            d, commander, item_id, Path(self.gamedata_db), nation=self.nation_id,
            costs_by_path=costs_by_path, snapshot_sha256=snapshot_sha256))

    def build(self, commander, building: str) -> None:
        """Construct a building: "fort" | "lab" | "temple"."""
        commander = self._uncommitted_map_commander(commander)
        if building == "fort":
            unit = next((u for u in self.records() if u.instance_id == commander.instance_id), None)
            if unit is None:
                raise InvalidAction("fort builder has no observed current province")
            self._edit(lambda d: province_orders.set_fort_construction(
                province_orders.write_build_order(d, commander, building), unit.province))
        else:
            self._edit(lambda d: province_orders.write_build_order(d, commander, building))

    def demolish(self, commander, building: str) -> None:
        """Demolish a "fort" | "lab" building."""
        commander = self._uncommitted_map_commander(commander)
        self._edit(lambda d: province_orders.demolish_order(d, commander, building))

    def trim_recruit_queue(self, commanders: int, troops: int, province_id: int | None = None) -> None:
        """Cancel pending recruitment beyond the retained commander/troop counts."""
        from dominions.formats import trn_provinces
        province = province_id if province_id is not None else self._own_fort_province()
        if province is None:
            raise InvalidAction("no known recruitment location; specify an owned province")
        trn = (Path(self.game_dir) / f"{self.nation_file}.trn").read_bytes()
        owned = {r.province_id for r in trn_provinces.read_provinces(trn) if r.owner == self.nation_id}
        if province is not None and province not in owned and province != self._own_fort_province():
            raise InvalidAction(f"province {province} is not an owned recruitment location")
        marker = reconstruct_2h.nation_name_marker(self.nation_name) if self.nation_name else None
        self._edit(lambda data: province_orders.trim_recruit_queue(
            data, province, commanders=commanders, troops=troops, marker=marker))

    def bid_mercenary(self, slot: int, amount: int, province_id: int | None = None) -> None:
        """Reserve a bid against the current treasury; acquisition is next-turn evidence."""
        from dominions.formats.mercenary_orders import write_bid
        from dominions.formats.mercenary_records import read_companies
        from dominions.formats.trn_provinces import read_provinces

        trn = (Path(self.game_dir) / f"{self.nation_file}.trn").read_bytes()
        if amount:
            offers = {c.slot: c for c in read_companies(trn)}
            if slot not in offers:
                raise InvalidAction("mercenary slot absent from current auction")
            if offers[slot].contract_turns > 1:
                raise InvalidAction("mercenary contract is not expiring this turn")
            owned = {p.province_id for p in read_provinces(trn) if p.owner == self.nation_id}
            if province_id not in owned:
                raise InvalidAction("mercenary arrival requires a currently owned province")
            if amount < offers[slot].listed_price:
                raise InvalidAction("bid below current listed price")
        self._edit(lambda data: write_bid(data, slot=slot, amount=amount, province=province_id))

    def recruit(self, unit_id: int, quantity: int = 1, province_id: int | None = None) -> None:
        """Queue `quantity` of `unit_id` for recruitment (no commander needed --
        this is a PROVINCE order, not one attached to a leader).

        `province_id` defaults to the nation's own fort province as the current `.trn`
        shows it (its capital, normally); when the capital is the map's untagged
        lowest-id province and no tagged fort record exists, the writer's locator finds
        the capital's queue in the nation header itself. `write_recruit` was proven
        headlessly on 2026-09-03 on Ulm's untagged capital (troop, troop x2, commander),
        Ulm's tagged capital in the capture game, and Pythium's capital: the recruited
        unit appears in the next `.trn` every time (`documents/province-orders.md`)."""
        province = province_id if province_id is not None else self._own_fort_province()
        memory = self._remembered_garrison_types()      # read EVERY turn, so a province is remembered while still independent
        allowed = set(memory.get(province, set())) if province is not None else set()
        from dominions.formats.recruitment_menu import load as load_troop_menus
        verified_menu = load_troop_menus(self.game_dir, self.nation_file).get(province)
        pending = getattr(self, "pending_recruitment", {})
        if pending and pending.get("turn") == decode_2h.read_header(
            (Path(self.game_dir) / f"{self.nation_file}.trn").read_bytes()
        ).turn:
            allowed |= set(pending.get("sites", {}).get(province, {}).get("troop_types", ()))
        allowed_commanders: set[int] = set()
        if province is not None and allowed:
            from dominions.agent.tactics import poptypes
            row = poptypes.roster_for(self.__dict__.get("_garrison_lines", {}).get(province))
            if row:
                allowed |= set(poptypes.troops_of(row))
                allowed_commanders = set(poptypes.commanders_of(row))
        if verified_menu is not None:
            known_commanders = decode_2h.leader_types_from_db(Path(self.gamedata_db)) | allowed_commanders
            if unit_id not in verified_menu and unit_id not in known_commanders:
                raise province_orders.UnknownUnitId(f"unit {unit_id} absent from verified menu for province {province}")
            allowed = set(verified_menu)
        import os as _os
        import sys as _sys
        if _os.environ.get("DOM6_TRACE_RECRUIT"):
            from dominions.formats import trn_provinces as _tp
            _trn = (Path(self.game_dir) / f"{self.nation_file}.trn").read_bytes()
            _own = [r.province_id for r in _tp.read_provinces(_trn) if r.owner == self.nation_id]
            _d = self._orders_bytes()
            print(f"TRACE recruit unit={unit_id} x{quantity} province={province} trn_owned={_own} "
                  f"record={province_orders._record_fields(_d, province) if province else None} 2h_len={len(_d)} allowed={sorted(allowed)}", file=_sys.stderr, flush=True)
        try:
            self._edit(lambda d: province_orders.write_recruit(
                d, province, unit_id, quantity, db_path=Path(self.gamedata_db), nation_id=self.nation_id,
                allowed=allowed, allowed_commanders=allowed_commanders))
        except province_orders.UnknownUnitId as e:
            trn = Path(self.game_dir) / f"{self.nation_file}.trn"
            raise province_orders.UnknownUnitId(
                f"{e} [province {province}: remembered garrison types {sorted(allowed)}; memory "
                f"{ {k: sorted(v) for k, v in self._remembered_garrison_types().items()} }; trn {trn.name} exists={trn.exists()}]") from e

    def _remembered_garrison_types(self) -> dict[int, set[int]]:
        """{province: unit types its INDEPENDENT garrison showed}, accumulated over the game
        from every `.trn` this env has read -- the province's own people, whom a conquered
        province recruits (user 2026-09-05). Read from the file, so the recruit writer's guard
        trusts the turn record, never a lane."""
        from dominions.formats import trn_garrisons, trn_provinces
        trn = Path(self.game_dir) / f"{self.nation_file}.trn"
        if self.__dict__.get("_garrison_memory_game") != str(trn):
            self.__dict__["_garrison_memory"] = {}           # one worker plays many games: never mix them
            self.__dict__["_garrison_lines"] = {}
            self.__dict__["_garrison_memory_game"] = str(trn)
            self.__dict__["_garrison_memory_turn"] = None
        mem = self.__dict__["_garrison_memory"]
        stamp = self.__dict__.get("_garrison_memory_turn")
        if not trn.exists():
            return mem
        mtime = trn.stat().st_mtime_ns
        if stamp == mtime:
            return mem
        data = trn.read_bytes()
        try:
            owners = {r.province_id: r.owner for r in trn_provinces.read_provinces(data)}
        except trn_provinces.NotATrnProvinceTable:
            owners = {}
        valid = trn_roster.valid_types(self.gamedata_db)
        lines = self.__dict__.setdefault("_garrison_lines", {})
        observations = {}
        for g in trn_garrisons.read_garrisons(data, valid):
            if g.seen and owners.get(g.province, 0) == 0:
                mem.setdefault(g.province, set()).update(t for t in (g.type_1, g.type_2) if t)
                lines[g.province] = g.visible()              # the two lines with counts: the roster key
                observations[g.province] = g.visible()
        import hashlib

        from dominions.gym.garrison_memory import update

        header = decode_2h.read_header(data)
        if header.known_build and header.game_id is not None:
            mem, lines = update(Path(self.game_dir) / f"{self.nation_file}.garrison-memory.json",
                                game_id=header.game_id, nation=self.nation_id, turn=header.turn,
                                observations=observations, source_sha256=hashlib.sha256(data).hexdigest())
            self.__dict__["_garrison_memory"] = mem
            self.__dict__["_garrison_lines"] = lines
        self.__dict__["_garrison_memory_turn"] = mtime
        return mem

    # -- army re-grouping --
    def raise_defense(self, province_id: int, level: int) -> None:
        """Raise a province's defence to `level` (province order; each point costs its own
        level in gold; proven by hosting 2026-09-05, `province_orders.write_defense`)."""
        self._edit(lambda d: province_orders.write_defense(d, int(province_id), int(level)))

    def _stragglers_home(self, path: Path, hp) -> None:
        """Units whose squad no commander in the file leads go back to the garrison (a squad
        pointing at a commander who is not there kills the host: "rider with master -1")."""
        orphans = unled_squads(self._orders_bytes(), hp, self.nation_id)
        if not orphans:
            return
        wanted = {iid for ids in orphans.values() for iid in ids}

        def apply(data):
            for r in decode_2h.unit_records(data, hp):
                if r.instance_id in wanted and r.squad_id not in (None, 0):
                    data = army_orders.to_garrison(data, r)
            return data
        path.write_bytes(apply(self._orders_bytes()))
        self.stragglers.append({"turn": self._prepared_turn, "squads": {hex(k): v for k, v in orphans.items()}})

    def _own_fort_province(self) -> int | None:
        """The nation's fort province per the current `.trn` (first owned record with a
        fort), or None when the only fort is the untagged capital (no record) -- the
        recruit writer then locates the capital's queue in the nation header."""
        from dominions.formats import trn_provinces
        data = (Path(self.game_dir) / f"{self.nation_file}.trn").read_bytes()
        try:
            for r in trn_provinces.read_provinces(data):
                if r.owner == self.nation_id and r.has_fort:
                    return r.province_id
        except trn_provinces.NotATrnProvinceTable:
            return None
        return None

    def assign_to_new_squad(self, unit, commander, squad_id: int) -> None:
        """Pull a garrison `unit` into a new squad under `commander`."""
        offset = self._live(commander).offset
        self._edit(lambda d: army_orders.assign_to_new_squad(
            d, unit, offset, squad_id, self.records()))

    def muster(self, commander, unit_ids: list[int], squad_id: int | None = None) -> None:
        """Pull the garrison units `unit_ids` (instance ids in this turn's `.trn`) into ONE
        squad under `commander`, so they march and fight with it this turn. An unassigned
        recruit stays in the garrison and takes no order (user ruling 2026-09-03); this is
        the order that changes that.

        `squad_id` None: JOIN the commander's largest existing squad when it leads one
        (`army_orders.join_squad`, engine-proven), else a NEW squad with a fresh id
        (`assign_units_to_new_squad`, engine-proven). A commander's block has five squad
        slots; a new squad per turn filled them by the fourth muster (harness smoke8,
        2026-09-03) -- joining is the steady state. An explicit `squad_id` that some unit
        carries joins it; one nobody carries makes the new squad."""
        commander = self._live(commander)
        recs = self.records()
        by_iid = {r.instance_id: r for r in recs}
        missing = [i for i in unit_ids if i not in by_iid]
        if missing:
            raise InvalidAction(f"units {missing} are not in this turn's orders file")
        units = [by_iid[i] for i in unit_ids]
        data = self._orders_bytes()
        # Regroup existing troops through the decoded garrison representation,
        # then use the same new/join path. Restore the complete file on failure.
        assigned = [u for u in units if u.squad_id is not None]
        if assigned:
            target_unit = by_iid.get(commander.instance_id)
            if target_unit is None or any(u.province != target_unit.province for u in units):
                raise InvalidAction("regrouping requires troops and commander in the same province")
            commander_ids = {c.instance_id for c in self.commanders()}
            if any(u.instance_id in commander_ids for u in units):
                raise InvalidAction("cannot muster a commander as a troop")
            changed = data
            selected = {u.instance_id for u in assigned}
            emptied = {u.squad_id for u in assigned if not any(
                r.squad_id == u.squad_id and r.instance_id not in selected for r in recs)}
            for unit in assigned:
                changed = army_orders.to_garrison(changed, unit)
            for owner in self.commanders():
                for slot in owner.squads:
                    if slot.squad_id in emptied:
                        changed = army_orders.clear_commander_slot(changed, owner.offset, slot.squad_id)
            path = Path(self.game_dir) / f"{self.nation_file}.2h"
            path.write_bytes(changed)
            try:
                self.muster(commander, unit_ids, squad_id)
            except Exception:
                path.write_bytes(data)
                raise
            return
        used = army_orders.all_squad_ids(data, recs)
        if squad_id is None and commander.squads:
            size = {s.squad_id: sum(1 for r in recs if r.squad_id == s.squad_id) for s in commander.squads}
            squad_id = max(size, key=size.get)
        if squad_id is not None and squad_id in used:
            # JOIN only a squad this commander actually leads. The tactician mints ids from a
            # fixed base, so turn 8's first squad asks for the same id turn 3's did; joining it
            # blindly put the troops under ANOTHER commander while the order named this one,
            # and every paired script_squad was then refused ("leads []"). Measured 2026-09-03.
            leads = {s.squad_id for s in self._live(commander).squads}
            if squad_id in leads:
                sid = squad_id
                self._edit(lambda d: army_orders.join_squad(d, units, sid, recs))
                return
            squad_id = None                       # somebody else's squad: mint a fresh id below
        if squad_id is None:
            squad_id = 0x00AA0001
            while squad_id in used:
                squad_id += 1
        sid = squad_id
        try:
            self._edit(lambda d: army_orders.assign_units_to_new_squad(d, units, commander.offset, sid, recs))
            self._assert_led(commander, sid, unit_ids)
            return
        except army_orders.NoFreeSquadSlot:
            # FIVE slots is the engine's own limit, and a commander that has led a squad every
            # turn reaches it. Joining the largest squad he already leads keeps the troops
            # marching with him; refusing would leave them in the garrison, which is what
            # happened to two musters a game (2026-09-03). The playbook loses one shape, not
            # the soldiers.
            live = self._live(commander)
            if not live.squads:
                raise
            biggest = max((s.squad_id for s in live.squads),
                          key=lambda q: sum(1 for r in recs if r.squad_id == q))
            self._edit(lambda d: army_orders.join_squad(d, units, biggest, self.records()))
            self._assert_led(commander, biggest, unit_ids)

    def _assert_led(self, commander, squad_id: int, unit_ids: list[int]) -> None:
        """POST-CONDITION of every muster: the units carry `squad_id` and this commander's live
        block lists it. A squad the units carry that no block leads is an orphan the engine
        stops on; better refused here, with the ids, than discovered as a hung host."""
        live = self._live(commander)
        if squad_id not in {s.squad_id for s in live.squads}:
            raise InvalidAction(f"muster left squad {squad_id:#x} of units {unit_ids} unled: commander "
                                f"{commander.instance_id} leads {[hex(s.squad_id) for s in live.squads]}")

    def script_squad(self, commander, squad_id: int = 0, order: str = "attack", target: str = "closest enemy",
                     formation: str = "line", x: int = 0, y: int = 0, unit_id: int = 0) -> None:
        """Set one squad's battle setup: where it stands, what it does, what it aims at, and
        how it is arranged. `order`, `target` and `formation` are the decoded NAMES
        (`decode_2h.BATTLE_ORDERS` / `TARGETS` / `FORMATIONS`); an unknown name raises rather
        than writing a code the engine ignores. The squad must already be led by `commander`
        (muster it first). Writes through `decode_2h.write_battle_setup`, the byte-for-byte
        inverse of what the client itself writes."""
        codes = {}
        for name, table, value in (("order", decode_2h.BATTLE_ORDERS, order), ("target", decode_2h.TARGETS, target),
                                   ("formation", decode_2h.FORMATIONS, formation)):
            match = [k for k, v in table.items() if v == value]
            if not match:
                raise InvalidAction(f"{name} {value!r} is not a decoded code (known: {sorted(table.values())})")
            codes[name] = match[0]
        self.begin_turn()
        path = Path(self.game_dir) / f"{self.nation_file}.2h"
        data = self._orders_bytes()
        hp = decode_2h.hp_by_type_from_db(Path(self.gamedata_db))
        live = [c for c in decode_2h.find_commanders(data, decode_2h.unit_records(data, hp))
                if c.instance_id == commander.instance_id]
        if not live:
            raise InvalidAction(f"commander {commander.instance_id} is not in this turn's orders file")
        cmd = live[0]
        if unit_id is not None:          # unit 0 is a unit (astra-studio 2fe7bd25: `if unit_id` skipped its lookup)
            # Address the squad by a UNIT IN IT. `muster` may JOIN an existing squad rather
            # than create the id the caller guessed (that is the five-slot rule doing its job),
            # so an order pair that names a guessed id can miss -- four such refusals a game
            # (2026-09-03). A unit's own record always names the squad it ended up in.
            owner = [r for r in decode_2h.unit_records(data, hp) if r.instance_id == unit_id]
            # 0x00000000 is "no squad" as surely as 0xFFFFFFFF is: squad ids are
            # heap-address-like and never zero, and a rebuilt record can carry either. Reading
            # a zero as a real squad asked the engine for squad 0x00000000 and the script was
            # refused (2026-09-03).
            if not owner or not owner[0].squad_id:
                raise InvalidAction(f"unit {unit_id} is not in a squad in this turn's orders file")
            squad_id = owner[0].squad_id
        squads = [s for s in cmd.squads if s.squad_id == squad_id]
        if not squads:
            raise InvalidAction(f"commander {commander.instance_id} does not lead squad {squad_id:#010x} "
                                f"(leads {[hex(s.squad_id) for s in cmd.squads]}) -- muster it first")
        import dataclasses
        updated = dataclasses.replace(cmd, squads=tuple(
            dataclasses.replace(s, placement=(x, y), order=codes["order"], target=codes["target"],
                                formation=codes["formation"]) if s.squad_id == squad_id else s
            for s in cmd.squads))
        path.write_bytes(decode_2h.write_battle_setup(data, updated))

    def script_commander(self, commander, order: str = "stay behind troops", target: str = "none",
                         x: int = 0, y: int = 0) -> None:
        """The commander's OWN battle setup (user 2026-09-05: "commander battle orders like stay
        behind troops"): bytes 196-199 of his order block -- his position, his order, his target
        (documents/2h-format.md). Names as for `script_squad`; an unknown name raises."""
        codes = {}
        for name, table, value in (("order", decode_2h.BATTLE_ORDERS, order), ("target", decode_2h.TARGETS, target)):
            match = [k for k, v in table.items() if v == value]
            if not match:
                raise InvalidAction(f"{name} {value!r} is not a decoded code (known: {sorted(table.values())})")
            codes[name] = match[0]
        self.begin_turn()
        path = Path(self.game_dir) / f"{self.nation_file}.2h"
        data = self._orders_bytes()
        cached = getattr(self, "_commander_script_cache", None)
        # Content equality protects against all other writers, including queue
        # insertions which move commander offsets and external file replacement.
        if cached is not None and cached[0] == data:
            commanders = cached[1]
        else:
            hp = decode_2h.hp_by_type_from_db(Path(self.gamedata_db))
            commanders = {c.instance_id: c for c in decode_2h.find_commanders(
                data, decode_2h.unit_records(data, hp))}
        live = commanders.get(commander.instance_id)
        if live is None:
            raise InvalidAction(f"commander {commander.instance_id} is not in this turn's orders file")
        import dataclasses
        updated = dataclasses.replace(live, placement=(int(x), int(y)), order=codes["order"], target=codes["target"])
        written = decode_2h.write_battle_setup(data, updated)
        path.write_bytes(written)
        # This fixed-length writer changes only this decoded commander's setup.
        self._commander_script_cache = (written, {**commanders, updated.instance_id: updated})

    def script_spell(self, commander, slot: int, spell_id: int) -> None:
        """Set one zero-based native specific-spell round slot (0..4).

        This edits orders only; it does not grant research, paths, gems or
        guarantee casting. The planner must establish those prerequisites.
        """
        from dominions.formats.battle_spell_slots import write_slot
        live = self._live(commander)
        self._edit(lambda data: write_slot(data, live, slot, spell_id, self.gamedata_db))

    def transfer_squad(self, squad_id: int, from_commander, to_commander) -> None:
        """Hand a squad from one commander to another."""
        source, target = self._live(from_commander).offset, self._live(to_commander).offset
        self._edit(lambda d: army_orders.transfer_squad(d, squad_id, source, target))

    def to_garrison(self, unit) -> None:
        """Send `unit` back to the garrison (unassign from its squad)."""
        self._edit(lambda d: army_orders.to_garrison(d, unit))

    # -- nation orders --
    def set_research_priority(self, school_id: int) -> None:
        """Append a magic school (0=Conjuration .. 6=Blood) to the research queue.

        Anchored on the unit block (`nation_orders.research_queue_offset`), so it works on an
        EMPTY queue -- the old unanchored scan matched noise on every Ulm file and refused
        every research order the agent ever proposed (measured 2026-09-03: one rejected order
        per turn for a whole fourteen-turn game). Engine-proven: a queued school survives the
        host and is present in the next turn's file."""
        hp = decode_2h.hp_by_type_from_db(Path(self.gamedata_db))
        def apply(data):
            return nation_orders.append_native_research_priority(
                data, school_id, nation=self.nation_id, valid_types=set(hp))
        self._edit(apply)

    def replace_research_priority(self, school_id: int) -> None:
        """Replace a verified single-entry research queue; preserve file layout."""
        self._edit(lambda data: nation_orders.replace_single_research_priority(
            data, school_id, nation=self.nation_id))

    def send_gold(self, recipient_nation: int, amount: int) -> None:
        """Send gold to another nation (diplomacy channel)."""
        self._edit(lambda d: nation_orders.append_gold_message(d, recipient_nation, amount))

    def propose_non_aggression_pact(self, recipient_nation: int) -> None:
        """Offer `recipient_nation` a non-aggression pact -- the real "Send diplomatic
        missive" order, captured from the client on a real at-war checkpoint and proven
        byte-for-byte (`formats/diplomatic_missive.py`, `documents/nation-orders.md`).

        The engine is the authority on whether the missive reaches anyone: the dialog is
        gated on CONTACT, and a `.2h` carries no relation table to check that here. The
        caller must only offer this to a nation it has real evidence of contact with --
        `DiplomacyDecider` offers it only to a nation currently fighting us, which is
        contact by definition."""
        from dominions.formats import diplomatic_missive
        self._edit(lambda d: diplomatic_missive.append_nap_proposal(d, recipient_nation))

    def declare_war(self, recipient_nation: int) -> None:
        """Declare war on `recipient_nation` -- the same "Send diplomatic missive" dialog,
        the other verb, captured off a real client and proven byte-for-byte
        (`formats/diplomatic_missive.py`, `tests/dominions/test_declare_war.py`).

        Against a nation we hold a non-aggression pact with this is ALSO the cancel: the
        client offers no other verb to a pact partner. It does NOT free us to attack the
        same turn -- the pact's notice period (the `N` in the engine's `NAP-N` relation)
        must pass first, and `agent/pact_review.py` is what prices that wait. Contact is
        the engine's to judge, exactly as for the proposal above."""
        from dominions.formats import diplomatic_missive
        self._edit(lambda d: diplomatic_missive.append_war_declaration(d, recipient_nation))

    # -- equip (inventory state, not a turn order, but written into the .2h) --
    def equip_item(self, detail_offset: int, item_id: int, slot: int = 0) -> None:
        """Move a treasury `item_id` onto a commander (its detail-block offset from
        `trn_commanders.read_commanders`). Not an order menu item -- the engine equips
        it from the written state. `slot` 0 (weapon) is the proven-safe slot."""
        try:
            self._edit(lambda d: trn_commanders.write_equip_item(
                d, detail_offset, item_id, self.nation_id, Path(self.gamedata_db), slot))
        except trn_commanders.ItemNotInTreasury as exc:
            raise InvalidAction(str(exc)) from exc

    def equip_research_item(self, commander, item_id: int = 322) -> None:
        """Allocate any database research item to a current owned researcher."""
        import sqlite3

        with sqlite3.connect(str(self.gamedata_db)) as db:
            row = db.execute('SELECT researchbonus FROM BaseI WHERE id=?', (str(item_id),)).fetchone()
        if row is None or int(row[0] or 0) <= 0:
            raise InvalidAction('item does not supply a research bonus')
        commander = self._live(commander)
        if decode_2h.read_move_order(self._orders_bytes(), commander).order != 4:
            raise InvalidAction('research equipment requires a current research order')
        from dominions.formats.trn_provinces import read_provinces

        data = self._orders_bytes()
        records = [r for r in self.records() if r.instance_id == commander.instance_id]
        if len(records) != 1 or records[0].nation != self.nation_id:
            raise InvalidAction('research equipment requires one owned commander')
        trn = (Path(self.game_dir) / f'{self.nation_file}.trn').read_bytes()
        sites = [p for p in read_provinces(trn) if p.province_id == records[0].province]
        if len(sites) != 1 or sites[0].owner != self.nation_id or not sites[0].has_lab:
            raise InvalidAction('research equipment requires current owned lab')
        details = [c for c in trn_commanders.read_commanders(data, self.gamedata_db)
                   if c.instance_id == commander.instance_id and c.detail_offset is not None]
        if len(details) != 1 or item_id in details[0].items.values():
            raise InvalidAction('missing commander inventory or duplicate research item')
        from dominions.formats.equipment_slots import slots

        choices = slots(self.gamedata_db, item_id, records[0].type_id, details[0].items)
        slot = choices[0] if choices else None
        if slot is None:
            raise InvalidAction('no free miscellaneous slot')
        self.equip_item(details[0].detail_offset, item_id, slot)

    def equip_commander_item(self, commander, item_id: int, slot: int) -> None:
        """Equip a treasury item using its category and recipient's actual slots."""
        from dominions.formats.equipment_slots import slots
        from dominions.formats.trn_provinces import read_provinces

        commander = self._live(commander)
        records = [r for r in self.records() if r.instance_id == commander.instance_id]
        if len(records) != 1 or records[0].nation != self.nation_id or records[0].current_hp <= 0:
            raise InvalidAction('equipment requires one living owned commander')
        trn = (Path(self.game_dir) / f'{self.nation_file}.trn').read_bytes()
        labs = [p for p in read_provinces(trn) if p.province_id == records[0].province]
        if len(labs) != 1 or labs[0].owner != self.nation_id or not labs[0].has_lab:
            raise InvalidAction('treasury equipment requires a current owned lab')
        details = [c for c in trn_commanders.read_commanders(self._orders_bytes(), self.gamedata_db)
                   if c.instance_id == commander.instance_id and c.detail_offset is not None]
        if len(details) != 1:
            raise InvalidAction('current commander inventory unavailable')
        if type(slot) is not int or slot not in slots(self.gamedata_db, item_id, records[0].type_id, details[0].items):
            raise InvalidAction('item cannot use requested current slot')
        self.equip_item(details[0].detail_offset, item_id, slot)

    def reward(self, metric: str = "Provinces") -> float:
        """Change in a god-view score for this nation since the last `step`.

        Zero on the first call (no baseline yet) and when the metric is absent —
        never a fabricated number.
        """
        scores = self.observe().scores.get(metric, {})
        name = _nation_display_name(self.nation_file)
        now = scores.get(name)
        before = self._last_scores.get(metric, {}).get(name)
        if now is None or before is None:
            return 0.0
        return float(now - before)

    def step(self) -> Observation:
        """Seal the submitted orders, host one turn, and return the new observation."""
        self._last_scores = self.observe().scores
        path = Path(self.game_dir) / f"{self.nation_file}.2h"
        if path.exists():
            # A STRAGGLER -- a unit still wearing the id of a squad no commander block leads (its
            # squad dissolved: the leader died or moved without it) -- goes back to the garrison,
            # which is what the engine does with it anyway. Refusing the turn instead cost 18 of
            # 24 games (2026-09-04); hosting it as-is is what used to hang the engine on
            # "rider with master -1". Every one is counted in `stragglers` for the transcript.
            hp = decode_2h.hp_by_type_from_db(Path(self.gamedata_db))
            self._stragglers_home(path, hp)
        self._reconcile_treasury(spent=True)          # the echo the client would have written
        self.sealer.seal(Path(self.game_dir), self.nation_file)
        before_host = _resolver_state(Path(self.game_dir))
        try:
            self._snapshot_prehost()
            self.engine.host(Path(self.game_dir))
        except GameFinished:
            self.game_over = True
            return self.observe()
        except HostFailed as e:
            if _resolver_state(Path(self.game_dir)) != before_host:
                raise HostFailed("host changed resolver state before failing; automatic retry refused: " + str(e)) from e
            # the .trn lists the dead like the living after a battle (see reconstruct_2h.
            # drop_units); the engine names them -- drop exactly those and host once more
            dead = reconstruct_2h.dead_units_from_host_output(str(e))
            if not dead:
                raise
            # a mount and its rider leave together: dropping one half left the other with
            # "rider with master -1" on the second host (118 bundles, 2026-09-05)
            hp = decode_2h.hp_by_type_from_db(Path(self.gamedata_db))
            trn_bytes = (Path(self.game_dir) / f"{self.nation_file}.trn").read_bytes()
            pairs = decode_2h.mount_pairs(trn_bytes, decode_2h.unit_records(trn_bytes, hp), decode_2h.mount_types_from_db(self.gamedata_db))
            dead = decode_2h.with_partners(dead, pairs)
            self.dead_units |= dead
            path = Path(self.game_dir) / f"{self.nation_file}.2h"
            if path.exists():
                hp = decode_2h.hp_by_type_from_db(Path(self.gamedata_db))
                try:
                    path.write_bytes(reconstruct_2h.drop_units(path.read_bytes(), dead, set(hp), self.nation_id))
                except ValueError:
                    path.unlink()                    # nothing orderable remains: hold
                if path.exists():
                    # the dropped commanders' squads now point at nobody: "bc: rider with
                    # master -1" on the second host (118 bundles, 2026-09-05). Send them home
                    # exactly as the first host's straggler pass does, then reseal.
                    self._stragglers_home(path, hp)
                    self._reconcile_treasury(spent=True)
                    self.sealer.seal(Path(self.game_dir), self.nation_file)
            self._snapshot_prehost()
            try:
                self.engine.host(Path(self.game_dir))
            except GameFinished:
                self.game_over = True
                return self.observe()
        self._prepared_turn = None  # the next turn's .2h must be rebuilt fresh
        return self.observe()


#: The env's action space, enumerated for an RL agent that wants to build a masked
#: action head. Each entry: the `DominionsEnv` method, its parameters, the library
#: table an id argument is drawn from (if any), and the unit capability the engine
#: needs for a visible effect (used only for masking -- an illegal order is a safe
#: no-op, never a crash, per documents/order-legality.md). `set_map_order` is the
#: catch-all reaching every code in `decode_2h.MOVE_ORDERS`.
ACTION_SPACE = (
    {"method": "move", "params": ("commander", "destination"), "arg_table": None, "needs": None},
    {"method": "sneak", "params": ("commander", "destination"), "arg_table": None, "needs": "stealth"},
    {"method": "cast_ritual", "params": ("commander", "spell_id", "target_province"), "arg_table": "spells", "needs": "mage"},
    {"method": "forge_item", "params": ("commander", "item_id", "costs_by_path", "snapshot_sha256", "recipe"), "arg_table": "BaseI", "needs": "mage"},
    {"method": "build", "params": ("commander", "building"), "arg_table": None, "needs": None},
    {"method": "raise_defense", "params": ("province_id", "level"), "arg_table": None, "needs": None},
    {"method": "demolish", "params": ("commander", "building"), "arg_table": None, "needs": None},
    {"method": "trim_recruit_queue", "params": ("commanders", "troops", "province_id"), "arg_table": None, "needs": None},
    {"method": "recruit", "params": ("unit_id", "quantity", "province_id"), "arg_table": "BaseU", "needs": None},
    {"method": "bid_mercenary", "params": ("slot", "amount", "province_id"), "arg_table": None, "needs": None},
    {"method": "set_battle_orders", "params": ("commanders",), "arg_table": None, "needs": None},
    {"method": "set_map_order", "params": ("commander", "order_code", "arg"), "arg_table": "varies", "needs": "varies"},
    {"method": "muster", "params": ("commander", "unit_ids", "squad_id"), "arg_table": None, "needs": None},
    {"method": "script_squad", "params": ("commander", "squad_id", "order", "target", "formation", "x", "y", "unit_id"), "arg_table": None, "needs": None},
    {"method": "script_commander", "params": ("commander", "order", "target", "x", "y"), "arg_table": None, "needs": None},
    {"method": "script_spell", "params": ("commander", "slot", "spell_id"), "arg_table": None, "needs": None},
    {"method": "assign_to_new_squad", "params": ("unit", "commander", "squad_id"), "arg_table": None, "needs": None},
    {"method": "transfer_squad", "params": ("squad_id", "from_commander", "to_commander"), "arg_table": None, "needs": None},
    {"method": "to_garrison", "params": ("unit",), "arg_table": None, "needs": None},
    {"method": "set_research_priority", "params": ("school_id",), "arg_table": "schools", "needs": None},
    {"method": "replace_research_priority", "params": ("school_id",), "arg_table": "schools", "needs": None},
    {"method": "send_gold", "params": ("recipient_nation", "amount"), "arg_table": None, "needs": None},
    {"method": "propose_non_aggression_pact", "params": ("recipient_nation",), "arg_table": None, "needs": None},
    {"method": "declare_war", "params": ("recipient_nation",), "arg_table": None, "needs": None},
    {"method": "equip_research_item", "params": ("commander", "item_id"), "arg_table": "BaseI", "needs": "mage"},
    {"method": "equip_commander_item", "params": ("commander", "item_id", "slot"), "arg_table": "BaseI", "needs": None},
    {"method": "equip_item", "params": ("detail_offset", "item_id", "slot"), "arg_table": "BaseI", "needs": None},
    # The gem-treasury and empowerment writers. Each was added as a real `.2h`
    # writer and never enumerated here, so `agent/tools.py` never derived a tool
    # for it and `coordinator.Synthesis` refused every proposal naming it as "not
    # a method Synthesis knows how to submit" -- measured on a live V12 game,
    # sixty consecutive `alchemise` refusals over turns 50-64 while the glamour
    # hoard climbed 62 -> 90. `needs` is masking only: the laboratory precondition
    # these verbs really have is re-checked by the env method against the live
    # turn file, which is where a stale plan must be refused.
    {"method": "alchemise", "params": ("commander", "source", "target", "gems"), "arg_table": None, "needs": None},
    {"method": "transfer_gems", "params": ("commander", "desired"), "arg_table": None, "needs": None},
    {"method": "cancel_forge", "params": ("commander", "snapshot_sha256"), "arg_table": None, "needs": "mage"},
    {"method": "empower_astral", "params": ("commander",), "arg_table": None, "needs": "mage"},
)


def unled_squads(data: bytes, hp_by_type: dict[int, int], nation: int | None = None) -> dict[int, list[int]]:
    """{squad_id: [unit instance ids]} for every squad some unit carries that NO commander
    block leads. The engine stops on such a file with the dialog "Något gick fel / unit N /
    bc: rider with master -1" and the host hangs until the timeout (5 of 24 games, overnight
    iteration 1, 2026-09-04) -- so it is checked here, before sealing, and named."""
    records = decode_2h.unit_records(data, hp_by_type)
    led = {s.squad_id for c in decode_2h.find_commanders(data, records) for s in c.squads}
    out: dict[int, list[int]] = {}
    for r in records:
        if nation is not None and r.nation != nation:
            continue                                  # another nation's squads are not ours to lead
        if r.squad_id not in (None, 0) and r.squad_id not in led:
            out.setdefault(r.squad_id, []).append(r.instance_id)
    return out


def _nation_display_name(nation_file: str) -> str:
    """`mid_ulm` -> `Ulm`. The score dump keys on the display name, the files on the
    lowercase era-prefixed one."""
    return nation_file.split("_", 1)[-1].capitalize()


def eliminated_in_dumps(game_dir: Path, nation_id: int, nation_file: str) -> bool:
    """Out of the game by BOTH of the engine's own dumps, never the status sign alone.

    The status dump's player-kind column goes negative for our seat in ANY finished game,
    including one a RIVAL won while we were standing. Measured, v12-round5 g000 (engine
    turn 73): the dump read `Nation 60 60 -2` while the same host's score dump credited Ulm
    with 12 provinces, 4 forts and 617 army, and its `.trn` listed 835 of our units in 13
    provinces -- Abysia had just taken its third throne against `--requiredap 3`, so the
    engine ended the game at `host: winners` and the harness reported us "eliminated ... out
    of the game". Re-hosting that saved game reproduces it: the engine prints `Game Over!`
    and refuses to host, with nation 60 absent from the war matrix.

    Across the 24 terminal seats on this box the sign agreed with "holds no province" 22
    times; both disagreements were this throne-victory case (g000 at 12 provinces,
    hjuw1yd6 at 19, each with a rival on 3 of 3 required ascension points). A nation out of
    the game holds no province, so the score dump is the second witness. Zero provinces is
    NOT enough on its own -- a nation besieged inside its capital owns none and is alive --
    which is why this is a conjunction and not a replacement.

    With no score dump beside the game there is no second witness and the sign stands: that
    is a synthetic fixture, never a real host (`--scoredump` is in `HOST_FLAGS`).
    """
    from dominions.formats.state_reader import read_scores, read_statusdump

    dump = Path(game_dir) / "statusdump.txt"
    if not dump.exists():
        return False
    kinds = {n["id"]: n["player_kind"] for n in read_statusdump(dump)["nations"]}
    if kinds.get(nation_id, 0) >= 0:
        return False
    scores = Path(game_dir) / "scores.html"
    if not scores.exists():
        return True
    provinces = read_scores(scores).get("Provinces") or {}
    return not provinces.get(_nation_display_name(nation_file))


#: How many bytes, taken from the (fixed-format) template right before its own
#: stardate field, are used as a search anchor. See `_fix_stardate`.
_STARDATE_ANCHOR_LEN = 6   # retained for the docstring's history; the anchor is now the signature below
#: The constant run that immediately precedes the stardate in every `.2h` and `.trn` header
#: measured (hsmoke, capture, mage_substrate, w5_g -- names of 4 to 14 letters).
_STARDATE_SIGNATURE = bytes.fromhex("4f780c9f2bd3")


def _fix_stardate(rebuilt: bytes, trn: bytes, template: bytes) -> bytes:
    """Correct `reconstruct_2h.reconstruct`'s stardate copy, which can be wrong on
    a `.trn` whose header is not the same length as the template's.

    Discovered while proving the second acting turn end to end: `reconstruct_2h`
    refreshes the stardate by reading `STARDATE_OFFSET` bytes into `trn` -- a FIXED
    absolute offset. That is safe for a genuine, client-produced `.2h` (a stable
    format), but a `.trn`'s own header is NOT fixed length turn to turn -- measured
    on the real capture game, an 8-byte shift appeared between two consecutive
    turns' `.trn` files (most likely a variable-length embedded game-event message),
    which moves everything after it, stardate included. The wrong value still seals
    and still passes `--verify` ("2h file is OK!"), so nothing looks broken until
    `--host` silently rejects the turn as "from an alternate universe" -- the exact
    failure this whole file exists to fix, one layer deeper, and specific to a
    SECOND (or later) rebuilt turn, which is why the original single-turn-tested
    reconstruct never surfaced it.

    The fix does not touch `reconstruct_2h.py` (out of scope for this change) --
    it re-derives the true stardate structurally, the same way reconstruct finds
    its other anchors: the `_STARDATE_ANCHOR_LEN` bytes immediately before the
    template's OWN stardate are a per-game constant (present, unshifted, in the
    `.trn` of every later turn measured so far); finding that same run of bytes in
    the CURRENT `.trn` locates the real stardate regardless of where that `.trn`'s
    header actually ends, and the four bytes right after it replace whatever
    `reconstruct_2h` wrote. Raises `RebuildFailed` rather than writing an unproven
    guess if the anchor cannot be found.
    """
    length = reconstruct_2h.STARDATE_LEN
    # The stardate sits right after a constant header signature whose POSITION shifts
    # with the game name's length (measured 2026-09-03 across four games: offsets 44-47;
    # reconstruct_2h.STARDATE_OFFSET = 0x33 holds only for a seven-letter name). Anchor
    # on the signature in BOTH files: the slot in the rebuilt file, the value in the .trn.
    slot = rebuilt.find(_STARDATE_SIGNATURE)
    src = trn.find(_STARDATE_SIGNATURE)
    if slot == -1 or src == -1:
        raise RebuildFailed(
            "could not locate the per-turn stardate: the header signature "
            f"{_STARDATE_SIGNATURE.hex()} was not found in "
            f"{'the rebuilt .2h' if slot == -1 else 'the .trn'}. Refusing to write an unproven value.")
    slot += len(_STARDATE_SIGNATURE)
    src += len(_STARDATE_SIGNATURE)
    out = bytearray(rebuilt)
    out[slot:slot + length] = trn[src:src + length]
    return bytes(out)


def _clear_stale_orders(data: bytes, hp_by_type: dict[int, int]) -> bytes:
    """Wipe every commander in `data` back to a clean HOLD: no map order, no battle setup.

    `reconstruct_2h.reconstruct` carries the ORDER REGION forward from its template
    unedited -- which is the PREVIOUS turn's orders. Orders are per-turn, so left alone
    a freshly rebuilt base would silently re-issue whatever was ordered last turn. This
    resets each commander's map order to "defend" (byte 0, no destination) and its
    battle setup (own + every squad's placement/order/target/formation) to the all-zero
    default, so an untouched rebuild hosts as a pure hold until real orders are written.
    """
    records = decode_2h.unit_records(data, hp_by_type)
    for commander in decode_2h.find_commanders(data, records):
        data = decode_2h.write_move_order(data, commander, order=0, destination=0)
        # These payments belonged to the previous turn. Its returned treasury
        # already includes expenditure; expiry is not a refundable cancellation.
        cleared = bytearray(data)
        cleared[commander.offset + 120:commander.offset + 128] = bytes(8)
        data = bytes(cleared)
        hold = replace(
            commander, placement=(0, 0), order=0, target=0,
            squads=tuple(
                replace(squad, placement=(0, 0), order=0, target=0, formation=0)
                for squad in commander.squads
            ),
        )
        data = decode_2h.write_battle_setup(data, hold)
    return data


def run_episode(env: DominionsEnv, policy, max_turns: int = 10) -> list[float]:
    """Observe → policy → act → step, until a policy returns None or the cap is hit.

    `policy(observation) -> list[Commander] | None`. Returns the reward per turn, so a
    caller can see the score trajectory without this file taking a view on training.
    """
    rewards = []
    for _ in range(max_turns):
        env.begin_turn()  # fresh, turn-matched base ready before the policy decides
        obs = env.observe()
        action = policy(obs)
        if action is None:
            break
        env.set_battle_orders(action)
        env.step()
        rewards.append(env.reward())
    return rewards
