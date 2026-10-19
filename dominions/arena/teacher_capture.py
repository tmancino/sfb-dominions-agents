"""Host an isolated copy and retain teacher evidence; never emits training-ready rows.

python -m dominions.arena.teacher_capture --game GAME --out NEW_DIRECTORY --engine BINARY
The supplied game must already have the desired AI seats configured.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from dominions.arena.teacher_actions import archive_sources, extract_actions
from dominions.formats.decode_2h import read_header


def observation_inventory(game):
    """Identify current turn files; stale or foreign-game inputs cannot teach this host."""
    game = Path(game)
    master = read_header((game / "ftherlnd").read_bytes())
    rows = []
    for path in sorted(game.glob("*.trn")):
        row = {"file": path.name, "eligible": False}
        try:
            header = read_header(path.read_bytes())
            row.update(turn=header.turn, game_id=header.game_id)
            row["eligible"] = (
                header.turn == master.turn
                and master.game_id is not None
                and header.game_id == master.game_id
            )
            row["reason"] = (
                "current same-game turn file" if row["eligible"] else "stale or different game"
            )
        except ValueError as exc:
            row["reason"] = type(exc).__name__
        rows.append(row)
    return rows


def capture(game, out, engine, timeout=90, *, seal_orders=False):
    game, out, engine = Path(game).resolve(), Path(out).resolve(), Path(engine).resolve()
    if out == game or game in out.parents:
        raise ValueError("evidence output must be outside the source game")
    out.mkdir(parents=True, exist_ok=False)
    # Engine game-directory arguments truncate long names; use a short local alias.
    work = out / "game" / "capture"
    shutil.copytree(game, work)

    def files():
        return {p.name: p for p in work.iterdir() if p.is_file()}

    observations = observation_inventory(work)
    before = read_header((work / "ftherlnd").read_bytes()).turn
    unsealed = None
    sealing = []
    if seal_orders:
        from dominions.formats.seal_2h import seal

        master = read_header((work / 'ftherlnd').read_bytes())
        orders = sorted(work.glob('*.2h'))
        # Validate all inputs before changing any copied file. Sealing cannot
        # legitimize stale/foreign orders or an unsupported native record layout.
        for path in orders:
            header = read_header(path.read_bytes())
            if (not master.known_build or not header.known_build
                    or master.game_id is None
                    or (header.turn, header.game_id) != (master.turn, master.game_id)):
                raise ValueError('sealing requires current same-game known-build orders')
        unsealed = archive_sources(out, {'unsealed/' + p.name: p for p in orders})
        (out / 'unsealed.json').write_text(json.dumps(unsealed, indent=2))
        for path in orders:
            original = path.read_bytes()
            sealed = seal(original)
            if original[:-2] != sealed[:-2]:
                raise ValueError('sealing changed order payload')
            path.write_bytes(sealed)
            sealing.append({'file': path.name, 'payload_unchanged': True,
                            'before_sha256': hashlib.sha256(original).hexdigest(),
                            'after_sha256': hashlib.sha256(sealed).hexdigest()})
    pre = archive_sources(out, {"pre/" + k: v for k, v in files().items()})
    (out / "pre.json").write_text(json.dumps(pre, indent=2))
    log = out / "debug.log"
    failure = None
    code = None
    try:
        with log.open("wb") as stream:
            result = subprocess.run(
                [
                    str(engine),
                    "--nosteam",
                    "--textonly",
                    "--nocrashbox",
                    "--nothread",
                    "--scoredump",
                    "--statusdump",
                    "-d",
                    "-d",
                    "--host",
                    work.name,
                ],
                cwd=out,
                env={**os.environ, "DOM6_SAVE": str(work.parent)},
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
            code = result.returncode
    except (subprocess.TimeoutExpired, OSError) as exc:
        failure = type(exc).__name__
    post = archive_sources(out, {"post/" + k: v for k, v in files().items()} | {"debug": log})
    after = None
    log_text = ""
    try:
        after = read_header((work / "ftherlnd").read_bytes()).turn
        log_text = log.read_text(errors="strict")
        from dominions.gym.env import HostFailed, _check_orders_honoured

        try:
            _check_orders_honoured(log_text)
        except HostFailed as exc:
            failure = failure or str(exc)
    except (ValueError, OSError) as exc:
        failure = failure or f"post-host evidence unreadable: {type(exc).__name__}"
    advanced = code == 0 and after == before + 1 and failure is None
    actions = extract_actions(log_text) if advanced else []
    if any(a["turn"] != before for a in actions):
        failure = "debug action turn differs from pre-host turn"
        advanced = False
        actions = []
    from dominions.arena.battle_labels import extract as battle_labels

    report = {
        "schema": 1,
        "pre_turn": before,
        "post_turn": after,
        "returncode": code,
        "advanced": advanced,
        "error": failure,
        "pre": pre,
        "unsealed": unsealed,
        "order_sealing": sealing,
        "post": post,
        "actions": actions,
        "battle_labels": battle_labels(log_text) if advanced else [],
        "pre_observations": observations,
        "training_ready": False,
        "missing_validation": [
            "fair pre-action observation",
            "legal-action mask",
            "execution verification",
        ],
    }
    (out / "capture.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument('--seal-orders', action='store_true',
                        help='seal copied current orders, retaining original bytes and hashes')
    args = parser.parse_args()
    result = capture(args.game, args.out, args.engine, seal_orders=args.seal_orders)
    print(
        json.dumps(
            {k: result[k] for k in ["pre_turn", "post_turn", "advanced", "error", "training_ready"]}
        )
    )
    return 0 if result["advanced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
