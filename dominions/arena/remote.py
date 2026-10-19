#!/usr/bin/env python3
"""Run one runner job on a pool host (`scripts/remote_pool.py`) and bring its summary back.

Plain-English intent: a runner job is "one JSON in, one summary out", so it
travels. This adapter makes a job SELF-CONTAINED (the rendered god file, the map
and its image, the job JSON with those as relative paths), pushes it into the
host's work directory, runs `dominions.arena.runner` there with the host's own
game install and Python, and pulls back `summary.json`, `results.jsonl` and the
per-game status dumps. The host needs: the package installed in its venv, the
game install (its own licence key in ~/.dominions6), and nothing else -- no
gamedata, no captured rules, no template: rendering and validation stay on the
box that runs the search.

Measured 2026-09-02 (5 hosted turns each, native `dom6_mac --nosteam`): about
0.5-1.0 s/turn depending on host load.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.remote_pool import Slot  # noqa: E402


def package_job(job: dict, *, pretender_file: Path, map_file: Path, out_dir: Path) -> Path:
    """Write a self-contained job directory: god file, map + image, job.json
    (paths relative to the directory; the engine block is filled per host)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if Path(pretender_file).resolve() != (out_dir / "pretender.2h").resolve():
        shutil.copy2(pretender_file, out_dir / "pretender.2h")
    map_file = Path(map_file)
    shutil.copy2(map_file, out_dir / map_file.name)
    image = None
    for line in map_file.read_text(errors="replace").splitlines():
        if line.startswith("#imagefile"):
            image = line.split(None, 1)[1].strip().strip('"')
            break
    if image and (map_file.parent / image).exists():
        shutil.copy2(map_file.parent / image, out_dir / image)
    d = {k: v for k, v in job.items() if k not in ("pretender_spec", "template", "gamedata_db", "mlflow_experiment")}
    d["pretender_file"] = "pretender.2h"
    d["game"] = {**job["game"], "map_file": map_file.name}
    (out_dir / "job.json").write_text(json.dumps(d, indent=1))
    return out_dir


def run_on(slot: Slot, job_dir: Path, *, port: int, timeout: float = 7200.0) -> dict:
    """Push `job_dir`, run the runner on the slot's host, pull the results into
    `job_dir/remote/`; return the summary (stamped with the host name)."""
    host = slot.host
    install = host.extra.get("dominions_install")
    if not install:
        raise RuntimeError(f"host {host.name} has no dominions_install in the pool manifest")
    job = json.loads((Path(job_dir) / "job.json").read_text())
    job["engine"] = {"install_dir": install, "binary": host.extra.get("dominions_binary", "dom6_mac")}
    if host.extra.get("dominions_gamedata"):          # the runner verifies the baked god against it
        job["gamedata_db"] = host.extra["dominions_gamedata"]
    (Path(job_dir) / "job.json").write_text(json.dumps(job, indent=1))
    name = job["name"]
    rel = f"dominions/jobs/{name}"
    slot.push(Path(job_dir), rel)
    slot.run(f"rm -rf dominions/work/{name}", timeout=60)
    cmd = (f"cd {rel} && {host.python} -m dominions.arena.runner job.json "
           f"--work ../../work --cache ../../cache --port {port} > run.log 2>&1")
    local = Path(job_dir) / "remote"
    try:
        slot.run(cmd, timeout=timeout)
    finally:
        try:
            slot.pull(f"{rel}/run.log", local)      # the runner's own words, even on failure
        except Exception:  # noqa: BLE001 -- the primary error is the one to raise
            pass
    try:
        slot.pull(f"dominions/work/{name}/summary.json", local)
    except Exception as exc:  # noqa: BLE001 -- say what the runner said, not what rsync said
        log = (local / "run.log").read_text()[-1500:] if (local / "run.log").exists() else "(no run.log)"
        raise RuntimeError(f"{host.name}: job {name} produced no summary -- runner log tail:\n{log}") from exc
    slot.pull(f"dominions/work/{name}/results.jsonl", local)
    slot.pull(f"dominions/work/{name}/games", local)
    summary = json.loads((local / "summary.json").read_text())
    summary["host"] = host.name
    return summary
