"""Content identities for experiment inputs; never passed to policy observations."""
import hashlib
import json
import subprocess
from pathlib import Path

from dominions.arena.competitive import VERSION


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _tree_id(root, paths):
    rows = [(str(p.relative_to(root)), digest(p)) for p in sorted(paths)]
    return "sha256:" + hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def board_id(root):
    root = Path(root)
    if not (root / "ftherlnd").is_file():
        raise ValueError("board identity requires the initial resolver state")
    return _tree_id(root, [p for p in root.iterdir() if p.is_file()
                          and (p.name == "ftherlnd" or p.suffix in {".trn", ".map"})])


def runtime_id(root):
    root = Path(root)
    # Configured components have their own fingerprints. Include shared runtime
    # modules and rules tables, excluding replicated agent compositions and caches.
    paths = [p for p in root.rglob("*") if p.is_file() and p.suffix in {".py", ".toml", ".json", ".yaml", ".yml"}
             and not set(p.relative_to(root).parts) & {"agents", "__pycache__", ".venv", "build"}]
    return _tree_id(root, paths)


def require_runtime(root, expected):
    """Refuse another batch game if its source tree differs from launch."""
    actual = runtime_id(root)
    if actual != expected:
        raise ValueError(f'campaign runtime changed: expected {expected}, found {actual}')
    return actual


def setup_id(spec):
    """A pre-creation failure has no board; keep its attempt without inventing one."""
    return "setup:" + hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


def manifest(dot, game_dir, engine, gamedata, map_file, *, turns, mode):
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                            capture_output=True, check=False)
    from dominions.formats.map_file import assets
    return {"schema": 1, "board_id": board_id(game_dir), "coordinate": dot.coordinate,
            "composition": dot.manifest["agent"]["composition_hash"],
            "runtime": runtime_id(root), "git_commit": commit.stdout.strip() or None,
            "engine_sha256": digest(engine), "gamedata_sha256": digest(gamedata),
            "map_sha256": digest(map_file),
            "map_assets": {p.name: digest(p) for p in assets(map_file)}, "evaluator": VERSION,
            "turn_cap": turns, "mode": mode, "information_access": "player",
            "components": dot.manifest["components"]}
