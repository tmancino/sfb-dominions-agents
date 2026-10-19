"""Pinned four-player benchmark setup, shared by all compute workers."""
import json
from pathlib import Path

from dominions.arena.provenance import digest

CONFIG = Path(__file__).resolve().parents[1] / "configs/benchmarks/biddyn_4p_v2.json"


def settings():
    return json.loads(CONFIG.read_text())


def map_path(root=None):
    config = settings()
    folder = Path(root or Path.home() / ".dominions6/maps") / config["install_directory"]
    for name, expected in config["sha256"].items():
        path = folder / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"benchmark asset missing or changed: {path}; install the pinned Biddyn v1.2 assets")
    return folder / config["map_file"]


def engine_args(cataclysm=0):
    """Explicit opt-in only; shared by harness and teacher games."""
    if cataclysm < 0:
        raise ValueError("cataclysm turn must be nonnegative")
    extra = list(settings()["extra_args"])
    if "--cataclysm" in extra:
        index = extra.index("--cataclysm")
        del extra[index:index + 2]
    if cataclysm:
        extra.extend(["--cataclysm", str(cataclysm)])
    return tuple(extra)


def opponents(difficulty=None):
    """Keep the benchmark seats fixed while explicitly selecting an AI strength."""
    from dominions.arena.game_factory import DIFFICULTY_FLAGS
    if difficulty is not None and difficulty not in DIFFICULTY_FLAGS:
        raise ValueError(f"unknown AI difficulty: {difficulty!r}")
    return tuple((nation, difficulty if difficulty is not None else configured)
                 for nation, configured in settings()["opponents"])


def random_opponents(difficulty='easy', *, seed=0, game_index=0, split='train'):
    """Reproducible lineup sampling, not a claim to seed native battle randomness.

    Land-start MA pool for the four-player land benchmark. Split namespaces keep
    tuning and evaluation schedules separate; matching lineups can still recur.
    """
    import hashlib

    import yaml
    from dominions.arena.game_factory import DIFFICULTY_FLAGS, NATION_IDS

    if split not in ('train', 'validation', 'test'):
        raise ValueError(f'unknown sampling split: {split!r}')
    if difficulty not in DIFFICULTY_FLAGS:
        raise ValueError(f'unknown AI difficulty: {difficulty!r}')
    if game_index < 0:
        raise ValueError('game_index must be nonnegative')
    config = yaml.safe_load((CONFIG.parent / 'random_ma_opponents.yaml').read_text())
    pool = config['nations']
    if len(pool) != len(set(pool)) or config['seat'] in pool:
        raise ValueError('opponent pool duplicates or includes player seat')
    if any(n not in NATION_IDS or not n.startswith('mid_') for n in pool):
        raise ValueError('opponent pool contains unknown or wrong-era nations')
    count = config['opponents_per_game']
    if not 1 <= count <= len(pool):
        raise ValueError('invalid opponent count')
    prefix = f"{config['id']}:{split}:{seed}:{game_index}:"
    ordered = sorted(pool, key=lambda n: hashlib.sha256((prefix+n).encode()).digest())
    return tuple((n, difficulty) for n in ordered[:count])
