"""Current owned-province target from a frozen historical winner prior."""
import math
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "winner_fort_coverage.yaml"


@lru_cache(maxsize=1)
def historical_prior():
    return yaml.safe_load(CONFIG.read_text())


def target(provinces, turn, *, provinces_per_fort=6, prior=None):
    """Use the latest phase checkpoint; never count projects as finished forts.

    Before the first checkpoint retain the configured startup heuristic.
    A falling target never proposes demolition. Samples represent games.
    """
    prior = historical_prior() if prior is None else prior
    rows = [r for r in prior['checkpoints'] if isinstance(turn, int) and r['turn'] <= turn]
    row = max(rows, key=lambda r: r['turn'], default=None)
    ratio = row['forts_per_province'] if row else 1 / provinces_per_fort
    if not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError('fort coverage ratio must be finite and in (0, 1]')
    return dict(desired_forts=min(provinces, math.ceil(provinces * ratio)),
                owned_provinces=provinces, forts_per_province=ratio,
                checkpoint_turn=row['turn'] if row else None,
                winner_games=row['games'] if row else 0,
                basis='provisional historical winner coverage' if row else 'configured startup coverage')
