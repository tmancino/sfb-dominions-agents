"""Player-intelligence inputs for controlled battle experiments.

Scenarios are sensitivity cases, not a learned probability distribution. A current
report constrains the observed component; hidden additions require named evidence
or an explicit assumption. No save-file or teacher-state access is allowed here.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class EnemyScenario:
    turn: int
    province: int
    nation: int
    observed: tuple[tuple[int, int], ...]
    additional: tuple[tuple[int, int], ...]
    provenance: str
    terrain: int | None = None
    scales: tuple[tuple[str, int], ...] | None = None

    @property
    def units(self):
        counts = dict(self.observed)
        for unit, count in self.additional:
            counts[unit] = counts.get(unit, 0) + count
        return tuple(sorted(counts.items()))


def _counts(counts):
    if any(type(k) is not int or type(v) is not int or k <= 0 or v < 0
           for k, v in counts.items()):
        raise ValueError("unit counts require positive integer IDs and nonnegative integers")
    return tuple(sorted((k, v) for k, v in counts.items() if v))


def build(obs, target, *, turn, additions, provenance):
    """Build current-turn cases; additions are counts beyond the visible report.

    Missing reports are not empty armies. Callers must supply explicit cases even
    for a report-only experiment (one empty mapping). Commander, PD, spell and
    terrain reconstruction must still be validated by the arena adapter.
    """
    if turn != obs.turn:
        raise ValueError("stale observation: rebuild scenarios for the current turn")
    province = next((p for p in obs.provinces if p["province_id"] == target), None)
    if province is None or province.get("owner") is None:
        raise ValueError("target ownership unavailable")
    from dominions.formats.message_intel import confirmed_empty_standing_army

    reported_empty = confirmed_empty_standing_army(province, turn)
    if target not in obs.garrisons and not reported_empty:
        raise ValueError("defender report unavailable; an explicit baseline is required")
    if not provenance.strip() or not additions:
        raise ValueError("explicit cases and provenance are required")
    observed = _counts(obs.garrisons.get(target, {}))
    if not observed and not reported_empty:
        raise ValueError("defender report unavailable; empty counts do not establish an empty army")
    terrain = province.get('terrain')
    if terrain is not None and (type(terrain) is not int or terrain < 0):
        raise ValueError('observed terrain must be a nonnegative integer or unknown')
    scales = province.get('scales')
    if scales is not None and (not isinstance(scales, dict) or any(
            not isinstance(k, str) or not k or type(v) is not int
            for k, v in scales.items())):
        raise ValueError('observed scales require named integer values')
    scale_snapshot = tuple(sorted(scales.items())) if scales else None
    return tuple(EnemyScenario(turn, target, province["owner"], observed,
                               _counts(extra), provenance, terrain, scale_snapshot) for extra in additions)
