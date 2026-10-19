"""Next-league spawn config: randomize_facings OFF, shield/position variation ON.

Records the spawn-randomization ablation decision (2026-06-18): convergence
favored arm B (no-facing) — it reached 0.70 win first and finished with the
least-negative reward (-2541 vs A -4821, C -3167), consistent with the
frame-invariance-makes-facing-redundant theory. Tom chose to drop
randomize_facings specifically, KEEPING shield-damage + position variation.

The robustness cross-eval was INCONCLUSIVE at 60k cold-start (undertrained,
all-draws) — this test guards the chosen config, not a robustness claim.
"""
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[2]
NEXT_LEAGUE = _PKG_ROOT / "curricula" / "league_allfaction_v3_nofacing.yaml"


def _stage():
    import sys
    if str(_PKG_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(_PKG_ROOT / "src"))
    from sfb.ml.curriculum_dsl import load_curriculum
    return load_curriculum(str(NEXT_LEAGUE)).stages[0]


def test_next_league_exists():
    assert NEXT_LEAGUE.exists(), "next-league (v3 no-facing) curriculum missing"


def test_randomize_facings_off():
    sc = _stage().scenario
    assert sc.get("randomize_facings") is False, (
        "next league must have randomize_facings OFF (ablation verdict)"
    )


def test_shield_and_position_variation_kept_on():
    """Tom dropped FACING only — shield-damage + position offset stay ON."""
    sc = _stage().scenario
    assert sc.get("scenario_variation_enabled") is True, (
        "position/shield variation must stay ON (only facing was dropped)"
    )
    assert sc.get("scenario_position_offset", 0) > 0, "position offset must stay ON"
    dmg = sc.get("scenario_damage_levels")
    assert dmg and len(dmg) > 0, "shield/damage variation must stay ON"


def test_base_config_default_facing_off():
    """The structural default is already off (defense in depth)."""
    import sys
    if str(_PKG_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(_PKG_ROOT / "src"))
    from sfb.ml.base_config import BaseTrainingConfig
    assert BaseTrainingConfig().randomize_facings is False


def test_no_curriculum_reenables_facing_for_next_league():
    """Guard: the next-league curriculum file contains no 'randomize_facings: true'."""
    text = NEXT_LEAGUE.read_text()
    import re
    for m in re.finditer(r'randomize_facings:\s*(\w+)', text):
        assert m.group(1).lower() == "false", f"facing re-enabled: {m.group(0)}"
