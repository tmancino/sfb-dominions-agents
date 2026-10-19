"""20-turn floor (Tom directive 2026-06-18): EVERY full game must allow >=20 turns.

A sub-20 cap manufactures draws — a game that would resolve decisively at turn
16-19 is forced to a draw, inflating the draw rate. This pins the structural
defaults and every full-game curriculum at >=20. Tactical DRILLS (drill_*,
DrillConfig) are deliberately short single-skill exercises (3-5 turn fire-timing
probes), NOT full games, and are explicitly out of scope here.
"""
import re
from pathlib import Path

import pytest

_PKG_ROOT = Path(__file__).resolve().parents[2]
TURN_FLOOR = 20


def test_base_config_default_at_floor():
    from sfb.ml.base_config import BaseTrainingConfig
    assert BaseTrainingConfig().max_turns >= TURN_FLOOR


def test_scenario_definition_default_at_floor():
    # dataclass default
    import dataclasses

    from sfb.scenario.scenario import ScenarioDefinition
    fields = {f.name: f for f in dataclasses.fields(ScenarioDefinition)}
    assert fields["max_turns"].default >= TURN_FLOOR


def test_eval_harness_defaults_at_floor():
    # eval_per_faction + eval_benchmark argparse defaults
    for script in ["scripts/eval_per_faction.py", "scripts/eval_benchmark.py"]:
        text = (_PKG_ROOT / script).read_text()
        m = re.search(r'--max-turns".*?default=(\d+)', text, re.S)
        assert m, f"{script}: no --max-turns default found"
        assert int(m.group(1)) >= TURN_FLOOR, f"{script} default {m.group(1)} < {TURN_FLOOR}"


@pytest.mark.parametrize("curric", sorted((_PKG_ROOT / "curricula").glob("*.yaml")))
def test_full_game_curricula_at_floor(curric):
    """Every max_turns: N in a (non-drill) curriculum must be >= 20."""
    if "drill" in curric.name.lower():
        pytest.skip("drills are deliberately short tactical probes, out of scope")
    text = curric.read_text()
    for m in re.finditer(r'^\s*max_turns:\s*(\d+)', text, re.M):
        assert int(m.group(1)) >= TURN_FLOOR, (
            f"{curric.name}: max_turns {m.group(1)} < {TURN_FLOOR} floor"
        )
