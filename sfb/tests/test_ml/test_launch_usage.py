"""Red-green tests for the shuttle/wild-weasel launch-usage counter core.

Diagnostic: how often are LAUNCH_SHUTTLE / LAUNCH_WILD_WEASEL (a) LEGAL in the
live action mask and (b) actually SELECTED. The reusable core is a per-game
tally that distinguishes the two failure modes the task cares about:
  - never legal (capability-completeness / mask gap), vs
  - legal-but-never-chosen (no reward payoff for the decoy).
"""
import numpy as np
import pytest
from sfb.bench.launch_usage import LaunchTally


def test_tally_counts_legal_and_selected():
    t = LaunchTally(action_indices={"LAUNCH_SHUTTLE": 37, "LAUNCH_WILD_WEASEL": 39})
    mask = np.zeros(64, dtype=bool)
    mask[37] = True  # shuttle legal, weasel not
    # step 1: shuttle legal, selected action = 37 (shuttle chosen)
    t.observe_step(mask, selected=37)
    # step 2: shuttle legal, selected = 5 (something else)
    t.observe_step(mask, selected=5)
    s = t.summary()
    assert s["LAUNCH_SHUTTLE"]["steps_legal"] == 2
    assert s["LAUNCH_SHUTTLE"]["steps_selected"] == 1
    assert s["LAUNCH_WILD_WEASEL"]["steps_legal"] == 0
    assert s["LAUNCH_WILD_WEASEL"]["steps_selected"] == 0


def test_game_boundary_tracks_per_game_launch():
    t = LaunchTally(action_indices={"LAUNCH_SHUTTLE": 37, "LAUNCH_WILD_WEASEL": 39})
    mask = np.zeros(64, dtype=bool)
    mask[37] = True
    mask[39] = True
    # game A: weasel selected once
    t.observe_step(mask, selected=39)
    t.end_game()
    # game B: nothing launched
    t.observe_step(mask, selected=1)
    t.end_game()
    s = t.summary()
    assert s["n_games"] == 2
    assert s["LAUNCH_WILD_WEASEL"]["games_with_selection"] == 1
    assert s["LAUNCH_SHUTTLE"]["games_with_selection"] == 0


def test_never_legal_is_distinguished_from_legal_never_chosen():
    t = LaunchTally(action_indices={"LAUNCH_SHUTTLE": 37, "LAUNCH_WILD_WEASEL": 39})
    # weasel NEVER legal; shuttle legal but never chosen.
    mask = np.zeros(64, dtype=bool)
    mask[37] = True
    for _ in range(10):
        t.observe_step(mask, selected=0)
    t.end_game()
    s = t.summary()
    # weasel: 0 legal -> never-legal (mask/capability gap)
    assert s["LAUNCH_WILD_WEASEL"]["steps_legal"] == 0
    assert s["LAUNCH_WILD_WEASEL"]["verdict"] == "never_legal"
    # shuttle: legal 10x, chosen 0 -> legal-but-never-chosen (reward gap)
    assert s["LAUNCH_SHUTTLE"]["steps_legal"] == 10
    assert s["LAUNCH_SHUTTLE"]["steps_selected"] == 0
    assert s["LAUNCH_SHUTTLE"]["verdict"] == "legal_never_chosen"


def test_verdict_used_when_selected():
    t = LaunchTally(action_indices={"LAUNCH_SHUTTLE": 37})
    mask = np.zeros(64, dtype=bool)
    mask[37] = True
    t.observe_step(mask, selected=37)
    t.end_game()
    assert t.summary()["LAUNCH_SHUTTLE"]["verdict"] == "used"


def test_launches_per_game_metric():
    t = LaunchTally(action_indices={"LAUNCH_SHUTTLE": 37})
    mask = np.zeros(64, dtype=bool)
    mask[37] = True
    t.observe_step(mask, selected=37)
    t.observe_step(mask, selected=37)
    t.end_game()
    t.observe_step(mask, selected=1)
    t.end_game()
    s = t.summary()
    # 2 selections over 2 games = 1.0 per game
    assert s["LAUNCH_SHUTTLE"]["selections_per_game"] == pytest.approx(2 / 2)
