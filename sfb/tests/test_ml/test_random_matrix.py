"""Red-green tests for the random-vs-random race matrix eval core.

Pure engine-fidelity oracle: uniform-random over the legal action mask on BOTH
sides. The reusable pieces under test are the masked-uniform action picker and
the per-cell aggregation (W/L/D + decisive win% + contact%). We do NOT test a
full engine game here (slow, non-deterministic at the rules layer); the game
runner is exercised by the script's own smoke.
"""
import numpy as np
import pytest
from sfb.bench.random_matrix import (
    aggregate_cell,
    masked_uniform_action,
)


def test_masked_uniform_picks_only_legal():
    rng = np.random.RandomState(0)
    mask = np.array([False, True, False, True, True], dtype=bool)
    legal = {1, 3, 4}
    for _ in range(200):
        a = masked_uniform_action(mask, rng)
        assert a in legal, f"picked illegal action {a}"


def test_masked_uniform_covers_all_legal_over_many_draws():
    rng = np.random.RandomState(1)
    mask = np.array([True, False, True, True], dtype=bool)
    seen = {masked_uniform_action(mask, rng) for _ in range(500)}
    assert seen == {0, 2, 3}, seen


def test_masked_uniform_no_legal_returns_zero():
    rng = np.random.RandomState(2)
    mask = np.zeros(5, dtype=bool)
    assert masked_uniform_action(mask, rng) == 0


def test_masked_uniform_is_deterministic_under_seed():
    m = np.array([True, True, True, True], dtype=bool)
    a = [masked_uniform_action(m, np.random.RandomState(7)) for _ in range(3)]
    # Same seed each call -> identical first draw.
    assert a[0] == a[1] == a[2]


def test_aggregate_cell_counts_and_rates():
    # 5 W, 3 L, 2 D; 8 made contact.
    games = (
        [("W", True)] * 5 + [("L", True)] * 2 + [("L", False)] * 1 + [("D", False)] * 2
    )
    cell = aggregate_cell(games)
    assert cell["wins"] == 5
    assert cell["losses"] == 3
    assert cell["draws"] == 2
    assert cell["n"] == 10
    # decisive = W+L = 8; win% among decisive = 5/8
    assert cell["decisive"] == 8
    assert cell["win_rate_decisive"] == pytest.approx(5 / 8)
    # contact% = 7/10
    assert cell["contact_rate"] == pytest.approx(7 / 10)


def test_aggregate_cell_all_draws_is_flagged_uninformative():
    games = [("D", False)] * 20
    cell = aggregate_cell(games)
    assert cell["decisive"] == 0
    # No decisive games -> win_rate_decisive is None (NOT a fabricated 0 or 50).
    assert cell["win_rate_decisive"] is None
    assert cell["contact_rate"] == 0.0
