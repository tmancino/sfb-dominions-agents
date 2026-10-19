"""TDD: committed gate adds a CONTACT-aware metric WITHOUT changing win_rate.

The turn-1 self-disengage artifact: a ship can legally complete a C7
disengagement from a far spawn before any fight (min engagement range never
enters the combat band). These no-contact games inflate the denominator and
deflate kill_all (tholian kill_all 40 vs kill_real 86). We add win_rate_contested
(kills among games that made contact) ALONGSIDE the sacred win_rate (all games,
draw==loss) — never replacing it.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("efp", str(_root / "scripts" / "eval_per_faction.py"))
efp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(efp)


def test_contact_range_constant_is_combat_band():
    # Contact = ships closed to the weapons band (<=8 hex covers phaser/photon).
    assert efp.CONTACT_RANGE == 8


def test_contested_rate_helper_excludes_nocontact():
    # rows: (outcome, made_contact)
    games = [("W", True), ("D", True), ("D", False), ("L", True)]
    # win_rate (sacred): kills / ALL = 1/4
    assert efp._win_rate(games) == pytest.approx(0.25)
    # contested: kills / contacted = 1/3 (the no-contact draw is dropped)
    assert efp._win_rate_contested(games) == pytest.approx(1 / 3)


def test_contested_rate_zero_contact_no_div0():
    games = [("D", False), ("D", False)]
    assert efp._win_rate_contested(games) == 0.0
    assert efp._win_rate(games) == 0.0


def test_made_contact_count():
    games = [("W", True), ("D", False), ("L", True), ("D", False)]
    assert efp._n_contacted(games) == 2
