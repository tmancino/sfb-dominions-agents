"""Deviation-driven auto-curriculum — red-green TDD.

After each eval the league reweights its ship_distribution toward the factions
whose mirror win-rate deviates MOST from 50%. The fidelity thesis says a
faithful engine+agent yields ~50% per-faction mirror; a faction far from 50%
is where the policy is least balanced, so it gets MORE training mass next iter.

Pure function: deviation_curriculum_weights(per_faction_win_rate, ...) ->
normalized weights summing to 1.0, one per faction. Goodhart guardrail: this
shapes the TRAINING DISTRIBUTION (where we sample), never the reward.
"""

import pytest
from sfb.ml.deviation_curriculum import deviation_curriculum_weights


def test_uniform_when_all_at_fifty():
    """All factions at 50% -> uniform weights (nothing to correct)."""
    wr = {"fed": 0.5, "kzinti": 0.5, "gorn": 0.5}
    w = deviation_curriculum_weights(wr)
    assert pytest.approx(sum(w.values()), abs=1e-9) == 1.0
    for v in w.values():
        assert pytest.approx(v, abs=1e-9) == 1.0 / 3


def test_weights_sum_to_one():
    wr = {"fed": 0.13, "kzinti": 0.93, "gorn": 0.40, "lyran": 0.55}
    w = deviation_curriculum_weights(wr)
    assert pytest.approx(sum(w.values()), abs=1e-9) == 1.0


def test_largest_deviation_gets_most_mass():
    """fed at 0.13 (dev 0.37) and kzinti at 0.93 (dev 0.43) deviate most;
    a near-50 faction gets the least mass."""
    wr = {"fed": 0.13, "kzinti": 0.93, "gorn": 0.48}
    w = deviation_curriculum_weights(wr)
    assert w["kzinti"] > w["fed"] > w["gorn"], w


def test_deviation_is_symmetric_above_and_below_fifty():
    """A faction at 0.30 (dev .20 below) and one at 0.70 (dev .20 above) get
    equal weight — deviation is |wr - 0.5|, sign-agnostic."""
    wr = {"low": 0.30, "high": 0.70}
    w = deviation_curriculum_weights(wr)
    assert pytest.approx(w["low"], abs=1e-9) == w["high"]


def test_floor_keeps_every_faction_represented():
    """Even a perfectly-balanced faction keeps a minimum sampling weight so the
    league never drops a race entirely (avoids catastrophic forgetting)."""
    wr = {"fed": 0.13, "kzinti": 0.93, "balanced": 0.50}
    w = deviation_curriculum_weights(wr, floor=0.05)
    assert w["balanced"] >= 0.05 - 1e-9


def test_temperature_sharpens_or_flattens():
    """Higher temperature concentrates mass on the worst faction; lower flattens."""
    wr = {"fed": 0.20, "kzinti": 0.90, "gorn": 0.45}
    sharp = deviation_curriculum_weights(wr, temperature=4.0, floor=0.0)
    flat = deviation_curriculum_weights(wr, temperature=0.5, floor=0.0)
    # The worst faction (kzinti, dev .40) gets a larger share when sharper.
    assert sharp["kzinti"] > flat["kzinti"]


def test_empty_input_raises():
    with pytest.raises(ValueError):
        deviation_curriculum_weights({})


def test_to_ship_distribution_round_trips_faction_keys():
    """Helper turns the weight dict into the ship_distribution mirror list the
    env consumes: [{own: X, opponent: X, weight: w}, ...]."""
    from sfb.ml.deviation_curriculum import weights_to_mirror_distribution

    fac_to_ship = {"fed": "fed/tcc", "kzinti": "kzinti/tcc"}
    w = {"fed": 0.6, "kzinti": 0.4}
    dist = weights_to_mirror_distribution(w, fac_to_ship)
    assert {d["own"] for d in dist} == {"fed/tcc", "kzinti/tcc"}
    for d in dist:
        assert d["own"] == d["opponent"]
    assert pytest.approx(sum(d["weight"] for d in dist), abs=1e-9) == 1.0


def test_write_curriculum_override_emits_valid_override(tmp_path):
    """The writer produces a train.py-compatible override JSON with a mirror
    ship_distribution and a _meta block."""
    import json

    from sfb.ml.deviation_curriculum import write_curriculum_override

    wr = {"fed": 0.13, "kzinti": 0.93, "gorn": 0.50}
    f2s = {"fed": "fed/tcc", "kzinti": "kzinti/tcc", "gorn": "gorn/tcc"}
    out = tmp_path / "iter_001_override.json"
    write_curriculum_override(
        wr, f2s, str(out), stage_id="kite_generalist_train", applied_after_iter=0
    )
    assert out.exists()
    payload = json.loads(out.read_text())
    assert payload["_meta"]["authored_by"] == "deviation_curriculum"
    sd = payload["ship_distribution"]
    assert len(sd) == 3
    assert {d["own"] for d in sd} == {"fed/tcc", "kzinti/tcc", "gorn/tcc"}
    assert pytest.approx(sum(d["weight"] for d in sd), abs=1e-9) == 1.0
    # kzinti deviates most -> heaviest mirror weight.
    by_ship = {d["own"]: d["weight"] for d in sd}
    assert by_ship["kzinti/tcc"] == max(by_ship.values())
