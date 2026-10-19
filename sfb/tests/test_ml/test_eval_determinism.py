"""Regression tests for SFB eval determinism (sfb/eval-determinism).

THE BUG (smoking gun): evaluating the SAME checkpoint at max_turns=20 vs 40
gave 15 wins at t20 but only 8 at t40 — impossible under a deterministic eval,
because any game won by a kill on/before turn 20 must still be a win at turn 40
(t40 wins must be a SUPERSET of t20 wins). The cause: the eval ran games through
``SingleAgentWrapper`` -> ``SFBEnv.reset(seed=...)``, but that reset:
  1. drew the scenario-variation seed from the module-global ``random`` instead
     of the per-game seed (positions/damage/facings non-reproducible), and
  2. never reseeded ``state.dice`` (the combat to-hit / DAC DiceRoller), which
     ``setup_game_from_scenario`` builds from entropy.
So every run was an independent SAMPLE, not a reproduction. The fix threads the
per-game seed into the global RNGs, the scenario-variation seed, and the combat
DiceRoller in ``SFBEnv.reset``.

These tests run real games (slow) and assert:
  - same (seed, max_turns) twice -> identical outcomes, and
  - the superset property: every t20 win is also a t40 win.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# eval_per_faction.py lives in scripts/, not the importable package.
_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

pytest.importorskip("pettingzoo")
import eval_per_faction as E  # noqa: E402

# A loadable kite-generalist checkpoint (padded n_actions=64) on the v29 engine.
_CKPT = Path(
    "<REDACTED_PATH>"
    "agents/tiberius/v26_corrected_engine_strict_20260610_181637/runA/"
    "kite_generalist_train/iter_004/checkpoints/"
    "kite_generalist_train_iter4_step20000.pt"
)

# Same opponent the original bug report used (kzinti was the 15->8 cell).
_OPP = "kzinti/tcc"


def _has_ckpt() -> bool:
    return _CKPT.exists()


requires_ckpt = pytest.mark.skipif(
    not _has_ckpt(), reason=f"eval checkpoint not present: {_CKPT}"
)


def _play(net, obs_dim, n_actions, seeds, max_turns):
    agent = E.SinglePolicyAgent(net)
    return [
        E._run_one_game(agent, _OPP, obs_dim, n_actions, max_turns, s)
        for s in seeds
    ]


@pytest.mark.slow
@requires_ckpt
def test_same_seed_same_outcome_is_reproducible():
    """RED before fix / GREEN after: identical (checkpoint, seed, max_turns)
    twice must yield byte-identical per-game outcomes."""
    net, obs_dim, n_actions = E._load_policy(str(_CKPT))
    seeds = list(range(5))
    run1 = _play(net, obs_dim, n_actions, seeds, max_turns=20)
    run2 = _play(net, obs_dim, n_actions, seeds, max_turns=20)
    assert run1 == run2, (
        f"eval is non-deterministic: {run1} != {run2} for seeds {seeds}"
    )


@pytest.mark.slow
@requires_ckpt
def test_t20_wins_are_subset_of_t40_wins():
    """RED before fix / GREEN after: the superset property. Any game won at
    max_turns=20 must still be a win at max_turns=40 (more time cannot turn a
    landed kill into a loss). Violated only when the dice/laydown differ between
    the two runs — i.e. when the eval is non-deterministic."""
    net, obs_dim, n_actions = E._load_policy(str(_CKPT))
    seeds = list(range(8))
    t20 = _play(net, obs_dim, n_actions, seeds, max_turns=20)
    t40 = _play(net, obs_dim, n_actions, seeds, max_turns=40)
    w20 = {s for s, o in zip(seeds, t20) if o == "W"}
    w40 = {s for s, o in zip(seeds, t40) if o == "W"}
    assert w20 <= w40, (
        f"superset violated: won@t20 but lost@t40 for seeds {sorted(w20 - w40)} "
        f"(t20={t20}, t40={t40})"
    )
