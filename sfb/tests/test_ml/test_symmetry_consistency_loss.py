"""Symmetry-consistency aux loss — red-green TDD.

The frame-invariant obs makes slot-0 and slot-1 BITWISE-IDENTICAL on the
board-centered mirror_balanced laydown. The symmetry-consistency loss is a
small auxiliary regularizer (NOT primary reward — Goodhart guardrail) that
penalizes any divergence between the policy's action distribution on the two
mirror slots. On frame-invariant obs it sits ~0; that near-zero is itself a
LIVE invariant check — if the obs ever regresses to encoding absolute board
orientation, the two slot distributions diverge and this term spikes.

Implemented as a symmetric KL between the two masked action distributions,
averaged over the pair batch.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn
from sfb.ml.config import TrainingConfig
from sfb.ml.policy import SFBPolicyNetwork
from sfb.ml.ppo import PPOTrainer, symmetry_consistency_loss


class _ToyPolicy(nn.Module):
    """Minimal policy with the (logits, value) forward contract."""

    def __init__(self, obs_dim=8, n_actions=5):
        super().__init__()
        self.lin = nn.Linear(obs_dim, n_actions)
        self.val = nn.Linear(obs_dim, 1)

    def forward(self, obs, action_mask=None):
        logits = self.lin(obs)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, float("-inf"))
        return logits, self.val(obs).squeeze(-1)


def _mask(n_rows, n_actions, legal):
    m = torch.zeros(n_rows, n_actions, dtype=torch.bool)
    m[:, legal] = True
    return m


def test_identical_slots_give_near_zero_loss():
    """Frame-invariant mirror: slot-0 obs == slot-1 obs -> loss ~= 0."""
    torch.manual_seed(0)
    pol = _ToyPolicy()
    obs = torch.randn(4, 8)
    mask = _mask(4, 5, [0, 1, 2, 3, 4])
    loss = symmetry_consistency_loss(pol, obs, obs, mask, mask)
    assert float(loss) < 1e-6, f"identical slots must give ~0 loss, got {float(loss)}"


def test_different_slots_give_positive_loss():
    """Divergent obs (a frame leak) -> strictly positive penalty."""
    torch.manual_seed(0)
    pol = _ToyPolicy()
    obs_a = torch.randn(4, 8)
    obs_b = torch.randn(4, 8)
    mask = _mask(4, 5, [0, 1, 2, 3, 4])
    loss = symmetry_consistency_loss(pol, obs_a, obs_b, mask, mask)
    assert float(loss) > 1e-4, f"divergent slots must penalize, got {float(loss)}"


def test_loss_is_differentiable():
    """Must produce gradients so it can be added to the PPO total loss."""
    torch.manual_seed(0)
    pol = _ToyPolicy()
    obs_a = torch.randn(4, 8)
    obs_b = torch.randn(4, 8)
    mask = _mask(4, 5, [0, 1, 2, 3, 4])
    loss = symmetry_consistency_loss(pol, obs_a, obs_b, mask, mask)
    loss.backward()
    grads = [p.grad for p in pol.parameters() if p.grad is not None]
    assert grads, "symmetry loss produced no gradients"
    assert any(g.abs().sum() > 0 for g in grads), "all gradients are zero"


def test_loss_is_symmetric_in_its_arguments():
    """Symmetric KL: swapping slot-0/slot-1 yields the same scalar."""
    torch.manual_seed(0)
    pol = _ToyPolicy()
    obs_a = torch.randn(4, 8)
    obs_b = torch.randn(4, 8)
    mask = _mask(4, 5, [0, 1, 2, 3, 4])
    ab = float(symmetry_consistency_loss(pol, obs_a, obs_b, mask, mask))
    ba = float(symmetry_consistency_loss(pol, obs_b, obs_a, mask, mask))
    assert abs(ab - ba) < 1e-6, f"loss must be symmetric, got {ab} vs {ba}"


# ── Integration: wired into PPOTrainer.update() ──────────────────────


def _make_obs(val=0.0):
    return np.full(72, val, dtype=np.float32)


def _make_mask72(legal=(0, 1, 2, 3)):
    m = np.zeros(24, dtype=bool)
    for i in legal:
        m[i] = True
    return m


def _fill(trainer, n=32):
    for i in range(n):
        obs = _make_obs(float(i))
        mask = _make_mask72()
        a, lp, v = trainer.collect_step(obs, mask)
        trainer.store_transition(obs, a, lp, v, 0.1 * (i % 5), i == n - 1, mask)


def test_config_field_defaults_off_and_in_to_dict():
    cfg = TrainingConfig()
    assert cfg.sym_consistency_coeff == 0.0
    assert cfg.to_dict()["sym_consistency_coeff"] == 0.0


def test_update_emits_sym_metric_and_stays_zero_on_identical_pairs():
    pol = SFBPolicyNetwork(obs_dim=72, n_actions=24)
    cfg = TrainingConfig(n_epochs=1, batch_size=32, sym_consistency_coeff=0.05)
    tr = PPOTrainer(pol, cfg)
    obs = torch.randn(8, 72)
    mask = torch.zeros(8, 24, dtype=torch.bool)
    mask[:, :4] = True
    tr.set_symmetry_pairs(obs, obs, mask, mask)  # identical slots
    _fill(tr)
    out = tr.update(_make_obs(0.0))
    assert "sym_consistency_loss" in out
    assert out["sym_consistency_loss"] < 1e-5, out["sym_consistency_loss"]


def test_update_runs_without_pairs_when_coeff_zero():
    pol = SFBPolicyNetwork(obs_dim=72, n_actions=24)
    tr = PPOTrainer(pol, TrainingConfig(n_epochs=1, batch_size=32))
    _fill(tr)
    out = tr.update(_make_obs(0.0))
    assert out["sym_consistency_loss"] == 0.0
