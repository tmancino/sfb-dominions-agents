"""Tests for SFBPolicyNetwork — forward pass, action masking, gradients."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sfb.ml.policy import SFBPolicyNetwork


class TestSFBPolicyNetworkForward:
    """Forward pass shape and behavior tests."""

    def test_forward_default_shapes(self):
        """obs(1, 72) -> logits(1, 24), value(1,)."""
        net = SFBPolicyNetwork()
        obs = torch.randn(1, 72)
        logits, value = net(obs)
        assert logits.shape == (1, 24)
        assert value.shape == (1,)

    def test_forward_batch(self):
        """Batched forward pass with batch_size=8."""
        net = SFBPolicyNetwork()
        obs = torch.randn(8, 72)
        logits, value = net(obs)
        assert logits.shape == (8, 24)
        assert value.shape == (8,)

    def test_forward_custom_dims(self):
        """Custom obs_dim and n_actions."""
        net = SFBPolicyNetwork(obs_dim=32, n_actions=10, hidden_sizes=(64,))
        obs = torch.randn(4, 32)
        logits, value = net(obs)
        assert logits.shape == (4, 10)
        assert value.shape == (4,)

    def test_forward_single_hidden_layer(self):
        """Network with a single hidden layer."""
        net = SFBPolicyNetwork(hidden_sizes=(128,))
        obs = torch.randn(1, 72)
        logits, value = net(obs)
        assert logits.shape == (1, 24)
        assert value.shape == (1,)

    def test_forward_three_hidden_layers(self):
        """Network with three hidden layers."""
        net = SFBPolicyNetwork(hidden_sizes=(256, 128, 64))
        obs = torch.randn(2, 72)
        logits, value = net(obs)
        assert logits.shape == (2, 24)
        assert value.shape == (2,)

    def test_logits_are_finite_without_mask(self):
        """All logits should be finite when no mask is applied."""
        net = SFBPolicyNetwork()
        obs = torch.randn(1, 72)
        logits, _ = net(obs)
        assert torch.isfinite(logits).all()


class TestActionMasking:
    """Action masking sets illegal actions to -inf."""

    def test_masked_actions_get_neg_inf(self):
        """Masked-out actions should have -inf logits."""
        net = SFBPolicyNetwork()
        obs = torch.randn(1, 72)
        mask = torch.zeros(1, 24, dtype=torch.bool)
        mask[0, 0] = True  # Only action 0 is legal
        mask[0, 5] = True  # and action 5

        logits, _ = net(obs, action_mask=mask)
        # Legal actions should be finite
        assert torch.isfinite(logits[0, 0])
        assert torch.isfinite(logits[0, 5])
        # Illegal actions should be -inf
        assert logits[0, 1] == float("-inf")
        assert logits[0, 2] == float("-inf")

    def test_softmax_after_masking_is_zero_for_illegal(self):
        """Softmax of masked logits gives 0 for illegal actions."""
        net = SFBPolicyNetwork()
        obs = torch.randn(1, 72)
        mask = torch.zeros(1, 24, dtype=torch.bool)
        mask[0, 3] = True
        mask[0, 7] = True

        logits, _ = net(obs, action_mask=mask)
        probs = torch.softmax(logits, dim=-1)
        # Illegal actions should have 0 probability
        for i in range(24):
            if i not in (3, 7):
                assert probs[0, i].item() == pytest.approx(0.0, abs=1e-7)
        # Legal actions should have positive probability
        assert probs[0, 3].item() > 0
        assert probs[0, 7].item() > 0

    def test_no_mask_leaves_all_logits_unchanged(self):
        """Without a mask, all logits should be finite (no -inf)."""
        net = SFBPolicyNetwork()
        obs = torch.randn(1, 72)
        logits, _ = net(obs, action_mask=None)
        assert torch.isfinite(logits).all()


class TestGradientFlow:
    """Gradients flow through both policy and value heads."""

    def test_gradient_flows_through_policy_head(self):
        """Policy head loss produces gradients in shared layers."""
        net = SFBPolicyNetwork()
        obs = torch.randn(4, 72)
        logits, _ = net(obs)
        loss = logits.sum()
        loss.backward()

        # Check shared layer has gradients
        first_linear = net.shared[0]
        assert first_linear.weight.grad is not None
        assert first_linear.weight.grad.abs().sum() > 0

        # Check policy head has gradients
        assert net.policy_head.weight.grad is not None
        assert net.policy_head.weight.grad.abs().sum() > 0

    def test_gradient_flows_through_value_head(self):
        """Value head loss produces gradients in shared layers."""
        net = SFBPolicyNetwork()
        obs = torch.randn(4, 72)
        _, value = net(obs)
        loss = value.sum()
        loss.backward()

        first_linear = net.shared[0]
        assert first_linear.weight.grad is not None
        assert net.value_head.weight.grad is not None

    def test_both_heads_get_gradients(self):
        """Combined loss flows to both heads."""
        net = SFBPolicyNetwork()
        obs = torch.randn(4, 72)
        logits, value = net(obs)
        loss = logits.mean() + value.mean()
        loss.backward()

        assert net.policy_head.weight.grad is not None
        assert net.value_head.weight.grad is not None
        assert net.policy_head.weight.grad.abs().sum() > 0
        assert net.value_head.weight.grad.abs().sum() > 0


class TestGetActionAndValue:
    """get_action_and_value returns correct shapes."""

    def test_sampling_mode_shapes(self):
        """Without action arg, samples new action."""
        net = SFBPolicyNetwork()
        obs = torch.randn(1, 72)
        action, log_prob, entropy, value = net.get_action_and_value(obs)
        assert action.shape == (1,)
        assert log_prob.shape == (1,)
        assert entropy.shape == (1,)
        assert value.shape == (1,)

    def test_evaluation_mode_shapes(self):
        """With action arg, computes log_prob of given action."""
        net = SFBPolicyNetwork()
        obs = torch.randn(4, 72)
        given_action = torch.tensor([0, 1, 2, 3])
        action, log_prob, entropy, value = net.get_action_and_value(
            obs, action=given_action
        )
        assert torch.equal(action, given_action)
        assert log_prob.shape == (4,)
        assert entropy.shape == (4,)
        assert value.shape == (4,)

    def test_action_within_range(self):
        """Sampled action index is within [0, n_actions)."""
        net = SFBPolicyNetwork(n_actions=10)
        obs = torch.randn(16, 72)
        action, _, _, _ = net.get_action_and_value(obs)
        assert (action >= 0).all()
        assert (action < 10).all()

    def test_with_action_mask(self):
        """Sampled action respects action mask."""
        net = SFBPolicyNetwork()
        obs = torch.randn(32, 72)
        mask = torch.zeros(32, 24, dtype=torch.bool)
        mask[:, 5] = True  # Only action 5 is legal

        action, _, _, _ = net.get_action_and_value(obs, action_mask=mask)
        assert (action == 5).all()

    def test_log_prob_is_negative(self):
        """Log probabilities should be <= 0."""
        net = SFBPolicyNetwork()
        obs = torch.randn(8, 72)
        _, log_prob, _, _ = net.get_action_and_value(obs)
        assert (log_prob <= 0).all()

    def test_entropy_is_nonnegative(self):
        """Entropy of a distribution should be >= 0."""
        net = SFBPolicyNetwork()
        obs = torch.randn(8, 72)
        _, _, entropy, _ = net.get_action_and_value(obs)
        assert (entropy >= -1e-6).all()  # small tolerance for numerical issues


class TestGetValue:
    """get_value returns only the value estimate."""

    def test_get_value_shape(self):
        net = SFBPolicyNetwork()
        obs = torch.randn(4, 72)
        value = net.get_value(obs)
        assert value.shape == (4,)

    def test_get_value_matches_forward(self):
        """get_value should return same values as forward pass."""
        net = SFBPolicyNetwork()
        obs = torch.randn(4, 72)
        _, fwd_value = net(obs)
        gv_value = net.get_value(obs)
        assert torch.allclose(fwd_value, gv_value, atol=1e-6)
