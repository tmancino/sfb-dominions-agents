"""Tests for TiberiusAgent modular sub-network architecture.

Covers:
- TiberiusAgent forward pass with each head
- Routing logic (EAF -> eaf, fire -> fire, movement -> movement, fallback -> aux)
- Per-head gradient isolation
- Action masking per-head
- get_action_and_value shape correctness
- Head swap: save one head, load into different agent
- SharedEncoder gradient flow through all heads
- Backward compat: SFBPolicyNetwork still works
"""
from __future__ import annotations

import tempfile

import pytest

torch = pytest.importorskip("torch")

from sfb.ml.config import TrainingConfig
from sfb.ml.policy import ActionHead, SFBPolicyNetwork, TiberiusAgent
from sfb.protocol.game_protocol import ActionType

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def agent():
    """Default TiberiusAgent."""
    return TiberiusAgent(obs_dim=101)


@pytest.fixture
def batch_obs():
    """Batch of random observations."""
    return torch.randn(4, 101)


@pytest.fixture
def single_obs():
    """Single observation (unsqueezed)."""
    return torch.randn(1, 101)


# ---------------------------------------------------------------------------
# ActionHead unit tests
# ---------------------------------------------------------------------------

class TestActionHead:
    def test_forward_shapes(self):
        head = ActionHead(input_dim=256, n_actions=7, name="test")
        features = torch.randn(4, 256)
        logits, value = head.forward(features)
        assert logits.shape == (4, 7)
        assert value.shape == (4,)

    def test_forward_with_mask(self):
        head = ActionHead(input_dim=256, n_actions=5, name="test")
        features = torch.randn(2, 256)
        mask = torch.tensor([[True, False, True, False, True],
                             [False, True, False, True, False]])
        logits, value = head.forward(features, action_mask=mask)
        assert logits[0, 1] == float("-inf")
        assert logits[0, 3] == float("-inf")
        assert logits[1, 0] == float("-inf")

    def test_get_action_and_value_sample(self):
        head = ActionHead(input_dim=256, n_actions=7, name="test")
        features = torch.randn(3, 256)
        action, log_prob, entropy, value = head.get_action_and_value(features)
        assert action.shape == (3,)
        assert log_prob.shape == (3,)
        assert entropy.shape == (3,)
        assert value.shape == (3,)
        # Actions should be valid indices
        assert (action >= 0).all() and (action < 7).all()

    def test_get_action_and_value_evaluate(self):
        head = ActionHead(input_dim=256, n_actions=7, name="test")
        features = torch.randn(3, 256)
        given_actions = torch.tensor([0, 3, 6])
        action, log_prob, entropy, value = head.get_action_and_value(
            features, action=given_actions
        )
        assert torch.equal(action, given_actions)


# ---------------------------------------------------------------------------
# TiberiusAgent construction
# ---------------------------------------------------------------------------

class TestTiberiusConstruction:
    def test_has_all_heads(self, agent):
        assert set(agent.heads.keys()) == {"movement", "eaf", "fire", "aux"}

    def test_head_action_dims(self, agent):
        # Verify structural invariants for the current action space:
        # movement=11 (10 maneuvers + ZERO_ENERGY_TURN), eaf=5, fire=6, aux=25.
        assert agent.movement_head.n_actions == 11
        assert agent.eaf_head.n_actions == 5
        assert agent.fire_head.n_actions == 6
        assert agent.aux_head.n_actions == 25

    def test_shared_encoder_exists(self, agent):
        assert agent.shared_encoder is not None
        # Should contain Linear + LayerNorm + ReLU layers
        linear_count = sum(
            1 for m in agent.shared_encoder if isinstance(m, torch.nn.Linear)
        )
        assert linear_count >= 2  # at least two hidden layers

    def test_custom_dims(self):
        agent = TiberiusAgent(
            obs_dim=50, n_movement=3, n_eaf=10, n_fire=2, n_aux=8,
            encoder_hidden=(128,), encoder_output=64,
        )
        assert agent.obs_dim == 50
        assert agent.movement_head.n_actions == 3
        assert agent.eaf_head.n_actions == 10
        assert agent.fire_head.n_actions == 2
        assert agent.aux_head.n_actions == 8


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------

class TestTiberiusForward:
    @pytest.mark.parametrize("head_name", ["movement", "eaf", "fire", "aux"])
    def test_forward_each_head(self, agent, batch_obs, head_name):
        logits, value = agent.forward(batch_obs, active_head=head_name)
        # Expected n_actions is read from the head itself, not hardcoded
        expected_n = agent.heads[head_name].n_actions
        assert logits.shape == (4, expected_n)
        assert value.shape == (4,)

    def test_forward_requires_active_head(self, agent, batch_obs):
        with pytest.raises(ValueError, match="active_head must be specified"):
            agent.forward(batch_obs)

    def test_forward_invalid_head(self, agent, batch_obs):
        with pytest.raises(ValueError, match="Unknown head"):
            agent.forward(batch_obs, active_head="bogus")

    def test_forward_with_mask(self, agent, single_obs):
        n_mov = agent.movement_head.n_actions
        mask = torch.zeros(1, n_mov, dtype=torch.bool)
        mask[0, 2] = True
        mask[0, 5] = True
        logits, _ = agent.forward(single_obs, action_mask=mask, active_head="movement")
        # Non-legal actions should be -inf
        for i in range(n_mov):
            if i not in (2, 5):
                assert logits[0, i] == float("-inf")


# ---------------------------------------------------------------------------
# get_action_and_value
# ---------------------------------------------------------------------------

class TestTiberiusActionValue:
    @pytest.mark.parametrize("head_name", ["movement", "eaf", "fire", "aux"])
    def test_shapes(self, agent, batch_obs, head_name):
        action, log_prob, entropy, value = agent.get_action_and_value(
            batch_obs, active_head_name=head_name,
        )
        n_actions = agent.heads[head_name].n_actions
        assert action.shape == (4,)
        assert log_prob.shape == (4,)
        assert entropy.shape == (4,)
        assert value.shape == (4,)
        assert (action >= 0).all() and (action < n_actions).all()

    def test_requires_head_name(self, agent, batch_obs):
        with pytest.raises(ValueError, match="active_head_name must be specified"):
            agent.get_action_and_value(batch_obs)

    def test_evaluate_given_action(self, agent, single_obs):
        given = torch.tensor([2])
        action, lp, ent, val = agent.get_action_and_value(
            single_obs, action=given, active_head_name="movement",
        )
        assert torch.equal(action, given)

    def test_masking_respected(self, agent, single_obs):
        mask = torch.zeros(1, 6, dtype=torch.bool)
        mask[0, 3] = True  # Only action 3 is legal
        action, _, _, _ = agent.get_action_and_value(
            single_obs, action_mask=mask, active_head_name="fire",
        )
        assert action.item() == 3


# ---------------------------------------------------------------------------
# get_value
# ---------------------------------------------------------------------------

class TestTiberiusValue:
    def test_default_head(self, agent, batch_obs):
        value = agent.get_value(batch_obs)
        assert value.shape == (4,)

    def test_specific_head(self, agent, batch_obs):
        v_move = agent.get_value(batch_obs, active_head_name="movement")
        v_fire = agent.get_value(batch_obs, active_head_name="fire")
        assert v_move.shape == (4,)
        assert v_fire.shape == (4,)

    def test_invalid_head(self, agent, batch_obs):
        with pytest.raises(ValueError, match="Unknown head"):
            agent.get_value(batch_obs, active_head_name="nonexistent")


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------

class TestRouting:
    def test_eaf_route(self, agent):
        assert agent.route_to_head([ActionType.SUBMIT_EAF]) == "eaf"

    def test_eaf_priority_over_movement(self, agent):
        """EAF should win even if movement actions are also present."""
        actions = [ActionType.SUBMIT_EAF, ActionType.MOVE_FORWARD]
        assert agent.route_to_head(actions) == "eaf"

    def test_fire_weapon_route(self, agent):
        assert agent.route_to_head([ActionType.FIRE_WEAPON]) == "fire"

    def test_submit_fire_decisions_route(self, agent):
        assert agent.route_to_head([ActionType.SUBMIT_FIRE_DECISIONS]) == "fire"

    def test_fire_priority_over_movement(self, agent):
        actions = [ActionType.FIRE_WEAPON, ActionType.HOLD_POSITION]
        assert agent.route_to_head(actions) == "fire"

    @pytest.mark.parametrize("action_type", [
        ActionType.MOVE_FORWARD, ActionType.TURN_LEFT, ActionType.TURN_RIGHT,
        ActionType.SIDESLIP_LEFT, ActionType.SIDESLIP_RIGHT,
        ActionType.HOLD_POSITION, ActionType.HIGH_ENERGY_TURN,
    ])
    def test_movement_actions(self, agent, action_type):
        assert agent.route_to_head([action_type]) == "movement"

    def test_aux_fallback(self, agent):
        """Non-movement, non-fire, non-eaf actions -> aux."""
        assert agent.route_to_head([ActionType.REINFORCE_SHIELD]) == "aux"
        assert agent.route_to_head([ActionType.ATTEMPT_REPAIR]) == "aux"
        assert agent.route_to_head([ActionType.PASS]) == "aux"

    def test_empty_actions(self, agent):
        assert agent.route_to_head([]) == "aux"
        assert agent.route_to_head(None) == "aux"

    def test_set_input(self, agent):
        """route_to_head should accept sets as well as lists."""
        assert agent.route_to_head({ActionType.SUBMIT_EAF}) == "eaf"


# ---------------------------------------------------------------------------
# Per-head gradient isolation
# ---------------------------------------------------------------------------

class TestGradientIsolation:
    def test_freeze_non_target_head(self, agent, batch_obs):
        """When training only movement head, other heads should get no gradients."""
        # Freeze everything except shared_encoder + movement_head
        for name, param in agent.named_parameters():
            if "shared_encoder" in name or "movement_head" in name:
                param.requires_grad_(True)
            else:
                param.requires_grad_(False)

        logits, value = agent.forward(batch_obs, active_head="movement")
        loss = logits.sum() + value.sum()
        loss.backward()

        # movement_head should have gradients
        assert agent.movement_head.policy_head.weight.grad is not None

        # Other heads should NOT have gradients
        assert agent.fire_head.policy_head.weight.grad is None
        assert agent.eaf_head.policy_head.weight.grad is None
        assert agent.aux_head.policy_head.weight.grad is None

        # Restore
        for param in agent.parameters():
            param.requires_grad_(True)

    def test_encoder_gradients_flow_to_all_heads(self, agent):
        """Shared encoder should receive gradients regardless of which head is active."""
        obs = torch.randn(1, 101)

        for head_name in ("movement", "eaf", "fire", "aux"):
            agent.zero_grad()
            logits, value = agent.forward(obs, active_head=head_name)
            loss = logits.sum() + value.sum()
            loss.backward()

            # Encoder first linear layer should have grad
            first_linear = None
            for m in agent.shared_encoder:
                if isinstance(m, torch.nn.Linear):
                    first_linear = m
                    break
            assert first_linear is not None
            assert first_linear.weight.grad is not None, (
                f"Encoder got no gradient from head '{head_name}'"
            )

    def test_ppo_trainer_freezes_correctly(self):
        """Simulate what PPOTrainer.update() does for per-head training."""
        agent = TiberiusAgent(obs_dim=101)
        TrainingConfig(
            use_tiberius=True, train_heads="fire", obs_dim=101,
        )

        frozen_params = []
        for name, param in agent.named_parameters():
            if "shared_encoder" in name:
                continue
            if "fire_head" not in name:
                param.requires_grad_(False)
                frozen_params.append(param)

        # fire_head should still be trainable
        assert agent.fire_head.policy_head.weight.requires_grad is True
        # movement_head should be frozen
        assert agent.movement_head.policy_head.weight.requires_grad is False

        # Restore
        for param in frozen_params:
            param.requires_grad_(True)
        assert agent.movement_head.policy_head.weight.requires_grad is True


# ---------------------------------------------------------------------------
# Head swap via checkpoint
# ---------------------------------------------------------------------------

class TestHeadSwap:
    def test_save_and_load_head(self, agent):
        """Save one head, create a new agent, load head into it."""
        from sfb.ml.checkpoint import CheckpointManager

        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = CheckpointManager(output_dir=tmpdir, experiment_name="test")

            # Modify movement head weights to a known state
            with torch.no_grad():
                agent.movement_head.policy_head.weight.fill_(42.0)

            # Save head
            path = mgr.save_head(agent, "movement", step=100)
            assert path.exists()

            # Create a fresh agent — weights will be different
            agent2 = TiberiusAgent(obs_dim=101)
            assert not torch.allclose(
                agent2.movement_head.policy_head.weight,
                torch.full_like(agent2.movement_head.policy_head.weight, 42.0),
            )

            # Load head into new agent
            mgr.load_head(agent2, "movement", path)

            # Weights should match now
            assert torch.allclose(
                agent2.movement_head.policy_head.weight,
                torch.full_like(agent2.movement_head.policy_head.weight, 42.0),
            )

    def test_full_checkpoint_contains_heads(self, agent):
        """Full save() should embed head_state_dicts and encoder_state_dict."""
        from sfb.ml.checkpoint import CheckpointManager

        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = CheckpointManager(output_dir=tmpdir, experiment_name="test")
            optimizer = torch.optim.Adam(agent.parameters())
            config = TrainingConfig(use_tiberius=True, obs_dim=101)

            path = mgr.save(agent, optimizer, config, metrics={}, step=50)
            ckpt = torch.load(path, map_location="cpu", weights_only=False)

            assert "head_state_dicts" in ckpt
            assert set(ckpt["head_state_dicts"].keys()) == {"movement", "eaf", "fire", "aux"}
            assert "encoder_state_dict" in ckpt

    def test_save_head_invalid_name(self, agent):
        from sfb.ml.checkpoint import CheckpointManager

        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = CheckpointManager(output_dir=tmpdir, experiment_name="test")
            with pytest.raises(ValueError, match="no head named"):
                mgr.save_head(agent, "nonexistent", step=1)

    def test_load_head_invalid_name(self, agent):
        from sfb.ml.checkpoint import CheckpointManager

        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = CheckpointManager(output_dir=tmpdir, experiment_name="test")
            # Save a valid head first
            path = mgr.save_head(agent, "fire", step=1)
            with pytest.raises(ValueError, match="no head named"):
                mgr.load_head(agent, "nonexistent", path)


# ---------------------------------------------------------------------------
# TrainingConfig Tiberius fields
# ---------------------------------------------------------------------------

class TestConfigTiberius:
    def test_default_values(self):
        from sfb.ml.base_config import BaseTrainingConfig
        cfg = TrainingConfig()
        assert cfg.use_tiberius is False
        assert cfg.train_heads == "all"
        assert cfg.freeze_encoder is False
        assert cfg.encoder_hidden == (512, 256)
        assert cfg.encoder_output == 256
        assert cfg.n_movement_actions == 11
        # obs_dim must match the canonical base config default — read it dynamically
        base_default_obs_dim = BaseTrainingConfig().obs_dim
        assert cfg.obs_dim == base_default_obs_dim

    def test_round_trip(self):
        cfg = TrainingConfig(
            use_tiberius=True, train_heads="fire",
            encoder_hidden=(256, 128), encoder_output=128,
        )
        d = cfg.to_dict()
        cfg2 = TrainingConfig.from_dict(d)
        assert cfg2.use_tiberius is True
        assert cfg2.train_heads == "fire"
        assert cfg2.encoder_hidden == (256, 128)
        assert cfg2.encoder_output == 128

    def test_encoder_hidden_tuple_from_list(self):
        """from_dict should convert encoder_hidden list -> tuple."""
        d = {"encoder_hidden": [512, 256]}
        cfg = TrainingConfig.from_dict(d)
        assert isinstance(cfg.encoder_hidden, tuple)


# ---------------------------------------------------------------------------
# Backward compatibility: SFBPolicyNetwork
# ---------------------------------------------------------------------------

class TestBackwardCompat:
    def test_sfb_policy_still_works(self):
        net = SFBPolicyNetwork(obs_dim=72, n_actions=24)
        obs = torch.randn(2, 72)
        logits, value = net.forward(obs)
        assert logits.shape == (2, 24)
        assert value.shape == (2,)

    def test_sfb_policy_get_action_and_value(self):
        net = SFBPolicyNetwork(obs_dim=72, n_actions=24)
        obs = torch.randn(2, 72)
        mask = torch.ones(2, 24, dtype=torch.bool)
        action, lp, ent, val = net.get_action_and_value(obs, mask)
        assert action.shape == (2,)

    def test_sfb_policy_get_value(self):
        net = SFBPolicyNetwork(obs_dim=72, n_actions=24)
        obs = torch.randn(2, 72)
        val = net.get_value(obs)
        assert val.shape == (2,)

    def test_sfb_policy_no_heads_attr(self):
        """SFBPolicyNetwork should NOT have heads (used to guard Tiberius logic)."""
        net = SFBPolicyNetwork()
        assert not hasattr(net, "heads")
