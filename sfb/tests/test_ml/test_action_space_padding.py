"""Tests for reserved RL action-space padding (47 real → 64 padded).

Verifies the gating prerequisite for adding new RL actions (DEPLOY_CHAFF,
Category B activations, etc.) without breaking existing checkpoints:

1. _RL_NUM_ACTIONS is the padded width (64), not the real action count.
2. Reserved slots [47, 64) are unconditionally masked off in action_mask.
3. v19 iter4 checkpoint (the canonical warm-start, obs_dim=184, n_actions=47)
   loads through the new ckpt-load adapter and produces a 64-wide logit
   vector on a dummy obs.
4. The first 47 logits are identical to the saved-checkpoint behavior;
   the new 17 reserved slots produce logit=0 (uniform prior) and stay
   masked off in practice.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sfb.api.pettingzoo_env import (
    _GAME_ACTION_TO_RL_INDICES,
    _RL_ACTION_LIST,
    _RL_ACTION_NAME_TO_IDX,
    _RL_NUM_ACTIONS,
    _RL_NUM_ACTIONS_PADDED,
    _RL_NUM_ACTIONS_REAL,
    SFBEnv,
)
from sfb.protocol.game_protocol import ActionType

# -- 1. Constants --------------------------------------------------------

class TestActionCountConstants:
    def test_action_space_is_64(self):
        """_RL_NUM_ACTIONS must equal the padded width (64), not the real count."""
        assert _RL_NUM_ACTIONS == 64
        assert _RL_NUM_ACTIONS == _RL_NUM_ACTIONS_PADDED

    def test_real_action_count_unchanged(self):
        """Real (registered) action count is 54: 47 base + Category B
        DEPLOY_CHAFF (slot 47) + Category C cloak (slots 48-49) + Category D
        ESG (slots 50-51, G23.0) and CAST_WEB (slot 52, E12.0/G10.0) +
        Category E FIRE_PHASER_AT_PLASMA (slot 53, FP4.0/FP1.61 plasma point
        defense — v29). The padding still has 10 reserved slots in [54, 64);
        older ckpts load via ``_pad_sfb_policy_state_dict`` which zero-pads
        new rows without touching the learned ones. n_actions stays 64
        (padded) so v27/v28 policy_head shapes are UNCHANGED — slot 53 was
        already a (masked) reserved row, so v28 warm-start loads with no
        adapter and starts neutral on plasma point defense."""
        assert _RL_NUM_ACTIONS_REAL == 54
        assert _RL_NUM_ACTIONS_REAL == len(_RL_ACTION_LIST)

    def test_padded_exceeds_real(self):
        """Padding leaves headroom for future RL actions."""
        assert _RL_NUM_ACTIONS_PADDED > _RL_NUM_ACTIONS_REAL

    def test_no_reserved_slot_in_name_to_idx(self):
        """Reserved slots [47, 64) must NOT appear in the name-to-index dict —
        they have no name and no game ActionType."""
        for idx in _RL_ACTION_NAME_TO_IDX.values():
            assert idx < _RL_NUM_ACTIONS_REAL

    def test_no_reserved_slot_in_game_action_dict(self):
        """Reserved slots must NOT appear in any _GAME_ACTION_TO_RL_INDICES
        list — they cannot be unmasked via the game→RL mapping."""
        for game_action, rl_indices in _GAME_ACTION_TO_RL_INDICES.items():
            for idx in rl_indices:
                assert idx < _RL_NUM_ACTIONS_REAL, (
                    f"Reserved slot {idx} ≥ {_RL_NUM_ACTIONS_REAL} is mapped to "
                    f"game action {game_action} — would break the always-masked "
                    "invariant"
                )


# -- 2. Mask invariants --------------------------------------------------

class TestReservedSlotsAlwaysMasked:
    def test_build_action_mask_zeros_reserved_slots(self):
        """sfb.ml.ppo_harness._build_action_mask must never set reserved bits."""
        from sfb.agents.tiberius.ppo_harness import _build_action_mask

        # Throw the whole ActionType enum at the mask — every conceivable
        # legal action set, including weird permutations.
        all_actions = list(ActionType)
        mask = _build_action_mask(all_actions)
        assert mask.shape == (_RL_NUM_ACTIONS,)
        # Reserved slots must be 0 regardless of what's legal
        for idx in range(_RL_NUM_ACTIONS_REAL, _RL_NUM_ACTIONS):
            assert not mask[idx], (
                f"reserved slot {idx} got set by _build_action_mask "
                f"with all ActionTypes legal"
            )

    def test_env_action_mask_shape_and_reserved_zeros(self):
        """SFBEnv.action_mask returns _RL_NUM_ACTIONS-wide mask with
        reserved slots [47, 64) always zero across multiple steps."""
        env = SFBEnv(scenario_id="1", max_turns=3, seed=42)
        env.reset()
        try:
            for _ in range(8):
                agent = env.agent_selection
                mask = env.action_mask(agent)
                assert mask.shape == (_RL_NUM_ACTIONS,)
                assert mask.dtype == np.int8
                # Reserved slots: unconditional zero
                for idx in range(_RL_NUM_ACTIONS_REAL, _RL_NUM_ACTIONS):
                    assert mask[idx] == 0, (
                        f"reserved slot {idx} got set by env.action_mask "
                        f"at step={env._step_count}"
                    )
                legal = np.where(mask == 1)[0]
                if len(legal) == 0:
                    break
                # Every legal action must be a REAL action, never a reserved slot
                assert int(legal.max()) < _RL_NUM_ACTIONS_REAL
                env.step(int(legal[0]))
                if all(env.terminations.get(a, False) or env.truncations.get(a, False)
                       for a in env.agents):
                    break
        finally:
            env.close()

    def test_observation_space_uses_padded_width(self):
        """The PettingZoo action_mask space must declare the padded width."""
        env = SFBEnv(scenario_id="1", max_turns=3, seed=42)
        env.reset()
        try:
            agent = env.agent_selection
            space = env.observation_space(agent)
            mask_space = space["action_mask"]
            assert mask_space.n == _RL_NUM_ACTIONS
            assert mask_space.n == 64
            act_space = env.action_space(agent)
            assert act_space.n == _RL_NUM_ACTIONS
            assert act_space.n == 64
        finally:
            env.close()


# -- 3. v19 iter4 ckpt load adapter --------------------------------------

V19_CKPT = Path(__file__).resolve().parents[2] / (
    "game-data/baselines/tiberius-baseline-v19-iter4-step1000000.pt"
)


class TestV19Iter4CheckpointAdapter:
    """The non-negotiable load-bearing test: v19 iter4 (the canonical
    warm-start for v20+) MUST continue to load + forward through the
    new padded policy network."""

    @pytest.fixture(scope="class")
    def ckpt(self):
        if not V19_CKPT.exists():
            pytest.skip(f"v19 iter4 checkpoint not present at {V19_CKPT} (DVC pull required)")
        return torch.load(V19_CKPT, map_location="cpu", weights_only=False)

    def test_ckpt_has_expected_shapes(self, ckpt):
        """Sanity check — the saved checkpoint really is (47, 184)."""
        sd = ckpt["policy_state_dict"]
        assert sd["shared.0.weight"].shape == (256, 184)
        assert sd["policy_head.weight"].shape == (47, 128)
        assert sd["policy_head.bias"].shape == (47,)
        cfg = ckpt["config"]
        assert cfg["obs_dim"] == 184
        assert cfg["n_actions"] == 47

    def test_v19_iter4_loads_after_padding(self, ckpt):
        """v19 iter4 ckpt loads through _pad_sfb_policy_state_dict into a
        current SFBPolicyNetwork (obs_dim=187, n_actions=64) and produces
        a 64-wide logit vector on a dummy obs."""
        from sfb.agents.tiberius.policy import SFBPolicyNetwork
        from sfb.agents.tiberius.train import _pad_sfb_policy_state_dict

        policy = SFBPolicyNetwork(obs_dim=187, n_actions=64, hidden_sizes=(256, 128))

        sd = {k: v.clone() for k, v in ckpt["policy_state_dict"].items()}
        sd = _pad_sfb_policy_state_dict(
            sd,
            policy_obs_dim=187,
            policy_n_actions=64,
            ckpt_obs_dim=ckpt["config"]["obs_dim"],
        )
        # Adapter must pad both axes
        assert sd["shared.0.weight"].shape == (256, 187)
        assert sd["policy_head.weight"].shape == (64, 128)
        assert sd["policy_head.bias"].shape == (64,)
        # Reserved (output) padding must be zero
        assert torch.all(sd["policy_head.weight"][47:, :] == 0)
        assert torch.all(sd["policy_head.bias"][47:] == 0)
        # Reserved (input) padding must be zero
        assert torch.all(sd["shared.0.weight"][:, 184:] == 0)
        # First 47 rows + 184 cols must be untouched (signal preservation)
        original_sd = ckpt["policy_state_dict"]
        assert torch.equal(sd["policy_head.weight"][:47, :], original_sd["policy_head.weight"])
        assert torch.equal(sd["policy_head.bias"][:47], original_sd["policy_head.bias"])
        assert torch.equal(sd["shared.0.weight"][:, :184], original_sd["shared.0.weight"])

        # Strict load must succeed
        policy.load_state_dict(sd)

        # Forward pass on dummy obs must produce 64 logits
        policy.eval()
        with torch.no_grad():
            obs = torch.zeros(1, 187, dtype=torch.float32)
            logits, value = policy(obs)
        assert logits.shape == (1, 64)
        assert value.shape == (1,)
        assert torch.isfinite(logits).all()
        assert torch.isfinite(value).all()
        # Reserved logits are 0 (zero weight + zero bias × any input)
        # — reserved policy_head rows are pure zeros, so reserved logits MUST be 0.
        assert torch.all(logits[0, 47:] == 0)

    def test_v19_iter4_load_preserves_real_action_behavior(self, ckpt):
        """The first 47 logits from the padded network on a non-zero obs
        must equal what the original 47-action network would have produced
        on the same obs — the padding must not perturb learned signal."""
        from sfb.agents.tiberius.policy import SFBPolicyNetwork
        from sfb.agents.tiberius.train import _pad_sfb_policy_state_dict

        # Reference: load into original-shape policy (obs_dim=184, n_actions=47)
        ref_policy = SFBPolicyNetwork(obs_dim=184, n_actions=47, hidden_sizes=(256, 128))
        ref_policy.load_state_dict(ckpt["policy_state_dict"])
        ref_policy.eval()

        # Padded: load through adapter into (obs_dim=187, n_actions=64)
        pad_policy = SFBPolicyNetwork(obs_dim=187, n_actions=64, hidden_sizes=(256, 128))
        pad_sd = {k: v.clone() for k, v in ckpt["policy_state_dict"].items()}
        pad_sd = _pad_sfb_policy_state_dict(
            pad_sd, policy_obs_dim=187, policy_n_actions=64,
            ckpt_obs_dim=184,
        )
        pad_policy.load_state_dict(pad_sd)
        pad_policy.eval()

        # Same input on the 184 dims; padded gets +3 zero dims appended
        torch.manual_seed(0)
        obs_184 = torch.randn(2, 184, dtype=torch.float32)
        obs_187 = torch.cat(
            [obs_184, torch.zeros(2, 3, dtype=torch.float32)],
            dim=1,
        )

        with torch.no_grad():
            ref_logits, ref_value = ref_policy(obs_184)
            pad_logits, pad_value = pad_policy(obs_187)

        # First 47 logits and the value MUST be bit-identical
        assert torch.allclose(pad_logits[:, :47], ref_logits, atol=1e-6), (
            "Padded policy's first 47 logits diverged from reference — "
            "padding corrupted learned signal"
        )
        assert torch.allclose(pad_value, ref_value, atol=1e-6), (
            "Padded policy's value head diverged from reference"
        )
        # Reserved logits are exactly zero
        assert torch.all(pad_logits[:, 47:] == 0)


# -- 4. Adapter unit tests (no real ckpt required) -----------------------

class TestPadSFBPolicyStateDictUnit:
    """Direct unit tests of the adapter helper — no v19 ckpt dependency."""

    def _make_sd(self, obs_dim: int, n_actions: int, hidden: int = 128):
        return {
            "shared.0.weight": torch.randn(256, obs_dim),
            "shared.0.bias": torch.randn(256),
            "shared.2.weight": torch.randn(hidden, 256),
            "shared.2.bias": torch.randn(hidden),
            "policy_head.weight": torch.randn(n_actions, hidden),
            "policy_head.bias": torch.randn(n_actions),
            "value_head.weight": torch.randn(1, hidden),
            "value_head.bias": torch.randn(1),
        }

    def test_no_op_when_shapes_match(self):
        from sfb.agents.tiberius.train import _pad_sfb_policy_state_dict

        sd = self._make_sd(obs_dim=187, n_actions=64)
        original = {k: v.clone() for k, v in sd.items()}
        out = _pad_sfb_policy_state_dict(
            sd, policy_obs_dim=187, policy_n_actions=64, ckpt_obs_dim=187,
        )
        for k in original:
            assert torch.equal(out[k], original[k]), f"key {k} mutated unexpectedly"

    def test_pads_obs_axis_only(self):
        from sfb.agents.tiberius.train import _pad_sfb_policy_state_dict

        sd = self._make_sd(obs_dim=184, n_actions=64)
        original = {k: v.clone() for k, v in sd.items()}
        out = _pad_sfb_policy_state_dict(
            sd, policy_obs_dim=187, policy_n_actions=64, ckpt_obs_dim=184,
        )
        assert out["shared.0.weight"].shape == (256, 187)
        assert torch.equal(out["shared.0.weight"][:, :184], original["shared.0.weight"])
        assert torch.all(out["shared.0.weight"][:, 184:] == 0)
        # policy_head unchanged
        assert out["policy_head.weight"].shape == (64, 128)
        assert torch.equal(out["policy_head.weight"], original["policy_head.weight"])

    def test_pads_action_axis_only(self):
        from sfb.agents.tiberius.train import _pad_sfb_policy_state_dict

        sd = self._make_sd(obs_dim=187, n_actions=47)
        original = {k: v.clone() for k, v in sd.items()}
        out = _pad_sfb_policy_state_dict(
            sd, policy_obs_dim=187, policy_n_actions=64, ckpt_obs_dim=187,
        )
        # shared.0.weight unchanged
        assert torch.equal(out["shared.0.weight"], original["shared.0.weight"])
        # policy_head padded on output axis
        assert out["policy_head.weight"].shape == (64, 128)
        assert torch.equal(out["policy_head.weight"][:47, :], original["policy_head.weight"])
        assert torch.all(out["policy_head.weight"][47:, :] == 0)
        assert out["policy_head.bias"].shape == (64,)
        assert torch.equal(out["policy_head.bias"][:47], original["policy_head.bias"])
        assert torch.all(out["policy_head.bias"][47:] == 0)

    def test_pads_both_axes(self):
        from sfb.agents.tiberius.train import _pad_sfb_policy_state_dict

        sd = self._make_sd(obs_dim=184, n_actions=47)
        out = _pad_sfb_policy_state_dict(
            sd, policy_obs_dim=187, policy_n_actions=64, ckpt_obs_dim=184,
        )
        assert out["shared.0.weight"].shape == (256, 187)
        assert out["policy_head.weight"].shape == (64, 128)
        assert out["policy_head.bias"].shape == (64,)

    def test_raises_on_shrink_obs_dim(self):
        from sfb.agents.tiberius.train import _pad_sfb_policy_state_dict

        sd = self._make_sd(obs_dim=200, n_actions=47)
        with pytest.raises(ValueError, match="input dims"):
            _pad_sfb_policy_state_dict(
                sd, policy_obs_dim=187, policy_n_actions=64, ckpt_obs_dim=200,
            )

    def test_raises_on_shrink_n_actions(self):
        from sfb.agents.tiberius.train import _pad_sfb_policy_state_dict

        sd = self._make_sd(obs_dim=187, n_actions=80)
        with pytest.raises(ValueError, match="actions"):
            _pad_sfb_policy_state_dict(
                sd, policy_obs_dim=187, policy_n_actions=64, ckpt_obs_dim=187,
            )


# -- 5. End-to-end: load adapter through public API ----------------------

class TestEndToEndCheckpointLoad:
    def test_load_bc_checkpoint_adapts_obs_and_action_axes(self, tmp_path):
        """The public _load_bc_checkpoint must handle both input + output
        axis growth (simulating a v17-era ckpt loaded into a v21-era network)."""
        from sfb.agents.tiberius.policy import SFBPolicyNetwork
        from sfb.agents.tiberius.train import _load_bc_checkpoint

        # Build a fake v17-shaped ckpt: obs_dim=182, n_actions=47
        torch.manual_seed(7)
        old_policy = SFBPolicyNetwork(obs_dim=182, n_actions=47, hidden_sizes=(256, 128))
        ckpt = {
            "policy_state_dict": old_policy.state_dict(),
            "config": {"obs_dim": 182, "n_actions": 47},
            "metrics": {},
        }
        ckpt_path = tmp_path / "fake_v17.pt"
        torch.save(ckpt, ckpt_path)

        # Target policy at v21+ shape (obs_dim=187, n_actions=64)
        new_policy = SFBPolicyNetwork(obs_dim=187, n_actions=64, hidden_sizes=(256, 128))
        _load_bc_checkpoint(new_policy, str(ckpt_path))

        # After load, the trained signal on the first 182 obs dims + first
        # 47 actions must be preserved; everything else is zero.
        sd = new_policy.state_dict()
        old_sd = old_policy.state_dict()
        assert torch.allclose(sd["shared.0.weight"][:, :182], old_sd["shared.0.weight"])
        assert torch.all(sd["shared.0.weight"][:, 182:] == 0)
        assert torch.allclose(sd["policy_head.weight"][:47, :], old_sd["policy_head.weight"])
        assert torch.all(sd["policy_head.weight"][47:, :] == 0)
        assert torch.allclose(sd["policy_head.bias"][:47], old_sd["policy_head.bias"])
        assert torch.all(sd["policy_head.bias"][47:] == 0)
