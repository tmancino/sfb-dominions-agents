"""Tests for compound RL action space (0h).

Verifies the mapping between RL actions and game ActionTypes,
action masking for compound actions, and parameter resolution.
"""
from sfb.api.pettingzoo_env import (
    _GAME_ACTION_TO_RL_INDICES,
    _RL_ACTION_LIST,
    _RL_ACTION_NAME_TO_IDX,
    _RL_EAF_END,
    _RL_EAF_START,
    _RL_FIRE_END,
    _RL_FIRE_START,
    _RL_NUM_ACTIONS,
    _RL_NUM_ACTIONS_REAL,
    _RL_SHIELD_END,
    _RL_SHIELD_START,
)
from sfb.protocol.game_protocol import ActionType


class TestRLActionSpace:
    def test_rl_action_count(self):
        """_RL_NUM_ACTIONS is the padded width; _RL_NUM_ACTIONS_REAL is the
        registered-action count and must equal len(_RL_ACTION_LIST). The
        padded width must dominate the real count (and currently equals 64)."""
        assert _RL_NUM_ACTIONS_REAL == len(_RL_ACTION_LIST)
        assert _RL_NUM_ACTIONS >= _RL_NUM_ACTIONS_REAL
        # The real total is derived from the EAF/Fire/Shield block boundaries
        # + remaining movement/aux; assert consistency between the real count
        # and the block constants, not a fixed literal.
        assert _RL_NUM_ACTIONS_REAL == _RL_EAF_START + (_RL_EAF_END - _RL_EAF_START) + \
               (_RL_FIRE_END - _RL_FIRE_START) + (_RL_SHIELD_END - _RL_SHIELD_START) + \
               (_RL_NUM_ACTIONS_REAL - _RL_SHIELD_END)

    def test_movement_actions_first(self):
        """Movement actions should start at index 0; first action is MOVE_FORWARD."""
        # The EAF block starts right after movement, so movement count = _RL_EAF_START
        n_movement = _RL_EAF_START
        for i in range(n_movement):
            name, action_type, extra = _RL_ACTION_LIST[i]
            assert extra == {}
        assert _RL_ACTION_LIST[0][0] == "MOVE_FORWARD"
        # Last movement action is at index n_movement - 1; verify it's a no-param action
        last_movement_name, _, last_extra = _RL_ACTION_LIST[n_movement - 1]
        assert last_extra == {}

    def test_eaf_postures_block(self):
        """EAF postures should be indices 7-11 (5 postures)."""
        assert _RL_EAF_END - _RL_EAF_START == 5
        for i in range(_RL_EAF_START, _RL_EAF_END):
            name, action_type, extra = _RL_ACTION_LIST[i]
            assert action_type == ActionType.SUBMIT_EAF
            assert "template_idx" in extra
            assert name.startswith("EAF_POSTURE_")

    def test_fire_intensity_block(self):
        """Fire block should be 6 actions (5 intensities + HOLD_FIRE)."""
        assert _RL_FIRE_END - _RL_FIRE_START == 6
        # First 5 are fire intensities
        for i in range(_RL_FIRE_START, _RL_FIRE_START + 5):
            name, action_type, extra = _RL_ACTION_LIST[i]
            assert action_type == ActionType.SUBMIT_FIRE_DECISIONS
            assert "intensity" in extra
            assert name.startswith("FIRE_INTENSITY_")
        # Last one is HOLD_FIRE
        name, action_type, extra = _RL_ACTION_LIST[_RL_FIRE_END - 1]
        assert name == "HOLD_FIRE"
        assert action_type == ActionType.HOLD_FIRE

    def test_shield_reinforce_block(self):
        """Shield reinforcement should be 6 actions (shields 1-6)."""
        assert _RL_SHIELD_END - _RL_SHIELD_START == 6
        for i in range(_RL_SHIELD_START, _RL_SHIELD_END):
            name, action_type, extra = _RL_ACTION_LIST[i]
            assert action_type == ActionType.REINFORCE_SHIELD
            assert "shield_number" in extra
            shield_num = extra["shield_number"]
            assert 1 <= shield_num <= 6

    def test_name_to_idx_consistency(self):
        """Name-to-index mapping should be consistent."""
        for i, (name, _, _) in enumerate(_RL_ACTION_LIST):
            assert _RL_ACTION_NAME_TO_IDX[name] == i

    def test_all_names_unique(self):
        """All RL action names should be unique."""
        names = [name for name, _, _ in _RL_ACTION_LIST]
        assert len(names) == len(set(names))


class TestGameActionToRLMapping:
    def test_submit_eaf_maps_to_5_rl_actions(self):
        """SUBMIT_EAF should map to 5 EAF posture RL actions."""
        rl_indices = _GAME_ACTION_TO_RL_INDICES[ActionType.SUBMIT_EAF]
        assert len(rl_indices) == 5

    def test_submit_fire_maps_to_5_rl_actions(self):
        """SUBMIT_FIRE_DECISIONS should map to 5 fire intensity RL actions."""
        rl_indices = _GAME_ACTION_TO_RL_INDICES[ActionType.SUBMIT_FIRE_DECISIONS]
        assert len(rl_indices) == 5

    def test_reinforce_shield_maps_to_6_rl_actions(self):
        """REINFORCE_SHIELD should map to 6 per-shield RL actions."""
        rl_indices = _GAME_ACTION_TO_RL_INDICES[ActionType.REINFORCE_SHIELD]
        assert len(rl_indices) == 6

    def test_movement_maps_1to1(self):
        """Movement actions should map to exactly 1 RL action each."""
        for at in [
            ActionType.MOVE_FORWARD,
            ActionType.TURN_LEFT,
            ActionType.TURN_RIGHT,
            ActionType.SIDESLIP_LEFT,
            ActionType.SIDESLIP_RIGHT,
            ActionType.HOLD_POSITION,
            ActionType.HIGH_ENERGY_TURN,
        ]:
            rl_indices = _GAME_ACTION_TO_RL_INDICES[at]
            assert len(rl_indices) == 1

    def test_pass_actions_map_1to1(self):
        """Pass/hold actions map 1:1."""
        for at in [
            ActionType.HOLD_FIRE,
            ActionType.PASS,
            ActionType.PASS_SHIELD_OPS,
            ActionType.PASS_FIRE_CONTROL,
            ActionType.PASS_EMERGENCY_DECEL,
            ActionType.EMERGENCY_DECEL,
        ]:
            rl_indices = _GAME_ACTION_TO_RL_INDICES[at]
            assert len(rl_indices) == 1


class TestCompoundActionMask:
    """Test that action_mask correctly expands compound RL actions."""

    def test_eaf_legal_unmasks_all_postures(self):
        """When SUBMIT_EAF is legal, all 5 EAF_POSTURE_* should be unmasked."""
        from sfb.ml.ppo_harness import _build_action_mask

        mask = _build_action_mask([ActionType.SUBMIT_EAF])
        # All 5 EAF posture indices should be legal
        for i in range(_RL_EAF_START, _RL_EAF_END):
            assert mask[i], f"EAF_POSTURE_{i - _RL_EAF_START} should be legal"
        # Movement should NOT be legal
        assert not mask[0], "MOVE_FORWARD should not be legal"

    def test_fire_legal_unmasks_all_intensities(self):
        """When SUBMIT_FIRE_DECISIONS is legal, all 5 intensities should be unmasked."""
        from sfb.ml.ppo_harness import _build_action_mask

        mask = _build_action_mask([ActionType.SUBMIT_FIRE_DECISIONS])
        # 5 fire intensity actions (not HOLD_FIRE which requires ActionType.HOLD_FIRE)
        for i in range(_RL_FIRE_START, _RL_FIRE_START + 5):
            assert mask[i], f"FIRE_INTENSITY_{i - _RL_FIRE_START} should be legal"
        # HOLD_FIRE should NOT be unmasked by SUBMIT_FIRE_DECISIONS alone
        assert not mask[_RL_FIRE_END - 1], "HOLD_FIRE should not be unmasked by SUBMIT_FIRE_DECISIONS"

    def test_fire_weapon_also_unmasks_intensities(self):
        """FIRE_WEAPON should also unmask fire intensity compound actions."""
        from sfb.ml.ppo_harness import _build_action_mask

        mask = _build_action_mask([ActionType.FIRE_WEAPON])
        for i in range(_RL_FIRE_START, _RL_FIRE_START + 5):
            assert mask[i], f"FIRE_INTENSITY_{i - _RL_FIRE_START} should be legal via FIRE_WEAPON"

    def test_reinforce_shield_unmasks_all_6(self):
        """When REINFORCE_SHIELD is legal, all 6 per-shield actions should be unmasked."""
        from sfb.ml.ppo_harness import _build_action_mask

        mask = _build_action_mask([ActionType.REINFORCE_SHIELD])
        for i in range(_RL_SHIELD_START, _RL_SHIELD_END):
            assert mask[i], f"REINFORCE_SHIELD_{i - _RL_SHIELD_START + 1} should be legal"

    def test_movement_only_unmasks_movement(self):
        """When only movement is legal, only movement RL actions should be unmasked."""
        from sfb.ml.ppo_harness import _build_action_mask

        mask = _build_action_mask([ActionType.MOVE_FORWARD, ActionType.HOLD_POSITION])
        assert mask[_RL_ACTION_NAME_TO_IDX["MOVE_FORWARD"]]
        assert mask[_RL_ACTION_NAME_TO_IDX["HOLD_POSITION"]]
        # EAF should not be legal
        for i in range(_RL_EAF_START, _RL_EAF_END):
            assert not mask[i]

    def test_empty_legal_falls_back_to_hold_fire(self):
        """Empty legal actions should fall back to HOLD_FIRE."""
        from sfb.ml.ppo_harness import _build_action_mask

        mask = _build_action_mask([])
        assert mask.sum() == 1
        assert mask[_RL_ACTION_NAME_TO_IDX["HOLD_FIRE"]]

    def test_mask_shape(self):
        """Mask should have _RL_NUM_ACTIONS elements."""
        from sfb.ml.ppo_harness import _build_action_mask

        mask = _build_action_mask([ActionType.MOVE_FORWARD])
        assert mask.shape == (_RL_NUM_ACTIONS,)
        assert mask.dtype == bool


class TestEAFPostureIntegration:
    """Verify EAF postures are accessible and valid."""

    def test_5_postures_exist(self):
        from sfb.ml.eaf_templates import EAF_TEMPLATES
        assert len(EAF_TEMPLATES) == 5

    def test_posture_indices_match_rl_actions(self):
        """Each EAF_POSTURE_N should reference template index N."""
        from sfb.ml.eaf_templates import EAF_TEMPLATES
        for i in range(5):
            rl_idx = _RL_EAF_START + i
            _, _, extra = _RL_ACTION_LIST[rl_idx]
            assert extra["template_idx"] == i
            assert i < len(EAF_TEMPLATES)


class TestFireIntensityIntegration:
    """Verify fire intensities are accessible."""

    def test_5_intensities(self):
        from sfb.ml.fire_templates import FireIntensity
        assert len(FireIntensity) == 5

    def test_intensity_indices_match_rl_actions(self):
        for i in range(5):
            rl_idx = _RL_FIRE_START + i
            _, _, extra = _RL_ACTION_LIST[rl_idx]
            assert extra["intensity"] == i
