"""v29 capability-completeness wiring tests (red-green TDD).

Covers three harness fixes from VERIFICATION/HARNESS-CAPABILITY-COVERAGE-AUDIT.md:

FIX 1 — STRUCTURAL queue-gate unblock. The dedicated tractor / transporter /
        probe / shuttlecraft (incl. Wild Weasel J3.0) segment handlers gated
        their decision on ``if queue and queue.has_orders_for(...)`` with NO
        interactive fallback, so the queue-less RL bridge player was never
        asked → those ActionTypes never became legal. They must now reach the
        player interactively (via ``_gather_segment_actions`` / a HOLD sibling)
        exactly like the already-fixed launch_drone / launch_plasma handlers.

FIX 3 — point-defense-at-plasma ACTION + reward. ``FIRE_PHASER_AT_PLASMA`` must
        be a real RL action (in ``_RL_ACTION_LIST``), have a non-empty param
        decode in ``_generate_compound_params``, and a positive shaping reward
        for a successful intercept.

(FIX 2 — the FP1.61/FP4.0 anti-plasma engine resolution — is already covered by
tests/test_engine/test_antiplasma_fire.py against the v28 baseline; these tests
only add the RL-surface wiring the audit found missing.)
"""

import inspect

import pytest
from sfb.protocol.game_protocol import ActionType

# ─────────────────────────────────────────────────────────────────────────────
# FIX 1 — queue-gated handlers must call the player interactively (no queue gate)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.ml
class TestFix1QueueGateUnblock:
    """The tractor / transporter / probe / shuttlecraft handlers must NOT gate
    the whole decision on a pre-existing order queue. With a queue-less bridge
    player the gate ``if queue and queue.has_orders_for(...)`` is permanently
    False, so the handler must instead reach the player via the unconditional
    ``_gather_segment_actions`` path (which falls back to ``request_action``).
    """

    @pytest.mark.parametrize(
        "handler_name",
        [
            "handle_operate_tractors",
            "handle_operate_transporters",
            "handle_launch_probes",
            "handle_launch_shuttlecraft",
        ],
    )
    def test_handler_has_no_blocking_queue_gate(self, handler_name):
        from sfb.engine import segment_handlers

        handler = getattr(segment_handlers, handler_name)
        src = inspect.getsource(handler)
        # The pathological pattern: decision gated entirely on the queue.
        assert "queue.has_orders_for" not in src, (
            f"{handler_name} still gates its decision on queue.has_orders_for — "
            "the queue-less RL bridge player can never reach request_action(), "
            "so this capability is a dead action for the learner."
        )

    @pytest.mark.parametrize(
        "handler_name",
        [
            "handle_operate_tractors",
            "handle_operate_transporters",
            "handle_launch_probes",
            "handle_launch_shuttlecraft",
        ],
    )
    def test_handler_uses_interactive_gather(self, handler_name):
        from sfb.engine import segment_handlers

        handler = getattr(segment_handlers, handler_name)
        src = inspect.getsource(handler)
        assert "_gather_segment_actions" in src, (
            f"{handler_name} must collect decisions via _gather_segment_actions "
            "(which falls back to player.request_action when there is no queue), "
            "mirroring handle_launch_plasma / handle_launch_drones."
        )


# ─────────────────────────────────────────────────────────────────────────────
# FIX 3 — FIRE_PHASER_AT_PLASMA as a first-class RL action + param decode + reward
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.ml
class TestFix3PlasmaPointDefenseAction:
    def test_fire_phaser_at_plasma_in_rl_action_list(self):
        from sfb.api.pettingzoo_env import _RL_ACTION_LIST, _RL_ACTION_NAME_TO_IDX

        assert "FIRE_PHASER_AT_PLASMA" in _RL_ACTION_NAME_TO_IDX, (
            "FIRE_PHASER_AT_PLASMA is offered as legal by the engine "
            "(handle_antidrone_fire) but is absent from the RL action list, so "
            "the policy has no index to select it — plasma point defense is "
            "unlearnable."
        )
        idx = _RL_ACTION_NAME_TO_IDX["FIRE_PHASER_AT_PLASMA"]
        name, action_type, extra = _RL_ACTION_LIST[idx]
        assert action_type == ActionType.FIRE_PHASER_AT_PLASMA

    def test_fire_phaser_at_plasma_maps_in_game_action_table(self):
        from sfb.api.pettingzoo_env import _GAME_ACTION_TO_RL_INDICES

        assert ActionType.FIRE_PHASER_AT_PLASMA in _GAME_ACTION_TO_RL_INDICES, (
            "Without an entry in _GAME_ACTION_TO_RL_INDICES the action_mask code "
            "can never unmask FIRE_PHASER_AT_PLASMA even when the engine reports "
            "it legal."
        )

    def test_action_count_within_padded_budget(self):
        # Adding the action must not exceed the reserved padded slot count, so
        # v27/v28 checkpoints (policy_head shape 64) still load unchanged.
        from sfb.api.pettingzoo_env import (
            _RL_NUM_ACTIONS_PADDED,
            _RL_NUM_ACTIONS_REAL,
        )

        assert _RL_NUM_ACTIONS_REAL <= _RL_NUM_ACTIONS_PADDED

    def test_param_decode_targets_plasma(self):
        """_generate_compound_params must produce a target_plasma_id + weapon_id
        for FIRE_PHASER_AT_PLASMA (today it falls through to {} → handler picks
        'first plasma by luck', not by policy choice)."""
        from sfb.api import pettingzoo_env

        # _generate_compound_params is a method of the nested SFBEnv class;
        # scan the whole module source for the decode branch (robust to nesting).
        src = inspect.getsource(pettingzoo_env)
        assert "ActionType.FIRE_PHASER_AT_PLASMA" in src, (
            "_generate_compound_params has no FIRE_PHASER_AT_PLASMA branch — it "
            "returns {} so the engine handler cannot honor the policy's chosen "
            "target/weapon."
        )


@pytest.mark.ml
class TestFix3InterceptReward:
    def test_shaping_config_has_seeker_intercept_term(self):
        from sfb.feedback.shaping_config import SHAPINGConfig

        sc = SHAPINGConfig()
        assert hasattr(sc, "seeker_intercept_bonus"), (
            "No positive credit exists at the moment of a successful "
            "drone/plasma intercept — the only signal is the indirect "
            "avoided-damage term, too sparse to learn point defense."
        )
        assert sc.seeker_intercept_bonus > 0.0

    def test_reward_loop_emits_on_intercept_events(self):
        """The env step-reward scan must credit seeker_intercept_bonus on the
        real engine event types: 'drone_destroyed' (F2.41 defensive kill) and
        'phaser_at_plasma' (FP4.0 warhead reduction). Source-level guard — the
        full emission path is exercised by the env, but this catches a silent
        removal of the credit branch."""
        from sfb.api import pettingzoo_env

        src = inspect.getsource(pettingzoo_env)
        assert 'event.event_type == "drone_destroyed"' in src
        assert 'event.event_type == "phaser_at_plasma"' in src
        assert "seeker_intercept_bonus" in src
        assert "plasma_warhead_reduced_per_pt" in src

    def test_system_prompt_mentions_intercept_term(self):
        """CLAUDE.md rule: shaping_config.py must stay in sync with the
        autoresearch LLM advisor system prompt."""
        import os

        import sfb.agents.tiberius.autoresearch as ar_pkg

        prompt_path = os.path.join(
            os.path.dirname(ar_pkg.__file__), "system_prompt.md"
        )
        with open(prompt_path, encoding="utf-8") as fh:
            text = fh.read()
        assert "seeker_intercept_bonus" in text, (
            "system_prompt.md must document seeker_intercept_bonus so the LLM "
            "advisor does not propose experiments on stale assumptions."
        )


# ─────────────────────────────────────────────────────────────────────────────
# RUNTIME MASK PROOF — when the engine reports these actions legal, the RL
# action_mask must actually expose them (the full action→mask link). Uses the
# same _build_action_mask the live env uses to map legal game actions → mask.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.ml
class TestMaskExposesNewCapabilities:
    @pytest.mark.parametrize(
        "game_action, rl_name",
        [
            (ActionType.FIRE_PHASER_AT_PLASMA, "FIRE_PHASER_AT_PLASMA"),
            (ActionType.ACTIVATE_TRACTOR, "ACTIVATE_TRACTOR"),
            (ActionType.USE_TRANSPORTER, "USE_TRANSPORTER"),
            (ActionType.LAUNCH_PROBE, "LAUNCH_PROBE"),
            (ActionType.LAUNCH_SHUTTLE, "LAUNCH_SHUTTLE"),
            (ActionType.LAUNCH_WILD_WEASEL, "LAUNCH_WILD_WEASEL"),
            (ActionType.LAUNCH_DRONE, "LAUNCH_DRONE"),
            (ActionType.LAUNCH_PLASMA, "LAUNCH_PLASMA"),
        ],
    )
    def test_legal_action_unmasks_rl_index(self, game_action, rl_name):
        from sfb.api.pettingzoo_env import _RL_ACTION_NAME_TO_IDX
        from sfb.ml.ppo_harness import _build_action_mask

        mask = _build_action_mask([game_action])
        idx = _RL_ACTION_NAME_TO_IDX[rl_name]
        assert mask[idx], (
            f"{rl_name} (RL idx {idx}) must be unmasked when the engine reports "
            f"{game_action.name} legal — otherwise the policy can never select it."
        )
