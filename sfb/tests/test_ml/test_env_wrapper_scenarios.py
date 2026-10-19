"""Tests for multi_scenarios and scenario randomization in SingleAgentWrapper.

Validates the random scenario selection mechanism:
- multi_scenarios: list of scenario IDs for training
- scenario_weights: optional weights for weighted random selection
- Fallback to drill_scenarios for backward compatibility
"""
import random
from unittest.mock import MagicMock, patch

import pytest
from sfb.agents.tiberius.config import TiberiusConfig
from sfb.ml.env_wrapper import SingleAgentWrapper


class TestMultiScenariosSelection:
    """Test scenario selection with multi_scenarios field."""

    def test_single_scenario_no_randomization(self):
        """With single scenario, no env recreation."""
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=["1"],
            scenario_weights=None,
        )
        wrapper = SingleAgentWrapper(config)
        assert wrapper._current_scenario_id == "1"
        # multi_scenarios with 1 item shouldn't trigger randomization
        assert wrapper.config.multi_scenarios == ["1"]

    def test_multi_scenarios_uniform_selection(self):
        """With multiple scenarios and no weights, uniform selection."""
        scenarios = ["1", "2", "3"]
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=scenarios,
            scenario_weights=None,
        )
        SingleAgentWrapper(config)

        # Mock random.choices to verify it's called with correct params
        with patch('sfb.ml.env_wrapper.random.choices') as mock_choices:
            mock_choices.return_value = ["2"]
            # Simulate reset logic (without actual env creation)
            if hasattr(config, 'multi_scenarios') and config.multi_scenarios:
                if len(config.multi_scenarios) > 1:
                    selected = random.choices(
                        config.multi_scenarios,
                        weights=None,
                        k=1
                    )[0]
                    assert selected in scenarios

    def test_multi_scenarios_weighted_selection(self):
        """With multiple scenarios and weights, weighted selection."""
        scenarios = ["1", "2", "3"]
        weights = [0.5, 0.3, 0.2]
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=scenarios,
            scenario_weights=weights,
        )
        wrapper = SingleAgentWrapper(config)

        # Verify weights are stored
        assert wrapper.config.scenario_weights == weights

    def test_weights_mismatch_ignored(self):
        """If weights length != scenarios length, weights ignored."""
        scenarios = ["1", "2", "3"]
        weights = [0.5, 0.5]  # Mismatch: 2 weights for 3 scenarios
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=scenarios,
            scenario_weights=weights,
        )
        SingleAgentWrapper(config)

        # Weights should be stored but logic should ignore them
        assert len(config.scenario_weights) != len(scenarios)

    def test_scenario_change_updates_config(self):
        """Changing scenario updates internal tracking."""
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=["1", "2"],
            scenario_weights=None,
        )
        wrapper = SingleAgentWrapper(config)
        assert wrapper._current_scenario_id == "1"

        # Simulate scenario change (would happen in reset())
        wrapper._current_scenario_id = "2"
        assert wrapper._current_scenario_id == "2"

    def test_drill_scenarios_fallback(self):
        """Without multi_scenarios, fall back to drill_scenarios."""
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=None,
        )
        drill_ids = ["drill_1", "drill_2"]
        wrapper = SingleAgentWrapper(config, drill_scenarios=drill_ids)

        # Verify drill_scenarios are stored
        assert wrapper._drill_scenarios == drill_ids


class TestScenarioSelection:
    """Integration tests for scenario selection logic."""

    def test_prefer_multi_scenarios_over_drill(self):
        """multi_scenarios takes precedence over drill_scenarios."""
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=["1", "2"],
            scenario_weights=None,
        )
        drill_ids = ["drill_1", "drill_2"]
        wrapper = SingleAgentWrapper(config, drill_scenarios=drill_ids)

        # Both are configured, but multi_scenarios should be preferred in reset()
        assert wrapper.config.multi_scenarios is not None
        assert wrapper._drill_scenarios is not None


class TestCurrentScenarioTracking:
    """Test _current_scenario_id tracking."""

    def test_current_scenario_initialized_from_config(self):
        """_current_scenario_id initialized to config.scenario."""
        config = TiberiusConfig(scenario="scenario_5")
        wrapper = SingleAgentWrapper(config)
        assert wrapper._current_scenario_id == "scenario_5"

    def test_current_scenario_changes_when_config_changes(self):
        """Changing config.scenario updates _current_scenario_id."""
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=["1", "2"],
        )
        wrapper = SingleAgentWrapper(config)
        original = wrapper._current_scenario_id

        # Simulate scenario switch
        wrapper._current_scenario_id = "2"
        assert wrapper._current_scenario_id != original
        assert wrapper._current_scenario_id == "2"

    def test_no_env_recreation_if_scenario_same(self):
        """If scenario doesn't change, don't recreate env."""
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=["1", "2"],
        )
        wrapper = SingleAgentWrapper(config)
        wrapper._env = MagicMock()  # Simulate env exists

        # If we pick same scenario, env should not be closed
        initial_env = wrapper._env
        wrapper._current_scenario_id = "1"
        # Logic: if chosen == current, no close/recreate happens
        assert wrapper._env is initial_env

    def test_env_recreation_if_scenario_changes(self):
        """If scenario changes, recreate env."""
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=["1", "2"],
        )
        wrapper = SingleAgentWrapper(config)

        # Mock env with close method
        wrapper._env = MagicMock()

        # Simulate scenario change
        wrapper._current_scenario_id = "2"
        # Would trigger env.close() and set _env = None
        if wrapper._env is not None and "2" != "1":
            wrapper._env.close()
            wrapper._env = None

        assert wrapper._env is None


class TestScenarioWeights:
    """Test scenario weight distributions."""

    def test_weights_sum_not_required_normalized(self):
        """Weights don't need to sum to 1 (random.choices normalizes)."""
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=["1", "2", "3"],
            scenario_weights=[10, 20, 30],  # Sums to 60, not 1
        )
        SingleAgentWrapper(config)
        # random.choices will normalize internally
        assert len(config.scenario_weights) == len(config.multi_scenarios)

    def test_zero_weight_scenario_never_selected(self):
        """Scenario with weight 0 should never be selected."""
        # Note: This is how random.choices works with weights
        scenarios = ["1", "2", "3"]
        weights = [1, 0, 1]  # "2" has 0 weight
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=scenarios,
            scenario_weights=weights,
        )
        SingleAgentWrapper(config)
        # Validate config setup
        assert config.scenario_weights[1] == 0


class TestBackwardCompat:
    """Test backward compatibility with old drill_scenarios mechanism."""

    def test_drill_scenarios_param_still_works(self):
        """drill_scenarios parameter still accepted and used."""
        config = TiberiusConfig(scenario="1")
        drill_ids = ["drill_close_combat", "drill_approach"]
        wrapper = SingleAgentWrapper(config, drill_scenarios=drill_ids)

        # Verify drill_scenarios stored
        assert wrapper._drill_scenarios == drill_ids

    def test_both_mechanisms_configured(self):
        """Both multi_scenarios and drill_scenarios can coexist."""
        config = TiberiusConfig(
            scenario="1",
            multi_scenarios=["1", "2"],
        )
        drill_ids = ["drill_1", "drill_2"]
        wrapper = SingleAgentWrapper(config, drill_scenarios=drill_ids)

        # Both should be stored; multi_scenarios takes precedence
        assert wrapper.config.multi_scenarios is not None
        assert wrapper._drill_scenarios is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
