"""Tests for tactical drill scenarios."""
import pytest
from sfb.ml.drill_scenarios import (
    DRILL_CONFIGS,
    DRILL_SCENARIO_IDS,
    get_drill_scenario,
    is_drill_scenario,
)


class TestDrillConfigs:
    def test_drills_defined(self):
        assert len(DRILL_CONFIGS) == 14

    def test_all_ids_in_list(self):
        assert set(DRILL_SCENARIO_IDS) == set(DRILL_CONFIGS.keys())

    def test_all_start_with_drill(self):
        for name in DRILL_CONFIGS:
            assert name.startswith("drill_"), f"{name} should start with 'drill_'"

    def test_all_have_descriptions(self):
        for name, config in DRILL_CONFIGS.items():
            assert config.description, f"{name}: missing description"
            assert config.training_focus, f"{name}: missing training_focus"

    def test_speeds_non_negative(self):
        for name, config in DRILL_CONFIGS.items():
            assert config.fed_speed >= 0, f"{name}: negative fed_speed"
            assert config.klingon_speed >= 0, f"{name}: negative klingon_speed"

    def test_max_turns_positive(self):
        for name, config in DRILL_CONFIGS.items():
            assert config.max_turns > 0, f"{name}: max_turns must be positive"


class TestGetDrillScenario:
    def test_each_drill_creates_valid_scenario(self):
        for drill_id in DRILL_SCENARIO_IDS:
            scenario = get_drill_scenario(drill_id)
            assert scenario.scenario_id == drill_id
            assert len(scenario.sides) == 2
            assert len(scenario.sides[0].ships) == 1
            assert len(scenario.sides[1].ships) == 1

    def test_close_combat_range(self):
        scenario = get_drill_scenario("drill_close_combat")
        fed = scenario.sides[0].ships[0]
        klingon = scenario.sides[1].ships[0]
        # Compute range using axial distance
        dq = abs(fed.position[0] - klingon.position[0])
        dr = abs(fed.position[1] - klingon.position[1])
        ds = abs((-fed.position[0] - fed.position[1]) - (-klingon.position[0] - klingon.position[1]))
        hex_range = max(dq, dr, ds)
        assert hex_range == 4, f"Close combat drill should be range 4, got {hex_range}"

    def test_approach_long_range(self):
        scenario = get_drill_scenario("drill_approach")
        fed = scenario.sides[0].ships[0]
        klingon = scenario.sides[1].ships[0]
        dq = abs(fed.position[0] - klingon.position[0])
        dr = abs(fed.position[1] - klingon.position[1])
        ds = abs((-fed.position[0] - fed.position[1]) - (-klingon.position[0] - klingon.position[1]))
        hex_range = max(dq, dr, ds)
        assert hex_range == 20, f"Approach drill should be range 20, got {hex_range}"

    def test_unknown_drill_raises(self):
        with pytest.raises(ValueError, match="Unknown drill"):
            get_drill_scenario("nonexistent_drill")

    def test_fed_ship_is_ca(self):
        for drill_id in DRILL_SCENARIO_IDS:
            scenario = get_drill_scenario(drill_id)
            fed_ship = scenario.sides[0].ships[0]
            assert fed_ship.ship_class == "CA"

    def test_klingon_ship_is_d7(self):
        for drill_id in DRILL_SCENARIO_IDS:
            scenario = get_drill_scenario(drill_id)
            klingon_ship = scenario.sides[1].ships[0]
            assert klingon_ship.ship_class == "D7"

    def test_floating_map_enabled(self):
        for drill_id in DRILL_SCENARIO_IDS:
            scenario = get_drill_scenario(drill_id)
            assert scenario.floating_map is True


class TestIsDrillScenario:
    def test_drill_ids_recognized(self):
        for drill_id in DRILL_SCENARIO_IDS:
            assert is_drill_scenario(drill_id) is True

    def test_regular_scenario_not_drill(self):
        assert is_drill_scenario("1") is False
        assert is_drill_scenario("standard") is False
