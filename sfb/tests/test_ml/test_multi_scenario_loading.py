"""Test that multi-scenarios can actually load in the game engine.

Specs match the curated rulebook scenario set (scenarios.txt index):
  1 = Training 1v1 (CA vs D7)        — 2 sides, 1 ship each
  2 = Scenario #1 (Battle Drill)     — 1 side  (cadet + 5 target drones)
  3 = Scenario #2 (Under Attack)     — 2 sides (cadet vs 8 drones)
  4 = Scenario #3 (Convoy Raid)      — 2 sides (Klingon cadet vs 4 freighters)
The pre-curation synthetic set (2 = reversed D7/CA, 4 = FF vs E4) is gone;
these specs were updated 2026-06-12 to match the shipped data.
"""
import pytest
from sfb.scenario.setup import load_scenario


class TestMultiScenarioLoading:
    """Verify that scenarios 1-4 load and parse correctly."""

    def test_scenario_1_loads(self):
        """Baseline: scenario 1 (CA vs D7) loads correctly."""
        scenario = load_scenario("1")
        assert scenario.scenario_id == "1"
        assert len(scenario.sides) == 2
        # Each side should have exactly 1 ship
        for side in scenario.sides:
            assert len(side.ships) == 1

    def test_scenario_2_loads(self):
        """Scenario 2 (Battle Drill, S1.0) — single side: cadet + 5 drones."""
        scenario = load_scenario("2")
        assert scenario.scenario_id == "2"
        assert "Battle Drill" in scenario.name
        assert len(scenario.sides) == 1
        (side,) = scenario.sides
        assert len(side.ships) == 6
        classes = [s.ship_class for s in side.ships]
        assert classes.count("Klingon Drone") == 5
        assert "Federation Cadet" in classes

    def test_scenario_3_loads(self):
        """Scenario 3 (Under Attack) — cadet vs 8 attacking drones."""
        scenario = load_scenario("3")
        assert scenario.scenario_id == "3"
        assert "Under Attack" in scenario.name
        assert len(scenario.sides) == 2
        by_id = {side.side_id: side for side in scenario.sides}
        assert set(by_id) == {"Your", "Drones"}
        assert len(by_id["Your"].ships) == 1
        assert len(by_id["Drones"].ships) == 8

    def test_scenario_4_loads(self):
        """Scenario 4 (Convoy Raid) — Klingon cadet vs 4 freighters."""
        scenario = load_scenario("4")
        assert scenario.scenario_id == "4"
        assert "Convoy Raid" in scenario.name
        assert len(scenario.sides) == 2
        by_id = {side.side_id: side for side in scenario.sides}
        assert set(by_id) == {"Your", "Convoy"}
        assert by_id["Your"].ships[0].ship_class == "Klingon Cadet"
        convoy_classes = {s.ship_class for s in by_id["Convoy"].ships}
        assert convoy_classes == {"Freighter"}
        assert len(by_id["Convoy"].ships) == 4

    def test_scenario_1_parses_ships_correctly(self):
        """Scenario 1 ships parse with correct fields."""
        scenario = load_scenario("1")
        all_ships = []
        for side in scenario.sides:
            all_ships.extend(side.ships)

        # Should have 2 ships
        assert len(all_ships) == 2
        # All should have valid ship classes
        for ship in all_ships:
            assert ship.ship_class
            assert ship.ship_name
            assert ship.speed > 0

    def test_scenario_2_parses_ships_correctly(self):
        """Scenario 2 ships parse with correct fields."""
        scenario = load_scenario("2")
        all_ships = []
        for side in scenario.sides:
            all_ships.extend(side.ships)

        assert len(all_ships) == 6
        for ship in all_ships:
            assert ship.ship_class
            assert ship.ship_name
            assert ship.speed > 0
        # Exactly one player-controlled ship (the cadet)
        assert sum(1 for s in all_ships if s.is_player_controlled) == 1

    def test_scenario_3_parses_ships_correctly(self):
        """Scenario 3 ships parse with correct fields."""
        scenario = load_scenario("3")
        all_ships = []
        for side in scenario.sides:
            all_ships.extend(side.ships)

        assert len(all_ships) == 9
        for ship in all_ships:
            assert ship.ship_class
            assert ship.ship_name
            assert ship.speed > 0
        assert sum(1 for s in all_ships if s.is_player_controlled) == 1

    def test_scenario_4_parses_convoy_correctly(self):
        """Scenario 4 (Convoy Raid) parses raider + freighters correctly."""
        scenario = load_scenario("4")
        all_ships = []
        for side in scenario.sides:
            all_ships.extend(side.ships)

        assert len(all_ships) == 5
        ship_classes = {ship.ship_class for ship in all_ships}
        assert ship_classes == {"Klingon Cadet", "Freighter"}
        for ship in all_ships:
            assert ship.speed > 0

    def test_all_scenarios_have_max_turns(self):
        """All scenarios have valid max_turns."""
        for scenario_id in ["1", "2", "3", "4"]:
            scenario = load_scenario(scenario_id)
            assert scenario.max_turns > 0
            # Should be reasonable (10-30 turns for training)
            assert scenario.max_turns <= 32

    def test_all_scenarios_have_names(self):
        """All scenarios have meaningful names."""
        for scenario_id in ["1", "2", "3", "4"]:
            scenario = load_scenario(scenario_id)
            assert scenario.name
            assert len(scenario.name) > 0

    def test_scenario_4_ship_names(self):
        """Scenario 4 ships have unique, meaningful names."""
        scenario = load_scenario("4")

        all_ships = []
        for side in scenario.sides:
            all_ships.extend(side.ships)

        ship_names = [ship.ship_name for ship in all_ships]
        assert len(ship_names) == 5
        assert len(set(ship_names)) == 5  # unique
        assert all(name for name in ship_names)  # No empty names


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
