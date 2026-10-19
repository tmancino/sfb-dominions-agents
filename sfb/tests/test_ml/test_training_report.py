"""Tests for the standardized training report system."""
import json
import tempfile

import pytest
from sfb.ml.autoresearch.training_report import (
    calculate_posture_diversity,
    generate_training_report,
)


class TestTrainingReport:
    """Test training report generation."""

    def test_empty_replay_dir(self):
        """Generating report from empty directory returns empty dict."""
        with tempfile.TemporaryDirectory() as tmpdir:
            report = generate_training_report(
                replay_dir=tmpdir,
                agent_name="test",
                output_path=f"{tmpdir}/report.json",
            )
            assert report == {}

    def test_report_json_structure(self, tmp_path):
        """Generated report has all required sections."""
        # Create a mock replay file
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        report = generate_training_report(
            replay_dir=tmp_path,
            agent_name="test",
            output_path=output_file,
        )

        # Check structure
        assert "metadata" in report
        assert "game_results" in report
        assert "firing_discipline" in report
        assert "shield_discipline" in report
        assert "weapon_management" in report
        assert "combat_metrics" in report
        assert "ew_allocations" in report
        assert "movement_patterns" in report
        assert "posture_distribution" in report

    def test_report_saved_to_file(self, tmp_path):
        """Report is saved to output file."""
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        generate_training_report(
            replay_dir=tmp_path,
            agent_name="test",
            output_path=output_file,
        )

        assert output_file.exists()
        with open(output_file) as f:
            report = json.load(f)
        assert report.get("metadata", {}).get("agent") == "test"

    def test_metadata_fields(self, tmp_path):
        """Metadata contains expected fields."""
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        report = generate_training_report(
            replay_dir=tmp_path,
            agent_name="test_agent",
            output_path=output_file,
        )

        metadata = report.get("metadata", {})
        assert metadata.get("agent") == "test_agent"
        assert "generated_at" in metadata
        assert "replays_analyzed" in metadata
        assert "replay_files_count" in metadata

    def test_game_results_fields(self, tmp_path):
        """Game results section has expected fields."""
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        report = generate_training_report(
            replay_dir=tmp_path,
            agent_name="test",
            output_path=output_file,
        )

        results = report.get("game_results", {})
        assert "total_games" in results
        assert "wins" in results
        assert "losses" in results
        assert "draws" in results
        assert "win_rate_pct" in results
        assert "kill_rate_pct" in results
        assert "survival_rate_pct" in results

    def test_shield_discipline_section(self, tmp_path):
        """Shield discipline has status and target indicators."""
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        report = generate_training_report(
            replay_dir=tmp_path,
            agent_name="test",
            output_path=output_file,
        )

        shield = report.get("shield_discipline", {})
        assert "full_activation_pct" in shield
        assert "partial_activation_pct" in shield
        assert "none_activation_pct" in shield
        assert "target_pct" in shield
        assert "status" in shield

    def test_weapon_management_section(self, tmp_path):
        """Weapon management has arming rates and status."""
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        report = generate_training_report(
            replay_dir=tmp_path,
            agent_name="test",
            output_path=output_file,
        )

        weapons = report.get("weapon_management", {})
        assert "armed_rate_pct" in weapons
        assert "not_armed_rate_pct" in weapons
        assert "phaser_fired_pct" in weapons
        assert "hw_fired_pct" in weapons
        assert "target_armed_pct" in weapons
        assert "status" in weapons

    def test_ew_allocations_section(self, tmp_path):
        """EW allocations section has ECM/ECCM and utilization metrics."""
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        report = generate_training_report(
            replay_dir=tmp_path,
            agent_name="test",
            output_path=output_file,
        )

        ew = report.get("ew_allocations", {})
        assert "avg_ecm" in ew
        assert "avg_eccm" in ew
        assert "total_ew" in ew
        assert "ew_utilization_pct" in ew
        assert "offensive_ratio_pct" in ew
        assert "defensive_ratio_pct" in ew

    def test_posture_distribution_section(self, tmp_path):
        """Posture distribution has diversity score and distributions."""
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        report = generate_training_report(
            replay_dir=tmp_path,
            agent_name="test",
            output_path=output_file,
        )

        postures = report.get("posture_distribution", {})
        assert "distributions" in postures
        assert "diversity_score" in postures
        assert "most_used" in postures

    def test_posture_diversity_calculation(self):
        """Shannon entropy calculation for posture diversity."""
        # All same posture: diversity = 0
        diversity = calculate_posture_diversity({0: 100})
        assert diversity == 0.0

        # Equal distribution: diversity = 1.0
        diversity = calculate_posture_diversity({0: 1, 1: 1, 2: 1, 3: 1, 4: 1})
        assert diversity == pytest.approx(1.0, abs=0.01)

        # Empty: diversity = 0
        diversity = calculate_posture_diversity({})
        assert diversity == 0.0

    def test_firing_discipline_section(self, tmp_path):
        """Firing discipline has accuracy and discipline metrics."""
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        report = generate_training_report(
            replay_dir=tmp_path,
            agent_name="test",
            output_path=output_file,
        )

        firing = report.get("firing_discipline", {})
        assert "total_shots" in firing
        assert "hits" in firing
        assert "misses" in firing
        assert "hit_rate_pct" in firing
        assert "avg_fire_range" in firing
        assert "out_of_arc_per_game" in firing
        assert "invalid_fire_per_game" in firing

    def test_combat_metrics_section(self, tmp_path):
        """Combat metrics has damage and kill statistics."""
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        report = generate_training_report(
            replay_dir=tmp_path,
            agent_name="test",
            output_path=output_file,
        )

        combat = report.get("combat_metrics", {})
        assert "total_kills" in combat
        assert "kill_rate_pct" in combat
        assert "survival_rate_pct" in combat
        assert "avg_damage_dealt" in combat
        assert "avg_damage_taken" in combat
        assert "damage_ratio" in combat

    def test_multiple_agent_types(self, tmp_path):
        """Report generation works with different agent names."""
        replay_file = tmp_path / "test.jsonl"
        replay_file.write_text(
            json.dumps({"event_type": "game_start", "data": {"ships": {}}}) + "\n"
        )

        output_file = tmp_path / "report.json"
        for agent_name in ["tiberius", "apollo", "custom_agent"]:
            report = generate_training_report(
                replay_dir=tmp_path,
                agent_name=agent_name,
                output_path=output_file,
            )
            assert report.get("metadata", {}).get("agent") == agent_name
