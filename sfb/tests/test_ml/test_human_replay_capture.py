"""Tests for human replay capture and benchmarking."""
from __future__ import annotations

import json

from sfb.ml.benchmark_vs_human import benchmark_vs_human
from sfb.ml.human_replay_capture import HumanGameMetadata, HumanReplayCapture


class TestHumanGameMetadata:
    """Test metadata serialization."""

    def test_metadata_creation(self):
        """Create metadata for a human vs AI game."""
        metadata = HumanGameMetadata(
            game_id="human_001_20260312_0913",
            timestamp=1773306780,
            datetime_str="2026-03-12T09:13:00Z",
            player_1_id="player1",
            player_1_type="human",
            player_1_ship_id="Enterprise",
            player_1_ship_class="CA",
            player_1_skill_level="intermediate",
            player_2_id="tiberius",
            player_2_type="ai",
            player_2_ship_id="IKS Dawnslayer",
            player_2_ship_class="D7",
            player_2_checkpoint="checkpoints/ppo_step50000.pt",
            game_outcome="loss",
            winner_id="tiberius",
            matchup_type="human_vs_ai",
            game_length_turns=12,
            events_count=2847,
            player_1_damage_dealt=150.0,
            player_1_damage_taken=300.0,
            player_2_damage_dealt=300.0,
            player_2_damage_taken=150.0,
            notes="Testing fire_head pretraining effects",
        )

        assert metadata.game_id == "human_001_20260312_0913"
        assert metadata.player_1_type == "human"
        assert metadata.player_2_type == "ai"
        assert metadata.matchup_type == "human_vs_ai"

    def test_metadata_to_dict(self):
        """Serialize metadata to dict."""
        metadata = HumanGameMetadata(
            game_id="test_001",
            timestamp=1773306780,
            datetime_str="2026-03-12T09:13:00Z",
            player_1_id="human1",
            player_1_type="human",
            player_1_ship_id="ship1",
            player_1_ship_class="CA",
            player_2_id="human2",
            player_2_type="human",
            player_2_ship_id="ship2",
            player_2_ship_class="D7",
            game_outcome="draw",
            matchup_type="human_vs_human",
        )

        d = metadata.to_dict()
        assert d["game_id"] == "test_001"
        assert d["player_1_type"] == "human"
        assert d["matchup_type"] == "human_vs_human"


class TestHumanReplayCapture:
    """Test replay capture and storage."""

    def test_detect_human_players_human_vs_human(self):
        """Detect human vs human matchup."""
        players = {"player_0": "human", "player_1": "human"}
        has_human, matchup_type = HumanReplayCapture.detect_human_players(players)

        assert has_human is True
        assert matchup_type == "human_vs_human"

    def test_detect_human_players_human_vs_ai(self):
        """Detect human vs AI matchup."""
        players = {"player_0": "human", "player_1": "ai"}
        has_human, matchup_type = HumanReplayCapture.detect_human_players(players)

        assert has_human is True
        assert matchup_type == "human_vs_ai"

    def test_detect_human_players_ai_vs_ai(self):
        """Detect AI vs AI (no humans)."""
        players = {"player_0": "ai", "player_1": "ai"}
        has_human, matchup_type = HumanReplayCapture.detect_human_players(players)

        assert has_human is False
        assert matchup_type == "ai_vs_ai"

    def test_save_replay_human_vs_ai(self, tmp_path):
        """Save a human vs AI replay."""
        capture = HumanReplayCapture(tmp_path)

        events = [
            {"event_type": "game_start", "turn": 0, "data": {}},
            {"event_type": "turn_start", "turn": 1, "data": {}},
            {"event_type": "game_end", "turn": 1, "data": {"winner": "tiberius"}},
        ]

        metadata = HumanGameMetadata(
            game_id="test_001",
            timestamp=1000,
            datetime_str="2026-03-12T09:13:00Z",
            player_1_id="human1",
            player_1_type="human",
            player_1_ship_id="ship1",
            player_1_ship_class="CA",
            player_1_skill_level="intermediate",
            player_2_id="ai1",
            player_2_type="ai",
            player_2_ship_id="ship2",
            player_2_ship_class="D7",
            player_2_checkpoint="checkpoints/model.pt",
            game_outcome="loss",
            winner_id="ai1",
            matchup_type="human_vs_ai",
            game_length_turns=1,
            events_count=3,
        )

        replay_path = capture.save_replay(events, metadata)
        assert replay_path.exists()
        assert replay_path.name == "game_test_001.jsonl"

        # Verify metadata was written
        metadata_file = tmp_path / "human_vs_ai" / "metadata.jsonl"
        assert metadata_file.exists()
        with open(metadata_file) as f:
            line = f.readline()
            saved_metadata = json.loads(line)
            assert saved_metadata["game_id"] == "test_001"
            assert saved_metadata["matchup_type"] == "human_vs_ai"

    def test_save_replay_human_vs_human(self, tmp_path):
        """Save a human vs human replay."""
        capture = HumanReplayCapture(tmp_path)

        events = [
            {"event_type": "game_start", "turn": 0, "data": {}},
            {"event_type": "game_end", "turn": 1, "data": {"winner": "player_0"}},
        ]

        metadata = HumanGameMetadata(
            game_id="test_002",
            timestamp=2000,
            datetime_str="2026-03-12T10:00:00Z",
            player_1_id="human1",
            player_1_type="human",
            player_1_ship_id="ship1",
            player_1_ship_class="CA",
            player_2_id="human2",
            player_2_type="human",
            player_2_ship_id="ship2",
            player_2_ship_class="D7",
            game_outcome="win",
            winner_id="human1",
            matchup_type="human_vs_human",
            game_length_turns=1,
            events_count=2,
        )

        replay_path = capture.save_replay(events, metadata)
        assert replay_path.exists()

        # Verify it went to human_vs_human directory
        hvh_dir = tmp_path / "human_vs_human" / "raw"
        assert (hvh_dir / "game_test_002.jsonl").exists()

    def test_save_replay_with_skill_labeling(self, tmp_path):
        """Save replay with skill level labeling."""
        capture = HumanReplayCapture(tmp_path)

        events = [{"event_type": "game_start", "turn": 0, "data": {}}]

        metadata = HumanGameMetadata(
            game_id="skilled_001",
            timestamp=3000,
            datetime_str="2026-03-12T11:00:00Z",
            player_1_id="expert_human",
            player_1_type="human",
            player_1_ship_id="ship1",
            player_1_ship_class="CA",
            player_1_skill_level="expert",
            player_2_id="ai1",
            player_2_type="ai",
            player_2_ship_id="ship2",
            player_2_ship_class="D7",
            game_outcome="win",
            winner_id="expert_human",
            matchup_type="human_vs_ai",
            game_length_turns=5,
            events_count=1,
        )

        replay_path = capture.save_replay(events, metadata)
        assert replay_path.exists()

        # Verify labeled copy was created
        labeled_path = tmp_path / "labeled" / "expert" / "game_skilled_001.jsonl"
        assert labeled_path.exists()

    def test_load_metadata(self, tmp_path):
        """Load metadata for a matchup type."""
        capture = HumanReplayCapture(tmp_path)

        # Create two games
        for i in range(2):
            metadata = HumanGameMetadata(
                game_id=f"load_test_{i}",
                timestamp=4000 + i,
                datetime_str=f"2026-03-12T12:{i:02d}:00Z",
                player_1_id="human1",
                player_1_type="human",
                player_1_ship_id="ship1",
                player_1_ship_class="CA",
                player_1_skill_level="intermediate",
                player_2_id="ai1",
                player_2_type="ai",
                player_2_ship_id="ship2",
                player_2_ship_class="D7",
                game_outcome="loss" if i == 0 else "win",
                winner_id="ai1" if i == 0 else "human1",
                matchup_type="human_vs_ai",
                game_length_turns=1,
                events_count=1,
            )
            capture.save_replay([{"event_type": "test"}], metadata)

        loaded = capture.load_metadata("human_vs_ai")
        assert len(loaded) == 2
        assert loaded[0].game_id == "load_test_0"
        assert loaded[1].game_id == "load_test_1"

    def test_load_metadata_empty(self, tmp_path):
        """Load metadata when none exists."""
        capture = HumanReplayCapture(tmp_path)
        loaded = capture.load_metadata("human_vs_ai")
        assert loaded == []


class TestBenchmark:
    """Test benchmarking functionality."""

    def test_benchmark_vs_human(self, tmp_path):
        """Run benchmark with sample data."""
        capture = HumanReplayCapture(tmp_path)

        # Create sample games
        games_data = [
            ("novice", 1, "win"),  # novice wins
            ("novice", 0, "loss"),  # novice loses
            ("intermediate", 1, "win"),
            ("intermediate", 0, "loss"),
            ("expert", 0, "loss"),
        ]

        for skill, idx, outcome in games_data:
            metadata = HumanGameMetadata(
                game_id=f"bench_{skill}_{idx}",
                timestamp=5000 + idx,
                datetime_str="2026-03-12T13:00:00Z",
                player_1_id="human",
                player_1_type="human",
                player_1_ship_id="ship1",
                player_1_ship_class="CA",
                player_1_skill_level=skill,
                player_2_id="ai",
                player_2_type="ai",
                player_2_ship_id="ship2",
                player_2_ship_class="D7",
                game_outcome=outcome,
                winner_id="ai" if outcome == "loss" else "human",
                matchup_type="human_vs_ai",
                game_length_turns=1,
                events_count=1,
                player_1_damage_dealt=50.0,
                player_1_damage_taken=100.0,
                player_2_damage_dealt=100.0,
                player_2_damage_taken=50.0,
            )
            capture.save_replay([{"event_type": "test"}], metadata)

        results = benchmark_vs_human(tmp_path)

        assert results["total_games"] == 5
        assert "novice" in results["skill_levels"]
        assert "intermediate" in results["skill_levels"]
        assert "expert" in results["skill_levels"]

        # Novice: 1 win, 1 loss = 50% human win rate
        assert results["skill_levels"]["novice"]["n_games"] == 2
        assert results["skill_levels"]["novice"]["human_win_rate"] == 50.0

        # Intermediate: 1 win, 1 loss = 50% human win rate
        assert results["skill_levels"]["intermediate"]["n_games"] == 2
        assert results["skill_levels"]["intermediate"]["human_win_rate"] == 50.0

        # Expert: 0 wins, 1 loss = 0% human win rate
        assert results["skill_levels"]["expert"]["n_games"] == 1
        assert results["skill_levels"]["expert"]["human_win_rate"] == 0.0
