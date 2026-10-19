"""Tests for EAF outcome tracker."""
import json
from pathlib import Path

from sfb.ml.eaf_outcomes import EAFAnalyzer, EAFOutcomeLogger, EAFOutcomeRecord


class TestEAFOutcomeRecord:
    def test_create_record(self):
        rec = EAFOutcomeRecord(
            game_id="g1", turn=1, ship_id="Enterprise",
            ship_class="CA", allocations={"Movement": 10, "LifeSup": 2},
        )
        assert rec.game_id == "g1"
        assert rec.turn == 1
        assert rec.game_winner == ""

    def test_defaults(self):
        rec = EAFOutcomeRecord(
            game_id="g1", turn=1, ship_id="s1",
            ship_class="CA", allocations={},
        )
        assert rec.template_name is None
        assert rec.survived is True
        assert rec.own_hull_pct == 1.0


class TestEAFOutcomeLogger:
    def test_record_and_flush(self, tmp_path):
        output = str(tmp_path / "test_outcomes.jsonl")
        log = EAFOutcomeLogger(output)

        rec = EAFOutcomeRecord(
            game_id="g1", turn=1, ship_id="s1",
            ship_class="CA", allocations={"Movement": 10},
        )
        log.record(rec)
        count = log.flush()

        assert count == 1
        lines = Path(output).read_text().strip().split("\n")
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["game_id"] == "g1"

    def test_backfill_outcome(self, tmp_path):
        output = str(tmp_path / "test_outcomes.jsonl")
        log = EAFOutcomeLogger(output)

        rec1 = EAFOutcomeRecord(game_id="g1", turn=1, ship_id="s1", ship_class="CA", allocations={})
        rec2 = EAFOutcomeRecord(game_id="g1", turn=2, ship_id="s1", ship_class="CA", allocations={})
        log.record(rec1)
        log.record(rec2)

        log.backfill_outcome("g1", "own", survived_ships={"s1"})

        assert rec1.game_winner == "own"
        assert rec2.game_winner == "own"
        assert rec1.survived is True

    def test_multiple_games(self, tmp_path):
        output = str(tmp_path / "test_outcomes.jsonl")
        log = EAFOutcomeLogger(output)

        log.record(EAFOutcomeRecord(game_id="g1", turn=1, ship_id="s1", ship_class="CA", allocations={}))
        log.record(EAFOutcomeRecord(game_id="g2", turn=1, ship_id="s2", ship_class="D7", allocations={}))

        log.backfill_outcome("g1", "own")
        log.backfill_outcome("g2", "enemy")

        count = log.flush()
        assert count == 2

    def test_clear(self, tmp_path):
        output = str(tmp_path / "test_outcomes.jsonl")
        log = EAFOutcomeLogger(output)
        log.record(EAFOutcomeRecord(game_id="g1", turn=1, ship_id="s1", ship_class="CA", allocations={}))
        log.clear()
        count = log.flush()
        assert count == 0

    def test_flush_empty(self, tmp_path):
        output = str(tmp_path / "test_outcomes.jsonl")
        log = EAFOutcomeLogger(output)
        count = log.flush()
        assert count == 0


class TestEAFAnalyzer:
    def _write_records(self, path, records):
        with open(path, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    def test_load(self, tmp_path):
        path = str(tmp_path / "outcomes.jsonl")
        self._write_records(path, [
            {"game_id": "g1", "template_name": "balanced", "game_winner": "own", "derived_speed": 10, "range_to_enemy": 8},
        ])
        analyzer = EAFAnalyzer(path)
        count = analyzer.load()
        assert count == 1

    def test_top_patterns(self, tmp_path):
        path = str(tmp_path / "outcomes.jsonl")
        records = []
        for i in range(10):
            records.append({
                "game_id": f"g{i}", "template_name": "aggressive",
                "game_winner": "own" if i < 7 else "enemy",
                "derived_speed": 16, "range_to_enemy": 4,
            })
        for i in range(10):
            records.append({
                "game_id": f"g{10+i}", "template_name": "defensive",
                "game_winner": "own" if i < 3 else "enemy",
                "derived_speed": 8, "range_to_enemy": 12,
            })
        self._write_records(path, records)

        analyzer = EAFAnalyzer(path)
        analyzer.load()
        top = analyzer.top_patterns(min_games=5)

        assert len(top) == 2
        assert top[0]["template_name"] == "aggressive"
        assert top[0]["win_rate"] == 0.7

    def test_by_range(self, tmp_path):
        path = str(tmp_path / "outcomes.jsonl")
        records = [
            {"game_id": "g1", "range_to_enemy": 4, "game_winner": "own", "derived_speed": 10},
            {"game_id": "g2", "range_to_enemy": 12, "game_winner": "enemy", "derived_speed": 8},
            {"game_id": "g3", "range_to_enemy": 3, "game_winner": "own", "derived_speed": 16},
        ]
        self._write_records(path, records)

        analyzer = EAFAnalyzer(path)
        analyzer.load()

        close = analyzer.by_range(1, 4)
        assert len(close) == 1
        assert close[0]["total_records"] == 2
        assert close[0]["win_rate"] == 1.0

    def test_empty_file(self, tmp_path):
        path = str(tmp_path / "empty.jsonl")
        Path(path).touch()
        analyzer = EAFAnalyzer(path)
        count = analyzer.load()
        assert count == 0
        assert analyzer.top_patterns() == []
