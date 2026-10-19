"""Tests for scripts/dossier_inspect.py — the opponent-dossier reader.

Operator-facing read-only CLI. Mirrors the loading pattern in
test_director_review_cli.py: the script isn't a regular module, so we
load it via importlib.util.spec_from_file_location.
"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import pytest
from sfb.dossier.schema import (
    BehavioralStats,
    Dossier,
    DossierMetadata,
    ObservationEntry,
)
from sfb.dossier.store import DossierStore

_SCRIPT = (
    Path(__file__).resolve().parent.parent.parent
    / "scripts" / "dossier_inspect.py"
)
_spec = importlib.util.spec_from_file_location("dossier_inspect", _SCRIPT)
assert _spec and _spec.loader
dossier_inspect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dossier_inspect)


# ----- helpers --------------------------------------------------------

def _make_dossier(
    *,
    player_id: str,
    games: int = 1,
    win_rate: float = 0.0,
    range_mean: float | None = 12.0,
    range_std: float | None = 3.0,
    het: float = 1.0,
    drones: float = 0.5,
    high_speed: float = 0.4,
    favored_shield: int | None = 3,
    favorite_opening: str | None = "close_at_full_speed",
    display_name: str | None = None,
    notes: str = "",
) -> Dossier:
    return Dossier(
        metadata=DossierMetadata(
            player_id=player_id,
            display_name=display_name,
            first_seen_unix=time.time() - 3600.0,
            last_seen_unix=time.time(),
            notes=notes,
        ),
        stats=BehavioralStats(
            games_observed=games,
            win_rate_against_us=win_rate,
            preferred_engagement_range_mean=range_mean,
            preferred_engagement_range_std=range_std,
            het_aggression=het,
            high_speed_preference=high_speed,
            drone_usage_rate=drones,
            photon_overload_rate=0.2,
            proximity_photon_rate=0.1,
            favored_shield_facing=favored_shield,
            shield_reinforcement_aggression=0.3,
            favorite_opening=favorite_opening,
        ),
    )


def _write_dossier(base_dir: Path, dossier: Dossier) -> None:
    """Persist via DossierStore so the on-disk layout matches the writer."""
    store = DossierStore(dossier.metadata.player_id, base_dir=base_dir)
    store.save_dossier(dossier)


def _make_obs(
    *,
    game_id: str,
    turn: int,
    action_name: str,
    action_category: str = "fire",
    own_ship: str = "FED_CA",
    opponent_ship: str = "KLI_D7",
) -> ObservationEntry:
    return ObservationEntry(
        game_id=game_id,
        turn=turn,
        impulse=4,
        own_ship=own_ship,
        opponent_ship=opponent_ship,
        own_range=10.0,
        own_facing=1,
        opponent_range_to_own=10.0,
        action_category=action_category,  # type: ignore[arg-type]
        action_name=action_name,
        action_payload={},
    )


# ----- load_all_dossiers ----------------------------------------------

class TestLoadAllDossiers:
    def test_returns_empty_when_basedir_missing(self, tmp_path):
        missing = tmp_path / "does_not_exist"
        assert dossier_inspect.load_all_dossiers(missing) == []

    def test_returns_empty_when_basedir_empty(self, tmp_path):
        assert dossier_inspect.load_all_dossiers(tmp_path) == []

    def test_returns_tuples_of_id_and_dossier(self, tmp_path):
        _write_dossier(tmp_path, _make_dossier(player_id="alpha", games=4))
        _write_dossier(tmp_path, _make_dossier(player_id="bravo", games=8))
        rows = dossier_inspect.load_all_dossiers(tmp_path)
        assert len(rows) == 2
        ids = {oid for oid, _ in rows}
        assert ids == {"alpha", "bravo"}
        for oid, d in rows:
            assert isinstance(d, Dossier)
            assert d.metadata.player_id == oid

    def test_skips_dirs_without_dossier_json(self, tmp_path):
        _write_dossier(tmp_path, _make_dossier(player_id="real", games=2))
        # An empty directory should be silently skipped (in-progress).
        (tmp_path / "stray").mkdir()
        rows = dossier_inspect.load_all_dossiers(tmp_path)
        assert len(rows) == 1
        assert rows[0][0] == "real"

    def test_raises_on_malformed_dossier(self, tmp_path):
        bad = tmp_path / "broken"
        bad.mkdir()
        (bad / "dossier.json").write_text("{not valid json")
        with pytest.raises(ValueError):
            dossier_inspect.load_all_dossiers(tmp_path)


# ----- render_list_text -----------------------------------------------

class TestRenderListText:
    def test_empty_says_no_dossiers(self):
        out = dossier_inspect.render_list_text([])
        assert "no dossiers" in out.lower()

    def test_contains_column_headers_when_populated(self):
        rows = [("alpha", _make_dossier(player_id="alpha", games=3))]
        out = dossier_inspect.render_list_text(rows)
        # Headers expected.
        for col in (
            "opponent_id", "games", "win_rate",
            "range_mean", "het", "drones", "high_speed",
        ):
            assert col in out

    def test_sorts_by_games_desc(self):
        rows = [
            ("alpha", _make_dossier(player_id="alpha", games=2)),
            ("bravo", _make_dossier(player_id="bravo", games=10)),
            ("charlie", _make_dossier(player_id="charlie", games=5)),
        ]
        out = dossier_inspect.render_list_text(rows)
        i_bravo = out.index("bravo")
        i_charlie = out.index("charlie")
        i_alpha = out.index("alpha")
        assert i_bravo < i_charlie < i_alpha


# ----- render_detail_text / json --------------------------------------

class TestRenderDetail:
    def test_detail_text_includes_key_stats(self):
        d = _make_dossier(
            player_id="klingon_d7", games=7,
            win_rate=0.42, het=1.5, drones=0.9,
            favored_shield=4, favorite_opening="oblique_approach",
        )
        out = dossier_inspect.render_detail_text(d)
        # Identity surfaces.
        assert "klingon_d7" in out
        # Section headers.
        for section in ("identity", "engagement", "maneuver",
                        "weapons", "shields", "opening"):
            assert section in out
        # Key stats.
        assert "games_observed" in out
        assert "7" in out
        assert "42.0%" in out  # win_rate
        assert "het_aggression" in out
        assert "oblique_approach" in out

    def test_detail_json_round_trips(self):
        d = _make_dossier(player_id="x", games=3, win_rate=0.5)
        out = dossier_inspect.render_detail_json(d)
        parsed = json.loads(out)
        # Round-trip back into Dossier.
        again = Dossier.model_validate(parsed)
        assert again.metadata.player_id == "x"
        assert again.stats.games_observed == 3
        assert again.stats.win_rate_against_us == pytest.approx(0.5)


# ----- tail_observations ----------------------------------------------

class TestTailObservations:
    def test_returns_empty_when_no_observations(self, tmp_path):
        _write_dossier(tmp_path, _make_dossier(player_id="alpha"))
        obs = dossier_inspect.tail_observations(
            "alpha", tmp_path, n=10,
        )
        assert obs == []

    def test_returns_last_n_entries(self, tmp_path):
        store = DossierStore("alpha", base_dir=tmp_path)
        for i in range(15):
            store.append_observation(_make_obs(
                game_id=f"game-{i:03d}",
                turn=i,
                action_name=f"ACT_{i}",
            ))
        obs = dossier_inspect.tail_observations(
            "alpha", tmp_path, n=5,
        )
        assert len(obs) == 5
        # Should be the LAST five — turns 10..14.
        assert [o.turn for o in obs] == [10, 11, 12, 13, 14]


# ----- filter_by_min_games --------------------------------------------

class TestMinGamesFilter:
    def test_keeps_only_at_or_above_threshold(self):
        rows = [
            ("a", _make_dossier(player_id="a", games=1)),
            ("b", _make_dossier(player_id="b", games=5)),
            ("c", _make_dossier(player_id="c", games=10)),
        ]
        out = dossier_inspect.filter_by_min_games(rows, 5)
        assert {oid for oid, _ in out} == {"b", "c"}

    def test_zero_keeps_all(self):
        rows = [
            ("a", _make_dossier(player_id="a", games=0)),
            ("b", _make_dossier(player_id="b", games=3)),
        ]
        out = dossier_inspect.filter_by_min_games(rows, 0)
        assert len(out) == 2


# ----- CLI ------------------------------------------------------------

class TestCLI:
    def test_list_mode_default_renders_table(self, tmp_path, capsys):
        _write_dossier(tmp_path, _make_dossier(player_id="alpha", games=4))
        rc = dossier_inspect.main([
            "--base-dir", str(tmp_path),
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "OPPONENT DOSSIERS" in out
        assert "alpha" in out

    def test_list_mode_empty_basedir_says_no_dossiers(
        self, tmp_path, capsys,
    ):
        rc = dossier_inspect.main([
            "--base-dir", str(tmp_path),
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "no dossiers" in out.lower()

    def test_detail_mode_text(self, tmp_path, capsys):
        _write_dossier(
            tmp_path,
            _make_dossier(player_id="kli_d7", games=9, win_rate=0.7),
        )
        rc = dossier_inspect.main([
            "--base-dir", str(tmp_path),
            "--opponent", "kli_d7",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "DOSSIER" in out
        assert "kli_d7" in out
        assert "70.0%" in out

    def test_detail_mode_missing_opponent_returns_1(
        self, tmp_path, capsys,
    ):
        rc = dossier_inspect.main([
            "--base-dir", str(tmp_path),
            "--opponent", "ghost",
        ])
        assert rc == 1
        err = capsys.readouterr().err
        assert "ghost" in err

    def test_format_json_for_list_mode(self, tmp_path, capsys):
        _write_dossier(tmp_path, _make_dossier(player_id="alpha", games=4))
        rc = dossier_inspect.main([
            "--base-dir", str(tmp_path),
            "--format", "json",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert "opponents" in parsed
        assert len(parsed["opponents"]) == 1
        assert parsed["opponents"][0]["opponent_id"] == "alpha"

    def test_format_json_for_detail_mode(self, tmp_path, capsys):
        _write_dossier(tmp_path, _make_dossier(player_id="x", games=2))
        rc = dossier_inspect.main([
            "--base-dir", str(tmp_path),
            "--opponent", "x",
            "--format", "json",
        ])
        assert rc == 0
        parsed = json.loads(capsys.readouterr().out)
        # Round-trips into a Dossier.
        d = Dossier.model_validate(parsed)
        assert d.metadata.player_id == "x"

    def test_min_games_filter_applied_in_list_mode(self, tmp_path, capsys):
        _write_dossier(tmp_path, _make_dossier(player_id="few", games=1))
        _write_dossier(tmp_path, _make_dossier(player_id="many", games=20))
        rc = dossier_inspect.main([
            "--base-dir", str(tmp_path),
            "--min-games", "5",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "many" in out
        assert "few" not in out

    def test_observations_mode_tail(self, tmp_path, capsys):
        _write_dossier(tmp_path, _make_dossier(player_id="alpha"))
        store = DossierStore("alpha", base_dir=tmp_path)
        for i in range(8):
            store.append_observation(_make_obs(
                game_id=f"g-{i}", turn=i, action_name=f"FIRE_{i}",
            ))
        rc = dossier_inspect.main([
            "--base-dir", str(tmp_path),
            "--opponent", "alpha",
            "--observations",
            "-n", "3",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "OBSERVATIONS" in out
        # Last 3 observation action names should appear.
        assert "FIRE_7" in out
        assert "FIRE_6" in out
        assert "FIRE_5" in out
        # Earlier ones should not be in the tail.
        assert "FIRE_0" not in out

    def test_observations_mode_json(self, tmp_path, capsys):
        _write_dossier(tmp_path, _make_dossier(player_id="alpha"))
        store = DossierStore("alpha", base_dir=tmp_path)
        store.append_observation(_make_obs(
            game_id="g-0", turn=0, action_name="FIRE_PHASER_1",
        ))
        rc = dossier_inspect.main([
            "--base-dir", str(tmp_path),
            "--opponent", "alpha",
            "--observations",
            "--format", "json",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert isinstance(parsed, list)
        assert len(parsed) == 1
        assert parsed[0]["action_name"] == "FIRE_PHASER_1"

    def test_malformed_dossier_returns_2(self, tmp_path, capsys):
        # Create a directory with a broken dossier.json so list mode
        # surfaces exit code 2.
        bad = tmp_path / "broken"
        bad.mkdir()
        (bad / "dossier.json").write_text("{not valid json")
        rc = dossier_inspect.main([
            "--base-dir", str(tmp_path),
        ])
        assert rc == 2
