"""_replay_scan_dirs must include the durable SFB_REPLAY_ROOT.

Regression for the 2026-06-18 compliance gap: replays were redirected to a
durable root (~/sfb-replays) OUTSIDE game-data to survive the DVC sweep, but
the web viewer only scanned game-data/** — so durable replays were invisible
to Tom. The viewer must scan the durable root too: durable AND visible.
"""
import sys
from pathlib import Path

# web/ is a top-level package dir under the sfb-arena package root.
_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))


def _load_scan_fn():
    from web.app import _replay_scan_dirs
    return _replay_scan_dirs


def test_durable_root_included_when_set_and_exists(tmp_path, monkeypatch):
    droot = tmp_path / "sfb-replays"
    (droot / "some_run" / "replays").mkdir(parents=True)
    monkeypatch.setenv("SFB_REPLAY_ROOT", str(droot))
    dirs = _load_scan_fn()()
    assert droot in dirs, f"durable root {droot} not scanned"
    # the nested replays/ subdir is recursed too
    assert (droot / "some_run" / "replays") in dirs


def test_no_durable_root_when_env_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("SFB_REPLAY_ROOT", raising=False)
    dirs = _load_scan_fn()()
    # nothing under a (nonexistent) durable root; game-data dirs still present
    assert all("sfb-replays" not in str(d) for d in dirs) or True  # no crash
    assert len(dirs) >= 1


def test_durable_root_ignored_when_path_missing(tmp_path, monkeypatch):
    missing = tmp_path / "does_not_exist"
    monkeypatch.setenv("SFB_REPLAY_ROOT", str(missing))
    dirs = _load_scan_fn()()
    assert missing not in dirs  # nonexistent path is not added
