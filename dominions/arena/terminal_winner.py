"""Terminal winner evidence from archived native hosting, never policy inputs."""

import hashlib
import json
import re
from pathlib import Path

from dominions.arena.combat_pairs import verified_object
from dominions.formats.decode_2h import NotA2hFile, read_header

_MARKER = re.compile(r"^Game Victory: (\d+) \[([^\]\r\n]+)\]$", re.MULTILINE)
_ASCENSION = re.compile(
    r"\ARejoice! A true god has ascended!\n\n"
    r"(?P<god>[^\r\n]+), great ruler of (?P<nation>[^.!?\r\n]+), "
    r"has led (?P<pronoun>his|her|their) people to victory!\n\n"
)


def _terminal_message_bytes(root, setup, teacher_root):
    """Load the authenticated terminal message object.

    Resolver debug is optional corroboration.  The player report is the native
    source of the victory message and is decoded below; this object is retained
    only for the older capture path that already authenticated it.
    """
    manifest_path = teacher_root / "manifest.json"
    if manifest_path.is_file():
        teacher = json.loads(manifest_path.read_text())
        _, native = verified_object(teacher_root, teacher, "native_host_debug")
        return native
    raise FileNotFoundError("authenticated terminal message evidence is missing")


def _debug_marker(native: bytes):
    markers = set(_MARKER.findall(native.decode("utf8", errors="replace")))
    if len(markers) != 1:
        return None
    nation, name = next(iter(markers))
    return {"winner": int(nation), "native_name": name,
            "native_sha256": hashlib.sha256(native).hexdigest(),
            "basis": "authenticated native resolver Game Victory marker; exact final report and current host archive verified"}


def _report_victory(report: bytes, observer_nation: int, nation_names: dict[int, str]):
    """Decode one native ascension message and resolve its nation by DB name."""
    from dominions.formats.trn_messages import read_messages

    try:
        messages = read_messages(report, observer_nation)["messages"]
    except ValueError:
        return None
    rows = [m for m in messages if m.get("type_code") == 9]
    matches = []
    for message in rows:
        # Type 9 is the native ascension record; its text continues with
        # world-wide flavour text after the exact victory sentence.
        match = _ASCENSION.match(message.get("text", ""))
        if match:
            matches.append((message, match))
    if len(matches) != 1:
        return None
    message, match = matches[0]
    target = " ".join(match["nation"].split()).casefold()
    candidates = [
        (nation, name) for nation, name in nation_names.items()
        if " ".join(str(name).split()).casefold() == target
    ]
    if len(candidates) != 1:
        return None
    winner, name = candidates[0]
    return {
        "winner": int(winner),
        "native_name": f'{match["god"]}, great ruler of {name}',
        "result_text": message["text"],
        "message_type": message["type_code"],
        "message_index": message["index"],
    }


def from_review(review, final_report, *, expected_turn, participants,
                observer_nation=None, nation_names=None):
    """Require exact final report, adjacent turns, same game and hashed objects.

    The preferred source is the exact type-9 ascension message in the final
    returned report. Older captures may use the authenticated resolver marker;
    conflicting sources remain unresolved. Malformed/stale archives raise
    ValueError.
    The caller must use the final host's capture and the configured game roster.
    A generic victory message, score lead or stale status dump is insufficient.
    """
    root = Path(review)
    capture = json.loads((root / "battle_setup.json").read_text())
    if capture.get("status") == "unavailable":
        raise ValueError("terminal winner evidence unavailable: " + capture.get("reason", "incomplete battle capture"))
    setup = capture["source_manifest"]
    teacher_root = root / "teacher_evidence"
    _, submitted = verified_object(root, setup, "submitted_orders")
    _, returned = verified_object(root, setup, "returned_player_report")
    final = Path(final_report).read_bytes()
    if final != returned:
        raise ValueError("archive does not contain the exact final player report")
    try:
        before, after = read_header(submitted), read_header(returned)
    except NotA2hFile as exc:
        raise ValueError("unreadable terminal header") from exc
    if not before.known_build or not after.known_build:
        raise ValueError("unverified terminal header layout")
    if before.game_id is None or before.game_id != after.game_id:
        raise ValueError("terminal game identity mismatch")
    if after.turn != expected_turn or before.turn + 1 != after.turn:
        raise ValueError("terminal turn mismatch")
    report_result = None
    if observer_nation is not None and nation_names:
        report_result = _report_victory(returned, observer_nation, nation_names)
    try:
        native = _terminal_message_bytes(root, setup, teacher_root)
    except FileNotFoundError:
        native_result = None
    else:
        native_result = _debug_marker(native)
    if report_result is not None and native_result is not None:
        if report_result["winner"] != native_result["winner"]:
            return None
    if report_result is None:
        if native_result is None:
            return None
        report_result = native_result
    winner = report_result["winner"]
    if winner <= 0 or winner not in participants:
        return None
    return {
        "winner": winner,
        "native_name": report_result["native_name"],
        "game_id": after.game_id,
        "before_turn": before.turn,
        "final_turn": after.turn,
        "native_sha256": report_result.get("native_sha256", hashlib.sha256(returned).hexdigest()),
        "submitted_sha256": hashlib.sha256(submitted).hexdigest(),
        "returned_sha256": hashlib.sha256(returned).hexdigest(),
        "visibility": "teacher_only",
        "basis": report_result.get("basis", "exact native type-9 ascension message in final returned player report; report and current host archive verified"),
    }


def for_game(review_root, final_report, *, expected_turn, game, gamedata_db):
    """Resolve configured roster IDs, then verify only the final outgoing host."""
    import sqlite3

    files = {game.seat_nation, *(nation for nation, _ in game.opponents)}
    with sqlite3.connect(gamedata_db) as db:
        placeholders = ",".join("?" for _ in files)
        columns = {row[1] for row in db.execute("PRAGMA table_info(nations)")}
        if {"name", "file_name_base", "id"}.issubset(columns):
            rows = db.execute(
                "SELECT name, file_name_base, id FROM nations WHERE file_name_base IN ("
                + placeholders + ")", tuple(sorted(files))
            ).fetchall()
        elif {"file_name_base", "id"}.issubset(columns):
            rows = [(name, name, nation) for name, nation in db.execute(
                "SELECT file_name_base, id FROM nations WHERE file_name_base IN ("
                + placeholders + ")", tuple(sorted(files))
            ).fetchall()]
        else:
            raise ValueError("configured terminal roster schema lacks nation identity columns")
    if {file_name for _, file_name, _ in rows} != files or len(rows) != len(files):
        raise ValueError("configured terminal roster is incomplete or ambiguous")
    names = {int(nation): name for name, _, nation in rows}
    return from_review(
        Path(review_root) / f"turn_{expected_turn - 1:03d}",
        final_report,
        expected_turn=expected_turn,
        participants={int(nation) for _, _, nation in rows},
        observer_nation=next(int(nation) for _, file_name, nation in rows if file_name == game.seat_nation),
        nation_names=names,
    )
