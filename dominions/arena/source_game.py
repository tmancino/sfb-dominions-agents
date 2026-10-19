"""Enter a preserved human-seat source without redesigning its pretender."""

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

from dominions.agent.lobby import identify_seat
from dominions.formats.make_human_seat import nation_record


@dataclass(frozen=True)
class SourceSeat:
    seat: object
    game_dir: Path
    source_hashes: dict


def enter(source, *, nation_file, destination, gamedata_db):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents:
        raise ValueError("source game must remain outside the output tree")
    seat = identify_seat(nation_file, gamedata_db)
    master = (source / "ftherlnd").read_bytes()
    offset = nation_record(master, seat.nation_id)
    if master[offset + 22] != 1:
        raise ValueError("source seat must already be human controlled")
    required = ["ftherlnd", f"{nation_file}.trn"]
    hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in required}
    # Native 6.37 failed to locate ftherlnd for a 37-character save name;
    # the identical input hosted under a short name. Keep external provenance
    # intact while constraining only the private engine-facing directory.
    name = source.name
    if len(name) > 24 or not all(c.isascii() and (c.isalnum() or c in "_-") for c in name):
        name = "resume_" + hashlib.sha256(str(source).encode()).hexdigest()[:12]
    target = destination / name
    shutil.copytree(source, target)
    from dominions.formats.birth_2h import first_orders_file

    orders = target / f"{nation_file}.2h"
    if not orders.exists():
        orders.write_bytes(
            first_orders_file(
                target / f"{nation_file}.trn", gamedata_db, seat.nation_id, seat.nation_name
            )
        )
    return SourceSeat(seat, target, hashes)
