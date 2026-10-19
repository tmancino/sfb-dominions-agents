"""Observe current prepared queues, without treating old requests as new orders."""

import hashlib
from pathlib import Path

from dominions.formats import decode_2h as d
from dominions.formats.province_orders import UnsupportedProvince
from dominions.formats.recruitment_progress import read


def observe(obs, env):
    result = {"turn": obs.turn, "nation": obs.nation_id, "sites": {}}
    if getattr(env, "nation_id", None) != obs.nation_id:
        return result
    try:
        path = Path(env.game_dir) / f"{env.nation_file}.2h"
        data = path.read_bytes()
        header = d.read_header(data)
        report = d.read_header((Path(env.game_dir) / f"{env.nation_file}.trn").read_bytes())
        if (
            not header.known_build
            or not report.known_build
            or header.turn != obs.turn
            or report.turn != obs.turn
            or header.game_id != report.game_id
        ):
            return result
    except (OSError, ValueError, AttributeError, d.NotA2hFile):
        return result
    result["source_sha256"] = hashlib.sha256(data).hexdigest()
    for province in obs.provinces:
        if province.get("owner") != obs.nation_id or province.get("untagged"):
            continue
        pid = province["province_id"]
        try:
            result["sites"][pid] = read(data, pid)
            # Quote a same-type continuation on bytes only; never mutate orders.
            # Reuse the native treasury verifier's narrow identity/build gate.
            from dominions.formats.pending_recruit_credit import verified_credit
            from dominions.formats.province_orders import write_recruit

            trn = (Path(env.game_dir) / f"{env.nation_file}.trn").read_bytes()
            prior = read(trn, pid)
            if (not result["sites"][pid]["commander_types"]
                    and prior['carried_commander_points'] == 1 and prior['commander_types']):
                uid = prior['commander_types'][0]
                candidate = write_recruit(data, pid, uid, db_path=Path(env.gamedata_db),
                                          nation_id=obs.nation_id)
                amount = verified_credit(candidate, trn, pid, obs.nation_id)
                if amount > 0:
                    result["sites"][pid]['prepaid_commander'] = {
                        'unit_id': uid, 'gold_credit': amount,
                        'basis': 'same first commander, current native carry and matching queue price'}
        except (ValueError, OSError, AttributeError, UnsupportedProvince):
            continue
    return result
