"""Conservative first-caster return for a lab unlocking an existing local offer.

Uses current inferred offers, not invented recruitment menus. Values remain
hypotheses; only positive first-caster return can request the infrastructure.
"""
import sqlite3
from pathlib import Path

from dominions.agent.mage_recruit_value import assess
from dominions.agent.recruit_upkeep import quote
from dominions.formats.province_orders import BUILDING_GOLD


def jobs(obs, ctx, roster, *, horizon, research_gold):
    db = ctx.features.get('gamedata_db')
    if not db:
        return []
    from dominions.agent.infrastructure_readiness import assess as assess_readiness
    ctx.features["infrastructure_readiness"] = assess_readiness(obs, ctx)
    offers = ctx.features.get('province_commanders') or {}
    candidates = []
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as con:
        con.row_factory = sqlite3.Row
        for province in obs.provinces:
            pid = province['province_id']
            if (province.get('owner') != obs.nation_id or province.get('has_lab') is True
                    or province.get('under_siege') or province.get('recruitment_blocked')):
                continue
            for uid, gold in offers.get(pid, offers.get(str(pid), [])):
                row = con.execute('SELECT * FROM BaseU WHERE id=?', (uid,)).fetchone()
                if row is None:
                    continue
                record = dict(row)
                if 'holy' not in record:
                    continue
                if str(record.get('holy') or '') == '1' and not (
                        province.get('has_temple') is True and province.get('temple_observation_turn') == obs.turn):
                    continue
                value = assess(record, roster, research_gold=research_gold, horizon=horizon)
                if not any(d > 0 and p > 0 for dist in value['path_distributions'].values() for d, p in dist.items()):
                    continue
                upkeep = quote(db, uid, gold)
                if upkeep is None:
                    continue
                net = value['gross_value'] - gold - upkeep['gold_per_turn'] * horizon - BUILDING_GOLD['lab']
                from dominions.agent.local_mage_search_value import forecast

                search = forecast(obs, ctx, record, roster, pid, horizon=horizon,
                                  research_gold=research_gold,
                                  research_points=value['research_points_per_turn'])
                if search is not None:
                    # New mage cannot research while lab/recruitment completes.
                    net -= min(horizon, search['acquisition_delay']) * value['research_points_per_turn'] * research_gold
                    # Concrete search mission and generic access overlap.
                    net += max(0, search['net_search_value'] - value['path_value'])
                if net > 0:
                    candidates.append({'province': pid, 'blocked_by_siege': False,
                        'unlock_unit': uid, 'unlock_value': net, 'search_plan': search, 'turn': obs.turn, 'research_gold': research_gold,
                        'basis': 'first local caster expected research/path value less mage, upkeep and lab; before builder opportunity cost'})
    # A lab serves every local offer. Keep its best justification once per
    # province; downstream assignment enforces builder and funding constraints.
    by_province = {}
    for candidate in sorted(candidates, key=lambda j: (-j['unlock_value'], j['province'], j['unlock_unit'])):
        by_province.setdefault(candidate['province'], candidate)
    return list(by_province.values())
