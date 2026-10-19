"""Lab investment from observed stranded researchers, compared with returning home.

Utilities are research-only estimates. They do not assume new recruitment,
forging income, construction completion, or ownership of unseen provinces.
"""
import json

from dominions.agent.tactics.mage_search import return_to_lab
from dominions.formats.province_orders import BUILDING_GOLD


def proposals(obs, mages, *, research_gold, horizon, orderable=None, committed=(), threats=()):
    provinces = {p['province_id']: p for p in obs.provinces}
    if not provinces:
        return []
    groups = {}
    for mage in mages:
        pid = mage['province']
        province = provinces.get(pid, {})
        paths = json.loads(mage.get('paths') or '{}')
        if (province.get('owner') != obs.nation_id or province.get('has_lab') is not False
                or pid in threats or mage['instance_id'] in committed
                or (orderable is not None and mage['instance_id'] not in orderable)
                or not any(level > 0 for path, level in paths.items() if path != 'H')):
            continue
        points = max(1, 5 + 2 * sum(level for path, level in paths.items() if path != 'H')
                     + (mage.get('research_bonus') or 0))
        groups.setdefault(pid, []).append((mage['instance_id'], points))
    result = []
    for pid, researchers in groups.items():
        route = return_to_lab(obs.provinces, obs.nation_id, pid, threats=threats)
        travel = len(route) - 1 if route else horizon
        # New lab enables research next turn; returning enables it after travel.
        gained_turns = max(0, min(horizon, travel) - 1)
        points = sum(points for _, points in researchers) * gained_turns
        value = points * research_gold - BUILDING_GOLD['lab']
        if value > 0:
            result.append(dict(province=pid, commander=min(researchers, key=lambda r:(r[1], r[0]))[0],
                               value=value, gold=BUILDING_GOLD['lab'], research_gain=points,
                               return_turns=travel if route else None, horizon=horizon,
                               basis='estimated research gained versus returning to an observed lab; construction takes one turn'))
    return sorted(result, key=lambda row: (-row['value'], row['province']))
