"""Player-visible force exposure, without inventing combat probabilities."""
from collections import defaultdict

from dominions.agent.beliefs.national_hypothesis import current_battle_survivors


def visible_exposure(obs):
    provinces = {p['province_id']: p for p in obs.provinces}
    own = {pid for pid,p in provinces.items() if p.get('owner') == obs.nation_id}
    defenders = defaultdict(lambda: defaultdict(int))
    for unit in getattr(obs, "units", ()):
        if (unit.get("nation") == obs.nation_id and unit.get("province") in own
                and 0 < unit.get("current_hp", 0) < 2000):
            defenders[unit["province"]][unit["type_id"]] += 1
    forces = defaultdict(lambda: defaultdict(int))
    for row in obs.sightings:
        pid, nation, count = row['province'], row['nation'], row['count']
        if pid not in provinces or nation == obs.nation_id or count <= 0:
            continue
        forces[(pid, nation)][row['type_id']] += count
    battle_evidence = {}
    for pid, province in provinces.items():
        owner = province.get('owner')
        if owner in (None, 0, obs.nation_id):
            continue
        survivors, _ = current_battle_survivors(obs, pid, owner)
        if not survivors:
            continue
        key = (pid, owner)
        battle_evidence[key] = dict(survivors)
        # A commander sighting and its battle report are overlapping evidence.
        for tid, count in survivors.items():
            forces[key][tid] = max(forces[key][tid], count)
    reports = {}
    for pid, report in (getattr(obs, "garrisons", {}) or {}).items():
        pid = int(pid)
        if pid not in provinces or pid in own or provinces[pid].get("owner", 0) != 0:
            continue
        clean = {int(t): int(n) for t, n in report.items() if int(n) > 0}
        if clean:
            key = (pid, provinces[pid].get("owner", 0))
            reports[key] = clean
            forces[key]  # include reports without exact visible unit records
    # Current national scout totals are useful even without exact unit records.
    # Keep their approximate count separate from sightings and never invent a
    # type mixture or add separately mentioned elephants to the reported total.
    from dominions.agent.beliefs.scout_army import estimate

    scout_reports = {}
    for pid, province in provinces.items():
        owner = province.get('owner')
        if owner in (None, 0, obs.nation_id):
            continue
        report = estimate(province, obs.turn, {}, {})
        if report is None or report['army_scope'] != 'province_army':
            continue
        key = (pid, owner)
        scout_reports[key] = {k: report[k] for k in
                             ('reported_total', 'text', 'turn', 'army_scope', 'pd_overlap_unknown')}
        forces[key]
    rows = []
    for (source, nation), composition in sorted(forces.items()):
        for target in sorted(own):
            if source != target and source not in provinces[target].get('neighbours', []):
                continue
            rows.append(dict(source_province=source, province=target, nation=nation,
                             scout_army_report=scout_reports.get((source, nation)),
                             observed_units=sum(composition.values()), composition=dict(composition),
                             recent_battle_survivors=battle_evidence.get((source, nation), {}),
                             defending_units=sum(defenders[target].values()),
                             defending_composition=dict(defenders[target]),
                             province_defense=provinces[target].get("defense"),
                             has_fort=provinces[target].get("has_fort"),
                             garrison_report=reports.get((source, nation), {}),
                             reported_units=sum(reports.get((source, nation), {}).values()),
                             count_basis="sightings and current winning army survivors merged by type maximum; independent reports separate",
                             report_scope="up to two troop groups by display name; commanders and other groups omitted",
                             report_age_turns=None,
                             relation='present' if source == target else 'adjacent',
                             observation_turn=obs.turn, basis='player-visible sightings, current battle survivors, independent garrisons and separate current national scout totals',
                             attack_probability=None,
                             uncertainty='intent, unseen forces and movement capability unassessed'))
    return rows
