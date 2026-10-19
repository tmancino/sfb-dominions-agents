"""Provisional lightly-defended province hypothesis from player observations.

Bootstrap assumptions are configurable, not learned AI statistics. PD levels
remain separate from the explicitly assumed combatant roster.
"""
import json
import math
from collections import Counter

from dominions.agent.battle_environment import snapshot
from dominions.agent.beliefs.province_defense import estimate


def current_battle_pd(obs, target, owner):
    """Return one native player-visible PD battle report for this turn.

    The report's ``total`` values describe the force before combat; survivors
    are retained separately.  A report is usable only when it names the
    province's current owner and there is exactly one matching battle, so a
    retreat, regenerated garrison, or ownership change is never treated as a
    persistent count by absence of a newer report.
    """
    reports = []
    for message in getattr(obs, 'messages', []):
        summary = message.get('battle_summary') or {}
        outcome = message.get('battle_outcome') or {}
        replay = summary.get('replay') or {}
        if not (summary.get('decoded') and replay.get('province_id') == target
                and replay.get('defender_nation') == owner
                and outcome.get('report_turn') == obs.turn):
            continue
        rows = summary.get('counts_by_type', {}).get('province_defence')
        aggregate = summary.get('counts', {}).get('province_defence')
        if not isinstance(rows, dict) or not isinstance(aggregate, dict):
            continue
        parsed, commander_counts, commander_rows = {}, {}, {}
        valid = True
        for type_id, roles in rows.items():
            if not isinstance(roles, dict) or not str(type_id).isdigit():
                valid = False
                break
            soldiers = roles.get('soldiers')
            commanders = roles.get('commanders')
            if not isinstance(soldiers, dict) or not isinstance(commanders, dict):
                valid = False
                break
            values = {}
            for role, data in (('soldiers', soldiers), ('commanders', commanders)):
                if any(key not in data or type(data[key]) is not int for key in ('total', 'survived', 'killed')):
                    valid = False
                    break
                total, survived, killed = data['total'], data['survived'], data['killed']
                if min(total, survived, killed) < 0 or survived + killed != total:
                    valid = False
                    break
                values[role] = {'total': total, 'survived': survived, 'killed': killed}
            if not valid:
                break
            total = values['soldiers']['total']
            survived = values['soldiers']['survived']
            if total:
                parsed[int(type_id)] = {
                    'total': total, 'survived': survived,
                    'killed': total - survived,
                }
            if values['commanders']['total']:
                commander_counts[int(type_id)] = values['commanders']['total']
                commander_rows[int(type_id)] = values['commanders']
        if not valid:
            continue
        try:
            for role, source in (('soldiers', parsed), ('commanders', commander_rows)):
                observed_total = sum(row['total'] for row in source.values())
                observed_survived = sum(row['survived'] for row in source.values())
                expected = aggregate[role]
                if (not isinstance(expected, dict)
                        or any(type(expected.get(k)) is not int for k in ('total', 'survived', 'killed'))
                        or observed_total != expected['total']
                        or observed_survived != expected['survived']
                        or expected['survived'] + expected['killed'] != expected['total']):
                    valid = False
                    break
        except (KeyError, TypeError):
            valid = False
        if valid and parsed:
            reports.append((message.get('index'), parsed, commander_counts))
    if len(reports) != 1:
        return None
    index, rows, commander_counts = reports[0]
    return {
        'type_counts': {type_id: row['total'] for type_id, row in rows.items()},
        'rows': rows,
        'commander_counts': commander_counts,
        'message_indices': [] if index is None else [index],
        'turn': obs.turn,
        'province': target,
        'owner': owner,
        'basis': 'native player-visible battle_summary province_defence totals',
        'scope': 'single current-turn battle; not a persistent post-battle garrison',
    }


def remembered_battle_pd(obs, target, owner, store, *, max_age=None):
    """Read the latest typed PD battle sighting for the same visible owner.

    This is explicitly stale evidence: it survives ordinary fog, while an
    owner change or an inconsistent current battle report invalidates it.  A
    caller may provide ``max_age`` for an experiment, but the default policy
    retains this relatively persistent fixed feature and exposes its age.
    """
    if store is None or not hasattr(store, 'sightings'):
        return None
    rows = store.sightings(kind='province_battle_pd', province=target, nation=owner)
    rows = [row for row in rows if row.get('turn', obs.turn) <= obs.turn]
    if not rows:
        return None
    row = max(rows, key=lambda value: value['turn'])
    age = obs.turn - row['turn']
    if age < 0 or (max_age is not None and age > max_age):
        return None
    # A later A->B->A sequence must not resurrect A's old PD report merely
    # because the visible owner has returned to the same nation. Any observed
    # intervening owner change invalidates the combat-era composition.
    for owner_row in store.sightings(
            kind='owner', province=target, since=row['turn'] + 1, until=obs.turn):
        if owner_row.get('payload', {}).get('owner') != owner:
            return None
    payload = dict(row['payload'])
    payload['type_counts'] = {int(type_id): int(count)
                              for type_id, count in payload.get('type_counts', {}).items()}
    payload['commander_counts'] = {int(type_id): int(count)
                                   for type_id, count in payload.get('commander_counts', {}).items()}
    payload.update(
        turn=row['turn'], age_turns=age, province=target, owner=owner,
        stale=age > 0,
        uncertainty=(
            'battle PD may have changed after combat; current composition unverified'
            if age else 'current battle report'),
    )
    return payload


def has_current_battle_report(obs, target):
    """Whether a current native battle report conflicts with stale PD memory."""
    for message in getattr(obs, 'messages', []):
        summary = message.get('battle_summary') or {}
        replay = summary.get('replay') or {}
        outcome = message.get('battle_outcome') or {}
        if (summary.get('decoded') and replay.get('province_id') == target
                and outcome.get('report_turn') == obs.turn):
            return True
    return False


def current_battle_survivors(obs, target, owner):
    """Current, unambiguous winning army survivors; excludes province defense."""
    battle_reports = []
    for message in getattr(obs, 'messages', []):
        summary = message.get('battle_summary') or {}
        outcome = message.get('battle_outcome') or {}
        replay = summary.get('replay') or {}
        if (summary.get('decoded') and replay.get('province_id') == target
                and outcome.get('report_turn') == obs.turn):
            battle_reports.append((summary, outcome, replay))
    # Multi-battle provinces can change hands repeatedly; do not infer order.
    battle_counts = Counter()
    commander_counts = Counter()
    if len(battle_reports) == 1:
        summary, outcome, replay = battle_reports[0]
        side = outcome.get('winner_side')
        if side in ('attacker', 'defender') and replay.get(f'{side}_nation') == owner:
            for tid, roles in summary.get('counts_by_type', {}).get(side, {}).items():
                commander_counts[int(tid)] = int(roles.get('commanders', {}).get('survived', 0))
                battle_counts[int(tid)] = sum(int(roles.get(role, {}).get('survived', 0))
                                             for role in ('soldiers', 'commanders'))
    return battle_counts, commander_counts


def build(obs, target, *, default_pd=10, infantry_per_pd=2, archers_per_pd=.5,
          unit_names=None, pd_memory=None):
    province = next((p for p in obs.provinces if p['province_id'] == target), None)
    if province is None or province.get('owner') in (None, 0, obs.nation_id):
        return None
    pd = estimate(province.get('defense_description'),
                  observed_turn=province.get('defense_report_turn'), current_turn=obs.turn)
    level = pd['expected'] if pd['expected'] is not None else default_pd
    if not math.isfinite(level) or level < 0:
        raise ValueError('nonnegative finite PD assumption required')
    report = obs.garrisons.get(target, obs.garrisons.get(str(target), {})) or {}
    provenance = getattr(obs, 'garrison_provenance', {}) or {}
    evidence = provenance.get(target, provenance.get(str(target), {}))
    attributed = (evidence.get('report_owner') == province['owner']
                  and evidence.get('report_turn') == obs.turn)
    standing = Counter({int(t): int(n) for t, n in report.items()}) if attributed else Counter()
    seen = {}
    for unit in getattr(obs, 'units', []):
        if (unit.get('province') == target and unit.get('nation') == province['owner']
                and unit.get('current_hp', 0) > 0):
            seen[unit['instance_id']] = unit['type_id']
    battle_counts, commander_counts = current_battle_survivors(obs, target, province["owner"])
    battle_pd = current_battle_pd(obs, target, province['owner'])
    if battle_pd is None and not has_current_battle_report(obs, target):
        battle_pd = remembered_battle_pd(obs, target, province['owner'], pd_memory)
    standing |= battle_counts
    individual_counts = Counter(seen.values())
    aggregate_counts = Counter()
    for sighting in getattr(obs, 'sightings', []):
        if (sighting.get('province') == target and sighting.get('nation') == province['owner']
                and sighting.get('count', 0) > 0):
            aggregate_counts[int(sighting['type_id'])] += int(sighting['count'])
    standing |= aggregate_counts
    # Reports and individual sightings can describe the same soldiers.
    standing |= individual_counts
    from dominions.agent.beliefs.scout_army import estimate as scout_estimate

    scout = scout_estimate(province, obs.turn, unit_names, report)
    if scout is not None:
        # Keep the scenario at least as large as the observed army; overlap is
        # unresolved, so merge by maximum rather than add duplicate reports.
        standing |= Counter(scout['type_counts'])
    commander_counts |= Counter(u['type_id'] for u in getattr(obs, 'units', [])
                                if u.get('province') == target and u.get('nation') == province['owner']
                                and u.get('current_hp', 0) > 0 and u.get('is_commander'))
    if any(t <= 0 or n < 0 for t, n in standing.items()):
        raise ValueError('invalid observed garrison composition')
    if battle_pd is None:
        pd_counts = {28: math.ceil(level * infantry_per_pd), 17: math.ceil(level * archers_per_pd)}
        pd_counts = {t: n for t, n in pd_counts.items() if n}
        pd_basis = 'provisional PD proxy'
        pd_commander_counts = {35: 1}
    else:
        # Use native totals as the observed composition for this turn.  Do not
        # subtract casualties into a future garrison.  Remembered reports are
        # carried only through the explicit stale-memory path, which records
        # age and invalidates ownership changes.
        pd_counts = dict(battle_pd['type_counts'])
        pd_basis = battle_pd['basis'] if not battle_pd.get('stale') else 'stale native PD battle evidence'
        pd_commander_counts = dict(battle_pd['commander_counts'])
    combined = standing + Counter(pd_counts)
    # Explicit local officer hypothesis, separate from PD troop counts.
    if battle_pd is None:
        combined[35] += 1
    else:
        combined.update(pd_commander_counts)
    return dict(turn=obs.turn, province=target, lines=json.dumps(dict(combined)),
                battle_environment=snapshot(obs, target),
                est_total=sum(combined.values()), pd_level_assumption=level,
                pd_type_counts=pd_counts, pd_commander_counts=dict(pd_commander_counts), standing_type_counts=dict(standing),
                standing_commander_counts={t:n for t,n in commander_counts.items() if n},
                basis='experimental national province hypothesis',
                assumptions=[
                    (('PD text midpoint' if pd['expected'] is not None else f'bootstrap PD level {default_pd}; not learned')
                     if battle_pd is None else 'native battle PD roster overrides level-based proxy'),
                    ('generic light infantry/archer PD proxy; national and local roster variation unmodeled'
                     if battle_pd is None else 'observed PD types and roles; subsequent changes remain uncertain'),
                    'unreported standing troops assumed absent in this scenario, not known absent',
                    'aggregate and individual sightings merged by per-type maximum to avoid double counting'],
                scout_army_hypothesis=scout, pd_report=pd, pd_observation=battle_pd,
                pd_observation_basis=pd_basis, recent_battle_survivors=dict(battle_counts),
                unattributed_garrison_report=report if report and not attributed else {},
                garrison_attribution='current owner and turn verified' if attributed else 'owner or report age unverified')
