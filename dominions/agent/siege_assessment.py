"""Current-player-view siege scenarios; field-GNN transfer is experimental.

Bootstrap rosters and wall conversion are hypotheses, never decoded intelligence.
Generated fort defenders are NOT province defence or recruitable standing troops.
"""
import json
import math
import sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path

from dominions.agent.battle_environment import snapshot
from dominions.agent.beliefs.scout_army import estimate as scout_estimate
from dominions.agent.mindless import mindless
from dominions.agent.siege_relief import sightings
from dominions.agent.siege_strength import requirements, unit_work
from omegaconf import OmegaConf

CONFIG = Path(__file__).resolve().parents[1] / 'configs/siege_policy.yaml'


@lru_cache(maxsize=1)
def settings():
    return OmegaConf.to_container(OmegaConf.load(CONFIG), resolve=True)


@lru_cache(maxsize=8)
def rules(database):
    with sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        return {int(r['id']): dict(r) for r in db.execute('SELECT * FROM BaseU')}


def force_work(army, database, *, defending=False):
    """Public base work; unknown profiles stay unknown, special bonuses omitted."""
    if not database:
        return None
    profiles = rules(str(database))
    total = 0
    for unit in army:
        row = profiles.get(unit['type_id'], {})
        try:
            strength = float(row['str'])
        except (KeyError, TypeError, ValueError):
            return None
        def flag(name):
            return str(row.get(name) or '0') not in ('0', '')
        # BaseU's `mind` column is empty for all 4,091 rows, so `flag('mind')` was False for
        # every unit in the game and the manual's "Mindless units are only worth 1/8th"
        # repair rule could never fire. Mindlessness is read from the morale instead
        # (`agent/mindless.py`).
        total += unit_work(strength, defending=defending, flying=flag('flying'),
                           mindless=mindless(row), animal=flag('animal'),
                           monkey=flag('monkey'), undisciplined=flag('undisciplined'))
    return total


def scenarios(obs, pid, names, config):
    province = next(p for p in obs.provinces if p['province_id'] == pid)
    standing = Counter({int(k): v for k, v in config['unknown_standing'].items()})
    commanders = Counter({int(k): v for k, v in config['unknown_commanders'].items()})
    scout = scout_estimate(province, obs.turn, names, {})
    # Province-wide scout reports can include troops outside the fort. Using the
    # report as a garrison scenario is intentionally conservative, not exact.
    if scout and scout['army_scope'] == 'province_army':
        standing = Counter(scout['type_counts'])
    seen = [u for u in obs.units if u.get('province') == pid
            and u.get('nation') not in (None, 0, obs.nation_id)
            and 0 < u.get('current_hp', 0) < 2000 and not u.get('is_mount')]
    standing |= Counter(u['type_id'] for u in seen if not u.get('is_commander'))
    commanders |= Counter(u['type_id'] for u in seen if u.get('is_commander'))
    guards = Counter({int(k): v for k, v in config['unknown_fort_defenders'].items()})
    officers = Counter({int(k): v for k, v in config['unknown_fort_commanders'].items()})
    result = []
    for multiplier in (1, config['stress_multiplier']):
        counts = [Counter({t: math.ceil(n * multiplier) for t, n in group.items()})
                  for group in (standing, commanders, guards, officers)]
        s, c, g, o = counts
        combined = s + c + g + o
        result.append(dict(turn=obs.turn, province=pid, lines=json.dumps(dict(combined)),
                           battle_environment=snapshot(obs, pid),
                           est_total=sum(combined.values()), standing_type_counts=dict(s),
                           standing_commander_counts=dict(c),
                           generated_fort_type_counts=dict(g), generated_fort_commander_counts=dict(o),
                           pd_type_counts={}, pd_commander_counts={}, multiplier=multiplier,
                           scout_report=scout,
                           basis='bootstrap fort scenario; generated guards encoded as combatants, not PD',
                           assumptions=['unseen standing garrison and fort roster use configurable proxies',
                                        'province-wide sightings may overlap outside-fort forces',
                                        'field-GNN transfer omits gate, wall cover and fort geometry; uncalibrated']))
    return result


def assess(obs, ctx, pid, army, policy, *, breached, target_value=0):
    config = settings()
    model = getattr(ctx.features.get('beliefs'), '_attack_odds_model', None)
    hypotheses = scenarios(obs, pid, getattr(model, 'unit_names', {}), config)
    forecasts = []
    value = target_value
    for hypothesis in hypotheses:
        result = model.gnn_estimate(army, obs.turn, hypothesis) if callable(getattr(model, 'gnn_estimate', None)) else None
        valid = (result is not None and len(result) == 4
                 and all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in result)
                 and result[0] <= 1)
        option = None
        if valid:
            p, lt, lg, sg = result
            option = dict(p_win=p, exp_loss_troops=lt, exp_loss_gold=lg, stack_gold=sg,
                          stack_n=sum(not u.get('is_commander') and not u.get('is_mount') for u in army))
        reasons = []
        if not valid:
            reasons.append('missing or invalid combat forecast')
        elif policy is None:
            reasons.append('missing assault policy')
        else:
            if option['p_win'] < max(policy.threshold, config['minimum_assault_score']):
                reasons.append('assault probability below threshold')
            preservation = policy.preservation_refusal(option, target_value=value)
            if preservation:
                reasons.append(str(preservation))
            if option['p_win'] * value <= option['exp_loss_gold']:
                reasons.append('nonpositive assault value')
        accepted = not reasons
        forecasts.append(dict(hypothesis=hypothesis, forecast=option, accepted=accepted,
                              rejection_reasons=reasons))
    work = force_work(army, ctx.features.get('gamedata_db'))
    # Reported breach overrides every wall hypothesis; unbreached ETA is an
    # explicit conditional estimate, never an observed damage value.
    siege = []
    for hypothesis in hypotheses:
        defenders = [dict(type_id=int(t)) for t, n in json.loads(hypothesis['lines']).items() for _ in range(n)]
        repair = force_work(defenders, ctx.features.get('gamedata_db'), defending=True)
        wall = 0 if breached else config['unknown_remaining_wall'] * config['manual_work_per_displayed_wall']
        siege.append(requirements(work, repair, wall, desired_turns=config['desired_siege_turns']))
    return dict(turn=obs.turn, province=pid, force_work=work, siege_scenarios=siege,
                relief_sightings=sightings(obs, pid, getattr(model, 'unit_names', {})),
                policy_config=dict(config),
                forecasts=forecasts, storm_approved=breached and all(f['accepted'] for f in forecasts),
                calibration='experimental field-model transfer; not calibrated fort win probabilities',
                work_basis='public base strength; bonuses and current modifiers omitted; wall scale hypothetical')


def invasion(obs, ctx, target, commanders, deployment_plan, policy, *, target_value):
    """Assess a known hostile fort using the exact priced force when available."""
    province = next((p for p in obs.provinces if p['province_id'] == target), {})
    if province.get('has_fort') is not True or province.get('owner') in (None, 0, obs.nation_id):
        return None
    own = [u for u in obs.units if u.get('nation') == obs.nation_id
           and 0 < u.get('current_hp', 0) < 2000]
    ids = set((deployment_plan or {}).get('priced_unit_ids') or [])
    if not ids:
        led = ctx.features.get('led_squads') or {}
        sources = {u['instance_id']:u.get('province') for u in own if u.get('is_commander')}
        squads = {(sources.get(i), s) for i in commanders for s in led.get(i, led.get(str(i), []))}
        ids = set(commanders) | {u['instance_id'] for u in own if not u.get('is_commander')
                                 and (u.get('province'), u.get('squad_id')) in squads}
    from dominions.agent.force_members import with_ridden_mounts

    army = with_ridden_mounts([u for u in own if u['instance_id'] in ids], own)
    assessment = assess(obs, ctx, target, army, policy, breached=False, target_value=target_value)
    return dict(assessment=assessment, unit_ids=sorted(u['instance_id'] for u in army),
                commanders=list(commanders),
                scope='pre-invasion conditional siege estimate; field victory does not capture fort; no breach assumed')


def field_values(obs, values):
    """Remove explicitly itemized fort ownership credit from field invasions."""
    result = dict(values)
    for province in obs.provinces:
        pid = province['province_id']
        if (province.get('has_fort') is not True or province.get('owner') in (None,0,obs.nation_id)
                or pid not in values):
            continue
        row = values[pid]
        components = row.get('components') or {}
        if isinstance(components, str):
            components = json.loads(components)
        credit = components.get('fort_capture_value_gold')
        if type(credit) not in (int,float) or not math.isfinite(credit) or credit < 0:
            continue  # Older rows have no exact decomposition; do not invent one.
        from dominions.agent.fort_conquest_value import incremental_over_existing_fort

        planned = incremental_over_existing_fort(
            province, nation_id=obs.nation_id, status='planned', horizon=None,
            existing_credit=credit,
            capital_verified=(province.get('province_id') ==
                              (getattr(obs, 'nation_state', None) or {}).get('capital_id')))
        result[pid] = dict(
            row,
            value_gold=max(0., row['value_gold'] - credit + planned['value_gold']),
            deferred_fort_capture_value_gold=credit,
            fort_conquest_value=planned,
        )
    return result
