"""One current national expansion objective; not combat authorization."""
import math

from dominions.agent import pact_review


def select(obs, store, *, previous=None, hostilities=(), eliminated=(), pact_cancellations=None):
    own = {p['province_id'] for p in obs.provinces if p.get('owner') == obs.nation_id}
    frontier = {n for p in obs.provinces if p['province_id'] in own
                for n in p.get('neighbours', [])} - own
    known = {int(n) for n in obs.gods} | {int(n) for n in obs.nation_scores}
    goals = {}
    for p in obs.provinces:
        nation = p.get('owner')
        if p['province_id'] not in frontier or nation not in known or nation in (0, 4, obs.nation_id) or nation in eliminated:
            continue
        # A pact drops the province out of our goals -- but only while the pact really
        # binds. A war we DECLARED on the partner ends it once its notice period has run
        # (`agent/pact_review.py`); before this the veto had no expiry at all and a
        # partner's ground was off the board for the rest of the game.
        if pact_review.pact_binds(store, obs.nation_id, nation,
                                  cancellations=pact_cancellations, turn=obs.turn):
            continue
        goals.setdefault(nation, []).append(p['province_id'])
    enemies = {int(n) for n in hostilities} - set(eliminated)
    # Avoid opening another front while a known existing conflict is elsewhere.
    eligible = set(goals) & enemies if enemies else set(goals)
    # Keep the war in diplomacy memory even when its current frontier contact
    # has disappeared, but only expose a target to planning when it has an
    # actionable visible goal.  Otherwise the strategy lane can manufacture a
    # conquer:<nation> route with no province it can attack.
    committed_target = previous if previous in enemies else None
    target = previous if previous in eligible else min(eligible, default=None)
    committed_actionable = committed_target is not None and committed_target in eligible
    opportunities = {}
    reader = getattr(store, 'read', None)
    for option in reader('belief_attack_option', turn=obs.turn) if reader else []:
        nation = option.get('owner_est')
        source, destination = option.get('from_province'), option.get('to_province')
        if (option.get('turn') != obs.turn or nation not in eligible or source not in own
                or destination not in goals.get(nation, [])):
            continue
        probability = option.get('p_win')
        capital, loss = option.get('stack_gold'), option.get('exp_loss_gold')
        if any(type(v) not in (int, float) or not math.isfinite(v)
               for v in (probability, capital, loss)):
            continue
        if not .65 <= probability <= 1 or capital <= 0 or loss < 0:
            continue
        # Count a source force once per opponent, not once per neighboring target.
        score = max(0.0, probability * capital - loss)
        key = (nation, source)
        opportunities[key] = max(opportunities.get(key, 0), score)
    support = {n: sum(v for (enemy, _), v in opportunities.items() if enemy == n)
               for n in eligible}
    # Only current player-visible field-battle reports establish this signal.
    # A shared opponent is an opportunity, never evidence of an alliance.
    conflicts = {}
    for message in getattr(obs, 'messages', ()) or ():
        report_turn = message.get('report_turn', (message.get('battle_outcome') or {}).get('report_turn'))
        if report_turn is not None and report_turn != obs.turn:
            continue
        replay = (message.get('battle_summary') or {}).get('replay') or {}
        if replay.get('version') != 4 or replay.get('mode') != 2:
            continue
        a, b = replay.get('attacker_nation'), replay.get('defender_nation')
        if a == b or any(n not in known or n in (0, 4, obs.nation_id) for n in (a, b)):
            continue
        for enemy, opponent in ((a, b), (b, a)):
            if enemy in eligible:
                conflicts.setdefault(enemy, set()).add(opponent)
    best = max(eligible, key=lambda n: (support[n], len(conflicts.get(n, ())), -n), default=None)
    # First commitment uses current feasible force support; other observed wars
    # break ties without creating an invented numerical combat advantage.
    if previous not in eligible and best is not None and support[best] > 0:
        target = best
    switched = (not committed_actionable and best is not None and best != target and support[best] > 0
                and support[best] > 2 * support.get(target, 0))
    if switched:
        target = best
    return {'turn': obs.turn, 'target': target, 'goal_provinces': sorted(goals.get(target, [])),
            'committed_target': committed_target,
            'basis': 'retain committed war memory; expose only actionable frontier goals',
            'priced_force_support': support, 'reselected_for_opportunity': switched,
            'observed_enemy_conflicts': {n: sorted(v) for n, v in conflicts.items()},
            'combat_authorized': False}
