"""Player-evidenced recovery objectives, separate from offensive war focus."""
from collections import Counter


def targets(obs, ctx):
    memory = ctx.memory.setdefault('defensive_recoveries', {})
    provinces = {p['province_id']: p for p in obs.provinces}
    reports = []
    status = getattr(obs, 'message_status', {}) or {}
    if status.get('decoded') and status.get('turn') == obs.turn:
        for message in obs.messages:
            summary = message.get('battle_summary') or {}
            replay = summary.get('replay') or {}
            outcome = message.get('battle_outcome') or {}
            if summary.get('decoded') and outcome.get('report_turn') == obs.turn:
                reports.append((replay, outcome, message.get('index')))
    counts = Counter(r.get('province_id') for r, _, _ in reports)
    for replay, outcome, index in reports:
        pid = replay.get('province_id')
        owner = provinces.get(pid, {}).get('owner')
        if (counts[pid] == 1 and replay.get('defender_nation') == obs.nation_id
                and outcome.get('winner_side') == 'attacker'
                and owner not in (None, 0, obs.nation_id)
                and replay.get('attacker_nation') == owner):
            memory[str(pid)] = dict(province=pid, loss_turn=obs.turn, attacker=owner,
                                    message_index=index, basis='unique current player battle report confirms territorial loss')
    for key in list(memory):
        if provinces.get(int(key), {}).get('owner') == obs.nation_id:
            del memory[key]
    result = {int(k): dict(v) for k, v in memory.items()
              if provinces.get(int(k), {}).get('owner') not in (None, 0, obs.nation_id)}
    capital = (obs.nation_state or {}).get('capital_id')
    if capital in provinces and provinces[capital].get('owner') not in (None, 0, obs.nation_id):
        result[capital] = dict(province=capital, basis='known own capital under enemy surface control')
    ctx.features['defensive_recovery_targets'] = result
    return result
