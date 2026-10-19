"""Current order-space queues, separate from returned historical obligations.

Prepared input must come from prepared_recruitment.observe, which authenticates
the current report/order game and turn. This function does not authorize
completion or change carried recruitment points.
"""
from copy import deepcopy


def current_queues(obs, prepared):
    queues=deepcopy((obs.nation_state or {}).get('province_recruit_queues') or {})
    if (prepared.get('turn') != obs.turn or prepared.get('nation') != obs.nation_id
            or not prepared.get('source_sha256')):
        return queues
    owned={p['province_id'] for p in obs.provinces if p.get('owner')==obs.nation_id}
    for pid,row in prepared.get('sites',{}).items():
        pid=int(pid)
        if pid not in owned:
            continue
        commanders,troops=row.get('commander_types'),row.get('troop_types')
        if not isinstance(commanders,(list,tuple)) or not isinstance(troops,(list,tuple)):
            continue
        queues.pop(str(pid),None)
        queues[pid]={'commanders':len(commanders),'troops':len(troops),
                     'basis':'current authenticated prepared order queue',
                     'turn':obs.turn,'source_sha256':prepared['source_sha256']}
    return queues
