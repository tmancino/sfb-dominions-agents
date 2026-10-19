"""Current adjacent army evidence, separate from fort garrison hypotheses."""
from dominions.agent.beliefs.scout_army import estimate


def sightings(obs, pid, unit_names):
    target = next(p for p in obs.provinces if p['province_id'] == pid)
    adjacent = set(target.get('neighbours') or [])
    result = []
    for source in obs.provinces:
        if source['province_id'] not in adjacent or source.get('owner') in (None, 0, obs.nation_id):
            continue
        army = estimate(source, obs.turn, unit_names, {})
        if army is None or army['army_scope'] != 'province_army':
            continue
        result.append(dict(turn=obs.turn, source_province=source['province_id'],
                           nation=source['owner'], target_province=pid, army=army,
                           attack_probability=None, movement_verified=False,
                           basis='current adjacent enemy sighting; not confirmed attack intent',
                           limitations=['composition proportions are hypothetical',
                                        'commanders and available movement unresolved',
                                        'PD overlap unknown; not all observed units can march']))
    return sorted(result, key=lambda r: r['source_province'])
