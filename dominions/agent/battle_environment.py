"""Current player-view target conditions for conditional combat forecasts."""
from copy import deepcopy


def snapshot(obs, target):
    province = next((p for p in obs.provinces if p['province_id'] == target), {})
    return dict(turn=obs.turn, province=target, terrain=province.get('terrain'),
                scales=deepcopy(province.get('scales')))


def attach(belief, obs, target):
    """Keep stored intelligence unchanged; replace any old environment stamp."""
    return {**belief, 'battle_environment': snapshot(obs, target)}
