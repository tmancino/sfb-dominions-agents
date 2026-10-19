"""Per-instance battlefield employment scores; no type IDs or combat odds.

Genomes express heuristic preferences, not learned effectiveness. Public base
stats plus observed health are incomplete effective stats: equipment, afflictions,
blesses and spell interactions still belong in full combat evaluation.
"""
import math

FEATURES = ('bias', 'hp', 'health', 'wounds', 'protection', 'armor_resources',
            'attack', 'defence', 'strength', 'precision', 'speed', 'encumbrance',
            'morale', 'flying', 'mounted', 'ranged', 'ammo', 'size',
            'enemy_archers', 'enemy_cavalry')


def validate(weights):
    for name, terms in weights.items():
        if not terms or not isinstance(name, str):
            raise ValueError('employment profiles require names and weights')
        for feature, value in terms.items():
            if feature not in FEATURES or type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 50:
                raise ValueError('employment weights must name known features and be finite within [-50,50]')


def features(unit, facts, enemy):
    def bounded(name, scale=1):
        value = facts.get(name, 0)
        return max(-4., min(4., float(value) / scale)) if isinstance(value, (int, float)) and math.isfinite(value) else 0.

    hp = max(float(facts.get('hp', 1)), 1.)
    current = unit.get('current_hp', hp)
    health = max(0., min(1., current / hp)) if isinstance(current, (int, float)) and math.isfinite(current) else 1.
    return dict(bias=1., hp=bounded('hp', 20), health=health, wounds=1-health,
                protection=bounded('prot', 20), armor_resources=bounded('armor_cost', 30),
                attack=bounded('att', 15), defence=bounded('def', 15), strength=bounded('str', 15),
                precision=bounded('prec', 15), speed=bounded('ap', 12)-1,
                encumbrance=bounded('enc', 5), morale=bounded('mor', 15),
                flying=float(bool(facts.get('flying'))), mounted=float(bool(facts.get('mountmnr'))),
                ranged=float(bool(facts.get('ranged'))), ammo=bounded('ammo', 20),
                size=bounded('size', 6), enemy_archers=enemy.share('archer'),
                enemy_cavalry=enemy.share('cavalry'))


def assess(unit, facts, enemy, weights, profiles):
    """Return every candidate job and its trace; leadership remains a hard gate elsewhere."""
    validate(weights)
    current = unit.get('current_hp')
    if current is not None and (type(current) not in (int, float) or not math.isfinite(current)):
        return {'selected': None, 'scores': {}, 'reason': 'invalid current health observation'}
    if (not facts or unit.get('is_commander') or facts.get('is_commander')
            or unit.get('is_mount') or unit.get('available') is False or unit.get('current_hp', 1) <= 0):
        return {'selected': None, 'scores': {}, 'reason': 'not an available living troop with known public stats'}
    values = features(unit, facts, enemy)
    scores, refused = {}, {}
    for profile in dict.fromkeys([*profiles, 'reserve']):
        if profile not in weights:
            refused[profile] = 'profile absent from genome'
            continue
        if profile == 'ranged' and not values['ranged']:
            refused[profile] = 'no missile weapon with ammunition'
            continue
        scores[profile] = sum(values[feature] * weight for feature, weight in weights[profile].items())
    selected = max(scores, key=scores.get) if scores else None
    return {'selected': selected, 'scores': scores, 'refused': refused, 'features': values,
            'reason': 'current stat-based heuristic; not battle win probability'}
