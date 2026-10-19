"""Observed individual combat state; never infer instance facts from unit type.

Caller must enforce pre-battle visibility. Missing paths/roles/state remain
unknown, including an unknown pretender flag. Static profiles belong separately.
"""
import math

PATHS = tuple('FAWESDNGBH')
RESOURCES = ('fire', 'air', 'water', 'earth', 'astral', 'death', 'nature', 'glamour', 'blood')
SCALARS = ('current_hp', 'full_hp', 'fatigue', 'experience',
           'leadership', 'magic_leadership', 'undead_leadership')
ROLES = ('is_commander', 'is_pretender', 'is_prophet', 'is_mount')
AFFLICTIONS = ('limp', 'chest_wound', 'experimental_march_risk', 'complete')


def encode(unit):
    result = {}

    def number(key, value):
        unknown = value is None
        if not unknown and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError('nonnegative finite observed value required: ' + key)
        result[key] = 0 if unknown else value
        result[key + ':unknown'] = int(unknown)

    for key in SCALARS:
        number(key, unit.get(key))
    for key in ROLES:
        value = unit.get(key)
        if value is not None and type(value) is not bool:
            raise ValueError('boolean observed role required: ' + key)
        number(key, None if value is None else int(value))
    paths = unit.get('observed_paths')
    if paths is not None and (not isinstance(paths, dict) or set(paths) - set(PATHS)):
        raise ValueError('explicit canonical observed path mapping required')
    for path in PATHS:
        number('path:' + path, None if paths is None else paths.get(path))
    # Orders-time inventory supplied by the caller from the same observation.
    # Resources do not establish path levels, spell access or actual consumption.
    resources = unit.get('carried_resources')
    if resources is not None and (not isinstance(resources, dict)
                                  or set(resources) - set(RESOURCES)):
        raise ValueError('canonical carried resource mapping required')
    for resource in RESOURCES:
        value = None if resources is None else resources.get(resource)
        if value is not None and (type(value) is not int or not 0 <= value <= 255):
            raise ValueError('observed resource count must be an unsigned byte')
        number('resource:' + resource, value)
    # Partial native flags are useful features, not a complete health diagnosis.
    # Retain the experimental indicator's name and coverage separately. A false
    # decoded flag says nothing about other injuries or ability to survive travel.
    injuries = unit.get('afflictions') or {}
    current = (type(unit.get('turn')) is int and isinstance(injuries, dict)
               and type(injuries.get('turn')) is int
               and injuries['turn'] == unit['turn'])
    for flag in AFFLICTIONS:
        value = injuries.get(flag) if current else None
        if value is not None and type(value) is not bool:
            raise ValueError('boolean observed affliction required: ' + flag)
        number('affliction:' + flag, None if value is None else int(value))
    return result
