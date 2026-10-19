"""Observed research-school levels with explicit age and nation checks."""


def encode(unit, turn):
    context = unit.get('research_context') or {}
    current = (context.get('turn') == turn and unit.get('nation') is not None
               and context.get('nation_id') == unit['nation'])
    levels = (context.get('levels') or {}) if current else {}
    features = {}
    for school in range(7):
        value = levels.get(school, levels.get(str(school)))
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError('research levels must be nonnegative integers')
        features[f'research:school:{school}'] = 0 if value is None else value
        features[f'research:school:{school}:unknown'] = int(value is None)
    return features
