"""Current observed school levels; aggregate scores cannot establish them.

This module also owns the one piece of arithmetic every reader of the research TOTAL
needs: the stored field is a uint16 holding research points x10
(`formats/trn_nation.OFF_RESEARCH`), so it WRAPS above 6,553 points and nothing stores
the wrap count. Research never falls in Dominions, so a fall in that field is a wrap,
not a loss. `arena/ai_baseline.research_wrap` (an AI seat, god-view capture) and
`agent/beliefs/research.ResearchTracker` (our own seat, per turn) both decide the same
question from here rather than each carrying their own copy of it.
"""

#: The largest research total the stored uint16 (research x10) can hold.
RESEARCH_FIELD_MAX = 0xFFFF // 10


def wrapped(previous, current):
    """True when the stored total FELL, which can only be the uint16 wrapping."""
    return previous is not None and current is not None and current < previous


def observed_levels(observation):
    if observation is None:
        return {}
    evidence = (getattr(observation, 'nation_state', None) or {}).get('research_levels')
    if not isinstance(evidence, dict) or evidence.get('turn') != observation.turn:
        return {}
    levels = evidence.get('levels')
    if not isinstance(levels, dict):
        return {}
    result = {}
    for school, level in levels.items():
        if isinstance(school, str) and school in tuple(str(i) for i in range(7)):
            school = int(school)
        if type(school) is not int or not 0 <= school <= 6 or type(level) is not int or not 0 <= level <= 9:
            return {}  # malformed evidence is not partial authorization
        if school in result:
            return {}
        result[school] = level
    return result


def observed_mage_paths(observation):
    """Current owned stored paths for candidate discovery, not effective casting power."""
    if observation is None:
        return []
    result = []
    for unit in observation.units:
        if unit.get('nation') != observation.nation_id or unit.get('is_commander') is not True:
            continue
        inventory = unit.get('combat_inventory') or {}
        if inventory.get('turn') != observation.turn or inventory.get('known') is not True:
            continue
        paths = inventory.get('stored_magic_paths')
        if not isinstance(paths, dict) or any(type(n) is not int or n < 0 for n in paths.values()):
            continue
        paths = {p:n for p,n in paths.items() if p in ('F','A','W','E','S','D','N','G','B') and n > 0}
        if paths:
            result.append((unit['instance_id'], paths))
    return result
