"""Research fallback constrained by observed living casters and public spells.

This helper is for the post-milestone default only. Explicit research
milestones remain the caller's authority. A school is eligible here only when
the current observation contains a living owned commander with the required
path for at least one future spell in the public database.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from dominions.agent.research_state import observed_levels, observed_mage_paths

SPELL_PATHS = tuple("FAWESDNGBH")


def _number(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def castable_future_schools(observation, gamedata_db, *, levels=None, allowed_spell_ids=None):
    """Return school diagnostics for future spells castable by observed casters.

    The result is empty when current research or current caster paths are not
    authoritative. Public spell rows establish requirements only; they do not
    establish that an unobserved or dead mage can cast them.
    """
    if gamedata_db is None:
        return {}
    levels = observed_levels(observation) if levels is None else dict(levels)
    # Keep each living observed caster separate. Combining paths from two
    # commanders would authorize a spell no individual commander can cast.
    living = {u.get("instance_id") for u in observation.units
              if u.get("current_hp", 0) > 0 and not u.get("is_mount")}
    caster_paths = [{p: n for p, n in paths.items()}
                    for _iid, paths in observed_mage_paths(observation) if _iid in living]
    if not levels or not caster_paths:
        return {}
    result = {}
    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT id,school,researchlevel,path1,pathlevel1,path2,pathlevel2 FROM spells"
        )
        for spell_id, school, research, path1, req1, path2, req2 in rows:
            if allowed_spell_ids is not None and int(spell_id) not in allowed_spell_ids:
                continue
            school, research = _number(school), _number(research)
            if school is None or research is None or school not in levels or research <= levels[school]:
                continue
            requirements = []
            for path, req in ((path1, req1), (path2, req2)):
                path, req = _number(path), _number(req)
                if path is None or req is None or path < 0 or req <= 0:
                    continue
                if path >= len(SPELL_PATHS):
                    requirements = []
                    break
                requirements.append((SPELL_PATHS[path], req))
            if requirements and any(all(paths.get(path, 0) >= req for path, req in requirements)
                                    for paths in caster_paths):
                row = result.setdefault(school, {"spells": 0, "next_research": research, "paths": set()})
                row["spells"] += 1
                row["next_research"] = min(row["next_research"], research)
                row["paths"].update(path for path, _ in requirements)
    return result


def choose_research_fallback(observation, gamedata_db, *, levels=None):
    """Choose the most useful unfinished school with a proven future caster.

    Ranking is deterministic and evidence-bound: more reachable future spells,
    then the nearest unlock, then school ID. It never falls back to an
    uncastable path merely because that school has the lowest numeric level.
    """
    candidates = castable_future_schools(observation, gamedata_db, levels=levels)
    if not candidates:
        return None
    return min(candidates, key=lambda school: (
        -candidates[school]["spells"], candidates[school]["next_research"], school
    ))
