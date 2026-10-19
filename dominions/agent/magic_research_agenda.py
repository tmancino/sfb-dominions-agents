"""Recheck nation-specific magic objectives from current observations.

Priority order and force thresholds are explicit hypotheses. They are not a
calibrated objective-value function. Stored paths support discovery only; the
engine/native adapters retain casting and forging legality checks.
"""
from functools import lru_cache
from pathlib import Path

from dominions.agent.research_state import observed_levels, observed_mage_paths
from omegaconf import OmegaConf

# The spell database uses index 9 for Holy.  ``research_state`` intentionally
# omits Holy from ordinary research-path discovery, so this agenda reads H
# explicitly for objectives whose native spell rows require it.
_SPELL_PATHS = tuple('FAWESDNGBH')


@lru_cache(maxsize=1)
def configuration():
    path = Path(__file__).resolve().parents[1] / 'configs/magic_research_agenda.yaml'
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    validate_configuration(config)
    return config


def validate_configuration(config):
    """Shared objective library; each nation explicitly opts into branches."""
    objectives_by_id = {row['id']: row for row in config['objectives']}
    if len(objectives_by_id) != len(config['objectives']):
        raise ValueError('duplicate magic objective')
    nations, plans = set(), set()
    for plan in config['nation_plans']:
        ids = plan['nation_ids']
        if (not ids or len(set(ids)) != len(ids) or nations.intersection(ids)
                or plan['id'] in plans):
            raise ValueError('duplicate or empty nation magic plan')
        nations.update(ids)
        plans.add(plan['id'])
        branches = set()
        for branch in plan['branches']:
            if branch['id'] in branches:
                raise ValueError('duplicate nation magic branch')
            branches.add(branch['id'])
            kind = branch['kind']
            if kind == 'ritual':
                if not branch.get('profile'):
                    raise ValueError('ritual branch requires a profile')
            elif kind in ('combat', 'forge'):
                spec = objectives_by_id.get(branch.get('objective'))
                if spec is None or ('item_id' if kind == 'forge' else 'spell_id') not in spec:
                    raise ValueError('branch objective is missing or has wrong kind')
            else:
                raise ValueError('unknown magic branch kind')
    for spec in config['objectives']:
        caster_types = spec.get('caster_type_ids', [])
        if (any(type(type_id) is not int or type_id <= 0 for type_id in caster_types)
                or len(set(caster_types)) != len(caster_types)):
            raise ValueError(f"{spec['id']}: invalid caster type restriction")


def nation_plan(nation_id):
    return next((plan for plan in configuration()['nation_plans']
                 if nation_id in plan['nation_ids']), None)


def _agenda_mage_paths(obs):
    """Current commander paths, retaining observed Holy for divine hybrids."""
    result = dict(observed_mage_paths(obs))
    for unit in obs.units:
        if unit.get('nation') != obs.nation_id or unit.get('is_commander') is not True:
            continue
        inventory = unit.get('combat_inventory') or {}
        if inventory.get('turn') != obs.turn or inventory.get('known') is not True:
            continue
        stored = inventory.get('stored_magic_paths') or {}
        if type(stored.get('H')) is int and stored['H'] > 0:
            result.setdefault(unit['instance_id'], {})['H'] = stored['H']
    return list(result.items())


def objectives(nation_id=60):
    plan = nation_plan(nation_id)
    if plan is None:
        return []
    specs = {row['id']: row for row in configuration()['objectives']}
    return [{**specs[branch['objective']], 'nation_plan': plan['id'],
             'branch': branch['id'], 'kind': branch['kind']}
            for branch in plan['branches'] if 'objective' in branch]


def evaluate(obs, *, gamedata_db=None):
    if obs is None or nation_plan(obs.nation_id) is None:
        return []
    levels = observed_levels(obs)
    if not levels:
        return []
    living = {u['instance_id']: u for u in obs.units
              if u.get('nation') == obs.nation_id and u.get('current_hp', 0) > 0
              and not u.get('is_mount')}
    casters = [(iid, paths) for iid, paths in _agenda_mage_paths(obs) if iid in living]
    labs = {p['province_id'] for p in obs.provinces
            if p.get('owner') == obs.nation_id and p.get('has_lab') and not p.get('under_siege')}
    researchers = sum(living[iid].get('province') in labs for iid, _ in casters)
    soldiers = sum(not u.get('is_commander') for u in living.values())
    gems = (obs.nation_state or {}).get('gem_stock_by_path') or {}
    rows = []
    for spec in objectives(obs.nation_id):
        eligible = [iid for iid, paths in casters
                    if all(paths.get(p, 0) >= n for p, n in spec['paths'].items())
                    and (not spec.get('caster_type_ids')
                         or living[iid].get('type_id') in spec['caster_type_ids'])]
        blockers = []
        if not eligible:
            blockers.append('no living observed caster with required paths')
        if soldiers < spec.get('min_soldiers', 0):
            blockers.append('insufficient standing army demand')
        if researchers < spec.get('min_researchers', 0):
            blockers.append('insufficient local lab researcher demand')
        if 'gem' in spec and gems.get(spec['gem'], 0) < spec['stock']:
            blockers.append('research-item funding unavailable')
        if spec.get('kind') == 'forge':
            from dominions.agent.research_equipment import recipes

            recipe = next((r for r in recipes(gamedata_db) if r.get('item_id') == spec.get('item_id')), None)
            if recipe is None or not recipe.get('native_supported', True):
                blockers.append('native research-item adapter unavailable')
        complete = levels.get(spec['school'], -1) >= spec['level']
        rows.append({**spec, 'turn': obs.turn, 'eligible_casters': eligible,
                     'researched': complete, 'blockers': blockers,
                     'choose_research': not complete and not blockers,
                     'basis': 'ordered uncalibrated demand hypothesis; not a spell execution order'})
    return rows


#: A booster the empire forges for itself is worth one path level, and this
#: nation's own pretender spec is built around exactly that: "Earth Boots (item
#: 295) bring the god to Earth 5" (arena/pretenders/
#: ma_ulm_golem_reinvig_farcaster_earth4.json, the spec v12-round8 ran).  So a
#: commander one level short of a global's path is treated as able to reach it,
#: while one two levels short is not.
GLOBAL_PATH_REACH = 1
#: Ulm is magic-light and Smith-forging, which is the real reason Construction
#: is the default school (agent/decider.MagicDecider).  Research is only ever
#: steered AWAY from it once Construction has cleared the lowest level any
#: catalogued global needs -- the same level that unlocks Forge of the Ancients.
FORGING_SCHOOL = 3
#: MEASURED research points to buy each school level, read off `belief_research`
#: in the four finished v12-round8 games: every ISOLATED single-level gain (no
#: other school moved in the same span), taking the lowest clean observation per
#: level, because a turn's points arrive in one lump so an observed delta can
#: only overstate the true cost.  n = 16, 21, 20, 15, 14, 15, 10, 10, 4 for
#: levels 1..9.  The engine publishes no cost table, and level DISTANCE is a bad
#: proxy for it: from Construction 6 in g003, Construction 7+8 is two levels but
#: 705 points, while Enchantment 2..6 is five levels and only 261 -- ordering by
#: levels would have bought the dearer unlock first.
RESEARCH_LEVEL_COST = {1: 5, 2: 10, 3: 18, 4: 35, 5: 65,
                       6: 133, 7: 249, 8: 456, 9: 832}


def research_points_to(school_level, target_level):
    """Measured points still owed to lift one school to ``target_level``."""
    return sum(RESEARCH_LEVEL_COST.get(level, 0)
               for level in range(max(0, school_level) + 1, target_level + 1))


def cheapest_global_gate(obs, *, gamedata_db, levels=None,
                         path_reach=GLOBAL_PATH_REACH, config_path=None):
    """The catalogue row to research next so a real global enchantment can be cast.

    The agenda above only ever names a school a spell we can cast TODAY needs,
    and it holds exactly one Enchantment objective, at level 1.  That is why
    Enchantment sat at level 1 from turn 15 to turn 92 in v12-round8 g003 while
    Construction was ground from 6 to 9 -- nothing in the harness ever asked for
    the school that gates most global enchantments.  This asks.

    The Construction line keeps its precedence until it clears the lowest level
    a catalogued global needs, so the real reason Construction is the default is
    not traded away; after that, the queue aims at the cheapest remaining global
    gate in the catalogue's own declared priority order.

    A global is only worth researching for if a living commander can plausibly
    reach its path: already there, or ``path_reach`` levels short, which one
    self-forged booster covers.  Returns ``None`` when nothing qualifies.

    The whole ROW is returned, not just its school, because the gem-hoard rule
    below needs the gem path the unlocked global would actually spend.
    """
    from dominions.agent.global_rituals import research_gates

    if obs is None or gamedata_db is None:
        return None
    levels = observed_levels(obs) if levels is None else dict(levels)
    if not levels:
        return None
    try:
        gates = research_gates(gamedata_db, config_path=config_path)
    except Exception:  # noqa: BLE001 - an unreadable catalogue steers nothing
        return None
    if not gates:
        return None
    forging_floor = min((row["research_level"] for row in gates
                         if row["school"] == FORGING_SCHOOL), default=None)
    # THE FORGING LINE OUTRANKS THE CATALOGUE -- IT DOES NOT SILENCE IT.  Before
    # the forging school clears the lowest level any catalogued global needs,
    # this returned None, and None is not "research Construction": it hands the
    # research queue straight back to the day-to-day agenda.  Measured in
    # v12-round32 g000 (coordinate `dominions_ulm_ma.199`, the PR #1531 fix
    # merged and present): at turn 20 Construction stood at 2 against a floor of
    # 6 (Forge of the Ancients), so every consultation returned None, the agenda
    # spent turns 14-33 on Conjuration and Evocation, Construction was still 3 at
    # turn 36, and 82-192 Earth gems sat idle with no gate ever approached.  The
    # floor is therefore expressed as what it means: while it is unmet the ONLY
    # candidate gates are the forging school's own, so the queue is aimed at the
    # forging gate instead of at nothing.
    forging_only = (forging_floor is not None
                    and levels.get(FORGING_SCHOOL, -1) < forging_floor)
    living = {u["instance_id"] for u in obs.units
              if u.get("nation") == obs.nation_id and u.get("current_hp", 0) > 0
              and not u.get("is_mount")}
    reach = {}
    for iid, paths in _agenda_mage_paths(obs):
        if iid not in living:
            continue
        for path, level in paths.items():
            reach[path] = max(reach.get(path, 0), level)
    # CHEAPEST UNLOCK FIRST, in measured research points.  The goal is that a
    # global becomes castable, not that a named one does, so the queue aims at
    # whichever catalogued global is fewest POINTS away and settles ties with
    # the catalogue's declared priority.
    candidates = []
    for row in gates:
        if forging_only and row["school"] != FORGING_SCHOOL:
            continue  # the forging line first; its own gate is the target
        have = int(levels.get(row["school"], -1))
        if have >= int(row["research_level"]):
            continue  # already researched; its remaining gates are not research
        if reach.get(row["path"], 0) + path_reach < row["path_level"]:
            continue  # no commander could reach the path even with a booster
        candidates.append((research_points_to(have, int(row["research_level"])),
                           row["priority"], row["spell_id"], row))
    return min(candidates, key=lambda c: c[:3])[3] if candidates else None


def global_ritual_research_target(obs, *, gamedata_db, levels=None,
                                  path_reach=GLOBAL_PATH_REACH, config_path=None):
    """The school of the cheapest reachable global gate, or ``None``."""
    row = cheapest_global_gate(obs, gamedata_db=gamedata_db, levels=levels,
                               path_reach=path_reach, config_path=config_path)
    return None if row is None else row["school"]


#: A gem pile of one path standing above this many gems, with no order spending it,
#: is not a war chest -- it is a hoard.  The number is `arena/campaign_autopsy.
#: IDLE_GEM_CEILING` (user doctrine, 2026-09-18), imported rather than restated so
#: the measuring report and the rule that acts on it can never drift apart.
def _idle_gem_ceiling():
    from dominions.arena.campaign_autopsy import IDLE_GEM_CEILING

    return int(IDLE_GEM_CEILING)


def overdue_global_research_target(obs, *, gamedata_db, levels=None,
                                   path_reach=GLOBAL_PATH_REACH, config_path=None,
                                   queued=None, idle_ceiling=None):
    """The global gate school to research NOW, ahead of the day-to-day agenda.

    `global_ritual_research_target` is only consulted after the combat/forge
    agenda has nothing left to want, and that day never comes inside a real
    game: the MA Ulm agenda holds sixteen objectives reaching Construction 7 and
    Alteration 6, so some objective is always hungry.  Measured in the four
    v12-round24 games (coordinate `dominions_ulm_ma.199`): Enchantment was
    chosen exactly once, at turn 1, reached level 1, and was never chosen again
    through turns 52/53/65/56 -- while Construction stood at 6-7, the pretender
    stood at Earth 4 (one self-forged booster short of the Earth 5 that Riches
    from Beneath needs), and 63/106/152/61 Earth gems sat unspent.  Zero global
    rituals were cast in any of the four games.

    So the gate is promoted ABOVE the agenda on one piece of evidence the agenda
    cannot see: the gem pile the unlocked global would spend is over the idle
    ceiling.  Gems above that ceiling buy nothing today; research that turns them
    into a permanent world enchantment is the only order that spends them.

    FINISH WHAT YOU STARTED (user ruling, 2026-09-18).  The stock moves every
    turn -- a summon or a forge can drop it back under the ceiling -- and a rule
    that reads only the stock would hand the queue back to the agenda mid-level
    and leave the school parked one level short forever, which is the defect
    this function exists to end.  So once the engine's research queue is already
    aimed at the gate's school, the gate keeps it until the gate LEVEL is
    reached, whatever the pile does in between.

    This is a research DIRECTION only.  Casting a global still needs the caster,
    the lab, the gems and the native legality checks at the point of cast.
    """
    row = cheapest_global_gate(obs, gamedata_db=gamedata_db, levels=levels,
                               path_reach=path_reach, config_path=config_path)
    if row is None:
        return None
    if queued and queued[0] == row["school"]:
        return row["school"]  # already started; finish the level that was started
    stock = ((getattr(obs, "nation_state", None) or {}).get("gem_stock_by_path") or {}
             ).get(row["gem_path"])
    ceiling = _idle_gem_ceiling() if idle_ceiling is None else int(idle_ceiling)
    if type(stock) not in (int, float) or stock <= ceiling:
        return None  # no hoard: the ordinary agenda keeps its precedence
    return row["school"]


def national_ritual_research_target(obs, *, levels=None, path_reach=GLOBAL_PATH_REACH):
    """The school to research next so a ritual THIS nation's plan already names can be cast.

    A ritual branch carries its prerequisite in its ``magic_strategy`` profile,
    not in the objective library, and ``objectives`` skips every branch without
    an ``objective`` key.  So ``evaluate`` -- and therefore ``research_school``,
    which reads it -- has never seen a ritual branch's research gate at all.
    That is the whole gap: in v12-round21 g000 at turn 71 the plan's own
    ``national_iron_angel`` branch (Contact Iron Angel, spell 455, Conjuration 8,
    Earth 5 + Astral 2) was short exactly one level, Conjuration 7, while the
    queue ground Construction from 8 towards 9 -- 832 measured points for no
    named objective against 456 for the one the plan asks for.

    Same rule as ``global_ritual_research_target``, applied to the national
    plan: cheapest unlock first in MEASURED research points, and only for a
    ritual some ONE living commander could plausibly cast, being already at its
    paths or ``path_reach`` short of them (one self-forged booster).  Paths
    never pool across commanders, so the reach test is per commander.

    This is a research DIRECTION for a branch already authored for this nation.
    It is not casting authorization: gems, a caster, a destination and the
    native legality checks are all still required at the point of casting.
    """
    from dominions.agent.magic_strategy import load

    if obs is None or getattr(obs, 'nation_id', None) is None or not getattr(obs, 'units', None):
        return None  # with no observed force, no ritual has a plausible caster
    plan = nation_plan(obs.nation_id)
    if plan is None:
        return None
    levels = observed_levels(obs) if levels is None else dict(levels)
    if not levels:
        return None
    profiles = {p['id']: p for p in load()['profiles']}
    living = {u['instance_id'] for u in obs.units
              if u.get('nation') == obs.nation_id and u.get('current_hp', 0) > 0
              and not u.get('is_mount')}
    reachable = [paths for iid, paths in _agenda_mage_paths(obs) if iid in living]
    candidates = []
    for order, branch in enumerate(plan['branches']):
        if branch['kind'] != 'ritual':
            continue
        profile = profiles[branch['profile']]
        if profile['nation_ids'] and obs.nation_id not in profile['nation_ids']:
            continue
        required = profile['research']
        have = int(levels.get(required['school'], -1))
        if have >= int(required['level']):
            continue  # already researched; this branch is waiting on something else
        if not any(all(paths.get(path, 0) + path_reach >= level
                       for path, level in profile['paths'].items())
                   for paths in reachable):
            continue  # no single commander could reach the paths even with a booster
        candidates.append((research_points_to(have, int(required['level'])),
                           order, branch['id'], required['school']))
    return min(candidates)[3] if candidates else None


def has_research_goal(obs, milestones=(), *, gamedata_db=None):
    """Broad school progress alone must not create unlimited equipment demand."""
    levels = observed_levels(obs)
    if not levels:
        return False
    if milestones:
        return any(school in levels and levels[school] < level for school, level in milestones)
    return any(row['choose_research'] for row in evaluate(obs, gamedata_db=gamedata_db))


def recruitment_opportunities(obs):
    """Current demand blocked only by caster access; not execution authorization.

    Published values are experiment hypotheses in gold-equivalent units. Taking
    the maximum downstream benefit avoids spending the same future mage turn on
    multiple mutually competing missions.
    """
    missing = 'no living observed caster with required paths'
    return ([row for row in evaluate(obs)
             if row['blockers'] == [missing] and row.get('caster_access_value', 0) > 0]
            + ritual_recruitment_opportunities(obs))


def ritual_recruitment_opportunities(obs):
    """Value a missing ritual caster only for funded, researched national branches.

    Values are explicit planning hypotheses, not permission to summon. Existing
    living casters suppress duplicate access demand; paths cannot pool across
    commanders. Execution still needs a useful destination and native checks.

    ONE RECRUIT ANSWERS EVERY BRANCH THAT WANTS THE SAME PATHS. Demand here is
    demand for a MAGE, not for a spell, so two branches that require the same
    path set are one hiring decision and must be published once. Emitting a row
    per branch instead told the recruiter to buy a second mage the first one had
    already made redundant, which is the overrecruitment this module's own tests
    are named after. Branches are therefore grouped by their required path set,
    taking the maximum downstream benefit of the group -- the same rule the
    module already applies across competing missions -- and settling ties with
    the plan's declared branch order, so the cheaper branch stays the named one.
    """
    from dominions.agent.magic_strategy import load

    plan = nation_plan(obs.nation_id) if obs is not None else None
    levels = observed_levels(obs)
    if plan is None or not levels:
        return []
    profiles = {p['id']: p for p in load()['profiles']}
    living = {u['instance_id'] for u in obs.units
              if u.get('nation') == obs.nation_id and u.get('current_hp', 0) > 0
              and u.get('is_commander') and not u.get('is_mount')}
    paths = [p for iid, p in observed_mage_paths(obs) if iid in living]
    soldiers = sum(u.get('nation') == obs.nation_id and u.get('current_hp', 0) > 0
                   and not u.get('is_commander') and not u.get('is_mount')
                   for u in obs.units)
    gems = (obs.nation_state or {}).get('gem_stock_by_path') or {}
    names = dict(zip('FAWESDNGB', ('fire', 'air', 'water', 'earth', 'astral',
                                 'death', 'nature', 'glamour', 'blood')))
    result, by_paths = [], {}
    for branch in plan['branches']:
        if branch['kind'] != 'ritual' or branch.get('caster_access_value', 0) <= 0:
            continue
        profile = profiles[branch['profile']]
        if profile['nation_ids'] and obs.nation_id not in profile['nation_ids']:
            continue
        req = profile['research']
        if (levels.get(req['school'], -1) < req['level']
                or soldiers < branch.get('min_soldiers', 0)
                or gems.get(names[profile['gem_path']], 0) < profile['gem_cost']
                or any(all(p.get(k, 0) >= v for k, v in profile['paths'].items())
                       for p in paths)):
            continue
        row = {'id': branch['id'], 'kind': 'ritual', 'turn': obs.turn,
               'nation_plan': plan['id'], 'profile': profile['id'],
               'paths': dict(profile['paths']), 'researched': True,
               'caster_access_value': branch['caster_access_value'],
               'basis': 'funded ritual access hypothesis; not casting authorization'}
        key = frozenset(profile['paths'].items())
        held = by_paths.get(key)
        if held is None:
            by_paths[key] = row
            result.append(row)
        elif row['caster_access_value'] > held['caster_access_value']:
            # A later branch wants the same mage and is worth more: keep one row,
            # in the first branch's position, carrying the higher value and the
            # branch that earned it.
            result[result.index(held)] = row
            by_paths[key] = row
        else:
            held.setdefault('also_unlocks', []).append(branch['id'])
    return result


def validate_combat_rules(db, nation_id=60):
    """Verify authored combat prerequisites against this run's public rules.

    This validates research goals, not instance casting eligibility or spell
    effectiveness. Effective paths, fatigue, gems and battlefield restrictions
    still require a separate current candidate assessment.
    """
    import sqlite3

    checked = []
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        conn.row_factory = sqlite3.Row
        ritual_records = bool(conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='effects_spells'"
        ).fetchone())
        for spec in objectives(nation_id):
            if spec['kind'] != 'combat':
                continue
            row = conn.execute('SELECT * FROM spells WHERE id = ?',
                               (str(spec['spell_id']),)).fetchone()
            if row is None:
                raise ValueError(f"{spec['id']}: unknown combat spell")
            # A RITUAL CAN NEVER OCCUPY A BATTLE SCRIPT SLOT.  Dom6 manual,
            # Rituals: "Rituals are spells which have an effect on the world
            # map, and take an entire month (game turn) to cast."  The game
            # data says the same thing in a field: effects_spells.ritual = 1.
            # This gate exists because a real proposal reached us to put
            # Flames from the Sky (748) and the eight Dome spells (1193, 1196,
            # 1204, 1210, 1214, 1216, 1255, 1432) into battle slots -- all
            # nine read ritual = 1, effect 91 "Fires from Afar" and effects
            # 82/84 "Local Enchant Province".  None of them is battle magic.
            # A database with no effect records cannot answer the question and
            # is not silently passed as "not a ritual": it is a rules database
            # that carries no effects at all, so there is nothing here to check.
            # The real gamedata always carries them, which is where every live
            # agenda and the configuration test are validated.
            if ritual_records and any(int(ritual or 0) for (ritual,) in conn.execute(
                    'SELECT ritual FROM effects_spells WHERE record_id = ?',
                    (str(spec['spell_id']),))):
                raise ValueError(
                    f"{spec['id']}: spell {spec['spell_id']} is a ritual, "
                    'not battle magic; it can never fill a battle script slot')
            paths = {}
            for slot in (1, 2):
                index, level = int(row[f'path{slot}']), int(row[f'pathlevel{slot}'])
                if level > 0:
                    if not 0 <= index < len(_SPELL_PATHS):
                        raise ValueError(f"{spec['id']}: unsupported spell path")
                    paths[_SPELL_PATHS[index]] = max(level, paths.get(_SPELL_PATHS[index], 0))
            for key, actual in {'paths': paths, 'school': int(row['school']),
                                'level': int(row['researchlevel'])}.items():
                if spec[key] != actual:
                    raise ValueError(f"{spec['id']}: {key} disagrees with game data")
            checked.append({'objective': spec['id'], 'spell_id': spec['spell_id'],
                            'name': row['name'], 'paths': paths,
                            'school': int(row['school']), 'level': int(row['researchlevel']),
                            'gem_cost': int(row['gemcost']), 'fatigue_cost': int(row['fatiguecost'])})
    return checked
