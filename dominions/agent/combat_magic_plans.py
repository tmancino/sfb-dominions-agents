"""Current national spell alternatives, priced as part of the assembled army.

These are experimental requested scripts, not guarantees of casts or benefits.
Only rule-checked objectives with current path-specific gem evidence are eligible;
no inferred path boosts.
"""
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

from dominions.agent import magic_research_agenda as agenda
from dominions.agent.research_state import observed_levels, observed_mage_paths
from dominions.agent.types import ProposedOrder

# Dominions 6 manual, Divine Magic table: the highest pretender path at level
# 4+ replaces Banishment.  The table is only a name/id mapping; it does not
# prove which spell this nation currently has.  That requires native player
# evidence supplied to ``variants``.
_BANISHMENT_IDS = frozenset({201, 202, 204, 206, 208, 209, 210, 212, 214})
_BANISHMENT_NAMES = {
    201: 'banishment', 202: 'ashes to ashes', 204: 'purifying water',
    206: 'pull from the grave', 208: 'sacred wind', 209: 'final rest',
    210: 'decree of the underworld', 212: 'stellar decree',
    214: 'return of the past',
}
_PATH_NAMES = dict(zip('FAWESDNGB', ('fire', 'air', 'water', 'earth', 'astral',
                                     'death', 'nature', 'glamour', 'blood')))

#: THE HARD ENGINE CEILING.  Dom6 manual, Specific orders: "Up to five specific
#: orders can be scripted for a single commander.  If a commander receives no
#: orders, the AI will assign them to him."  The five are ROUNDS, in order --
#: slot 0 is what he tries in round one, slot 1 in round two, and after the last
#: filled slot he reverts to the commander's general order (for a scripted mage,
#: "cast spells": the engine's own auto-pick).  ``formats/battle_spell_slots``
#: decodes exactly five LE16 words at commander offset +136.
BATTLE_SCRIPT_SLOTS = 5
#: Dom6 manual, Unconsciousness: "A unit falls unconscious when it reaches 100
#: fatigue."  An unconscious mage casts nothing for the rest of the battle and
#: is struck with near-certain armour-defeating hits, so 99 is the last safe
#: total, not 100.
FATIGUE_UNCONSCIOUS = 100
#: Dom6 manual, Encumbrance: "A unit will incur Fatigue equal to its Encumbrance
#: on each turn it attacks."  A scripted cast is such a turn.
#: Units "automatically recover one point of fatigue each combat round".
FATIGUE_RECOVERY_PER_ROUND = 1
#: Used only when a caster's own type carries no readable encumbrance.  3 is the
#: Master Smith's real value (BaseU 325), the caster that does nearly all of
#: this nation's battle magic, so an unknown chassis is charged what our normal
#: one costs rather than nothing.
DEFAULT_ENCUMBRANCE = 3


@lru_cache(maxsize=4096)
def _one_spell_mechanics(db, mtime, size, spell_id):
    """One spell's row, cached PER SPELL.

    The cache used to be keyed on the whole frozen candidate set, which was fine
    while every battle offered the same 14 agenda objectives.  The repertoire
    below hands a different set to nearly every battle, so a set-keyed cache
    misses every time and reopens the rules database inside the option-pricing
    loop.  Per-spell keys hit.
    """
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        row = conn.execute('SELECT fatiguecost FROM spells WHERE id = ?',
                           (str(spell_id),)).fetchone()
        if row is None:
            raise ValueError(f'unknown scripted spell {spell_id}')
        try:
            effects = conn.execute(
                'SELECT effect_number, modifiers_mask, area_battlefield_pct, ritual '
                'FROM effects_spells WHERE record_id = ?', (str(spell_id),)).fetchall()
            names = [conn.execute('SELECT name FROM effects_info WHERE number = ?',
                                  (str(number),)).fetchone() for number, *_ in effects]
        except sqlite3.Error:
            effects, names = [], []
    if not effects:
        return None
    if any(int(ritual or 0) for _, _, _, ritual in effects):
        raise ValueError(f'spell {spell_id} is a ritual, not battle magic')
    battlefield = any(int(pct or 0) >= 100 for _, _, pct, _ in effects)
    enemies_only = all(int(mask or 0) & 262144 for _, mask, _, _ in effects)
    return {
        'fatigue_cost': int(row[0] or 0),
        'repeatable': any(name and name[0].startswith('Damage') for name in names),
        'friendly_fire': bool(battlefield and not enemies_only),
    }


def _spell_mechanics(db, mtime, size, spell_ids):
    """Per-spell repeat/self-harm/fatigue facts, read from the rules database.

    ``repeatable`` is a DAMAGE effect: ``effects_info.name`` begins with
    "Damage".  Every other effect this agenda uses is a buff or a battlefield
    enchantment ("Bless/Buff (Type I/II)", "Cause Affliction") -- the
    battlefield takes those once, so a second slot spent on one is a wasted
    round, not a second effect.

    ``friendly_fire`` is a battlefield-wide effect WITHOUT modifier bit 262144
    "Affects Enemies Only": it lands on our own line too.  This is PR #1459's
    Earthquake finding read out of the data instead of written down again.

    A spell whose effect record this database cannot produce maps to ``None``:
    UNKNOWN, never assumed safe.  ``script_slots`` refuses to give an unknown
    spell any round but the one the military lane already priced, so a partial
    rules database loses the extra rounds instead of guessing through them.
    """
    return {spell_id: _one_spell_mechanics(db, mtime, size, spell_id)
            for spell_id in spell_ids}


def caster_fatigue_budget(obs, caster_id, db, *, rounds=BATTLE_SCRIPT_SLOTS):
    """Spell fatigue one caster can spend over ``rounds`` scripted rounds.

    ``FATIGUE_UNCONSCIOUS - 1`` is the last total that is still conscious, less
    this caster's real encumbrance for each round he acts, plus the one point a
    round every unit recovers.  Path level above a spell's requirement also
    discounts fatigue in the engine; that discount is NOT taken here, so the
    budget understates what the caster can really bear and a script that fits
    is safe rather than optimistic.
    """
    type_id = next((u.get('type_id') for u in obs.units
                    if u.get('instance_id') == caster_id), None)
    encumbrance = DEFAULT_ENCUMBRANCE
    if type(type_id) is int:
        try:
            with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
                row = conn.execute('SELECT enc FROM BaseU WHERE id = ?',
                                   (str(type_id),)).fetchone()
        except (OSError, sqlite3.Error):
            row = None
        if row is not None and str(row[0] or '').strip().isdigit():
            encumbrance = int(row[0])
    upkeep = (encumbrance - FATIGUE_RECOVERY_PER_ROUND) * rounds
    return max(0, FATIGUE_UNCONSCIOUS - 1 - upkeep)


def _carried(obs, caster_id):
    inventory = next((u.get('combat_inventory') or {} for u in obs.units
                      if u.get('instance_id') == caster_id), {})
    if inventory.get('known') is not True or inventory.get('turn') != obs.turn:
        return {}
    return dict(inventory.get('carried_resources') or {})


def script_slots(plan, candidates, obs, db, *, slots=BATTLE_SCRIPT_SLOTS):
    """Pack one battle's five real round slots per caster, best combination first.

    THE SLOTS ARE THE SCARCE RESOURCE, and until now four of every five were
    given away: ``orders`` wrote the selected plan into slot 0 and left rounds
    two to five to the engine's auto-pick.  Across the 37 V12 belief stores in
    this session's batch that is what every single battle looked like -- 221,569
    of 243,651 recorded commander scripts are the bare generic ``{"order":
    "spells"}`` and ``order_audit`` holds ZERO ``script_spell`` rows.

    ``plan`` -- the alternative the military lane actually priced -- always takes
    slot 0.  The rest of ``candidates`` (the same battle's qualifying variants,
    already sorted decisive-collision-first then by priority) fill rounds two
    onward while each of four REAL budgets holds:

      * the caster carries the gems.  ``variants`` proves he can pay for ONE
        cast of each spell separately; a five-slot script has to pay for all of
        them out of the same pouch.
      * spell fatigue stays under the manual's unconsciousness threshold.  This
        bites: Group Ironskin (60) and Soldiers of Steel (60) are both real,
        both researched, and 120 is past the 89 a Master Smith has to spend.
      * one spell per ``exclusive_family``/``skin_family``, and no spell twice
        unless it is a damage effect.  A buff or a battlefield enchantment lands
        once; a second slot on it buys nothing and costs the round.
      * a battlefield-wide effect with no "Affects Enemies Only" bit is never
        repeated.  Earthquake hits our own line (PR #1459), so it may have one
        round, never four.

    Returns ``{caster_id: {slot: spell_id}}``.  Slots left over stay unwritten
    and keep the engine's auto-pick, which is the right answer for a round we
    have nothing better to put in.
    """
    if type(slots) is not int or not 1 <= slots <= BATTLE_SCRIPT_SLOTS:
        raise ValueError(f'battle scripts hold 1..{BATTLE_SCRIPT_SLOTS} round slots')
    ordered = [plan] + [c for c in candidates if c != plan]
    path = Path(db).resolve()
    stat = path.stat()
    mechanics = _spell_mechanics(str(path), stat.st_mtime_ns, stat.st_size,
                                 frozenset(c['spell_id'] for c in ordered))
    result = {}
    for caster_id in plan['casters']:
        budget = caster_fatigue_budget(obs, caster_id, db, rounds=slots)
        carried = _carried(obs, caster_id)
        script, families, scripted = {}, set(), set()
        spent, fatigue = {}, 0
        for candidate in ordered:
            if len(script) >= slots:
                break
            if caster_id not in candidate['casters']:
                continue
            spell_id = candidate['spell_id']
            if spell_id in scripted:
                continue
            if mechanics[spell_id] is None:
                # Round one is the alternative the military lane already priced,
                # so it stands on that pricing.  Every later round is ours, and
                # we will not spend one on a spell whose fatigue, repeat and
                # self-harm profile this rules database cannot produce.
                if not script and candidate is plan:
                    script[0] = spell_id
                    scripted.add(spell_id)
                continue
            family = candidate.get('exclusive_family') or candidate.get('skin_family')
            if family is not None and family in families:
                continue
            cost = int(candidate.get('gem_cost', 0) or 0)
            resource = _PATH_NAMES.get(candidate.get('gem_path'), candidate.get('gem_path'))
            if cost and spent.get(resource, 0) + cost > carried.get(resource, 0):
                continue
            spell_fatigue = mechanics[spell_id]['fatigue_cost']
            if fatigue + spell_fatigue > budget:
                continue
            script[len(script)] = spell_id
            scripted.add(spell_id)
            if family is not None:
                families.add(family)
            if cost:
                spent[resource] = spent.get(resource, 0) + cost
            fatigue += spell_fatigue
        # THE TAIL.  A damage spell is the one thing worth casting again, and
        # the only candidates that can be repeated for free are the ones that
        # cost no gem: repeating a 3-gem spell wants 3 more gems the caster was
        # never proved to hold.  Everything else leaves the round to auto-pick.
        repeats = [c for c in ordered
                   if c['spell_id'] in scripted
                   and mechanics[c['spell_id']] is not None
                   and mechanics[c['spell_id']]['repeatable']
                   and not mechanics[c['spell_id']]['friendly_fire']
                   and not int(c.get('gem_cost', 0) or 0)]
        for candidate in repeats:
            spell_fatigue = mechanics[candidate['spell_id']]['fatigue_cost']
            while len(script) < slots and fatigue + spell_fatigue <= budget:
                script[len(script)] = candidate['spell_id']
                fatigue += spell_fatigue
        if script:
            result[caster_id] = script
    return result


def effective_paths(obs, member_ids, db):
    """Each named commander's CURRENT path vector: innate plus what he wears now.

    Stored paths are innate evidence.  When the current inventory is known,
    include only the path bonuses from items actually worn this turn.  This is
    the live pricing/submission path used by military.py; do not require the
    stored vector itself to change after equipping Boots.
    """
    paths = dict(observed_mage_paths(obs))
    from dominions.agent.booster_pipeline import effective_magic_paths
    for unit in obs.units:
        inventory = unit.get('combat_inventory') or {}
        stored = inventory.get('stored_magic_paths') or {}
        if (unit.get('instance_id') in member_ids and inventory.get('known') is True
                and inventory.get('turn') == obs.turn and isinstance(stored, dict)):
            effective = effective_magic_paths(db, inventory, stored)
            if effective is not None:
                paths[unit['instance_id']] = effective['paths']
            elif type(stored.get('H')) is int:
                paths.setdefault(unit['instance_id'], {})['H'] = stored['H']
    return paths


@lru_cache(maxsize=32)
def _rules(path, mtime, size, nation):
    return {r['objective']: r for r in agenda.validate_combat_rules(path, nation)}


def _divine_rule(db, spell_id):
    with sqlite3.connect(db) as conn:
        row = conn.execute(
            "SELECT id, name, school, researchlevel, path1, pathlevel1, gemcost, fatiguecost "
            "FROM spells WHERE id=? AND school=7 AND researchlevel=0",
            (spell_id,)
        ).fetchone()
    if row is None:
        return None
    def numeric(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
            return int(value.strip())
        return None

    spell_num, school, level, path, path_level, gem, fatigue = (
        numeric(value) for value in (row[0], row[2], row[3], row[4], row[5], row[6], row[7])
    )
    name = row[1].strip().lower() if isinstance(row[1], str) else None
    if (spell_num is None or school is None or level is None or path is None
            or path_level is None or gem is None or fatigue is None
            or name != _BANISHMENT_NAMES.get(int(spell_id))
            or (level, path, path_level, gem, fatigue) != (0, 9, 1, 0, 0)):
        return None
    return {'spell_id': spell_num, 'school': school, 'level': level,
            'paths': {'H': path_level}, 'gem_cost': gem}


def _armored_soldiers(units, db, nation_id):
    """Count living noncommander units whose native type has armor slots."""
    candidates = [u for u in units
                  if u.get('nation') == nation_id and not u.get('is_commander')
                  and not u.get('is_mount') and u.get('current_hp', 0) > 0
                  and type(u.get('type_id')) is int]
    if not candidates:
        return 0
    ids = sorted({u['type_id'] for u in candidates})
    placeholders = ','.join('?' for _ in ids)
    try:
        with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
            rows = conn.execute(
                f'SELECT id, armor1, armor2, armor3, armor4 FROM BaseU WHERE id IN ({placeholders})',
                [str(i) for i in ids]).fetchall()
    except (OSError, sqlite3.Error):
        return 0
    armored = {int(row[0]) for row in rows
               if any(str(value or '').strip() not in ('', '0') for value in row[1:])}
    return sum(1 for unit in candidates if unit['type_id'] in armored)


def _verified_divine_spell(db, evidence, *, turn, nation):
    """Return one native-confirmed Banishment-family spell, or ``None``.

    The normal Observation has no effective divine spell list: pretender
    titles/path guesses are not sufficient because a path at level four
    replaces Banishment.  Callers may pass a player-visible/native list only
    when it carries the current turn, nation, and an explicit native basis.
    Multiple family spells are rejected as ambiguous rather than guessed.
    """
    if not isinstance(evidence, dict) or evidence.get('basis') not in {
            'native_player_spell_list', 'native_pretender_design'}:
        return None
    if (evidence.get('turn') != turn or evidence.get('nation') != nation
            or type(evidence.get('nation')) is not int):
        return None
    ids = evidence.get('spell_ids')
    if (not isinstance(ids, (list, tuple))
            or any(type(spell_id) is not int for spell_id in ids)):
        return None
    candidates = sorted(set(ids) & _BANISHMENT_IDS)
    if len(candidates) != 1:
        return None
    return _divine_rule(db, candidates[0])


def variants(obs, member_ids, db, *, limit=5, undead_target=False,
             native_divine_evidence=None, source_province=None, army=None,
             enemy_force=None, key_assets=(), own_force=None, severity=None,
             enemy_composition=None):
    """Offer researched national branches; final assembled demand is checked later.

    ``enemy_force`` is the count of enemy units believed to stand on the target
    province, from a battle-revealed ``belief_national_garrison`` row.  It gates
    the objectives that carry ``min_enemy_force`` -- the battlefield-wide answers
    to a death stack, which are worth their gems only against one.  ``None`` is
    "no belief", never "small": those objectives stand down, like every other
    unproven precondition in this module.

    THE THREE OTHER WAYS A BATTLE-DEFINING SPELL MAY FIRE (user ruling
    2026-09-16: "if we are engaging in combat with our large stack, or our
    expensive summons, or our god, or powerful combat mages, we must use gems
    and cast our powerful battle-defining spells, or we will lose").  All three
    are about THIS fight, and each is its own declared precondition in the
    agenda, so an objective opts in rather than inheriting them:

    ``key_assets``
        Evidence tags for the irreplaceable bodies actually marching in this
        force -- a high-value summoned combatant, the pretender, a caster no
        recruitment can replace (``agent/lanes/military.key_combat_assets``).
        Fires an objective carrying ``key_asset_trigger``.
    ``severity``
        ``engaged share of our whole army x (1 - p_win)``, both terms already
        priced by the military lane.  The bigger the share of everything we own
        that is in this one battle, and the worse the odds, the more a gem is
        worth spending.  Fires an objective carrying ``min_severity``.
    ``own_force``
        Our own marching head-count.  With ``enemy_force`` it identifies the
        TWO-LARGE-STACK COLLISION an objective declares as
        ``collision_own_force`` -- the single fight that can swing a game.  It
        opens no new objective by itself; it marks the plans it does fire as
        ``decisive_collision`` and sorts them first, so a truncated offer list
        can never drop the answer to the decisive battle.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError('nonnegative spell alternative limit required')
    if enemy_force is not None and (type(enemy_force) is not int or enemy_force < 0):
        raise ValueError('enemy force belief must be a nonnegative count')
    if own_force is not None and (type(own_force) is not int or own_force < 0):
        raise ValueError('own force count must be a nonnegative count')
    if severity is not None and (type(severity) is not float or not 0.0 <= severity <= 1.0):
        raise ValueError('battle severity must be a fraction between 0 and 1')
    key_assets = tuple(key_assets or ())
    if any(type(tag) is not str for tag in key_assets):
        raise ValueError('key asset evidence must be tags')
    # The believed enemy TYPES on the target province, exactly as
    # `belief_national_garrison.composition` holds them.  It gates nothing: it
    # only lets `repertoire_rounds` tell a spell that works against this enemy
    # from one that does not.  `None` is no belief and leaves every composition
    # multiplier at 1.0.
    if enemy_composition is not None and not isinstance(enemy_composition, dict):
        raise ValueError('enemy composition must be a type-id count map')
    believed = ({str(k): int(v) for k, v in enemy_composition.items()}
                if enemy_composition else None)
    if not limit or agenda.nation_plan(obs.nation_id) is None:
        return []
    levels = observed_levels(obs)
    if not levels and not undead_target:
        return []
    path = Path(db).resolve()
    stat = path.stat()
    rules = _rules(str(path), stat.st_mtime_ns, stat.st_size, obs.nation_id)
    paths = effective_paths(obs, member_ids, db)
    living = {u['instance_id'] for u in obs.units
              if u.get('nation') == obs.nation_id and u.get('is_commander')
              and u.get('current_hp', 0) > 0 and not u.get('is_mount')}
    if army is not None:
        demand_rows = [u for u in army if u.get('nation') == obs.nation_id
                       and u.get('current_hp', 0) > 0 and not u.get('is_mount')]
    else:
        caster_provinces = {u.get('province') for u in obs.units
                            if u.get('instance_id') in member_ids
                            and u.get('nation') == obs.nation_id}
        if source_province is None and len(caster_provinces) == 1:
            source_province = next(iter(caster_provinces))
        demand_rows = [u for u in obs.units if u.get('nation') == obs.nation_id
                       and u.get('province') == source_province
                       and u.get('current_hp', 0) > 0 and not u.get('is_mount')]
    soldier_count = sum(not u.get('is_commander') for u in demand_rows)
    armored_count = _armored_soldiers(demand_rows, db, obs.nation_id)
    result = []
    if undead_target:
        rule = _verified_divine_spell(db, native_divine_evidence,
                                      turn=obs.turn, nation=obs.nation_id)
        if rule:
            casters = sorted({cid for cid in member_ids if cid in living
                              and paths.get(cid, {}).get('H', 0) >= 1})
            if casters:
                result.append(dict(turn=obs.turn, nation=obs.nation_id,
                                   nation_plan='undead_support', branch='banishment',
                                   objective='banishment_undead', spell_id=201,
                                   casters=casters, min_soldiers=0,
                                   divine_evidence=dict(native_divine_evidence),
                                   scope='experimental native-verified Holy anti-undead script; no measured uplift'))
                result[-1]['spell_id'] = rule['spell_id']
                if len(result) >= limit:
                    return result
    for spec in agenda.objectives(obs.nation_id):
        rule = rules.get(spec['id'])
        if rule is None or levels.get(rule['school'], -1) < rule['level']:
            continue
        min_enemy = int(spec.get('min_enemy_force', 0))
        min_severity = spec.get('min_severity')
        min_severity = None if min_severity is None else float(min_severity)
        by_enemy = bool(min_enemy) and enemy_force is not None and enemy_force >= min_enemy
        by_asset = bool(key_assets) and spec.get('key_asset_trigger') is True
        by_severity = (min_severity is not None and severity is not None
                       and severity >= min_severity)
        triggers = tuple(name for name, fired in
                         (('enemy_force', by_enemy), ('key_asset', by_asset),
                          ('battle_severity', by_severity)) if fired)
        if min_enemy and not triggers:
            continue
        collision_force = int(spec.get('collision_own_force', 0))
        collision = bool(collision_force and by_enemy and own_force is not None
                         and own_force >= collision_force)
        gem_cost = int(rule.get('gem_cost', 0))
        gem_path = next(iter(rule.get('paths', {})), None)
        casters = sorted({cid for cid in member_ids if cid in living
                          and all(paths.get(cid, {}).get(p, 0) >= n
                                  for p, n in rule['paths'].items())
                          and (not spec.get('caster_type_ids')
                               or next((u.get('type_id') for u in obs.units
                                        if u.get('instance_id') == cid), None)
                               in spec['caster_type_ids'])})
        if spec.get('caster_scope') == 'single_battlefield_effect':
            # Army-wide enchantments affect the assembled battlefield once;
            # spending one gem and script slot per eligible mage is invalid.
            casters = casters[:1]
        if gem_cost:
            resource_name = _PATH_NAMES.get(gem_path, gem_path)
            casters = [cid for cid in casters
                       if (next((u.get('combat_inventory') or {} for u in obs.units
                                 if u.get('instance_id') == cid), {}).get('known') is True
                           and next((u.get('combat_inventory') or {} for u in obs.units
                                     if u.get('instance_id') == cid), {}).get('turn') == obs.turn
                           and (next((u.get('combat_inventory') or {} for u in obs.units
                                      if u.get('instance_id') == cid), {}).get('carried_resources') or {})
                           .get(resource_name, 0) >= gem_cost)]
        if not casters:
            continue
        if soldier_count < int(spec.get('min_soldiers', 0)):
            continue
        min_armored = int(spec.get('min_armored_soldiers', 0))
        if min_armored and armored_count < min_armored:
            continue
        demand_units = min(soldier_count, armored_count) if min_armored else soldier_count
        result.append(dict(turn=obs.turn, nation=obs.nation_id,
                           nation_plan=spec['nation_plan'], branch=spec['branch'],
                           objective=spec['id'], spell_id=rule['spell_id'],
                           casters=casters, min_soldiers=spec.get('min_soldiers', 0),
                           min_armored_soldiers=min_armored,
                           min_enemy_force=min_enemy,
                           enemy_force=enemy_force if min_enemy else None,
                           enemy_composition=believed,
                           triggers=triggers if min_enemy else (),
                           key_assets=key_assets if by_asset else (),
                           battle_severity=severity if by_severity else None,
                           own_force=own_force if collision else None,
                           decisive_collision=collision,
                           demand_units=demand_units,
                           demand_scale=float(demand_units),
                           priority_score=float(demand_units * spec.get('caster_access_value', 0)),
                           gem_cost=gem_cost, gem_path=gem_path,
                           skin_family=spec.get('skin_family'),
                           exclusive_family=spec.get('exclusive_family'),
                           scope='experimental round-one script; later rounds packed by script_slots under the real gem and fatigue budgets; no measured uplift'))
    # The answer to a two-large-stack collision is offered FIRST: `limit` truncates
    # this list, and a game-deciding battle must not lose its counter to an ordinary
    # infantry buff that happens to price higher on troop count.
    result.sort(key=lambda plan: (not plan.get('decisive_collision', False),
                                  -plan.get('priority_score', 0), plan['spell_id']))
    return result[:limit]


def battlefield_reserve(db, nation_id=60) -> dict[str, int]:
    """THE COMBAT GEM FLOOR: gems per path held back for the battle-defining scripts.

    A FIXED, ABSOLUTE floor, not a share of the pile (user ruling 2026-09-16: "maybe we
    need just a fixed small amount of gems available for combat vs a percentage -- just
    a floor").  It is the price of ONE cast of each battlefield-wide counter this nation
    declares -- every agenda objective carrying ``min_enemy_force`` -- taken from the
    rules database, so adding or repricing a counter moves the floor with no code change.

    Today that reads 6 earth gems: Curse of Stones (815) 3 and Earthquake (696) 3, one
    cast each.  One cast is the right unit because both carry
    ``caster_scope: single_battlefield_effect`` and the same ``exclusive_family``: the
    battlefield takes the effect once, so no battle can want a second gem for it.

    MEASURED against the finished V12 round 1-9 games (27 games, 3,196 recorded Earth
    stock observations): the pile held 71 gems at the median and stood below 6 on 1.6% of
    turns, so this floor costs the rest of the empire nothing almost always -- and on FOUR
    real occasions, in four different games, our own spending took the pile from at or
    above 6 down below it (v12-round8/g000 turns 58-59, 65 gems -> 5; also v12-round4/g001
    t140, v12-round6/g002 t112, v12-round7/g002 t76).  On those turns no counter could
    have been cast at any threat level.
    """
    reserve: dict[str, int] = {}
    rules = {r['objective']: r for r in agenda.validate_combat_rules(db, nation_id)}
    for spec in agenda.objectives(nation_id):
        if not int(spec.get('min_enemy_force', 0)):
            continue
        rule = rules.get(spec['id'])
        if rule is None:
            continue
        gem_cost = int(rule.get('gem_cost', 0))
        gem_path = next(iter(rule.get('paths', {})), None)
        if gem_cost <= 0 or gem_path is None:
            continue
        name = _PATH_NAMES.get(gem_path, gem_path)
        reserve[name] = reserve.get(name, 0) + gem_cost
    return reserve


#: How many repertoire spells to offer per caster.  Five is the hard engine
#: ceiling on rounds, round one always belongs to the priced objective, and
#: `script_slots` drops any candidate that does not fit the gem or fatigue
#: budget -- so a handful more than the four open rounds is enough to fill them
#: and small enough to keep the option-pricing loop cheap.
REPERTOIRE_OFFERS = 8


def repertoire_rounds(plan, obs, army, db):
    """The rest of what these casters can REALLY cast, ranked for THIS battle.

    THE GAP THIS CLOSES.  `variants` can only ever offer the 14 hand-written
    combat objectives in `configs/magic_research_agenda.yaml`, so the whole
    battle magic of 16 finished V12 round 30-33 games was SIX spell ids, and
    script slots 3 and 4 were never filled once (`agent/spell_repertoire`
    carries the counts).  At the research and paths those games really reached,
    a Master Smith could cast 21 battle spells and the best mage 178.

    Each returned candidate is shaped exactly like a `variants` plan, because
    `script_slots` is what consumes it and every one of its budgets still
    applies unchanged: the caster's own carried gems, his fatigue against the
    unconsciousness threshold, one spell per family, and no repeat of anything
    but a gem-free damage spell.  Ranking is by `spell_repertoire.value` -- our
    assembled soldiers for a buff, the believed enemy count and composition for
    a damage or debuff spell.

    ROUND ONE IS NEVER TOUCHED.  The priced objective keeps slot 0; these only
    compete for the rounds the engine was auto-picking.
    """
    from dominions.agent import adaptive_strategy
    from dominions.agent import spell_repertoire as repertoire

    levels = observed_levels(obs)
    if not levels:
        return []
    paths = effective_paths(obs, plan['casters'], db)
    own = {}
    soldiers = 0
    for unit in army:
        if (unit.get('nation') != obs.nation_id or unit.get('is_mount')
                or (unit.get('current_hp') or 0) <= 0 or unit.get('is_commander')):
            continue
        soldiers += 1
        type_id = unit.get('type_id')
        if type(type_id) is int:
            own[type_id] = own.get(type_id, 0) + 1
    try:
        own_profile = repertoire.force_profile(db, own)
        enemy_profile = repertoire.force_profile(db, plan.get('enemy_composition'))
    except (OSError, sqlite3.Error):
        return []
    # THE FORCE-PRESERVATION SIGNAL, read from the numbers the military lane
    # already priced for this exact battle and already put in this plan:
    # `battle_severity` is engaged share of our whole army x (1 - p_win), and
    # `key_assets` names the irreplaceable bodies marching in it.  It is the only
    # thing that lifts a defensive buff above an offensive one, so survivability
    # is bought in the fights the lane itself says are about survival.
    pressure = repertoire.defense_pressure(severity=plan.get('battle_severity'),
                                           key_assets=plan.get('key_assets') or ())
    result = []
    for caster_id in plan['casters']:
        caster_paths = paths.get(caster_id) or {}
        if not caster_paths:
            continue
        offered = []
        for spell in repertoire.ranked(
                db, research_levels=levels, caster_paths=caster_paths,
                carried_gems=_carried(obs, caster_id), own_soldiers=soldiers,
                own_profile=own_profile, enemy_profile=enemy_profile,
                enemy_force=None, limit=REPERTOIRE_OFFERS, pressure=pressure):
            gem_path = next(iter(spell['paths'])) if spell['gem_cost'] else None
            offered.append(dict(
                turn=obs.turn, nation=obs.nation_id, objective='repertoire',
                spell_id=spell['spell_id'], spell_name=spell['name'],
                casters=[caster_id], gem_cost=spell['gem_cost'], gem_path=gem_path,
                fatigue_cost=spell['fatigue_cost'],
                skin_family=None,
                # A buff or a battlefield enchantment lands once, so two spells
                # with the same effect must not both take a round.  A damage
                # effect carries no family: `script_slots` already decides
                # repeats from the rules database.
                # ...and the family is the effect number AND the argument,
                # because effects 10 and 23 are BITFIELDS, not single effects:
                # Personal Stoneskin and Strength of Giants are both effect 10
                # and the engine lands both, so keying on the number alone let
                # one buff evict every other buff in the script.
                exclusive_family=(None if spell['role'] == 'damage'
                                  else f"repertoire_effect_{spell['effect_number']}"
                                       f"_{spell['strength']}"),
                repertoire_value=spell['repertoire_value'],
                repertoire_efficiency=spell['repertoire_efficiency'], role=spell['role'],
                scope='experimental repertoire round; ranked against this battle, '
                      'never round one; no measured uplift'))
        # THE GRAPH FIRST, TODAY'S FLAT RANKING AS THE FALLBACK.  The graph puts
        # this caster's offers through the named defense/offense/support branches
        # against the two budgets that really bind -- the open rounds and his own
        # fatigue.  `None` is NO OPINION, not an empty script: an unsupported
        # nation or a role no branch claims leaves the flat order exactly as it
        # was.  Same contract as the research graph (PR #1541/#1542).
        ordered = adaptive_strategy.combat_magic_rounds(
            offered, nation_id=obs.nation_id, turn=obs.turn,
            rounds=BATTLE_SCRIPT_SLOTS - 1,
            fatigue_budget=caster_fatigue_budget(obs, caster_id, db))
        # Offers the graph left out still follow, in the flat order: they are
        # candidates it did not RANK, never candidates it refused, and
        # `script_slots` is the one place a round is really spent.
        result.extend(offered if ordered is None else
                      ordered + [row for row in offered if row not in ordered])
    return result


def orders(plan, obs, army, db):
    """Revalidate this turn and exact departing army before pricing or execution."""
    if plan.get('turn') != obs.turn or plan.get('nation') != obs.nation_id:
        raise ValueError('stale or foreign national spell plan')
    # THE PLAN BELONGS TO THE ARMY THAT MARCHES, NOT TO THE MAGE WHO WAS OFFERED IT.
    # The caster list is chosen in `agent/lanes/military.py` from the stack's preferred
    # leadership, BEFORE the deployment planner decides who actually departs; a caster the
    # planner then leaves behind used to raise here, and `deployment_planning.price` catches
    # that as `proposed assignment setup unresolved` and drops the whole option -- the spell
    # AND the attack (`arena/campaign_autopsy._SCRIPT_CASTER_ABSENT`, PR #1502: 460 priced
    # options lost across 54 turns).  Nothing about the absent mage invalidates the script
    # for the mages who ARE marching, so the plan is re-cut to them and revalidated against
    # `variants` below exactly as before.  Only an EMPTY remainder is still a refusal: with
    # no caster in the departing army there is no script to write.
    ids = {u['instance_id'] for u in army}
    departing = [cid for cid in plan['casters'] if cid in ids]
    if not departing:
        raise ValueError('scripted caster is not in departing army')
    if len(departing) != len(plan['casters']):
        plan = dict(plan, casters=departing)
    soldiers = sum(u.get('nation') == obs.nation_id and not u.get('is_commander')
                   and not u.get('is_mount') and u.get('current_hp', 0) > 0 for u in army)
    if soldiers < plan['min_soldiers']:
        raise ValueError('assembled army lacks national spell demand')
    if (plan.get('min_armored_soldiers', 0)
            and _armored_soldiers(army, db, obs.nation_id) < plan['min_armored_soldiers']):
        raise ValueError('assembled army lacks armored national spell demand')
    fresh = variants(obs, plan['casters'], db,
                     undead_target=plan.get('objective') == 'banishment_undead',
                     native_divine_evidence=plan.get('divine_evidence'),
                     enemy_force=plan.get('enemy_force'),
                     key_assets=plan.get('key_assets') or (),
                     own_force=plan.get('own_force'),
                     severity=plan.get('battle_severity'),
                     enemy_composition=plan.get('enemy_composition'),
                     limit=max(1, len(agenda.objectives(obs.nation_id))))
    if plan not in fresh:
        raise ValueError('national spell prerequisites changed')
    # `fresh` is this caster's FULL qualifying set for this exact battle -- the
    # same gates, the same turn, the same assembled army -- so it is also the
    # candidate pool for rounds two to five.  The priced `plan` keeps round one.
    # AFTER it comes the rest of what these casters can really cast: `variants`
    # sees only the 14 hand-written agenda objectives, which is why slots 3 and
    # 4 were never filled once across the V12 round 30-33 games.  The agenda
    # keeps its precedence; the repertoire takes the rounds nothing else wanted.
    scripts = script_slots(plan, fresh + repertoire_rounds(plan, obs, army, db), obs, db)
    result = []
    for cid in plan['casters']:
        script = scripts.get(cid) or {0: plan['spell_id']}
        result.append(ProposedOrder(method='script_commander', commander_iid=cid,
                                    args={'order': 'spells'}))
        for slot in sorted(script):
            result.append(ProposedOrder(method='script_spell', commander_iid=cid,
                                        args={'slot': slot, 'spell_id': script[slot]}))
    return result
