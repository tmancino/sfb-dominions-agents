"""Every battle spell this nation can REALLY cast right now, ranked by this fight.

WHY THIS EXISTS.  ``configs/magic_research_agenda.yaml`` lists 14 hand-written
combat objectives for MA Ulm, and ``combat_magic_plans.variants`` can offer
nothing else.  MEASURED across the 16 finished V12 round 30-33 games
(coordinate ``dominions_ulm_ma.199``, read-only out of ``order_audit``):

  * SIX distinct spell ids were ever scripted in a battle -- 948 Summon
    Earthpower (7,457), 1109 Strength of Giants (7,451), 1086 Temper Armors
    (5,295), 710 Magma Eruption (248), 1090 Soldiers of Steel (241), 835 Group
    Stoneskin (8), 949 Summon Lesser Earth Elemental (1);
  * slot 0 was filled 8,121 times, slot 1 7,727 times, slot 2 5,034 times, and
    **slots 3 and 4 were NEVER filled once**.  Two of every five battle rounds
    of every mage in every game went to the engine's own auto-pick.

Against the research and paths those same games actually reached (Conjuration
6-8, Alteration 0-6, Evocation 3-6, Construction 7-9, Enchantment 6; best mage
F3 A2 E4 S4 D2 N1), the REAL reachable battle-spell pool is 178 spells for the
best mage, 35 for a Master Smith wearing Earth Boots and 21 for a bare Master
Smith.  The repertoire was never small; the list the code could see was.

WHAT THIS MODULE DOES NOT DO.  It does not price a battle and it never takes
round one: the military lane's priced objective keeps slot 0 exactly as before.
This fills the rounds that were being given away, from the real pool, ranked by
the two things the caller actually knows -- our own assembled force and the
believed enemy composition on the target province.

ROLES ARE ``damage``, ``debuff``, ``buff``, ``defense``, ``heal`` and ``summon``.
``defense`` is split out of ``buff`` at the BIT of the rules database's own buff
bitfield -- see ``_BUFF_DEFENSIVE_BITS`` -- because survivability and damage
output were being ranked by one number.

EVERY GATE IS READ FROM THE RULES DATABASE, and an unreadable fact is a refusal:
a spell whose effect record this database cannot produce, or whose effect this
module has no declared battle role for, is not a candidate at all.
"""
from __future__ import annotations

import sqlite3
from functools import lru_cache
from pathlib import Path

#: ``spells.path1``/``path2`` index order, verified against the installed rows
#: (0 Fire Flies, 3 Flying Shards, 4 Twist Fate, 8 Bleed, 9 Banishment).
PATH_LETTERS = 'FAWESDNGBH'
#: ``effect_modifier_bits`` values this module reads by name.
_ENEMIES_ONLY = 262144
_FRIENDLIES_ONLY = 4194304
_DEMON_UNDEAD_ONLY = 8
_MAGIC_ONLY = 16
_SACRED_ONLY = 32768
_ANIMAL_ONLY = 281474976710656
_NO_UNDEAD = 524288
_NO_MINDLESS = 131072
_NO_DEMON = 268435456
_NO_INANIMATE = 536870912
_NO_FLYING = 70368744177664
_ARMOR_PIERCING = 64
_ARMOR_NEGATING = 128
_FIRE = 32
_COLD = 512
_SHOCK = 2048
_POISON = 8192
_MR_NEGATES = 4096 | 16777216 | 17592186044416

#: ``effects_info.number`` -> the battle role this module is willing to script,
#: and the uncalibrated weight that role carries against the others.  An effect
#: that is not in this table is NOT a candidate: teleports, transformations,
#: magic duels, gem alchemy and every "Unknown" row stay out rather than being
#: guessed at.  The weights are an explicit hypothesis, not a measured utility;
#: they only order the rounds the engine was auto-picking anyway.
ROLES = {
    2: ('damage', 1.0), 7: ('damage', 1.0), 24: ('damage', 1.0), 25: ('damage', 1.0),
    32: ('damage', 1.0), 33: ('damage', 1.0), 73: ('damage', 1.0), 74: ('damage', 1.0),
    103: ('damage', 1.0), 104: ('damage', 1.0), 107: ('damage', 1.0), 109: ('damage', 1.0),
    134: ('damage', 1.0), 139: ('damage', 1.0), 142: ('damage', 1.0),
    3: ('debuff', 1.0), 4: ('debuff', 0.8), 11: ('debuff', 1.0), 46: ('debuff', 0.9),
    66: ('debuff', 1.0), 67: ('debuff', 0.9), 96: ('debuff', 0.8), 97: ('debuff', 0.8),
    99: ('debuff', 1.0), 128: ('debuff', 0.9),
    10: ('buff', 0.9), 23: ('buff', 0.9), 17: ('buff', 0.6), 8: ('buff', 0.6),
    13: ('heal', 0.6), 72: ('heal', 0.6),
    1: ('summon', 0.5), 21: ('summon', 0.5), 43: ('summon', 0.5), 68: ('summon', 0.5),
}

#: WHY A BUFF IS NOT ONE ROLE.  Effects 10 ("Bless/Buff (Type I)") and 23
#: ("Bless/Buff (Type II)") are not two spells' worth of meaning -- each is a
#: BITFIELD, and ``effects_spells.raw_argument`` says which buff a spell really
#: grants.  Read straight out of the installed rules database, effect 10 alone
#: carries 50 distinct bits and effect 23 carries 38, and each bit names one
#: coherent family of real spells:
#:
#:   * 10 bit 65536 -> Personal Stoneskin, Stoneskin, Group Stoneskin, Marble
#:     Warriors, Marble Army -- protection, every one of them;
#:   * 10 bit 128 -> Strength of Giants, Gift of Giant Strength, Giant Strength
#:     Warriors, Blood Lust, Rush of Strength -- damage output, every one.
#:
#: Both landed in the same ``('buff', 0.9)`` cell, so survivability and damage
#: output were ranked by one number.  These two tables split them at the BIT,
#: which is where the rules database actually draws the line.  A bit in neither
#: table is UNKNOWN and keeps the plain ``buff`` role rather than being guessed.
#: Evidence for each entry is the spell family the bit is attached to, listed
#: beside it; regenerate with a group-by over ``effects_spells`` joined to
#: ``spells`` on ``record_id``.
_BUFF_DEFENSIVE_BITS = {
    10: {
        2: 'Personal Luck / Luck / Group Luck / Battle Fortune',
        8: 'Air Shield / Arrow Ward / Arrow Fend / Protective Winds',
        16: 'Personal Barkskin / Barkskin / Group Barkskin / Oaken Army',
        32: 'Personal Regeneration / Group Regeneration / Army Regeneration',
        64: 'Temper Armors / Soldiers of Steel / Legions of Steel',
        1024: 'Fire Resistance / Resist Fire / Flame Ward / Fire Fend',
        2048: 'Resist Lightning / Lightning Resistance / Thunder Ward',
        4096: 'Resist Cold / Cold Resistance / Winter Ward / Frost Fend',
        32768: 'Fear-not Sign',
        65536: 'Personal Stoneskin / Stoneskin / Group Stoneskin / Marble Army',
        16777216: 'Invisibility / Infernal Invisibility',
        67108864: 'Resist Magic / Antimagic / Iron Will / Unholy Protection',
        134217728: 'Body Ethereal',
        268435456: 'Personal Ironskin / Ironskin / Group Ironskin / Iron Warriors',
        549755813888: 'Ice Shield / Flying Shield',
        140737488355328: 'Mind Blank / Mirror Mind',
        36028797018963968: 'Protection from Fire',
        72057594037927936: 'Protection from Lightning',
        144115188075855872: 'Protection from Cold',
        288230376151711744: 'Personal Poison Resistance / Poison Ward / Purify Blood',
        2305843009213693952: 'Extra cold immunity',
        4611686018427387904: 'Protection from Poison',
    },
    23: {
        1: 'Twist Fate / Rewrite Fate / Will of the Fates',
        2: 'Invulnerability',
        8: 'Mossbody',
        32: 'Water Shield / Water Ward',
        65536: 'Personal Mistform / Mistform / Fog Warriors / Army of Mist',
        134217728: 'Phoenix Pyre',
        268435456: 'Astral Shield',
        536870912: 'Regrowth / Carrion Growth',
        1073741824: 'Stygian Skin / End of Weakness',
        4398046511104: 'Blur / Group Blur / Blurred Body / Army of Shades',
        8796093022208: 'Displace Body / Displaced Warriors / Gift of Displacement',
    },
}
#: The same bitfields, on the side that buys DAMAGE OUTPUT rather than survival.
#: A spell carrying any of these keeps the plain ``buff`` role even when it also
#: carries a defensive bit, because a mixed grant is not a defensive one:
#: Strength, Barkskin and Regeneration (10, argument 176 = 128|32|16) is an
#: offensive buff that happens to include protection, and Army of Bronze
#: (10, 268435456|128) is Ironskin sold with Giant Strength.
_BUFF_OFFENSIVE_BITS = {
    10: {
        4: 'Eagle Eyes / Trueshot / Eagle-eyed Warriors',
        128: 'Strength of Giants / Giant Strength Warriors / Blood Lust',
        256: 'Touch of Madness / Rage of the Cornered Rat',
        8192: 'Breath of Winter',
        524288: 'Weapons of Sharpness / Steel Slice Warriors',
        8388608: 'Ignite Arrows / Flaming Arrows / Hail of Burning Embers',
        33554432: 'Enlarge / Giant Warriors / Army of Giants',
        281474976710656: 'Battle Fury / Furious Warriors / Fury of the Wild',
        562949953421312: 'Farflight / Farflight Arrows / Greater Farflight',
        1125899906842624: 'Envenom Arrows / Serpent Fang Arrows',
        2251799813685248: 'Earth Shatter Hammers / Earthquake Warriors',
        18014398509481984: 'Shroud of Flying Shards',
    },
    23: {
        4: 'Haste / Quick Roots / Windrunner / Gift of the Hare',
        16: 'Horrible Visage / Nightmare Masks',
        1048576: 'Strength of Gaia',
        2048: 'Soul Vortex',
        16384: 'Charge Body',
        32768: 'Fire Shield',
        16777216: 'Shroud of Bewilderment / Aura of Bewilderment',
        72057594037927936: 'Dance of Ephemeral Swords',
    },
}
#: A defensive buff starts at EXACTLY the weight it carried as a plain buff, so
#: the split can never demote a spell the old table already ranked.  What it
#: adds is a way UP: the pressure gain below, paid only when this fight really
#: is about keeping the force alive.
DEFENSE_BASE_WEIGHT = 0.9
#: What full force-preservation pressure adds to that weight.  The signal is the
#: military lane's own ``battle_severity`` -- engaged share of our whole army x
#: (1 - p_win), the number ``lanes/military.py`` already prices and already
#: passes into this plan -- so a defensive buff outranks an offensive one only
#: in the fights where the lane itself says the army is at stake.
DEFENSE_PRESSURE_GAIN = 0.6
#: An irreplaceable body in this force (``military.key_combat_assets``) is the
#: user's "valuable commander" case, and it stands on its own without a severity
#: reading.  It is a floor on pressure, not an addition to it.
KEY_ASSET_PRESSURE = 0.5
#: Damage-type bits and the ``BaseU`` resistance column that answers each one.
_RESISTANCE = {_FIRE: 'fireres', _COLD: 'coldres', _SHOCK: 'shockres', _POISON: 'poisonres'}
#: A ``BaseU`` resistance of 15 is the rulebook's full immunity.
_FULL_RESISTANCE = 15
#: Protection above this is what armour-piercing is FOR; used only to scale a
#: damage spell's believed effectiveness, never to gate one.
_HEAVY_PROTECTION = 25
#: Magic resistance at which an MR-negated spell is treated as nearly dead.
_HIGH_MAGIC_RESISTANCE = 20


def buff_role(effect_number, argument):
    """``'defense'`` or ``'buff'`` for one bitfield buff, from the bits it grants.

    Defensive ONLY when the argument carries at least one classified defensive
    bit and no classified offensive bit.  An unclassified bit decides nothing,
    so an effect this module has no bit table for (17 Temporary Morale Boost, 8
    Remove Fatigue) stays a plain buff rather than being sorted on a guess.
    """
    argument = _int(argument) or 0
    defensive = _BUFF_DEFENSIVE_BITS.get(_int(effect_number)) or {}
    offensive = _BUFF_OFFENSIVE_BITS.get(_int(effect_number)) or {}
    if any(argument & bit for bit in offensive):
        return 'buff'
    return 'defense' if any(argument & bit for bit in defensive) else 'buff'


def defense_pressure(*, severity=None, key_assets=()):
    """How much this fight is about survival, in [0, 1], from the lane's own numbers.

    ``severity`` is ``combat_magic_plans.variants``' battle severity -- engaged
    share of our whole army x (1 - p_win).  ``key_assets`` is that call's
    irreplaceable-body evidence.  NO READING IS ZERO PRESSURE, never an
    assumption of safety: an unpriced battle simply leaves defensive buffs at
    the weight they already had.
    """
    pressure = 0.0
    if type(severity) is float and 0.0 <= severity <= 1.0:
        pressure = severity
    if key_assets:
        pressure = max(pressure, KEY_ASSET_PRESSURE)
    return pressure


def defense_weight(pressure):
    """The weight one defensive buff carries at this much preservation pressure."""
    return DEFENSE_BASE_WEIGHT + DEFENSE_PRESSURE_GAIN * max(0.0, min(1.0, pressure))


def _int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=4)
def _catalogue(db, mtime, size):
    """Every non-ritual spell row with a role this module can script.

    Cached on the database's own identity, so a rebuilt rules file is re-read
    rather than served stale.
    """
    rows = {}
    with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
        try:
            spells = conn.execute(
                'SELECT id, name, school, researchlevel, path1, pathlevel1, path2, '
                'pathlevel2, gemcost, fatiguecost FROM spells').fetchall()
            effects = conn.execute(
                'SELECT record_id, effect_number, ritual, raw_argument, modifiers_mask, '
                'area_base, area_per_level, area_battlefield_pct FROM effects_spells').fetchall()
        except sqlite3.Error:
            return ()
    by_spell = {}
    for record, number, ritual, argument, mask, area, per_level, pct in effects:
        by_spell.setdefault(_int(record), []).append(
            (_int(number), _int(ritual) or 0, _int(argument) or 0, _int(mask) or 0,
             _int(area) or 0, _int(per_level) or 0, _int(pct) or 0))
    for spell_id, name, school, level, path1, level1, path2, level2, gem, fatigue in spells:
        spell_id, school, level = _int(spell_id), _int(school), _int(level)
        path1, level1 = _int(path1), _int(level1) or 0
        path2, level2 = _int(path2), _int(level2) or 0
        if spell_id is None or school is None or level is None or school < 0 or level < 0:
            continue
        if path1 is None or not 0 <= path1 < len(PATH_LETTERS):
            continue
        records = by_spell.get(spell_id)
        if not records or any(record[1] for record in records):
            continue  # a ritual, or an effect record this database cannot produce
        number, _, argument, mask, area, per_level, pct = records[0]
        role = ROLES.get(number)
        if role is None or len(records) != 1:
            # No declared battle role, or a multi-effect spell whose combined
            # profile is not one this module can reason about.  UNKNOWN, refused.
            continue
        battlefield = pct >= 100
        if battlefield and not (mask & _ENEMIES_ONLY or mask & _FRIENDLIES_ONLY):
            # Earthquake / Iron Bane: a battlefield-wide effect with neither
            # side-restriction bit lands on OUR line too (PR #1459).
            continue
        if role[0] in ('damage', 'debuff') and mask & _FRIENDLIES_ONLY:
            continue
        role_name, role_weight = role
        if role_name == 'buff':
            # Effects 10 and 23 are bitfields, so the role lives in the
            # ARGUMENT, not in the effect number alone.
            role_name = buff_role(number, argument)
            if role_name == 'defense':
                role_weight = DEFENSE_BASE_WEIGHT
        paths = {PATH_LETTERS[path1]: level1}
        if path2 is not None and 0 <= path2 < len(PATH_LETTERS) and level2 > 0:
            paths[PATH_LETTERS[path2]] = level2
        rows[spell_id] = dict(
            spell_id=spell_id, name=(name or '').strip(), school=school, level=level,
            paths=paths, gem_cost=max(0, _int(gem) or 0), fatigue_cost=max(0, _int(fatigue) or 0),
            effect_number=number, role=role_name, role_weight=role_weight, strength=argument,
            mask=mask, area_base=area, area_per_level=per_level, battlefield=battlefield)
    return tuple(rows[key] for key in sorted(rows))


def catalogue(db):
    path = Path(db).resolve()
    stat = path.stat()
    return _catalogue(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=64)
def _unit_facts(db, mtime, size, type_ids):
    """Per-type composition facts, read from ``BaseU``; unknown types are dropped."""
    if not type_ids:
        return {}
    placeholders = ','.join('?' for _ in type_ids)
    columns = ('undead', 'demon', 'magicbeing', 'inanimate', 'animal', 'holy', 'mind',
               'flying', 'size', 'prot', 'mr', 'fireres', 'coldres', 'shockres', 'poisonres')
    try:
        with sqlite3.connect(Path(db).resolve().as_uri() + '?mode=ro', uri=True) as conn:
            rows = conn.execute(
                f"SELECT id, {', '.join(columns)} FROM BaseU WHERE id IN ({placeholders})",
                [str(i) for i in type_ids]).fetchall()
    except (OSError, sqlite3.Error):
        return {}
    return {_int(row[0]): {name: _int(value) or 0 for name, value in zip(columns, row[1:])}
            for row in rows if _int(row[0]) is not None}


def force_profile(db, composition):
    """Shares and averages of one believed force, from ``{type_id: count}``.

    ``composition`` is exactly the shape ``belief_national_garrison.composition``
    already holds for the enemy and that our own army rows produce for us.  An
    empty or unreadable composition returns ``None`` -- NO BELIEF, which makes
    every composition multiplier below 1.0 rather than a guess.
    """
    counts = {}
    for type_id, count in (composition or {}).items():
        type_id, count = _int(type_id), _int(count)
        if type_id is not None and count is not None and count > 0:
            counts[type_id] = counts.get(type_id, 0) + count
    if not counts:
        return None
    path = Path(db).resolve()
    stat = path.stat()
    facts = _unit_facts(str(path), stat.st_mtime_ns, stat.st_size,
                        tuple(sorted(counts)))
    known = {t: c for t, c in counts.items() if t in facts}
    total = sum(known.values())
    if not total:
        return None
    def share(flag):
        return sum(c for t, c in known.items() if facts[t][flag]) / total
    def mean(field):
        return sum(facts[t][field] * c for t, c in known.items()) / total
    return dict(count=sum(counts.values()), known=total,
                undead=share('undead'), demon=share('demon'), magicbeing=share('magicbeing'),
                inanimate=share('inanimate'), animal=share('animal'), sacred=share('holy'),
                mindless=share('mind'), flying=share('flying'),
                protection=mean('prot'), magic_resistance=mean('mr'), size=mean('size'),
                fireres=mean('fireres'), coldres=mean('coldres'),
                shockres=mean('shockres'), poisonres=mean('poisonres'))


def _clamp(value, ceiling):
    return max(0.0, min(1.0, value / ceiling)) if ceiling else 0.0


def effectiveness(spell, target):
    """How much of this spell survives the force it is aimed at, in [0, 1].

    ``target`` is a ``force_profile`` of the side the spell lands on -- the
    believed enemy for damage and debuffs, our own assembled army for buffs.
    ``None`` is no belief: every multiplier stays 1.0, so an unobserved enemy
    neither promotes nor demotes a spell.
    """
    if target is None:
        return 1.0
    mask, factor = spell['mask'], 1.0
    if mask & _DEMON_UNDEAD_ONLY:
        factor *= min(1.0, target['undead'] + target['demon'])
    if mask & _MAGIC_ONLY:
        factor *= target['magicbeing']
    if mask & _SACRED_ONLY:
        factor *= target['sacred']
    if mask & _ANIMAL_ONLY:
        factor *= target['animal']
    if mask & _NO_UNDEAD:
        factor *= 1.0 - target['undead']
    if mask & _NO_MINDLESS:
        factor *= 1.0 - target['mindless']
    if mask & _NO_DEMON:
        factor *= 1.0 - target['demon']
    if mask & _NO_INANIMATE:
        factor *= 1.0 - target['inanimate']
    if mask & _NO_FLYING:
        factor *= 1.0 - target['flying']
    for bit, column in _RESISTANCE.items():
        if mask & bit:
            factor *= 1.0 - _clamp(target[column], _FULL_RESISTANCE)
    if mask & _MR_NEGATES:
        factor *= 1.0 - _clamp(target['magic_resistance'], _HIGH_MAGIC_RESISTANCE)
    if spell['role'] == 'damage' and not mask & _ARMOR_NEGATING:
        # `BaseU.prot` is NATURAL protection: a Living Statue's stone hide, not
        # the armour a soldier wears.  So this term answers "is this thing hard
        # to hurt by nature", and says nothing about worn armour, which the
        # composition belief does not carry.
        ceiling = _HEAVY_PROTECTION * (2 if mask & _ARMOR_PIERCING else 1)
        factor *= 1.0 - _clamp(target['protection'], ceiling)
    # The rulebook's own "x2/x3 against" effects, paid only for the share of the
    # target force that actually carries the trait.
    bonus = {24: ('undead', 1.0), 25: ('undead', 2.0), 107: ('demon', 1.0),
             73: ('magicbeing', 1.0)}.get(spell['effect_number'])
    if bonus is not None:
        trait, extra = bonus
        value = target[trait] + (target['demon'] if trait == 'undead' else 0.0)
        factor *= 1.0 + extra * min(1.0, value)
    return max(0.0, factor)


def value(spell, *, caster_paths, own_soldiers, own_profile, enemy_profile, enemy_force,
          pressure=0.0):
    """Uncalibrated worth of one scripted round of this spell in THIS battle.

    The two terms the caller really knows: how many bodies the spell can reach
    (our assembled soldiers for a buff, the believed enemy count for a damage or
    debuff spell), and how much of it survives that force's composition.

    ``pressure`` is the force-preservation reading from ``defense_pressure``.  It
    moves DEFENSIVE buffs only, and only upward: at zero pressure a defensive
    buff is worth exactly what it was worth before the role existed.
    """
    level = max(caster_paths.get(letter, 0) for letter in spell['paths']) if spell['paths'] else 0
    reach = spell['area_base'] + spell['area_per_level'] * level
    weight = (defense_weight(pressure) if spell['role'] == 'defense'
              else spell['role_weight'])
    if spell['role'] in ('damage', 'debuff'):
        targets = enemy_force if enemy_force is not None else (
            enemy_profile['count'] if enemy_profile else 1)
        aimed_at = enemy_profile
    else:
        targets = own_soldiers
        aimed_at = own_profile
    reached = targets if spell['battlefield'] else min(targets, max(1, reach))
    return weight * max(0, reached) * effectiveness(spell, aimed_at)


def reachable(db, *, research_levels, caster_paths, carried_gems=None):
    """Spells this ONE caster can cast right now: research, paths and gems all met.

    ``research_levels`` is ``research_state.observed_levels`` -- school index to
    level.  ``caster_paths`` is that caster's effective path vector.
    ``carried_gems`` is what he is PROVED to be carrying (``None`` = unknown, so
    every gem-costing spell stands down rather than being assumed funded).
    """
    gems = carried_gems or {}
    result = []
    for spell in catalogue(db):
        if research_levels.get(spell['school'], -1) < spell['level']:
            continue
        if any(caster_paths.get(letter, 0) < need for letter, need in spell['paths'].items()):
            continue
        if spell['gem_cost']:
            letter = next(iter(spell['paths']))
            if gems.get(letter, 0) < spell['gem_cost']:
                continue
        result.append(spell)
    return result


def ranked(db, *, research_levels, caster_paths, carried_gems=None, own_soldiers=0,
           own_profile=None, enemy_profile=None, enemy_force=None, limit=8,
           pressure=0.0):
    """The best ``limit`` currently-castable spells for this caster and this fight.

    ORDERED BY VALUE PER POINT OF FATIGUE, not by raw value.  The scarce budget
    is not the five round slots -- it is the fatigue a caster can spend before
    he falls unconscious, and THAT is what really emptied slots three and four
    in the real games: the three agenda buffs a Master Smith casts (Summon
    Earthpower 20, Strength of Giants 20, Temper Armors 30) already spend 70 of
    the 89 he has, and the next agenda candidate costs 40 or 60.  Sorting by
    raw value would buy the same dead end from a bigger list; sorting by value
    per fatigue point is the greedy answer to the budget that actually binds.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError('nonnegative spell repertoire limit required')
    scored = []
    for spell in reachable(db, research_levels=research_levels, caster_paths=caster_paths,
                           carried_gems=carried_gems):
        worth = value(spell, caster_paths=caster_paths, own_soldiers=own_soldiers,
                      own_profile=own_profile, enemy_profile=enemy_profile,
                      enemy_force=enemy_force, pressure=pressure)
        if worth > 0:
            scored.append((worth / (1 + spell['fatigue_cost']), worth, spell))
    scored.sort(key=lambda row: (-row[0], -row[1], row[2]['spell_id']))
    return [dict(spell, repertoire_value=worth, repertoire_efficiency=rate)
            for rate, worth, spell in scored[:limit]]
