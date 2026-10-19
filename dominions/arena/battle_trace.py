"""Lossless-source-indexed offline battle events, never pre-action observations."""
import hashlib
import re
from collections import Counter

from dominions.arena.battle_labels import extract

_EXECUTE = re.compile(r'^executeorder: (.+) \(unr (\d+), hp (-?\d+), lnr (\d+) \[(-?\d+),(-?\d+)\]\) \((\d+)\) preparing (-?\d+), order (-?\d+)$')
_TEMP = re.compile(r'^newtempunit: (.+) \(unr (\d+), hp (-?\d+), lnr (\d+) \[(-?\d+),(-?\d+)\]\) got placed at (-?\d+),(-?\d+) \((-?\d+)\)$')
_CAST = re.compile(r'^castspell: cnr(\d+) spl(\d+) \((.+)\) vis(-?\d+) x(-?\d+) y(-?\d+) spldmg(-?\d+)$')
_DAMAGE = re.compile(r'^Damage roll (-?\d+)\+(-?\d+) vs prot roll of (-?\d+)\+(-?\d+) of (.+) = (-?\d+) points of damage$')
_MORALE = re.compile(r'^Squad (\d+) \((.+)\) has (-?\d+) morale problems \(ss (\d+)/(\d+), limit (-?\d+), sm (-?\d+)\) round (\d+)$')
_TICK = re.compile(r'^TickBattle (\d+) \+(\d+) \(bcs (-?\d+)\)$')
_FIRE = re.compile(r'^order_fire2 (.+) \((\d+)\): = x(-?\d+) y(-?\d+) \(s(-?\d+)\) batmelee (-?\d+)$')
_TARGET_PROBE = re.compile(r'^gettarget player (-?\d+) targtype (-?\d+) unr (\d+) mode (-?\d+) = (-?\d+) \(quick\)$')
_TARGET = re.compile(r"^gettarget player (-?\d+) '(.+)' targtype (-?\d+) unr (.+) \((\d+)\) eu (.+) \((-?\d+)\) mode (-?\d+) range (-?\d+)$")
_SCALES = re.compile(r'^initbattle scales: ((?:-?\d+ ){5}-?\d+)$')


def parse(raw, province):
    """Extract timestamp-by-line events inside one completed native battle.

    Native unr/cnr numbers are distinct identity namespaces; no persistent-unit
    mapping is inferred. Line order is not asserted to be a turn or battle round.
    All unparsed lines remain addressable in the hashed original byte source.
    """
    text = raw.decode('utf-8', errors='replace')
    matches = [r for r in extract(text) if r['province'] == province]
    if len(matches) != 1:
        raise ValueError('unique completed province battle required')
    battle = matches[0]
    events = []
    native_tick = tick_source_line = None
    clock_lines = 0
    unparsed = Counter()
    lines = text.splitlines()
    for number in range(battle['start_line'], battle['winner_line'] + 1):
        line = lines[number-1]
        event = None
        if match := _TICK.fullmatch(line):
            native_tick, tick_source_line = int(match[1]), number
            clock_lines += 1
            continue
        if line.startswith('TickBattle '):
            native_tick = tick_source_line = None
        if match := _EXECUTE.fullmatch(line):
            name, unit, hp, location, x, y, repeated, preparing, order = match.groups()
            if int(location) != province or unit != repeated:
                raise ValueError('execution event identity or province mismatch')
            event = dict(kind='execute_order', name=name, native_unit_number=int(unit),
                         hp=int(hp), x=int(x), y=int(y), preparing_code=int(preparing),
                         order_code=int(order))
        elif match := _TEMP.fullmatch(line):
            name, unit, hp, location, x, y, placed_x, placed_y, code = match.groups()
            if int(location) != province:
                raise ValueError('temporary unit province mismatch')
            event = dict(kind='temporary_unit_created', name=name,
                         native_unit_number=int(unit), hp=int(hp), x=int(x), y=int(y),
                         placed_x=int(placed_x), placed_y=int(placed_y),
                         raw_placement_code=int(code), side_known=False,
                         type_id_known=False, source_spell_known=False)
        elif match := _CAST.fullmatch(line):
            commander, spell, name, vis, x, y, damage = match.groups()
            event = dict(kind='cast_spell', native_commander_number=int(commander),
                         spell_id=int(spell), spell_name=name, raw_vis=int(vis),
                         x=int(x), y=int(y), raw_spell_damage=int(damage))
            # Preserve a directly adjacent, spell-matched declaration only.
            # Personal names alone never establish a persistent unit identity.
            suffix = ' casts ' + name
            previous = lines[number - 2] if number > battle['start_line'] else ''
            if previous.endswith(suffix) and len(previous) > len(suffix):
                event.update(caster_reported_name=previous[:-len(suffix)],
                             caster_name_source_line=number - 1,
                             caster_name_raw_line=previous)
        elif match := _DAMAGE.fullmatch(line):
            base, roll, protection, protection_roll, name, damage = match.groups()
            event = dict(kind='damage_roll', raw_attack_base=int(base),
                         raw_attack_roll=int(roll), raw_protection_base=int(protection),
                         raw_protection_roll=int(protection_roll), target_name=name,
                         damage=int(damage), target_identity_known=False)
        elif match := _MORALE.fullmatch(line):
            squad, name, problems, current, initial, limit, morale, round_number = match.groups()
            event = dict(kind='squad_morale', native_squad_number=int(squad), name=name,
                         raw_problems=int(problems), raw_current_size=int(current),
                         raw_initial_size=int(initial), raw_limit=int(limit),
                         raw_squad_morale=int(morale), reported_round=int(round_number))
        elif match := _FIRE.fullmatch(line):
            name, actor, x, y, raw_s, melee = match.groups()
            event = dict(kind='ranged_order', actor_name=name,
                         native_actor_number=int(actor), x=int(x), y=int(y),
                         raw_s=int(raw_s), raw_batmelee=int(melee),
                         persistent_identity_known=False, hit_known=False)
        elif match := _TARGET_PROBE.fullmatch(line):
            player, target_type, actor_id, mode, result = match.groups()
            event = dict(kind='target_probe', reported_player=int(player),
                         raw_target_type=int(target_type), native_actor_number=int(actor_id),
                         raw_mode=int(mode), raw_result=int(result),
                         persistent_identity_known=False)
        elif match := _TARGET.fullmatch(line):
            player, weapon, target_type, actor, actor_id, target, target_id, mode, distance = match.groups()
            target_number = int(target_id)
            if (target_number < 0 and (target_number != -1 or target != 'no unit')
                    or target_number >= 0 and target == 'no unit'):
                raise ValueError('inconsistent target identity sentinel')
            event = dict(kind='target_selection', reported_player=int(player),
                         weapon_name=weapon, raw_target_type=int(target_type),
                         actor_name=actor, native_actor_number=int(actor_id),
                         target_name=target, native_target_number=None if target_number == -1 else target_number,
                         target_present=target_number >= 0,
                         raw_mode=int(mode), raw_range=int(distance),
                         persistent_identity_known=False)
        elif match := _SCALES.fullmatch(line):
            event = dict(kind='initial_scales', raw_axis_values=[int(v) for v in match[1].split()])
        if event is not None:
            events.append({**event, 'line': number, 'raw_line': line,
                           'native_tick': native_tick, 'tick_source_line': tick_source_line})
        else:
            unparsed[line.strip().split(' ',1)[0] if line.strip() else '<blank>'] += 1
    return {'source_sha256': hashlib.sha256(raw).hexdigest(), 'source_bytes': len(raw),
            'battle': battle, 'events': events, 'parsed_lines': len(events),
            'clock_lines': clock_lines, 'unparsed_lines': sum(unparsed.values()), 'unparsed_prefix_counts': dict(unparsed),
            'visibility': 'post-host teacher trace only', 'training_ready': False,
            'scope': 'Partial semantic extraction; full raw source must be retained. Native identities, scales axes and event time require further validation.'}


def identity_overlap(parsed, combatants):
    """Diagnose numeric overlap without asserting a native/persistent ID join.

    Pass a complete independently decoded roster, including mounts and generated
    units when available. Missing execution events do not imply death or absence.
    Commander casting numbers are deliberately excluded from this comparison.
    """
    executed = {e['native_unit_number'] for e in parsed['events']
                if e['kind'] == 'execute_order'}
    groups = {}
    seen = set()
    for unit in combatants:
        identity = unit['instance_id']
        if type(identity) is not int or identity in seen:
            raise ValueError('unique integer persistent identities required')
        seen.add(identity)
        for field in ('is_mount', 'is_commander'):
            if type(unit.get(field)) is not bool:
                raise ValueError('explicit mount and commander classification required')
        role = 'mount' if unit['is_mount'] else ('commander' if unit['is_commander'] else 'soldier')
        counts = groups.setdefault(role, {'roster_count': 0, 'numeric_overlap': 0, 'missing_ids': []})
        counts['roster_count'] += 1
        counts['numeric_overlap'] += identity in executed
        if identity not in executed:
            counts['missing_ids'].append(identity)
    for counts in groups.values():
        counts['missing_ids'].sort()
    return {'source_sha256': parsed['source_sha256'], 'groups': groups,
            'execution_identity_count': len(executed), 'roster_count': len(seen),
            'unmatched_execution_ids': sorted(executed - seen),
            'identity_join_verified': False, 'training_ready': False,
            'scope': 'Numeric overlap only; roster completeness and native identity mapping require separate validation. Missing events are not casualties.'}
