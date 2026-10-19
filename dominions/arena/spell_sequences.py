"""Offline observed invocation sequences; never proof of submitted spell scripts."""


def observed_sequences(events):
    """Group attributable casts by persistent caster within one debug source.

    Input must come from one hash-verified debug capture. Unknown/generated
    casters are counted separately: local refs alone do not identify them.
    Source-line ordering preserves repeated spells, including same-tick casts.
    """
    groups = {}
    unresolved = 0
    seen = set()
    for event in events:
        key = (event['start_line'], event['line'])
        if key in seen:
            raise ValueError('duplicate spell invocation source line')
        seen.add(key)
        if (event.get('participant_kind') != 'persistent_roster_candidate'
                or any(event.get(k) is None for k in ('instance_id', 'nation', 'type_id'))):
            unresolved += 1
            continue
        caster = (event['province'], event['start_line'], event['nation'],
                  event['instance_id'], event['type_id'])
        groups.setdefault(caster, []).append(event)
    rows = []
    for caster, casts in sorted(groups.items()):
        province, start, nation, instance, unit_type = caster
        rows.append(dict(province=province, start_line=start, nation=nation,
                         instance_id=instance, type_id=unit_type,
                         casts=[{k: e.get(k) for k in ('line', 'battle_tick', 'spell_id', 'spell_name')}
                                for e in sorted(casts, key=lambda e: e['line'])]))
    return dict(sequences=rows, unresolved_invocations=unresolved,
                visibility='teacher_only', submitted_sequence_verified=False,
                effect_verified=False, training_ready=False,
                limitations=['single debug source required', 'ticks are not combat rounds',
                             'invocations do not prove scripted choices or successful effects'])
