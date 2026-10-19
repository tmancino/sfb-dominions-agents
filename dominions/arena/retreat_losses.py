"""Explicit retreat-phase deaths; battle attribution remains unverified."""
import re

_PATTERN = re.compile(
    r'^\s*flee: broken alone unit (.+) \(unr (\d+), hp (-?\d+), lnr (-?\d+)\) has been killed$')


def events(log):
    """Do not assign these post-battle events to the last battle in the log.

    Engine references need a verified identity join. Negative locations are
    resolver states, not province IDs. Positive HP before this kill is valid.
    """
    rows = []
    for number, line in enumerate(log.splitlines(), 1):
        match = _PATTERN.fullmatch(line)
        if match:
            rows.append(dict(line=number, name=match[1], engine_unit_ref=int(match[2]),
                             hp_before_kill=int(match[3]), resolver_location=int(match[4]),
                             province=None, instance_id=None, training_ready=False,
                             visibility='teacher_only', cause='retreat_death',
                             basis='explicit engine flee killed event; identity and battle unverified'))
    return rows


def participant_candidates(log, battles, names):
    """Join only references occurring once across all stored battles this turn.

    Still candidate evidence: this does not establish reference stability across
    the retreat phase or resolve contradictory post-host survival.
    """
    rows = events(log)
    for row in rows:
        matches = [(battle, unit) for battle in battles for unit in battle.units
                   if unit.instance_id == row['engine_unit_ref']]
        if len(matches) != 1:
            continue
        battle, unit = matches[0]
        allowed = {names.get(unit.type_id)}
        for commander in battle.commanders:
            if commander.instance_id == unit.instance_id:
                allowed.add(commander.name)
                if names.get(unit.type_id):
                    allowed.add(f'{commander.name} the {names[unit.type_id]}')
        if row['name'] not in allowed:
            continue
        row.update(province=battle.province, instance_id=unit.instance_id,
                   nation=unit.nation, type_id=unit.type_id,
                   identity_basis='unique reference across stored turn battles and matching name; candidate')
    return rows


def deployed_candidates(log, battles, names, deployment):
    """Own submitted-party subset; caller must reconcile post-host survival."""
    rows = []
    for event in participant_candidates(log, battles, names):
        key = (event.get('instance_id'), event.get('nation'), event.get('type_id'))
        matches = [u for u in deployment['units']
                   if (u.get('instance_id'), u.get('nation'), u.get('type_id')) == key]
        if event['instance_id'] is not None and len(matches) == 1:
            rows.append({**event, 'participant_kind': 'persistent_roster_candidate',
                         'deployment_basis': 'unique matching pre-visible submitted party member'})
    return rows
