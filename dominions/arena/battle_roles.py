"""Research battle roles anchored to province ownership at turn start."""


def assign(*, province, turn, ownership_rows, participants):
    """Participants are observed fighting nations, not every nation in a province.

    Ownership rows must describe the requested turn's starting state. The
    caller performs any source turn-index conversion explicitly. Later captures
    and event-local owner changes never overwrite this role anchor.
    """
    matches = [r for r in ownership_rows if r['province_id'] == province and r['turn'] == turn]
    if len(matches) != 1:
        raise ValueError('one unambiguous turn-start province owner required')
    owner = matches[0].get('owner')
    nations = set(participants)
    if type(owner) is not int or owner < 0:
        raise ValueError('known nonnegative owner required; zero denotes independents')
    if not nations or any(type(n) is not int or n < 0 for n in nations):
        raise ValueError('explicit participating nations required')
    return dict(province=province, turn=turn, defender=owner,
                defender_present=owner in nations, attackers=sorted(nations - {owner}),
                roles={n: 'defender' if n == owner else 'attacker' for n in sorted(nations)},
                basis='province owner at beginning of turn',
                binary_compatible=owner in nations and len(nations) == 2)


def ownership_screen(*, start_owner, transitions, complete):
    """Screen an ordered, single-game/province/turn ownership event stream.

    End snapshots alone cannot reveal capture-and-recapture. Callers must assert
    event-stream completeness separately; unknown completeness cannot pass.
    Transitions contain explicit owner_before and owner_after, including holds.
    """
    if type(start_owner) is not int or start_owner < 0:
        raise ValueError('known turn-start owner required')
    if type(complete) is not bool:
        raise ValueError('explicit event completeness required')
    owner = start_owner
    changes = 0
    for event in transitions:
        before, after = event.get('owner_before'), event.get('owner_after')
        if any(type(value) is not int or value < 0 for value in (before, after)):
            return dict(eligible=False, reason='unknown_ownership_transition', changes=changes)
        if before != owner:
            return dict(eligible=False, reason='discontinuous_ownership_history', changes=changes)
        changes += before != after
        owner = after
    if changes > 1:
        return dict(eligible=False, reason='multiple_ownership_changes', changes=changes)
    if not complete:
        return dict(eligible=False, reason='incomplete_ownership_history', changes=changes)
    return dict(eligible=True, reason=None, changes=changes)
