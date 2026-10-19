"""Teacher-only arrival targets; participant absence does not establish death."""


def targets(participation):
    """Separate intended-force arrival from subsequent battle outcomes.

    Requires participation evidence from a unique verified target battle. Extra
    participants do not invalidate arrival of the intended force. Identity/type
    ambiguity prevents a binary arrival label.
    """
    ambiguous = participation['type_mismatches'] or participation['duplicate_ids']
    missing = list(participation['missing_unknown'])
    return {
        'schema': 'intended_force_arrival_v1',
        'all_intended_participants_observed': None if ambiguous else not bool(missing),
        'missing_ids': missing,
        'march_deaths': None,
        'visibility': 'teacher_only',
        'basis': 'unique target battle participant identities; absence cause unknown',
        'scope': 'conditional on an observed target battle; not all attempted marches',
    }
