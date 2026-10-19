"""Partial native 6.36 record flags corroborated by explicit injury events.

Limp: 15 transitions across eight development source games, plus two endurance
mounts. Chest wound: 16 transitions across seven source games. Other afflictions
are not decoded. Byte7 bit0 is an experimental march-risk indicator supported
by two-source flag-clearing interventions, not an identified UI affliction. Absence of these bits is not a healthy or march-fit finding.
"""


def read(record):
    """Caller supplies an independently identified 173-byte native unit record.

    This reader does not locate records, establish build identity, infer injury
    severity, or estimate march death probability. Flags must be read separately
    for rider and mount. No input mutation.
    """
    if len(record) != 173:
        raise ValueError('requires one complete 173-byte unit record')
    return {'limp': bool(record[6] & 0x04),
            'chest_wound': bool(record[6] & 0x80),
            'experimental_march_risk': bool(record[7] & 0x01),
            'march_risk_basis': 'native6.36 byte7 bit0; two-source intervention; semantics and mortality rate unverified',
            'complete': False,
            'scope': 'partial observed flags; march fitness and other injuries unknown'}
