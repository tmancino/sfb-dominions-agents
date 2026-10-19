"""Is this unit type MINDLESS?  Read the morale, because there is no flag.

Dominions 6 manual, *Unit classes* (p.70): "Mindless units have 50 morale and
will never rout as long they their is a suitable commander present to lead them
... Mindless units cannot be in the same squad as non-mindless units."  The
illwiki attribute table states the derivation outright: "Mindless - This
creature is mindless. Its' morale is 50 ... **Any creature with it's morale set
to 50 is considered 'Mindless'**" (`documents/corpus/web_101c16b6.txt`).

That derivation matters because the installed `BaseU` table has NO mindless
column.  It carries a `mind` column, but that column is EMPTY for all 4,091
rows, so `agent/siege_assessment.force_work` was reading `flag('mind')` and
getting False for every unit in the game -- the manual's "Mindless units are
only worth 1/8th of calculated value" repair rule could never fire.  There is
also a `nomindless` column, but it lives on `BaseI` and marks the six ITEMS a
mindless unit may not wear, not the units themselves.

311 of the 4,091 unit types read morale 50: constructs, statues, vine men and
the mindless undead.  Seven of them carry magic paths (Golem 471 S2, the
colossi, Onyx Oracle, Elephant Idol) -- every one a mindless construct, which
is exactly why a path on such a chassis must not be mistaken for a mage.
"""

#: The morale value Dominions 6 gives every mindless unit, and gives nothing else.
MINDLESS_MORALE = 50.0


def mindless(row) -> bool:
    """True when this unit-type record reads the mindless morale.

    `row` is any mapping carrying BaseU's `mor` field: a `sqlite3.Row` converted
    to a dict, or the numeric `RoleBook.facts` record.  An unreadable or absent
    morale is NOT mindless -- absence of evidence never asserts the class.
    """
    try:
        return float(row.get("mor") or 0) == MINDLESS_MORALE
    except (AttributeError, TypeError, ValueError):
        return False
