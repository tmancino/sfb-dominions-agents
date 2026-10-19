"""Public base research eligibility, distinct from effective output and casting.

Missing columns are unknown; blank values in present columns mean zero in this
public gamedata format. These facts do not establish current instance output,
recruitability, laboratory access, or Divine Insight capacity.
"""

import sqlite3
from pathlib import Path

PATHS = ("F", "A", "W", "E", "S", "D", "N", "G", "B")
EXCEPTIONS = (
    "fixedresearch",
    "slothresearch",
    "drainimmune",
    "magicimmune",
    "divineins",
    "inspiringres",
    "researchwithoutmagic",
)


def load_research_rules(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        columns = {row[1] for row in db.execute("PRAGMA table_info(BaseU)")}
        wanted = ("id", "name") + PATHS + ("researchbonus",) + EXCEPTIONS
        selected = [name for name in wanted if name in columns]
        if not {"id", "name"} <= columns:
            raise ValueError("research rules require BaseU id and name")
        result = {}
        for row in db.execute(
            "SELECT " + ",".join('"' + n + '"' for n in selected) + " FROM BaseU"
        ):

            def number(name):
                if name not in columns:
                    return None
                value = row[name]
                if value in (None, ""):
                    return 0
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return None

            try:
                uid = int(row["id"])
            except (TypeError, ValueError):
                continue
            paths = {p: number(p) for p in PATHS if (number(p) or 0) > 0}
            rules = {name: number(name) for name in EXCEPTIONS}
            if not paths and not any(
                (rules[k] or 0) > 0 for k in ("fixedresearch", "researchwithoutmagic")
            ):
                continue
            result[uid] = dict(
                name=row["name"],
                paths=paths,
                research_bonus=number("researchbonus"),
                is_spellcaster=bool(paths),
                research_rules=rules,
                unknown_fields=[
                    n for n in PATHS + ("researchbonus",) + EXCEPTIONS if number(n) is None
                ],
            )
        return result
    finally:
        db.close()
