"""Current scout-text army hypothesis; named mix is estimated, not decoded counts."""
import re
from collections import defaultdict
from functools import lru_cache


def estimate(province, turn, unit_names, partial_report):
    reports = [r for r in province.get('scout_message_reports', []) if r.get('turn') == turn]
    parsed = []
    for report in reports:
        text = report.get('text', '')
        match = re.search(r'contains about ([\d,]+) enemy units\b', text, re.I)
        scope = 'province_army'
        if match is None:
            match = re.search(r'besieging enemy army is about ([\d,]+) units large\b', text, re.I)
            scope = 'besieging_army'
        if match:
            parsed.append((int(match[1].replace(',', '')), text, scope))
    if len(parsed) != 1:
        return None
    total, text, scope = parsed[0]
    # Named officers describe command, not a proportional share of the army.
    parts = re.split(r'\bThe army (?:appears to be|is) commanded by\b', text, maxsplit=1, flags=re.I)
    troop_text = parts[0]
    commander_text = parts[1].strip() if len(parts) > 1 else None
    names = _matched_names(troop_text, tuple((unit_names or {}).items()))
    selected = set()
    ambiguous = []
    for name, ids in names.items():
        matched = [tid for tid in ids if str(tid) in partial_report or tid in partial_report]
        if len(matched) == 1:
            selected.add(matched[0])
        elif len(ids) == 1:
            selected.add(ids[0])
        else:
            ambiguous.append(name)
    # Text supplies a total, not proportions. Equal mix is explicitly hypothetical.
    # An unresolved named component must not transfer its entire population to
    # a resolved expensive unit (e.g. Knights plus ambiguous Militias).
    types = sorted(selected) + [28] * len(ambiguous)
    types = types or [28]
    counts = defaultdict(int)
    for i, tid in enumerate(types):
        counts[tid] += total // len(types) + (i < total % len(types))
    return dict(reported_total=total, type_counts={t:n for t,n in counts.items() if n},
                text=text, turn=turn, ambiguous_names=ambiguous,
                commander_description=commander_text,
                commander_scope='named officers retained separately; counts and type IDs unresolved',
                basis='current scout approximate total; equal named-type mixture; ambiguous IDs use matching partial-report type when unique; unresolved mixture uses light-infantry proxy',
                army_scope=scope, pd_overlap_unknown=scope == 'province_army')


@lru_cache(maxsize=128)
def _matched_names(text, unit_names):
    names = defaultdict(list)
    for tid, name in unit_names:
        plural = (name[:-3] + 'men' if name.lower().endswith('man') else
                  name[:-1] + 'ies' if name.lower().endswith('y') else name + 's')
        if any(re.search(r'\b' + re.escape(n) + r'\b', text, re.I) for n in (name, plural)):
            names[name].append(int(tid))
    return dict(names)
