"""Experimental public BaseU descriptors; not effective battle statistics."""
import math
import sqlite3
from collections import Counter
from pathlib import Path

from dominions.arena.national_outcome import strategic_features

FIELDS = ('size','hp','prot','mr','mor','str','att','def','prec','enc','ap')
SCHEMA = 'experimental_public_base_descriptors_v1'


def load(db):
    with sqlite3.connect(f'{Path(db).resolve().as_uri()}?mode=ro',uri=True) as con:
        rows = con.execute('SELECT id,' + ','.join('"'+k+'"' for k in FIELDS) + ' FROM BaseU')
        result = {}
        for row in rows:
            values = {}
            for key, raw in zip(FIELDS,row[1:],strict=True):
                try:
                    number = float(raw)
                except (ValueError,TypeError):
                    continue
                if math.isfinite(number):
                    values[key] = number
            result[int(row[0])] = values
    return result


def features(inputs, rules):
    """Aggregate raw public attributes with explicit missing counts.

    BaseU prot is not asserted to include armor; weapons, magic, equipment, bless,
    formation and effective modifiers remain unrepresented. Enemy features use
    only the visible report, never the later revealed roster or assumed PD.
    """
    result = strategic_features(inputs)
    own = Counter(u['type_id'] for u in inputs['deployment']['units'])
    enemy = Counter({int(k):v for k,v in (inputs.get('garrison_report') or {}).items()})
    for side,counts in [('own',own),('visible_enemy',enemy)]:
        total = sum(counts.values())
        for field in FIELDS:
            known = [(rules[tid][field],n) for tid,n in counts.items()
                     if tid in rules and field in rules[tid]]
            nknown = sum(n for _,n in known)
            prefix = f'{side}:public_base:{field}'
            result[prefix+':missing_n'] = total - nknown
            if nknown:
                result[prefix+':mean'] = sum(v*n for v,n in known)/nknown
                result[prefix+':sum'] = sum(v*n for v,n in known)
    return result
