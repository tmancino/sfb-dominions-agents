"""Compare native setup scales with a supplied pre-turn observation snapshot."""
import re

from dominions.formats.trn_provinces import SCALE_AXES


def compare(debug, observed, *, province=None):
    if province is not None and (type(province) is not int or province < 1):
        raise ValueError('positive target province required')
    vectors = []
    active = province is None
    for line in debug.splitlines():
        if match := re.match(r'initbattle lnr(\d+) ', line):
            active = province is None or int(match[1]) == province
        if active and (match := re.fullmatch(r'initbattle scales: ([0-9 -]+)', line)):
            vectors.append(tuple(map(int, match[1].split())))
    if len(vectors) != 1 or len(vectors[0]) != len(SCALE_AXES):
        raise ValueError('requires exactly one six-axis native battle scale vector')
    if set(observed) != set(SCALE_AXES) or any(type(v) is not int for v in observed.values()):
        raise ValueError('complete named pre-turn scale snapshot required')
    realized = {axis: -value for axis, value in zip(SCALE_AXES, vectors[0], strict=True)}
    return {'matches': realized == observed, 'realized_designer_scales': realized,
            'observed': dict(observed),
            'scope': 'single-battle native evidence compared to caller-supplied pre-turn snapshot'}
