"""Offline native PD creation evidence; never fair live intelligence."""
import hashlib
import re
from collections import Counter


def extract(text, province, nation):
    start = re.compile(rf'autodef for lnr{province} p{nation} def(\d+)$')
    blocks, active = [], None
    for number, line in enumerate(text.splitlines(), 1):
        match = start.fullmatch(line)
        if match:
            if active is not None:
                raise ValueError('unterminated PD creation block')
            active = {'level': int(match[1]), 'start_line': number,
                      'troops': Counter(), 'commanders': Counter()}
        elif active is not None:
            if line == 'afterdef initbattle':
                active['end_line'] = number
                blocks.append(active)
                active = None
            elif match := re.fullmatch(r'ntu2c \d+ (\d+)x(\d+)', line):
                active['troops'][int(match[2])] += int(match[1])
            elif match := re.fullmatch(r'newcom: mnr (\d+), lnr (\d+), unr \d+', line):
                if int(match[2]) != province:
                    raise ValueError('PD commander province mismatch')
                active['commanders'][int(match[1])] += 1
    if active is not None or len(blocks) != 1:
        raise ValueError('requires exactly one complete target PD creation block')
    result = blocks[0]
    result['troops'] = sorted(result['troops'].items())
    result['commanders'] = sorted(result['commanders'].items())
    result['scope'] = 'native debug PD creation records only; not live observations'
    return result


def evidence(raw, province, nation, level):
    """Bind creation counts to archived log bytes and the declared PD level."""
    result = extract(raw.decode(), province, nation)
    if result['level'] != level:
        raise ValueError('native PD creation level differs from declared level')
    return {**result, 'debug_sha256': hashlib.sha256(raw).hexdigest(),
            'visibility': 'post-host simulator evidence; unavailable to live policy'}


def verify_roster(actual, expected):
    """Check both typed categories against a predeclared experiment assumption."""
    def counts(pairs):
        result = Counter()
        for tid, count in pairs:
            if type(tid) is not int or tid <= 0 or type(count) is not int or count <= 0:
                raise ValueError('positive integer PD type/count required')
            result[tid] += count
        return result
    for category in ('troops', 'commanders'):
        if category not in expected or category not in actual:
            raise ValueError('both PD troop and commander rosters required')
        if counts(actual[category]) != counts(expected[category]):
            raise ValueError(f'native PD {category} differ from declared roster')
