"""Five-head graph targets with explicit missing-label masks."""
import math

HEADS = ('attacker_win', 'attacker_soldier_losses', 'defender_soldier_losses',
         'attacker_commander_losses', 'defender_commander_losses')


def encode(row):
    """Accept qualified summary counts or winner-only rows; never infer losses."""
    target = row['target']
    declared = row.get('target_masks', {})
    if set(declared) - set(HEADS) or any(type(v) is not bool for v in declared.values()):
        raise ValueError('canonical boolean target masks required')
    values, masks = [], []
    for head in HEADS:
        if declared.get(head) is False:
            values.append(0.0)
            masks.append(False)
            continue
        value = None
        if head == 'attacker_win':
            value = target.get(head)
            if value is None and type(row.get('battle_won')) is bool:
                value = int(row['battle_won'])
        else:
            side, kind, _ = head.split('_')
            counts = target.get(side, {}).get(kind + 's')
            if counts is not None:
                total, killed = counts.get('total'), counts.get('killed')
                if (type(total) is not int or type(killed) is not int
                        or total < 0 or not 0 <= killed <= total):
                    raise ValueError('valid casualty denominator and count required')
                value = killed / total if total else None
        if value is None and declared.get(head) is True:
            raise ValueError('known target mask has no value')
        if value is not None and (type(value) not in (int, float)
                                  or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('finite target in [0,1] required')
        values.append(0.0 if value is None else float(value))
        masks.append(value is not None)
    return {'names': HEADS, 'values': values, 'masks': masks}
