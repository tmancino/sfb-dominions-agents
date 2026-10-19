"""Screen legacy derived labels without promoting inferred rosters to truth."""
import math


def screen(row):
    """Preserve usable targets and explicit exclusions; never clip bad losses.

    Ownership change is a win proxy. Counts refer to legacy reconstructed
    entities, not a verified soldier-only denominator. Native validation remains
    required before training a model claimed to predict actual combat casualties.
    """
    reasons = []
    winner = row.get('attacker_won', row.get('won'))
    if type(winner) not in (int, bool) or winner not in (0, 1):
        winner = None
        reasons.append('missing_or_invalid_ownership_label')
    targets = [winner]
    for side in ('att', 'def'):
        total, loss = row.get(side + '_n'), row.get(side + '_losses')
        if (type(total) is not int or total <= 0 or type(loss) not in (int, float)
                or not math.isfinite(loss) or not 0 <= loss <= total):
            targets.append(None)
            reasons.append(side + '_invalid_casualty_denominator_or_loss')
        else:
            targets.append(loss / total)
    return dict(targets=targets, exclusions=reasons,
                winner_basis='legacy ownership-change proxy',
                casualty_basis='legacy reconstructed entity counts; participant scope unverified',
                native_verified=False, live_ready=False)


def screen_with_ownership(row, *, before, after):
    """Require unique observed owners before retaining legacy proxy targets.

    Caller joins exact game/province at turn-1 and turn; lists preserve duplicate
    records. Consistency does not establish that combat occurred or identify
    intermediate captures. Invalid ownership masks all labels because even the
    inferred battle's existence is suspect, not only its winner.
    """
    result = screen(row)
    reason = None
    if len(before) != 1 or len(after) != 1:
        reason = 'missing_or_duplicate_owner_snapshot'
    elif any(type(owner) is not int or owner < 0 for owner in before + after):
        reason = 'unknown_or_invalid_owner'
    elif type(row.get('attacker')) is not int or row['attacker'] < 0:
        reason = 'invalid_attacker'
    elif before[0] == row['attacker']:
        reason = 'attacker_already_owned_province'
    elif 'defender' in row and row['defender'] != before[0]:
        reason = 'defender_disagrees_with_turn_start_owner'
    elif result['targets'][0] != int(after[0] == row['attacker']):
        reason = 'winner_disagrees_with_owner'
    if reason:
        result['targets'] = [None, None, None]
        result['exclusions'].append(reason)
    result['ownership_consistent'] = reason is None
    return result


def playable_national_battle(row, nation_eras):
    """Classify participant IDs against pinned nation metadata, not ID ranges.

    Era 1/2/3 marks playable nations in the supplied rules database. This checks
    reporting eligibility only, not battle occurrence, roles, roster fidelity or labels.
    NEVER use this reporting slice as combat-training eligibility: special monsters,
    independents and other valid combatants must remain in combat datasets.
    Independent/monster/unknown participants remain separate dataset categories.
    """
    ids = (row.get('attacker'), row.get('defender'))
    return (all(type(n) is int and nation_eras.get(n) in (1, 2, 3) for n in ids)
            and ids[0] != ids[1])
