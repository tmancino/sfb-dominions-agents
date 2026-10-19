"""Join executed deployments to saved predictions without labeling alternatives."""


def match(predictions, *, turn, province, unit_ids):
    wanted = set(unit_ids)
    if type(turn) is not int or type(province) is not int or not wanted:
        raise ValueError('current turn, target and nonempty executed roster required')
    found = {}
    for prediction in predictions:
        if prediction.get('turn') != turn:
            continue
        belief = prediction.get('input_belief') or {}
        if belief.get('province') != province:
            continue
        army = prediction.get('input_army') or []
        ids = [u['instance_id'] for u in army]
        if len(set(ids)) != len(ids) or set(ids) != wanted:
            continue
        key = prediction.get('input_sha256')
        if not key:
            raise ValueError('prediction lacks input identity')
        found[key] = prediction
    if len(found) != 1:
        return {'status': 'missing' if not found else 'ambiguous',
                'matches': sorted(found), 'training_ready': False}
    key, prediction = next(iter(found.items()))
    return {'status': 'matched', 'input_sha256': key,
            'prediction': prediction, 'training_ready': False,
            'remaining': 'verify native battle identity, actual participants and outcome'}
