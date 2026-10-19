"""Two-sided next-turn targets for verified independent matrix collections."""
import hashlib
import json
from pathlib import Path

from dominions.arena.combat_pairs import verified_object
from dominions.arena.unit_matrix import verified_rows
from dominions.formats.decode_2h import read_header
from dominions.formats.message_battles import summaries
from dominions.formats.trn_messages import read_messages


def select_summary(tables, province, own_casualties, *, defender_count=None):
    """Require a unique province replay, explicit roles and valid loss counts."""
    matching = [s for s in tables.values()
                if s.get('replay', {}).get('province_id') == province]
    if len(matching) != 1 or matching[0].get('decoded') is not True:
        raise ValueError('unique decoded target summary required')
    summary = matching[0]
    replay = summary['replay']
    if replay['attacker_nation'] != 60 or replay['defender_nation'] != 0:
        raise ValueError('independent matrix battle roles mismatch')
    for side in ('attacker', 'defender'):
        for kind in ('soldiers', 'commanders'):
            count = summary['counts'].get(side, {}).get(kind, {})
            total, killed, survived = (count.get(k) for k in ('total', 'killed', 'survived'))
            if (any(type(v) is not int for v in (total, killed, survived))
                    or not 0 <= killed <= total or survived != total - killed):
                raise ValueError(
                    f'invalid or missing two-sided casualty counts: {side}.{kind}; '
                    f'total={total!r}, killed={killed!r}, survived={survived!r}; '
                    f'unresolved_types={count.get("unresolved_types", [])!r}; '
                    f'reason={count.get("reason", "invalid count arithmetic")}')
    soldiers = summary['counts']['attacker']['soldiers']
    if (soldiers['total'] != own_casualties['total']
            or soldiers['killed'] != own_casualties['dead']
            or own_casualties.get('unknown') != 0):
        raise ValueError('attacker summary and persistent casualties disagree')
    if defender_count is not None:
        if type(defender_count) is not int or defender_count <= 0:
            raise ValueError('positive integer defender denominator required')
        if summary['counts']['defender']['soldiers']['total'] != defender_count:
            raise ValueError('defender summary denominator differs from collection design')
    return summary


def load(root):
    """Read completed manifest-bound cases; preserve raw summary and provenance.

    Targets are combat-only, not retreat losses. Summary categories do not
    independently identify mounts or temporary summons. Full feature fidelity
    and grouped evaluation remain separate from these label checks.
    """
    return [_sample(sample) for sample in verified_rows(root)]


def _sample(sample):
    capture = Path(sample['capture'])
    manifest_bytes = (capture / 'multi-arena.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get('host_completed') is not True or manifest.get('source_unchanged') is not True:
        raise ValueError('completed unchanged source required')
    _, raw = verified_object(capture, manifest['post'], 'post/mid_ulm.trn')
    _, before = verified_object(capture, manifest['pre'], 'pre/mid_ulm.trn')
    pre, post = read_header(before), read_header(raw)
    if pre.game_id is None or pre.game_id != post.game_id or post.turn != pre.turn + 1:
        raise ValueError('source game or next-turn mismatch')
    messages = read_messages(raw, 60)['messages']
    combat_casualties = sample.get('own_combat_casualties')
    if combat_casualties is None:
        raise ValueError('explicit combat-only persistent casualties required')
    summary = select_summary(summaries(raw, messages), manifest['target'], combat_casualties,
                             defender_count=sample['defender_count'])
    return {**sample, 'battle_summary': summary,
                   'source_game_id': pre.game_id, 'input_turn': pre.turn,
                   'pre_observation_sha256': hashlib.sha256(before).hexdigest(),
                   'post_observation_sha256': hashlib.sha256(raw).hexdigest(),
                   'capture_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                   'training_ready': False}


def report(root):
    """Retain each rejected capture without discarding valid sibling repetitions.

    Collection-manifest failures still fail the whole call. Callers must retain
    errors and source groups when selecting labels for training or evaluation.
    """
    rows, errors = [], []
    for sample in verified_rows(root):
        try:
            rows.append(_sample(sample))
        except (ValueError, KeyError, OSError) as exc:
            errors.append({'capture': sample['capture'],
                           'reason': f'{type(exc).__name__}: {exc}'})
    return {'rows': rows, 'errors': errors, 'training_ready': False}


def winner_report(root):
    """Retain verified winners independently of stricter casualty reconciliation.

    This is a separate dataset view, never a relaxation of report()/load().
    All casualty targets are masked; raw evidence remains available upstream.
    """
    rows = []
    for sample in verified_rows(root):
        if type(sample.get('battle_won')) is not bool:
            raise ValueError('explicit verified winner required')
        sample = _winner_archive(sample)
        rows.append({**sample, 'target': {'attacker_win': int(sample['battle_won'])},
                     'target_masks': {'attacker_win': True,
                                      'attacker_soldier_losses': False,
                                      'defender_soldier_losses': False,
                                      'attacker_commander_losses': False,
                                      'defender_commander_losses': False},
                     'training_ready': False})
    return {'rows': rows, 'training_ready': False,
            'scope': 'Verified matrix winners only; casualty targets deliberately masked.'}


def _winner_archive(sample):
    """Reopen archived source states without requiring complete casualty labels."""
    capture = Path(sample['capture'])
    payload = (capture / 'multi-arena.json').read_bytes()
    manifest = json.loads(payload)
    if manifest.get('host_completed') is not True or manifest.get('source_unchanged') is not True:
        raise ValueError('completed unchanged source required')
    _, before = verified_object(capture, manifest['pre'], 'pre/mid_ulm.trn')
    _, after = verified_object(capture, manifest['post'], 'post/mid_ulm.trn')
    pre, post = read_header(before), read_header(after)
    if pre.game_id is None or pre.game_id != post.game_id or post.turn != pre.turn + 1:
        raise ValueError('source game or next-turn mismatch')
    return {**sample, 'source_game_id': pre.game_id, 'input_turn': pre.turn,
            'pre_observation_sha256': hashlib.sha256(before).hexdigest(),
            'post_observation_sha256': hashlib.sha256(after).hexdigest(),
            'capture_manifest_sha256': hashlib.sha256(payload).hexdigest()}


def commander_targets(tables, province):
    """Separate summary-only commander labels, independent of soldier accounting.

    Caller must establish archived source/next-turn provenance as in winner_report.
    This does not relax report/load or assert persistent commander survival. Each
    side needs valid positive-denominator summary arithmetic; zero commanders is
    undefined, not zero loss. No soldier target is supplied by this view.
    """
    matching = [s for s in tables.values()
                if s.get('replay', {}).get('province_id') == province]
    if len(matching) != 1 or matching[0].get('decoded') is not True:
        raise ValueError('unique decoded target summary required')
    summary = matching[0]
    replay = summary['replay']
    if replay['attacker_nation'] != 60 or replay['defender_nation'] != 0:
        raise ValueError('independent matrix battle roles mismatch')
    target, masks, reasons = {}, {'attacker_soldier_losses': False,
                                 'defender_soldier_losses': False}, {}
    for side in ('attacker', 'defender'):
        head = side + '_commander_losses'
        count = summary.get('counts', {}).get(side, {}).get('commanders', {})
        total, killed, survived = (count.get(k) for k in ('total', 'killed', 'survived'))
        valid = (all(type(v) is int for v in (total, killed, survived))
                 and total > 0 and 0 <= killed <= total and survived == total-killed)
        masks[head] = valid
        if valid:
            target[side] = {'commanders': dict(count)}
        else:
            reasons[head] = dict(count)
    return {'target': target, 'target_masks': masks, 'unresolved': reasons,
            'basis': 'native summary commander counts only; independent of soldier labels'}


def national_targets(summary, winner_nation, *, attacker_nation=60, defender_nation=57):
    """Mask each national-battle head independently from decoded count arithmetic."""
    replay = summary.get('replay', {})
    if (summary.get('decoded') is not True
            or replay.get('attacker_nation') != attacker_nation
            or replay.get('defender_nation') != defender_nation):
        raise ValueError('national battle roles mismatch')
    if winner_nation not in (attacker_nation, defender_nation):
        raise ValueError('winner outside national battle participants')
    target = {'attacker_win': int(winner_nation == attacker_nation)}
    masks = {'attacker_win': True}
    unresolved = {}
    for side in ('attacker', 'defender'):
        target[side] = {}
        for kind in ('soldiers', 'commanders'):
            head = f'{side}_{kind[:-1]}_losses'
            count = summary.get('counts', {}).get(side, {}).get(kind, {})
            total, killed, survived = (count.get(k) for k in ('total', 'killed', 'survived'))
            valid = (all(type(v) is int for v in (total, killed, survived)) and total > 0
                     and 0 <= killed <= total and survived == total-killed
                     and not count.get('unresolved_types'))
            masks[head] = valid
            if valid:
                target[side][kind] = dict(count)
            else:
                unresolved[head] = dict(count)
    return {'target': target, 'target_masks': masks, 'unresolved': unresolved,
            'basis': 'decoded native two-sided national summary; each loss head independent'}
