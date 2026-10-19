"""Join native battle messages to version-4 replay summaries by seed.

The native readvcrmsg/getbattlecount implementation selects the replay by the
message's first header word (seed). Province and uniqueness checks below prevent
cross-battle joins.

## Which replay `mode` values carry a readable summary

Every `_VCR` header in 112 real campaign turn files (v12-round38/39/40/42, four
games each) is `version == 4`; there is no second binary format. What differs is
`mode`, and until now only `mode 2` -- our own march on a province -- plus one
exactly-worded `mode 0` sally were allowed to decode. Every other real battle
kept a row with every count `NULL`, which is 27.9% of the 2470 battles those four
batches recorded, including 41 of 41 `besieger_defeat` fights: precisely the
losses an after-action review most needs to read.

The layout is the same in all of them. Groups 0/1, 2/3 and 4/5 are the before and
after counts of the attacking force, the defending force and the defender's
province defence, exactly as `trn_battle_summary` reads them for `mode 2`. This
was checked against an independent witness rather than assumed: for a battle the
header says WE defended, the group-3 rows must equal our own surviving units in
that province in the same turn file's unit array. Across the mode 0/1/4 battles
in those files they match unit type by unit type, soldiers and commanders kept
apart, with the only differences being units recruited after the fight.

| mode | scope | what it is |
|---|---|---|
| 2 | `province_battle` | we marched on the province |
| 0 | `reported_battle` / `siege_breakout` | a fight reported to us that we did not march into -- a sally, a siege relief, two other nations fighting |
| 1 | `fortress_battle` | an assault on a fortress |
| 4 | `sneak_battle` | a sneaking force discovered and brought to battle |
| 3 | `arena` | the arena duel, province 0 |
| 0, header province 0 | `assassination` | a night attack on one commander; the header carries no province, so the message's own province is used |

An "after" group that is absent means that side was wiped out, not that the
counts are missing. Checked over every battle in those files: no side whose
"after" group is absent is ever named the winner by the native result text.
"""
import struct

from dominions.formats.trn_battle_summary import MARKER, counts, counts_by_type, read_at

#: Replay `mode` -> scope, for a header whose province matches the message's own.
#: `mode 0` is refined to `siege_breakout` by result text below.
_PROVINCE_SCOPES = {0: 'reported_battle', 1: 'fortress_battle',
                    2: 'province_battle', 4: 'sneak_battle'}

#: Scopes whose summary table carries validated attacker/defender/province-defence
#: groups, and may therefore be decoded into counts.
DECODED_SCOPES = (*_PROVINCE_SCOPES.values(), 'siege_breakout', 'arena', 'assassination')


def _scope(header, province, text):
    """Name the replay layout, or `unknown` for one we have no evidence for."""
    if header['version'] != 4:
        return 'unknown'
    if header['province_id'] == province:
        if province > 0 and header['mode'] in _PROVINCE_SCOPES:
            if header['mode'] == 0 and text == 'The sieging force has been beaten by our forces.':
                # Native turn20->21 capital intervention verifies this layout.
                return 'siege_breakout'
            return _PROVINCE_SCOPES[header['mode']]
        if header['mode'] == 3 and province == 0:
            return 'arena'
        return 'unknown'
    # A night attack on a single commander carries no province in its replay
    # header; the message names the province instead. Seven in the campaign
    # files, every one with the assassin as group 0 and the victim as group 2,
    # in the counts the message text itself names ("3 Horror Mantis").
    if header['mode'] == 0 and header['province_id'] == 0 and province > 0:
        return 'assassination'
    return 'unknown'


def summaries(data, messages):
    """Return explicit success/failure for each battle message, retaining raw rows."""
    starts = []
    pos = 0
    while (pos := data.find(b'_VCR', pos)) >= 0:
        starts.append(pos)
        pos += 4
    headers = []
    for i, start in enumerate(starts):
        end = starts[i+1] if i+1 < len(starts) else len(data)
        if start+28 <= end:
            version, province, defender, attacker, mode, seed = struct.unpack_from('<6i', data, start+4)
            headers.append(dict(offset=start, end=end, version=version, province_id=province,
                                defender_nation=defender, attacker_nation=attacker,
                                mode=mode, seed=seed))
    result = {}
    for message in messages:
        if message['type_code'] != 4:
            continue
        status = {'decoded': False, 'message_index': message['index']}
        result[message['index']] = status
        seed, province = struct.unpack_from('<2i', bytes.fromhex(message['header_hex']))
        matches = [h for h in headers if h['seed'] == seed]
        if len(matches) != 1:
            status['reason'] = 'missing or ambiguous replay seed'
            continue
        header = matches[0]
        status['replay'] = header
        # Native reports distinguish arena mode3/province0 from field mode2.
        # Faction identity does not establish AI control or an army's origin.
        scope = _scope(header, province, message.get('text', '').split('\n\n', 1)[-1].strip())
        status['context'] = {
            'scope': scope,
            'message_province': province,
            'attacker_faction': {0: 'independents', 4: 'special_monsters'}.get(
                header['attacker_nation'], 'unclassified'),
            'ai_control_verified': False,
            'army_origin_verified': False,
        }
        if scope not in DECODED_SCOPES:
            status['reason'] = 'unsupported replay version or province layout'
            # Preserve structural evidence without upgrading unsupported battle
            # contexts to validated army, winner, or province-attack labels.
            if header['version'] == 4 and header['province_id'] == province and header['mode'] in (0, 1, 3, 4):
                start, end = header['offset'] + 28, header['end']
                marker = data.find(MARKER, start, end)
                if marker >= 0 and data.find(MARKER, marker + len(MARKER), end) < 0:
                    try:
                        table = read_at(memoryview(data)[:end], marker)
                    except ValueError as exc:
                        status['structural_summary_error'] = str(exc)
                    else:
                        status['unvalidated_summary'] = {
                            'table': table,
                            'scope': 'structural counters only; battle context and side semantics unvalidated',
                            'training_ready': False,
                        }
            continue
        start, end = header['offset']+28, header['end']
        marker = data.find(MARKER, start, end)
        if marker < 0 or data.find(MARKER, marker+len(MARKER), end) >= 0:
            status['reason'] = 'missing or ambiguous replay summary'
            continue
        try:
            table = read_at(memoryview(data)[:end], marker)
        except ValueError as exc:
            status['reason'] = str(exc)
            continue
        status.update(decoded=True, table=table, counts=counts(table), counts_by_type=counts_by_type(table),
                      basis='unique native replay seed and matching province; experimental small-count table'
                            f'; {scope} layout')
    return result
