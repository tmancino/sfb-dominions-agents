"""Conservative English battle-result labels from the player's native inbox.

Only explicit result sentences produce labels. Assassinations, discovered
stealth armies and unfamiliar/localized messages remain unlabeled. These are
reported battle outcomes, not province ownership or post-retreat death labels.
"""
import re


def retreat_outcome(message, report_turn):
    """Extract explicitly reported dispersed-unit returns, not total army deaths.

    Units retreating with commanders are outside this count. Missing aggregate
    text means unknown, not zero loss. The source does not identify individuals.
    """
    if message['type_code'] != 10:
        return None
    matches = re.findall(
        r'^A total of (\d+) units dispersed and retreated on their own, '
        r'(\d+) of them made it back to friendly territory\.$',
        message['text'], flags=re.MULTILINE)
    if len(matches) != 1:
        return None
    dispersed, returned = map(int, matches[0])
    if returned > dispersed:
        return None
    return {'report_turn': report_turn, 'message_index': message['index'],
            'message_offset': message['offset'], 'dispersed_units': dispersed,
            'returned_to_friendly_territory': returned,
            'not_returned_to_friendly_territory': dispersed-returned,
            'scope': 'dispersed units only; excludes commander-led retreat groups',
            'basis': 'explicit native English retreat aggregate'}


def battle_outcome(message, nation_id, report_turn):
    """Return a provenance-bearing result, or None when the result is unknown."""
    if message['type_code'] != 4:
        return None
    text = message['text'].split('\n\n', 1)[-1].strip()
    patterns = (
        (r'The province previously owned by ([^.!?\n]+) has been conquered by our forces\.',
         'attacker', 'attacker', 'defender'),
        (r'Our forces defeated the attacking force from ([^.!?\n]+)\.',
         'defender', 'defender', 'attacker'),
        (r'Our military force has been beaten by a stronger force from ([^.!?\n]+)\. The enemy now controls our province\.',
         'attacker', 'defender', 'attacker'),
        (r'Our forces were beaten by the defending forces of ([^.!?\n]+)\.',
         'defender', 'attacker', 'defender'),
    )
    result = None
    if text == 'We captured the fortress!':
        # Native Anvast turn107 replay verifies the storming player as attacker.
        # The text does not identify the defender or validate casualty tables.
        result = {'winner_side': 'attacker', 'observer_side': 'attacker',
                  'attacker': {'nation_id': nation_id}, 'defender': {},
                  'battle_kind': 'fortress_capture'}
    if text == ('Our patrolling forces have been beaten by the enemy, '
                'but we still have our fortress.'):
        result = {'winner_side': 'attacker', 'observer_side': 'defender',
                  'defender': {'nation_id': nation_id}, 'attacker': {},
                  'observer_retains_fortress': True, 'province_owner_after': None}
    if text == ('Our sieging force has been beaten by a stronger enemy force. '
                'The enemy is now in full control of this province.'):
        # Native Dunster turn92 replay identifies the besiegers as defenders.
        # The sentence supplies no enemy nation identity or full casualty count.
        result = {'winner_side': 'attacker', 'observer_side': 'defender',
                  'defender': {'nation_id': nation_id}, 'attacker': {},
                  'battle_kind': 'besieger_defeat', 'province_owner_after': None}
    if text == 'The sieging force has been beaten by our forces.':
        result = {'winner_side': 'attacker', 'observer_side': 'attacker',
                  'attacker': {'nation_id': nation_id}, 'defender': {},
                  'battle_kind': 'breakout', 'province_owner_after': None}
    for pattern, winner, own_role, other_role in patterns:
        match = re.fullmatch(pattern, text)
        if match:
            result = {'winner_side': winner, 'observer_side': own_role,
                      own_role: {'nation_id': nation_id},
                      other_role: {'reported_name': match[1]}}
            break
    if result is None:
        match = re.fullmatch(r'([^.!?\n]+) attacked ([^.!?\n]+) (and won|but was defeated)\.', text)
        if match:
            result = {'winner_side': 'attacker' if match[3] == 'and won' else 'defender',
                      'observer_side': None,
                      'attacker': {'reported_name': match[1]},
                      'defender': {'reported_name': match[2]}}
    if result is None:
        return None
    return {**result, 'report_turn': report_turn,
            'message_index': message['index'], 'message_offset': message['offset'],
            'basis': 'explicit native English battle-result text',
            'result_text': text}


def upkeep_outcome(message, report_turn):
    """Reported hosting cost, not a forecast for the surviving current roster."""
    if message['type_code'] != 0:
        return None
    match = re.fullmatch(
        r'Upkeep cost for the troops was (\d+) gold this season\. '
        r"You couldn't afford this and "
        r'(?:(\d+) units have deserted|one unit has deserted|the troops are getting angry\.)',
        message['text'].strip())
    if match is None:
        return None
    deserted = int(match[2]) if match[2] is not None else (
        1 if message['text'].strip().endswith('one unit has deserted') else None)
    return {'report_turn': report_turn, 'message_index': message['index'],
            'message_offset': message['offset'], 'upkeep_gold': int(match[1]),
            'unaffordable': True, 'deserted_units': deserted,
            'basis': 'explicit native English upkeep report',
            'scope': 'reported hosting season; current roster upkeep may differ'}
