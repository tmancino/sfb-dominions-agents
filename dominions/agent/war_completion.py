"""Close war commitments only on explicit player-visible elimination notices."""
import re

from dominions.agent.types import Lane


def reconcile(obs, ctx):
    from dominions.agent.briefing import nation_name

    memory = ctx.remember(Lane.DIPLOMACY)
    ended = dict(memory.get('eliminated_nations') or {})
    status = getattr(obs, 'message_status', {}) or {}
    known = {int(n) for n in obs.gods} | {int(n) for n in obs.nation_scores}
    if status.get('decoded') and status.get('turn') == obs.turn:
        for message in obs.messages:
            match = re.match(r'^.+, God of (.+?) has been permanently vanquished\.',
                             message.get('text', ''))
            if not match:
                continue
            matches = [n for n in known if nation_name(n) == f'{match[1]} ({n})']
            if len(matches) == 1:
                ended[str(matches[0])] = dict(turn=obs.turn, message_index=message.get('index'),
                                             text=message['text'])
    memory['eliminated_nations'] = ended
    for key in ('hostilities', 'declared_wars'):
        memory[key] = {str(n): value for n, value in (memory.get(key) or {}).items()
                       if str(n) not in ended}
    return {int(n) for n in ended}
