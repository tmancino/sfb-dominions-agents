"""Experimental candidate-action descriptors; no outcomes or hidden state."""

import json
import math
from collections import Counter

from dominions.formats import decode_2h as D

SCHEMA = "experimental_battle_action_v1"
SCRIPT_SCHEMA = "experimental_battle_action_v2"
_SUPPORTED_SCHEMAS = {SCHEMA, SCRIPT_SCHEMA}
_MAX_SPELL_SLOTS = 5


def _position(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("finite numeric battle position required")
    return float(value)


def _code(value, table):
    if value not in table.values():
        raise ValueError("unknown battle action code")
    return value


def _spell_state(leader):
    """Return a canonical requested-spell state, retaining unknown slots."""
    if "spells" not in leader:
        return ["unknown"]
    spells = leader["spells"]
    if not isinstance(spells, (list, tuple)) or len(spells) > _MAX_SPELL_SLOTS:
        raise ValueError("spells must be a sequence of at most five IDs")
    if any(type(spell) is not int or not 1 <= spell <= 65535 for spell in spells):
        raise ValueError("spell IDs must be positive 16-bit integers")
    if not spells:
        return ["explicit_empty"]
    return ["requested", list(spells), "remainder_unknown"]


def features(recipes, *, schema=SCHEMA):
    """Encode proposed commander/squad relationships without instance or squad IDs.

    Exact canonical categorical signatures retain associations across fields;
    aggregate counts also support generalization. Unknown enemy scripts must not
    be supplied as observations. Caller owns state/turn and recipe provenance.
    This is an offline feature encoder, not a calibrated outcome predictor.
    """
    if schema not in _SUPPORTED_SCHEMAS:
        raise ValueError("unknown battle action feature schema")
    if not recipes:
        raise ValueError("explicit nonempty action required")
    out = Counter()
    for leader in recipes:
        tid = leader["leader_type"]
        if type(tid) is not int or tid <= 0:
            raise ValueError("positive commander type required")
        squads = leader["squads"]
        if not 0 <= len(squads) <= 5:
            raise ValueError("zero to five explicit squads required")
        shape = [
            _code(leader["order"], D.BATTLE_ORDERS),
            _position(leader["x"]),
            _position(leader["y"]),
        ]
        signatures = []
        for squad in squads:
            mix = Counter()
            for unit, n in squad["mix"]:
                if type(unit) is not int or unit <= 0 or type(n) is not int or n <= 0:
                    raise ValueError("positive integer unit types/counts required")
                mix[unit] += n
            if not mix:
                raise ValueError("empty squad")
            action = [
                _code(squad["order"], D.BATTLE_ORDERS),
                _code(squad["target"], D.TARGETS),
                _code(squad["formation"], D.FORMATIONS),
                _position(squad["x"]),
                _position(squad["y"]),
            ]
            signature_parts = [sorted(mix.items()), action]
            signature = json.dumps(signature_parts, separators=(",", ":"))
            signatures.append(signature)
            out["action:squad:" + signature] += 1
            out["action:soldiers"] += sum(mix.values())
            out["action:squads"] += 1
        leader_parts = [tid, shape, sorted(signatures)]
        if schema == SCRIPT_SCHEMA:
            leader_parts.append(_spell_state(leader))
        signature = json.dumps(leader_parts, separators=(",", ":"))
        out["action:leader_group:" + signature] += 1
        out[f"action:leader_type:{tid}"] += 1
        out["action:commanders"] += 1
    return dict(out)


def recruitment_features(orders, *, province, observation_turn, order_turn):
    """Describe committed local recruit orders without asserting completion.

    Input orders use the synthesis applied-order schema (method/args). They must
    belong to the observed turn. Counts include all recruited types; this encoder
    cannot classify leaders, resolve recruitment points or allocate instance IDs.
    Missing orders are distinct from an explicitly empty committed order list.
    """
    if (type(province) is not int or province <= 0
            or type(observation_turn) is not int or observation_turn < 0
            or type(order_turn) is not int or order_turn != observation_turn):
        raise ValueError('current-turn orders and positive province required')
    if orders is None:
        return {'recruitment:orders_unknown': 1, 'recruitment:completion_unknown': 1}
    counts = Counter()
    unlocated = 0
    for order in orders:
        if order['method'] != 'recruit':
            continue
        args = order['args']
        for field in ('unit_id', 'quantity'):
            if type(args[field]) is not int or args[field] <= 0:
                raise ValueError('positive integer recruitment fields required')
        if args.get('province_id') is None:
            unlocated += args['quantity']
            continue
        if type(args['province_id']) is not int or args['province_id'] <= 0:
            raise ValueError('positive integer recruitment province required')
        if args['province_id'] == province:
            counts[args['unit_id']] += args['quantity']
    return {'recruitment:orders_unknown': 0,
            'recruitment:completion_unknown': int(bool(counts) or bool(unlocated)),
            'recruitment:unlocated_ordered_count': unlocated,
            'recruitment:ordered_count': sum(counts.values()),
            **{f'recruitment:ordered_type:{tid}': n for tid, n in sorted(counts.items())}}
