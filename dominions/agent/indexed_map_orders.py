"""Reuse commander offsets across our own fixed-width map and squad-script writes.

The original parsers prove the index. Any other byte change (including a recruit,
muster, new turn, or rollback) invalidates it. This caches file geometry, never
observations, probabilities or mission decisions. Scoped to one synthesis pass.
"""
import struct
from dataclasses import replace
from pathlib import Path

from dominions.formats import decode_2h as D
from dominions.gym.env import DominionsEnv, InvalidAction


class MapOrderWriter:
    def __init__(self, env):
        self.env = env
        self._data = None
        self._records = []
        self._commanders = {}

    def _index(self, data):
        if data != self._data:
            self._data = None  # a failed parse/write must not retain an old cache key
            hp = D.hp_by_type_from_db(Path(self.env.gamedata_db))
            self._records = D.unit_records(data, hp)
            self._commanders = {}
            for live in D.find_commanders(data, self._records):
                self._commanders.setdefault(live.instance_id, live)

    def _live(self, data, commander, *, direct=False):
        self._index(data)
        live = self._commanders.get(commander.instance_id)
        if live is None and direct:
            live = D.commander_at(data, self._records, commander.instance_id)
        if live is None:
            raise InvalidAction(
                f"commander {commander.instance_id} is not in this turn's orders file")
        return live

    def supports(self, method):
        return (method in {'set_map_order', 'script_squad'}
                and getattr(getattr(self.env, method), '__func__', None)
                is getattr(DominionsEnv, method))

    def set_map_order(self, commander, order_code, arg=0):
        if order_code == 5:
            # Empowerment is a paid transaction, not a fixed-width order edit.
            self._data = None
            return self.env.set_map_order(commander, order_code, arg)
        if order_code not in D.MOVE_ORDERS:
            raise InvalidAction(f'order code {order_code} is not a decoded order')

        def apply(data):
            live = self._live(data, commander, direct=True)
            if data[live.offset + 164] == 5:
                raise InvalidAction('paid empowerment already committed this turn')
            out = bytearray(data)
            out[live.offset + D.MOVE_ORDER_TYPE] = order_code
            struct.pack_into('<H', out, live.offset + D.MOVE_DEST, arg)
            result = bytes(out)
            self._data = result
            return result

        self.env._edit(apply)

    def script_squad(self, commander, squad_id=0, order='attack', target='closest enemy',
                     formation='line', x=0, y=0, unit_id=0):
        codes = {}
        for name, table, value in [('order', D.BATTLE_ORDERS, order),
                                   ('target', D.TARGETS, target),
                                   ('formation', D.FORMATIONS, formation)]:
            matches = [k for k, v in table.items() if v == value]
            if not matches:
                raise InvalidAction(f'{name} {value!r} is not a decoded code')
            codes[name] = matches[0]

        def apply(data):
            cmd = self._live(data, commander)
            sid = squad_id
            if unit_id:
                owner = next((r for r in self._records if r.instance_id == unit_id), None)
                if owner is None or not owner.squad_id:
                    raise InvalidAction(f"unit {unit_id} is not in a squad in this turn's orders file")
                sid = owner.squad_id
            if sid not in {s.squad_id for s in cmd.squads}:
                raise InvalidAction(f'commander {commander.instance_id} does not lead squad {sid:#010x} '
                                    f'(leads {[hex(s.squad_id) for s in cmd.squads]}) -- muster it first')
            updated = replace(cmd, squads=tuple(
                replace(s, placement=(x, y), order=codes['order'], target=codes['target'],
                        formation=codes['formation']) if s.squad_id == sid else s
                for s in cmd.squads))
            result = D.write_battle_setup(data, updated)
            self._commanders[updated.instance_id] = updated
            self._data = result
            return result

        self.env._edit(apply)


def for_env(env):
    """Preserve specialized/custom env writers rather than bypassing overrides."""
    if (isinstance(env, DominionsEnv)
            and getattr(env.set_map_order, '__func__', None) is DominionsEnv.set_map_order):
        return MapOrderWriter(env)
    return None
