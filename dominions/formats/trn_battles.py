"""Battle blocks in a Dominions 6 `.trn`: who fought where, on both sides, with every
commander's squads, placement, orders and formation -- the player's "battle report"
in unit form, and the ruler any battle-setup optimiser is graded with.

Plain English. After a fight the turn file carries, past the live unit array, one block
per battle: the ROSTER (every unit of both sides at the start of the fight, 173-byte
records like the live array's, all in the fought province) and then the COMMANDER
BLOCKS of both sides laid out exactly like our own orders file's order region
(`decode_2h`: name, instance id, a 205-byte body holding five squad slots and the
battle setup). So after any battle we know the enemy's exact composition (an
independent garrison's 150 units by type; a nation's stack), how it was scripted, and
-- against the live array afterwards -- who died.

Measured 2026-09-03 on five hosted fights of the harness game hsmoke7 at turn 16 -> 17
(fixtures `born_hsmoke/mid_ulm.hsmoke7.turn17.battle6.trn`, `...twobattles.trn`):

  * roster = a contiguous 173-byte lattice of records that all carry the SAME province,
    at least three of them, after the live array; sides interleave by squad (ours, the
    150 independents, ours again) -- the order is NOT attacker-first (our lone Spy
    attacking Marignon's province is listed after the three defenders);
  * roster records carry no death flag -- they are the battle's START. Deaths are read
    from the live array (`decode_2h.unit_records`): absent, or hp out of range;
  * after the roster: `ff ff ff ff`, one u32 (unexplained: 0x35/0x42/0x43 seen), then
    commander blocks `[name ^ 0x4F][0x4f][iid u32][205-byte body]` back to back, both
    sides, each iid one of the roster's units. A hero mustered INTO a squad still has a
    block (Hildegard, type 507) -- so blocks are parsed forward, never derived from
    "squadless" records. The list ends when the next id is not a roster unit;
  * the block is followed by `ff ff ff ff ff ff ff ff 00 00 00 00 ff ff ff ff 0a 71 03 00
    e0 58 01 00` and then bytes that vary per host -- most likely the battle playback
    (die rolls); NOT decoded.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

from dominions.formats import decode_2h as D

_HP = 34               # u16 current hp inside a record (what trn_roster._is_record reads)
_ROSTER_MIN = 3        # fewer records is a coincidence of the weak record test, not a fight
_MAX_IID = 200_000
_MAX_PROVINCE = 300


@dataclass(frozen=True)
class BattleUnit:
    instance_id: int
    type_id: int
    hp: int
    nation: int
    squad_id: int | None
    offset: int


@dataclass(frozen=True)
class SquadSetup:
    squad_id: int
    x: int
    y: int
    order: str
    target: str
    formation: str


@dataclass(frozen=True)
class BattleCommander:
    name: str
    instance_id: int
    nation: int
    squads: tuple[SquadSetup, ...]
    x: int
    y: int
    order: str
    target: str
    offset: int


@dataclass(frozen=True)
class Battle:
    province: int
    units: tuple[BattleUnit, ...]
    commanders: tuple[BattleCommander, ...]
    roster_start: int
    roster_end: int
    block_end: int
    word: int                       # the u32 after the roster terminator, kept raw

    @property
    def sides(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for u in self.units:
            out[u.nation] = out.get(u.nation, 0) + 1
        return out

    def composition(self, nation: int) -> dict[int, int]:
        out: dict[int, int] = {}
        for u in self.units:
            if u.nation == nation:
                out[u.type_id] = out.get(u.type_id, 0) + 1
        return out


def _is_record(d: bytes, o: int, hp_by_type: dict[int, int]) -> bool:
    if o + D.RECORD_STRIDE > len(d):
        return False
    iid = struct.unpack_from("<I", d, o)[0]
    tid = struct.unpack_from("<H", d, o + D.RECORD_TYPE_ID)[0]
    hpv = struct.unpack_from("<H", d, o + _HP)[0]
    prov = struct.unpack_from("<H", d, o + D.RECORD_PROVINCE)[0]
    nation = struct.unpack_from("<H", d, o + D.RECORD_NATION)[0]
    return tid in hp_by_type and 0 < hpv < 2000 and iid < _MAX_IID and nation <= 255 and 0 < prov <= _MAX_PROVINCE


def _unit(d: bytes, o: int) -> BattleUnit:
    squad = struct.unpack_from("<I", d, o + D.RECORD_SQUAD_ID)[0]
    return BattleUnit(
        instance_id=struct.unpack_from("<I", d, o)[0],
        type_id=struct.unpack_from("<H", d, o + D.RECORD_TYPE_ID)[0],
        hp=struct.unpack_from("<H", d, o + _HP)[0],
        nation=struct.unpack_from("<H", d, o + D.RECORD_NATION)[0],
        squad_id=None if squad == D.NO_SQUAD else squad,
        offset=o)


def _commanders(d: bytes, p: int, units: dict[int, BattleUnit], limit: int) -> tuple[list[BattleCommander], int]:
    """Parse the commander blocks that follow a roster ending at `p`. Returns (blocks, end)."""
    if d[p:p + 4] != b"\xff\xff\xff\xff":
        return [], p
    o = p + 8                                       # terminator + the raw word
    out: list[BattleCommander] = []
    while o < limit:
        t = d.find(b"\x4f", o, min(limit, o + 64))
        if t == -1 or t == o:
            break
        iid_off = t + 1
        if iid_off + 4 + 205 > len(d):
            break
        iid = struct.unpack_from("<I", d, iid_off)[0]
        if iid not in units:
            break
        name = bytes(c ^ 0x4F for c in d[o:t]).decode("latin1", errors="replace")
        slots = [struct.unpack_from("<I", d, iid_off + 4 + 4 * k)[0] for k in range(D.COMMANDER_SQUAD_SLOTS)]
        squads = tuple(
            SquadSetup(squad_id=sid,
                       x=struct.unpack_from("<b", d, iid_off + D.SQUAD_X + k)[0],
                       y=struct.unpack_from("<b", d, iid_off + D.SQUAD_Y + k)[0],
                       order=D.BATTLE_ORDERS.get(d[iid_off + D.SQUAD_ORDER + k], f"code {d[iid_off + D.SQUAD_ORDER + k]}"),
                       target=D.TARGETS.get(d[iid_off + D.SQUAD_TARGET + k], f"code {d[iid_off + D.SQUAD_TARGET + k]}"),
                       formation=D.FORMATIONS.get(d[iid_off + D.SQUAD_FORMATION + k], f"code {d[iid_off + D.SQUAD_FORMATION + k]}"))
            for k, sid in enumerate(slots) if sid != D.NO_SQUAD)
        out.append(BattleCommander(
            name=name, instance_id=iid, nation=units[iid].nation, squads=squads,
            x=struct.unpack_from("<b", d, iid_off + D.COMMANDER_X)[0],
            y=struct.unpack_from("<b", d, iid_off + D.COMMANDER_X + 1)[0],
            order=D.BATTLE_ORDERS.get(d[iid_off + D.COMMANDER_ORDER], f"code {d[iid_off + D.COMMANDER_ORDER]}"),
            target=D.TARGETS.get(d[iid_off + D.COMMANDER_TARGET], f"code {d[iid_off + D.COMMANDER_TARGET]}"),
            offset=o))
        o = iid_off + 4 + 205
    return out, o


def find_battles(trn: bytes, hp_by_type: dict[int, int], *, after: int | None = None) -> list[Battle]:
    """Every battle block in `trn`, in file order. `after` defaults to the end of the live
    unit array (`decode_2h.unit_records`), which is where the blocks live."""
    d = trn
    if after is None:
        from dominions.formats.trn_roster import current_records
        live = current_records(d, hp_by_type)
        after = (live[-1].offset + D.RECORD_STRIDE) if live else 0
    battles: list[Battle] = []
    o = after
    while o + D.RECORD_STRIDE * _ROSTER_MIN <= len(d):
        if all(_is_record(d, o + D.RECORD_STRIDE * k, hp_by_type) for k in range(_ROSTER_MIN)):
            recs = []
            p = o
            while _is_record(d, p, hp_by_type):
                recs.append(p)
                p += D.RECORD_STRIDE
            provinces = {struct.unpack_from("<H", d, r + D.RECORD_PROVINCE)[0] for r in recs}
            if len(provinces) == 1:
                units = tuple(_unit(d, r) for r in recs)
                by_iid = {u.instance_id: u for u in units}
                cmds, end = _commanders(d, p, by_iid, len(d))
                word = struct.unpack_from("<I", d, p + 4)[0] if d[p:p + 4] == b"\xff\xff\xff\xff" and p + 8 <= len(d) else -1
                battles.append(Battle(province=provinces.pop(), units=units, commanders=tuple(cmds),
                                      roster_start=o, roster_end=p, block_end=end, word=word))
                o = end
                continue
            o = p
        else:
            o += 1
    known = {b.roster_start for b in battles}
    # Tiny standing rosters (e.g. one soldier + commander versus generated PD)
    # require a replay boundary and commander evidence, not a weaker global scan.
    start = d.find(b'_VCR', after)
    while start >= 0:
        following = d.find(b'_VCR', start+4)
        limit = following if following >= 0 else len(d)
        if any(start <= b.roster_start < limit for b in battles):
            start = following
            continue
        if start+28 <= limit:
            version, province, defender, attacker, _, _ = struct.unpack_from('<6i', d, start+4)
            if version == 4 and 0 < province <= _MAX_PROVINCE:
                candidates = []
                pos = start+28
                while pos+D.RECORD_STRIDE <= limit:
                    if not _is_record(d, pos, hp_by_type):
                        pos += 1
                        continue
                    recs = []
                    end = pos
                    while end+D.RECORD_STRIDE <= limit and _is_record(d,end,hp_by_type):
                        recs.append(end)
                        end += D.RECORD_STRIDE
                    if len(recs) < _ROSTER_MIN:
                        units = tuple(_unit(d,r) for r in recs)
                        by_id = {u.instance_id:u for u in units}
                        cmds, block_end = _commanders(d,end,by_id,limit)
                        if (cmds and block_end <= limit and len(by_id) == len(units)
                                and len({c.instance_id for c in cmds}) == len(cmds)
                                and all(struct.unpack_from('<H',d,r+D.RECORD_PROVINCE)[0] == province for r in recs)
                                and all(u.nation in (attacker,defender) for u in units)):
                            candidates.append(Battle(province,units,tuple(cmds),pos,end,block_end,
                                                     struct.unpack_from('<I',d,end+4)[0]))
                    pos += 1
                candidates = [c for c in candidates if not any(
                    other.roster_start < c.roster_start < other.roster_end for other in candidates)]
                if len(candidates) == 1 and candidates[0].roster_start not in known:
                    # Never append a suffix of an already decoded larger roster.
                    tiny = candidates[0]
                    if not any(b.roster_start <= tiny.roster_start < b.block_end for b in battles):
                        battles.append(tiny)
        start = following
    return sorted(battles,key=lambda b:b.roster_start)


def casualties(battle: Battle, live_after: list) -> dict[int, dict[str, dict[int, int]]]:
    """Observed survival/death counts; absence under fog is unknown, never death."""
    def identity(unit):
        return unit.instance_id, unit.nation, unit.type_id
    alive = {identity(r) for r in live_after if 0 < r.current_hp < 2000}
    dead = {identity(r) for r in live_after if r.current_hp == 0} - alive
    out: dict[int, dict[str, dict[int, int]]] = {}
    for u in battle.units:
        side = out.setdefault(u.nation, {"fought": {}, "survived": {}, "died": {}, "unknown": {}})
        side["fought"][u.type_id] = side["fought"].get(u.type_id, 0) + 1
        key = "survived" if identity(u) in alive else "died" if identity(u) in dead else "unknown"
        side[key][u.type_id] = side[key].get(u.type_id, 0) + 1
    return out
