"""ENGINE-RUN DUELS: the one exact combat simulator we have is the game itself.

Plain English (user 2026-09-05: "the duel model may be superior to a detailed combat code
simulator -- model real battles as we need"). Before a stack marches, copy the whole game
into a scratch folder, give the copy exactly one order -- this stack attacks that province --
host it once (about two seconds natively), and read the battle back from the copy's next
turn file: was the province taken, who fought, who died. The copy is thrown away; the real
game has not moved. What comes back is not an estimate of the odds but one sample of the
real fight under the real rules (squares, size, repel, fatigue, morale, the lot), which the
military lane can use as a signal beside the calibrated odds model, and which troop tests
can loop over (vary the stack or the script, host again).

One sample is one roll of the dice: a duel says what happened once, `p_win` says what
happens on average. Several duels of the same fight give a frequency; each costs a host.
"""
from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from dominions.formats import decode_2h, trn_battles, trn_provinces


@dataclass
class DuelResult:
    target: int
    taken: bool                       #: the province is ours in the copy's next turn
    fought: bool                      #: a battle block for the target exists in that turn file
    our_fought: dict[int, int] = field(default_factory=dict)      #: type -> n
    our_died: dict[int, int] = field(default_factory=dict)
    enemy_fought: dict[int, int] = field(default_factory=dict)
    enemy_died: dict[int, int] = field(default_factory=dict)
    survivors_at_target: int = 0
    error: str | None = None
    our_unknown: dict[int, int] = field(default_factory=dict)
    enemy_unknown: dict[int, int] = field(default_factory=dict)
    won: bool | None = None  # explicit inbox outcome, independent of casualty completeness

    @property
    def our_loss_share(self) -> float:
        n = sum(self.our_fought.values())
        return (sum(self.our_died.values()) / n) if n else 0.0

    def as_dict(self) -> dict:
        return {"target": self.target, "taken": self.taken, "fought": self.fought, "won": self.won,
                "our_fought": sum(self.our_fought.values()), "our_died": sum(self.our_died.values()),
                "enemy_fought": sum(self.enemy_fought.values()), "enemy_died": sum(self.enemy_died.values()),
                "loss_share": round(self.our_loss_share, 3), "error": self.error}


def duel(game_dir: Path, gamedata_db: Path, nation_file: str, nation_id: int, engine, *,
         commander_iid: int, target: int, unit_ids: list[int] | None = None,
         scratch_root: Path | None = None, keep: bool = False) -> DuelResult:
    """Host ONE copy of `game_dir` in which `commander_iid` (mustering `unit_ids` first when
    given) marches on `target`, and read the outcome. Never touches `game_dir`."""
    from dominions.gym.env import DominionsEnv, HostFailed, InvalidAction
    game_dir = Path(game_dir)
    root = Path(scratch_root) if scratch_root else Path(tempfile.mkdtemp(prefix="dom6_duel_"))
    root.mkdir(parents=True, exist_ok=True)
    clone = root / game_dir.name                 # the header names the game: the folder must match
    if clone.exists():
        shutil.rmtree(clone)
    shutil.copytree(game_dir, clone)
    try:
        from dominions.gym.env import HeadlessSealer
        env = DominionsEnv(game_dir=clone, gamedata_db=Path(gamedata_db), nation_file=nation_file,
                           engine=engine, nation_id=nation_id, sealer=HeadlessSealer())   # a real seal: an edited file
                                                                                    # without one hosts a hold

        env.begin_turn()
        cmd = next((c for c in env.commanders() if c.instance_id == commander_iid), None)
        if cmd is None:
            return DuelResult(target, False, False, error=f"commander {commander_iid} is not orderable in this turn")
        try:
            if unit_ids:
                # only units under nobody can be pulled in; the rest already march with their leader
                free = {r.instance_id for r in env.records() if r.squad_id in (None, 0)}
                wanted = [i for i in unit_ids if i in free]
                if wanted:
                    env.muster(cmd, wanted)
                cmd = next(c for c in env.commanders() if c.instance_id == commander_iid)
            env.move(cmd, int(target))
            env.step()
        except (HostFailed, InvalidAction, ValueError) as exc:
            return DuelResult(target, False, False, error=f"{type(exc).__name__}: {str(exc)[:160]}")
        return read_outcome(clone / f"{nation_file}.trn", Path(gamedata_db), nation_id, int(target))
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)


def message_winner(messages, nation_id, turn, target):
    """One explicit target battle only; repeated fights are ambiguous."""
    import struct

    from dominions.formats.message_outcomes import battle_outcome

    matches = []
    for message in messages:
        if message.get('type_code') != 4:
            continue
        header = bytes.fromhex(message['header_hex'])
        if len(header) >= 8 and struct.unpack_from('<I', header, 4)[0] == target:
            matches.append(message)
    if len(matches) != 1:
        return None
    result = battle_outcome(matches[0], nation_id, turn)
    if not result:
        return None
    return result['winner_side'] == result['observer_side']


def read_outcome(trn_path: Path, gamedata_db: Path, nation_id: int, target: int) -> DuelResult:
    """The duel's answer from the copy's next turn file."""
    data = Path(trn_path).read_bytes()
    hp = decode_2h.hp_by_type_from_db(Path(gamedata_db))
    owner = None
    try:
        for r in trn_provinces.read_provinces(data):
            if r.province_id == target:
                owner = r.owner
    except trn_provinces.NotATrnProvinceTable:
        pass
    from dominions.formats.trn_roster import current_records
    live = current_records(data, hp)
    ours_there = [u for u in live if u.nation == nation_id and u.province == target and 0 < u.current_hp < 2000]
    taken = owner == nation_id or (owner is None and bool(ours_there))
    battles = [b for b in trn_battles.find_battles(data, hp) if b.province == target]
    if not battles:
        return DuelResult(target, taken, False, survivors_at_target=len(ours_there))
    from dominions.formats.trn_messages import read_messages

    try:
        won = message_winner(read_messages(data, nation_id)['messages'], nation_id,
                             decode_2h.read_header(data).turn, target)
    except (ValueError, KeyError):
        won = None
    b = battles[-1]
    cas = trn_battles.casualties(b, live)
    incomplete = any(side.get("unknown") for side in cas.values())
    ours = cas.get(nation_id, {"fought": {}, "died": {}})
    enemy_f: dict[int, int] = {}
    enemy_d: dict[int, int] = {}
    enemy_unknown: dict[int, int] = {}
    for nation, side in cas.items():
        if nation == nation_id:
            continue
        for t, n in side["fought"].items():
            enemy_f[t] = enemy_f.get(t, 0) + n
        for t, n in side["died"].items():
            enemy_d[t] = enemy_d.get(t, 0) + n
        for t, n in side.get("unknown", {}).items():
            enemy_unknown[t] = enemy_unknown.get(t, 0) + n
    return DuelResult(target, taken, True, dict(ours["fought"]), dict(ours["died"]), enemy_f, enemy_d, len(ours_there),
                      error="battle casualty coverage incomplete; absent units are not verified deaths" if incomplete else None,
                      our_unknown=dict(ours.get("unknown", {})), enemy_unknown=enemy_unknown, won=won)
