#!/usr/bin/env python3
"""Headlessly produce a real turn-1 .trn for ANY nation, no client, no pretender design.

Recipe (proven 2026-08-30): create all-AI game -> host to turn 1 (AI designs each god +
capital) -> flip the target nation AI->human by 4 bytes in ftherlnd -> force-host writes
the human .trn. The 4 control fields live at fixed offsets inside the nation's record,
which begins right after the marker `86 22 <nid u16>`:
    +22  control     : AI=2 -> human=1
    +552 AI level    : 0 human, 1 easy, 2 normal, 3 difficult, 4 mighty, 5 master,
                       6 impossible (measured 2026-09-02, one lobby build per level)
    +566,+567        : 0xffff -> 0 (set by the human flip; measured 0xffff on human
                       AND AI seats of a lobby-built game, so not a control field)
The reverse, `flip_to_ai`, writes only the two measured bytes; the engine then
plays that nation with whatever god it holds (measured 2026-09-02: a designed
god uploaded to a human seat, the seat flipped to AI, played 40 turns as AI
with that god still in the field). The lowest nation id's record carries no
`86 22` marker (like province 1) and cannot be found this way -- fail loud.
"""
import os
import shutil
import signal
import struct
import subprocess
import sys
import time

DOM = os.path.expanduser("~/AI/dominions6/dom6_mac")
ENV = {**os.environ,
       "DOM6_LOCALMAPS": os.path.expanduser("~/.dominions6/maps"),
       "DOM6_CONF": os.path.expanduser("~/.dominions6")}

def run(args, save, wait=None, port=None):
    env = {**ENV, "DOM6_SAVE": save}
    if wait:  # background server, killed after `wait` s
        p = subprocess.Popen([DOM, *args], env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(wait)
        p.send_signal(signal.SIGKILL)
        p.wait()
    else:
        subprocess.run([DOM, *args], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)

AI_LEVEL_BYTE = {"human": 0, "easy": 1, "normal": 2, "difficult": 3, "mighty": 4,
                 "master": 5, "impossible": 6}


class NationRecordNotFound(LookupError):
    """No `86 22 <id>` marker: the lowest-id nation's record is untagged."""


def nation_record(d: bytes, nid: int) -> int:
    i = d.find(b"\x86\x22" + struct.pack("<H", nid))
    if i < 0:
        raise NationRecordNotFound(f"nation {nid} record marker not found")
    return i + 2

def flip_to_human(ftherlnd, nid):
    d = bytearray(open(ftherlnd, "rb").read())
    n = nation_record(d, nid)
    d[n+22] = 1
    d[n+552] = 0
    d[n+566] = 0
    d[n+567] = 0
    open(ftherlnd, "wb").write(d)

def flip_to_ai(ftherlnd, nid, level="normal"):
    """Hand a (human) seat to the engine's AI at `level`; its god stays."""
    if level not in AI_LEVEL_BYTE or level == "human":
        raise ValueError(f"AI level must be one of {[k for k in AI_LEVEL_BYTE if k != 'human']}, got {level!r}")
    d = bytearray(open(ftherlnd, "rb").read())
    n = nation_record(d, nid)
    d[n+22] = 2
    d[n+552] = AI_LEVEL_BYTE[level]
    open(ftherlnd, "wb").write(d)

def make(era, target, opponents, save_root, name):
    save = os.path.join(save_root)
    shutil.rmtree(save, ignore_errors=True)
    os.makedirs(save)
    ai = opponents + [target]  # ALL ai first, so every god is auto-designed
    args = ["--textonly", "--nosteam", "--newgame", "--era", str(era), "--randmap", "10"]
    for x in ai:
        args += ["--normai", str(x)]
    args += ["--masterpass", "tst", name]
    run(args, save)                                             # create
    run(["--textonly","--nosteam","--nowarnend","--tcpserver","--port",
         "16600","--statusdump",name], save, wait=20)           # host -> turn 1
    flip_to_human(os.path.join(save, name, "ftherlnd"), target) # AI -> human
    run(["--textonly","--nosteam","--nowarnend","--host",name], save)  # write .trn
    return os.path.join(save, name)

if __name__ == "__main__":
    era, target, name = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    opps = [int(x) for x in sys.argv[4].split(",")]
    d = make(era, target, opps, f"/tmp/{name}", name)
    trns = [f for f in os.listdir(d) if f.endswith(".trn")]
    print(f"era{era} nation{target}: .trn files = {trns}")
    for t in trns:
        print("  ", t, os.path.getsize(os.path.join(d, t)), "bytes")
