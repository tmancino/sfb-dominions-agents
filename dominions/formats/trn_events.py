"""Province EVENT MESSAGES in a `.trn`: what the engine tells the player happened in each
province -- attacks, revolts, finds, plagues, conquests.

Each province record (`trn_provinces`) carries, after its fixed fields, a run of obfuscated
strings (XOR 0x4f) of the form "<Early|Late> <Season> in the year N of the ascension wars:
<message>", newest last, up to the record terminator. `read_events` returns them decoded:
(province, season, year, message). Measured 2026-09-05 on 1,500 turn files: 2,187 messages,
from "A barbarian horde has attacked" to "A festival was held ... faith has increased".
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from dominions.formats import trn_provinces

_MARK = b"\x3c\x01\x3d\x01\xff\x00\x00"        #: the fixed fields end here; the strings follow
_END = b"\xff\xff\x00\x00\xff"                  #: the record terminator
_HEADER = re.compile(r"(Early |Late )?(Spring|Summer|Fall|Winter) in the year (\d+) of the ascension wars:\s*")


@dataclass(frozen=True)
class ProvinceEvent:
    province: int
    season: str            #: e.g. "Early Fall"
    year: int
    message: str


def _strings(rec: bytes) -> str:
    # Exact prefixes observed in native province records. Their differing
    # property layouts do not imply differing event string encodings.
    markers = (bytes.fromhex("3c01ff0000"), _MARK, bytes.fromhex("38013c01ff0000"), b"\x3c\x01\x3d\x01\xff\x5a\x00",
               b"\x32\x01\x38\x01\x3c\x01\xff\x00\x00")
    starts = [(rec.find(marker), len(marker)) for marker in markers]
    h, size = min(((i, n) for i, n in starts if i >= 0), default=(-1, 0))
    e = rec.rfind(_END)
    if h == -1 or e == -1 or e <= h + size:
        return ""
    body = rec[h + size: e].split(b"\x4f", 1)[0]
    # Zero is the encoded letter O; only 0x4f terminates this string.
    return bytes(b ^ 0x4f for b in body).decode("latin-1")


def read_events(data: bytes) -> list[ProvinceEvent]:
    """Every event message every province record in `data` carries, in record order."""
    try:
        recs = trn_provinces.read_provinces(data)
    except trn_provinces.NotATrnProvinceTable:
        return []
    offs = sorted(r.offset for r in recs)
    by_off = {r.offset: r.province_id for r in recs}
    out: list[ProvinceEvent] = []
    for i, o in enumerate(offs):
        rec = data[o: offs[i + 1] if i + 1 < len(offs) else o + 2000]
        text = _strings(rec)
        heads = list(_HEADER.finditer(text))
        for k, m in enumerate(heads):
            msg = text[m.end(): heads[k + 1].start() if k + 1 < len(heads) else len(text)]
            msg = re.sub(r"[^\x20-\x7e]+", " ", msg)
            msg = re.sub(r"\s+", " ", msg).strip().rstrip(".").strip()
            if msg:
                out.append(ProvinceEvent(by_off[o], f"{(m.group(1) or '').strip()} {m.group(2)}".strip(), int(m.group(3)), msg))
    return out
