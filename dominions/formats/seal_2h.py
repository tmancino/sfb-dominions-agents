#!/usr/bin/env python3
"""Reproduce the Dominions 6 `.2h` integrity seal, so a hand-written orders file is
accepted by the host.

The host enforces a whole-file integrity check: `dom6 --verify` calls a tampered file
"corrupted" and `--host` drops a corrupted nation\'s orders (it reverts to hold). The
check is a 16-bit rolling checksum over the file EXCEPT its last two bytes, stored AS
those last two bytes, little-endian. It uses a fixed 256-entry table of 32-bit
constants lifted from the engine (the verifier subroutine at binary offset 0x35d040,
table at 0x5ba9c0) -- reproducing the engine\'s own computation rather than guessing a
CRC, which never matched.

`seal(data)` returns `data` with a correct trailing checksum. After editing orders with
`write_battle_setup` / `write_move_order`, seal the bytes and the file hosts headlessly:
no client, no GUI. Verified end to end -- an edited-then-sealed march executed on host
where the same edit unsealed was dropped.
"""
from __future__ import annotations

import base64
import struct

#: 256 32-bit constants, extracted from the engine\'s checksum table.
_TABLE = struct.unpack("<256I", base64.b64decode(
    "Z0WLa8YjezJpmDxkc0gzZlHcsHT/XEkZSpToKuxYVWIpH44jzXzoRrpYGz2r135Q8kGxLvset0Hj"
    "qeJ5RuFFdXwAX1HCYtBbVAggEvgnsU0bIxYC6OkWH+fNkBGNQ+9mdg8OFFolUjMu+ZwQY3LtDTPC"
    "3H+f1+8bycSnQZoHaGtm+2pOMl3kJQ1Qm1G31xtDMbotP1jkg3yjMHElWtm7YiVhbENdiYxiBbE6"
    "MxejHXJYqEMk6VodLV6EY2fUqKJ1q73tCLKMg3nN0FNDxuADC5t2mhi0nuRUVCTzcRGGqCwOxDYI"
    "gh2QAnT4lTpBhhMIIfV/Hj29PXzcjXtzh/DqbHAaIiLp3RZFPsgGMKHUT2FBwppB4fh3VfytC0Rn"
    "IwcFPoIEOAFfRnd+xiR3lypIXOq5YyTcSohea9PqUZZ3US2P1wtYOKQ+FVxYVTgqTqZw7EIjarB8"
    "SCo71E4d+wZacjKa2CyvzORXPI1telSPWEvsiSJUGBvpbdt/QzhcpER2Avn/MhpISmj+eJRXQ7ua"
    "dPtAwj36JqAbqt6heTrDxnX7heYSKaXGcNHtDlLmP0o3BfBOTzzB+SN8t5tklMdaJ3VlODnYD/Ec"
    "vhUBGGGoWyOJjDlH+elPNVyvtRW7JhJ0qLY0DZk8IxAPtmo/lUBXYbFXDH7rNa538eSbV7NQDDEF"
    "fvhf710wL/cLpyUAv7od6YTQSqHqSB86goET5Qq3XcqPDxALcJBly0oBFdB/Xl9IMYoJRwKdeWRH"
    "uQa9lsJCHxKOFiNduh4ePx5mqJ7HXRxHClR77tN7ZMXZUcX9PmEUK/cLc3tEEVo+lkLFggMKXrHy"
    "CEsjMhp50w87Yy/raDuBYklw37ZgZO6lBiQGMxQRyv9/nnAnGgkR6nHcWQ8QquC3f9Rb6was2W1v"
    "8hFCCRteiAAQISd2r6gETDtwFhczfuEUzeciMuMO3nRQxetoSNb2LUfUt0YVwypKXAHuObtP/Fdv"
    "AcEMIoTxQxkB72C6JPMmm1cBf30w2kn1pVVwCze4X+EegFAarIgEHAG4X3+Pp2ojvXJ2+FrHbylw"
    "X2r4GF59pDQ1XxuCoXMTd+Z9tVVcVcoqpj9O5/wU6NM9apgSyXEy9toJOJkpU+Dovx95ypJQTVxU"
    "HT3qrVk0Go8ovF0VKl9unx1OG34Jd4IIUfrFoBzLS1hTbCheQQX9WHysatgjhtTmRSH+EFwr+n8O"
    "qpFZPBpZ2EtVat94oqq3Ob6NDStw7IBstSGeN3PjaQA7FycsBAmbTFy3p2rTKfAdNv91VpRQ0T2z"
    "ErA9r8kIJ+KsJVvw/F0X5OOXT54KOwVPa/00Mv8VWRWNQ1ZJMZ5R/UpuLIK1oRdOLvdNqbVGUA=="))


def checksum(data: bytes) -> int:
    """The engine\'s 16-bit rolling checksum of `data` (the whole buffer)."""
    state = 0
    for b in data:
        state = (_TABLE[(b + state) & 0xFF] + state) & 0xFFFFFFFF
    return state & 0xFFFF


def seal(data: bytes) -> bytes:
    """Return `data` with a valid seal: the checksum of all but the last two bytes,
    written into those two bytes, little-endian. That is exactly what the engine stores,
    so the result passes `--verify` and is honoured by `--host`."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("seal expects a bytes-like orders file")
    if len(data) < 2:
        raise ValueError("a .2h is at least the header; got %d bytes" % len(data))
    return bytes(data[:-2]) + struct.pack("<H", checksum(data[:-2]))


#: Byte 30 is the client's own "this turn is not finished" flag. Measured 2026-09-04 by
#: driving the real client to Options -> "Save game and quit" on a live game and diffing the
#: file it wrote against every ended file we hold: 1 in the saved-unfinished file, 0 in all six
#: ended ones. The engine's `--host` forces a turn either way (that is what "host now" means);
#: the flag is what the client shows as "Turn unfinished" and what a waiting server reads.
UNFINISHED_BYTE = 30


def mark_unfinished(data: bytes, unfinished: bool = True) -> bytes:
    """Return `data` marked as a SAVED-but-not-submitted turn (or as finished), resealed.

    This is the file the client writes for "Save game and quit": the orders are all there and
    the seal is valid, but the turn is not offered as complete.
    """
    out = bytearray(data)
    out[UNFINISHED_BYTE] = 1 if unfinished else 0
    return seal(bytes(out))


def is_unfinished(data: bytes) -> bool:
    return bool(data[UNFINISHED_BYTE])


def is_sealed(data: bytes) -> bool:
    """True if `data` already carries a valid seal."""
    return len(data) >= 2 and struct.pack("<H", checksum(data[:-2])) == bytes(data[-2:])
