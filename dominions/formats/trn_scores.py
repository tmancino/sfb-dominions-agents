#!/usr/bin/env python3
"""The SCORE ROWS a `.trn` carries: per nation, per turn, the eight scoreboard numbers the
engine's own `scores.html` shows -- provinces, forts, income, gem income, research,
dominion, army size, victory points (throne points held). When the game exposes score
graphs the block holds every nation's rows, which is `nation.other.scoregraphs` in the
observation registry; our own row is always there.

Layout: each history entry is eleven little-endian u16 words: turn index,
nation, provinces, forts, income, gem income, auxiliary value, research,
dominion, army score, victory points. Entries repeat the nation order for
successive turns and end with a 0xFFFF turn sentinel. The parser below reads
from the nation word, so its eleventh word belongs to the following entry.

Validated against 138 preserved native reports in September 2026. The
auxiliary value is retained only for structural scanning; its semantics are
not established. Current own-province counts match independent province
observations in that corpus. Other statistics and arbitrary format variants
still require independent validation.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

ROW = 22
COLUMNS = ("nation", "provinces", "forts", "income", "gem_income", "col5", "research", "dominion", "army", "victory_points", "col10")


@dataclass(frozen=True)
class ScoreRow:
    turn_index: int      # 0 = the oldest turn in the block; the last index is the turn before this .trn's own
    nation: int
    provinces: int
    forts: int
    income: int
    gem_income: int
    research: int
    dominion: int
    army: int
    victory_points: int


def _plausible(w: tuple[int, ...]) -> bool:
    nation, prov, forts, income, gems, c5, research, dom, army, vp, c10 = w
    return (1 <= nation <= 250 and prov <= 2000 and forts <= 500 and income <= 60000 and gems <= 5000 and 0 <= c5 <= 0xFFFF
            and research <= 30000 and dom <= 20000 and army <= 60000 and vp <= 200 and 0 <= c10 <= 0xFFFF)


def read_score_rows(data: bytes, *, search_tail: int | None = None) -> list[ScoreRow]:
    """Every score row in the block (see the module docstring), oldest turn first."""
    start = 2 if search_tail is None else max(2, len(data) - search_tail)
    best = []
    ambiguous = False
    for o in range(start, len(data) - ROW + 1):
        # Native history rows start with a turn index two bytes before nation.
        if struct.unpack_from('<H', data, o - 2)[0] != 0:
            continue
        run = []
        q = o
        while q + ROW <= len(data):
            w = struct.unpack_from('<11H', data, q)
            if not _plausible(w):
                break
            run.append((q, w))
            q += ROW
            if w[10] == 0xFFFF:
                break
        if len(run) < 2:
            continue
        order = []
        for q, w in run:
            if w[0] in order:
                break
            order.append(w[0])
        if not order or len(run) % len(order):
            continue
        if any(w[0] != order[i % len(order)] or
               struct.unpack_from('<H', data, q - 2)[0] != i // len(order)
               for i, (q, w) in enumerate(run)):
            continue
        if run[-1][1][10] != 0xFFFF:
            continue  # partial histories cannot be advertised as current
        if len(run) > len(best):
            best = run
            ambiguous = False
        elif len(run) == len(best) and run != best:
            ambiguous = True
    if not best or ambiguous:
        return []
    order = []
    for _, w in best:
        if w[0] in order:
            break
        order.append(w[0])
    return [ScoreRow(turn_index=i // len(order), nation=w[0], provinces=w[1], forts=w[2], income=w[3],
                    gem_income=w[4], research=w[6], dominion=w[7], army=w[8], victory_points=w[9])
            for i, (_, w) in enumerate(best)]


def latest(rows: list[ScoreRow]) -> dict[int, ScoreRow]:
    """nation -> its most recent row."""
    out: dict[int, ScoreRow] = {}
    for r in rows:
        if r.nation not in out or r.turn_index >= out[r.nation].turn_index:
            out[r.nation] = r
    return out
