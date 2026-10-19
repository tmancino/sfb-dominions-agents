"""Hover-cap on the range-band bonus (contact->kill reward rebalance).

The per-step range-band bonus let a policy farm large cumulative reward by
HOVERING in-band without killing (diagnosed dense-shaping local optimum). The
band_bonus_episode_cap (default 0=off) stops paying the positive band bonus once
the episode total reaches the cap, so the band GUIDES toward contact but cannot
dominate the terminal kill reward (Goodhart guardrail).
"""
from dataclasses import replace

from sfb.feedback.shaping_config import SHAPINGConfig


def test_cap_field_defaults_off():
    assert SHAPINGConfig().band_bonus_episode_cap == 0.0


def _grant_sequence(cap, bonus, n):
    # Mirror the env._capped_band_bonus accounting in isolation.
    sc = replace(SHAPINGConfig(), band_bonus_episode_cap=cap)
    total = {'a': 0.0}
    out = []
    for _ in range(n):
        c = sc.band_bonus_episode_cap or 0.0
        if c <= 0.0 or bonus <= 0.0:
            out.append(bonus)
            continue
        spent = total['a']
        rem = c - spent
        if rem <= 0.0:
            out.append(0.0)
            continue
        g = min(bonus, rem)
        total['a'] = spent + g
        out.append(g)
    return out


def test_cap_stops_paying_at_episode_total():
    grants = _grant_sequence(cap=1.0, bonus=0.3, n=6)
    assert abs(sum(grants) - 1.0) < 1e-9          # capped at 1.0
    assert grants[:3] == [0.3, 0.3, 0.3]          # full until near cap
    assert grants[-1] == 0.0                       # zero once capped


def test_uncapped_when_cap_zero():
    grants = _grant_sequence(cap=0.0, bonus=0.3, n=6)
    assert abs(sum(grants) - 1.8) < 1e-9          # legacy: every step pays


def test_cap_overridable_via_replace():
    c = replace(SHAPINGConfig(), band_bonus_episode_cap=12.0)
    assert c.band_bonus_episode_cap == 12.0


def test_close_range_floor_defaults_off():
    assert SHAPINGConfig().close_range_floor == 0.0


def test_close_range_floor_overridable():
    c = replace(SHAPINGConfig(), close_range_floor=0.05)
    assert c.close_range_floor == 0.05


def test_floor_is_independent_of_band_cap():
    # The floor and the cap are distinct knobs: the floor is meant to be
    # applied UNCAPPED (the env adds it outside _capped_band_bonus), so a
    # config can cap the hover bonus AND keep a close-range pull-in gradient.
    c = replace(SHAPINGConfig(), band_bonus_episode_cap=18.0, close_range_floor=0.05)
    assert c.band_bonus_episode_cap == 18.0
    assert c.close_range_floor == 0.05


def test_damage_delta_field_defaults_off():
    assert SHAPINGConfig().damage_delta_per_pt == 0.0


def test_damage_delta_overridable():
    c = replace(SHAPINGConfig(), damage_delta_per_pt=0.1)
    assert c.damage_delta_per_pt == 0.1


def test_full_contact_kill_override_set_composes():
    # The sanity-3 override bundle composes cleanly on SHAPINGConfig.
    c = replace(SHAPINGConfig(), band_bonus_episode_cap=18.0,
                damage_dealt_per_pt=0.16, damage_taken_per_pt=0.03,
                close_range_floor=0.05, damage_delta_per_pt=0.10)
    assert c.damage_delta_per_pt == 0.10
    assert c.damage_dealt_per_pt == 0.16
    assert c.close_range_floor == 0.05


def test_drone_launch_bonus_defaults_off():
    assert SHAPINGConfig().drone_launch_bonus == 0.0


def test_drone_launch_bonus_overridable():
    c = replace(SHAPINGConfig(), drone_launch_bonus=0.3)
    assert c.drone_launch_bonus == 0.3


def test_sanity4_override_bundle_composes():
    # The full sanity-4 override bundle composes cleanly.
    c = replace(SHAPINGConfig(), band_bonus_episode_cap=18.0,
                damage_dealt_per_pt=0.18, damage_taken_per_pt=0.03,
                close_range_floor=0.05, damage_delta_per_pt=0.06,
                drone_launch_bonus=0.3)
    assert c.damage_dealt_per_pt == 0.18
    assert c.damage_delta_per_pt == 0.06
    assert c.drone_launch_bonus == 0.3
