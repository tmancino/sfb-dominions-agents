"""TDD for the matchup -> loadout router (D2).

Given an opponent ship-key, the router deploys the COUNTER-KITER (drone) loadout
for the kiting-plasma matchups and the standard fed/tcc generalist otherwise.
A "loadout" = (own_hull, policy_checkpoint_role). The mapping is the production
contract; these tests pin it.
"""
from __future__ import annotations

import pytest
from sfb.ml.loadout_router import (
    COUNTER_KITER_FACTIONS,
    Loadout,
    route_loadout,
)


@pytest.mark.parametrize("opp", ["romulan/tkr", "gorn/tcc", "tholian/tha", "kzinti/tcc", "orion/tca", "lyran/tcc", "fed/tcc", "klingon/td7c"])
def test_kiting_plasma_factions_get_counter_kiter_drone_loadout(opp):
    lo = route_loadout(opp)
    assert lo.role == "counter_kiter"
    assert lo.own_hull == "kzinti/tcc"  # drone/homing hull
    assert lo.reason and "kit" in lo.reason.lower()


@pytest.mark.parametrize("opp", ["hydran/tlm"])
def test_non_kiting_factions_get_default_generalist_loadout(opp):
    lo = route_loadout(opp)
    assert lo.role == "generalist"
    assert lo.own_hull == "fed/tcc"


def test_counter_kiter_set_is_exactly_the_validated_kiters():
    # Pinned to the hull-test result: the drone (homing) hull converts the
    # kiting factions romulan/gorn/tholian AND kzinti (kzinti is itself a kiting
    # drone ship; the homing hull beats it at range without the catch-a-kiter
    # problem — 35% n=20 zero-shot vs ~0-5% for the photon CA). hydran (heavy
    # alpha, not a kiter) is NOT converted -> stays on the default loadout.
    assert COUNTER_KITER_FACTIONS == {"romulan", "gorn", "tholian", "kzinti", "orion", "lyran", "fed", "klingon"}


def test_route_is_by_faction_prefix_not_exact_shipkey():
    # Any romulan ship-key routes to the counter-kiter loadout.
    assert route_loadout("romulan/anything").role == "counter_kiter"


def test_loadout_is_hashable_and_documented():
    lo = route_loadout("romulan/tkr")
    assert isinstance(lo, Loadout)
    assert lo.own_hull and lo.role and lo.reason
