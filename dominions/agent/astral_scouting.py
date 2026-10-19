"""Native-bounded Astral Projection reconnaissance for current objectives.

Dominions 6.37 showed that UI ritual range equals shortest decoded map distance
for samples 0 through 5, including mountain/river/special-border connections,
and explicitly displayed maximum 7.  The probe map's greatest distance from
the caster is 5, so a native distance-8 rejection could not be sampled there.

WHAT THE SPELL IS (game manual p.223, "Astral Rituals"): "Each casting of this
ritual allows the mage to scry on one province.  Duration: 1 month + 1 / extra
astral pearl."  It deals no damage (the table prints "-"); gamedata's `damage`
column 37 is the effect argument of effect 82, not a damage number.  The mage's
mind travels on a silvery cord "which can be detected by unfriendly Astral
mages.  Once detected, the cord of the mage can be severed".  So every cast
costs 2 pearls, a mage-turn, AND an exposure roll -- three reasons a look we
already have is not free.

WHY THE THREE GATES (user directive 2026-09-18, after watching a live game):
"we need to cast these only when 1) its important key, and 2) we don't have a
scout within range, and 3) we haven't looked at it in a few turns (no need to
look every turn)."  Measured on the live V12 coordinate
`dominions_ulm_ma.199`: province 78 was re-scried on each of turns 120-126
(seven consecutive one-month looks), five mages scried five provinces on turn
129 alone, and province 63 was scried again on 133 and 134 after a 132 look.
Two of the turn-132 targets (63 at 975 gold, 74 at 874) sat near the BOTTOM of
that turn's 91-province `belief_province_value` ranking.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from dominions.agent.research_state import observed_levels
from dominions.agent.tactics.scouting import _priority_targets
from dominions.agent.types import ProposedOrder

SPELL_ID = 643
NATIVE_MAX_RANGE = 7
GEM_COST = 2

#: The value a fresh look resolves is one border-information share of the
#: province's own worth -- the same share `tactics/scouting.reconnaissance_gaps`
#: already pays a scout to walk there for (`beliefs/gaps.SHARE_ENEMY_BORDER`).
#: Priced against the pearls at the lab-standard 40 gold/gem already used by
#: `research_equipment.forge_choice` and `hammer_pipeline`, the cut lands at
#: 1,000 gold of province value.
_DEFAULTS = {
    'enabled': True,
    'max_casts_per_turn': 2,
    'gem_gold': 40.0,
    'info_share': 0.08,
    'rescry_interval_turns': 4,
}


def policy(path=None) -> dict:
    """Levers, from `configs/astral_scouting.yaml` when it exists."""
    from omegaconf import OmegaConf

    path = Path(path) if path else (
        Path(__file__).resolve().parents[1] / 'configs/astral_scouting.yaml')
    out = dict(_DEFAULTS)
    if path.is_file():
        out.update(OmegaConf.to_container(OmegaConf.load(path), resolve=True) or {})
    return out


def _already_watched(obs, orders, target: int) -> str | None:
    """Standing visibility on `target`: a unit of ours there, or one arriving."""
    for unit in obs.units:
        if (unit.get('nation') == obs.nation_id
                and (unit.get('current_hp') or 0) > 0
                and int(unit.get('province') or 0) == target):
            return f'own unit {unit.get("instance_id")} stands in province {target}'
    for order in orders:
        if (order.method in ('sneak', 'move')
                and int(order.args.get('destination') or 0) == target):
            return (f'commander {order.commander_iid} is ordered to '
                    f'{order.method} into province {target} this turn')
    return None


def _last_scry_turn(store, target: int) -> int | None:
    """Most recent turn an Astral Projection on `target` was actually issued.

    `order_audit` -- the capability audit the coordinator already writes for
    every order, applied or refused -- IS the per-target memory; no new table.
    """
    if store is None:
        return None
    seen = None
    for row in store.read('order_audit'):
        if not row.get('applied') or row.get('method') != 'cast_ritual':
            continue
        try:
            args = json.loads(row.get('args') or '{}')
        except ValueError:
            continue
        if int(args.get('spell_id') or 0) != SPELL_ID:
            continue
        if int(args.get('target_province') or -1) != target:
            continue
        turn = row.get('turn')
        if isinstance(turn, int) and (seen is None or turn > seen):
            seen = turn
    return seen


def _province_value_gold(store, turn: int, target: int) -> float | None:
    if store is None:
        return None
    for row in store.read('belief_province_value', turn=turn, province=target):
        value = row.get('value_gold')
        if isinstance(value, (int, float)):
            return float(value)
    return None


def admit(obs, orders, target: int, *, store, levers) -> tuple[bool, str]:
    """The user's three conditions, each answered from a belief already kept.

    Returns (admitted, why).  Fails CLOSED without a belief store: importance
    and recency are unverifiable then, and an unverifiable pearl is a defect.
    """
    if store is None:
        return False, 'no belief store: importance and last-look are unverifiable'
    value_gold = _province_value_gold(store, obs.turn, target)
    if value_gold is None:
        return False, f'province {target} has no belief_province_value this turn'
    payoff = value_gold * float(levers['info_share'])
    price = GEM_COST * float(levers['gem_gold'])
    if payoff < price:
        return False, (f'province {target} worth {value_gold:.0f} gold: one look is '
                       f'{payoff:.0f} gold-eq, under the {price:.0f} gold of pearls')
    watched = _already_watched(obs, orders, target)
    if watched:
        return False, f'already watched -- {watched}'
    last = _last_scry_turn(store, target)
    interval = int(levers['rescry_interval_turns'])
    if last is not None and obs.turn - last < interval:
        return False, (f'scried on turn {last}, {obs.turn - last} turn(s) ago; '
                       f're-scry interval is {interval}')
    return True, (f'province {target} worth {value_gold:.0f} gold, unwatched, '
                  f'last scried {"never" if last is None else f"turn {last}"}')


def _verified_distance(provinces, source, target):
    """Shortest symmetric decoded-map distance, bounded by native UI samples."""
    neighbours = {
        int(pid): {int(n) for n in p.get('neighbours', []) if int(n) in provinces}
        for pid, p in provinces.items()
    }
    distance = {source: 0}
    frontier = [source]
    while frontier:
        here = frontier.pop(0)
        if here == target:
            return distance[here]
        if distance[here] == NATIVE_MAX_RANGE:
            continue
        for nxt in sorted(neighbours.get(here, ())):
            # Only edges actually traversed by this witness must be reciprocal.
            # An unrelated partial/asymmetric corner of the map cannot veto it.
            if here not in neighbours.get(nxt, set()):
                continue
            if nxt not in distance:
                distance[nxt] = distance[here] + 1
                frontier.append(nxt)
    return None


def candidate(obs, ctx, orders, *, gamedata_db, excluded_targets=(),
              excluded_casters=(), store=None, levers=None, refusals=None):
    """Return one research-order replacement for a stale intended target.

    Live range legality uses shortest distance over reciprocal decoded map
    connections and the native UI's explicit maximum of seven.

    ``excluded_casters`` are commanders a castable global enchantment has a
    standing first claim on this turn.  A scry is re-orderable next turn; the
    global is bought once per world, so it is served first.

    ``store`` is the belief store.  Every target must clear `admit` -- the
    user's importance / already-watched / recency conditions -- and the reason a
    target was turned away is appended to ``refusals`` when one is supplied, so
    the autopsy can count the looks this gate saved.
    """
    levers = dict(_DEFAULTS) if levers is None else dict(levers)
    if not levers.get('enabled', True):
        return None
    targets = _priority_targets(obs, ctx)
    if not targets or not gamedata_db:
        return None
    provinces = {int(p['province_id']): p for p in obs.provinces}
    features = getattr(ctx, 'features', {}) or {}
    ordered_targets = []
    for value in (features.get('trajectory') or {}, features.get('campaign_focus') or {}):
        if value.get('turn') != obs.turn:
            continue
        throne = value.get('throne_objective') or {}
        if throne.get('province') is not None:
            ordered_targets.append(int(throne['province']))
        ordered_targets.extend(int(pid) for pid in value.get('goal_provinces') or ())
    ordered_targets.extend(sorted(targets - set(ordered_targets)))
    excluded = {int(pid) for pid in excluded_targets}
    stale = [pid for pid in dict.fromkeys(ordered_targets)
             if pid not in excluded and pid in provinces and not any(
        r.get('turn') == obs.turn for r in provinces[pid].get('scout_message_reports', []))]
    # The user's three conditions, before a single pearl is priced.
    admitted = []
    for pid in stale:
        ok, why = admit(obs, orders, pid, store=store, levers=levers)
        if ok:
            admitted.append(pid)
        elif refusals is not None:
            refusals.append({'target': pid, 'turn': obs.turn, 'reason': why})
    stale = admitted
    if not stale:
        return None
    with sqlite3.connect(Path(gamedata_db).resolve().as_uri() + '?mode=ro', uri=True) as con:
        row = con.execute(
            'SELECT school,researchlevel,path1,pathlevel1,gemcost FROM spells WHERE id=?',
            (str(SPELL_ID),)
        ).fetchone()
    if row is None or tuple(map(int, row)) != (2, 1, 4, 1, 2):
        return None
    levels = observed_levels(obs)
    if levels.get(int(row[0]), -1) < int(row[1]):
        return None
    if ((obs.nation_state or {}).get('gem_stock_by_path') or {}).get('astral', 0) < 2:
        return None
    units = {int(u['instance_id']): u for u in obs.units}
    reserved = {int(iid) for iid in excluded_casters}
    for prior in orders:
        if (prior.method != 'set_map_order' or prior.args.get('order_code') != 4
                or prior.commander_iid in reserved):
            continue
        mage = units.get(prior.commander_iid, {})
        inv = mage.get('combat_inventory') or {}
        paths = inv.get('stored_magic_paths') or {}
        source = provinces.get(int(mage.get('province') or 0), {})
        if (mage.get('nation') != obs.nation_id or not mage.get('is_commander')
                or (mage.get('current_hp') or 0) <= 0 or inv.get('known') is not True
                or inv.get('turn') != obs.turn or paths.get('S', 0) < 1
                or source.get('owner') != obs.nation_id or not source.get('has_lab')
                or source.get('under_siege')):
            continue
        for target in stale:
            distance = _verified_distance(provinces, source['province_id'], target)
            if distance is not None:
                return {
                    'replaces': prior,
                    'order': ProposedOrder('cast_ritual', prior.commander_iid,
                                           {'spell_id': SPELL_ID, 'target_province': target}),
                    'gem_path': 'astral', 'gem_cost': 2, 'target': target,
                    'range_evidence': {
                        'source': source['province_id'], 'target': target,
                        'range': distance, 'native_verified_samples_through': 5,
                        'native_ui_max': 7, 'basis': 'decoded_map/native_ui_0_through_5',
                    },
                }
    return None
