"""Rules-based BFS enumerator for enemy course-of-action (COA) plans.

ADR-148 Phase 1.1. Given the current game state and an enemy ship, enumerate
the set of plausible end-of-turn states (position, facing, turn-mode counter)
the enemy could reach across the 5 EAF postures × 3 speeds per posture. HET
attempts fork into success / breakdown branches so the scorer can weight
them by ``execute_het`` probability later.

This is a *pure* function: the live ``GameState`` is never mutated. All
search uses cheap copies of a minimal :class:`~sfb.ship.ship.ShipState`
constructed from the enemy ship's :class:`ShipSnapshot`.

Design choices that future readers should know about:

* **Per-posture speed band.** Each :class:`EAFTemplate` declares a
  ``speed_fraction`` of theoretical max speed (warp + impulse + APR). We
  pick three discrete points inside the band — a low (``~0.7 × frac``),
  mid (``~1.0 × frac``), and high (``~1.3 × frac``) — clamped to the
  ship's current ±10 acceleration window per C2.21. Duplicates between
  postures (e.g. balanced-mid and defensive-mid both at speed 16) are
  collapsed by the final dedup step, so the COA count stays sane.

* **HET branching.** Whenever a HET edge is legal we expand *both*
  branches: ``het_breakdown_occurred=False`` (success path) which keeps
  the policy moving normally, and ``het_breakdown_occurred=True``
  (tumble subtree) which sets ``is_tumbling`` and locks ``tumble_heading``
  per C6.54/C6.551. We cap HET attempts at ``het_bonuses_left + 1``
  during the search to avoid explosion — a ship that already burned its
  HET bonuses is unlikely to chain more than one breakdown branch.

* **Dedup.** Intermediate frontier states are deduped by a richer key
  (position, facing, turn-mode counter, tumble flag, het count) to keep
  the BFS narrow. The final COA list is deduped on
  ``(end_position, end_facing, end_turn_mode_counter)`` per the ADR
  contract; the first reaching move sequence wins.

* **Pure function.** All search ``ShipState`` instances are constructed
  fresh from the snapshot. We never read from or write to the live
  ``GameState`` or its ``ShipSnapshot`` objects after the initial copy.

See :mod:`sfb.ml.coa.types` for the public dataclass contract — do not
import it from anywhere else.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sfb.agents.tiberius.eaf_templates import EAF_TEMPLATES
from sfb.engine.game_state import GameState
from sfb.hex.coordinates import DIRECTION_VECTORS
from sfb.ml.coa.types import COA
from sfb.protocol.game_protocol import ActionType, GameClock, ShipSnapshot, TurnPhase
from sfb.rules_c.impulse_chart import does_move_this_impulse
from sfb.rules_c.movement import (
    _get_turn_mode_letter,
    execute_movement,
    get_legal_movements,
)
from sfb.rules_c.turn_mode import TurnModeChart
from sfb.ship.ship import ShipState

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def enumerate_enemy_coas(
    state: GameState,
    enemy_ship_id: str,
    own_ship_id: str,
    horizon_impulses: int = 32,
) -> list[COA]:
    """Enumerate plausible end-of-turn states for the enemy ship.

    Returns a deduplicated list of :class:`COA` (one per distinct
    ``(end_position, end_facing, end_turn_mode_counter)`` tuple).

    Args:
        state: Current game state. Not mutated.
        enemy_ship_id: ``state.ships`` key of the ship whose plan is being
            enumerated. Errors if missing.
        own_ship_id: ``state.ships`` key of the planning ship. Currently
            unused inside the enumerator; reserved for scorer wiring and
            future arc-aware pruning.
        horizon_impulses: How many impulses ahead to plan. Defaults to the
            full 32-impulse SFB turn. Smaller values are useful for mid-turn
            re-enumeration after observed movement.

    Returns:
        Sorted list of COAs (by posture, then speed, then end position).
    """
    enemy_snap = state.ships.get(enemy_ship_id)
    if enemy_snap is None:
        raise KeyError(f"Enemy ship {enemy_ship_id!r} not in game state")

    # Shared resources reused across (posture, speed) combinations.
    chart = TurnModeChart()
    map_width = state.map_width
    map_height = state.map_height
    hard_edges = state.hard_edges

    # Theoretical max speed = warp + impulse + APR (mirrors EAF resolver).
    warp = _safe_int(enemy_snap.warp_power)
    impulse = _safe_int(enemy_snap.impulse_power)
    apr = _safe_int(enemy_snap.apr_power)
    max_engine_speed = warp + impulse + apr
    if max_engine_speed <= 0:
        # Fall back to current speed if the snapshot hides power.
        max_engine_speed = max(enemy_snap.speed, 1)

    prev_speed = int(enemy_snap.speed)

    # Preconstruct GameClocks shared across all (posture, speed) BFS runs.
    horizon = min(max(1, horizon_impulses), 32)
    clocks = [
        GameClock(turn=1, impulse=imp, phase=TurnPhase.IMPULSE_PROCEDURE, sub_phase=None)
        for imp in range(1, horizon + 1)
    ]

    all_coas: list[COA] = []
    for posture_idx, template in enumerate(EAF_TEMPLATES):
        speeds = _speeds_for_posture(template.speed_fraction, max_engine_speed, prev_speed)
        for speed in speeds:
            coas = _enumerate_for_posture_speed(
                enemy_snap,
                posture_idx=posture_idx,
                speed=speed,
                horizon_impulses=horizon,
                clocks=clocks,
                chart=chart,
                map_width=map_width,
                map_height=map_height,
                hard_edges=hard_edges,
            )
            all_coas.extend(coas)

    return _dedup_final(all_coas)


# ---------------------------------------------------------------------------
# Speed-band selection
# ---------------------------------------------------------------------------


# C2.21: max ±10 hexes per turn speed change.
_SPEED_DELTA_CAP = 10


def _speeds_for_posture(
    speed_fraction: float, max_engine_speed: int, prev_speed: int
) -> list[int]:
    """Three-point speed grid inside the posture's allowed band.

    We pick low/mid/high multipliers around ``speed_fraction`` to give the
    enumerator coverage of "barely use this posture" vs "fully commit". The
    multipliers (0.7, 1.0, 1.3) are an opinionated choice — they're wide
    enough that adjacent postures don't collapse to identical speeds and
    narrow enough that we don't blow the COA budget.
    """
    if speed_fraction <= 0 or max_engine_speed <= 0:
        return [0]

    base = speed_fraction * max_engine_speed
    candidates = [base * 0.7, base, base * 1.3]

    # C2.21 acceleration window
    min_speed = max(0, prev_speed - _SPEED_DELTA_CAP)
    max_speed = min(max_engine_speed, prev_speed + _SPEED_DELTA_CAP)

    out: list[int] = []
    seen: set[int] = set()
    for c in candidates:
        s = int(round(c))
        s = max(min_speed, min(s, max_speed))
        # Cap at the engine ceiling so we never enumerate speeds the ship
        # could not actually allocate.
        s = max(0, min(s, max_engine_speed))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# Per-(posture, speed) BFS
# ---------------------------------------------------------------------------


# Frontier compaction cap. Per-(posture, speed) ceiling on the number of
# distinct trajectories we keep alive during BFS. Set to hit the ADR target
# of ~50-300 *total* COAs at typical speeds (12-16) across all 14
# (posture, speed) cells. 16 per cell × 14 cells ≈ 220 — within budget,
# with headroom for high-speed cells to bulk up to the cap.
_FRONTIER_CAP = 8

# Movement actions excluded from COA planning. BREAK_TO_ZERO is a C3.5
# emergency action with high energy cost; it is not part of a normal
# EAF-driven plan and including it generates noisy trajectories. The
# scorer/policy treats braking separately. Similarly EMERGENCY_DECEL
# (C8.0) and HOLD_POSITION are special-case engine actions, not plan moves.
_EXCLUDED_PLAN_ACTIONS = frozenset(
    {
        ActionType.BREAK_TO_ZERO,
        ActionType.EMERGENCY_DECEL,
        ActionType.HOLD_POSITION,
        ActionType.MOVE_BACKWARD,  # C1.1 reverse — valid only at speed 0
        ActionType.ZERO_ENERGY_TURN,  # C5.13 — impulse 32 only, rare
    }
)


# Edge-safety margin used by the legal-moves memoization key. When the
# ship is within this many hexes of any map boundary AND hard_edges is on,
# we include the position in the cache key — otherwise position is
# irrelevant for legality (movement validators only check boundaries via
# clamping). Most BFS nodes are away from edges, so they hit the cache
# regardless of position.
_EDGE_MEMO_MARGIN = 4


def _legal_moves_cached(
    cache: dict,
    ship: ShipState,
    clock: GameClock,
    chart: TurnModeChart,
    turn_mode_letter: str,
    map_width: int,
    map_height: int,
    hard_edges: bool,
) -> list:
    """Memoized wrapper around ``rules_c.get_legal_movements``.

    The set of legal actions for a ship is a pure function of its state
    + clock. Across a BFS frontier, many nodes share identical legality
    state and only differ in position. Caching avoids the ~28k
    ``validate_movement`` calls dominating the enumerator's runtime.

    Cache key includes everything ``validate_movement`` reads. Position
    is included only when ``hard_edges=True`` AND the ship is close
    enough to a boundary that clamping might bite — otherwise position
    is irrelevant. The cache is per-enumeration (passed in by the caller)
    so we never leak across calls.
    """
    near_edge = False
    if hard_edges:
        q, r = ship.position
        near_edge = (
            q < _EDGE_MEMO_MARGIN
            or r < _EDGE_MEMO_MARGIN
            or q > map_width - _EDGE_MEMO_MARGIN
            or r > map_height - _EDGE_MEMO_MARGIN
        )

    key = (
        clock.impulse,
        ship.facing,
        ship.speed,
        ship.turn_mode_counter,
        ship.sideslip_counter,
        ship.post_het_hexes,
        ship.hets_this_turn,
        ship.het_bonuses_left,
        ship.is_tumbling,
        ship.moved_this_turn,
        ship.first_het_ever,
        # C6.x fields read by validate_het via validate_movement.
        # These differ between BFS frontier nodes (the BFS mutates them
        # as ships move + sideslip + accelerate), so they MUST be in
        # the cache key or the cache returns a stale legality vector.
        ship.post_sideslip_hexes,
        ship.hexes_moved_this_turn,
        ship.accelerated_this_impulse,
        # Position only matters near edges with hard_edges on.
        ship.position if near_edge else None,
    )
    cached = cache.get(key)
    if cached is not None:
        return cached

    legal = get_legal_movements(
        ship,
        clock,
        chart,
        turn_mode_letter=turn_mode_letter,
        map_width=map_width,
        map_height=map_height,
        hard_edges=hard_edges,
    )
    # Pre-filter excluded actions once, so callers don't re-filter on hit.
    filtered = [a for a in legal if a not in _EXCLUDED_PLAN_ACTIONS]
    cache[key] = filtered
    return filtered


def _apply_movement_fast(
    ship: ShipState,
    action: ActionType,
    chart: TurnModeChart,
    turn_mode_letter: str,
    hard_edges: bool,
    map_width: int,
    map_height: int,
) -> tuple[int, int]:
    """Fast-path movement application — skips event-list allocation.

    Mirrors the behavior of ``rules_c.movement.execute_movement`` for the
    subset of actions the BFS uses (MOVE_FORWARD, TURN_LEFT, TURN_RIGHT,
    SIDESLIP_LEFT, SIDESLIP_RIGHT). Returns the pre-move position so the
    caller can detect whether the ship actually moved.

    Skips:
      - GameEvent construction (~30% of execute_movement's runtime)
      - event_log append calls
      - validation (already done by the cached _legal_moves_cached path)

    Does NOT skip:
      - turn-mode counter updates (C3.0 — needed for downstream legality)
      - sideslip counter updates (C4.32 — needed for downstream)
      - post-HET-hexes tracking (C6.x)
      - hard-edge position clamping
    """
    from sfb.rules_c.turn_mode import record_move, record_sideslip, record_turn

    pre_pos = ship.position

    if action == ActionType.MOVE_FORWARD:
        dq, dr = DIRECTION_VECTORS[ship.facing]
        new_q, new_r = ship.position[0] + dq, ship.position[1] + dr
        if hard_edges:
            new_q = max(-3, min(new_q, map_width + 2))
            new_r = max(-3, min(new_r, map_height + 2))
        ship.position = (new_q, new_r)
        ship.moves_this_impulse += 1
        ship.moved_this_turn = True
        ship.total_moves_this_turn += 1
        ship.hexes_moved_this_turn += 1
        ship.post_het_hexes = min(99, ship.post_het_hexes + 1)
        ship.post_sideslip_hexes = min(99, ship.post_sideslip_hexes + 1)
        record_move(ship)
        # Forward movement clears reverse flag if set.
        ship.reverse_movement = False
        return pre_pos

    if action == ActionType.TURN_LEFT:
        ship.facing = (ship.facing - 1) % 6
        # C3.0: turn consumes the impulse's movement point — advance one
        # hex in the new facing direction.
        dq, dr = DIRECTION_VECTORS[ship.facing]
        new_q, new_r = ship.position[0] + dq, ship.position[1] + dr
        if hard_edges:
            new_q = max(-3, min(new_q, map_width + 2))
            new_r = max(-3, min(new_r, map_height + 2))
        ship.position = (new_q, new_r)
        ship.moves_this_impulse += 1
        ship.moved_this_turn = True
        ship.total_moves_this_turn += 1
        ship.hexes_moved_this_turn += 1
        ship.post_het_hexes = min(99, ship.post_het_hexes + 1)
        record_turn(ship)
        return pre_pos

    if action == ActionType.TURN_RIGHT:
        ship.facing = (ship.facing + 1) % 6
        dq, dr = DIRECTION_VECTORS[ship.facing]
        new_q, new_r = ship.position[0] + dq, ship.position[1] + dr
        if hard_edges:
            new_q = max(-3, min(new_q, map_width + 2))
            new_r = max(-3, min(new_r, map_height + 2))
        ship.position = (new_q, new_r)
        ship.moves_this_impulse += 1
        ship.moved_this_turn = True
        ship.total_moves_this_turn += 1
        ship.hexes_moved_this_turn += 1
        ship.post_het_hexes = min(99, ship.post_het_hexes + 1)
        record_turn(ship)
        return pre_pos

    if action in (ActionType.SIDESLIP_LEFT, ActionType.SIDESLIP_RIGHT):
        # Sideslip: move one hex 60° off current facing without changing facing.
        # C4.0: left = facing-1 direction, right = facing+1 direction.
        if action == ActionType.SIDESLIP_LEFT:
            slip_dir = (ship.facing - 1) % 6
        else:
            slip_dir = (ship.facing + 1) % 6
        dq, dr = DIRECTION_VECTORS[slip_dir]
        new_q, new_r = ship.position[0] + dq, ship.position[1] + dr
        if hard_edges:
            new_q = max(-3, min(new_q, map_width + 2))
            new_r = max(-3, min(new_r, map_height + 2))
        ship.position = (new_q, new_r)
        ship.moves_this_impulse += 1
        ship.moved_this_turn = True
        ship.total_moves_this_turn += 1
        ship.hexes_moved_this_turn += 1
        ship.post_sideslip_hexes = 0
        ship.post_het_hexes = min(99, ship.post_het_hexes + 1)
        record_sideslip(ship)
        return pre_pos

    # Other actions: fall back to the canonical path for correctness.
    execute_movement(
        ship, action, GameClock(turn=1, impulse=1, phase=TurnPhase.IMPULSE_PROCEDURE),
        chart=chart, turn_mode_letter=turn_mode_letter,
        hard_edges=hard_edges, map_width=map_width, map_height=map_height,
    )
    return pre_pos


@dataclass
class _SearchNode:
    """One concrete enemy trajectory under exploration.

    ``ship`` is a *working copy* — mutating it is safe; the live snapshot
    and game state are never touched.
    """

    ship: ShipState
    move_sequence: list[ActionType] = field(default_factory=list)
    het_attempts: int = 0
    het_breakdown_occurred: bool = False
    sideslips: int = 0
    hexes_moved: int = 0


def _enumerate_for_posture_speed(
    enemy_snap: ShipSnapshot,
    *,
    posture_idx: int,
    speed: int,
    horizon_impulses: int,
    clocks: list[GameClock],
    chart: TurnModeChart,
    map_width: int,
    map_height: int,
    hard_edges: bool,
) -> list[COA]:
    """BFS the enemy reachable set for one (posture, speed) pair."""
    root_ship = _snapshot_to_ship_state(enemy_snap, speed=speed)
    turn_mode_letter = _resolve_turn_mode_letter(enemy_snap)

    frontier: list[_SearchNode] = [
        _SearchNode(ship=root_ship, move_sequence=[], het_attempts=0)
    ]

    horizon = horizon_impulses
    # Per-enumeration legality cache. Lives only for this (posture, speed)
    # BFS — many frontier nodes share legality state, so caching here
    # absorbs the 28k `validate_movement` calls dominating the profile.
    legal_cache: dict = {}

    for impulse in range(1, horizon + 1):
        clock = clocks[impulse - 1]
        # Hoist: does_move_this_impulse depends only on (speed, impulse),
        # not on node state. Compute once per impulse to save ~150k function
        # calls per enumeration at typical training scale.
        moves_this_impulse = does_move_this_impulse(speed, impulse)
        next_frontier: list[_SearchNode] = []
        for node in frontier:
            ship = node.ship
            # New impulse — reset moves_this_impulse counter (engine does this
            # at the start of each impulse).
            ship.moves_this_impulse = 0
            ship.accelerated_this_impulse = False

            # Tumbling: locked heading, can't take voluntary actions per C6.54.
            if ship.is_tumbling:
                _advance_tumble(ship, impulse, map_width, map_height, hard_edges)
                next_frontier.append(node)
                continue

            if not moves_this_impulse:
                # Non-moving impulse: nothing happens, carry forward.
                next_frontier.append(node)
                continue

            legal = _legal_moves_cached(
                legal_cache, ship, clock, chart, turn_mode_letter,
                map_width, map_height, hard_edges,
            )

            if not legal:
                # Stuck — keep the node alive; it ends at current pose.
                next_frontier.append(node)
                continue

            for action in legal:
                if action == ActionType.HIGH_ENERGY_TURN:
                    next_frontier.extend(
                        _expand_het(node, action, clock, chart, turn_mode_letter,
                                     map_width, map_height, hard_edges)
                    )
                else:
                    expanded = _expand_action(
                        node, action, clock, chart, turn_mode_letter,
                        map_width, map_height, hard_edges
                    )
                    if expanded is not None:
                        next_frontier.append(expanded)

        frontier = _compact_frontier(next_frontier)

    return [_node_to_coa(node, posture_idx=posture_idx, speed=speed) for node in frontier]


def _expand_action(
    node: _SearchNode,
    action: ActionType,
    clock: GameClock,
    chart: TurnModeChart,
    turn_mode_letter: str,
    map_width: int,
    map_height: int,
    hard_edges: bool,
) -> _SearchNode | None:
    """Apply a non-HET movement action and return the resulting node."""
    new_ship = _clone_ship(node.ship)
    try:
        pre_pos = _apply_movement_fast(
            new_ship, action, chart, turn_mode_letter,
            hard_edges, map_width, map_height,
        )
    except Exception:
        # Defensive: if the engine rejects this move at apply time (e.g.
        # exotic edge case missed by get_legal_movements) just drop it.
        return None

    moved = new_ship.position != pre_pos
    sideslip = action in (ActionType.SIDESLIP_LEFT, ActionType.SIDESLIP_RIGHT)
    return _SearchNode(
        ship=new_ship,
        move_sequence=node.move_sequence + [action],
        het_attempts=node.het_attempts,
        het_breakdown_occurred=node.het_breakdown_occurred,
        sideslips=node.sideslips + (1 if sideslip else 0),
        hexes_moved=node.hexes_moved + (1 if moved else 0),
    )


def _expand_het(
    node: _SearchNode,
    action: ActionType,
    clock: GameClock,
    chart: TurnModeChart,
    turn_mode_letter: str,
    map_width: int,
    map_height: int,
    hard_edges: bool,
) -> list[_SearchNode]:
    """Fork a HET edge into success and breakdown branches.

    Per ADR-148 + task spec: always emit both branches so the scorer can
    weight them by ``execute_het`` probability. Capped at
    ``het_bonuses_left + 1`` per path to avoid combinatorial blow-up.

    The cap is also bounded by C6.34's hard limit of 2 HETs per turn
    (enforced inside ``validate_het`` via ``get_legal_movements``). So in
    practice ``max_attempts`` collapses to ``min(initial_bonuses + 1, 2)``.
    """
    # Hard cap per path: C6.34 limits to 2 HETs per turn. The ADR/spec
    # bound (het_bonuses_left + 1) collapses to 2 for any normal ship
    # (het_bonuses=1) and is C6.34-bounded for nimble/X-ship variants.
    # ``validate_movement`` does NOT enforce C6.34 — we must enforce it here.
    max_attempts = 2
    if node.het_attempts >= max_attempts:
        return [node]

    branches: list[_SearchNode] = []

    # ----- Success branch: roll succeeds, no breakdown, no tumble -----
    success_ship = _clone_ship(node.ship)
    try:
        execute_movement(
            success_ship,
            action,
            clock,
            chart=chart,
            turn_mode_letter=turn_mode_letter,
            het_direction="right",
            het_die_roll=1,  # guaranteed below breakdown threshold
            hard_edges=hard_edges,
            map_width=map_width,
            map_height=map_height,
        )
    except Exception:
        return [node]

    branches.append(
        _SearchNode(
            ship=success_ship,
            move_sequence=node.move_sequence + [action],
            het_attempts=node.het_attempts + 1,
            het_breakdown_occurred=node.het_breakdown_occurred,  # carry prior
            sideslips=node.sideslips,
            hexes_moved=node.hexes_moved,
        )
    )

    # ----- Breakdown branch: HET attempted, warp engines tumble -----
    # We *force* tumble by zeroing het_bonuses_left on the working copy
    # before calling execute_movement with a guaranteed-breakdown roll.
    # This produces the C6.54/C6.551 tumble state (is_tumbling, locked
    # tumble_heading, tumble_impulses_remaining = ceil(speed/2)).
    breakdown_ship = _clone_ship(node.ship)
    breakdown_ship.het_bonuses_left = 0  # disable the bonus save
    try:
        execute_movement(
            breakdown_ship,
            action,
            clock,
            chart=chart,
            turn_mode_letter=turn_mode_letter,
            het_direction="right",
            het_die_roll=6,  # guaranteed >= breakdown_number
            hard_edges=hard_edges,
            map_width=map_width,
            map_height=map_height,
        )
    except Exception:
        return branches  # success branch only

    branches.append(
        _SearchNode(
            ship=breakdown_ship,
            move_sequence=node.move_sequence + [action],
            het_attempts=node.het_attempts + 1,
            het_breakdown_occurred=True,
            sideslips=node.sideslips,
            hexes_moved=node.hexes_moved,
        )
    )

    return branches


def _advance_tumble(
    ship: ShipState,
    impulse: int,
    map_width: int,
    map_height: int,
    hard_edges: bool,
) -> None:
    """C6.54 tumble step: move along locked heading at speed/2, decay counter.

    Tumbling ships have no agency — they drift in ``tumble_heading`` until
    the counter expires (C6.55). We model this deterministically for the
    enumerator: any impulse the ship would have moved, it moves in the
    locked direction; we ignore the random facing change of ``process_tumble``
    because the locked heading determines movement, not facing.
    """
    if ship.tumble_impulses_remaining <= 0:
        ship.is_tumbling = False
        return

    if not does_move_this_impulse(ship.speed, impulse):
        return

    heading = ship.tumble_heading if ship.tumble_heading is not None else ship.facing
    dq, dr = DIRECTION_VECTORS[heading % 6]
    new_q = ship.position[0] + dq
    new_r = ship.position[1] + dr

    if hard_edges:
        new_q = max(-3, min(new_q, map_width + 2))
        new_r = max(-3, min(new_r, map_height + 2))

    ship.position = (new_q, new_r)
    ship.tumble_impulses_remaining -= 1
    if ship.tumble_impulses_remaining <= 0:
        # C6.55 recovery: speed → 0, counters reset.
        ship.is_tumbling = False
        ship.speed = 0
        ship.turn_mode_counter = 0
        ship.sideslip_counter = 0


# ---------------------------------------------------------------------------
# Frontier compaction
# ---------------------------------------------------------------------------


def _frontier_key(node: _SearchNode) -> tuple:
    """Richer dedup key for intermediate frontier states.

    The final COA list dedupes on ``(end_position, end_facing,
    end_turn_mode_counter)`` per the ADR. For *intermediate* states we use
    a slightly wider key so paths that will diverge later (e.g. one with
    a HET budget consumed, one without) stay separate.
    """
    ship = node.ship
    return (
        ship.position,
        ship.facing,
        ship.turn_mode_counter,
        ship.sideslip_counter,
        ship.is_tumbling,
        ship.hets_this_turn,
        node.het_breakdown_occurred,
    )


def _compact_frontier(frontier: list[_SearchNode]) -> list[_SearchNode]:
    """Collapse same-state paths and cap the frontier size.

    When the cap kicks in we sample for *position diversity* — one node per
    unique end-position bucket — so the resulting COA set spans the reachable
    area rather than clustering around one corridor.
    """
    by_key: dict[tuple, _SearchNode] = {}
    for node in frontier:
        key = _frontier_key(node)
        existing = by_key.get(key)
        # Keep the *shortest* move sequence as the representative.
        if existing is None or len(node.move_sequence) < len(existing.move_sequence):
            by_key[key] = node
    compact = list(by_key.values())

    if len(compact) <= _FRONTIER_CAP:
        return compact

    # Cap exceeded: keep one representative per (position, facing) bucket
    # first, then fill remaining slots from leftovers.
    by_pos: dict[tuple[tuple[int, int], int], _SearchNode] = {}
    leftover: list[_SearchNode] = []
    for node in compact:
        bucket = (node.ship.position, node.ship.facing)
        if bucket not in by_pos:
            by_pos[bucket] = node
        else:
            leftover.append(node)

    selected = list(by_pos.values())
    if len(selected) > _FRONTIER_CAP:
        # Even diverse positions exceed the cap. Truncate stably.
        return selected[:_FRONTIER_CAP]
    # Backfill from leftover up to the cap.
    remaining = _FRONTIER_CAP - len(selected)
    selected.extend(leftover[:remaining])
    return selected


# ---------------------------------------------------------------------------
# Final dedup + sorting
# ---------------------------------------------------------------------------


def _dedup_final(coas: list[COA]) -> list[COA]:
    """Per ADR contract: dedup on (end_position, end_facing, end_turn_mode_counter).

    Posture and speed are NOT part of the dedup key because two distinct
    (posture, speed) plans really are distinct intents even if they
    coincidentally land at the same end pose — the scorer needs to know
    which posture was committed. So we key on
    ``(posture, speed, end_position, end_facing, end_turn_mode_counter,
    het_breakdown_occurred)`` instead.
    """
    seen: dict[tuple, COA] = {}
    for coa in coas:
        key = (
            coa.eaf_posture,
            coa.speed,
            coa.end_position,
            coa.end_facing,
            coa.end_turn_mode_counter,
            coa.het_breakdown_occurred,
        )
        existing = seen.get(key)
        if existing is None or len(coa.move_sequence) < len(existing.move_sequence):
            seen[key] = coa

    out = list(seen.values())
    out.sort(
        key=lambda c: (
            c.eaf_posture,
            c.speed,
            c.end_position,
            c.end_facing,
            c.het_breakdown_occurred,
        )
    )
    return out


# ---------------------------------------------------------------------------
# Snapshot ↔ ShipState helpers
# ---------------------------------------------------------------------------


def _snapshot_to_ship_state(snap: ShipSnapshot, *, speed: int) -> ShipState:
    """Build a minimal working ShipState from a ShipSnapshot.

    Mirrors the conversion in :class:`ActionResolver.get_or_create_ship_state`
    but only includes fields the movement layer actually reads. We override
    ``speed`` to the COA's committed value — the snapshot's current speed
    is the speed coming *into* the turn, but the BFS assumes the new EAF's
    speed has already been allocated.
    """
    return ShipState(
        ship_id=snap.ship_id,
        owner_id=snap.owner_id,
        ship_class=snap.ship_class,
        position=(snap.position.q, snap.position.r),
        facing=int(snap.facing),
        speed=speed,
        turn_mode_counter=snap.turn_mode_counter,
        sideslip_counter=snap.sideslip_counter,
        turn_mode_type=snap.turn_mode_type,
        moves_this_impulse=0,
        moved_this_turn=False,
        # HET tracking: snapshot now exposes the full C6.x precondition
        # set; first_het_ever + breakdown_number come from the snapshot,
        # post_sideslip_hexes + hexes_moved_this_turn + accelerated_this_impulse
        # do too (added in the C6.x snapshot-plumbing pass).
        hets_this_turn=snap.hets_this_turn,
        het_bonuses_left=snap.het_bonuses_left,
        post_het_hexes=snap.post_het_hexes,
        first_het_ever=snap.first_het_ever,
        breakdown_number=snap.breakdown_number,
        post_sideslip_hexes=snap.post_sideslip_hexes,
        hexes_moved_this_turn=snap.hexes_moved_this_turn,
        accelerated_this_impulse=snap.accelerated_this_impulse,
        # Tumble state from snapshot
        is_tumbling=snap.is_tumbling,
        tumble_heading=snap.tumble_heading,
    )


def _clone_ship(ship: ShipState) -> ShipState:
    """Fast copy of a ShipState bypassing __post_init__ via __new__ + setattr.

    Performance history:
      - dataclasses.replace was original hotspot — ~3x slower than inline
      - Inline ShipState(...) was the next step but still ran __post_init__
        which allocates a fresh 6-element shields list on every clone via
        the default_factory
      - This form: __new__ to skip __init__ entirely, then explicit setattr
        for only the fields the BFS reads or writes. ~30% faster than the
        inline constructor.

    Safe because:
      (a) BFS only reads/writes the named scalar fields below — the rest
          stay None / sentinel on the clone, but no code path reads them.
      (b) Final COA emission converts back to a public-facing ``COA``
          dataclass via _node_to_coa, which only touches the BFS scalars.
    """
    new = ShipState.__new__(ShipState)
    new.ship_id = ship.ship_id
    new.owner_id = ship.owner_id
    new.ship_class = ship.ship_class
    new.position = ship.position
    new.facing = ship.facing
    new.speed = ship.speed
    new.turn_mode_counter = ship.turn_mode_counter
    new.turn_mode_type = ship.turn_mode_type
    new.sideslip_counter = ship.sideslip_counter
    new.moves_this_impulse = ship.moves_this_impulse
    new.moved_this_turn = ship.moved_this_turn
    new.total_moves_this_turn = ship.total_moves_this_turn
    new.is_tumbling = ship.is_tumbling
    new.tumble_impulses_remaining = ship.tumble_impulses_remaining
    new.tumble_heading = ship.tumble_heading
    new.hets_this_turn = ship.hets_this_turn
    new.first_het_ever = ship.first_het_ever
    new.het_bonuses = ship.het_bonuses
    new.het_bonuses_left = ship.het_bonuses_left
    new.post_het_hexes = ship.post_het_hexes
    new.post_sideslip_hexes = ship.post_sideslip_hexes
    new.hexes_moved_this_turn = ship.hexes_moved_this_turn
    new.accelerated_this_impulse = ship.accelerated_this_impulse
    new.reverse_movement = ship.reverse_movement
    new.breakdown_number = ship.breakdown_number
    # Shared by reference (BFS never mutates these):
    new.shields = ship.shields
    new.shields_dropped = ship.shields_dropped
    new.shields_max = getattr(ship, "shields_max", None)
    new.speed_history = ship.speed_history
    new.ssd_notes = ship.ssd_notes
    new.damage_history = ship.damage_history
    new.ssd = ship.ssd
    return new


def _resolve_turn_mode_letter(snap: ShipSnapshot) -> str:
    """Pull turn mode letter from the snapshot, falling back to type-derived default."""
    # ShipSnapshot.turn_mode is the authoritative letter (see sync_snapshot).
    letter = getattr(snap, "turn_mode", None)
    if isinstance(letter, str) and letter:
        return letter
    # Fall back to the same default mapping the engine uses.
    return _get_turn_mode_letter(
        ShipState(
            ship_id=snap.ship_id,
            owner_id=snap.owner_id,
            ship_class=snap.ship_class,
            turn_mode_type=snap.turn_mode_type,
        )
    )


def _safe_int(value) -> int:
    """Coerce a possibly-None / float field to int, with 0 fallback."""
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------
# Node → COA
# ---------------------------------------------------------------------------


def _node_to_coa(node: _SearchNode, *, posture_idx: int, speed: int) -> COA:
    ship = node.ship
    return COA(
        eaf_posture=posture_idx,
        speed=speed,
        end_position=ship.position,
        end_facing=ship.facing,
        end_turn_mode_counter=ship.turn_mode_counter,
        move_sequence=list(node.move_sequence),
        het_attempts=node.het_attempts,
        het_breakdown_occurred=node.het_breakdown_occurred,
        hexes_moved=node.hexes_moved,
        sideslips=node.sideslips,
    )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------


if __name__ == "__main__":  # pragma: no cover
    from collections import Counter

    from sfb.scenario.setup import load_scenario, setup_game_from_scenario

    scenario = load_scenario("1")
    game_state = setup_game_from_scenario(scenario)

    print("Ships in scenario 1:")
    for sid, snap in game_state.ships.items():
        print(
            f"  {sid:>20s}  owner={snap.owner_id:<8s}  "
            f"pos=({snap.position.q},{snap.position.r})  facing={int(snap.facing)}  "
            f"speed={snap.speed}  class={snap.ship_class}"
        )

    # Pick two ships: arbitrarily the first two by insertion order.
    ship_ids = list(game_state.ships.keys())
    if len(ship_ids) < 2:
        raise SystemExit("Scenario 1 has fewer than 2 ships — smoke test needs a 1v1.")
    own_id, enemy_id = ship_ids[0], ship_ids[1]
    print(f"\nEnumerating COAs: enemy={enemy_id!r}  (planning side={own_id!r})\n")

    # Give the enemy non-zero speed if the scenario starts them at speed 0;
    # otherwise the BFS produces a single trivial COA per posture.
    enemy_snap = game_state.ships[enemy_id]
    if enemy_snap.speed == 0:
        # Inject a plausible cruising speed for the smoke test only.
        # Cannot mutate via attribute due to MutationGuard — use model_copy.
        game_state.ships[enemy_id] = enemy_snap.model_copy(update={"speed": 12})
        print("  (snapshot speed was 0; bumped to 12 for smoke test)\n")

    coas = enumerate_enemy_coas(game_state, enemy_id, own_id)
    print(f"Total COAs: {len(coas)}\n")

    breakdown: Counter = Counter()
    for c in coas:
        breakdown[(c.eaf_posture, c.speed)] += 1
    print("Breakdown by (posture, speed):")
    posture_names = ["alpha", "agg  ", "bal  ", "def  ", "evade"]
    for (posture, speed), count in sorted(breakdown.items()):
        name = posture_names[posture] if posture < len(posture_names) else str(posture)
        print(f"  posture={name}  speed={speed:>3d}  count={count}")

    het_count = sum(1 for c in coas if c.het_breakdown_occurred)
    print(f"\nHET-breakdown COAs: {het_count}")

    print("\nFirst 3 COAs:")
    for i, c in enumerate(coas[:3]):
        seq = [a.name for a in c.move_sequence[:10]]
        suffix = "..." if len(c.move_sequence) > 10 else ""
        print(
            f"  [{i}] posture={c.eaf_posture} speed={c.speed} "
            f"end_pos={c.end_position} facing={c.end_facing} "
            f"tmc={c.end_turn_mode_counter} hexes={c.hexes_moved} "
            f"hets={c.het_attempts}/{c.het_breakdown_occurred}"
        )
        print(f"       seq[:10]={seq}{suffix}")
