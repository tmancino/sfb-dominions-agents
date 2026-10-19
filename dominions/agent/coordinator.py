#!/usr/bin/env python3
"""`Coordinator` and `Synthesis` -- the harness that turns a dict of per-lane
`Decider`s into one legal, isolated Dominions turn.

Plain-English intent: a turn is several small decisions, not one. `Coordinator`
builds the ONE fog-limited `Observation` a decider is ever allowed to see, runs
every configured lane in a fixed order sharing a `TurnContext` blackboard, then
hands every lane's proposed orders to `Synthesis` -- the single choke point that
validates each one against the masked action space + the decoded writers and
submits only the legal ones through the real `dominions.gym.env.DominionsEnv`
action methods, before stepping the env for real (plan section 2).

Synthesis is deliberately NOT one of the pluggable, swappable lanes -- it is
always deterministic (plan section 2, "Synthesis: ... deterministic (always)"),
and it needs more than an `Observation`+`TurnContext` to do its job (the current
turn's real orderable commanders, and the env's own action methods), which is a
different shape than the `Decider` protocol every other lane implements.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dominions.agent import isolation
from dominions.agent.decider import Decider

#: `ProposedOrder.method` values Synthesis knows how to submit, and whether that
#: `DominionsEnv` method takes a commander as its first positional argument.
#: Exactly the agent-callable tool set (`agent/tools.py`, derived from the
#: env's own `ACTION_SPACE`) -- one source of truth, so a verb a tool can
#: propose is always a verb Synthesis can submit, and nothing else is. A method
#: outside this map is rejected outright: Synthesis only ever calls a method
#: it knows the shape of, never `getattr`s something arbitrary.
from dominions.agent.tools import NEEDS_COMMANDER as _METHOD_NEEDS_COMMANDER
from dominions.agent.types import (
    DELIBERATE,
    FAST,
    Alternative,
    Budget,
    Lane,
    LaneResult,
    Proposal,
    ProposedOrder,
    Reason,
    TurnContext,
)
from dominions.formats import decode_2h


def _record_planning_recruit_queue(observation):
    """Keep native queue evidence and record fresh-order planning state separately."""
    observation.nation_state["planning_recruit_queue"] = {
        "commanders": 0, "troops": 0,
        "basis": "fresh orders file after begin_turn; not native state",
    }


class TurnNotSubmitted(RuntimeError):
    """A reviewer stopped the turn in observed mode: the orders were written but never
    sealed or hosted, so the game is exactly where it was."""

    def __init__(self, turn: int):
        super().__init__(f"turn {turn} was reviewed and not submitted")
        self.turn = turn


class IllegalOrder(ValueError):
    """A lane proposed an order Synthesis will not submit: an unknown method, an
    undecoded order code, or a commander instance id not orderable this turn.
    Raised internally by `Synthesis._validate` and caught by `Synthesis.apply`,
    which records the rejection rather than calling the engine with it -- the
    engine's own "illegal orders are a safe no-op" behaviour
    (`documents/order-legality.md`) is a floor, not a reason to submit garbage
    when Synthesis can already tell it is garbage."""


@dataclass
class SynthesisResult:
    """What `Synthesis.apply` actually did: every order it submitted, and every
    one it refused to, with why."""

    applied: list[ProposedOrder] = field(default_factory=list)
    rejected: list[tuple[ProposedOrder, str]] = field(default_factory=list)


class Synthesis:
    """Reconciles every lane's `LaneResult.orders` into one legal order set and
    submits ONLY the legal ones, each through the matching real `DominionsEnv`
    method. No lane, and nothing else in this package, ever writes to the `.2h`
    directly -- this is the single choke point that can."""

    def apply(
        self,
        ctx: TurnContext,
        real_env,
        commanders,
        choices: dict[Lane, int] | None = None,
        review=None,
        observation=None,
    ) -> SynthesisResult:
        """Submit every lane's chosen orders. `choices` (deliberate mode) picks
        which ranked alternative each lane contributes; absent = each
        specialist's own first choice."""
        from contextlib import nullcontext

        transaction = getattr(real_env, "order_transaction", None)
        if review is not None and transaction is None:
            raise RuntimeError("deployment review requires transactional order writers")
        friendly = (
            {
                p["province_id"]
                for p in observation.provinces
                if p.get("owner") == observation.nation_id
            }
            if observation is not None
            else set()
        )
        selected = [
            order
            for lane in ctx.lane_results.values()
            for order in lane.chosen_orders((choices or {}).get(lane.lane, 0))
        ]
        tactical = {
            o.commander_iid
            for o in selected
            if o.method in {"muster", "release_troops", "script_commander", "script_squad", "script_spell", "equip_commander_item"}
        }
        if transaction is None and any(
            o.method == "move"
            and o.commander_iid in tactical
            and o.args.get("destination") not in friendly
            for o in selected
        ):
            raise RuntimeError(
                "attack preparation requires transactional order writers before submission"
            )
        # A (caster, spell) the engine has already refused in silence is refused HERE, with
        # its reason, instead of being written again and audited as applied. The order file
        # would accept it; the engine would not perform it, and the gems would be gone.
        refused = set(getattr(ctx, "features", {}).get("refused_casts") or ())
        from dominions.agent.strategy_portfolio import linked_order_exclusions

        excluded = linked_order_exclusions(
            selected,
            getattr(ctx, "features", {}).get("national_strategy_portfolio"),
            getattr(ctx, "features", {}).get("strategy_operation_orders"),
        )
        excluded.update({
            id(order): "the engine performed no cast for this caster and spell when it was "
                       "last submitted; it refuses a ritual in silence"
            for order in selected
            if order.method == "cast_ritual"
            and (order.commander_iid, order.args.get("spell_id")) in refused
        })

        class RetryPlan(Exception):
            pass

        while True:
            try:
                with transaction() if transaction else nullcontext(real_env) as staged:
                    result = self._apply(ctx, staged, commanders, choices, excluded, observation)
                    # A rejected preparation invalidates the submitted battle plan.
                    # Roll back joint moves to the same destination before replaying
                    # unrelated orders; otherwise a partial army can retain its old odds.
                    failed = {
                        order.commander_iid
                        for order, _ in result.rejected
                        if order.method in {"muster", "release_troops", "script_commander", "script_squad", "script_spell", "equip_commander_item"}
                    }
                    targets = {
                        order.args.get("destination")
                        for order in result.applied
                        if order.method == "move"
                        and order.commander_iid in failed
                        and order.args.get("destination") not in friendly
                    }
                    refused = [
                        (
                            order,
                            "tactical preparation failed for this destination; replan deployment",
                        )
                        for order in result.applied
                        if order.method == "move" and order.args.get("destination") in targets
                    ]
                    if refused and transaction is None:
                        raise RuntimeError(
                            "failed tactical preparation requires transactional rollback; do not host"
                        )
                    if review is not None:
                        refused.extend(review(result.applied))
                    refused_commanders = {
                        order.commander_iid for order, _ in refused if order.method == "move"
                    }
                    refused.extend(
                        (order, "attack preparation cancelled with rejected march")
                        for order in result.applied
                        if order.method in {'release_troops', 'muster', 'script_commander',
                                            'script_squad', 'script_spell', 'equip_commander_item'}
                        and order.commander_iid in refused_commanders
                    )
                    new = {
                        id(order): reason for order, reason in refused if id(order) not in excluded
                    }
                    if new:
                        excluded.update(new)
                        raise RetryPlan()
                    return result
            except RetryPlan:
                continue

    def _apply(self, ctx, real_env, commanders, choices=None, excluded=None, observation=None):
        excluded = excluded or {}
        by_iid = {c.instance_id: c for c in commanders}
        from dominions.agent.indexed_map_orders import for_env

        map_writer = for_env(real_env)
        result = SynthesisResult()
        map_claims = {}
        troop_claims = {}
        map_verbs = {
            "move",
            "sneak",
            "set_map_order",
            "cast_ritual",
            "forge_item",
            "build",
            "demolish",
        }
        choices = choices or {}
        continuing = list(getattr(ctx, "features", {}).get("fort_continuation_orders", []))
        continuing_ids = {id(order) for order in continuing}
        reserved_builders = {order.commander_iid for order in continuing}
        maintenance = LaneResult(
            lane=Lane.SYNTHESIS, decider="fort.continue_paid", orders=continuing
        )
        lane_results = [maintenance, *ctx.lane_results.values()]
        scout_fallback = LaneResult(lane=Lane.SYNTHESIS, decider='scout.idle_hide', orders=[])
        if observation is not None:
            lane_results.append(scout_fallback)

        # A selected fort mission may use a commander that the magic lane has
        # assigned research.  Keep the research order in a local deferred
        # stream; if the fort action is rejected, it is replayed below.  This
        # keeps synthesis previews side-effect free and leaves other
        # alternatives untouched.
        accepted_fort_builders = set()
        fort_action_ids = set()
        for lane_result in ctx.lane_results.values():
            selected_index = choices.get(lane_result.lane, 0)
            for order in lane_result.chosen_orders(selected_index):
                if (order.method == "build" and order.args.get("building") == "fort"
                        and order.commander_iid is not None
                        and id(order) not in excluded):
                    try:
                        self._validate(order, by_iid)
                    except IllegalOrder:
                        continue
                    accepted_fort_builders.add(order.commander_iid)
                    fort_action_ids.add(id(order))
            proposal = getattr(lane_result, "proposal", None)
            selected = (proposal.alternatives[selected_index]
                        if not getattr(lane_result, "orders", None) and proposal is not None
                        and 0 <= selected_index < len(proposal.alternatives)
                        else None)
            features = selected.features if selected is not None else {}
            # The plural keys carry the second and later forts started in the
            # same turn; without them a routed builder's move order would be
            # treated as an ordinary march and could be replaced.
            missions = []
            for key in ("fort_investment", "residual_fort_investment",
                        "fort_investments", "residual_fort_investments"):
                value = features.get(key) if isinstance(features, dict) else None
                missions.extend(value if isinstance(value, list) else [value])
            for mission in missions:
                if isinstance(mission, dict) and mission.get("builder") is not None:
                    builder_iid = mission["builder"]
                    accepted_fort_builders.add(builder_iid)
                    for order in lane_result.chosen_orders(selected_index):
                        if (order.commander_iid == builder_iid
                                and order.method in {"move", "build"}):
                            fort_action_ids.add(id(order))

        def iter_orders():
            """Yield selected orders while deferring replaceable research.

            This is deliberately a generator: the scout fallback is built only
            when its lane is reached, after prior submissions are in
            ``result.applied``.
            """
            deferred = []
            for lane_result in lane_results:
                if lane_result is scout_fallback:
                    from dominions.agent.tactics.scouting import idle_hide_orders

                    lane_result.orders = idle_hide_orders(
                        observation, getattr(ctx, 'features', {}).get('scout_type'),
                        [o for o in result.applied if o.method in map_verbs])
                for order in lane_result.chosen_orders(choices.get(lane_result.lane, 0)):
                    if (order.method == "set_map_order"
                            and order.args.get("order_code") == 4
                            and order.commander_iid in accepted_fort_builders):
                        deferred.append((lane_result, order))
                    else:
                        yield lane_result, order
            yield from deferred

        for lane_result, order in iter_orders():
            if (order.method == "set_map_order" and order.args.get("order_code") == 4
                    and order.commander_iid in accepted_fort_builders):
                if any(
                    id(applied) in fort_action_ids
                    and applied.commander_iid == order.commander_iid
                    for applied in result.applied
                ):
                    # The selected fort move/build was actually submitted;
                    # the deferred research order is intentionally replaced.
                    continue
            if id(order) in excluded:
                result.rejected.append((order, excluded[id(order)]))
                continue
            order_path = (
                Path(real_env.game_dir) / f"{real_env.nation_file}.2h"
                if hasattr(real_env, "game_dir") and hasattr(real_env, "nation_file")
                else None
            )
            before = order_path.read_bytes() if order_path and order_path.exists() else None
            try:
                self._validate(order, by_iid)
                if order.commander_iid in reserved_builders and id(order) not in continuing_ids:
                    if any(
                        o.commander_iid == order.commander_iid
                        and o.method == order.method
                        and o.args == order.args
                        for o in result.applied
                        if id(o) in continuing_ids
                    ):
                        continue  # the same current paid continuation already executed
                    raise IllegalOrder(
                        f"commander reserved for paid fort continuation: {order.commander_iid}"
                    )
                if order.method in map_verbs:
                    previous = map_claims.get(order.commander_iid)
                    if previous is not None and (previous.method, previous.args) != (
                        order.method,
                        order.args,
                    ):
                        raise IllegalOrder(
                            f"commander map-order conflict with {previous.method}: {order.commander_iid}"
                        )
                if order.method in {"muster", "release_troops"}:
                    claim = (order.method, order.commander_iid)
                    conflict = [
                        uid
                        for uid in order.args["unit_ids"]
                        if uid in troop_claims and troop_claims[uid] != claim
                    ]
                    if conflict:
                        raise IllegalOrder(f"troop assignment conflict: {conflict}")
                if order.method == "release_troops":
                    from dominions.agent.garrison_release import validate_release

                    validate_release(order, observation, getattr(ctx, "features", {}))
                if (map_writer is not None and map_writer.supports(order.method)
                        and not (order.method == "script_squad"
                                 and order.args.get("unit_id") == 0)):
                    getattr(map_writer, order.method)(by_iid[order.commander_iid], **order.args)
                else:
                    self._submit(order, real_env, by_iid)
                # Research, preaching and patrolling add no gold commitment. A
                # carried recruitment queue must not suppress these free orders
                # when the treasury is exhausted (observed turn 70, 61 mages).
                free_map_order = order.method == "set_map_order" and order.args.get(
                    "order_code"
                ) in {3, 4, 6}
                if (
                    order.method in {"recruit", "raise_defense", "build", "set_map_order"}
                    and not free_map_order
                    and id(order) not in continuing_ids
                ):
                    check_budget = getattr(real_env, "validate_gold_budget", None)
                    if check_budget is not None:
                        check_budget()
            except IllegalOrder as exc:
                if before is not None:
                    order_path.write_bytes(before)
                result.rejected.append((order, str(exc)))
                continue
            except (ValueError, NotImplementedError) as exc:
                # The decoded writer itself refused the order (an id/param
                # it cannot prove, or a shape its locator does not cover --
                # e.g. `province_orders.RecruitQueueNotFound`,
                # `UnsupportedProvince`, `UnknownBuildingCode`,
                # `env.InvalidAction`). This is the SAME "the writers throw
                # on an illegal id/param" legality check the plan (section
                # 3) describes -- Synthesis validates against "the masked
                # action space + the decoded writers", and the writer IS
                # the second half of that. A real bug (TypeError,
                # AttributeError, ...) still propagates.
                if before is not None:
                    order_path.write_bytes(before)
                result.rejected.append((order, str(exc)))
                continue
            if order.method in map_verbs:
                map_claims[order.commander_iid] = order
            if order.method in {"muster", "release_troops"}:
                troop_claims.update(
                    {uid: (order.method, order.commander_iid) for uid in order.args["unit_ids"]}
                )
            result.applied.append(order)
        return result

    def _validate(self, order: ProposedOrder, by_iid: dict) -> None:
        needs_commander = _METHOD_NEEDS_COMMANDER.get(order.method)
        if needs_commander is None:
            raise IllegalOrder(
                f"{order.method!r} is not a method Synthesis knows how to submit "
                f"(known: {sorted(_METHOD_NEEDS_COMMANDER)})"
            )
        if needs_commander and order.commander_iid is None:
            raise IllegalOrder(f"{order.method!r} needs a commander but none was proposed")
        if order.commander_iid is not None and order.commander_iid not in by_iid:
            raise IllegalOrder(
                f"commander instance id {order.commander_iid} is not orderable this turn"
            )
        if order.method == "set_map_order":
            code = order.args.get("order_code")
            if code not in decode_2h.MOVE_ORDERS:
                raise IllegalOrder(f"order code {code!r} is not a decoded order")
        # THE ARGUMENTS, against the verb's own schema. Before this, a malformed `recruit`
        # (a missing quantity, an unknown key, a commander on a global) passed validation and
        # crashed the turn with a TypeError inside the writer -- the "deterministic legality
        # gate" let a deliberator kill a turn (review finding, 2026-09-04). The schema is the
        # one `agent/tools.py` derives from the env's own method signatures, so it cannot drift.
        from dominions.agent import tools as _tools

        tool = _tools.TOOLS.get(order.method)
        if tool is not None:
            try:
                tool.propose(commander_iid=order.commander_iid, **order.args)
            except _tools.ToolArgumentError as exc:
                raise IllegalOrder(f"{order.method!r}: {exc}") from exc

    def _submit(self, order: ProposedOrder, real_env, by_iid: dict) -> None:
        if order.method == "release_troops":
            from dominions.agent.garrison_release import submit_release

            submit_release(order, real_env)
            return
        method = getattr(real_env, order.method)
        args = dict(order.args)
        if order.method == "script_squad" and args.get("unit_id") == 0:
            # Instance zero is real. The current env writer uses zero as its
            # omitted-unit sentinel, so resolve it at submission after musters.
            members = [u for u in real_env.records() if u.instance_id == 0]
            if len(members) != 1 or not members[0].squad_id:
                raise IllegalOrder("unit 0 is not in a unique current orders squad")
            args.pop("unit_id")
            args["squad_id"] = members[0].squad_id
        if order.commander_iid is not None:
            method(by_iid[order.commander_iid], **args)
        else:
            method(**args)


def _holy_types(gamedata_db) -> set[int]:
    path = Path(gamedata_db)
    if not path.exists() or path.stat().st_size < 100_000:
        return set()
    con = sqlite3.connect(str(path))
    try:
        cols = {row[1] for row in con.execute("PRAGMA table_info(BaseU)")}
        if "H" not in cols:
            return set()
        out = set()
        for uid, h in con.execute("SELECT id, H FROM BaseU"):
            try:
                if int(h) > 0:
                    out.add(int(uid))
            except (TypeError, ValueError):
                continue
        return out
    finally:
        con.close()


def _leadership_by_type(gamedata_db) -> dict[int, int]:
    """`{unit_type: leadership}` from the gamedata oracle's `BaseU.leader` -- public rules
    knowledge (how many troops a commander type may lead). Empty when the database is
    absent or an unpopulated DVC stub, like `_recruitable_units`."""
    path = Path(gamedata_db)
    if not path.exists() or path.stat().st_size < 100_000:
        return {}
    con = sqlite3.connect(str(path))
    try:
        cols = {row[1] for row in con.execute("PRAGMA table_info(BaseU)")}
        if "id" not in cols or "leader" not in cols:
            return {}
        out: dict[int, int] = {}
        for unit_id, lead in con.execute("SELECT id, leader FROM BaseU"):
            try:
                out[int(unit_id)] = int(lead)
            except (TypeError, ValueError):
                continue
        return out
    finally:
        con.close()


def _recruitable_units(gamedata_db, nation_id: int) -> list[tuple[int, int]]:
    """`[(unit_id, cost), ...]` for every troop/commander this nation's fort can
    recruit, read from the gamedata oracle -- public rules knowledge (what the
    recruitment menu offers this nation), never a read of another nation's
    state. Empty (not an error) when the database is absent or an unpopulated
    DVC stub, matching the gamedata-missing convention
    `gym_env._load_capabilities` already uses."""
    path = Path(gamedata_db)
    if not path.exists() or path.stat().st_size < 100_000:
        return []
    con = sqlite3.connect(str(path))
    try:
        cols = {row[1] for row in con.execute("PRAGMA table_info(BaseU)")}
        if "id" not in cols or "basecost" not in cols:
            return []
        ids: set[str] = set()
        for table in ("fort_troop_types_by_nation", "fort_leader_types_by_nation"):
            ids.update(
                row[0]
                for row in con.execute(
                    f"SELECT monster_number FROM {table} WHERE nation_number = ?", (str(nation_id),)
                )
            )
        if not ids:
            return []
        placeholders = ", ".join("?" * len(ids))
        out: list[tuple[int, int]] = []
        # THE ENGINE'S price, by its own formula (agent/tactics/pricing.py): a `basecost` of
        # 10010 is 10 gold for Infantry of Ulm and 190 for a Master Smith. Read as "the
        # remainder", every commander cost 10 gold and the lane bought three Master Smiths for
        # 30 gold each turn (2026-09-05).
        from dominions.agent.tactics.pricing import gold_costs

        prices = gold_costs(gamedata_db)
        for (unit_id,) in con.execute(
            f"SELECT id FROM BaseU WHERE id IN ({placeholders})", tuple(ids)
        ):
            try:
                if int(unit_id) in prices:
                    out.append((int(unit_id), int(prices[int(unit_id)])))
            except (TypeError, ValueError):
                continue  # a malformed id is skipped, not guessed at
        return out
    finally:
        con.close()


@dataclass
class Decision:
    """What a deliberator returns: which ranked alternative each lane submits
    (`choices`, default 0 = the specialist's own choice), extra orders of its
    own, lanes it wants re-run under `constraints` BEFORE deciding (the
    Coordinator re-runs them and calls the deliberator again, at most
    `Coordinator.MAX_RERUNS` times), and its stated reasoning -- the record a
    fast specialist is later trained toward."""

    choices: dict[Lane, int] = field(default_factory=dict)
    extra_orders: list[ProposedOrder] = field(default_factory=list)
    rerun: dict[Lane, dict] = field(default_factory=dict)
    reasoning: str = ""


class Coordinator:
    """Runs one turn against `env`: builds the ONE fog-limited `Observation`,
    runs every configured lane in order sharing a `TurnContext`, lets
    `Synthesis` reconcile their proposals into a legal order set and submit it,
    then steps `env` for real and returns the standard 5-tuple `step()` result.

    `env` is a `dominions.gym.gym_env.DominionsGymEnv` that has already had
    `reset()` called -- the Coordinator owns one turn's decision + submission,
    not episode lifecycle. `deciders` must cover every pluggable lane
    (`decider.default_deciders()` is the out-of-the-box config); SYNTHESIS is
    not one of them (see the module docstring).

    Two ways to play a turn, one harness (decided 2026-09-02):
    - `mode=FAST` -- every lane's specialist runs once under a small `budget`,
      each lane's FIRST alternative is submitted. No deliberator, nothing slow:
      the mode training and RL run in.
    - `mode=DELIBERATE` -- the lanes run first (same specialists, open budget),
      then `deliberator.deliberate(obs, ctx)` reads every lane's ranked
      `Proposal` and returns a `Decision`: which alternative each lane submits,
      orders of its own, and lanes to re-run under constraints (`ask`). A real
      game turn is not time-bound, so this is where a language model, a search
      or a critic spends as long as it likes. Every deliberate turn is appended
      to `log_path` as one JSON line -- proposals, decision, reasoning -- the
      preference data that distils deliberation back into the fast specialists.
    Legality is identical in both: Synthesis is the same gate.

    Horizon: the Coordinator keeps `history` (every earlier fog-limited
    observation of this game) and per-lane `memory` across turns and threads
    both through `TurnContext`, so a specialist may plan or search across turns.
    """

    #: THE ORDER OF A TURN IS THE ORDER OF A HEADQUARTERS (user direction 2026-09-04):
    #: the staff report, the general decides, the orders are written, the gate rules, the
    #: orders go out.
    #:
    #: The INTELLIGENCE STAFF is the tracker set, not the lanes -- it runs in `staff.update`
    #: before any lane is called, so by the time STRATEGY decides, the store already holds
    #: the priced attack options, the campaign sequence, the mage inventory and the purse.
    #: The lanes are the officers who WRITE the orders, so they follow the decision.
    #:
    #: PERCEPTION first (later lanes read its summary off `ctx`); STRATEGY second (the
    #: general: it sets the route THIS turn, which the allocator then splits the purse by);
    #: the spending lanes next; SYNTHESIS last, and never in this tuple.
    #:
    #: An earlier build ran STRATEGY last so it could see this turn's refusals. That put the
    #: decision after the orders, which is backwards -- and it was never necessary: a refusal
    #: is recorded in `order_audit`, so LAST turn's refusals are readable at any point in the
    #: turn. `refusals_last_turn` gives the general that page without moving the general.
    LANE_ORDER = (
        Lane.PERCEPTION,
        Lane.STRATEGY,
        Lane.DIPLOMACY,
        Lane.ECONOMY,
        Lane.CHURCH,
        Lane.MILITARY,
        Lane.MAGIC,
        Lane.BATTLE,
    )

    MAX_RERUNS = 3
    FAST_BUDGET = Budget(seconds=1.0, rollouts=0, tokens=0)

    #: Fast-mode selection among a lane's ranked alternatives: "first" (evaluation)
    #: or "sample" (training: a softmax over the alternatives' scores at
    #: `temperature`, uniform where scores are absent) -- the exploration knob
    #: the user asked for, so the same specialists yield diverse trajectories.
    SELECTIONS = ("first", "sample")

    def __init__(
        self,
        env,
        deciders: dict[Lane, Decider],
        *,
        mode: str = FAST,
        deliberator=None,
        log_path: Path | None = None,
        budget: Budget | None = None,
        selection: str = "first",
        temperature: float = 1.0,
        seed: int | None = None,
        staff=None,
        store=None,
        research_policy=None,
        strategy_experiment=None,
    ):
        missing = [lane for lane in self.LANE_ORDER if lane not in deciders]
        if missing:
            raise ValueError(f"no decider configured for lane(s): {[m.value for m in missing]}")
        if mode not in (FAST, DELIBERATE):
            raise ValueError(f"mode must be {FAST!r} or {DELIBERATE!r}, got {mode!r}")
        if mode == DELIBERATE and deliberator is None and research_policy is None:
            raise ValueError(
                "deliberate mode needs a deliberator (an object with deliberate(obs, ctx))"
            )
        # NO NETWORK ON THE TRAINING PATH (user direction 2026-09-04). A language model at
        # tens of tokens a second cannot sit inside an RL loop that plays thousands of games.
        # FAST mode is that loop, so a decider that declares `needs_network` is refused here
        # rather than silently throttling a run to a crawl. Live play is DELIBERATE mode.
        if mode == FAST:
            networked = [
                lane.value for lane, d in deciders.items() if getattr(d, "needs_network", False)
            ]
            if networked:
                raise ValueError(
                    f"fast mode is the RL/self-play path and must not make network calls, but "
                    f"lane(s) {networked} declare needs_network. Use mode={DELIBERATE!r} for live play, "
                    f"or configure the distilled/rules decider for those lanes."
                )
        if research_policy is not None and deliberator is not None:
            raise ValueError("choose research_policy or deliberator, not both")
        if mode == FAST and getattr(research_policy, "needs_network", False):
            raise ValueError("network research policies require deliberate mode")
        self.research_policy = research_policy
        if strategy_experiment is not None:
            if not isinstance(strategy_experiment, dict):
                raise ValueError("strategy_experiment must be a mapping")
            self.strategy_experiment = dict(strategy_experiment)
        else:
            self.strategy_experiment = None
        self.env = env
        # B2 (documents/agent-harness-loops.md): the intelligence staff and its store. Both or neither.
        if (staff is None) != (store is None):
            raise ValueError("Coordinator needs both a staff and a store, or neither")
        self.staff, self.store = staff, store
        self.deciders = deciders
        self.synthesis = Synthesis()
        self.mode = mode
        self.deliberator = deliberator
        self.log_path = Path(log_path) if log_path else None
        self.budget = (
            budget if budget is not None else (self.FAST_BUDGET if mode == FAST else Budget())
        )
        if selection not in self.SELECTIONS:
            raise ValueError(f"selection must be one of {self.SELECTIONS}, got {selection!r}")
        self.selection = selection
        self.temperature = temperature
        self.rng = random.Random(seed)
        self.history: list = []
        self.memory: dict[Lane, dict] = {}

    def play_turn(self, ctx: TurnContext | None = None, before_submit=None):
        """Play exactly one turn: decide, (deliberate,) reconcile, submit, step.
        Returns the same `(obs, reward, terminated, truncated, info)` tuple
        `DominionsGymEnv.step` does; `info` additionally carries `"synthesis"`
        (the `SynthesisResult`), `"turn_context"` (the `TurnContext` every lane
        wrote into) and, in deliberate mode, `"decision"`."""
        if ctx is None:
            ctx = TurnContext()
        ctx.mode, ctx.budget, ctx.history, ctx.memory = (
            self.mode,
            self.budget,
            list(self.history),
            self.memory,
        )
        real_env = self.env._env
        if real_env is None:
            raise RuntimeError("call env.reset() before Coordinator.play_turn()")

        real_env.begin_turn()  # a fresh, turn-matched, cleared-to-hold base
        raw_observation = real_env.observe()  # god-view scores live ONLY in this object
        observation = isolation.fog_limited(raw_observation)  # what a decider may see
        if self.strategy_experiment is not None:
            ctx.features["strategy_experiment"] = {
                **self.strategy_experiment, "turn": observation.turn}
        from dominions.agent import attack_feedback

        if self.staff is not None:
            # B1+B2: the richer fog-limited Observation from the SAME .trn, then the staff
            # updates the beliefs BEFORE any lane plans (section 3: B1, B2 finish first)
            from dominions.agent.perception import perceive

            observation = perceive(
                Path(real_env.game_dir) / f"{real_env.nation_file}.trn",
                real_env.gamedata_db,
                real_env.nation_id,
                real_env.nation_file,
                game_settings=getattr(real_env, "game_settings", None),
            )
            if real_env.rebuild_each_turn:
                # The order writer clears the fresh .2h, but this observation remains the
                # current native .trn. Never overwrite native queue evidence with a derived
                # planning value; consumers use province_recruit_queues for site capacity.
                _record_planning_recruit_queue(observation)
            ctx.features["attack_mission_feedback"] = attack_feedback.update(
                self.store, observation
            )
            self.staff.update(observation, self.store)
            ctx.features["beliefs"] = self.store
        if self.staff is None:
            ctx.features["attack_mission_feedback"] = attack_feedback.update(
                self.store, observation
            )
        ctx.features["attack_target_reviews"] = attack_feedback.reliability(self.store, observation)
        from dominions.agent.prepared_recruitment import observe as observe_prepared_recruitment

        ctx.features["prepared_recruitment"] = observe_prepared_recruitment(observation, real_env)
        from dominions.agent.commander_point_evidence import build as point_evidence

        ctx.features["commander_recruitment_points"] = point_evidence(observation, ctx)
        from dominions.agent.beliefs.leader_threats import observe as observe_leader_threats

        ctx.features["leader_threat_evidence"] = observe_leader_threats(observation, self.store)
        from dominions.agent.beliefs.blessings import check_known_blessings

        ctx.features["known_blessing_checks"] = check_known_blessings(observation, self.store)
        from dominions.agent.beliefs.province_defense import observe as observe_pd

        ctx.features["province_defense_estimates"] = observe_pd(
            observation, ctx.features.get("province_defense_prior")
        )
        from dominions.agent import execution_monitor, fort_commitment, siege_transit

        ctx.features['siege_transit_arrivals'] = siege_transit.arrivals(self.store, observation)
        ctx.features["execution_feedback"] = execution_monitor.feedback(
            self.store, observation, gamedata_db=getattr(real_env, "gamedata_db", None))
        ctx.features["stalled_moves"] = execution_monitor.stalled_moves(
            self.store, observation, ctx.features["execution_feedback"])
        # A cast the engine never performed is not a cast. Remember the (caster, spell) pair
        # so the same futile order is not paid for again turn after turn -- v12-round17/g000
        # submitted Golem Construction on turns 49, 50 and 53 from a pretender the engine
        # silently refuses, and nothing in the loop ever noticed.
        execution_monitor.record_refusals(
            self.store, observation.turn,
            execution_monitor.refused_casts(ctx.features["execution_feedback"]))
        ctx.features["refused_casts"] = execution_monitor.known_refusals(self.store)
        ctx.features["probability_coverage"] = execution_monitor.probability_coverage(self.store, observation.turn)
        self._populate_features(ctx, real_env, observation)
        ctx.features["leader_mission_pool_enabled"] = bool(
            ctx.features.get("gamedata_db") and ctx.features.get("led_squads") is not None
            and self.research_policy is None
        )

        self._run_lanes_with_allocation(observation, ctx)

        # Compose the current cross-domain strategy after every specialist has
        # published its grounded candidates and before deliberation chooses the
        # final lane alternatives. Missing estimates remain absent/blocked.
        if observation.nation_id == 60:
            from dominions.agent.strategy_portfolio import refresh_national_portfolio

            refresh_national_portfolio(observation, ctx)

        if self.research_policy is not None:
            self.research_policy.apply(observation, ctx, stage="orders")
            decision = None
        else:
            decision = self._finalize_plan(observation, ctx)
        selected_commitments = execution_monitor.capture(ctx, decision.choices if decision else None)
        ctx.features["execution_replan_reasons"] = {}
        if ctx.features.get("leader_mission_pool_enabled"):
            from dominions.agent.mission_pool import resolve

            resolve(observation, ctx, decision.choices if decision else None)
            # Formation and scripting must follow the awarded actual deployments.
            self._run_lane(Lane.BATTLE, observation, ctx)

        commanders = real_env.commanders()
        if decision is not None and decision.extra_orders:
            ctx.record(
                LaneResult(
                    lane=Lane.SYNTHESIS,
                    decider=getattr(self.deliberator, "name", "deliberator"),
                    orders=list(decision.extra_orders),
                    plan="deliberator's own orders",
                )
            )
        # Re-evaluate paid construction after CURRENT choices, rather than
        # treating last turn's build order as authorization to keep working.
        from dominions.agent.fort_continuation import (
            assess_continuations,
            continuation_orders,
            recovery_candidates,
        )

        fort_observation = observation
        if (
            "fort_projects" not in observation.nation_state
            and hasattr(real_env, "game_dir")
            and hasattr(real_env, "gamedata_db")
        ):
            from dominions.agent.perception import perceive

            project_trn = Path(real_env.game_dir) / f"{real_env.nation_file}.trn"
            if project_trn.is_file():
                fort_observation = perceive(
                    project_trn, real_env.gamedata_db, real_env.nation_id, real_env.nation_file,
                    game_settings=getattr(real_env, "game_settings", None),
                )
        projects = fort_observation.nation_state.get("fort_projects", [])
        chosen = [
            order
            for result in ctx.lane_results.values()
            for order in result.chosen_orders(
                (decision.choices if decision else {}).get(result.lane, 0)
            )
        ]
        assessments = assess_continuations(
            fort_observation,
            projects,
            available_builder_ids={c.instance_id for c in commanders},
            current_orders=chosen,
            recovery_builder_ids=recovery_candidates(fort_observation, ctx),
            cancelled_builder_ids=ctx.features.get("cancelled_fort_builders", []),
        )
        ctx.features["fort_continuation_assessments"] = assessments
        ctx.features["fort_continuation_orders"] = continuation_orders(
            projects, assessments, turn=fort_observation.turn
        )
        ctx.features["reserved_fort_builders"] = [
            o.commander_iid for o in ctx.features["fort_continuation_orders"]
        ]
        from dominions.agent.deployment import assess, refusals

        military = self.deciders[Lane.MILITARY]
        from dominions.agent.recruit_leadership_evidence import build as leadership_evidence
        from dominions.agent.recruit_leadership_review import review as review_recruitment

        ctx.features["recruitment_leadership"] = leadership_evidence(observation, ctx)
        from dominions.agent.commander_point_evidence import build as point_evidence

        ctx.features["commander_recruitment_points"] = point_evidence(observation, ctx)
        from dominions.agent.recruit_leadership_plan import finalize as finalize_recruitment

        economy = self.deciders[Lane.ECONOMY]
        if hasattr(economy, "_local_commander"):
            finalize_recruitment(
                observation, ctx, decision.choices if decision else None,
                economy._local_commander,
            )
        ctx.features["deployment_assessments"] = []

        def review(applied):
            rejected = review_recruitment(observation, ctx, applied)
            if hasattr(military, "preservation_refusal"):
                rows = assess(observation, ctx, applied)
                ctx.features["deployment_assessments"].extend(rows)
                rejected.extend(refusals(rows, applied, military))
                from dominions.agent.siege_review import review as review_siege

                siege_rows, siege_rejections = review_siege(observation, ctx, applied, military)
                ctx.features.setdefault("siege_deployment_assessments", []).extend(siege_rows)
                rejected.extend(siege_rejections)
            return rejected

        synthesis_result = self.synthesis.apply(
            ctx,
            real_env,
            commanders,
            decision.choices if decision else None,
            review=review,
            observation=observation,
        )
        ctx.record(
            LaneResult(
                lane=Lane.SYNTHESIS,
                decider="synthesis",
                orders=[
                    o
                    for o in ctx.features.get("fort_continuation_orders", [])
                    if o in synthesis_result.applied
                ],
                plan=f"applied {len(synthesis_result.applied)}, "
                f"rejected {len(synthesis_result.rejected)}",
            )
        )
        ctx.features["execution_monitor"] = execution_monitor.audit(
            selected_commitments, synthesis_result,
            replan_reasons=ctx.features.get("execution_replan_reasons"),
        )
        execution_monitor.persist(self.store, observation.turn, ctx.features["execution_monitor"], hosted=False, observation=observation)
        from dominions.agent.lanes.church import reconcile_temple_rejections

        reconcile_temple_rejections(ctx, synthesis_result.rejected)
        if decision is not None and (self.mode == DELIBERATE or self.log_path is not None):
            self._log_deliberation(observation, ctx, decision, synthesis_result)
        self.history.append(observation)

        # Every real order was already written above, directly through `real_env`.
        # This "hold" gym action re-issues nothing (`DominionsGymEnv._apply`'s
        # hold branch is a no-op edit) -- it exists only to drive the wrapper's
        # already-proven seal -> host -> observe -> encode plumbing, once, for
        # this turn, so `play_turn` returns the standard gym step shape.
        if before_submit is not None:
            # OBSERVED MODE: the orders are WRITTEN into the .2h by now but nothing is sealed
            # or hosted yet, so a reviewer sees exactly what would be submitted and can stop
            # the turn before it happens. Returning False aborts without hosting.
            if before_submit(observation, ctx, synthesis_result) is False:
                raise TurnNotSubmitted(observation.turn)
        hold_action = {"verb": 0, "commander": 0, "arg": 0}
        encoded, reward, terminated, truncated, info = self.env.step(hold_action)
        execution_monitor.persist(
            self.store, observation.turn, ctx.features["execution_monitor"],
            hosted=info.get("turn") == observation.turn + 1, observation=observation,
        )
        info["synthesis"] = synthesis_result
        siege_transit.record(self.store, observation, ctx, synthesis_result.applied,
                             hosted=info.get('turn') == observation.turn + 1)
        # A fort builder's assignment survives the turn: he is held to his site until it
        # is built, lost, or he is dead (`fort_commitment`). Recorded from the APPLIED
        # orders, like the siege route above, so a plan that never reached the orders
        # file commits nobody.
        fort_commitment.record(self.store, observation, ctx, synthesis_result.applied,
                               hosted=info.get('turn') == observation.turn + 1)
        info["turn_context"] = ctx
        info["decision"] = decision
        if self.store is not None:
            # GameFinished can return a stale report; only an observed next turn
            # establishes that the submitted mission passed through hosting.
            if info.get("turn") == observation.turn + 1:
                attack_feedback.record_submitted(
                    self.store,
                    observation,
                    synthesis_result.applied,
                    trajectory=ctx.features.get("trajectory"),
                )
                returned = info.get("raw_observation")
                if returned is not None and returned.turn == observation.turn + 1:
                    attack_feedback.update(self.store, returned)
            self._record_decisions(observation, ctx, synthesis_result, decision)
            info["beliefs_snapshot"] = self.store.snapshot(
                observation.turn
            )  # B7: the beliefs as they stood
        return encoded, reward, terminated, truncated, info

    def _finalize_plan(self, observation, ctx: TurnContext) -> Decision | None:
        """Rebuild downstream plans when selection changes their strategic premise.

        A selected alternative index alone cannot change the route already used by
        claims and orders. No order is submitted until the selected and executed
        strategy agree. Repeated contradictory revisions fail before submission.
        """
        sampled_strategy = None
        for attempt in range(self.MAX_RERUNS + 1):
            planned_route = (ctx.features.get("trajectory") or {}).get("route")
            if self.mode == DELIBERATE:
                decision = self._deliberate(observation, ctx)
            elif self.selection == "sample":
                choices = self._sample_choices(ctx)
                if sampled_strategy is None:
                    sampled_strategy = choices.get(Lane.STRATEGY, 0)
                choices[Lane.STRATEGY] = sampled_strategy
                decision = Decision(choices=choices, reasoning="fast-mode sampled exploration")
            else:
                return None
            for lane, index in decision.choices.items():
                result = ctx.lane_results.get(lane)
                alts = result.proposal.alternatives if result and result.proposal else []
                if (
                    not isinstance(index, int)
                    or isinstance(index, bool)
                    or not 0 <= index < len(alts)
                ):
                    raise ValueError(f"invalid alternative {index!r} for {lane}")
            strategy = ctx.lane_results.get(Lane.STRATEGY)
            if not strategy or not strategy.proposal or not strategy.proposal.alternatives:
                return decision
            alt = strategy.proposal.alternatives[decision.choices.get(Lane.STRATEGY, 0)]
            route = alt.features.get("route")
            if route is None or route == planned_route:
                return decision
            if attempt == self.MAX_RERUNS:
                raise RuntimeError("selected strategy did not stabilize before submission")
            if not isinstance(route, str):
                raise ValueError("strategy route must be a string")
            _, _, target = route.partition(":")
            trajectory = {
                "turn": observation.turn,
                "route": route,
                "target": int(target) if target.isdigit() else None,
                "goal_provinces": alt.features.get("goals", {}),
            }
            ctx.features["trajectory"] = trajectory
            strategy.stance, strategy.plan = route, alt.plan
            store = ctx.features.get("beliefs")
            if store is not None:
                from dominions.agent.lanes.strategy import TRAJECTORY

                store.register(TRAJECTORY)
                # Exactly one committed route per turn, including after revision.
                store.db.execute("DELETE FROM trajectory WHERE turn = ?", (observation.turn,))
                store.write(
                    "trajectory",
                    [
                        {
                            "turn": observation.turn,
                            "turn_seen": observation.turn,
                            "confidence": 1.0,
                            "basis": "selected alternative: " + (alt.plan or route),
                            "route": route,
                            "target": trajectory["target"],
                            "score": alt.score,
                            "trigger": "deliberate revision"
                            if self.mode == DELIBERATE
                            else "sampled revision",
                            "goals": json.dumps(trajectory["goal_provinces"]),
                        }
                    ],
                )
            for lane in self.LANE_ORDER[2:]:
                ctx.lane_results.pop(lane, None)
            ctx.features.pop("demand", None)
            # Re-run diplomacy before allocating so same-turn war decisions are visible to
            # economy claims.  The remaining post-diplomacy lanes then spend that allocation.
            self._run_post_diplomacy_lanes(observation, ctx)
        raise AssertionError("unreachable")

    def _run_lanes_with_allocation(self, observation, ctx) -> None:
        """Run the normal lane order, allocating after diplomacy and before economy."""
        for lane in self.LANE_ORDER:
            self._run_lane(lane, observation, ctx)
            if lane is Lane.ECONOMY:
                self._recycle_economy_residual(observation, ctx)
            if lane is Lane.DIPLOMACY:
                # Claims such as mercenary missions consult the current diplomacy result,
                # including a war declared this turn.
                self._allocate(observation, ctx)

    def _run_post_diplomacy_lanes(self, observation, ctx) -> None:
        """Run one revised post-strategy pass without duplicating diplomacy or allocation."""
        self._run_lane(Lane.DIPLOMACY, observation, ctx)
        self._allocate(observation, ctx)
        for lane in self.LANE_ORDER[3:]:
            self._run_lane(lane, observation, ctx)
            if lane is Lane.ECONOMY:
                self._recycle_economy_residual(observation, ctx)

    def _recycle_economy_residual(self, observation, ctx) -> None:
        """Move provable unused economy gold to already-declared later claims.

        Recruitment production caps can leave a large economy grant unused. The
        transfer is based on selected orders and native unit prices; an unknown
        economy order blocks recycling rather than risking an overdraw. Only
        claims that already existed during allocation receive the residual.
        """
        budget = ctx.features.get("budget")
        claims = ctx.features.get("allocation_claims") or []
        economy = ctx.lane_results.get(Lane.ECONOMY)
        if budget is None or economy is None:
            return
        grant = float(budget.granted("economy"))
        if grant <= 0:
            return
        costs = ctx.features.get("unit_costs") or {}
        spent = 0.0
        for order in economy.chosen_orders():
            if order.method == "recruit":
                cost = (costs.get(int(order.args.get("unit_id"))) or {}).get("gold")
                quantity = order.args.get("quantity", 1)
                if (not isinstance(cost, (int, float))
                        or not isinstance(quantity, int) or quantity < 0):
                    return
                spent += float(cost) * quantity
            elif order.method in {"bid_mercenary", "buy_mercenary", "mercenary"}:
                amount = order.args.get("amount")
                if not isinstance(amount, (int, float)) or amount < 0:
                    return
                spent += float(amount)
            elif order.method in {"build", "build_fort", "build_temple", "build_lab"}:
                amount = order.args.get("gold_cost")
                if amount is None and order.method == "build" and order.args.get("building") == "fort":
                    for investment in (ctx.features.get("fort_investments")
                                       or [ctx.features.get("fort_investment") or {}]):
                        if investment and investment.get("builder") == order.commander_iid:
                            amount = investment.get("gold")
                            break
                if not isinstance(amount, (int, float)) or amount < 0:
                    return
                spent += float(amount)
            elif order.method not in {"set_research_priority"}:
                return
        residual = max(0.0, grant - spent)
        if residual <= 0:
            return
        economy_grants = [
            (key, float(value))
            for key, value in budget.grants.items()
            if key[0] == "economy" and float(value) > 0
        ]
        economy_grants.sort(key=lambda item: item[0][1] != "residual production")
        available_residual = sum(value for _, value in economy_grants)
        if available_residual <= 0:
            return
        residual = min(residual, available_residual)
        later = {Lane.CHURCH, Lane.MILITARY, Lane.MAGIC, Lane.BATTLE}
        moved = 0.0
        for claim in claims:
            if claim.lane not in {lane.value for lane in later} or claim.currency != "gold":
                continue
            key = (claim.lane, claim.purpose)
            need = max(0.0, float(claim.want) - float(budget.grants.get(key, 0.0)))
            give = min(need, residual - moved)
            if give <= 0:
                continue
            # The same indivisible price the allocator honours (`allocator.Claim.minimum`):
            # recycled gold that cannot complete the purchase is left where the economy lane
            # can still spend it, instead of being parked on a claim that will refuse it.
            standing = float(budget.grants.get(key, 0.0))
            if getattr(claim, "minimum", 0.0) > 0 and standing + give < float(claim.minimum):
                continue
            remaining_give = give
            for source_key, source_amount in economy_grants:
                if remaining_give <= 0:
                    break
                taken = min(source_amount, remaining_give)
                budget.grants[source_key] = max(
                    0.0, budget.grants.get(source_key, 0.0) - taken)
                remaining_give -= taken
            budget.grants[key] = budget.grants.get(key, 0.0) + round(give, 1)
            moved += give
            if moved >= residual:
                break
        ctx.features["recycled_economy_gold"] = round(moved, 1)
        ctx.features["unallocated_economy_gold"] = round(residual - moved, 1)

    def _record_decisions(self, observation, ctx: TurnContext, synthesis_result, decision) -> None:
        """The central record of what every subsystem DECIDED this turn and from what
        (user direction 2026-09-03): one `decision` row per lane -- the decider that
        served it, its stance and plan, the chosen alternative and every alternative it
        ranked, the orders it proposed and which of them Synthesis applied or rejected,
        the trajectory it planned under, and the beliefs turn it read -- in the same
        store as the beliefs, so a game's reasoning is replayable next to its facts."""
        import json as _json

        from dominions.agent.beliefs.store import TableSpec

        self.store.register(
            TableSpec(
                "decision",
                {
                    "lane": "TEXT",
                    "decider": "TEXT",
                    "stance": "TEXT",
                    "plan": "TEXT",
                    "chosen": "INTEGER",
                    "alternatives": "TEXT",
                    "orders": "TEXT",
                    "applied": "INTEGER",
                    "rejected": "INTEGER",
                    "route": "TEXT",
                    "summary": "TEXT",
                    "trace": "TEXT",
                },
                key=("lane",),
            )
        )
        # THE CAPABILITY AUDIT: one row per order the turn proposed, applied or not, with the
        # writer's own reason when it refused. Every failure in this build so far was a
        # capability gap that read as bad play -- a research writer that refused every order
        # for a game, a muster the file could not carry, an orders file the engine discarded --
        # and none of them was recorded anywhere a run could count (2026-09-03).
        self.store.register(
            TableSpec(
                "order_audit",
                {
                    "lane": "TEXT",
                    "method": "TEXT",
                    "commander": "INTEGER",
                    "args": "TEXT",
                    "applied": "INTEGER",
                    "reason": "TEXT",
                    "value": "REAL",
                    "value_node": "TEXT",
                    "value_basis": "TEXT",  # the scoring contract (agent/value.py)
                    "win": "REAL",
                    "win_basis": "TEXT",
                },  # the second axis: change in P(win)
                key=("lane", "method", "commander", "args"),
            )
        )
        audit = []
        for lane, lr in ctx.lane_results.items():
            for order in lr.chosen_orders((decision.choices if decision else {}).get(lane, 0)):
                refusal = next((why for o, why in synthesis_result.rejected if o is order), None)
                audit.append(
                    {
                        "turn": observation.turn,
                        "turn_seen": observation.turn,
                        "confidence": 1.0,
                        "basis": "synthesis",
                        "lane": lane.value,
                        "method": order.method,
                        "commander": order.commander_iid,
                        "args": _json.dumps(order.args, sort_keys=True, default=str)[:400],
                        "applied": 0 if refusal is not None else 1,
                        "reason": refusal,
                        "value": getattr(order.valuation, "value", None),
                        "value_node": getattr(order.valuation, "node", None),
                        "value_basis": (getattr(order.valuation, "basis", None) or None),
                        "win": getattr(order.valuation, "win", None),
                        "win_basis": (getattr(order.valuation, "win_basis", None) or None),
                    }
                )
        if audit:
            self.store.write("order_audit", audit)
        # THE SITUATION, in sentences: one per nation we know of, plus a paragraph per
        # sub-agent with its recent history. Written into the same store as the facts so the
        # game's single log can be rebuilt later without replaying anything.
        from dominions.agent import briefing as _briefing

        self.store.register(
            TableSpec(
                "briefing",
                {"nation": "INTEGER", "sentence": "TEXT", "lanes": "TEXT"},
                key=("nation",),
            )
        )
        briefs = [
            {
                "turn": observation.turn,
                "turn_seen": observation.turn,
                "confidence": 1.0,
                "basis": "sub-agent assessments",
                "nation": b.nation,
                "sentence": b.sentence,
                "lanes": None,
            }
            for b in _briefing.nation_briefs(observation, self.store)
        ]
        briefs.append(
            {
                "turn": observation.turn,
                "turn_seen": observation.turn,
                "confidence": 1.0,
                "basis": "sub-agent assessments",
                "nation": -1,
                "sentence": None,
                "lanes": _json.dumps(_briefing.lane_briefs(self.store, observation.turn)),
            }
        )
        self.store.write("briefing", briefs)
        # INTEL: every nation's pretender title and the magic it gives away, offered as an
        # observation (`obs.gods`), in the brief, and kept here per turn (user 2026-09-04)
        self.store.register(
            TableSpec(
                "belief_god",
                {
                    "nation": "INTEGER",
                    "title": "TEXT",
                    "phrases": "TEXT",
                    "scales6": "TEXT",
                    "paths_guess": "TEXT",
                },
                key=("nation",),
            )
        )
        self.store.write(
            "belief_god",
            [
                {
                    "turn": observation.turn,
                    "turn_seen": observation.turn,
                    "confidence": 1.0,
                    "basis": "trn god-title record; paths are a keyword guess",
                    "nation": n,
                    "title": g["title"],
                    "phrases": json.dumps(g["phrases"]),
                    "scales6": json.dumps(g["scales6"]),
                    "paths_guess": json.dumps(g.get("paths_guess", {})),
                }
                for n, g in (getattr(observation, "gods", None) or {}).items()
            ],
        )

        applied = {
            (o.method, o.commander_iid, _json.dumps(o.args, sort_keys=True))
            for o in synthesis_result.applied
        }
        rejected = {
            (o.method, o.commander_iid, _json.dumps(o.args, sort_keys=True))
            for o, _ in synthesis_result.rejected
        }
        choices = decision.choices if decision is not None else {}
        route = (ctx.features.get("trajectory") or {}).get("route")
        rows = []
        for lane, lr in ctx.lane_results.items():
            chosen = choices.get(lane, 0)
            orders = lr.chosen_orders(chosen)
            keys = [
                (o.method, o.commander_iid, _json.dumps(o.args, sort_keys=True)) for o in orders
            ]
            alts = [
                {
                    "plan": a.plan,
                    "score": a.score,
                    "value": a.value,
                    "n_orders": len(a.orders),
                    "features": a.features,
                    "trace": [
                        {"step": r.step, "saw": r.saw, "concluded": r.concluded, "weight": r.weight}
                        for r in a.trace
                    ],
                }
                for a in (lr.proposal.alternatives if lr.proposal else [])
            ]
            rows.append(
                {
                    "turn": observation.turn,
                    "turn_seen": observation.turn,
                    "confidence": 1.0,
                    "basis": f"beliefs@{observation.turn}",
                    "lane": lane.value,
                    "decider": lr.decider,
                    "stance": lr.stance,
                    "plan": lr.plan,
                    "chosen": chosen,
                    "alternatives": _json.dumps(alts, default=str),
                    "orders": _json.dumps(
                        [
                            {"method": o.method, "commander": o.commander_iid, "args": o.args}
                            for o in orders
                        ]
                    ),
                    "applied": sum(1 for k in keys if k in applied),
                    "rejected": sum(1 for k in keys if k in rejected),
                    "route": route,
                    "summary": lr.proposal.summary if lr.proposal else None,
                    "trace": _json.dumps(
                        alts[chosen]["trace"] if chosen < len(alts) else [], default=str
                    ),
                }
            )
        self.store.write("decision", rows)
        # FINDINGS BECOME PROPOSALS, in the same ledger as the play that produced them. A flag
        # is a sentence; a proposal is a shape with a check. Recorded here, checked and minted
        # by `agent/proposals.py`, tested at scale in training mode WITHOUT the model.
        flags = (ctx.features.get("adviser") or {}).get("flags") or []
        if flags:
            from dominions.agent import proposals as _props

            game = str(getattr(getattr(self.env, "_env", None), "game_dir", "") or "")
            _props.record(
                self.store,
                [_props.from_flag(f, turn=observation.turn, source_game=game) for f in flags],
            )

    def _allocate(self, observation, ctx: TurnContext) -> None:
        """Split this turn's purse between the lanes, in the trajectory route's priority
        order, and put the result in `ctx.features["budget"]` before any lane spends.

        Claims come from the deciders themselves: a decider may define `claim(obs, ctx) ->
        [allocator.Claim]`; one that does not claims nothing. Runs after the strategy lane so
        the route is known, and before every spending lane. The whole allocation (purse,
        reserve, each grant and each refusal) is a `Reason` trail recorded as its own lane
        result, so "why did the recruiter only buy two soldiers" is answerable from the
        stored game."""
        from dominions.agent import allocator as _alloc

        store = ctx.features.get("beliefs")
        route = (ctx.features.get("trajectory") or {}).get("route")
        claims: list[_alloc.Claim] = []
        for lane, decider in self.deciders.items():
            maker = getattr(decider, "claim", None)
            if maker is None:
                continue
            for claim in maker(observation, ctx) or []:
                claims.append(claim)
        from dominions.agent.gold_investment import reserve
        from dominions.agent.siege_reports import defensive_current

        # The ONE stated exception to the ordinal spending tiers (allocator.TIER_*): a
        # decoded native report that one of OUR OWN forts is under siege THIS turn. Nothing
        # else reorders them; with no such report the default order (mages, forts, other
        # commanders, troops) stands.
        besieged = tuple(sorted({row["province"] for row in defensive_current(observation)}))
        ctx.features["besieged_own_forts"] = list(besieged)
        # The church lane's own analysis, computed in its `claim()` above from the decoded
        # `belief_dominion_projection` row. When it says our candles reach zero inside the
        # horizon, the temple -- the only purchase that raises the dominion CEILING -- is
        # served before every other tier. See allocator.DOMINION_TIER for the measurement.
        dominion_emergency = bool(
            ((ctx.features.get("church") or {}).get("analysis") or {}).get("dominion_collapsing")
        )
        budget = _alloc.allocate(claims, store, observation.turn, route=route,
                                 reserve_gold=reserve(observation.turn, ctx.features.get('trajectory')),
                                 besieged_forts=besieged,
                                 dominion_emergency=dominion_emergency)
        ctx.features["allocation_claims"] = list(claims)
        # Once every explicit claim has been served, expose only the genuinely
        # unclaimed gold to economy production as an optional ceiling.  The
        # production decider still applies queue, resource/RP, and leadership
        # feasibility before emitting orders; this cannot steal from magic,
        # forts, or any other explicit claim.
        if any(claim.lane == "economy" for claim in claims):
            purse_gold = budget.purse.get(_alloc.GOLD)
            if isinstance(purse_gold, (int, float)):
                committed = sum(budget.grants.values())
                residual = max(0.0, float(purse_gold) - float(budget.reserve) - committed)
                if residual > 0:
                    budget.grants[("economy", "residual production")] = round(residual, 1)
                    budget.trace.append(Reason(
                        "residual production ceiling",
                        {"lane": "economy"},
                        {"gold": round(residual, 1), "basis": "after explicit claims and reserve"},
                    ))
        ctx.features["budget"] = budget
        ctx.record(
            LaneResult(
                lane=Lane.SYNTHESIS,
                decider="allocator",
                plan=f"purse {budget.purse.get('gold')} gold, reserve {budget.reserve}, "
                f"{len(budget.grants)} grant(s) of {len(claims)} claim(s)",
                proposal=Proposal(
                    alternatives=[
                        Alternative(
                            plan="the turn's allocation",
                            trace=list(budget.trace),
                            features={
                                "grants": {
                                    f"{ln}:{pp}": v for (ln, pp), v in budget.grants.items()
                                },
                                "currency_grants": {
                                    f"{ln}:{pp}:{currency}": amount
                                    for (ln, pp, currency), amount in budget.currency_grants.items()
                                },
                                "purse": budget.purse,
                                "reserve": budget.reserve,
                                "route": route,
                            },
                        )
                    ],
                    summary="resource allocation",
                ),
            )
        )

    def _sample_choices(self, ctx: TurnContext) -> dict[Lane, int]:
        """One alternative index per lane, drawn by softmax over scores at
        `temperature` (uniform among alternatives without a score)."""
        choices: dict[Lane, int] = {}
        for lane, result in ctx.lane_results.items():
            alts = result.proposal.alternatives if result.proposal else []
            if len(alts) < 2:
                continue
            scores = [a.score for a in alts]
            if any(s is None for s in scores):
                weights = [1.0] * len(alts)
            else:
                top = max(scores)
                weights = [math.exp((s - top) / max(self.temperature, 1e-6)) for s in scores]
            choices[lane] = self.rng.choices(range(len(alts)), weights=weights)[0]
        return choices

    def _run_lane(self, lane: Lane, observation, ctx: TurnContext) -> LaneResult:
        isolation.assert_fog_limited(observation)  # the choke point, re-checked every call
        t0 = time.perf_counter()
        from dominions.agent.mission_pool import BIDDING_LANES, proposal_view

        original = ctx.lane_results
        if ctx.features.get("leader_mission_pool_enabled") and lane in BIDDING_LANES:
            ctx.lane_results = proposal_view(observation, original, ctx)
        try:
            result = self.deciders[lane].decide(observation, ctx)
        finally:
            ctx.lane_results = original
        if result.proposal is not None:
            result.proposal.cost.setdefault("seconds", round(time.perf_counter() - t0, 4))
        ctx.record(result)
        if lane == Lane.STRATEGY and self.research_policy is not None:
            self.research_policy.apply(observation, ctx, stage="strategy")
            result = ctx.lane_results[lane]
        return result

    def ask(self, lane: Lane, observation, ctx: TurnContext, constraints: dict) -> LaneResult:
        """Re-run one lane's specialist under `constraints` (what a deliberator
        asked for -- "keep two armies home", "spend at most 300 gold"...). The
        specialist reads `ctx.constraints`; the re-run REPLACES that lane's
        result. A deliberator's tool, never a fast-mode path."""
        previous = dict(ctx.constraints)
        ctx.constraints = dict(constraints)
        try:
            return self._run_lane(lane, observation, ctx)
        finally:
            ctx.constraints = previous

    def _deliberate(self, observation, ctx: TurnContext) -> Decision:
        for _ in range(self.MAX_RERUNS + 1):
            decision = self.deliberator.deliberate(observation, ctx)
            if not isinstance(decision, Decision):
                raise TypeError(f"deliberator returned {type(decision).__name__}, not Decision")
            if not decision.rerun:
                return decision
            for lane, constraints in decision.rerun.items():
                self.ask(lane, observation, ctx, constraints)
        raise RuntimeError(f"deliberator kept asking for re-runs past MAX_RERUNS={self.MAX_RERUNS}")

    def _log_deliberation(
        self, observation, ctx: TurnContext, decision: Decision, synthesis_result: SynthesisResult
    ) -> None:
        """One JSON line per deliberate turn: every lane's ranked proposal, the
        decision, and what Synthesis actually applied -- the distillation record."""
        if self.log_path is None:
            return
        row = {
            "turn": observation.turn,
            "nation_file": observation.nation_file,
            "proposals": {
                lane.value: asdict(r.proposal)
                for lane, r in ctx.lane_results.items()
                if r.proposal is not None
            },
            "decision": {
                "choices": {lane.value: i for lane, i in decision.choices.items()},
                "extra_orders": [asdict(o) for o in decision.extra_orders],
                "reasoning": decision.reasoning,
            },
            "applied": [asdict(o) for o in synthesis_result.applied],
            "rejected": [[asdict(o), why] for o, why in synthesis_result.rejected],
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def _populate_features(self, ctx: TurnContext, real_env, observation=None) -> None:
        """Seed `ctx.features` with legal, local rules knowledge lanes can
        consume -- today, just what this nation can recruit and its cost. Never
        overwrites a feature a caller already set (e.g. from another ML model's
        output)."""
        ctx.features.setdefault("gamedata_db", real_env.gamedata_db)
        pending = getattr(real_env, "pending_recruitment", {})
        ctx.features["pending_recruitment"] = (
            pending if observation is not None and pending.get("turn") == observation.turn else {}
        )
        if "recruitable" not in ctx.features:
            ctx.features["recruitable"] = _recruitable_units(
                real_env.gamedata_db, real_env.nation_id
            )
        if "intel_gaps" not in ctx.features and observation is not None:
            # THE INTEL SIDE'S WISH LIST (user 2026-09-05): ranked, priced knowledge gaps, every
            # turn; the military lane's scouting playbook consumes it (agent/tactics/scouting.py)
            import sqlite3 as _sql3

            from dominions.agent.beliefs.gaps import rank_gaps

            ctx.features["intel_gaps"] = rank_gaps(observation, self.store)
            con = _sql3.connect(str(real_env.gamedata_db))
            try:
                from dominions.agent.movement import load_traits

                # The turn is not decoration here: a river freezes and a mountain pass shuts
                # WITH THE SEASON, and the turn file carries the dominion scale without it
                # (see `agent/movement`). The season rides with the traits every lane already
                # hands to `movement.refusal`, so no call site has to learn about it.
                ctx.features["movement_traits"] = load_traits(
                    con, turn=getattr(observation, "turn", None)
                )
                ctx.features["stealthy_types"] = {
                    int(r[0])
                    for r in con.execute(
                        "SELECT id FROM BaseU WHERE stealthy IS NOT NULL AND stealthy != ''"
                    )
                }
                from dominions.agent.tactics.scouting import fort_scout_type

                ctx.features["scout_type"] = fort_scout_type(
                    con, real_env.nation_id, real_env.gamedata_db)
            finally:
                con.close()
            ctx.features.setdefault("scout_sites", [])
        if "research_queue" not in ctx.features:
            # what this turn's orders file already asks to research, so a lane does not
            # re-queue a school every turn for a refusal
            try:
                from dominions.formats import decode_2h as _d
                from dominions.formats import nation_orders as _n

                data = (Path(real_env.game_dir) / f"{real_env.nation_file}.2h").read_bytes()
                offset = _n.research_queue_offset(
                    data, set(_d.hp_by_type_from_db(Path(real_env.gamedata_db))), real_env.nation_id
                )
                ctx.features["research_queue"] = _n.read_queue_at(data, offset)[1]
            except (OSError, ValueError):
                ctx.features["research_queue"] = None  # not locatable: the lane may still try
        if observation is not None:
            from dominions.agent.path_leadership import build as path_leadership

            ctx.features["effective_leadership"] = path_leadership(
                observation, ctx.features.get("gamedata_db"))
        if "orderable" not in ctx.features:
            # WHO the orders file can actually carry an order for. A commander the engine once
            # named dead stays out of every rebuild, while the .trn still lists it, so
            # perception reports a commander Synthesis must then reject: four rejected orders a
            # turn in headless game 17 (2026-09-03). Lanes filter on this instead.
            cmds = real_env.commanders()
            ctx.features["orderable"] = {c.instance_id for c in cmds}
            if observation is not None:
                from dominions.agent.candidate_combat_setup import snapshot

                # A HELD TURN HAS NO ORDERS FILE. `commanders()` is then empty and the bytes
                # are only ever read per commander, so asking for them is both needless and
                # fatal: the file is gone and `_orders_bytes` refuses (v12-round54/g000 turn
                # 108, 2026-09-22 -- the nation was down to one province with nothing listed
                # to order, the rebuild held correctly, and this line crashed the game).
                order_bytes = getattr(real_env, "_orders_bytes", None)
                ctx.features["native_combat_setup"] = snapshot(
                    cmds, turn=observation.turn,
                    orders_bytes=order_bytes() if cmds and callable(order_bytes) else None)
            # which squads each commander leads, from the orders file's own slots -- the
            # tactician shapes standing squads with it every turn (agent/tactics/lane.py)
            ctx.features["led_squads"] = {
                c.instance_id: [
                    int(getattr(sq, "squad_id", getattr(sq, "id", 0)) or 0) for sq in c.squads
                ]
                for c in cmds
            }
            ctx.features["guard_squads"] = {
                c.instance_id: [sq.squad_id for sq in c.squads if getattr(sq, "order", None) == 4]
                for c in cmds
            }
        if "roles" not in ctx.features:
            # {type_id: role} for everything this nation can recruit, so the economy lane buys
            # by what a unit IS, not only by what it costs (it bought 7-gold chaff otherwise)
            try:
                from dominions.agent.tactics.roles import RoleBook

                book = RoleBook(Path(real_env.gamedata_db))
                ctx.features["roles"] = {
                    uid: book.role(uid) for uid, _ in (ctx.features.get("recruitable") or [])
                }
                # the WIDER pool (user 2026-09-05): what each owned province can recruit -- the
                # troop types its independent garrison showed before we took it
                from dominions.agent.recruit_mix import province_recruits
                from dominions.agent.tactics.pricing import gold_costs
                from dominions.formats import decode_2h
                from dominions.formats.recruitment_menu import load as load_troop_menus

                # The latest garrison belief may describe national PD after a
                # conquest. Only the native independent-population memory can
                # establish local recruitment families in the live pipeline.
                independent_lines = {}
                if hasattr(real_env, '_remembered_garrison_types'):
                    real_env._remembered_garrison_types()
                    independent_lines = {pid: dict(lines) for pid, lines in
                                         real_env.__dict__.get('_garrison_lines', {}).items()}
                ctx.features['independent_recruitment_lines'] = {
                    'turn': observation.turn, 'provinces': independent_lines,
                    'basis': 'native previously independent population; not current enemy PD'}
                prov = province_recruits(
                    observation,
                    self.store,
                    book.role,
                    gold_costs(real_env.gamedata_db),
                    decode_2h.leader_types_from_db(Path(real_env.gamedata_db)),
                    independent_lines=independent_lines,
                    mount_types=decode_2h.mount_types_from_db(Path(real_env.gamedata_db)),
                    verified_menus=load_troop_menus(real_env.game_dir, real_env.nation_file),
                    pending_sites=(ctx.features.get("pending_recruitment") or {}).get("sites", {}),
                    national_troops=[uid for uid, _ in _recruitable_units(
                        real_env.gamedata_db, observation.nation_id)],
                )
                ctx.features["province_recruits"] = prov
                from dominions.agent.recruit_mix import province_commanders

                ctx.features["province_commanders"] = province_commanders(
                    observation, self.store, gold_costs(real_env.gamedata_db),
                    independent_lines=independent_lines,
                )
                # A SCOUT IS ANY STEALTHY COMMANDER WE CAN BUY (user 2026-09-16), so a
                # conquered province's own 35-gold Scout outbids the capital's 80-gold Spy
                # and queues on that province's own commander points.
                from dominions.agent.tactics.scouting import scout_source

                # ... but only while it DELIVERS: a cheap source that never produced a scout
                # is refused and the fort's type used instead (scouting.delivery_record).
                refusals: list = []
                ctx.features["scout_source_refusals"] = refusals
                ctx.features["scout_type"], ctx.features["scout_sites"] = scout_source(
                    ctx.features.get("scout_type"),
                    (observation.nation_state or {}).get("capital_id"),
                    ctx.features["province_commanders"],
                    ctx.features.get("stealthy_types") or set(),
                    store=self.store,
                    refusals=refusals,
                )
                ctx.features["role_book"] = book.role  # any type's role (garrisons, sightings)
                from dominions.agent.recruit_mix import composite, unit_costs

                costs = unit_costs(real_env.gamedata_db)
                ctx.features["unit_costs"] = costs  # every currency, for the production cap
                ctx.features["unit_value"] = {
                    uid: composite(costs[uid]) for uid in ctx.features["roles"] if uid in costs
                }
                # Summon candidates from current owned stored paths and explicitly observed
                # school levels. This is a planning signal, not proof of full ritual
                # legality: instance paths, crosspaths, gems and other rules still matter.
                from dominions.agent.recruit_mix import summon_candidates
                from dominions.agent.research_state import observed_levels, observed_mage_paths

                mage_paths = observed_mage_paths(observation)
                levels = observed_levels(observation)
                ctx.features["summonable"] = summon_candidates(
                    real_env.gamedata_db, mage_paths, levels, nation=observation.nation_id
                )
                ctx.features["summon_research_basis"] = (
                    "current explicit per-school levels"
                    if levels
                    else "per-school research unavailable; aggregate score not used"
                )
                for pool in prov.values():
                    for uid, _ in pool:
                        ctx.features["roles"].setdefault(uid, book.role(uid))
            except (OSError, ValueError):
                ctx.features["roles"] = None
        if observation is not None and "events" not in ctx.features:
            # this turn's province events and the provinces of ours under threat (agent/beliefs/events.py)
            from dominions.agent.beliefs.events import fresh_threats, observed_events

            rows = observed_events(observation)
            ctx.features["events"] = rows
            ctx.features["threats"] = fresh_threats(observation, rows)
        if observation is not None:
            from dominions.agent.threats import visible_exposure

            ctx.features["visible_force_exposure"] = visible_exposure(observation)
        if observation is not None and "turn" not in ctx.features:
            ctx.features["turn"] = int(
                getattr(observation, "turn", 0) or 0
            )  # the win model's stage (agent/value.py)
        # Never expose arena.duel here: cloning the real resolver state reveals
        # hidden enemies through counterfactual outcomes. Oracle duels belong to
        # offline labels; a player search service must build belief-only scenarios.
        if "holy_types" not in ctx.features:
            # unit types with a holy level (BaseU.H): priests, whom the military must not march
            # off as army leaders while any other commander can lead (2026-09-05)
            ctx.features["holy_types"] = _holy_types(real_env.gamedata_db)
        if "commander_types" not in ctx.features:
            # WHICH types lead troops: the fort-leader and pretender lists, not BaseU.leader
            # (which reads 50 for plain infantry). Same oracle decode_2h uses.
            ctx.features["commander_types"] = decode_2h.leader_types_from_db(
                Path(real_env.gamedata_db)
            )
        # Verified local menu commanders also consume commander points and
        # supply leadership; national/pretender tables omit independent types.
        from dominions.agent.recruit_mix import include_local_commanders
        ctx.features["commander_types"] = include_local_commanders(
            ctx.features["commander_types"], ctx.features.get("province_commanders") or {})
        if "leadership" not in ctx.features:
            ctx.features["leadership"] = _leadership_by_type(real_env.gamedata_db)
