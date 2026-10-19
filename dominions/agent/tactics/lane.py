"""The battle lane, v2: TACTICIAN. Pick a playbook for the fight we expect, group the
soldiers into the squads it asks for, and script each squad's place, formation and orders.

Plain English. `MusterDecider` (v1) put loose recruits under whichever commander could lead
the most of them. That gets the army marching but says nothing about HOW it fights. This
decider does the tactical half: for each province of ours that holds troops, it works out who
we are about to fight (`tactics.force`), asks the playbook what shape to take
(`tactics.playbook`), and emits `muster` + `script_squad` orders -- with the whole chain of
reasons attached, so a later training run can ask why this shape and not another.

It stays a `Decider` like every other lane: rules today, a net or a language model later,
swapped in the dot's `harness.toml` without touching anything else.
"""
from __future__ import annotations

from pathlib import Path

from dominions.agent.decider import DeterministicDecider
from dominions.agent.tactics import force as F
from dominions.agent.tactics import playbook as PB
from dominions.agent.tactics.roles import RoleBook
from dominions.agent.types import (
    Alternative,
    Lane,
    LaneResult,
    Observation,
    ProposedOrder,
    Reason,
    TurnContext,
)

#: Separate namespace from the historical 0x00AA0000 allocator. The engine carries
#: squad IDs as uint32; reserve 16 bits for turn and 12 for sequence, without wrap.
SQUAD_ID_BASE = 0x40000000


def map_commitments(ctx):
    """Earlier map duties reserve leaders; this lane's previous pass is replaced."""
    from dominions.agent.deployment_planning import MAP_VERBS

    return {o.commander_iid for lane, result in ctx.lane_results.items()
            if lane != Lane.BATTLE for o in result.chosen_orders()
            if o.commander_iid is not None and o.method in MAP_VERBS}


def reserved_fort_builders(ctx: TurnContext) -> set[int]:
    """Return builders held by a live fort mission contract.

    A funded builder may be travelling to the site or waiting there for the
    first ``build`` order.  Continuing paid projects are carried forward by
    the production decider.  Existing squads remain observable and may be
    scripted; this set only blocks fresh automatic musters.
    """
    reserved: set[int] = set()
    investment = ctx.features.get("fort_investment")
    budget = ctx.features.get("budget")
    economy = ctx.lane_results.get(Lane.ECONOMY)
    economy_orders = economy.chosen_orders() if economy is not None else []
    if isinstance(investment, dict) and budget is not None and economy_orders:
        builder = investment.get("builder")
        purpose = investment.get("purpose")
        funded = (isinstance(builder, int) and isinstance(purpose, str)
                  and budget.granted("economy", purpose) >= investment.get("gold", 0))
        committed = any(o.commander_iid == builder and o.method in {"move", "build"}
                        for o in economy_orders) if funded else False
        if committed:
            reserved.add(builder)
    continuing = set(ctx.features.get("continuing_fort_builders") or ())
    for builder in continuing:
        if isinstance(builder, int) and any(
                o.commander_iid == builder and o.method in {"move", "build"}
                for o in economy_orders):
            reserved.add(builder)
    # A standing cross-turn commitment reserves its builder whatever this turn's
    # economy orders look like: he is held to his site until it is built, lost, or he
    # is dead, and a muster here is exactly the reassignment that must not happen.
    commitments = ctx.features.get("fort_commitments")
    if isinstance(commitments, dict):
        reserved.update(row["builder"] for row in commitments.get("held") or ())
    return reserved


def standing_spell_scripts(obs, province, casters, moving, db, facts, trace):
    """The CHOSEN battle rounds for the casters who stand in `province` this turn.

    WHY THIS EXISTS. Measured read-only on the live games of 2026-09-18 (`v12-round21`,
    coordinate `dominions_ulm_ma.199`): across 112 combined turns the agent wrote **3,073
    `script_commander {"order": "spells"}` orders and ZERO `script_spell` orders**, and
    every single one of those 3,073 came from this lane (`order_audit.lane = 'battle'`).
    `"spells"` is the engine's own auto-pick: it hands the whole battle back to the game AI.

    The only code in the harness that can write a CHOSEN round is
    `agent/combat_magic_plans.orders`, and the only caller of it is the military lane
    (`agent/lanes/military.py`), which attaches a plan to an attack option -- so a mage has
    to be inside a CHOSEN march to get one. The mage forts never march (19 provinces in
    g000, 42 in g001 produced no chosen attack at all), so no fort mage ever got a script,
    which is why Earthquake, Legions of Steel and Curse of Stones stood armed -- researched,
    living caster, gems in hand -- for 245 and 271 turn-objectives and were never scripted.
    That is UPSTREAM of PR #1502's finding (a script dropped because its caster was left out
    of a departing army): here no script was ever produced at all.

    So the standing garrison asks the same planner, with the same preconditions, about the
    battle it may have to fight WHERE IT STANDS. `combat_magic_plans.variants` already
    prices a province rather than a march when it is given `source_province` (it reads that
    province's own soldiers for the `min_soldiers` / `min_armored_soldiers` demand), and
    `orders` revalidates the plan against the same army before writing a round. Nothing is
    relaxed: the gem, path, research, demand and fatigue gates are the ones already there.

    Bounds, deliberately tight, because this is a defence and not a plan:

    * only a province where NOTHING marches out this turn -- otherwise the province's
      soldier count is not the army that will be standing in it, and the demand floors
      would be read off troops that have left;
    * only a caster who is not moving and is not mindless, matching this lane's own rule;
    * the first qualifying plan per caster (`variants` is already sorted by priority), so
      two plans can never contend for the same script slots;
    * `script_spell` rounds only. The positioning `script_commander` stays this lane's, so
      the caster keeps its rear-rank place.
    """
    ids = sorted(
        {c["instance_id"] for c in casters if c["instance_id"] not in moving
         and not _mindless_type(facts, c.get("type_id"))})
    if not ids or db is None:
        return {}
    from dominions.agent import combat_magic_plans as CMP

    army = [u for u in obs.units if u.get("nation") == obs.nation_id
            and u.get("province") == province]
    try:
        plans = CMP.variants(obs, ids, db, source_province=province)
    except (OSError, ValueError) as exc:
        trace.append(Reason("standing battle script unavailable", {"province": province},
                            str(exc)))
        return {}
    result: dict[int, list] = {}
    for plan in plans:
        if all(cid in result for cid in plan["casters"]):
            continue
        try:
            written = CMP.orders(plan, obs, army, str(db))
        except ValueError as exc:
            trace.append(Reason("standing battle script refused",
                                {"province": province, "objective": plan["objective"]},
                                str(exc)))
            continue
        chosen: dict[int, list] = {}
        for order in written:
            if order.method != "script_spell" or order.commander_iid in result:
                continue
            chosen.setdefault(order.commander_iid, []).append(order)
        result.update(chosen)
    return result


def _mindless_type(facts, type_id):
    from dominions.agent.mindless import mindless

    return mindless((facts or {}).get(type_id, {}))


def squad_id_for(turn: int, sequence: int) -> int:
    """Unique generated IDs for turns 0..65535 and sequences 1..4095.

    The former 32-wide allocation aliased squad 33 with next turn's squad 1.
    Refuse exhaustion rather than joining unrelated squads silently.
    """
    if not 0 <= turn < 65536 or not 1 <= sequence < 4096:
        raise ValueError("squad allocation exceeds turn or per-turn sequence range")
    return SQUAD_ID_BASE + (int(turn) << 12) + int(sequence)


def squad_script(commander, members, book, shape):
    """Apply public squad discipline rules to the actual assigned membership.

    Dominions 6 manual p59: any undisciplined member affects the whole squad;
    Tight Rein permits normal orders/formations. Native checks in
    /tmp/astra-tightrein-native-20260907 corroborate both cases.
    """
    args = {key: getattr(shape, key) for key in ("order", "target", "formation", "x", "y")}
    facts = book.facts
    undisciplined = any(facts.get(u["type_id"], {}).get("undisciplined", 0) for u in members)
    tight_rein = facts.get(commander["type_id"], {}).get("tightrein", 0)
    if undisciplined and not tight_rein:
        args.update(order="none", formation="skirmish")
    return args


def discipline_partition(commander, members, book, *, slots_available):
    """Split only a mixed squad whose commander cannot override discipline."""
    if slots_available < 1 or book.facts.get(commander['type_id'], {}).get('tightrein', 0):
        return None
    regular, unruly = [], []
    for unit in members:
        (unruly if book.facts.get(unit['type_id'], {}).get('undisciplined', 0)
         else regular).append(unit)
    return (regular, unruly) if regular and unruly else None


class TacticianDecider(DeterministicDecider):
    #: Native x is depth (negative = setback); y is lateral.
    LEADER_X = -3
    CASTER_X = -4
    """Battle lane. Needs a playbook file and the gamedata oracle (both dot components)."""

    needs = ("unit.own", "province.owner")
    lane = Lane.BATTLE
    name = "battle.tactician"
    version = 1

    def __init__(self, playbook: str | Path | None = None, gamedata_db: str | Path | None = None,
                 max_squads_per_commander: int = 3, collect_min_troops: int = 4):
        self.playbook_path = Path(playbook) if playbook else PB.PLAYBOOK_DIR / "ulm_ma_v1.toml"
        self.collect_min = int(collect_min_troops)      # LEVER: unled troops in a province that send a leader
        self.gamedata_db = Path(gamedata_db) if gamedata_db else None
        self.max_squads = int(max_squads_per_commander)
        self._book: RoleBook | None = None
        self._pb: PB.Playbook | None = None

    def _load(self, ctx: TurnContext):
        if self._pb is None:
            db = self.gamedata_db or ctx.features.get("gamedata_db")
            if db is None:
                raise PB.PlaybookError(
                    "TacticianDecider needs a gamedata database: pass gamedata_db in the dot's "
                    "harness.toml params, or set ctx.features['gamedata_db']")
            self._book = RoleBook(Path(db))
            self._pb = PB.load(self.playbook_path, self._book)
        return self._book, self._pb

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        book, pb = self._load(ctx)
        db = self.gamedata_db or ctx.features.get("gamedata_db")
        store = ctx.features.get("beliefs")
        own = {p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id}
        # Military may have assembled a province-wide candidate. Shape those
        # proposed squads, not the old donor assignment. Keep the actual
        # observation and ledger unchanged for final execution reconciliation.
        formation_units = [dict(u) for u in obs.units]
        formation_by_id = {u["instance_id"]: u for u in formation_units}
        formation_led = {int(c): list(squads) for c, squads in (ctx.features.get("led_squads") or {}).items()}
        military = ctx.lane_results.get(Lane.MILITARY)
        deployment_plan = (military.proposal.top.features.get("deployment_plan")
                           if military and military.proposal else None)
        if deployment_plan and deployment_plan.get("turn") == obs.turn:
            for order in military.chosen_orders():
                if order.method == "release_troops":
                    for iid in order.args["unit_ids"]:
                        if iid in formation_by_id:
                            formation_by_id[iid]["squad_id"] = None
                    continue
                if order.method != "muster":
                    continue
                sid = order.args["squad_id"]
                for iid in order.args["unit_ids"]:
                    if iid in formation_by_id:
                        formation_by_id[iid]["squad_id"] = sid
                slots = formation_led.setdefault(order.commander_iid, [])
                if sid not in slots:
                    slots.append(sid)
        by_prov: dict[int, list[dict]] = {}
        for u in formation_units:
            if u.get("nation") == obs.nation_id:
                by_prov.setdefault(u["province"], []).append(u)
        orders: list[ProposedOrder] = []
        trace: list[Reason] = [Reason("playbook", {"id": pb.id, "fingerprint": pb.fingerprint(),
                                                   "roles": book.rules_path.name}, f"{len(pb.plays)} plays")]
        squad_seq = 0
        planned = 0
        # who casts: the mages the beliefs know and the holy types -- they stand at the rear
        # and cast; every other leader stays behind his troops (user 2026-09-05)
        casters = {m["instance_id"] for m in (store.read("belief_mage", turn=obs.turn) if store is not None else [])}
        holy = ctx.features.get("holy_types") or set()
        casters |= {u["instance_id"] for u in obs.units if u.get("nation") == obs.nation_id and u.get("type_id") in holy}
        employment_census = []
        ctx.features['troop_employment_census'] = employment_census
        for prov in sorted(by_prov):
            units = by_prov[prov]
            # Include every observed standing troop, even outside the selected attack
            # or without a local commander. Origin (recruit/summon/event) is irrelevant.
            census_target = (deployment_plan['destination'] if deployment_plan
                and deployment_plan.get('turn') == obs.turn and deployment_plan.get('province') == prov
                else self._where_we_fight(prov, own, obs, store)[0])
            census_enemy = F.enemy_at(census_target, obs, store, book, nation_id=obs.nation_id)
            census_plan = pb.plan(census_enemy,
                [u for u in units if not u.get('is_commander') and not u.get('is_mount')], book)
            for reason in census_plan.trace:
                if reason.step == 'troop employment':
                    iid = reason.saw['unit']
                    unit = formation_by_id[iid]
                    employment_census.append({'turn': obs.turn, 'province': prov, **reason.saw,
                        'current_squad': unit.get('squad_id'),
                        'assignment_status': ('already_squadded' if unit.get('squad_id') is not None
                            else 'reserve_or_unavailable' if reason.saw['selected'] in (None, 'reserve')
                            else 'awaiting_compatible_leadership_squad_or_mission')})
            if (deployment_plan and deployment_plan.get("turn") == obs.turn
                    and deployment_plan.get("province") == prov):
                # No legacy allocator may add a troop that the exact proposed
                # deployment excluded for capacity, protection or capability.
                included = set(deployment_plan["priced_unit_ids"])
                units = [u for u in units if u["instance_id"] in included]
            orderable = ctx.features.get("orderable")
            reserved_builders = reserved_fort_builders(ctx)
            cmds = [u for u in units if u.get("is_commander")
                    and (orderable is None or u["instance_id"] in orderable)]
            muster_cmds = [c for c in cmds if c["instance_id"] not in reserved_builders]
            moving = {o.commander_iid for result in ctx.lane_results.values()
                      for o in result.chosen_orders()
                      if o.method == "move" or (o.method == "set_map_order" and o.args.get("order_code") == 32)}
            # THE GARRISON'S OWN BATTLE SCRIPT. Only where the whole province stands: a
            # province that is marching out is not the army that will be standing in it.
            spell_scripts = ({} if any(c["instance_id"] in moving for c in cmds)
                             else standing_spell_scripts(
                                 obs, prov, [c for c in cmds if c["instance_id"] in casters],
                                 moving, db, book.facts, trace))
            led_squads = formation_led
            guard_squads = ctx.features.get("guard_squads") or {}
            protected = {sid for ids in guard_squads.values() for sid in ids}
            releasable = {sid for c in muster_cmds if c["instance_id"] in casters - moving
                          for sid in led_squads.get(c["instance_id"], c.get("squads") or []) if sid not in protected}
            transferable = [u for u in units if not u.get("is_commander") and not u.get("is_mount") and u.get("squad_id") in releasable]
            free = [u for u in units if not u.get("is_commander") and not u.get("is_mount") and u.get("squad_id") is None]
            if any(c["instance_id"] not in casters for c in muster_cmds):
                free += transferable
            # the squads that already stand under a commander here -- the starting army, last
            # turn's musters -- get a formation and a script EVERY turn too (user 2026-09-05: "the
            # initial province does not have its squads in any kind of formation or position ...
            # this should be done per turn ... for all provinces and leaders/squads")
            held: dict[int, list[dict]] = {}
            for u in units:
                if not u.get("is_commander") and not u.get("is_mount") and u.get("squad_id") is not None:
                    held.setdefault(int(u["squad_id"]), []).append(u)
            if not cmds or (not free and not held):
                continue
            if deployment_plan and deployment_plan.get("turn") == obs.turn and deployment_plan.get("province") == prov:
                target, why = deployment_plan["destination"], "current selected province-wide deployment"
            else:
                target, why = self._where_we_fight(prov, own, obs, store)
            enemy = F.enemy_at(target, obs, store, book, nation_id=obs.nation_id)
            trace.append(Reason("expected fight", {"from": prov, "at": target, "why": why}, enemy.as_dict()))
            led_squads = formation_led
            for c in cmds:
                for sid in (led_squads.get(c["instance_id"]) or c.get("squads") or []):
                    members = held.get(int(sid))
                    if not members:
                        continue
                    if sid in guard_squads.get(c["instance_id"], []):
                        trace.append(Reason("bodyguards preserved", {"commander": c["instance_id"], "squad_id": sid},
                                            f"{len(members)} troops retain explicit guard orders"))
                        continue
                    # Re-evaluate the observed separate groups each turn. No memory
                    # of a prior proposal is evidence that its muster succeeded.
                    led_types = {u["type_id"] for owned_sid in led_squads.get(c["instance_id"], [])
                                 if owned_sid not in protected for u in held.get(owned_sid, [])}
                    member_types = {u["type_id"] for u in members}
                    if (c.get("type_id") == 325 and led_types == {67, 982}
                            and member_types in ({67}, {982})):
                        orders.append(ProposedOrder("script_squad", c["instance_id"],
                            {"unit_id": members[0]["instance_id"], "order": "attack",
                             "target": "closest enemy", "formation": "line", "x": 0,
                             "y": -5 if member_types == {67} else 5}))
                        planned += len(members)
                        trace.append(Reason("clockwork separate lines refreshed",
                            {"commander": c["instance_id"], "squad_id": sid, "turn": obs.turn},
                            "current observed same-leader composition; no repeated muster"))
                        continue
                    # Native-tested mixed infantry/Clockwork formation. Preserve the
                    # already assigned commander and typed troop totals; final deployment
                    # review still prices the emitted setup before approving movement.
                    if (c.get("type_id") == 325
                            and {u["type_id"] for u in members} == {67, 982}
                            and len(led_squads.get(c["instance_id"], [])) < min(5, self.max_squads)
                            and squad_seq < 4095):
                        infantry = [u for u in members if u["type_id"] == 67]
                        horrors = [u for u in members if u["type_id"] == 982]
                        squad_seq += 1
                        new_sid = squad_id_for(obs.turn, squad_seq)
                        orders.append(ProposedOrder("muster", c["instance_id"],
                            {"unit_ids": [u["instance_id"] for u in horrors], "squad_id": new_sid}))
                        for group, lateral in ((infantry, -5), (horrors, 5)):
                            orders.append(ProposedOrder("script_squad", c["instance_id"],
                                {"unit_id": group[0]["instance_id"], "order": "attack",
                                 "target": "closest enemy", "formation": "line", "x": 0, "y": lateral}))
                        led_squads.setdefault(c["instance_id"], []).append(new_sid)
                        for unit in horrors:
                            unit["squad_id"] = new_sid
                        planned += len(members)
                        trace.append(Reason("clockwork separate lines",
                            {"commander": c["instance_id"], "original_squad": sid,
                             "infantry": len(infantry), "horrors": len(horrors)},
                            "native-tested formation hypothesis; unchanged leader and army membership"))
                        continue
                    partition = discipline_partition(c, members, book,
                        slots_available=min(5, self.max_squads) - len(led_squads.get(c['instance_id'], [])))
                    if partition and c['instance_id'] not in casters - moving and squad_seq < 4095:
                        members, unruly = partition
                        squad_seq += 1
                        new_sid = squad_id_for(obs.turn, squad_seq)
                        orders.append(ProposedOrder(method='muster', commander_iid=c['instance_id'],
                            args={'unit_ids':[u['instance_id'] for u in unruly], 'squad_id':new_sid}))
                        orders.append(ProposedOrder(method='script_squad', commander_iid=c['instance_id'],
                            args={'unit_id':unruly[0]['instance_id'], 'order':'none', 'target':'none',
                                  'formation':'skirmish', 'x':0, 'y':8}))
                        led_squads.setdefault(c['instance_id'], []).append(new_sid)
                        for unit in unruly:
                            unit['squad_id'] = new_sid
                        planned += len(unruly)
                        trace.append(Reason('discipline split', {'commander':c['instance_id'],
                            'original_squad':sid, 'uncontrolled_troops':len(unruly)},
                            'same leader; regular troops retain their scripted role'))
                    shape = pb.plan(enemy, members, book)
                    if not shape.squads:
                        continue
                    sq = max(shape.squads, key=lambda q: len(q.unit_ids))
                    script = squad_script(c, members, book, sq)
                    orders.append(ProposedOrder(method="script_squad", commander_iid=c["instance_id"],
                                                args={"unit_id": members[0]["instance_id"], **script}))
                    trace.append(Reason("squad shaped", {"squad_id": int(sid), "commander": c["instance_id"], "n": len(members), "play": sq.name},
                                        script))
                    planned += len(members)
            if not free:
                self._script_commanders(cmds, led_squads, set(), casters, orders, trace,
                                        facts=book.facts, spell_scripts=spell_scripts)
                continue
            plan = pb.plan(enemy, free, book)
            trace.extend(plan.trace)
            # LEADERSHIP is a hard cap: a commander leads at most `BaseU.leader` troops, less
            # whatever already marches under him. Ignoring it put 322 troops under a
            # 100-leadership Commander of Ulm and the engine hung on the file (headless game
            # 20, 2026-09-03). Squads are handed to commanders best-leadership first, each
            # taking what it can still lead; what nobody can lead stays in the garrison.
            leadership = ctx.features.get("leadership") or {}
            from dominions.agent.tactics import employment_leadership as typed

            typed_capacity = typed.remaining(muster_cmds, units, led_squads, book.facts, obs.turn,
                ordinary=leadership, effective=ctx.features.get('effective_leadership'))
            capacity = {cid: sum(budget.values()) for cid, budget in typed_capacity.items()}
            moving = {o.commander_iid for result in ctx.lane_results.values()
                      for o in result.chosen_orders()
                      if o.method == "move" or (o.method == "set_map_order" and o.args.get("order_code") == 32)}
            recipients = [c for c in muster_cmds if c["instance_id"] not in casters] or muster_cmds
            ranked = sorted(recipients, key=lambda c: (c["instance_id"] not in moving,
                                                -capacity[c["instance_id"]], c["instance_id"]))
            trace.append(Reason("leadership", {"capacity": {c["instance_id"]: capacity[c["instance_id"]] for c in ranked}},
                                f"{sum(capacity.values())} troops can be led here"))
            unled = 0
            given: set[int] = set()
            for squad in plan.squads:
                remaining = list(squad.unit_ids)
                for c in ranked:
                    slots = led_squads.setdefault(c["instance_id"], list(c.get("squads") or []))
                    while (remaining and capacity[c["instance_id"]] > 0
                           and squad_seq < 4095):
                        eligible = remaining
                        if not book.facts.get(c["type_id"], {}).get("tightrein", 0):
                            regular = [i for i in remaining if not book.facts.get(
                                formation_by_id[i]["type_id"], {}).get("undisciplined", 0)]
                            # Preserve controllable troops first when only one slot remains.
                            eligible = regular or remaining
                        take = typed.fit(eligible, formation_by_id, book.facts,
                                         typed_capacity[c['instance_id']])
                        if not take:
                            break
                        members = [formation_by_id[i] for i in take]
                        script = squad_script(c, members, book, squad)
                        sid = None
                        if len(slots) >= min(5, self.max_squads):
                            for candidate in slots:
                                if candidate in protected:
                                    continue
                                existing = [u for u in units if not u.get("is_commander")
                                            and not u.get("is_mount") and u.get("squad_id") == candidate]
                                if not existing or discipline_partition(c, existing + members, book,
                                                                        slots_available=1):
                                    continue
                                existing_plan = pb.plan(enemy, existing, book)
                                if not existing_plan.squads:
                                    continue
                                existing_shape = max(existing_plan.squads, key=lambda q: len(q.unit_ids))
                                if squad_script(c, existing, book, existing_shape) == script:
                                    sid = candidate
                                    break
                            if sid is None:
                                break
                        else:
                            squad_seq += 1
                            sid = squad_id_for(obs.turn, squad_seq)
                            slots.append(sid)
                        taken = set(take)
                        remaining = [i for i in remaining if i not in taken]
                        capacity[c["instance_id"]] -= len(take)
                        for iid in take:
                            category = typed.kind(formation_by_id[iid], book.facts)
                            typed_capacity[c['instance_id']][category] -= 1
                        given.add(c["instance_id"])
                        for unit in members:
                            unit["squad_id"] = sid
                        orders.append(ProposedOrder(method="muster", commander_iid=c["instance_id"],
                                                    args={"unit_ids": take, "squad_id": sid}))
                        members = [formation_by_id[i] for i in take]
                        script = squad_script(c, members, book, squad)
                        orders.append(ProposedOrder(method="script_squad", commander_iid=c["instance_id"],
                                                    args={"unit_id": take[0], **script}))
                        planned += len(take)
                        trace.append(Reason("squad led", {"squad": squad.name, "commander": c["instance_id"], "n": len(take)},
                                            {"squad_id": sid, "capacity_left": capacity[c["instance_id"]]}))
                unled += len(remaining)
            if unled:
                trace.append(Reason("unled", {"troops": unled},
                                    "no available leadership or compatible squad slot -- they remain unassigned here"))
            from dominions.agent.combat_package_pipeline import ready_commanders
            self._script_commanders(cmds, led_squads, given, casters, orders, trace,
                                    combatants=ready_commanders(obs), facts=book.facts,
                                    spell_scripts=spell_scripts)
        from dominions.agent.expansion_forces import apply_tactics
        for row in apply_tactics(obs, ctx, formation_units, formation_led, orders):
            trace.append(Reason("expansion formation", row, row["basis"]))
        # THE COLLECTOR (user 2026-09-05): walk an idle leader to troops waiting under nobody
        # in a conquered province; the muster above picks them up on arrival.
        from dominions.agent.tactics import collector
        casters = {m["instance_id"] for m in (store.read("belief_mage", turn=obs.turn) if store is not None else [])}
        holy = ctx.features.get("holy_types") or set()
        casters |= {u["instance_id"] for u in obs.units if u.get("nation") == obs.nation_id and u.get("type_id") in holy}
        busy = map_commitments(ctx)
        from dominions.agent.tactics.reinforcement import reinforce
        unavailable = busy
        r_orders, r_trace = reinforce(obs, ctx, busy=unavailable, excluded=casters, store=store)
        orders.extend(r_orders)
        trace.extend(r_trace)
        busy |= {o.commander_iid for o in r_orders}
        c_orders, c_trace, wanted = collector.collect(obs, ctx, min_troops=self.collect_min, casters=casters, busy=busy)
        trace.extend(c_trace)
        orders.extend(c_orders)
        proposed_members = {iid for order in orders if order.method == 'muster'
                            for iid in order.args['unit_ids']}
        for row in employment_census:
            if row['unit'] in proposed_members:
                row['assignment_status'] = 'muster_proposed_not_yet_verified'
        trace.append(Reason('troop employment census', {'turn': obs.turn,
            'troops': len(employment_census),
            'waiting': [r['unit'] for r in employment_census
                        if r['assignment_status'] == 'awaiting_compatible_leadership_squad_or_mission']},
            'all observed standing troops evaluated; collectors and leadership demand remain required'))
        if not orders:
            return self.result(Alternative(plan="no troops to shape", trace=trace),
                               summary=f"no province holds an unsquadded troop under a leader; {wanted} leader(s) wanted")
        return self.result(
            Alternative(orders=orders, plan=f"{pb.id}: {planned} troops into {squad_seq} scripted squad(s)"
                        + (f", {len(c_orders)} leader(s) sent to collect" if c_orders else "")
                        + (f", {len(r_orders)} reserve(s) reinforcing" if r_orders else ""),
                        score=float(planned) + len(c_orders) + len(r_orders),
                        features={"playbook": pb.id, "squads": squad_seq, "troops": planned, "collectors": len(c_orders), "leaders_wanted": wanted, "reinforcements": len(r_orders)},
                        trace=trace),
            Alternative(plan="leave the garrison unshaped", score=0.0,
                        trace=[Reason("alternative", None, "no muster, no battle script")]),
            summary=f"playbook {pb.id}: {squad_seq} squad(s), {planned} troops")

    def _script_commanders(self, cmds, led_squads, given: set[int], casters: set[int], orders, trace, *, combatants=(), facts=None, spell_scripts=None) -> None:
        """THE COMMANDER'S OWN ORDERS, every turn (user 2026-09-05): a caster casts from the
        rear; a leader with squads -- standing or mustered this turn -- stays behind his troops;
        a lone non-caster (a scout) is left alone.

        A MINDLESS chassis is never sent to the caster row, whatever paths it carries
        (`agent/mindless.py`). Golem 471 carries Astral 2, so `belief_mage` lists it and every
        turn of live `v12-round16` it was scripted `{"order": "spells", "y": 4}` -- a 85-HP,
        25-strength construct parked behind the line to cast, which it never did. The paths on
        a mindless construct are a chassis property, not a mage.
        """
        from dominions.agent.mindless import mindless

        facts = facts or {}
        for c in cmds:
            iid = c["instance_id"]
            leads = bool(led_squads.get(iid)) or iid in given
            no_mind = mindless(facts.get(c.get("type_id"), {}))
            if iid in combatants:
                own_order, own_x = "attack", 0
            elif iid in casters and no_mind:
                trace.append(Reason("mindless commander is not a caster",
                                    {"commander": iid, "type_id": c.get("type_id"),
                                     "morale": (facts.get(c.get("type_id")) or {}).get("mor"),
                                     "leads": leads},
                                    "morale 50 is the game's mindless marker (manual p70); it fights or "
                                    "leads, it is never scripted to cast"))
                if not leads:
                    continue
                own_order, own_x = "stay behind troops", self.LEADER_X
            elif iid in casters:
                own_order, own_x = "spells", self.CASTER_X
            elif leads:
                own_order, own_x = "stay behind troops", self.LEADER_X
            else:
                continue
            orders.append(ProposedOrder(method="script_commander", commander_iid=iid,
                                        args={"order": own_order, "target": "closest enemy" if iid in combatants else "none", "x": own_x, "y": 0}))
            trace.append(Reason("commander scripted", {"commander": iid, "caster": iid in casters},
                                {"order": own_order, "x": own_x, "y": 0}))
            for spell_order in (spell_scripts or {}).get(iid, ()):
                if own_order != "spells":
                    break  # a body that is not casting this battle gets no chosen rounds
                orders.append(spell_order)
                trace.append(Reason("battle spell scripted", {"commander": iid, **spell_order.args},
                                    "chosen round for a caster who stands here; the general "
                                    "order stays 'spells' so later rounds revert to the engine"))

    def _where_we_fight(self, province: int, own: set[int], obs: Observation, store) -> tuple[int, str]:
        """The province this stack will most likely fight in: the attack the military lane has
        priced highest out of here, else our own province (we may be attacked in it)."""
        if store is not None:
            rows = [r for r in store.read("belief_attack_option", turn=obs.turn)
                    if r.get("from_province") == province and r.get("p_win") is not None]
            if rows:
                best = max(rows, key=lambda r: r["p_win"])
                return int(best["to_province"]), "the best-priced attack out of this province"
        neighbours = [p for p in obs.provinces if p["province_id"] == province]
        if neighbours:
            hostile = [n for n in (neighbours[0].get("neighbours") or []) if n not in own]
            if hostile:
                return int(hostile[0]), "an unowned neighbour: no priced option, so the nearest fight"
        return province, "no attack priced and no hostile neighbour: we defend here"
