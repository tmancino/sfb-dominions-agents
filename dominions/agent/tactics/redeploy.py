"""March an army that has run out of reachable targets toward one it cannot yet reach.

Plain English. The military lane looks at the attacks it can make FROM WHERE IT STANDS.
Every turn it prices every neighbouring province and, if none of them clears the bar, it
holds. Nothing ever asked the next question: *is there something worth walking to?* So an
army whose own doorstep has nothing behind it stands on that doorstep for the rest of the
game.

Measured, v12-round23 (coordinate `dominions_ulm_ma.199`, four games, read from each game's
`beliefs.sqlite3`):

| game | the idle stack | where it stood | what it could reach | turns holding |
|---|---|---|---|---|
| g000 | 409 bodies | province 1, our capital | ONE foreign neighbour, independent province 10 | 17 (turns 35-51) |
| g001 | 290 bodies | province 69 | independents 63 and 80, both priced at p_win 0.66 | 13 (turns 35-47) |
| g003 | 175 bodies | province 27 | independents 16, 34, 35 | 19 (turns 27-45) |

g000 is the clearest: province 1 touches 2, 7, 84, 86 and 90, all OURS, plus province 10.
Province 10's attack option is refused every single turn with `invalid current prediction`
-- the odds model's own vocabulary is missing our unit type 28 and the defender type
`Slave Warrior`, so it returns a number outside [0, 1] and the option is dropped. Ten more
independent provinces (3, 4, 11, 12, 19, 75, 77, 78, 85 and 87) sit TWO hops away, through
our own ground: one step onto our province 2 puts that 409-strong army next to independent
4, and one step onto our province 90 puts it next to independents 3 and 87. It never took
either step, because nothing in the lane proposes a step.

## When it fires

Only after a hold has proven itself stuck -- measured on the ARMY, not only on the lane.
v12-round24 g002 is why: the lane decided `expanding` on every one of the 18 turns that
150 of our 163 summoned bodies stood in a cul-de-sac at province 76, because a ten-soldier
detachment was fighting nation 52 on the far side of the map. No game in that batch ever
held two turns running, so the lane-wide streak never once reached five and this rule was
never asked. `army_idle_turns` counts the turns THIS army stood on THIS province with its
options priced and no march ordered; province 76's count at turn 60 is 16.

The threshold is read off the same four games. Every holding run that ended in an attack
of its own accord was 1 to 4 turns long (g000: 1, 2, 2, 2, 1, 1, 1; g001: 1, 3, 2, 2, 4;
g002: 1; g003: 1, 1). The runs that never ended were 17, 13 and 19. So a pause of four
turns is ordinary and a fifth is not: `IDLE_TURNS = 5`.

## What it will not do

* **It does not touch the attack gates.** This is a MOVE. `ratio >= 0.84`, `p >= 0.8` and
  `ev >= 0` price attacks and are not consulted, relaxed or re-derived here. The army walks;
  next turn the ordinary attack path prices what it can now reach, under the same bar.
* **It never marches into a neutral.** The route is walked over provinces WE own, and it
  stops on the owned province next door to the target. The step into the target itself is
  an attack and belongs to the attack lane. The target set is independents (owner 0) and
  nations we are already at war with (`at_war_with`) -- the PR #1523 rule, unchanged.
* **It does not claim the target.** The score is the target province's own believed value,
  discounted for the march, and it says so: no combat odds are asserted, no capture is
  predicted. It only has to beat holding, which is what it is offered against.
* **It does not invent a route.** Hops come from `agent/beliefs/map_graph.py` (PR #1527),
  which builds the graph out of the `.trn` province records already in the store, and the
  first step is checked by `agent/movement.refusal` exactly as concentration checks its own.
"""

import json
from collections import deque
from dataclasses import replace

from dominions.agent import value as V
from dominions.agent.beliefs import map_graph as MG
from dominions.agent.force_members import with_ridden_mounts
from dominions.agent.movement import refusal
from dominions.agent.types import Alternative, ProposedOrder, Reason

#: Consecutive `holding` turns before an idle army is treated as stuck rather than waiting.
#: Read off v12-round23: every self-resolving hold ran 1-4 turns; the stuck ones ran 13-19.
IDLE_TURNS = 5


def idle_turns(store, turn: int, limit: int = 64) -> int:
    """How many turns running the military lane has decided `holding`, ending at `turn - 1`."""
    count = 0
    for t in range(turn - 1, max(turn - 1 - limit, 0), -1):
        row = next((r for r in store.read("decision", turn=t) if r.get("lane") == "military"), None)
        if row is None or row.get("stance") != "holding":
            break
        count += 1
    return count


def army_idle_turns(store, turn: int, province: int, commanders=(), limit: int = 64) -> int:
    """How many turns running THIS army has stood at `province` without marching, ending at
    `turn - 1`.

    The lane-wide streak above asks whether the LANE held. A lane fighting a war on one
    border is `expanding` every turn while a second army rots on another, and that army is
    invisible to `idle_turns`. This asks the same question of one army. A turn counts when

    * the province appeared as a `from_province` in `belief_attack_option`, so an army stood
      there and its options were priced;
    * that stack shares at least one commander with the army standing there now, so the
      streak belongs to THIS army and is not inherited from whoever held the ground before;
    * and the military lane issued no `move` or `sneak` to any commander in that stack, so
      the army did not march.

    Anything else ends the streak rather than being read as idle -- the same fail-closed
    rule `idle_turns` uses for a missing decision row.
    """
    army = set(commanders)
    count = 0
    for t in range(turn - 1, max(turn - 1 - limit, 0), -1):
        stack: set[int] = set()
        for option in store.read("belief_attack_option", turn=t):
            if option.get("from_province") != province:
                continue
            cmds = option.get("stack_cmds")
            stack.update(json.loads(cmds) if isinstance(cmds, str) else (cmds or ()))
        if not stack or (army and not stack & army):
            break
        marched = {r.get("commander") for r in store.read("order_audit", turn=t)
                   if r.get("lane") == "military" and r.get("method") in ("move", "sneak")}
        if stack & marched:
            break
        count += 1
    return count


def _targets(graph, store, ctx, obs, own):
    """Provinces worth walking toward: believed independent, or held by a nation at war."""
    from dominions.agent.lanes.military import at_war_with

    out = set()
    for pid, node in graph.nodes.items():
        owner = node.owner_est
        if pid in own or owner is None or owner in (4, obs.nation_id):
            continue
        if owner == 0 or at_war_with(store, ctx, owner, obs.nation_id):
            out.add(pid)
    return out


def crossings(forces, provinces, traits, source):
    """`can(frm, to)`: is the border from `frm` into `to` one THIS army can actually cross?

    A NEIGHBOUR IS NOT A DOOR. `agent/movement.refusal` already refuses a river the force
    cannot swim, a mountain pass it cannot survive and an impassable border, and the attack
    lane consults it on every option -- but the walk below did not, so a target reached only
    across such a border counted as "touched" and, worse, counted as ALREADY ADJACENT and was
    struck out of the destination set. The army could then neither attack across the border
    nor walk around it.

    MEASURED, v12-round42/g000 (`dominions_ulm_ma.199`, nation 60, commit 23ccb0ec): the map
    gives throne province 65 river borders to 65-67, 65-68, 65-73 and 65-78
    (`#neighbourspec ... 2`) and plain ones to 59-65 and 64-65. Our army stood in 78 and 67,
    both river-bordered on 65, and 600 attack options were dropped over 28 turns for
    `river crossing unproven` -- 194 of them 78->65 and 165 of them 67->65. The strategy lane
    named "throne 65" its objective on every one of those turns, we owned 64 the whole time
    (turns 100, 120 and 140 all read 57, 59, 64, 67, 77, 78, 82, 85, 86), and 78 -> 67 -> 64
    is passable end to end. No attack was ordered between turn 80 and turn 143; our candles
    fell 164 -> 7. v12-round39/g000 is the same trap one round earlier: 866 drops on 68->65.

    Fail-open on an UNREPORTED neighbour: with no province record there is no refusal to
    prove, so it stays a door and today's behaviour is unchanged. The first step is still
    checked against the same `refusal` before any order is emitted.
    """
    army = forces[source]

    def can(frm, to):
        if frm not in provinces or to not in provinces:
            return True
        return refusal(army, provinces[frm], provinces[to], traits) is None

    return can


def _route(graph, start, own, targets, crossable=None):
    """`(hops, first_step, target)` to the nearest owned province that TOUCHES a target.

    A breadth-first walk over our OWN ground only, so the march never enters anybody's
    territory. Ties break on the lower province id, so two runs cannot disagree. "Touches"
    means a border this army could cross (`crossings`), not merely a shared edge.
    """
    if start not in graph.nodes:
        return None
    crossable = crossable or (lambda frm, to: True)
    previous = {start: None}
    queue = deque([(start, 0)])
    while queue:
        pid, depth = queue.popleft()
        touching = sorted(t for t in graph.nodes[pid].neighbours
                          if t in targets and crossable(pid, t))
        if touching and pid != start:
            step = pid
            while previous[step] is not None and previous[previous[step]] is not None:
                step = previous[step]
            return depth, step, touching[0]
        # The WALK is left alone: `propose` already checks the first step against the same
        # `refusal` before it emits an order, and that check is this module's only gate on a
        # step. Narrowing the walk as well would make it dead. What was missing is the LAST
        # border -- the one into the target -- which nothing checked at all.
        for nb in sorted(graph.nodes[pid].neighbours):
            if nb in previous or nb not in own or nb not in graph.nodes:
                continue
            previous[nb] = pid
            queue.append((nb, depth + 1))
    return None


def propose(obs, ctx, policy):
    """One owned-land step for the largest stuck army, or None. Never proposes an attack."""
    store = ctx.features.get("beliefs")
    if store is None:
        return None
    held = idle_turns(store, obs.turn)
    diagnostic = {"turn": obs.turn, "status": "rejected", "reason": None,
                  "idle_turns": held, "idle_turns_required": IDLE_TURNS}
    ctx.features["redeploy_diagnostic"] = diagnostic

    def reject(reason):
        diagnostic["reason"] = reason
        return None

    provinces = {p["province_id"]: p for p in obs.provinces}
    own = {p for p, r in provinces.items() if r.get("owner") == obs.nation_id}
    threatened = set(ctx.features.get("threats") or [])
    from dominions.agent.deployment_planning import committed_commanders

    busy = committed_commanders(ctx, None)
    led = ctx.features.get("led_squads") or {}
    orderable = ctx.features.get("orderable")
    units = [u for u in obs.units if u.get("nation") == obs.nation_id]
    groups = {}
    for u in units:
        iid = u["instance_id"]
        if (u.get("is_commander") and iid not in busy and iid in led
                and (orderable is None or iid in orderable)
                and u.get("province") in own and u.get("province") not in threatened):
            groups.setdefault(u["province"], []).append(u)
    if not groups:
        return reject("no free led commander standing on owned ground")

    def army(p):
        squads = {s for c in groups[p] for s in led[c["instance_id"]]}
        return with_ridden_mounts(
            groups[p] + [u for u in units if u["province"] == p and not u.get("is_commander")
                         and u.get("squad_id") in squads], units)

    forces = {p: army(p) for p in groups}
    sized = sorted(((sum(not u.get("is_commander") and not u.get("is_mount") for u in f), -p, p)
                    for p, f in forces.items()), reverse=True)
    soldiers, _, source = sized[0]
    diagnostic.update(province=source, soldiers=soldiers)
    if soldiers < policy.min_troops:
        return reject(f"largest idle force is {soldiers} soldiers, below min_troops {policy.min_troops}")
    # THE ARMY, NOT THE LANE (v12-round24 g002). The lane decided `expanding` on all 18 of
    # the turns 276 bodies stood at province 76 -- it was attacking nation 52 across the map
    # with a ten-soldier detachment -- so the lane-wide streak never reached 5 and this army
    # was never even asked. The streak that matters is the one this army stood through.
    standing = army_idle_turns(store, obs.turn, source,
                               [c["instance_id"] for c in groups[source]])
    diagnostic.update(army_idle_turns=standing)
    held = max(held, standing)
    diagnostic["idle_turns"] = held
    if held < IDLE_TURNS:
        return reject("military lane has not held long enough to be stuck")
    graph = MG.graph(store, obs.turn)
    targets = _targets(graph, store, ctx, obs, own)
    if not targets:
        return reject("no believed independent or at-war province anywhere on the graph")
    traits = ctx.features.get("movement_traits") or {}
    crossable = crossings(forces, provinces, traits, source)
    # Everything already next door was priced this turn and did not clear the bar. Walking
    # toward it would be walking on the spot, so those targets are not destinations here.
    # NEXT DOOR MEANS THROUGH A DOOR: a neighbour this army cannot cross was never priced
    # for it and is not "in range" -- counting it there is what pinned the army in
    # v12-round42/g000 (see `crossings`).
    in_range = {nb for nb in (graph.nodes[source].neighbours if source in graph.nodes else ())
                if crossable(source, nb)}
    # A PRICED OPTION IS NOT A REACHED ONE. `belief_attack_option` prices the border from the
    # odds model's side and knows nothing about who can cross it: v12-round42/g000 carried
    # 78->65 and 67->65 on every turn from 110 to 143 while the deployment step refused both
    # for the river. Those rows are what kept throne 65 "already adjacent" for 28 turns.
    in_range.update(o["to_province"] for o in store.read("belief_attack_option", turn=obs.turn)
                    if o.get("from_province") == source and crossable(source, o["to_province"]))
    reachable = targets - in_range
    diagnostic["in_range_targets"] = sorted(targets & in_range)
    if not reachable:
        return reject("every believed target is already adjacent and was priced this turn")
    # ARMIES MUST NOT BE ONE-SHOT. An army that takes a throne and runs out of neighbours used
    # to walk to the NEAREST foreign province, ties broken on the lower province id -- entirely
    # blind to the thrones we still need. So a force that had just won one throne wandered at
    # whatever the map happened to put next to it instead of joining the next target in the
    # winning sequence. Try the sequenced thrones first, nearest of THOSE; only when none of
    # them is reachable over our own ground does it fall back to the nearest target of any kind.
    from dominions.agent.throne_sequence import priority_targets
    priority = [p for p in priority_targets(ctx.features.get("throne_sequence")) if p in reachable]
    route = _route(graph, source, own, set(priority), crossable) if priority else None
    chained = route is not None
    if route is None:
        route = _route(graph, source, own, reachable, crossable)
    if route is None:
        return reject("no route over owned ground reaches a new target")
    hops, step, target = route
    diagnostic["throne_sequence_targets"] = priority
    diagnostic["chained_to_throne_sequence"] = chained
    diagnostic.update(hops=hops, first_step=step, target=target)
    if step not in provinces or target not in graph.nodes:
        return reject("first step is not a currently reported province")
    blocked = refusal(forces[source], provinces[source], provinces[step],
                      ctx.features.get("movement_traits") or {})
    if blocked:
        return reject(f"movement: {blocked}")
    value = V.province_value(store, obs.turn, target)
    tag = V.value(ctx, value, "force",
                  f"redeploy {source}->{step} toward {target}: that province's own believed "
                  f"value discounted over {hops} marching turn(s). Positional only -- no combat "
                  f"odds are claimed and no capture is predicted", turns=hops, changes={})
    commanders = sorted(c["instance_id"] for c in groups[source])
    share = replace(tag, value=tag.value / len(commanders), raw=tag.raw / len(commanders))
    diagnostic.update(status="proposed", score=tag.value)
    return Alternative(
        orders=[ProposedOrder("move", iid, {"destination": step}, valuation=share)
                for iid in commanders],
        plan=f"redeploy {source}->{step} toward {target}",
        score=tag.value,
        features={"mission": "redeploy", "source": source, "first_step": step,
                  "target": target, "target_owner": graph.nodes[target].owner_est,
                  "hops": hops, "idle_turns": held, "soldiers": soldiers,
                  "priced_commanders": commanders},
        trace=[Reason("redeploy",
                      {"commanders": commanders, "soldiers": soldiers, "idle_turns": held,
                       "in_range_targets": diagnostic["in_range_targets"]},
                      f"{held} turns holding with nothing reachable worth attacking; one step "
                      f"over our own ground toward {target}, {hops} hop(s) away. Attack gates "
                      f"untouched -- the attack path reprices next turn")])
