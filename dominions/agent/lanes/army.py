"""Battle lane, v1: MUSTER. Pull this turn's unsquadded garrison troops into squads under
the commanders that can lead them, so the military lane's marches carry the army.

Plain English. A recruit arrives in the garrison, under nobody. Left there it never
marches and never fights (user ruling 2026-09-03: unassigned recruits stay in the
garrison and take no orders). The Army Setup screen's "pull a unit under a commander"
gesture is `DominionsEnv.muster`, engine-proven for many units in one squad
(`formats/army_orders.assign_units_to_new_squad`). This decider proposes that gesture
every turn, per own province:

  * commanders in the province, best leadership first (`BaseU.leader`, via the
    Coordinator's `leadership` feature -- public rules knowledge);
  * each takes up to its leadership in unsquadded troops as ONE new squad; the best
    leader is assumed to already lead the province's existing squads, so its share is
    reduced by those troops (a fresh capital's starting commander does lead both);
  * a commander type with no known leadership leads nothing (a Spy is 0 in the oracle);
  * whatever no commander can lead STAYS in the garrison -- a stated hold, not a gap.

What it does not do yet: split by leadership kind (undead/magic), merge into an
existing squad (unproven against the engine), or place squads for battle.
"""
from __future__ import annotations

from dominions.agent.decider import DeterministicDecider
from dominions.agent.perception import Observation
from dominions.agent.types import Alternative, Lane, LaneResult, ProposedOrder, TurnContext


class MusterDecider(DeterministicDecider):
    needs = ("unit.own",)
    lane = Lane.BATTLE
    name = "battle.muster"
    version = 1

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        leadership: dict[int, int] = ctx.features.get("leadership") or {}
        by_prov: dict[int, list[dict]] = {}
        for u in obs.units:
            if u.get("nation") == obs.nation_id:
                by_prov.setdefault(u["province"], []).append(u)
        orders: list[ProposedOrder] = []
        left_over = 0
        for prov, units in sorted(by_prov.items()):
            orderable = ctx.features.get("orderable")
            cmds = [u for u in units if u.get("is_commander")
                    and (orderable is None or u["instance_id"] in orderable)]
            free = [u for u in units if not u.get("is_commander") and u.get("squad_id") is None]
            if not cmds or not free:
                continue
            squadded = sum(1 for u in units if not u.get("is_commander") and u.get("squad_id") is not None)
            ranked = sorted(cmds, key=lambda c: -leadership.get(c.get("type_id"), 0))
            for i, c in enumerate(ranked):
                cap = leadership.get(c.get("type_id"), 0) - (squadded if i == 0 else 0)
                take = free[:max(0, cap)]
                if not take:
                    continue
                orders.append(ProposedOrder(method="muster", commander_iid=c["instance_id"],
                                            args={"unit_ids": [u["instance_id"] for u in take]}))
                free = free[len(take):]
            left_over += len(free)
        if not orders:
            return self.result(Alternative(plan="nothing to muster"),
                               summary=f"no unsquadded troops with a leader present; {left_over} stay in garrison")
        n = sum(len(o.args["unit_ids"]) for o in orders)
        return self.result(
            Alternative(orders=orders, plan=f"muster {n} troops into {len(orders)} new squad(s)", score=float(n),
                        features={"mustered": n, "garrison_left": left_over}),
            Alternative(plan="leave the garrison as it is", score=0.0),
            summary=f"muster {n} troops under {len(orders)} commander(s); {left_over} stay in garrison")
