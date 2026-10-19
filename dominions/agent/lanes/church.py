#!/usr/bin/env python3
"""The church lane: priests, temples and preaching. Dominion is a resource, and it can kill you.

WHY THIS LANE EXISTS
    Measured 2026-09-04 on eight training games: four ended with dominion 0, army 0, three
    units left and no battle anywhere -- a neighbour's faith pushed ours to zero and the engine
    extinguished the nation. No lane had ever recruited a priest, built a temple or preached.
    The rules are plain: *dominion spreads largely through temples; a priest can travel to any
    province you control and spend 600 gold to build one* [game p.28, yt:qjcb3G0HN9U p.109];
    preaching raises the candles in a province up to the priest's holy level, and a temple
    there counts him half a level higher [yt:0xyjXHuZa1c p.6].

WHAT IT DOES, IN ORDER
    1. ANALYSE the dominion board (`analyse`): priests needed from unknown/falling dominion,
       rival candles and untempled provinces. Then SIGNAL: claim the gold and publish the
       demand on `ctx.features["demand"]`; the economy lane does the recruiting (user direction
       2026-09-04: the church sends a recruit demand signal, it does not buy soldiers). For
       Middle-Age Ulm the cheapest priest is the Black Acolyte, holy 1, TEN gold.
    2. A priest standing in a province we own that has no temple of ours -> claim 600 gold and,
       if granted, build one. The capital always has a temple; perception cannot yet see temples
       elsewhere, so the lane remembers the ones IT built (`ctx.memory[Lane.CHURCH]`).
    3. A priest with nothing to build walks to a CONTESTED owned province when one is within
       reach (`_contested_frontier`), and PREACHES, strategic-map order 6, where he stands when
       none is -- the unchanged fallback.

WHAT IT DOES NOT DO YET
    Move priests with the army, make a prophet, or judge WHERE a temple pays most. Each is a
    real decision the strategy graph should own; none is invented here. Nor does it judge how
    hard the faith is pressed in ONE province: `agent/beliefs/dominion.py` says in its own first
    line that *per-province pressure remains undecoded*, so "contested" here is adjacency to a
    stronger-dominion rival, never a local candle count.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from dominions.agent import allocator as _alloc
from dominions.agent.decider import DeterministicDecider
from dominions.agent.types import (
    Alternative,
    Lane,
    LaneResult,
    Observation,
    ProposedOrder,
    Reason,
    TurnContext,
)

TEMPLE_GOLD = 600  # [game p.28]; Man and Marverni pay half, late-age Gath double -- not modelled
#: The scoring contract's candle counts (agent/value.py prices a candle): a temple raises about
#: three over the turns it stands, a prophet preaches at holy 3 for the game, a preach is a
#: temporary tick worth a fraction of a standing candle. DECLARED, not learned.
TEMPLE_CANDLES = 3.0
PROPHET_CANDLES = 6.0
PREACH_FACTOR = 0.3
PREACH = 6  # strategic-map order code (`decode_2h.MOVE_ORDERS[6] == "preach"`)
PROPHET = 10  # `decode_2h.MOVE_ORDERS[10] == "become prophet"`

#: The collapse alarm threshold, re-exported from the tracker that WRITES
#: `belief_dominion_projection` so the lane and `arena/campaign_autopsy.py` read one
#: number. See `agent/beliefs/dominion.py` for the three games it was measured on.
from dominions.agent.beliefs.dominion import DOMINION_DEATH_HORIZON  # noqa: E402

#: The SECOND, EARLIER fire condition for the same response: the strongest rival's candle total
#: divided by ours, and how many turns running it must hold.
#:
#: WHY A SECOND CONDITION. `DOMINION_DEATH_HORIZON` reads our OWN candle trend, so it can only
#: speak once our candles are already falling fast -- it is the symptom, not the cause. Dominion
#: is a race: a neighbour's faith pushes into our provinces at 50% + 5% per point of his maximum
#: against 5% per point of ours [game p.83], so a rival whose candle total is running away from
#: ours is the cause, and it is visible far earlier.
#:
#: MEASURED across all 27 recorded `dominions_ulm_ma.191` V12 games (v12-round1..round9), of
#: which 14 ended with our candles at or below 20 (dominion death) and 9 ended above 100:
#:
#:     ratio   deaths caught   mean turns earlier than the candle alarm   false fires (9 healthy)
#:     1.50        14/14                 50.7                                      3
#:     1.75        14/14                 43.4                                      2
#:     2.00        14/14                 36.7                                      1
#:     2.25        14/14                 27.7                                      0
#:     2.50        14/14                 24.6                                      0
#:     3.00        14/14                 13.9                                      0
#:
#: 2.25 is the LOWEST ratio that never fires in a game we went on to win the dominion race, and
#: among the ratios with no false fire it buys the most warning. Three turns running is the same
#: shape as the other alarms in this lane: one turn of a rival's conquest spike is not a trend.
#: In the three games that died tonight it fires at turn 66 / 61 / 96 against the candle alarm's
#: 106 / 81 / 112 -- 40, 20 and 16 turns of extra warning. It is an OR, not a replacement: in
#: two of the fourteen deaths (v12-round2/g002, v12-round7/g002) the candle alarm spoke first.
#:
#: This is a declared alarm threshold measured on one board and one nation, NOT a survival model.
RIVAL_DOMINION_RATIO = 2.25
RIVAL_DOMINION_TURNS = 3

#: How far an idle priest may walk to reach a CONTESTED province instead of preaching where he
#: stands. A priest crosses one border a turn, and the preaching benefit this lane prices runs
#: over `recruitment_preaching_turns` (8 by default), so a walk longer than this spends more of
#: the window travelling than preaching. The route is recomputed from scratch every turn, so an
#: over-long journey is also an over-long bet on a board that keeps changing. DECLARED bound,
#: not a measured optimum.
CONTESTED_PREACH_MAX_STEPS = 3


def rival_dominion_alarm(store, *, turn: int, nation: int,
                         ratio: float = RIVAL_DOMINION_RATIO,
                         turns: int = RIVAL_DOMINION_TURNS) -> float | None:
    """The smallest rival:our candle ratio over the last `turns` turns, when every one of them
    was at or above `ratio`; None otherwise.

    A turn whose `belief_dominion` cannot be read -- no row for us, no rival row, or our own
    count at zero -- returns None rather than a guess. That is the conservative direction here:
    the alarm reorders spending, so an unreadable history withholds the override and leaves the
    existing projection alarm to speak for itself.
    """
    if store is None or turns <= 0:
        return None
    worst = None
    for t in range(turn - turns + 1, turn + 1):
        rows = store.read("belief_dominion", turn=t)
        ours = next((r for r in rows if r.get("nation") == nation), None)
        rivals = [
            r["candles_total"]
            for r in rows
            if r.get("nation") != nation and r.get("candles_total") is not None
        ]
        if ours is None or not ours.get("candles_total") or not rivals:
            return None
        seen = max(rivals) / float(ours["candles_total"])
        if seen < ratio:
            return None
        worst = seen if worst is None else min(worst, seen)
    return worst


def prioritize_fort_temples(weights, fort_temple_provinces, *, capital_weight=10.0):
    """Guarantee every fort with an observed missing temple outranks ordinary targets.

    configs/dominion_priorities.yaml's fort_bonus (0.5, vs. owned's 5.0) is a
    weak dominion-SPREAD nudge, not a guarantee -- it is only a tie-breaker
    behind travel distance in the priest-routing search, so a closer non-fort
    province usually still wins it. A fort with a currently OBSERVED missing
    temple (fort_infrastructure.py's own dedicated check, previously computed
    but never consumed by any caller) gets an explicit override here instead:
    every such province outranks every ordinary target, the same way the
    capital already does. Returns a new dict; the input is not mutated.
    """
    weights = dict(weights)
    if not fort_temple_provinces:
        return weights
    top_priority = float(capital_weight) + 1.0
    for pid in fort_temple_provinces:
        weights[pid] = max(weights.get(pid, 0.0), top_priority)
    return weights


def save_for_temple(ctx, *, turn: int, sites, collapsing: bool) -> dict | None:
    """Hold the purse back across turns for ONE temple while dominion is projected to zero.

    `agent/gold_investment.reserve` has always accepted a named future purchase on the
    trajectory (`gold_purchase_plan`) and NOTHING in the product ever wrote one -- the exact
    mirror of the `belief_dominion_projection` defect PR #1445 fixed from the other side: a
    reader with no writer is half a rule.

    WHY THIS IS THE MISSING HALF. Raising a temple claim's tier cannot buy a temple out of an
    empty purse. On `dominions_ulm_ma.191` board g000 (`v12-round9`) the treasury at turn
    start over the 17 alarm turns was 218, 206, 193, 0, 0, 31, 106, 153, 189, 40, 318, 0, 0,
    0, 0, 0, 64 -- never once the 600 a temple costs, against a gross income above 1200 every
    one of those turns. The gold existed; it was committed and gone before infrastructure was
    reached. This asks for it to stand still for a turn or two instead.

    Writes nothing and returns None unless ALL of: the collapse projection is live, a priest
    is standing at an observed untempled province we own (so the money has somewhere to go
    the moment it arrives), and the purse cannot reach `TEMPLE_GOLD` this turn anyway -- when
    it can, the reserve is dropped so the claim itself can be served. The plan is re-decided
    every turn; it is never left standing on its own.
    """
    trajectory = ctx.features.get("trajectory")
    if not isinstance(trajectory, dict) or trajectory.get("turn") != turn:
        return None  # no committed route this turn: `reserve` would ignore the plan anyway
    trajectory.pop("gold_purchase_plan", None)
    if not collapsing or not sites:
        return None
    from dominions.agent import allocator as _alloc

    gold = _alloc.purse_from(ctx.features.get("beliefs"), turn).get(_alloc.GOLD)
    if gold is None or float(gold) >= TEMPLE_GOLD:
        return None  # unknown purse is never guessed at; a sufficient one is spent, not saved
    plan = {
        "purchase": f"temple at province {min(sites)} (dominion collapse projected)",
        "amount": float(TEMPLE_GOLD),
        "purchase_turn": turn + 1,
        "gold_now": float(gold),
    }
    trajectory["gold_purchase_plan"] = plan
    return plan


class ChurchDecider(DeterministicDecider):
    lane = Lane.CHURCH
    name = "church_v1"
    version = 1
    needs = ("unit.own", "province.owner")

    def __init__(
        self,
        gamedata_db: Path | None = None,
        recruitment_preaching_turns: int = 8,
        dominion_weights_path: Path | None = None,
    ):
        from dominions.agent.beliefs.dominion_targets import load_weights

        self.dominion_weights = (
            load_weights(dominion_weights_path) if dominion_weights_path else load_weights()
        )
        self.recruitment_preaching_turns = max(0, int(recruitment_preaching_turns))
        self.gamedata_db = Path(gamedata_db) if gamedata_db else None
        self._holy: dict[int, int] | None = None  # unit type -> holy level
        self._cost: dict[int, int] = {}

    # -- gamedata -------------------------------------------------------------------------
    def holy_levels(self) -> dict[int, int]:
        if self._holy is None:
            self._holy = {}
            if self.gamedata_db and self.gamedata_db.exists():
                con = sqlite3.connect(self.gamedata_db)
                from dominions.agent.tactics.pricing import gold_costs

                prices = gold_costs(self.gamedata_db)
                for tid, h in con.execute("SELECT id, H FROM BaseU WHERE H != '' AND H != '0'"):
                    try:
                        self._holy[int(tid)] = int(h)
                        self._cost[int(tid)] = prices.get(int(tid), 0)
                    except ValueError:
                        continue
                con.close()
        return self._holy

    def effective_holy(self, unit: dict) -> int:
        """Return this commander's current Holy level when native detail proves it.

        ``BaseU.H`` is a type capability, while the resolved commander detail can
        carry an instance-level H (for example, a prophet).  Only consume that
        value when perception marked the current detail as known; otherwise retain
        the static type fallback and never let one same-type prophet affect others.
        """
        fallback = self.holy_levels().get(int(unit.get("type_id", -1)), 0)
        inventory = unit.get("combat_inventory")
        if not isinstance(inventory, dict) or inventory.get("known") is not True:
            return fallback
        paths = inventory.get("stored_magic_paths")
        if not isinstance(paths, dict) or "H" not in paths:
            return fallback
        try:
            level = int(paths["H"])
        except (TypeError, ValueError):
            return fallback
        return level if level >= 0 else fallback

    def cheapest_priest(self, recruitable: list[tuple[int, int]]) -> tuple[int, int] | None:
        """(unit_id, gold) of the cheapest holy unit in this turn's recruit list, else None."""
        holy = self.holy_levels()
        options = [(cost, uid) for uid, cost in recruitable if uid in holy]
        return (options[0][1], options[0][0]) if (options := sorted(options)) else None

    # -- what we have -----------------------------------------------------------------------
    def priests(self, obs: Observation) -> list[dict]:
        return [
            u
            for u in obs.units
            if u.get("nation") == obs.nation_id
            and u.get("is_commander")
            and (u.get("current_hp") is None or u["current_hp"] > 0)
            and self.effective_holy(u) > 0
        ]

    # -- the analysis: how many priests does the faith need? ------------------------------------
    def analyse(self, obs: Observation, ctx: TurnContext) -> dict:
        """Priests needed, and why -- from the dominion board, not from a fixed number.

        One priest is the floor: without one there is no temple and no preaching. Dominion
        UNKNOWN (no belief row -- score graphs off, or the sensor not yet decoded) is treated as
        at risk, because the four games that died of dominion all read "unknown" the whole way.
        A falling trend, a neighbour with more candles than us, a dominion-death projection
        inside DOMINION_DEATH_HORIZON turns, and owned provinces without a temple of ours all
        increase demand. This is a declared coverage heuristic; recruitment still competes for
        current gold and commander production.
        """
        store = ctx.features.get("beliefs")
        have = len(self.priests(obs))
        need, why = 1, []
        if have == 0:
            why.append("no priest: no temple and no preaching possible")
        rows = store.read("belief_dominion", turn=obs.turn) if store is not None else []
        ours = next((r for r in rows if r["nation"] == obs.nation_id), None)
        if ours is None:
            why.append("dominion UNKNOWN: treated as at risk")
            need += 1
        else:
            if (ours.get("trend") or 0) < 0:
                why.append(f"our candles falling ({ours['trend']:+.0f} over the window)")
                need += 1
            rivals = [
                r
                for r in rows
                if r["nation"] != obs.nation_id and r["candles_total"] > ours["candles_total"]
            ]
            if rivals:
                why.append(
                    f"{len(rivals)} nation(s) hold more candles than us (max {max(r['candles_total'] for r in rivals)})"
                )
                need += 1
        # The collapse alarm. `belief_dominion_projection` was WRITTEN BY NOBODY'S READER until
        # now: the tracker computed turns-to-zero every turn of every game and no lane, decider
        # or briefing consumed it, so two training games (v12-round8/g000, v12-round7/g001) ran
        # 20 and 15 turns of "dominion reaches zero" with the church lane's demand unchanged.
        # A hold-only rule is half a rule; this is its FIRE path.
        turns_to_zero = None
        if store is not None:
            projection = next(
                (
                    r
                    for r in store.read("belief_dominion_projection", turn=obs.turn)
                    if r["nation"] == obs.nation_id
                ),
                None,
            )
            if projection is not None:
                turns_to_zero = projection.get("linear_turns_to_zero")
        projected = turns_to_zero is not None and turns_to_zero <= DOMINION_DEATH_HORIZON
        if projected:
            why.append(
                f"dominion collapse projected: zero candles in {turns_to_zero:.0f} turn(s) "
                f"at the current trend (threshold {DOMINION_DEATH_HORIZON:.0f}; "
                "linear extrapolation, not a survival probability)"
            )
        # The EARLIER half of the same alarm: our own falling candles are the symptom, a rival's
        # runaway candle total is the cause, and it is readable long before the trend turns.
        # See RIVAL_DOMINION_RATIO for the measurement over all 27 recorded V12 games.
        rival_ratio = rival_dominion_alarm(store, turn=obs.turn, nation=obs.nation_id)
        if rival_ratio is not None:
            why.append(
                f"dominion race lost: a rival has held at least "
                f"{RIVAL_DOMINION_RATIO:.2f}x our candles for {RIVAL_DOMINION_TURNS} turns "
                f"running (worst {rival_ratio:.2f}x); every recorded game that reached this "
                "ratio ended with our dominion at zero"
            )
        dominion_collapsing = projected or rival_ratio is not None
        if dominion_collapsing:
            need += 1  # one alarm, whichever half spoke: the response is the same temple
        own = {p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id}
        if ours is not None and (ours.get("trend") or 0) < 0:
            covered = {p.get("province") for p in self.priests(obs)}
            uncovered = own - covered
            if uncovered:
                # A bounded capacity target, not an estimate of candles gained.
                # Existing surplus priests need relocation rather than endlessly
                # increasing recruitment while they remain in the same province.
                need = max(need, len(own))
                why.append(f"falling dominion: {len(uncovered)} owned province(s) "
                           "without a local priest; target one priest per owned province")
        capital = (obs.nation_state or {}).get("capital_id")
        untempled = len(self._temple_absence(obs, ctx))
        if untempled > 0:
            why.append(f"{untempled} owned province(s) without a temple of ours")
            need += (untempled + 2) // 3
        capital = (obs.nation_state or {}).get("capital_id")
        capital_missing = capital in own and not any(
            p.get("province") == capital for p in self.priests(obs)
        )
        return {
            "priests_have": have,
            "priests_needed": max(0, need - have),
            "capital_preacher_missing": capital_missing,
            "dominion_turns_to_zero": turns_to_zero,
            "dominion_collapsing": dominion_collapsing,
            "dominion_rival_ratio": rival_ratio,
            "dominion_alarm_basis": (
                "projection+rival_ratio" if (projected and rival_ratio is not None)
                else "projection" if projected
                else "rival_ratio" if rival_ratio is not None
                else None
            ),
            "why": why,
        }

    # -- the claim, before any lane spends -----------------------------------------------------
    def claim(self, obs: Observation, ctx: TurnContext) -> list:
        """Claims gold for the priests the analysis wants and PUBLISHES the demand for the
        economy lane, which does the recruiting. The church does not buy soldiers; the
        economy does not judge dominion. `ctx.features["demand"]` is the seam between them."""
        claims = []
        report = self.analyse(obs, ctx)
        pick = self.cheapest_priest(ctx.features.get("recruitable") or [])
        demand = ctx.features.setdefault("demand", {})
        if report["priests_needed"] and pick:
            uid, gold = pick
            from dominions.agent import value as V

            # Priests compete for the same commander slot as researchers. An
            # unscored request is considered only after every scored demand.
            # These are declared utility priors, not measured survival odds.
            # A projected dominion death counts once more than a merely falling trend: the
            # trend term already fires on any negative turn, the projection fires only when
            # the decline is steep enough to end the nation inside the horizon.
            urgency = (
                1
                + int(report["priests_have"] == 0)
                + int(any(reason.startswith("our candles falling") for reason in report["why"]))
                + int(report["dominion_collapsing"])
            )
            expected = self.holy_levels()[uid] * PREACH_FACTOR * self.recruitment_preaching_turns
            from dominions.agent.recruit_upkeep import quote

            upkeep = quote(self.gamedata_db or ctx.features.get("gamedata_db"), uid, gold)
            maintenance = upkeep["gold_per_turn"] * self.recruitment_preaching_turns if upkeep else 0
            worth = max(0.0, expected * V.GOLD_PER["dominion"] * urgency - gold - maintenance)
            demand[self.lane.value] = {
                "purpose": "priest",
                "units": {uid: report["priests_needed"]},
                "gold_each": gold,
                "why": report["why"],
                "value": worth,
                "productive_turns": self.recruitment_preaching_turns,
                "urgency_multiplier": urgency,
                "upkeep": upkeep,
                "upkeep_gold_over_horizon": maintenance if upkeep else None,
                "value_basis": (
                    "preaching utility prior weighted for missing priests/falling dominion, minus recruitment and upkeep; not a survival probability"
                    if upkeep else
                    "preaching utility prior minus recruitment; upkeep UNKNOWN and omitted; not a survival probability"
                ),
            }
            from dominions.agent.site_recruitment import priest_sites

            sites = priest_sites(obs, ctx, uid, {p.get("province") for p in self.priests(obs)})
            if sites is not None:
                demand[self.lane.value].update(turn=obs.turn, province_ids=sites)
            claims.append(
                _alloc.Claim(self.lane.value, "priest", float(gold * report["priests_needed"]),
                             tier=_alloc.TIER_COMMANDER)
            )
        else:
            demand.pop(self.lane.value, None)
        ctx.features.setdefault("church", {})["analysis"] = report
        sites = self._temple_sites(obs, ctx)
        for _, province in sites:
            # A temple costs 600 gold or it does not exist: `decide` below builds only on
            # `granted >= TEMPLE_GOLD`, so a partial grant is refused here AND withheld from
            # every claim ranked below. Declaring the indivisible price makes the allocator
            # pass the money down instead (`allocator.Claim.minimum`).
            claims.append(_alloc.Claim(self.lane.value, f"temple:{province}", float(TEMPLE_GOLD),
                                       tier=_alloc.TIER_INFRASTRUCTURE,
                                       minimum=float(TEMPLE_GOLD)))
        report["temple_saving_plan"] = save_for_temple(
            ctx, turn=obs.turn, sites=[province for _, province in sites],
            collapsing=bool(report["dominion_collapsing"]),
        )
        return claims

    def _temple_absence(self, obs, ctx):
        """Current observed absence, excluding this turn's proposed builds."""
        pending = {pid for _, pid in ctx.features.get("church_temple_proposals", [])}
        return {
            p["province_id"]
            for p in obs.provinces
            if p.get("owner") == obs.nation_id
            and p.get("temple_observation_turn") == obs.turn
            and p.get("has_temple") is False
            and p["province_id"] not in pending
        }

    def _contested_frontier(self, obs: Observation, ctx: TurnContext) -> set[int]:
        """The provinces of ours that touch a nation whose faith is beating ours.

        WHY. A priest with nothing to build has always preached WHERE HE STANDS, which is
        wherever he was recruited or last built -- usually deep behind the capital, where the
        candles are already ours and a preach adds least. The dominion is lost at the edge: a
        neighbour's faith pushes into the province next to his, so the province next to his is
        where a preach is worth most.

        WHAT IS REAL HERE, AND WHAT IS NOT. Two decoded facts and nothing else:
          * ADJACENCY AND OWNER -- `obs.provinces[i]["neighbours"]` and `["owner"]`, the same
            two fields `campaign_focus.select` and `beliefs/dominion_targets.rank_targets`
            already build their frontier from. Nothing new is decoded or invented.
          * NATION-LEVEL CANDLES -- `belief_dominion.candles_total`, already read by `analyse`.
        A per-province candle count does NOT exist: `agent/beliefs/dominion.py` line 3 says
        "Per-province pressure remains undecoded", and `rank_targets` returns
        `local_dominion: None` with the basis "local dominion sensor unavailable". So "weaker
        relative dominion HERE" cannot be measured, and is not claimed. This is the coarser
        thing that IS observable: our province borders a nation that holds more candles than we
        do nationally. Declared proxy, not a local measurement.

        FAIL CLOSED. No belief store, no row for us, or no rival ahead of us -> the empty set,
        and every priest keeps the existing preach-in-place behaviour untouched.
        """
        store = ctx.features.get("beliefs")
        rows = store.read("belief_dominion", turn=obs.turn) if store is not None else []
        ours = next((r for r in rows if r.get("nation") == obs.nation_id), None)
        if ours is None or ours.get("candles_total") is None:
            return set()
        stronger = {
            r["nation"]
            for r in rows
            if r.get("nation") != obs.nation_id
            and r.get("candles_total") is not None
            and r["candles_total"] > ours["candles_total"]
        }
        if not stronger:
            return set()
        owner = {p["province_id"]: p.get("owner") for p in obs.provinces}
        return {
            p["province_id"]
            for p in obs.provinces
            if p.get("owner") == obs.nation_id
            and any(owner.get(nb) in stronger for nb in (p.get("neighbours") or []))
        }

    def _temple_sites(self, obs: Observation, ctx: TurnContext) -> list[tuple[dict, int]]:
        """Local priests at currently observed missing temples, including capital."""
        absent = self._temple_absence(obs, ctx)
        return [
            (priest, priest["province"])
            for priest in self._available_priests(obs, ctx)
            if priest.get("province") in absent
        ]

    def _available_priests(self, obs, ctx):
        """Earlier economy duties own the commander's map order this turn."""
        from dominions.agent.deployment_planning import MAP_VERBS

        economy = ctx.lane_results.get(Lane.ECONOMY)
        busy = {o.commander_iid for o in economy.chosen_orders() if o.method in MAP_VERBS} if economy else set()
        return [p for p in self.priests(obs) if p['instance_id'] not in busy]

    # -- the orders ---------------------------------------------------------------------------
    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        from dominions.agent.beliefs.dominion_targets import rank_targets
        from dominions.agent.lanes.military import at_war_with

        enemies = {
            p.get("owner")
            for p in obs.provinces
            if p.get("owner")
            and p.get("owner") != obs.nation_id
            and at_war_with(ctx.features.get("beliefs"), ctx, p["owner"], obs.nation_id)
        }
        store = ctx.features.get("beliefs")
        campaign = store.read("belief_campaign", turn=obs.turn) if store is not None else []
        planned = {r["province"] for r in campaign if r.get("status") in {"ready", "building"}}
        targets = rank_targets(obs, enemies=enemies, planned=planned, weights=self.dominion_weights)
        ctx.features["dominion_targets"] = targets
        weights = {r["province"]: r["weight"] for r in targets}
        from dominions.agent.fort_infrastructure import assess as assess_fort_infrastructure

        fort_temple_provinces = {
            job["province"] for job in assess_fort_infrastructure(obs)["temple_jobs"]
        }
        weights = prioritize_fort_temples(
            weights, fort_temple_provinces, capital_weight=(self.dominion_weights or {}).get("capital", 10.0)
        )
        budget = ctx.features.get("budget")
        granted = budget.grants if budget is not None else {}
        trace, orders = [], []
        priests = self._available_priests(obs, ctx)
        trace.append(
            Reason("priests", {"n": len(priests)}, [p.get("instance_id") for p in priests], 0.0)
        )

        report = (ctx.features.get("church") or {}).get("analysis") or self.analyse(obs, ctx)
        trace.append(
            Reason(
                "dominion analysis",
                {"have": report["priests_have"], "need": report["priests_needed"]},
                report["why"] or "the faith is provided for",
                0.5,
            )
        )
        if report["priests_needed"]:
            trace.append(
                Reason(
                    "demand",
                    {"priests": report["priests_needed"]},
                    "signalled to the economy lane, which recruits",
                    0.6,
                )
            )

        memory = ctx.memory.setdefault(self.lane, {})
        memory.setdefault("temples", [])
        from dominions.agent.throne_claims import propose as propose_throne_claims

        claims = propose_throne_claims(obs, ctx, memory)
        for block in ctx.features.get('throne_claim_blocks') or ():
            trace.append(Reason(
                "throne claim blocked",
                {"province": block.get("province"), "throne": block.get("throne"),
                 "counts": block.get("counts") or {}},
                block.get("gate"),
                0.0,
            ))
        claimants = {o.commander_iid for o in claims}
        priests = [p for p in priests if p['instance_id'] not in claimants]
        replacement_notice = (
            "The remnants of the dead prophet's power have left this world. "
            "You can now appoint a new prophet among your followers."
        )
        if memory.get("prophet_replacement_notice_turn") != obs.turn and any(
            m.get("type_code") == 0
            and " ".join(str(m.get("text", "")).split()) == replacement_notice
            for m in obs.messages
        ):
            memory.pop("prophet", None)
            memory["prophet_replacement_notice_turn"] = obs.turn
            trace.append(Reason(
                "prophet replacement available", {"turn": obs.turn},
                "native inbox confirms cooldown ended; allow a new appointment",
            ))
        # VERIFY THE APPOINTMENT BY EFFECT. `memory["prophet"]` used to be written the moment the
        # order was PROPOSED, so an appointment that never reached the engine -- another lane
        # holds the same commander's single map-order slot, and its order won -- left the lane
        # believing it had a prophet for the rest of the game. It then never proposed one again,
        # and no "dead prophet" message could ever arrive to reopen it, because no prophet
        # existed to die. Measured over the 37 recorded V12 games, 3 of 74 appointments were
        # proposed and never applied: v12-round10/g001 ran 169 turns with NO prophet at all
        # (proposal turn 4), v12-round11/g000 lost its only holy-3 at turn 51 and
        # v12-round9/g001 at turn 94 (replacement proposed turn 100, never applied). MA Ulm's
        # whole recruitable roster tops out at holy 1 (Black Acolyte), so the prophet is the
        # nation's ONLY holy-3 unit besides the god -- and `throne_claims` needs holy 3. All
        # three of those games went on to own a throne province with no claimant alive to
        # claim it.
        #
        # Clear the record ONLY on proof: the recorded commander is in front of us this turn,
        # its detail is marked known, and that known detail says it is not holy 3. Absence of
        # evidence never clears it -- a dead prophet is simply not in `obs.units`, and the
        # engine's own re-appointment cooldown is still read from the inbox message above.
        recorded = memory.get("prophet")
        if recorded is not None:
            standing = next(
                (u for u in obs.units
                 if u.get("instance_id") == recorded and u.get("nation") == obs.nation_id
                 and u.get("is_commander")
                 and (u.get("current_hp") is None or u["current_hp"] > 0)),
                None,
            )
            if standing is not None:
                inventory = standing.get("combat_inventory")
                proven = (
                    isinstance(inventory, dict)
                    and inventory.get("known") is True
                    and inventory.get("turn") == obs.turn
                )
                if proven and self.effective_holy(standing) < 3:
                    memory.pop("prophet", None)
                    trace.append(Reason(
                        "prophet appointment did not take",
                        {"commander": recorded, "turn": obs.turn},
                        "current known detail reads below holy 3: appoint again",
                    ))
        # A PROPHET: the engine's AI has one early and its dominion reads 24
        # candles by turn 5 to our 16 on the same boards (2026-09-05). Map order 10 is decoded
        # (honoured on a regular commander, a no-op on the god): the highest-holy priest takes it.
        orderable = ctx.features.get("orderable")
        if "prophet" not in memory and priests:
            candidates = [
                p for p in priests if orderable is None or p.get("instance_id") in orderable
            ]
            if candidates:
                chosen = max(candidates, key=self.effective_holy)
                from dominions.agent import value as V

                orders.append(
                    ProposedOrder(
                        "set_map_order",
                        chosen["instance_id"],
                        {"order_code": PROPHET, "arg": 0},
                        valuation=V.value(
                            ctx,
                            PROPHET_CANDLES * V.GOLD_PER["dominion"],
                            "faith",
                            f"a prophet preaches at holy 3 for the game: ~{PROPHET_CANDLES} candles at "
                            f"{V.GOLD_PER['dominion']:.0f} gold each",
                            turns=1,
                            changes={"dominion": PROPHET_CANDLES},
                        ),
                    )
                )
                memory["prophet"] = chosen["instance_id"]
                trace.append(
                    Reason(
                        "prophet",
                        {"priest": chosen["instance_id"]},
                        "becomes the prophet (map order 10)",
                        0.9,
                    )
                )
                priests = [p for p in priests if p["instance_id"] != chosen["instance_id"]]
        busy = set()
        started: set[int] = set()
        for priest, province in self._temple_sites(obs, ctx):
            if priest['instance_id'] in claimants:
                continue
            if province in started:
                continue  # one temple per province per turn: three priests ordered three (smoke 2026-09-05)
            gold = granted.get((self.lane.value, f"temple:{province}"), 0.0)
            if gold >= TEMPLE_GOLD:
                from dominions.agent import value as V

                orders.append(
                    ProposedOrder(
                        method="build",
                        commander_iid=int(priest["instance_id"]),
                        args={"building": "temple"},
                        valuation=V.value(
                            ctx,
                            TEMPLE_CANDLES * V.GOLD_PER["dominion"] * weights.get(province, 1.0) - TEMPLE_GOLD,
                            "faith",
                            f"temple coverage prior in {province}: {TEMPLE_CANDLES} at {V.GOLD_PER['dominion']:.0f} "
                            f"gold-equivalent, priority {weights.get(province, 1.0)}, minus {TEMPLE_GOLD} gold; uncalibrated",
                            turns=1,
                            changes={"dominion": TEMPLE_CANDLES},
                        ),
                    )
                )
                memory["temples"].append(province)
                ctx.features.setdefault("church_temple_proposals", []).append(
                    (orders[-1], province)
                )
                started.add(province)
                busy.add(priest["instance_id"])
                trace.append(
                    Reason(
                        "temple",
                        {"province": province, "priest": priest["instance_id"]},
                        "granted: building",
                        0.9,
                    )
                )
            else:
                trace.append(
                    Reason(
                        "temple",
                        {"province": province, "granted": gold},
                        f"wanted {TEMPLE_GOLD}, not granted",
                        0.0,
                    )
                )

        # PLACEMENT (user 2026-09-04: "the church needs to know where to send priests"): an idle
        # priest walks to an adjacent province we own that has no temple of ours and no priest
        # on the way, and builds on arrival. Priests preached in the capital all night while
        # half the games never built a temple; the AI's dominion read 24 to our 16 by turn 5.
        own = {p["province_id"]: p for p in obs.provinces if p.get("owner") == obs.nation_id}
        # Rebuild reservations from this observation and this turn's proposals.
        # A historical destination does not prove a priest is still travelling.
        heading = {priest.get("province") for priest in priests}
        from collections import Counter

        resident_counts = Counter(p.get("province") for p in self.priests(obs))
        falling = any(reason.startswith("our candles falling") for reason in report["why"])
        # CONTESTED PLACEMENT. Only while the faith is actually losing -- a falling candle count
        # or a live collapse alarm. In a game whose dominion is healthy this set is empty and
        # every priest below takes exactly the path he took before.
        contested = (
            self._contested_frontier(obs, ctx)
            if (falling or report.get("dominion_collapsing")) else set()
        )
        previous_journeys = memory.get("preaching_journeys", {})
        memory["preaching_journeys"] = {}
        # A TEMPLE SITE IS A COMMITMENT, NOT A PREFERENCE (user direction 2026-09-22, the same
        # principle the fort builder answers to). The route search below re-solves "which owned
        # province nearest me still wants a temple" from scratch every turn, and the answer
        # flips the moment the priest moves: the province he is standing on is excluded (it is
        # in `heading`), so the one he just left becomes the nearest again. MEASURED over
        # v12-round38..56 (76 finished games, the games' own `decision` traces): of 1,295 turns
        # on which a priest was pulled off a "build a temple" target, 1,183 (91.3%) targeted
        # that SAME province again later -- so it was still ours and still templeless, and
        # nothing about it had changed. 709 of those abandonments happened while he was still
        # walking; 474 happened the turn he ARRIVED. The worst single case, v12-round48/g002
        # priest 403, walked 15 -> 13 -> 15 for 77 consecutive turns (117-193) and never
        # preached once, while the lane's own trace said "wanted 600, not granted" -- the gold
        # was missing, not the site.
        #
        # So the target is held until a REAL change ends it, never because the ranking moved:
        #   * the temple is built (the province leaves `_temple_absence`),
        #   * the province stops being ours (same set: it reads `owner`),
        #   * another priest is already standing on it (`heading`), so it is covered,
        #   * or the priest is gone / taken by an earlier lane.
        # A priest holding a site is not idle: he falls through to preach where he stands,
        # which is strictly more than the marching he did before.
        absent = self._temple_absence(obs, ctx)
        for priest in priests:
            if priest["instance_id"] in busy:
                continue
            here = priest.get("province")
            prior = previous_journeys.get(str(priest["instance_id"]), {})
            progress_observed = (prior.get("turn") == obs.turn - 1 and prior.get("next_step") == here)
            replanning = prior.get("turn") == obs.turn and prior.get("origin") == here
            ongoing = ((progress_observed or replanning)
                       and prior.get("destination") in own
                       and prior.get("destination") not in heading)
            if here in absent:
                # He is ON the site. Holding costs nothing and he preaches meanwhile; the
                # build fires as soon as the purse reaches it.
                memory["preaching_journeys"][str(priest["instance_id"])] = {
                    "turn": obs.turn, "origin": here, "next_step": here,
                    "destination": here, "purpose": "build a temple"}
                trace.append(
                    Reason(
                        "hold temple site",
                        {"priest": priest["instance_id"], "province": here},
                        "standing on an owned province that still wants a temple; the site is "
                        "held until it is built, lost or covered, not re-ranked each turn",
                        0.8,
                    )
                )
                continue
            committed = (prior.get("purpose") == "build a temple"
                         and (progress_observed or replanning)
                         and prior.get("destination") in absent
                         and prior.get("destination") not in heading)
            from collections import deque

            from dominions.agent.movement import refusal

            # Search across already templed provinces, but issue only one legal
            # border crossing. Recompute the whole route next turn.
            routes = []
            pending = deque([(here, [])])
            visited = {here}
            while pending:
                pid, path = pending.popleft()
                for nb in sorted(own.get(pid, {}).get("neighbours") or []):
                    if nb not in own or nb in visited:
                        continue
                    if refusal(
                        [priest], own[pid], own[nb], ctx.features.get("movement_traits") or {}
                    ):
                        continue
                    visited.add(nb)
                    route = path + [nb]
                    needs_temple = nb in self._temple_absence(obs, ctx)
                    # A priest STANDING on the contested frontier stays there. `contested_gap`
                    # below already stands down for him (`here not in contested`), and the lane
                    # declares he preaches where he stands -- but `coverage_gap` is a sibling
                    # rule that knows nothing about the frontier, so it walked him straight back
                    # off it and `contested_gap` walked him on again the next turn. MEASURED on
                    # the live v12-round18 board (`dominions_ulm_ma.194`) g003, turns 90-96:
                    # priest 558 alternated province 21 <-> 24 every single turn, the purpose
                    # flipping "preach on the contested frontier" / "preach at an uncovered
                    # temple", and priest 742 did the same over 14 <-> 24. He never arrived, so
                    # he never preached at all: 25 of that game's 40 turn-to-turn route
                    # reversals are this one pair of rules undoing each other. The frontier is
                    # empty on a healthy board, so nothing changes where dominion is not falling.
                    coverage_gap = (falling and here not in contested
                                    and (resident_counts[here] > 1
                                        or (ongoing and nb == prior.get("destination")))
                                    and own[nb].get("has_temple") is True
                                    and own[nb].get("temple_observation_turn") == obs.turn)
                    # A contested province with no priest in it, reachable inside the declared
                    # bound, and a priest who is not already standing on the frontier himself.
                    contested_gap = (
                        nb in contested
                        and here not in contested
                        and len(route) <= CONTESTED_PREACH_MAX_STEPS
                        and not resident_counts[nb]
                    )
                    if (needs_temple or coverage_gap or contested_gap) and nb not in heading:
                        routes.append((nb, route))
                    pending.append((nb, route))
            # A live commitment wins over this turn's ranking. The PATH is still recomputed --
            # a border may have frozen or thawed since -- but the TARGET does not move.
            if committed:
                held = [item for item in routes if item[0] == prior["destination"]]
                if held:
                    routes = held
            if routes:
                destination, route = min(
                    routes, key=lambda item: (len(item[1]), -weights.get(item[0], 0), item[0])
                )
                from dominions.agent import value as V

                temple_mission = destination in self._temple_absence(obs, ctx)
                benefit = (TEMPLE_CANDLES if temple_mission else
                           self.effective_holy(priest) * PREACH_FACTOR
                           * self.recruitment_preaching_turns)
                purpose = (
                    "build a temple" if temple_mission
                    else "preach on the contested frontier" if destination in contested
                    else "preach at an uncovered temple"
                )
                orders.append(
                    ProposedOrder(
                        method="move",
                        commander_iid=int(priest["instance_id"]),
                        args={"destination": int(route[0])},
                        valuation=V.value(
                            ctx,
                            benefit * V.GOLD_PER["dominion"] * weights.get(destination, 1.0)
                            - (TEMPLE_GOLD if temple_mission else 0),
                            "faith",
                            f"travel toward {destination} to {purpose}; coverage priority {weights.get(destination, 1.0)}; uncalibrated",
                            turns=len(route) + 1,
                            changes={"dominion": benefit},
                        ),
                    )
                )
                # A temple journey is recorded too. It used to be dropped, so the next turn had
                # no record that this priest was already walking somewhere, and the search
                # picked the target again from nothing.
                memory["preaching_journeys"][str(priest["instance_id"])] = {
                    "turn": obs.turn, "origin": here, "next_step": route[0],
                    "destination": destination, "purpose": purpose}
                resident_counts[here] -= 1
                heading.add(destination)
                busy.add(priest["instance_id"])
                trace.append(
                    Reason(
                        "send priest",
                        {
                            "priest": priest["instance_id"],
                            "from": here,
                            "to": route[0],
                            "destination": destination,
                            "purpose": purpose,
                        },
                        "current legal owned route; target coverage rechecked this turn",
                        0.8,
                    )
                )
        memory["heading"] = sorted(h for h in heading if h not in memory["temples"])

        for priest in priests:
            if priest["instance_id"] in busy:
                continue
            # PREACH is strategic-map order 6 (`decode_2h.MOVE_ORDERS`), written like a march
            # with no destination. A first cut proposed a verb named "preach" that no writer had,
            # and the gate refused it 28 times in one game -- the audit did its job.
            from dominions.agent import value as V

            holy = self.effective_holy(priest)
            orders.append(
                ProposedOrder(
                    method="set_map_order",
                    commander_iid=int(priest["instance_id"]),
                    args={"order_code": PREACH, "arg": 0},
                    valuation=V.value(
                        ctx,
                        holy
                        * PREACH_FACTOR
                        * V.GOLD_PER["dominion"]
                        * weights.get(priest.get("province"), 1.0),
                        "faith",
                        f"preach at holy {holy}: up to {holy} candles, a temporary {PREACH_FACTOR:.0%} of "
                        f"{V.GOLD_PER['dominion']:.0f} gold each",
                        turns=1,
                        changes={"dominion": holy * PREACH_FACTOR},
                    ),
                )
            )
            trace.append(
                Reason(
                    "preach",
                    {"priest": priest["instance_id"], "province": priest.get("province")},
                    "idle priest preaches where he stands",
                    0.6,
                )
            )

        orders.extend(claims)
        summary = (
            f"{len(priests)} priest(s); {sum(1 for o in orders if o.method == 'build')} temple(s); "
            f"{sum(1 for o in orders if o.method == 'set_map_order')} preaching"
        )
        # Surface the collapse alarm in the briefing: a projection nobody can read is the
        # defect this lane just closed, and a silent one is the same defect again.
        analysis = ctx.features.get("church", {}).get("analysis") or {}
        if analysis.get("dominion_collapsing"):
            ttz = analysis.get("dominion_turns_to_zero")
            ratio = analysis.get("dominion_rival_ratio")
            said = []
            if ttz is not None and ttz <= DOMINION_DEATH_HORIZON:
                said.append(f"zero candles in {ttz:.0f} turn(s) at the current trend")
            if ratio is not None:
                said.append(
                    f"a rival has held {ratio:.2f}x our candles for "
                    f"{RIVAL_DOMINION_TURNS} turns running"
                )
            summary += ". DOMINION COLLAPSE PROJECTED: " + "; ".join(said)
        return self.result(
            Alternative(orders=orders, plan=summary, score=1.0, trace=trace),
            summary=summary,
            stance="tend" if priests else "recruit",
        )


def reconcile_temple_rejections(ctx, rejected):
    """A refused build must not persist as a temple in the lane's memory.

    Accepted submissions still require future observation verification; this
    only removes demonstrably failed proposals from the legacy memory.
    """
    refused = {id(order) for order, _ in rejected}
    memory = ctx.memory.get(Lane.CHURCH, {})
    for order, province in ctx.features.get("church_temple_proposals", []):
        if id(order) in refused and province in memory.get("temples", []):
            memory["temples"].remove(province)
