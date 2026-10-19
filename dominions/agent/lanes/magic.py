"""Allocate mage duties using current research, search and laboratory evidence.

Research-item forging and allocation have narrow native-verified adapters.
Summoning, combat equipment and globals still need objective-bound live values
and execution integration; generic forge/summon constants do not supply them.
Research agenda priorities and gold-equivalent prices are uncalibrated hypotheses.
Commanders already committed to other duties are excluded.
"""

from __future__ import annotations

import json

from dominions.agent.allocator import TIER_INFRASTRUCTURE, TIER_MAGE, Claim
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

#: Gold-equivalent of one research point. Ulm researches to forge, so a point is worth about
#: what a point of income is worth over the horizon. GA gene.
RESEARCH_POINT_GOLD = 8.0
#: Gold-equivalent of finding a site, times the chance a search finds one. GA genes.
SITE_SEARCH_GOLD = 260.0
SITE_SEARCH_CHANCE = 0.25
#: What a forged item is worth on a commander, net of the gems it costs. GA gene.
FORGE_GOLD = 120.0
#: THE UTILITY-CASTER USES, withheld from a catalogued summoned combatant (user direction
#: 2026-09-16: "exclude Troll King from research as a test so they are used offensively.
#: Same with Golems and Iron Angels"). Three of them are the laboratory: the research order
#: itself, the march back to a lab to take it, and standing still for a lab being built
#: here. The other two are prospecting.
#:
#: SITE SEARCH IS IN THIS LIST FOR A MEASURED REASON, not a preference. Withholding only the
#: lab does not send the body to the front -- it sends it prospecting, and that is strictly
#: WORSE than the research it replaced, because `agent/combat_package_pipeline.
#: deployment_orders` (the combatant travel that walks these chassis toward the current
#: objective) may only override a commander whose standing order is absent or is research:
#:
#:     if prior is not None and not (prior.method == 'set_map_order'
#:                                   and prior.args.get('order_code') == 4): continue
#:
#: A site-search order is `set_map_order` code 7, so it does not match, and the king becomes
#: undeployable for as long as an unsearched province is under him. Verified by running this
#: lane with only the lab uses withheld: the Troll King's single order came back
#: `set_map_order {'order_code': 7}`. Forging and ritual casting are NOT withheld -- both are
#: already unreachable for these chassis (`agent/ritual_investment.choice` takes Master Smith
#: 325 only) and both are real work for a body that has a path.
UTILITY_CASTER_USES = ("research", "return_to_lab", "await_lab", "site_search", "search_travel")

#: Native path letter to the gem-stock key the observation uses.
_GLOBAL_GEM_PATHS = {"F": "fire", "A": "air", "W": "water", "E": "earth", "S": "astral",
                     "D": "death", "N": "nature", "G": "glamour", "B": "blood"}


def _treasury_after_equipment_orders(state, orders):
    """Project current treasury after already-emitted equip assignments."""
    treasury = dict((state or {}).get('item_treasury') or {})
    items = list(treasury.get('items') or [])
    for order in orders:
        if order.method not in {'equip_commander_item', 'equip_research_item'}:
            continue
        item_id = order.args.get('item_id')
        if item_id in items:
            items.remove(item_id)
    treasury['items'] = items
    return treasury


class MageDecider(DeterministicDecider):
    """Magic lane. Reads `belief_mage` (the roster) and this turn's budget."""

    needs = ("unit.own", "province.lab")
    lane = Lane.MAGIC
    name = "magic.mage_economy"
    version = 1

    def __init__(
        self,
        default_school: int = 3,
        research_point_gold: float = RESEARCH_POINT_GOLD,
        site_search_gold: float = SITE_SEARCH_GOLD,
        site_search_chance: float = SITE_SEARCH_CHANCE,
        forge_gold: float = FORGE_GOLD,
        mages_wanted: int = -1,
        gamedata_db=None,
        recruitment_research_turns: int = 8,
        research_milestones=None,
        site_search_parameters=None,
    ):
        from dominions.agent.site_search_strategy import policy

        self.site_search_parameters = policy(site_search_parameters)
        self.research_milestones = list(research_milestones or [])
        for school, level in self.research_milestones:
            if type(school) is not int or not 0 <= school <= 6 or type(level) is not int or not 1 <= level <= 9:
                raise ValueError('research milestones require school 0..6 and level 1..9')
        self.recruitment_research_turns = max(0, int(recruitment_research_turns))
        self.mages_wanted = int(
            mages_wanted
        )  # -1: sustained recruitment; 0: disabled; positive: explicit cap
        self.gamedata_db = gamedata_db
        self.default_school = int(default_school)
        self.research_point_gold = float(research_point_gold)
        self.site_search_gold = float(site_search_gold)
        self.site_search_chance = float(site_search_chance)
        self.forge_gold = float(forge_gold)

    def research_school(self, obs, queued=None, store=None):
        """First unmet configured milestone, recomputed from current school levels.

        THE PROGRESSION GRAPH IS CONSULTED FIRST, and the chain below is its
        fallback.  The chain is seven independent steps, three of them added in
        one night, each able to answer ``None`` and hand the question to the
        next; that is a queue of patches, not a plan, and PR #1541 fixed only
        the worst consequence of the shape.  `adaptive_strategy.ULM_RESEARCH`
        holds the plan -- forge line, then summons, then globals, with an
        opponent branch -- and it SUPERSEDES the chain's answer whenever it has
        one.  It sits AHEAD of the chain rather than replacing it because the
        chain's later steps still answer for states the graph deliberately
        declines: a nation the graph does not support, a turn with no readable
        research levels, no verified spell database, or a plan whose every line
        is already satisfied.  In each of those the graph returns ``None`` --
        "no opinion", never "research the default" -- and today's working
        behaviour (the milestone path, the combat/forge agenda, and the PR #1541
        forging-floor fallback) is reached byte-identically.

        An explicitly CONFIGURED milestone list still outranks the graph: it is
        an operator instruction for a specific experiment, and silently
        overriding it would be the same defect in the other direction.
        """
        from dominions.agent.research_state import observed_levels

        levels = observed_levels(obs)
        if not levels:
            return self.default_school
        for school, level in self.research_milestones:
            if levels.get(school, -1) < level:
                return school
        if not self.research_milestones and self.gamedata_db:
            from dominions.agent.adaptive_strategy import ulm_research_school

            planned = ulm_research_school(obs, gamedata_db=self.gamedata_db,
                                          levels=levels, store=store)
            if planned is not None:
                return planned
        if not self.research_milestones and self.gamedata_db:
            # A GEM HOARD OUTRANKS THE DAY-TO-DAY AGENDA.  The global-gate
            # question below is only ever asked when the agenda has nothing left
            # to want, and in a real game that day never comes -- the MA Ulm
            # agenda reaches Construction 7 and Alteration 6, so some objective
            # is always hungry.  In all four v12-round24 games Enchantment was
            # chosen once, at turn 1, and never again, while 63-152 Earth gems
            # sat idle and not one global ritual was cast.  Ask first when the
            # pile a reachable global would spend is over the idle ceiling.
            from dominions.agent.magic_research_agenda import overdue_global_research_target

            target = overdue_global_research_target(
                obs, gamedata_db=self.gamedata_db, levels=levels, queued=queued)
            if target is not None:
                return target
        if not self.research_milestones and self.default_school == 3:
            from dominions.agent.magic_research_agenda import evaluate

            objective = next((r for r in evaluate(obs, gamedata_db=self.gamedata_db)
                              if r['choose_research']), None)
            if objective is not None:
                return objective['school']
        if not self.research_milestones and self.gamedata_db:
            # Nothing castable TODAY wants research.  Before grinding the
            # default school to 9, ask what a real global enchantment is still
            # waiting on: in v12-round8 g003 those idle turns took Construction
            # from 6 to 9 while Enchantment -- which gates Riches from Beneath
            # and Earth Blood Deep Well -- never left level 1 for eighty turns.
            from dominions.agent.magic_research_agenda import global_ritual_research_target

            target = global_ritual_research_target(
                obs, gamedata_db=self.gamedata_db, levels=levels)
            if target is not None:
                return target
        if not self.research_milestones:
            # Still nothing.  Before defaulting, ask what THIS nation's own plan
            # is waiting on: ritual branches keep their prerequisite in their
            # magic_strategy profile, which the objective agenda above never
            # reads.  In v12-round21 g000 that left Contact Iron Angel one
            # Conjuration level short while the queue ground Construction 8->9.
            from dominions.agent.magic_research_agenda import national_ritual_research_target

            target = national_ritual_research_target(obs, levels=levels)
            if target is not None:
                return target
        if levels.get(self.default_school) == 9 and self.gamedata_db:
            from dominions.agent.research_fallback import choose_research_fallback

            fallback = choose_research_fallback(obs, self.gamedata_db, levels=levels)
            # No reachable future spell means the completed default has no
            # database-backed marginal research target.  Do not silently
            # keep feeding points into the completed school.
            return fallback
        if self.default_school == 3 and levels.get(self.default_school) == 9:
            unfinished = [school for school, level in levels.items() if level < 9]
            if unfinished:
                # A completed default must not consume the research queue forever.
                # Lowest current level is a deterministic fallback, not a strategic optimum.
                return min(unfinished, key=lambda school: (levels[school], school))
        return self.default_school

    def research_marginal_price(self, obs) -> float:
        """Gold-equivalent value of another research point in the observed state."""
        return self.research_point_gold if self.research_school(obs) is not None else 0.0

    def claim(self, obs: Observation, ctx: TurnContext) -> list:
        """Mage TURNS are the resource this lane spends. It also asks for the gems a summon or
        a forge would need -- a claim that is refused today, which is the point: the refusal is
        recorded rather than the plan being made on a guess."""
        from dominions.agent.fort_infrastructure import assess

        ctx.features["fort_mage_infrastructure"] = assess(obs)
        store = ctx.features.get("beliefs")
        mages = store.read("belief_mage", turn=obs.turn) if store is not None else []
        claims = []
        ctx.features["site_search_attempts"] = self._search_attempts(store, obs.turn)
        ctx.features["site_search_parameters"] = self.site_search_parameters
        # DEMAND CASTERS. Measured 2026-09-05 over 28 overnight rounds: the only "mage" in
        # every game was the imprisoned god, research sat at 15 all game while the engine's
        # AI on the same boards reached ~100. A mage in the capital's lab researches by
        # default, so recruiting one IS the research order. The seam is the church's:
        # publish the demand, claim the gold, the economy recruits what is granted.
        research_gold = self.research_marginal_price(obs)
        pick = self.valued_mage(ctx, mages, nation_id=obs.nation_id, obs=obs,
                                research_gold=research_gold)
        recruitable_types = {uid for uid, _ in (ctx.features.get("recruitable") or [])}
        # Default to one new mage opportunity each turn; budget and commander
        # capacity still arbitrate execution. Explicit positive caps remain supported.
        from dominions.agent.site_recruitment import mage_sites

        sites = sorted({pid for uid in ctx.features.get("mage_recruitment_values", {})
                        for pid in mage_sites(obs, ctx, unit_id=uid)})
        def usable(mage):
            # The roster is own-unit evidence, but retain explicit exclusions
            # when a richer observation supplies them (imprisoned/off-map gods
            # are not productive research mages).
            return (mage.get("type_id") in recruitable_types
                    and not mage.get("imprisoned")
                    and not mage.get("is_imprisoned")
                    and not mage.get("offmap")
                    and not mage.get("offmap_god")
                    and not mage.get("is_god"))
        have = sum(1 for m in mages if usable(m))
        pending = 0
        prepared = ctx.features.get("prepared_recruitment") or {}
        if prepared.get("turn") == obs.turn and prepared.get("nation") == obs.nation_id:
            for row in (prepared.get("sites") or {}).values():
                for uid in row.get("commander_types") or ():
                    if uid in recruitable_types:
                        pending += 1
        effective_have = have + pending
        want = (
            len(sites)
            if self.mages_wanted < 0
            else min(len(sites), max(0, self.mages_wanted - effective_have))
        )
        ctx.features.pop("research_cashflow", None)
        demand = ctx.features.setdefault("demand", {})
        if want and pick:
            uid, gold = pick
            assessment = ctx.features["mage_recruitment_values"][uid]
            points = assessment["research_points_per_turn"]
            from dominions.agent.recruit_upkeep import mixed_capacity, quote, research_capacity

            upkeep = quote(self.gamedata_db or ctx.features.get("gamedata_db"), uid, gold)
            capacity = research_capacity(obs, want, gold, upkeep, self.recruitment_research_turns)
            capacity = mixed_capacity(capacity, ctx.features["mage_recruitment_values"].values())
            ctx.features["research_cashflow"] = capacity
            prepaid = {pid: site['prepaid_commander'] for pid, site in
                       (ctx.features.get("prepared_recruitment") or {}).get("sites", {}).items()
                       if 'prepaid_commander' in site and pid in sites}
            if (ctx.features.get("prepared_recruitment") or {}).get("turn") != obs.turn:
                prepaid = {}
            want = min(want, max(capacity["allowed"], len(prepaid)))
            maintenance = upkeep["gold_per_turn"] * self.recruitment_research_turns if upkeep else 0
            value = max(
                0.0, assessment["gross_value"] - gold - maintenance
            )
            if value > 0 and want:
                foundation_sites = [pid for pid in sites
                                    if not any(usable(m) and m.get("province") == pid for m in mages)]
                foundation_deficit = bool(foundation_sites) and effective_have < len(sites)
                demand["magic"] = {
                    "turn": obs.turn,
                    "province_ids": mage_sites(obs, ctx, unit_id=uid),
                    "value": value,
                    "marginal_values": {uid: [
                        max(0.0, points * research_gold * self.recruitment_research_turns
                            + coverage - gold - maintenance)
                        for coverage in assessment["marginal_coverage_values"][:want]]},
                    "research_points_per_turn": points,
                    "research_point_gold": research_gold,
                    "mage_value": assessment,
                    "productive_turns": self.recruitment_research_turns,
                    "cashflow": capacity,
                    "upkeep": upkeep,
                    "upkeep_gold_over_horizon": maintenance if upkeep else None,
                    "value_basis": (
                        "expected research and heuristic marginal path depth minus recruitment and standard upkeep"
                        if upkeep else
                        "expected research and heuristic marginal path depth minus recruitment; upkeep UNKNOWN and omitted"
                    ),
                    "purpose": "research",
                    "units": {uid: min(want, len(assessment["marginal_coverage_values"]))},
                    "gold_each": gold,
                    "foundation_province_ids": foundation_sites,
                    "pending_mages": pending,
                    "why": [
                        f"{have} usable + {pending} pending caster(s); requesting {want} more for productive mage turns"
                    ],
                    "foundation_deficit": foundation_deficit,
                }
                options = []
                for offered, info in ctx.features["mage_recruitment_values"].items():
                    if capacity.get("assessed") and not info["upkeep_known"]:
                        continue
                    for pid in mage_sites(obs, ctx, unit_id=offered):
                        paid = prepaid.get(pid, {})
                        credit = (paid.get('gold_credit', 0) if paid.get('unit_id') == offered
                                  and paid.get('gold_credit') == info['recruit_gold'] else 0)
                        options.append({"turn": obs.turn, "province_id": pid,
                            "unit_id": offered, "gold_each": info["recruit_gold"] - credit,
                            "prepaid_credit": credit, "value": info["net_value"] + credit,
                            "coverage_terms": info["coverage_terms"],
                            "research_points_per_turn": info["research_points_per_turn"],
                            "upkeep_over_horizon": info["upkeep_over_horizon"]})
                demand["magic"]["alternatives"] = options
                demand["magic"]["max_recruits"] = want
                # Ask for at most one option per site; actual mixed costs and
                # shared operating headroom remain joint-selector constraints.
                site_costs = {pid: max(o["gold_each"] for o in options
                                      if o["province_id"] == pid)
                              for pid in {o["province_id"] for o in options}}
                request = sum(sorted(site_costs.values(), reverse=True)[:want])
                foundation_count = min(want, max(0, len(sites) - effective_have)) if foundation_deficit else 0
                foundation_request = sum(sorted(site_costs.values(), reverse=True)[:foundation_count])
                if foundation_request:
                    claims.append(Claim(lane="magic", purpose="research", want=float(foundation_request),
                                        priority=1, tier=TIER_MAGE))
                if request > foundation_request:
                    claims.append(Claim(lane="magic", purpose="research", want=float(request - foundation_request),
                                        tier=TIER_MAGE))
            else:
                demand.pop("magic", None)
        else:
            demand.pop("magic", None)
        for site in self._lab_sites(obs, ctx, mages, research_gold=research_gold):
            claims.append(Claim(lane="magic", purpose=f"lab:{site['province']}", want=site["gold"],
                                tier=TIER_INFRASTRUCTURE))
        if mages:
            claims.append(
                Claim(
                    lane="magic",
                    purpose="gems for summons and forging",
                    want=float(len(mages)),
                    currency="gems",
                )
            )
        return claims

    def _lab_sites(self, obs, ctx, mages, *, research_gold=None):
        from dominions.agent.fort_lab_builders import proposals as fort_proposals
        from dominions.agent.local_mage_labs import jobs
        from dominions.agent.tactics.laboratories import proposals

        research_gold = (self.research_marginal_price(obs)
                         if research_gold is None else float(research_gold))
        local_jobs = jobs(obs, ctx, mages, horizon=self.recruitment_research_turns,
                          research_gold=research_gold)
        ctx.features["local_mage_lab_jobs"] = local_jobs
        forts = fort_proposals(obs, ctx, mages, committed=self._committed(ctx), extra_jobs=local_jobs)
        reserved = {row["commander"] for row in forts}
        sites = {row["province"] for row in forts}
        other = proposals(
            obs,
            mages,
            research_gold=research_gold,
            horizon=self.recruitment_research_turns,
            orderable=ctx.features.get("orderable"),
            committed=self._committed(ctx) | reserved,
            threats=ctx.features.get("threats") or (),
        )
        # A laboratory the economy lane is already paying for this turn needs no
        # second builder: it costs 600 gold whoever raises it, and that lane
        # builds on the spot with a commander who is standing there already.
        taken = set(ctx.features.get("economy_lab_sites") or ())
        rows = forts + [row for row in other if row["province"] not in sites]
        return [row for row in rows if row["province"] not in taken]

    def valued_mage(self, ctx, mages, *, nation_id=None, obs=None, research_gold=None):
        """Rank currently offered national casters using this turn's actual coverage."""
        import sqlite3

        from dominions.agent.mage_recruit_value import (
            assess,
            marginal_coverage_values,
            requirement_probability,
        )
        from dominions.agent.magic_strategy import load
        from dominions.agent.recruit_upkeep import quote

        db = self.gamedata_db or ctx.features.get("gamedata_db")
        ctx.features["mage_recruitment_values"] = values = {}
        ctx.features.pop("mage_recruitment_choice", None)
        if not db:
            return None
        from dominions.agent.magic_research_agenda import recruitment_opportunities

        opportunities = recruitment_opportunities(obs)
        profiles = load()["profiles"]
        offers = list(ctx.features.get("recruitable") or [])
        if obs is not None:
            owned = {p["province_id"] for p in obs.provinces if p.get("owner") == obs.nation_id}
            for pid, local in (ctx.features.get("province_commanders") or {}).items():
                if int(pid) in owned:
                    offers.extend(local)
        prices = {}
        for uid, price in offers:
            prices.setdefault(uid, set()).add(float(price))
        offers = [(uid, next(iter(costs))) for uid, costs in prices.items() if len(costs) == 1]
        pool = []
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
            con.row_factory = sqlite3.Row
            for uid, cost in offers:
                row = con.execute("SELECT * FROM BaseU WHERE id=?", (uid,)).fetchone()
                if row is None or not cost or cost <= 0:
                    continue
                if obs is not None:
                    from dominions.agent.site_recruitment import mage_sites

                    if not mage_sites(obs, ctx, unit_id=uid):
                        continue
                effective_research_gold = (self.research_point_gold if research_gold is None
                                           else float(research_gold))
                result = assess(dict(row), mages, research_gold=effective_research_gold,
                                horizon=self.recruitment_research_turns)
                if not any(depth > 0 and probability > 0
                           for dist in result["path_distributions"].values()
                           for depth, probability in dist.items()):
                    continue
                result["graph_path_access"] = {
                    profile["id"]: requirement_probability(dict(row), profile["paths"])
                    for profile in profiles
                    if profile.get("paths") and (
                        not profile.get("nation_ids") or nation_id in profile["nation_ids"]
                    )
                }
                result["agenda_access_values"] = {
                    objective["id"]: requirement_probability(dict(row), objective["paths"])
                    * objective["caster_access_value"]
                    for objective in opportunities
                }
                result["marginal_coverage_values"] = marginal_coverage_values(
                    dict(row), mages, opportunities,
                    len(mage_sites(obs, ctx, unit_id=uid)) if obs is not None else 1,
                    horizon=self.recruitment_research_turns)
                result["agenda_access_value"] = max(result["agenda_access_values"].values(), default=0)
                # Generic coverage and concrete agenda access overlap; do not add both.
                result["gross_value"] += max(0, result["agenda_access_value"] - result["path_value"])
                result["graph_access_scope"] = "path requirements only; not research, gems, mission value or execution approval"
                upkeep = quote(db, uid, cost)
                maintenance = upkeep["gold_per_turn"] * self.recruitment_research_turns if upkeep else 0
                investment = cost + maintenance
                result["net_value"] = result["gross_value"] - investment
                result["investment_gold"] = investment
                result["research_efficiency"] = (
                    result["research_points_per_turn"] * self.recruitment_research_turns / investment
                )
                result["combined_return_per_gold"] = result["gross_value"] / investment
                result["upkeep_known"] = upkeep is not None
                from dominions.agent.mage_bundle_value import terms

                result["coverage_terms"] = terms(dict(row), mages, opportunities,
                                                 horizon=self.recruitment_research_turns)
                result["recruit_gold"] = cost
                result["upkeep_over_horizon"] = maintenance
                values[uid] = result
                pool.append((result["combined_return_per_gold"], -float(cost), uid))
        if not pool:
            return None
        _, negative_cost, uid = max(pool)
        baseline = max(pool, key=lambda row: (values[row[2]]["research_efficiency"], row[1], row[2]))[2]
        ctx.features["mage_recruitment_choice"] = {
            "research_default": baseline,
            "selected": uid,
            "coverage_override": uid != baseline,
            "basis": "expected research per recruitment plus horizon upkeep gold; marginal path value may override",
        }
        return uid, -negative_cost

    def cheapest_mage(self, ctx: TurnContext) -> tuple[int, float] | None:
        """The cheapest recruitable unit with any magic path -- per gold of cost. Read from the
        gamedata oracle (public rules); None when no recruitable unit casts or no database."""
        import sqlite3
        from pathlib import Path

        from dominions.agent.beliefs.mages import PATHS

        db = self.gamedata_db or ctx.features.get("gamedata_db")
        recruitable = ctx.features.get("recruitable") or []
        if not db or not Path(db).exists() or not recruitable:
            return None
        con = sqlite3.connect(str(db))
        try:
            casters = set()
            for uid, *_ in con.execute(
                "SELECT id FROM BaseU WHERE "
                + " OR ".join(f"CAST(COALESCE(NULLIF({c}, ''), 0) AS INTEGER) > 0" for c in PATHS)
            ):
                try:
                    casters.add(int(uid))
                except (TypeError, ValueError):
                    continue
        finally:
            con.close()
        pool = [(uid, float(cost)) for uid, cost in recruitable if uid in casters and cost]
        return min(pool, key=lambda t: t[1]) if pool else None

    @staticmethod
    def search_payoffs(obs, paths, attempts, facts, *, table=None, fallback=None, parameters=None, details=None):
        """Incremental discovery streams; research competes separately, without double cost."""
        from dominions.agent.site_search_strategy import income_value
        from dominions.agent.tactics import site_search

        table = site_search.prior() if table is None else table
        if not (table.get("measured") or {}).get("terrain"):
            return dict(fallback or {})
        payoffs = {}
        for province in obs.provinces:
            if province.get("owner") != obs.nation_id:
                continue
            pid = province["province_id"]
            discovery = site_search.expected_find(
                site_search.terrain_of(province), paths,
                seen=site_search.seen_gems(province, facts, paths),
                attempted=attempts.get(pid, {}), table=table,
            )
            valuation = income_value(discovery, obs.turn, parameters=parameters)
            payoffs[pid] = valuation['gross_value']
            if details is not None:
                details[pid] = {'discovery': discovery, **valuation}
        return payoffs

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        store = ctx.features.get("beliefs")
        mages = store.read("belief_mage", turn=obs.turn) if store is not None else []
        trace: list[Reason] = []
        visible_provinces = {p["province_id"] for p in obs.provinces}
        for mage in mages:
            if mage.get("province") not in visible_provinces:
                trace.append(Reason("skipped", {"mage": mage["instance_id"],
                                                "province": mage.get("province")},
                                    "mage is not in a current map province"))
        mages = [mage for mage in mages if mage.get("province") in visible_provinces]
        attempts = self._search_attempts(store, obs.turn)
        ctx.features["site_search_attempts"] = attempts
        from dominions.agent.tactics import site_search
        site_table = site_search.prior()
        site_db = self.gamedata_db or ctx.features.get("gamedata_db")
        site_facts = site_search.site_facts(site_db) if site_db else {}
        from dominions.agent.remote_site_search import candidates as remote_search_candidates

        ctx.features['site_search_remote_candidates'] = (remote_search_candidates(
            obs, site_db, attempts, table=site_table, facts=site_facts,
            parameters=self.site_search_parameters) if site_db else [])
        queued = ctx.features.get("research_queue")
        school = self.research_school(obs, queued=queued, store=store)
        research_gold = self.research_marginal_price(obs)
        ctx.features['research_marginal_value'] = {
            'school': school, 'gold_per_point': research_gold,
            'basis': ('explicit/default or database-backed attainable research target'
                      if school is not None else
                      'completed default and no attainable database-backed fallback'),
        }
        from dominions.agent.magic_research_agenda import evaluate as research_agenda

        ctx.features['magic_research_agenda'] = research_agenda(obs, gamedata_db=site_db)
        from dominions.agent.magic_research_agenda import global_ritual_research_target
        from dominions.agent.research_state import observed_levels
        levels = observed_levels(obs)
        replace_single = (queued is not None and len(queued) == 1
                          and (bool(self.research_milestones)
                               or any(r['choose_research'] for r in ctx.features['magic_research_agenda'])
                               # A global's school appended BEHIND the queued
                               # school is a rule with no effect: the engine
                               # spends on the first entry, so the unlock never
                               # moves.  Replace, the way a milestone does.
                               or (school is not None and school not in queued
                                   and school == global_ritual_research_target(
                                       obs, gamedata_db=site_db, levels=levels))
                               or (queued[0] == 3 and levels.get(3) == 9)))
        orders: list[ProposedOrder] = []
        if school is not None and (queued is None or school not in queued):
            from dominions.agent import value as V

            orders.append(
                ProposedOrder(
                    method=("replace_research_priority" if replace_single else "set_research_priority"),
                    args={"school_id": school},
                    valuation=V.value(
                        ctx,
                        0.0,
                        "knowledge",
                        f"research school {school}: the direction, no gold of its own",
                    ),
                )
            )
            trace.append(
                Reason(
                    "research queue",
                    {"queued": list(queued or [])},
                    f"selecting school {school}",
                )
            )
        elif school is None:
            trace.append(
                Reason("research queue", {"queued": list(queued or [])},
                       "no attainable database-backed research target")
            )
        else:
            trace.append(
                Reason("research queue", {"queued": list(queued or [])}, "already holds our line")
            )
        if not mages:
            return self.result(
                Alternative(orders=orders, plan="no mage in the roster", trace=trace),
                summary="no caster this turn; research queue only",
            )

        budget = ctx.features.get("budget")
        gems = budget.purse.get("gems") if budget is not None else None
        orderable = ctx.features.get("orderable")
        committed = self._committed(ctx)
        from dominions.agent import value as V

        lab_sites = self._lab_sites(obs, ctx, mages, research_gold=research_gold)
        pending_labs = set()
        for site in lab_sites:
            funded = (
                budget is not None
                and budget.granted("magic", f"lab:{site['province']}") >= site["gold"]
            )
            trace.append(
                Reason("laboratory investment", site, "funded" if funded else "not fully funded")
            )
            if funded:
                path = site.get("path") or [site["province"]]
                travelling = len(path) > 1
                orders.append(
                    ProposedOrder(
                        method="move" if travelling else "build",
                        commander_iid=site["commander"],
                        args={"destination": path[1]} if travelling else {"building": "lab"},
                        # A funded recruitment prerequisite is a reserved duty,
                        # not an optional zero-payoff bid. The mission pool's
                        # existing unvalued-duty contract preserves its travel.
                        valuation=None if site.get("required_recruitment_prerequisite") else V.value(
                            ctx,
                            site["value"],
                            "knowledge",
                            site["basis"],
                            turns=max(1, site["horizon"]),
                            changes={"research": site["research_gain"]},
                        ),
                    )
                )
                committed.add(site["commander"])
                pending_labs.add(site["province"])
        ctx.features["site_search_graph_candidates"] = []
        reserved_searches = {}
        used = {
            "search_travel": 0,
            "return_to_lab": 0,
            "research": 0,
            "site_search": 0,
            "idle": 0,
            "committed": 0,
        }
        # The catalogued summoned combatants we own right now, by instance id. Read from
        # `configs/combatant_packages.yaml` and `configs/magic_strategy_graphs.yaml`
        # (agent/beliefs/summon_engagement.high_value_summons) -- never a name list, so a
        # summon added to either catalog is covered with no change here.
        from dominions.agent.lanes.military import summon_combatant_ids

        combat_summons = summon_combatant_ids(obs)
        ctx.features["combat_summons_withheld_from_research"] = {
            "turn": obs.turn, "commanders": sorted(combat_summons),
            "withheld_uses": list(UTILITY_CASTER_USES),
            "basis": "catalogued summoned combatant chassis; laboratory uses removed from the "
                     "mage menu so the offensive uses decide (user direction 2026-09-16)",
        }
        for mage in mages:
            iid = mage["instance_id"]
            if orderable is not None and iid not in orderable:
                used["committed"] += 1
                trace.append(Reason("skipped", {"mage": iid}, "not in this turn's orders file"))
                continue
            if iid in committed:
                used["committed"] += 1
                trace.append(
                    Reason(
                        "skipped",
                        {"mage": iid, "name": mage["name"]},
                        "another lane already gave this commander an order",
                    )
                )
                continue
            from dominions.agent.tactics import mage_search

            payoffs = {}
            for row in store.read("belief_province_value", turn=obs.turn):
                components = json.loads(row.get("components") or "{}")
                site = components.get("magic_site_potential") or {}
                if "value_gold" in site:
                    payoffs[row["province"]] = float(site["value_gold"])
            planning_attempts = {pid: dict(paths) for pid, paths in attempts.items()}
            for pid, paths in reserved_searches.items():
                coverage = planning_attempts.setdefault(pid, {})
                for path, level in paths.items():
                    coverage[path] = max(coverage.get(path, 0), level)
            search_details = {}
            payoffs = self.search_payoffs(
                obs, json.loads(mage["paths"] or "{}"), planning_attempts, site_facts,
                table=site_table, fallback=payoffs, parameters=self.site_search_parameters, details=search_details,
            )
            ctx.features["site_search_payoffs"] = payoffs
            options = self._value(mage, gems, ctx, research_gold=research_gold)
            if mage["province"] in pending_labs:
                paths = json.loads(mage["paths"] or "{}")
                points = max(
                    1,
                    5
                    + 2 * sum(level for path, level in paths.items() if path != "H")
                    + (mage.get("research_bonus") or 0),
                )
                horizon = max(1, self.recruitment_research_turns)
                payoff = points * research_gold * (horizon - 1) / horizon
                options.append(
                    (
                        "await_lab",
                        payoff,
                        ProposedOrder(
                            method="set_map_order",
                            commander_iid=iid,
                            args={"order_code": 0, "arg": 0},
                            valuation=V.value(
                                ctx,
                                payoff,
                                "knowledge",
                                "wait for funded local lab; estimated research return, completion unconfirmed",
                                turns=1,
                            ),
                        ),
                    )
                )
            from dominions.agent.site_search_strategy import income_value

            def delayed_search_value(target, delay):
                if target in search_details:
                    return income_value(search_details[target]['discovery'], obs.turn, delay=delay,
                                        parameters=self.site_search_parameters)['gross_value']
                return payoffs.get(target, self.site_search_gold * self.site_search_chance)

            journeys = mage_search.proposals(
                obs.provinces,
                obs.nation_id,
                mage,
                json.loads(mage["paths"] or "{}"),
                planning_attempts,
                payoffs,
                self.site_search_gold * self.site_search_chance,
                reserved=(),
                threats=ctx.features.get("threats") or (),
                max_travel=self.site_search_parameters['max_travel'],
                max_stops=self.site_search_parameters['max_stops'],
                beam_width=self.site_search_parameters['beam_width'],
                payoff_at_delay=delayed_search_value,
            )
            ctx.features.setdefault('site_search_graph_candidates', []).append({
                'turn': obs.turn, 'mage': iid, 'province': mage['province'],
                'local_value': payoffs.get(mage['province']), 'income_estimates': search_details,
                'tours': journeys[:self.site_search_parameters['beam_width']],
                'stages': ['evaluate', 'travel', 'search', 'verify', 'replan_or_return'],
                'scope': 'current candidate plans; only selected next action is submitted'})
            if journeys:
                from dominions.agent import value as V

                journey = journeys[0]
                options.append(
                    (
                        "search_travel",
                        journey["value_per_turn"],
                        ProposedOrder(
                            method="move", commander_iid=iid, args={"destination": journey["hop"]},
                            valuation=V.value(ctx, journey["value_per_turn"], "knowledge",
                                f"search travel toward {journey['target']}: expected payoff per mage turn "
                                f"over {journey['mage_turns']} travel/search/return turns; uncalibrated",
                                turns=1, changes={}),
                        ),
                    )
                )
                trace.append(
                    Reason(
                        "search excursion",
                        {"mage": iid, **journey},
                        "compare payoff per mage turn, including return to lab, with research",
                    )
                )
            if not mage["has_lab"]:
                back = mage_search.return_to_lab(
                    obs.provinces,
                    obs.nation_id,
                    mage["province"],
                    threats=ctx.features.get("threats") or (),
                )
                if back:
                    from dominions.agent import value as V

                    research = max(
                        1,
                        5
                        + 2
                        * sum(
                            level
                            for path, level in json.loads(mage["paths"] or "{}").items()
                            if path != "H"
                        )
                        + (mage.get("research_bonus") or 0),
                    )
                    options.append(
                        (
                            "return_to_lab",
                            research * research_gold / len(back),
                            ProposedOrder(
                                method="move", commander_iid=iid, args={"destination": back[1]},
                                valuation=V.value(ctx, research * research_gold / len(back),
                                    "knowledge", f"return to lab {back[-1]}: one research turn amortized "
                                    f"over {len(back) - 1} travel turns plus research; uncalibrated",
                                    turns=1, changes={}),
                            ),
                        )
                    )
            if iid in combat_summons:
                # A GEM-BOUGHT COMBATANT IS NOT A RESEARCHER (user direction 2026-09-16:
                # "exclude Troll King from research as a test so they are used offensively.
                # Same with Golems and Iron Angels"). A Troll King costs 65 earth gems and
                # carries one Nature path; priced as a mage his best turn is always the
                # laboratory, because research is a guaranteed payoff and a march is not.
                # Measured on the finished v12-round8 batch: the high-value summons were
                # alive for 599 commander-turns and carried a military-lane order or an
                # attack-mission seat on 44 of them. Removing the lab from their menu leaves
                # only the uses that put the body to work -- a ritual, forging, and the
                # combatant travel `deployment_orders` adds below. If none of those
                # is legal this turn the mage falls to the existing `best is None` branch:
                # NO ORDER IS SUBMITTED and it is counted `idle`, so the commander holds on
                # the explicit defend the rebuilt orders file already writes. That is a real
                # stated fallback, not a silent second route back to the lab.
                withheld = [name for name, _, _ in options if name in UTILITY_CASTER_USES]
                options = [o for o in options if o[0] not in UTILITY_CASTER_USES]
                if withheld:
                    trace.append(Reason(
                        "combatant withheld from research",
                        {"mage": iid, "name": mage["name"], "type_id": mage.get("type_id"),
                         "withheld": withheld},
                        "a catalogued summoned combatant is bought with gems to fight; the "
                        "laboratory and prospecting uses are removed from its menu so the "
                        "offensive uses decide"))
            best = max(options, key=lambda o: o[1]) if options else None
            trace.append(
                Reason(
                    "mage",
                    {
                        "mage": iid,
                        "name": mage["name"],
                        "paths": mage["paths"],
                        "lab": bool(mage["has_lab"]),
                    },
                    {name: round(value, 1) for name, value, _ in options},
                    weight=best[1] if best else 0.0,
                )
            )
            if best is None:
                used["idle"] += 1
                continue
            name, value, order = best
            used[name] = used.get(name, 0) + 1
            if order is not None:
                orders.append(order)
                if name == "search_travel":
                    for target in journeys[0]['targets']:
                        coverage = reserved_searches.setdefault(target, {})
                        for path, level in json.loads(mage['paths'] or '{}').items():
                            coverage[path] = max(coverage.get(path, 0), level)
                if name == "site_search":
                    known = attempts.setdefault(mage["province"], {})
                    for path, level in json.loads(mage["paths"] or "{}").items():
                        known[path] = max(known.get(path, 0), level)
        if gems is None:
            trace.append(
                Reason(
                    "gems unknown",
                    None,
                    "generic gem budget unavailable; verified research-item recipes "
                    "check current path-specific stock separately",
                )
            )
        from dominions.agent.booster_pipeline import (
            SOLDIERS_OF_STEEL,
            bootstrap_target_spell,
        )
        from dominions.agent.booster_pipeline import (
            choice as booster_choice,
        )
        from dominions.agent.hammer_pipeline import choice as hammer_choice
        from dominions.agent.magic_research_agenda import has_research_goal
        from dominions.agent.research_equipment import allocations, forge_portfolio

        equipment_demand = has_research_goal(
            obs, self.research_milestones,
            gamedata_db=self.gamedata_db or ctx.features.get('gamedata_db'))
        research_points_by_mage = {
            mage['instance_id']: max(1, 5 + 2 * sum(
                level for path, level in json.loads(mage['paths'] or '{}').items()
                if path != 'H') + (mage.get('research_bonus') or 0))
            for mage in mages}
        # Rituals and forging draw from the same gem ledger.  Do not reserve a
        # booster before ritual selection: ritual portfolio may consume that
        # researcher, so every forge/booster quote is made against the final
        # remaining order set.
        if not equipment_demand:
            trace.append(Reason('research equipment stopping rule', obs.turn,
                                'no usable unmet research objective; allocate existing gear only'))
        from dominions.agent.ritual_investment import choice as ritual_choice

        shared_gems = dict((obs.nation_state or {}).get('gem_stock_by_path') or {})
        from dominions.agent.combat_gem_support import gem_support_orders
        from dominions.agent.magic_research_agenda import objectives as combat_objectives
        military = ctx.lane_results.get(Lane.MILITARY)
        departing = {o.commander_iid for o in military.chosen_orders() if o.method == 'move'} if military else set()
        support_ids = sorted(departing & {m['instance_id'] for m in mages})
        # THE COUNTER IS OFFERED THE GEMS FIRST. `gem_support_orders` funds the FIRST
        # legal gem-cost spell in this list, and in agenda order that is Summon Lesser
        # Earth Elemental (949, 1 earth gem, Earth 1, Conjuration 3) -- reachable many
        # turns before Curse of Stones (815, 3 gems, Earth 3, Alteration 4). So a
        # departing Master Smith was handed one gem for an elemental and never the three
        # the battlefield-wide counter needs, and `combat_magic_plans.variants` drops a
        # caster who is not carrying the gems: the death-stack script could not have
        # fired in a real game however large the enemy. A declared battle-defining
        # counter (an objective carrying `min_enemy_force`) is now asked for first; the
        # rest of the agenda keeps its order behind it, and an unreached counter still
        # falls through to the elemental.
        combat_specs = [spec for spec in combat_objectives(obs.nation_id)
                        if spec.get('kind') == 'combat' and spec.get('spell_id')]
        spell_ids = [int(spec['spell_id']) for spec in combat_specs
                     if int(spec.get('min_enemy_force', 0))]
        spell_ids += [int(spec['spell_id']) for spec in combat_specs
                      if not int(spec.get('min_enemy_force', 0))]
        # Prepare at least one legal gem-cost cast for departing support mages.
        # Further casts require script-specific demand rather than stockpiling.
        troop_total = max(1, sum(not u.get('is_commander') and not u.get('is_mount')
                                for u in obs.units if u.get('nation') == obs.nation_id))
        gem_orders = gem_support_orders(obs, support_ids, spell_ids,
            gamedata_db=self.gamedata_db or ctx.features.get('gamedata_db'),
            troops_per_cast=troop_total, reserve=0) if support_ids and (self.gamedata_db or ctx.features.get('gamedata_db')) else []
        for gem_order in gem_orders:
            reservation = gem_order.valuation['reservation']
            for path, amount in reservation['costs_by_path'].items():
                shared_gems[path] -= amount
            gem_order.valuation = V.value(ctx, 1., 'force', 'Supply researched spell to departing combat mage', turns=0)
            orders.append(gem_order)
            trace.append(Reason('combat gem supply', reservation, 'native transfer required; casting not assumed'))
        # A CASTABLE GLOBAL HAS FIRST CLAIM ON ITS CASTER'S MONTH.  A global
        # enchantment is bought once per world and needs one commander who is
        # both in a protected lab and at the required path level -- in MA Ulm,
        # normally just the pretender in his Earth Boots.  The ritual stages
        # below take the first research order they find, so in four finished
        # campaigns that one caster spent his month on a site search and the
        # global selector, hundreds of lines later, refused the cast with "its
        # caster holds no research order to convert into the cast": 72 turns of
        # it (v12-round11 g000 41, g002 6, v12-round15 g000 25) with 95-101
        # Earth gems banked against a 70-gem cast price.  Exactly one global was
        # cast in 34 stored games, in the one game of the five with an E5
        # pretender where nothing took his order.  The claim is the SAME
        # selector asked earlier, so
        # it exists only on a turn every gate -- research, demand, price, path,
        # lab and stock -- has already cleared.  Its derived demand is stored
        # and reused by the portfolio below, so the pricing runs once a turn.
        global_claim: set = set()
        claim_db = self.gamedata_db or ctx.features.get('gamedata_db')
        from copy import copy as _copy
        from pathlib import Path as _ClaimPath

        from dominions.agent.gem_investment import current_path_price
        from omegaconf import OmegaConf as _Conf
        if claim_db:
            from dominions.agent.global_rituals import derive_demand as global_demand
            from dominions.agent.global_rituals import reserved_casters as global_claim_of
            claim_price = (ctx.features.get('gem_prices_by_path') or {}).get(
                'earth') or current_path_price(
                    obs.nation_state or {}, 'earth', 40,
                    _Conf.to_container(_Conf.load(
                        _ClaimPath(__file__).resolve().parents[2]
                        / 'configs/ritual_investments.yaml'), resolve=True))
            claim_obs = _copy(obs)
            claim_obs.nation_state = dict(obs.nation_state or {},
                                          gem_stock_by_path=dict(shared_gems))
            claim_demand = global_demand(claim_obs, ctx, orders=orders,
                                         gem_price=claim_price)
            ctx.features['global_ritual_demand'] = claim_demand
            global_claim = global_claim_of(
                claim_obs, ctx, demand=claim_demand, gem_price=claim_price,
                global_slots=(obs.nation_state or {}).get('global_slots'),
                orders=orders)
            if global_claim:
                trace.append(Reason(
                    'global enchantment caster reserved',
                    {'casters': sorted(global_claim), 'gem_price': claim_price},
                    'a castable global is bought once per world; a site search is '
                    're-orderable next turn'))
        # A CASTABLE SUMMON RITUAL HAS THE SAME FIRST CLAIM, FOR THE SAME
        # REASON.  The site search is not competing with the whole lab: its own
        # spells need Astral (Acashic Record 2, Acashic Knowledge 3), and in MA
        # Ulm the pretender is the ONLY commander with any Astral at all.  He
        # is also the only commander who reaches Earth 4, which is what Troll
        # King's Court asks for, and Earth 5 with Astral 2, which is what
        # Contact Iron Angel asks for.  So every high-path ritual this nation
        # owns contends for one month, and the site search takes it first.
        # Counting only turns on which Troll King's Court was really castable
        # (Conjuration 6 and 65 Earth gems in the bank): v12-round10/g000 54 of
        # 54 castable turns held by the site search and 0 casts, v12-round11
        # g000 48 of 54 and 0 casts, g001 23 of 27 and 0, g002 16 of 16 and 0 --
        # against g003, 0 of 11 held, which cast it on turn 44.  Same selector,
        # asked earlier; the catalogue and the base gem prices it needs are
        # computed here once and reused by the portfolio below.
        summon_claim: set = set()
        package_profiles, rejected_profiles = ([], [])
        # What we ALREADY own of each summoned chassis, and whether any of it has ever
        # been lost. Without this the comparative selector had no memory at all: it read
        # the destination province's soldier count and nothing else, so it went on buying
        # the same cheap batch while a reserve that had never fought stood behind it.
        from dominions.agent.summon_selection import idle_reserves

        summon_reserve = idle_reserves(store, obs.turn)
        if summon_reserve:
            ctx.features['summon_reserve'] = {'turn': obs.turn, 'by_type': summon_reserve,
                                              'basis': 'belief_army_composition history'}
        # A flat 40 gold per gem priced an idle 850-gem stockpile exactly like a
        # scarce one, so nothing could ever clear the bar.  Use the existing
        # marginal price: surplus beyond the funding window is genuinely cheaper.
        # Computed here because the summon claim prices against it too; the
        # contingency ledger below still releases a surplus path afterwards.
        gem_price_config = _Conf.to_container(_Conf.load(
            _ClaimPath(__file__).resolve().parents[2]
            / 'configs/ritual_investments.yaml'), resolve=True)
        gem_prices = ctx.features.get('gem_prices_by_path') or {
            path: current_path_price(obs.nation_state or {}, path, 40,
                                     gem_price_config)
            for path in ('fire', 'air', 'water', 'earth', 'astral', 'death',
                         'nature', 'glamour', 'blood', 'holy')}
        if claim_db:
            from dominions.agent.ritual_profile_pipeline import (
                build_leadership_evidence as claim_leadership,
            )
            from dominions.agent.ritual_profile_pipeline import (
                reserved_casters as summon_claim_of,
            )
            from dominions.agent.summon_selection import merged_profiles, priority_policy
            # BOTH ritual catalogues compete.  Reading only combatant_packages
            # left every summon declared solely in magic_strategy_graphs.yaml
            # unreachable, which looked like an absence of demand rather than an
            # absence of a candidate.
            package_profiles, rejected_profiles = merged_profiles(
                obs.nation_id, gamedata_db=claim_db)
            summon_obs = _copy(obs)
            summon_obs.nation_state = dict(obs.nation_state or {},
                                           gem_stock_by_path=dict(shared_gems))
            claim_evidence = claim_leadership(
                obs, orders, ctx.features.get('recruitment_leadership'),
                led_squads=ctx.features.get('led_squads'))
            if claim_evidence is not None:
                summon_obs.nation_state['leadership_evidence'] = claim_evidence
            summon_claim = summon_claim_of(
                summon_obs, orders, gamedata_db=claim_db,
                profiles=package_profiles,
                trajectory=ctx.features.get('trajectory') or {},
                unit_values=ctx.features.get('unit_value') or {},
                research_gold=self.research_point_gold,
                priority=priority_policy(summon_obs, reserve=summon_reserve),
                gem_prices_by_path=gem_prices,
                refused_casts=ctx.features.get('refused_casts') or ())
            if summon_claim:
                trace.append(Reason(
                    'summon ritual caster reserved',
                    {'casters': sorted(summon_claim)},
                    'a funded summon spends gems this turn; a site search is '
                    're-orderable next turn'))
        ctx.features['summon_catalogue'] = {
            'turn': obs.turn, 'considered': [p['id'] for p in package_profiles],
            'refused': rejected_profiles,
            'basis': 'merged combatant_packages + magic_strategy_graphs ritual catalogue'}
        # One claim set: every commander a real, priced, castable ritual needs
        # this turn.  One commander wide per claim, not a stand-down.
        claimed_casters = global_claim | summon_claim
        # Remote site-search (Acashic Record/Knowledge) grows the SAME gem
        # income every other ritual in this lane depends on, so it is tried
        # BEFORE the pure-reconnaissance scry below, using the same ledger.
        # Favored naturally, not by a hardcoded early-game cutoff: the backlog
        # of unscouted owned provinces is largest early, so the greedy loop
        # front-loads the benefit on its own.
        from pathlib import Path as _Path

        from dominions.agent.site_search_ritual import candidate as site_search_ritual
        from omegaconf import OmegaConf as _OmegaConf
        site_search_config = _OmegaConf.to_container(_OmegaConf.load(
            _Path(__file__).resolve().parents[2] / 'configs/site_search_rituals.yaml'), resolve=True)
        planned_site_search_targets = set()
        site_searches_this_turn = 0
        while (site_search_config.get('enabled') is True
               and site_searches_this_turn < site_search_config.get('max_casts_per_turn', 3)
               and shared_gems.get('astral', 0) > 0):
            found = site_search_ritual(
                obs, ctx, orders,
                gamedata_db=self.gamedata_db or ctx.features.get('gamedata_db'),
                excluded_targets=planned_site_search_targets,
                excluded_casters=claimed_casters)
            if found is None or shared_gems.get('astral', 0) < found['gem_cost']:
                break
            orders.remove(found['replaces'])
            shared_gems['astral'] -= found['gem_cost']
            planned_site_search_targets.add(found['target'])
            site_searches_this_turn += 1
            used['research'] -= 1
            used['ritual'] = used.get('ritual', 0) + 1
            found['order'].valuation = V.value(
                ctx, 1., 'knowledge',
                f"remote site-search ritual (spell {found['spell_id']}) on province {found['target']}",
                turns=0)
            orders.append(found['order'])
            trace.append(Reason('remote site-search ritual', found,
                                f"target {found['target']} lacks current scout intelligence"))
        # A targeted scry competes for the same researcher and gem ledger as all
        # other rituals. Range uses the live reciprocal decoded map and the
        # native UI's explicit maximum 7 (samples 0..5 matched exactly).
        from dominions.agent.astral_scouting import candidate as astral_scout
        from dominions.agent.astral_scouting import policy as astral_policy
        scry_levers = astral_policy()
        planned_scry_targets = set()
        scry_refusals: list[dict] = []
        scries_this_turn = 0
        while (shared_gems.get('astral', 0) >= 2
               and scries_this_turn < int(scry_levers['max_casts_per_turn'])):
            scry = astral_scout(
                obs, ctx, orders,
                gamedata_db=self.gamedata_db or ctx.features.get('gamedata_db'),
                excluded_targets=planned_scry_targets,
                excluded_casters=claimed_casters,
                store=store, levers=scry_levers, refusals=scry_refusals)
            if scry is None or shared_gems.get('astral', 0) < scry['gem_cost']:
                break
            scries_this_turn += 1
            orders.remove(scry['replaces'])
            shared_gems['astral'] -= scry['gem_cost']
            planned_scry_targets.add(scry['target'])
            used['research'] -= 1
            used['ritual'] = used.get('ritual', 0) + 1
            scry['order'].valuation = V.value(
                ctx, 1., 'knowledge',
                f"Astral Projection on intended province {scry['target']}", turns=0)
            orders.append(scry['order'])
            trace.append(Reason('astral reconnaissance', scry['range_evidence'],
                                f"target {scry['target']} lacks current scout intelligence"))
        # Every look the three-condition gate turned away, with its reason, so a
        # run can count the pearls saved (arena/campaign_autopsy.py).
        ctx.features['astral_scouting'] = {
            'turn': obs.turn, 'cast': sorted(planned_scry_targets),
            'refused': scry_refusals, 'levers': scry_levers,
        }
        for refusal in scry_refusals:
            trace.append(Reason('astral reconnaissance refused', refusal, refusal['reason']))
        # Graph-declared summon packages use the same post-legacy gem ledger.
        # The package adapter derives one missing combatant from this turn's
        # trajectory/field army and requires a current unit-value entry; it
        # does not fabricate a future army or reuse a caster order.  The
        # catalogue itself was already read for the caster claim above, so it
        # is reused here rather than read a second time.
        from copy import copy, deepcopy

        from dominions.agent.ritual_profile_pipeline import portfolio as profile_portfolio
        profile_db = self.gamedata_db or ctx.features.get('gamedata_db')
        # Reserve a current mission's forge prerequisite before profile summons
        # inspect the research orders.  A lower-path summon can otherwise
        # consume the sole E3 mage and make the forge stage unreachable.
        # Treasury equips are free parallel actions: their research order stays
        # visible and a same-turn native ritual remains eligible.
        from dominions.agent.booster_chain import _milestone_catalog, booster_portfolio
        mission = (ctx.features.get('trajectory') or {}).get('throne_objective')
        supported_milestones = tuple(_milestone_catalog())
        # mission['utility'] is strategy.py's own policy score ("policy utility, not
        # probability"; typically single digits to a few tens) -- comparing it directly
        # against a gold-priced acquisition cost (thousands of gold) meant this request
        # could never be funded regardless of how rich the game got. Price the actual
        # throne province in gold instead, the same belief_province_value lookup already
        # used elsewhere in this function (see the site-search payoff loop above).
        mission_province_gold = None
        if mission and store is not None:
            target_province = mission.get('province')
            for row in store.read('belief_province_value', turn=obs.turn):
                if row.get('province') == target_province:
                    value = row.get('value_gold')
                    if isinstance(value, (int, float)):
                        mission_province_gold = float(value)
                    break
        chain_requests = [
            {'milestone': milestone, 'gross_value': mission_province_gold}
            for milestone in supported_milestones
        ] if mission and mission_province_gold is not None and mission_province_gold > 0 else []
        chain_obs = copy(obs)
        chain_treasury = dict((obs.nation_state or {}).get('item_treasury') or {})
        chain_items = list(chain_treasury.get('items') or [])
        chain_treasury['items'] = chain_items
        # The Astral bootstrap compares the Master Smith against every other
        # caster we could own, so it needs this turn's independent commander
        # offers as well as the observed casters.
        chain_obs.nation_state = dict(obs.nation_state or {},
            gem_stock_by_path=dict(shared_gems), item_treasury=chain_treasury,
            province_commanders=ctx.features.get('province_commanders'))
        chains = booster_portfolio(
            chain_obs,
            [o for o in orders if o.method == 'set_map_order' and o.args.get('order_code') == 4],
            gamedata_db=profile_db, requests=chain_requests
        ) if profile_db and chain_requests else {}
        projected_equips = []
        ctx.features['summon_booster_portfolio'] = {
            'turn': obs.turn, 'blockers': chains.get('blockers', []),
            'throne_objective': mission, 'pre_profile': True,
        }
        for investment in chains.get('investments', []):
            prior = investment['replaces']
            payment = investment['basis']['costs_by_path']
            if prior not in orders or any(shared_gems.get(p, 0) < n for p, n in payment.items()):
                continue
            for path, amount in payment.items():
                shared_gems[path] -= amount
            if investment['order'].method == 'forge_item':
                orders.remove(prior)
                used['research'] -= 1
                used['forge'] = used.get('forge', 0) + 1
            elif investment['basis'].get('stage') == 'empower':
                orders.remove(prior)
                used['research'] -= 1
                used['empowerment'] = used.get('empowerment', 0) + 1
            elif investment['order'].method == 'equip_commander_item':
                used['equip'] = used.get('equip', 0) + 1
                projected_equips.append((
                    int(investment['order'].commander_iid),
                    int(investment['order'].args['item_id']),
                    int(investment['order'].args['slot']),
                ))
            investment['order'].valuation = V.value(
                ctx, investment['net_gain'], 'force',
                ('Treasury equip is a free parallel action; native same-turn '
                 'ritual remains eligible' if investment['order'].method == 'equip_commander_item'
                 else 'Paid path prerequisite reserved before summon profile selection; reobserve before casting'),
                turns=0 if investment['order'].method == 'equip_commander_item' else 1)
            orders.append(investment['order'])
            trace.append(Reason('summon booster prerequisite', investment['basis'], investment['net_gain']))
        profile_obs = copy(obs)
        # A scheduled equip from observed treasury is safe to project into
        # this turn's copied observation.  Forged outputs are deliberately
        # excluded and require a later native observation.
        if projected_equips:
            profile_obs.units = deepcopy(obs.units)
            by_id = {int(unit.get('instance_id')): unit for unit in profile_obs.units
                     if unit.get('instance_id') is not None}
            for recipient, item_id, slot in projected_equips:
                unit = by_id.get(recipient)
                if unit is None:
                    continue
                inventory = unit.setdefault('combat_inventory', {})
                items_by_slot = dict(inventory.get('items_by_slot') or {})
                items_by_slot[slot] = item_id
                inventory['items_by_slot'] = items_by_slot
        profile_obs.nation_state = dict(obs.nation_state or {},
                                        gem_stock_by_path=dict(shared_gems))
        from dominions.agent.ritual_profile_pipeline import build_leadership_evidence
        leadership_evidence = build_leadership_evidence(
            obs, orders, ctx.features.get('recruitment_leadership'),
            led_squads=ctx.features.get('led_squads'),
        )
        if leadership_evidence is not None:
            profile_obs.nation_state['leadership_evidence'] = leadership_evidence
        # ``gem_price_config`` and the base ``gem_prices`` were computed once
        # above, where the summon caster claim priced against them.
        # Three finished campaigns spent Earth and nothing else: Death, Nature
        # and Blood piles grew all game, were never drawn on, and said nothing
        # about why.  The contingency ledger prices a genuinely surplus path
        # against measured catalogue demand instead of the income proxy, and
        # makes a currency with NO castable ritual refuse out loud every turn.
        gem_contingencies = None
        if profile_db:
            from dominions.agent import gem_spend_contingency as GSC
            gem_contingencies = GSC.ledger(profile_obs, gamedata_db=profile_db)
            gem_prices = GSC.released_prices(
                gem_prices, gem_contingencies,
                minimum_price_fraction=gem_price_config.get('minimum_price_fraction', 0.0))
            for record in gem_contingencies['fired']:
                trace.append(Reason(f"gem spend contingency {record['contingency']}", record, 0.0))
            for blocker in gem_contingencies.get('blockers') or ():
                trace.append(Reason('gem spend contingency blocked', {'blocker': blocker}, 0.0))
            # Alchemy is a real transaction now (formats/gem_treasury.convert,
            # host-verified), so a fired conversion is ORDERED, not just named --
            # and the stock every ritual below is priced against moves with it.
            for order in GSC.alchemy_orders(gem_contingencies):
                orders.append(order)
                spent, gained = order.args['source'], order.args['target']
                shared_gems[spent] = shared_gems.get(spent, 0) - order.args['gems']
                shared_gems[gained] = (shared_gems.get(gained, 0)
                                       + order.args['gems'] // GSC.ALCHEMY_RATE)
                trace.append(Reason('alchemy ordered', order.args, 0.0))
        ctx.features['gem_spend_contingency'] = gem_contingencies
        ctx.features['gem_prices_by_path'] = gem_prices
        from dominions.agent.summon_selection import priority_policy
        profile_rituals = profile_portfolio(
            profile_obs, orders, gamedata_db=profile_db,
            profiles=package_profiles,
            trajectory=ctx.features.get('trajectory') or {},
            unit_values=ctx.features.get('unit_value') or {},
            research_gold=self.research_point_gold,
            priority=priority_policy(profile_obs, reserve=summon_reserve),
            gem_prices_by_path=gem_prices,
            refused_casts=ctx.features.get('refused_casts') or ()) if profile_db else []
        # HOLD the gems a nearly-researched global will want.  A summon is
        # available every turn; a global's unlock turn comes once, and spending
        # the pile the turn before it lands buys nothing back for ten turns
        # (v12-round8 g003, turns 105-116).  The hold applies ONLY to summons,
        # which are always re-orderable: the global portfolio below still sees
        # the whole pile, so a global that is castable NOW is never starved by a
        # reservation made for a global that is not.
        unlock_reserve = dict((gem_contingencies or {}).get('reserve') or {})
        for path, held in unlock_reserve.items():
            trace.append(Reason('gems held for a near-term unlock',
                                {'path': path, 'gems': held,
                                 'for': ((gem_contingencies['paths'].get(path) or {})
                                         .get('unlock_reserved_for'))}, 0.0))
        # THE COMBAT GEM FLOOR, on top of any unlock hold: a fixed, absolute number of
        # gems a summon may never spend, so the battle-defining scripts are never left
        # unfundable by ordinary ritual spending (user ruling 2026-09-16, and
        # `combat_magic_plans.battlefield_reserve` for the measurement). The two demands
        # are different demands, so they add rather than replace one another.
        combat_db = self.gamedata_db or ctx.features.get('gamedata_db')
        if combat_db:
            from dominions.agent.combat_magic_plans import battlefield_reserve

            combat_floor = battlefield_reserve(combat_db, obs.nation_id)
            for path, held in combat_floor.items():
                unlock_reserve[path] = unlock_reserve.get(path, 0) + held
                trace.append(Reason('gems held for the battle-defining scripts',
                                    {'path': path, 'gems': held,
                                     'stock': shared_gems.get(path)},
                                    'fixed floor: one cast of each declared '
                                    'battlefield-wide counter', 0.0))
            ctx.features['combat_gem_floor'] = {
                'turn': obs.turn, 'floor': combat_floor,
                'basis': 'one cast of each agenda objective carrying min_enemy_force, '
                         'priced from the rules database'}
        for investment in profile_rituals:
            payment_path = investment['basis'].get('gem_path')
            payment = int(investment['basis'].get('gem_cost', 0) or 0)
            prior = investment['replaces']
            spendable = (shared_gems.get(payment_path, 0)
                         - unlock_reserve.get(payment_path, 0)) if payment_path else 0
            if prior not in orders or not payment_path or spendable < payment:
                continue
            shared_gems[payment_path] -= payment
            orders.remove(prior)
            used['research'] -= 1
            used['ritual'] = used.get('ritual', 0) + 1
            investment['order'].valuation = V.value(
                ctx, investment['net_gain'], 'force',
                'Native graph summon for current army demand', turns=0)
            orders.append(investment['order'])
            trace.append(Reason('graph summon ritual', investment['basis'], investment['net_gain']))

        # STANDING STRATEGY-GRAPH ENTRY (configs/gate_closing_items.yaml).
        # An item that CLOSES a known path gate is not an ordinary purchase: it
        # is the difference between a whole catalogue of objectives being
        # reachable and none of them being reachable.  Our Earth-4 god needs
        # exactly one pair of Earth Boots to reach the Earth 5 every catalogued
        # global asks for, and in v12-round8/g003 that pair was never forged in
        # 125 turns while the queue bought research trinkets and combat gear.
        # So gate closure bids for a mage and gems BEFORE combat kits, research
        # equipment and the ordinary booster do -- but only ever at a positive
        # priced net gain, which the module refuses to fabricate.
        from dominions.agent.gate_closing_items import candidates as gate_closures
        gate_obs = copy(obs)
        gate_obs.nation_state = dict(obs.nation_state or {},
                                     gem_stock_by_path=dict(shared_gems))
        gate_refusals: list = []
        gate_investments = gate_closures(
            gate_obs, ctx, orders, gamedata_db=profile_db,
            gem_price=gem_prices.get('earth', 40),
            refusals=gate_refusals) if profile_db else []
        gate_taken = []
        for investment in gate_investments:
            prior = investment['replaces']
            payment = investment['basis']['costs_by_path']
            if prior is not None and prior not in orders:
                continue
            if any(shared_gems.get(path, 0) < amount for path, amount in payment.items()):
                continue
            if any(t['basis']['recipient_iid'] == investment['basis']['recipient_iid']
                   or (prior is not None and t['replaces'] is prior) for t in gate_taken):
                continue
            for path, amount in payment.items():
                shared_gems[path] -= amount
            if prior is not None:
                orders.remove(prior)
                used['research'] -= 1
                used['forge'] = used.get('forge', 0) + 1
            else:
                used['equip'] = used.get('equip', 0) + 1
            investment['order'].valuation = V.value(
                ctx, investment['net_gain'], 'force',
                'Standing gate closure: one item opens a catalogued objective',
                turns=0 if prior is None else 1)
            orders.append(investment['order'])
            gate_taken.append(investment)
            trace.append(Reason('path gate closure', investment['basis'],
                                investment['net_gain']))
        ctx.features['gate_closing_items'] = {
            'turn': obs.turn,
            'selected': [i['basis'] for i in gate_taken],
            'refusals': gate_refusals,
            'basis': 'declared standing priority; net gain priced against the '
                     'unlocked objective own benefit'}
        # A standing priority that buys nothing must SAY why, every turn.  A rule
        # that only ever holds, in silence, is how the missing Earth Boots went
        # 125 turns unnoticed: the absence had to be reconstructed from the
        # orders afterwards.  One line per distinct refusal reason.
        if profile_db and not gate_taken:
            seen_reasons = set()
            for refusal in gate_refusals:
                if refusal['reason'] in seen_reasons:
                    continue
                seen_reasons.add(refusal['reason'])
                trace.append(Reason(
                    'path gate closure refused',
                    {k: v for k, v in refusal.items() if k != 'reason'},
                    refusal['reason']))

        # Global enchantments compete for the same researchers and the same gem
        # ledger.  The selector existed but nothing ever called it, which is how
        # a campaign researched every school and still cast no global at all.
        from dominions.agent.global_rituals import active_global_state
        from dominions.agent.global_rituals import portfolio as global_portfolio
        globals_obs = copy(obs)
        globals_obs.nation_state = dict(obs.nation_state or {},
                                        gem_stock_by_path=dict(shared_gems))
        # The slot count is game-setup provenance (`--globals`, engine default 5), so a
        # world whose slots are all taken refuses the cast instead of paying for a
        # spell the engine would have nowhere to put.
        global_slots = (obs.nation_state or {}).get('global_slots')
        # Every gate the selector applies reports WHY it refused.  Three real
        # 200-turn games cast no global at all and said nothing about it, so the
        # reason had to be reconstructed from the orders afterwards.
        global_refusals: list = []
        global_investments = global_portfolio(
            # The demand priced when the caster claim was made, above.  Pricing
            # it twice a turn would pay for the same forge-volume scan twice and
            # could reserve a caster for a global the portfolio then refused.
            globals_obs, ctx, orders, demand=ctx.features.get('global_ritual_demand'),
            gem_price=gem_prices.get('earth', 40),
            global_slots=global_slots,
            gem_stock=dict(shared_gems),
            refusals=global_refusals) if profile_db else []
        active = active_global_state(globals_obs)
        blockers = []
        if profile_db and active is None:
            # Fail LOUD: the active-enchantment list did not decode from this turn
            # file, so the selector refuses rather than risk paying eighty gems to
            # recast a global that is already up.  Say so every turn.
            blockers.append(
                'active globals not decoded from this turn file ('
                + str((obs.nation_state or {}).get('active_globals_decode_error')
                      or 'no producer')
                + '); the selector refuses rather than read an absent field as an '
                  'empty list')
        if profile_db and global_slots is None:
            blockers.append('global slot count unknown; a world with every slot '
                            'already taken could not be told from an open one')
        ctx.features['global_ritual_portfolio'] = {
            'turn': obs.turn,
            'selected': [i['basis']['native_name'] for i in global_investments],
            'active_globals': list(active) if active is not None else None,
            'global_slots': global_slots,
            'blockers': blockers,
            'refusals': global_refusals,
            'basis': 'discounted benefit minus cast price over the survivable duration'}
        for blocker in blockers:
            trace.append(Reason('global enchantment blocked', obs.turn, blocker))
        for refusal in global_refusals:
            trace.append(Reason('global enchantment refused',
                                {k: v for k, v in refusal.items() if k != 'reason'},
                                refusal['reason']))
        for investment in global_investments:
            prior = investment['replaces']
            path = _GLOBAL_GEM_PATHS[investment['basis']['path']]
            cost = int(investment['basis']['gem_cost'])
            if prior not in orders or shared_gems.get(path, 0) < cost:
                continue
            shared_gems[path] -= cost
            orders.remove(prior)
            used['research'] -= 1
            used['ritual'] = used.get('ritual', 0) + 1
            investment['order'].valuation = V.value(
                ctx, investment['net_gain'], 'force',
                f"Global enchantment {investment['basis']['native_name']}", turns=0)
            orders.append(investment['order'])
            trace.append(Reason('global enchantment', investment['basis'], investment['net_gain']))

        # WALK THE CASTER TO THE LAB.  A global needs the path level AND a
        # fortified laboratory in ONE commander; the selector only ever looked at
        # commanders already standing in one.  Across 31 of 36 stored v12
        # campaigns the Earth-4+ caster stood outside every lab on 39% of turns and
        # nothing moved him, so a researched, funded, wanted global simply never
        # happened.  This is the mirror of `fort_lab_builders`, which walks a
        # BUILDER to a labless fort.
        if profile_db:
            from dominions.agent.global_ritual_dispatch import proposals as caster_marches
            march_report: dict = {}
            marches = caster_marches(
                globals_obs, ctx, orders,
                refusals=global_refusals, gamedata_db=profile_db,
                research_gold=research_gold,
                committed=self._committed(ctx), report=march_report)
            ctx.features['global_ritual_caster_dispatch'] = march_report
            for refusal in march_report.get('refusals', ()):  # say why nobody walked
                trace.append(Reason('global caster march refused',
                                    {k: v for k, v in refusal.items() if k != 'reason'},
                                    refusal['reason']))
            for march in marches:
                prior = march['replaces']
                if prior is not None:
                    if prior not in orders:
                        continue
                    orders.remove(prior)
                    used['research'] -= 1
                march['order'].valuation = V.value(
                    ctx, march['net_gain'], 'force',
                    f"Walk {march['basis']['path']}{march['basis']['path_level']} caster to the "
                    f"laboratory in province {march['basis']['lab_province']} to cast "
                    f"{march['basis']['native_name']}", turns=march['basis']['travel_turns'])
                orders.append(march['order'])
                trace.append(Reason('global caster march', march['basis'], march['net_gain']))

        # LET THE PILE STAND STILL.  A global costs 70-80 gems of one path and is
        # bought once per world; every buyer below is re-orderable next turn and
        # costs 5-15.  Uncoordinated, the cheap buyers win by simply arriving
        # every turn, so the pile can never SAVE UP: across 29 finished v12 games
        # an average of 487 Earth gems a game went to clockwork summons, combat
        # kits and boots, and not one global was ever cast.  The selector above
        # has just reported, per spell, that the pile is the LAST remaining gate
        # (it checks stock after research, demand, price and caster), so the
        # amount it is short by is held back from everything downstream until it
        # is reached.  The hold cannot outlive its reason: any other gate closing
        # -- or the cast itself -- removes the refusal that created it.
        from dominions.agent.global_rituals import accumulation_hold
        global_hold = accumulation_hold(global_refusals)
        withheld = {}
        for path, held in global_hold.items():
            # Never below zero: the ledger downstream is read as a real stock,
            # and a negative one would price a pile that does not exist.
            withheld[path] = min(int(held), max(0, int(shared_gems.get(path, 0) or 0)))
            trace.append(Reason('gems held to reach a global cast price',
                                {'path': path, 'gems': withheld[path], 'cast_price': int(held),
                                 'stock': shared_gems.get(path)},
                                'the pile is the only gate this global still fails', 0.0))
            shared_gems[path] = shared_gems.get(path, 0) - withheld[path]
        ctx.features['global_ritual_hold'] = {
            'turn': obs.turn, 'held': dict(withheld), 'cast_price': dict(global_hold),
            'basis': 'the gem pile is the last gate a priced, researched, castable '
                     'global still fails; held from every re-orderable buyer below'}

        # Lower-tier fallback gets only funding left after higher summon graphs.
        # Do not spend the same Earth pool on Clockworks when a higher ritual
        # package was selected this turn.
        lower_obs = copy(obs)
        lower_obs.nation_state = dict(obs.nation_state or {}, gem_stock_by_path=dict(shared_gems))
        higher_earth = any(i['basis'].get('gem_path') == 'earth' for i in profile_rituals)
        ritual = None if higher_earth else ritual_choice(lower_obs, ctx, store, orders, research_gold=research_gold)
        if ritual is not None:
            from dominions.agent.ritual_investment import portfolio

            rituals = portfolio(lower_obs, ctx, store, orders,
                                research_gold=research_gold, first=ritual)
            for investment in rituals:
                cost = int(investment['basis'].get('gem_cost', 0) or 0)
                if shared_gems.get('earth', 0) < cost or investment['replaces'] not in orders:
                    continue
                shared_gems['earth'] -= cost
                orders.remove(investment['replaces'])
                used['research'] -= 1
                used['ritual'] = used.get('ritual', 0) + 1
                investment['order'].valuation = V.value(
                    ctx, investment['net_gain'], 'force',
                    'Clockwork reinforcement marginal investment', turns=0)
                orders.append(investment['order'])
                trace.append(Reason('ritual investment', investment['basis'], investment['net_gain']))

        # Complete actual combatant kits before buying more research equipment.
        # Each result uses the same remaining gem ledger and researcher pool.
        from dominions.agent.combat_package_pipeline import portfolio as equipment_portfolio
        kit_obs = copy(obs)
        kit_obs.nation_state = dict(obs.nation_state or {}, gem_stock_by_path=dict(shared_gems))
        kits = equipment_portfolio(kit_obs, orders, gamedata_db=profile_db,
                                   research_gold=research_gold) if profile_db else {}
        ctx.features['combat_packages'] = {'turn': obs.turn, **kits}
        for investment in kits.get('investments', []):
            investment['basis']['throne_objective'] = (ctx.features.get('trajectory') or {}).get('throne_objective')
            investment['basis']['objective_provinces'] = (ctx.features.get('trajectory') or {}).get('goal_provinces', [])
            prior = investment['replaces']
            payment = investment['basis']['costs_by_path']
            if prior is not None and prior not in orders:
                continue
            if any(shared_gems.get(path, 0) < amount for path, amount in payment.items()):
                continue
            for path, amount in payment.items():
                shared_gems[path] -= amount
            if prior is not None:
                orders.remove(prior)
                used['research'] -= 1
                used['forge'] = used.get('forge', 0) + 1
            investment['order'].valuation = V.value(
                ctx, investment['net_gain'], 'force', 'Complete observed combatant equipment', turns=0)
            orders.append(investment['order'])
            trace.append(Reason('combat package equipment', investment['basis'], investment['net_gain']))

        from copy import copy
        forge_obs = copy(obs)
        forge_obs.nation_state = dict(obs.nation_state or {},
                                      gem_stock_by_path=dict(shared_gems))
        # Every downstream forge/equipment selector must see treasury items
        # already assigned by an order this turn as unavailable.  The native
        # writer validates the live treasury at execution; retaining the
        # original snapshot can emit a second equip for the same item.
        downstream_treasury = _treasury_after_equipment_orders(obs.nation_state, orders)
        forge_obs.nation_state = dict(forge_obs.nation_state,
                                      item_treasury=downstream_treasury)
        hammer_db = self.gamedata_db or ctx.features.get('gamedata_db')
        forge_batch = (forge_portfolio(
            forge_obs, orders,
            research_gold=research_gold,
            research_points_by_mage=research_points_by_mage,
            gamedata_db=self.gamedata_db or ctx.features.get('gamedata_db'))
            if equipment_demand else [])
        # Research equipment does not suppress a useful caster booster.
        # Quote against the resources and mage turns left by funded research gear.
        if self.gamedata_db or ctx.features.get('gamedata_db'):
            booster_obs = copy(forge_obs)
            booster_stock = dict(shared_gems)
            booster_orders = list(orders)
            for funded in forge_batch:
                for path, amount in funded['basis'].get('costs_by_path', {}).items():
                    booster_stock[path] -= amount
                if funded['replaces'] in booster_orders:
                    booster_orders.remove(funded['replaces'])
            booster_obs.nation_state = dict(forge_obs.nation_state,
                                           gem_stock_by_path=booster_stock)
            booster_target = bootstrap_target_spell(booster_obs, hammer_db) or SOLDIERS_OF_STEEL
            booster = booster_choice(
                booster_obs, booster_orders, research_gold=research_gold,
                gamedata_db=self.gamedata_db or ctx.features.get('gamedata_db'),
                target_spell=booster_target)
            if booster is not None:
                forge_batch.append(booster)
        for investment in forge_batch:
            payment = investment['basis'].get('costs_by_path') or {}
            if investment['replaces'] not in orders:
                continue
            if any(shared_gems.get(path, 0) < amount for path, amount in payment.items()):
                continue
            for path, amount in payment.items():
                shared_gems[path] -= amount
            if investment['order'].method in {'forge_item', 'move'}:
                orders.remove(investment['replaces'])
                prior_kind = ('return_to_lab' if investment['replaces'].method == 'move' else 'research')
                used[prior_kind] -= 1
                action_kind = 'forge' if investment['order'].method == 'forge_item' else 'support_travel'
                used[action_kind] = used.get(action_kind, 0) + 1
            investment['order'].valuation = V.value(ctx, investment['net_gain'], 'knowledge',
                                                    'Research equipment net investment', turns=1)
            orders.append(investment['order'])
            trace.append(Reason('research item investment', investment['basis'], investment['net_gain']))
        # Price new hammer capacity only after this turn's funded forging.
        forge_obs.nation_state = dict(forge_obs.nation_state,
                                      gem_stock_by_path=dict(shared_gems))
        hammer = (hammer_choice(forge_obs, orders, gamedata_db=hammer_db,
                                research_gold=research_gold, allow_forge=equipment_demand)
                  if hammer_db else None)
        if hammer is not None and hammer['replaces'] in orders:
            hammer_payment = hammer['basis'].get('costs_by_path') or {}
            if all(shared_gems.get(path, 0) >= amount for path, amount in hammer_payment.items()):
                for path, amount in hammer_payment.items():
                    shared_gems[path] -= amount
                if hammer['order'].method == 'forge_item':
                    orders.remove(hammer['replaces'])
                    used['research'] -= 1
                    used['forge'] = used.get('forge', 0) + 1
                hammer['order'].valuation = V.value(ctx, hammer['net_gain'], 'knowledge',
                                                    'Dwarven Hammer future forge savings', turns=1)
                orders.append(hammer['order'])
                forge_obs.nation_state = dict(forge_obs.nation_state,
                                              gem_stock_by_path=dict(shared_gems))
                trace.append(Reason('hammer acquisition', hammer['basis'], hammer['net_gain']))
        # The hold was a spending restriction for this turn's buyers, not a claim
        # that the gems are gone: hand them back so the ledger below still reports
        # the empire's real stock.
        for path, held in withheld.items():
            shared_gems[path] = shared_gems.get(path, 0) + held
        from dominions.agent.combat_package_pipeline import deployment_orders
        for investment in deployment_orders(obs, ctx, orders):
            if investment['replaces'] is not None:
                orders.remove(investment['replaces'])
                used['research'] -= 1
            investment['order'].valuation = V.value(
                ctx, investment['net_gain'], 'force',
                'Ready combatant travel toward current objective', turns=1)
            orders.append(investment['order'])
            trace.append(Reason('combatant deployment', investment['basis'], investment['net_gain']))
        equipment_orders = allocations(
            obs, orders, gamedata_db=self.gamedata_db or ctx.features.get('gamedata_db'))
        orders.extend(equipment_orders)
        if equipment_orders:
            trace.append(Reason("research equipment allocation", None,
                                {"item": 322, "recipients": [o.commander_iid for o in equipment_orders]}))
        if research_gold == 0:
            # Zero-valued research orders serve as explicit caster availability
            # while ritual/forge portfolios choose replacements.  Any left over
            # after those allocations is truly idle and must not be submitted as
            # research into a completed school.
            unused = [order for order in orders
                      if order.method == "set_map_order"
                      and order.args.get("order_code") == 4]
            for order in unused:
                orders.remove(order)
            used["research"] -= len(unused)
            used["idle"] += len(unused)
        plan = (
            f"{used['research']} researching, {used['site_search']} searching, "
            f"{used['search_travel']} traveling to search, {used['return_to_lab']} returning to lab, "
            f"{used.get('await_lab', 0)} awaiting lab, {used['idle']} idle, {used['committed']} already committed"
        ) + f"; {used.get('forge', 0)} forging, {used.get('ritual', 0)} rituals, {len(equipment_orders)} research items allocated"
        return self.result(
            Alternative(
                orders=orders,
                plan=plan,
                score=float(len(mages) - used["idle"]),
                features={"mages": len(mages), **used},
                trace=trace,
            ),
            summary=f"{len(mages)} mage(s): {plan}",
        )

    # -- valuing one mage's turn ---------------------------------------------------------
    def _value(
        self, mage: dict, gems: float | None, ctx: TurnContext | None = None,
        *, research_gold: float | None = None,
    ) -> list[tuple[str, float, ProposedOrder | None]]:
        """`[(use, gold-equivalent, the order that takes it)]` for one mage, legal uses only."""
        out: list[tuple[str, float, ProposedOrder | None]] = []
        paths = json.loads(mage["paths"] or "{}")
        research_gold = self.research_point_gold if research_gold is None else float(research_gold)
        if mage["has_lab"]:
            points = max(
                1.0,
                5.0
                + 2.0 * sum(float(level) for path, level in paths.items() if path != "H")
                + float(mage.get("research_bonus") or 0),
            )
            # Research is a REAL order (map order 4): our rebuilt file writes every commander an
            # explicit "defend" (0), which overrides the engine's default of researching in a lab.
            # The rejections that followed the first attempt were the rebuild copying run3 at a
            # stale length (fixed 2026-09-05, `reconstruct_2h.run3_length`), not the order.
            from dominions.agent import value as V

            out.append(
                (
                    "research",
                    points * research_gold,
                    ProposedOrder(
                        method="set_map_order",
                        commander_iid=mage["instance_id"],
                        args={"order_code": 4, "arg": 0},
                        valuation=V.value(
                            ctx,
                            points * research_gold,
                            "knowledge",
                            f"research {points:.0f} points at {research_gold:.0f} gold each",
                            turns=1,
                            changes={"research": points},
                        ),
                    ),
                )
            )
        attempted = (
            (ctx.features.get("site_search_attempts") or {}).get(mage.get("province"), {})
            if ctx is not None
            else {}
        )
        novel_paths = {
            path: level for path, level in paths.items() if level > attempted.get(path, 0)
        }
        if novel_paths:
            # Manual searching costs a mage turn, not gems. Missing gem-stock
            # visibility must not prohibit the action that discovers gem income.
            from dominions.agent import value as V

            payoff = max(
                0.0,
                (
                    (ctx.features.get("site_search_payoffs") or {}).get(
                        mage.get("province"), self.site_search_gold * self.site_search_chance
                    )
                    if ctx is not None
                    else self.site_search_gold * self.site_search_chance
                ),
            )
            out.append(
                (
                    "site_search",
                    payoff,
                    ProposedOrder(
                        method="set_map_order",
                        commander_iid=mage["instance_id"],
                        args={"order_code": 7, "arg": 0},
                        valuation=V.value(
                            ctx,
                            payoff,
                            "knowledge",
                            f"site search expected payoff {payoff:.1f}; estimate, not observed income",
                            turns=1,
                        ),
                    ),
                )
            )
        # Recipe candidates must carry executable, currently eligible orders.
        # Verified research forging is evaluated against selected research above;
        # a generic gem balance cannot establish recipe access or item value.
        return out

    @staticmethod
    def _search_attempts(store, turn):
        """Provisional coverage from previously applied manual search orders.

        This records attempts, not proof of discovery or full path coverage.
        More powerful searchers remain eligible; engine effect verification is
        tracked separately from whether the order writer accepted an action.
        """
        coverage = {}
        if store is None:
            return coverage
        for row in store.read("order_audit"):
            if (
                row["turn"] >= turn
                or not row.get("applied")
                or row.get("method") != "set_map_order"
            ):
                continue
            args = json.loads(row.get("args") or "{}")
            if args.get("order_code") != 7:
                continue
            candidates = store.read(
                "belief_mage", turn=row["turn"], instance_id=row.get("commander")
            )
            if not candidates:
                continue
            mage = candidates[0]
            at = coverage.setdefault(mage["province"], {})
            for path, level in json.loads(mage["paths"] or "{}").items():
                at[path] = max(at.get(path, 0), level)
        return coverage

    @staticmethod
    def _committed(ctx: TurnContext) -> set[int]:
        """Commanders another lane has already ordered this turn."""
        out: set[int] = set()
        for lane_result in ctx.lane_results.values():
            for order in lane_result.chosen_orders(0):
                if order.commander_iid is not None:
                    out.add(order.commander_iid)
        return out
