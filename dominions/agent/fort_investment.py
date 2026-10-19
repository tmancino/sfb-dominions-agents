"""Development policy for a funded first expansion fort; not a learned ROI model."""

import sqlite3
from pathlib import Path

from dominions.agent.movement import refusal
from dominions.agent.recruit_leadership_context import current_inputs
from dominions.agent.recruit_leadership_gate import authorize
from dominions.agent.tactics.collector import _path

_MAGIC_PATHS = "FAWESDNGB"

#: A land fort draws nothing across a coast (manual p26, first restriction).
_SEA_TERRAIN = (None, "sea", "deep sea")


def catchment(site, by_province, own, forted_sites=()):
    """Which neighbours a fort here could actually draw resources from.

    Straight from the rules, not a guess -- Dominions 6 manual page 26, "How
    forts collect resources": a province without a fort produces only HALF its
    potential; once it has one, "the fort uses its Admin value to draw resources
    from adjacent provinces", and only these are excluded:

    * "A land fort cannot draw resources from an adjacent sea province";
    * "Forts cannot draw resources from adjacent provinces that also contain
      forts";
    * "No fort can draw resources from an adjacent enemy province."

    The catchment radius is exactly ONE province -- the four-province reach in
    the same section is SUPPLY propagation, which is food, not resources.

    The second restriction is the one that costs us: two of our own forts built
    side by side delete each other from their own catchments, and the province
    each is blinded to is the richest neighbour it could have had, because a
    forted province is the one producing at full potential rather than half.
    Measured over the twenty stored v12-round24..28 games (read-only,
    2026-09-18): 56 of the 72 fort sites this module chose sit next to another
    site it chose, 92.4% once the capital fort is counted, and 34.6% of all
    adjacent catchment across those forts is blocked by our own masonry.

    `forted_sites` names provinces that will hold a fort even though the record
    does not say so yet -- projects under way, and sites already chosen earlier
    in this turn's batch. Returns `(live, blocked)` province-id lists; a
    neighbour we have never seen is in neither, because an unobserved province
    is not evidence either way.
    """
    forted_sites = set(forted_sites)
    live, blocked = [], []
    for neighbour in site.get("neighbours") or ():
        row = by_province.get(neighbour)
        if row is None:
            continue
        if row.get("terrain_name") in _SEA_TERRAIN:
            blocked.append(neighbour)
        elif row.get("has_fort") is True or neighbour in forted_sites:
            blocked.append(neighbour)
        elif neighbour not in own:
            blocked.append(neighbour)
        else:
            live.append(neighbour)
    return live, blocked


def _mage_offer_sites(obs, ctx, own):
    """Owned, unforted provinces whose current recruit offer includes any
    unit with a nonzero native magic path -- a real independent mage, not
    just any recruitable unit. Cheap existence check only: this does not
    replicate local_mage_labs.py's full roster-coverage/net-value pricing
    (that needs a roster and research_gold this lane does not carry when
    fort placement runs), it only answers "is there a caster here worth a
    fort," the same evidence `province_commanders` already offers.
    """
    db = ctx.features.get("gamedata_db")
    offers = ctx.features.get("province_commanders") or {}
    if not db or not offers:
        return set()
    unit_ids = set()
    for pid, local in offers.items():
        if int(pid) not in own or own[int(pid)].get("has_fort") is not False:
            continue
        for uid, _gold in local:
            unit_ids.add(int(uid))
    if not unit_ids:
        return set()
    with sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True) as con:
        con.row_factory = sqlite3.Row
        placeholders = ",".join("?" * len(unit_ids))
        rows = con.execute(
            f"SELECT id,{','.join(_MAGIC_PATHS)} FROM BaseU WHERE id IN ({placeholders})",
            tuple(unit_ids),
        ).fetchall()
    caster_units = {
        int(row["id"])
        for row in rows
        if any(int(row[p] or 0) > 0 for p in _MAGIC_PATHS)
    }
    if not caster_units:
        return set()
    return {
        int(pid)
        for pid, local in offers.items()
        if int(pid) in own and own[int(pid)].get("has_fort") is False
        and any(int(uid) in caster_units for uid, _gold in local)
    }


def _sustainment(obs, ctx):
    """This turn's marginal-mage prices, read once and shared with the lab lane.

    `lab_investment.sustainment` prices the cheapest caster our own menu offers and
    the maintenance the whole recruited roster already costs (PR #1461). It walks
    every unit against the gamedata oracle, and `propose_batch` calls `propose`
    once per site, so the answer is cached on the turn rather than re-derived.
    """
    cached = ctx.features.get("mage_sustainment")
    if isinstance(cached, dict) and cached.get("turn") == getattr(obs, "turn", None):
        return cached
    from dominions.agent.lab_investment import sustainment

    money = sustainment(obs, ctx)
    ctx.features["mage_sustainment"] = money
    return money


def _bundle_expansion(obs, ctx, gold, gold_reserve, *, follow_on_sites=0):
    """How many MORE forts than the historical ratio wants the purse can carry WHOLE.

    The coverage ratio (`fort_coverage.target`) is a frozen prior taken from one
    verified winner; it was never a budget, and it is not evidence that a fourth
    fort is worthless to a 22-province empire with 40,000 gold idle. Measured over
    all 33 stored `v12-round*` games (3,864 turns, read-only 2026-09-16): the ratio
    target is already met on 89.2% of turns, and on 782 of those turns -- one turn
    in five of every game played -- the treasury covered a whole fort-plus-temple-
    plus-lab bundle above the reserve and the ratio refused anyway (median treasury
    on those turns 6,837, maximum 48,385, median two whole bundles affordable).

    So the ceiling moves from a province ratio to the thing that is actually scarce:

    * every extra site is charged its WHOLE bundle -- fort, temple, lab -- plus the
      recruit price of the cheapest caster our menu offers, because a fort whose lab
      cannot be staffed is 2,200 gold of empty building (the same question PR #1461
      asks of a lab, asked one building earlier);
    * a site already under way is charged its outstanding follow-on, so a batch
      cannot start a second fort with the first one's temple money;
    * the turn's stated army need (`force_needed`) and the standing reserve come off
      the purse FIRST, so this never spends the recruiting lane's gold;
    * and the mage's recurring upkeep must fit inside income the standing roster is
      not already eating -- PR #1461's income test, unchanged.

    Any unknown input returns zero extra sites with its reason stated: an unpriced
    mage is never read as an affordable one.
    """
    from dominions.formats.province_orders import BUILDING_GOLD

    # What a new fort really costs before it earns anything: the fort, the temple
    # every fort gets (`fort_infrastructure.assess`) and the laboratory without
    # which it cannot recruit a mage at all. Priced from the rules, never assumed.
    bundle = float(sum(BUILDING_GOLD[building] for building in ("fort", "temple", "lab")))
    out = {"bundle_gold": bundle, "extra_sites": 0}
    money = _sustainment(obs, ctx)
    if not money.get("assessed"):
        return {**out, "basis": "no expansion beyond the ratio: "
                + str(money.get("reason", "the marginal mage cannot be priced this turn"))}
    army = ctx.features.get("force_needed") or {}
    army_gold = (
        float(army.get("gold") or 0.0)
        if army.get("turn") == getattr(obs, "turn", None)
        else 0.0
    )
    per_site = bundle + float(money["recruit_gold"])
    follow_on = (bundle - float(BUILDING_GOLD["fort"])) + float(money["recruit_gold"])
    surplus = float(gold) - float(gold_reserve) - army_gold - follow_on * int(follow_on_sites)
    affordable = int(surplus // per_site) if surplus > 0 else 0
    upkeep = float(money["mage_upkeep"])
    sustainable = (
        int(float(money["free_income"]) // upkeep) if upkeep > 0 else affordable
    )
    extra = max(0, min(affordable, sustainable))
    return {
        **out,
        "extra_sites": extra,
        "per_site_gold": per_site,
        "outstanding_follow_on": round(follow_on * int(follow_on_sites), 1),
        "army_need_gold": army_gold,
        "spare_gold": round(surplus, 1),
        "affordable_sites": affordable,
        "sustainable_mages": sustainable,
        "mage_upkeep": money["mage_upkeep"],
        "free_income": money["free_income"],
        "basis": (
            f"{extra} extra site(s) beyond the ratio: {surplus:.0f} gold spare after the "
            f"{gold_reserve:.0f} reserve, the {army_gold:.0f} the army asked for and the "
            f"{follow_on * int(follow_on_sites):.0f} owed on {int(follow_on_sites)} site(s) "
            f"already under way, against {per_site:.0f} for a whole fort+temple+lab and its "
            f"{money['recruit_gold']:.0f}-gold mage; income leaves {money['free_income']:.1f} "
            f"a turn for the {money['mage_upkeep']:.1f} each mage costs to keep"
        ),
    }


def propose(
    obs,
    ctx,
    *,
    provinces_per_fort=6,
    gold_reserve=800,
    winner_prior=None,
    exclude_provinces=(),
    exclude_builders=(),
    committed_gold=0.0,
):
    """The single best fort investment available now, or None.

    `exclude_provinces`, `exclude_builders` and `committed_gold` describe fort
    investments ALREADY committed this turn by an earlier call. They are how
    `propose_batch` asks for the next distinct site: an excluded province counts
    as an active construction site toward coverage, an excluded builder is busy,
    and committed gold is no longer in the purse. Nothing else changes, so a
    single call behaves exactly as it did before.
    """
    from dominions.agent.fort_coverage import target
    from dominions.agent.objective_recruitment import fort_sites

    exclude_provinces = set(exclude_provinces)
    exclude_builders = set(exclude_builders)

    own = {
        p["province_id"]: p
        for p in obs.provinces
        if p.get("owner") == obs.nation_id and not p.get("untagged")
    }
    coverage = target(
        len(own),
        getattr(obs, "turn", None),
        provinces_per_fort=provinces_per_fort,
        prior=winner_prior,
    )
    # A remembered fort flag is insufficient capacity evidence while the
    # province is enemy-held, besieged, blocked, or otherwise unavailable to
    # our recruitment lane.  Use the same legal owned-site filter as the live
    # production selector, so siege text cannot inflate the denominator.
    coverage["completed_forts"] = len(fort_sites(obs))
    coverage["shortfall"] = max(0, coverage["desired_forts"] - coverage["completed_forts"])
    ctx.features["fort_coverage"] = coverage
    gold = (obs.nation_state or {}).get("gold")
    from dominions.agent.gold_investment import reserve

    gold_reserve = min(gold_reserve, reserve(getattr(obs, 'turn', None), ctx.features.get('trajectory')))
    # Why a turn with gold in hand proposed nothing is otherwise unanswerable
    # from the stored game. Every exit below states its reason; a decision
    # without a stated why is a defect.
    refusals = {}
    census = {
        "turn": getattr(obs, "turn", None),
        "gold_reserve": gold_reserve,
        "desired_forts": coverage["desired_forts"],
        "completed_forts": coverage["completed_forts"],
        "site_refusals": refusals,
        "eligible_sites": [],
    }
    ctx.features["fort_investment_census"] = census
    if not isinstance(gold, (int, float)):
        census["refused"] = "the treasury is unreadable"
        return None
    gold = float(gold) - float(committed_gold)
    census["gold_after_commitments"] = gold
    if gold < 1000 + gold_reserve:
        census["refused"] = "a fort costs 1000 above the reserve; the purse is short"
        return None
    projects = (obs.nation_state or {}).get("fort_projects") or []
    # A BUILDER ALREADY ON A PROJECT IS NOT A FREE COMMANDER. `fort_projects` only
    # names a builder once a real `build` order has been issued, so until this a
    # builder merely WALKING to his site was invisible here and every turn re-ran
    # this ranking from scratch and picked somebody else (measured: 34% of attempts
    # kept the site and swapped the builder). The standing commitment fixes the pair.
    from dominions.agent import fort_commitment

    commitments = {
        row["builder"]: row["province"]
        for row in fort_commitment.live(obs, ctx)
        if row["builder"] not in exclude_builders and row["province"] not in exclude_provinces
    }
    committed_site_builder = {province: builder for builder, province in commitments.items()}
    census["commitments"] = [
        {"builder": builder, "province": province} for builder, province in sorted(commitments.items())
    ]
    orphaned = {p['province_id'] for p in projects
                if not p.get('builder_ids')} - exclude_provinces
    # A stranded project needs a routed replacement builder. Previously any
    # project suppressed proposals, while continuation only found local staff.
    own = {
        p["province_id"]: p
        for p in obs.provinces
        if p.get("owner") == obs.nation_id and not p.get("untagged")
    }
    desired = coverage["desired_forts"]
    active_sites = {p['province_id'] for p in projects if p.get('builder_ids')} | exclude_provinces
    # A committed site is under way for COVERAGE (it is spoken for and must not be
    # double-funded) but it is still OFFERED, because its builder may still be walking
    # and needs this turn's move order. Only its own builder may be routed to it.
    committed_sites = set(committed_site_builder) - active_sites
    # The historical ratio is a baseline, not a hard ceiling.  Expansion is
    # deliberately opt-in: the production planner must publish current,
    # observed capacity pressure and the number of additional sites useful to
    # that pressure.  Gold alone never turns this into blind overbuilding.
    capacity_demand = (
        ctx.features.get("fort_capacity_demand")
        or ctx.features.get("production_capacity_demand")
        or {}
    )
    if capacity_demand.get("turn") != getattr(obs, "turn", None):
        capacity_demand = {}
    constrained = capacity_demand.get("constrained") is True
    additional_sites = capacity_demand.get("additional_sites", 0)
    if constrained and isinstance(additional_sites, int) and additional_sites > 0:
        surplus = max(0.0, float(gold) - float(gold_reserve))
        funded_extra = int(surplus // 1000.0)
        expansion = min(additional_sites, funded_extra)
        if expansion:
            # Demand asks for additional operating sites, not an increment
            # to a historical target that may already trail actual capacity.
            # Active projects below still count toward satisfying this target.
            desired = min(len(own), max(desired, coverage["completed_forts"] + expansion))
            coverage["desired_forts"] = desired
            coverage["shortfall"] = max(0, desired - coverage["completed_forts"])
            coverage["capacity_expansion"] = {
                "additional_sites": additional_sites,
                "funded_extra": funded_extra,
                "constrained": True,
                "basis": capacity_demand.get("basis", "observed production capacity pressure"),
            }
    # THE RATIO IS A BASELINE, NOT A BUDGET. Above the historical target a fort is
    # funded when the treasury can carry the WHOLE bundle it implies -- the fort,
    # the temple and the laboratory every fort gets, and the mage that laboratory
    # exists to hire -- with the army's stated need and the reserve still standing.
    expansion = _bundle_expansion(
        obs, ctx, gold, gold_reserve, follow_on_sites=len(active_sites)
    )
    coverage["funded_bundle_expansion"] = expansion
    if expansion["extra_sites"]:
        desired = min(
            len(own),
            max(desired, coverage["completed_forts"] + len(active_sites) + expansion["extra_sites"]),
        )
        coverage["desired_forts"] = desired
        coverage["shortfall"] = max(0, desired - coverage["completed_forts"])
    throne_sites = {int(pid) for pid in (getattr(obs, 'thrones', None) or {})}
    unfortified_thrones = {pid for pid in throne_sites if pid in own
                          and own[pid].get('has_fort') is False and pid not in active_sites}
    coverage['unfortified_thrones'] = sorted(unfortified_thrones)
    mage_offer_sites = _mage_offer_sites(obs, ctx, own) - active_sites
    coverage['mage_offer_sites'] = sorted(mage_offer_sites)
    coverage_met = (coverage['completed_forts'] + len(active_sites)
                    + len(committed_sites)) >= desired
    census.update(owned_provinces=len(own), desired_forts=desired,
                  active_sites=sorted(active_sites), coverage_met=coverage_met,
                  committed_sites=sorted(committed_sites),
                  mage_offer_sites=sorted(mage_offer_sites))
    if (not orphaned and not unfortified_thrones and not mage_offer_sites
            and not committed_sites and coverage_met):
        census["refused"] = (
            f"{coverage['completed_forts']} built plus {len(active_sites)} under way "
            f"already meet the target of {desired}, and no unforted province offers a mage; "
            + expansion["basis"])
        return None
    threatened = {
        s.get("province")
        for s in obs.sightings
        if s.get("nation") != obs.nation_id and s.get("count", 0) > 0
    }
    prior = [o for result in ctx.lane_results.values() for o in result.chosen_orders()]
    busy = {o.commander_iid for o in prior if o.commander_iid is not None}
    busy.update(iid for p in projects for iid in p.get('builder_ids', []))
    busy.update(exclude_builders)
    # A mage is normally protected because research is a live duty.  Release
    # the least valuable researcher only when the current fort-capacity
    # evidence explicitly prices construction above that duty; never infer this
    # from gold alone.
    demand_value = capacity_demand.get("fort_value_gold")
    if demand_value is None and capacity_demand.get("constrained") is True:
        # Uncalibrated capacity-relief utility proxy, not measured fort ROI.
        # Callers may replace this with a priced current construction benefit.
        demand_value = 1000.0
    research_values = capacity_demand.get("research_value_by_commander") or {}
    released_researchers = set()
    if isinstance(demand_value, (int, float)):
        for order in prior:
            if (order.method != "set_map_order" or order.commander_iid is None
                    or order.args.get("order_code") != 4):
                continue
            research_value = research_values.get(order.commander_iid,
                                                 research_values.get(str(order.commander_iid),
                                                     ((order.valuation or {}).get("value")
                                                      if isinstance(order.valuation, dict) else float("inf"))))
            if isinstance(research_value, (int, float)) and demand_value > research_value:
                released_researchers.add(order.commander_iid)
    ctx.features["fort_released_researchers"] = sorted(released_researchers)
    # A builder already committed to a fort this turn stays busy even if its
    # research order would otherwise be released.
    busy -= released_researchers - exclude_builders
    store = ctx.features.get("beliefs")
    casters = (
        {m["instance_id"] for m in store.read("belief_mage", turn=obs.turn)}
        if store is not None
        else set()
    )
    orderable = ctx.features.get("orderable")
    units = [
        u for u in obs.units if u.get("nation") == obs.nation_id and u.get("current_hp", 0) > 0
    ]
    occupied = {
        (u.get("province"), u.get("squad_id"))
        for u in units
        if not u.get("is_commander") and not u.get("is_mount") and u.get("squad_id") is not None
    }
    led = ctx.features.get("led_squads")
    builders = [
        u
        for u in units
        if u.get("is_commander")
        and u.get("province") in own
        and u["instance_id"] not in busy
        and (u["instance_id"] not in casters or u["instance_id"] in released_researchers)
        and (orderable is None or u["instance_id"] in orderable)
        and not any((u["province"], sid) in occupied for sid in (
            led.get(u['instance_id'], led.get(str(u['instance_id']), []))
            if led is not None else u.get("squads", [])
        ))
    ]
    # An empty squad does not establish spare leadership: unassigned local
    # troops still need compatible capacity after the builder leaves.
    evidence = ctx.features.get("recruitment_leadership") or {}
    safe_builders = []
    for builder in builders:
        local = [
            u
            for u in units
            if u.get("province") == builder["province"]
            and not u.get("is_commander")
            and not u.get("is_mount")
        ]
        if not local:
            safe_builders.append(builder)
            continue
        if evidence.get("turn") != getattr(obs, "turn", None):
            continue
        departing = [
            dict(method=o.method, commander_iid=o.commander_iid, args=o.args) for o in prior
        ]
        departing += [
            dict(method="move", commander_iid=builder["instance_id"], args={"destination": None})
        ]
        leaders, existing = current_inputs(
            obs,
            departing,
            capacities=evidence.get("capacities", {}),
            requirements_by_type=evidence.get("requirements_by_type", {}),
            led_squads=led,
        )
        if authorize(
            builder["province"], obs.turn, leaders, existing.get(builder["province"], []), []
        )["allowed"]:
            safe_builders.append(builder)
    builders = safe_builders
    census["commanders_considered"] = len(builders)
    # Catchment is a MAP question, so it needs every province we can see, not
    # only our own; and a province that will hold a fort blocks the draw just as
    # a finished one does, so projects under way and the sites this turn's batch
    # has already claimed count as forted.
    by_province = {p["province_id"]: p for p in obs.provinces if not p.get("untagged")}
    forted_sites = active_sites | {
        pid for pid, row in by_province.items() if row.get("has_fort") is True
    }
    census["own_forts"] = sorted(pid for pid in forted_sites if pid in own)

    def refuse(pid, why):
        refusals[pid] = why

    rows = []
    for site in own.values():
        pid = site["province_id"]
        committed_builder = committed_site_builder.get(pid)
        if (coverage_met and not orphaned and committed_builder is None
                and pid not in unfortified_thrones and pid not in mage_offer_sites):
            refuse(pid, "coverage target already met and no mage is offered here")
            continue
        if pid in active_sites:
            refuse(pid, "construction already under way here")
            continue
        if orphaned and pid not in orphaned and committed_builder is None:
            refuse(pid, "a stranded project elsewhere takes the next builder")
            continue
        neighbours = site.get("neighbours")
        if site.get("has_fort") is not False or not neighbours:
            refuse(pid, "already fortified, or its neighbours are unknown")
            continue
        # A frontier province is a legal fort site.  Owning the province is the
        # whole requirement: the early expansion phase holds almost nothing but
        # freshly captured border land, so a friendly-neighbour majority gate
        # delayed every fort (and so every recruitment-capacity gain) until the
        # empire was already consolidated.  The share is still measured, and
        # still ranks interior sites first when both are affordable.
        friendly_share = sum(n in own for n in neighbours) / len(neighbours)
        if site.get("terrain_name") in (None, "sea", "deep sea") or site.get("unrest") != 0:
            refuse(pid, f"terrain {site.get('terrain_name')} / unrest {site.get('unrest')}")
            continue
        if threatened & {pid, *neighbours}:
            refuse(pid, "enemy force sighted here or next door")
            continue
        population = site.get("population")
        if not isinstance(population, (int, float)) or population <= 0:
            refuse(pid, f"population unreadable or zero ({population!r})")
            continue
        # THE COMMITMENT GATE. A site with a standing commitment accepts ONLY its own
        # builder, and a committed builder is offered to NO other site. This is the
        # whole fix: the ranking below is unchanged, it simply may no longer re-pair a
        # project that is already under way with somebody else's commander.
        site_builders = (
            [b for b in builders if b["instance_id"] == committed_builder]
            if committed_builder is not None
            else [b for b in builders if b["instance_id"] not in commitments]
        )
        if not site_builders:
            refuse(pid, (f"builder {committed_builder} is committed here and is not "
                         "available this turn; the site is held for him"
                         if committed_builder is not None
                         else "no free commander may be spared as a builder"))
            continue
        # What this fort could actually DRAW, by the manual's own rules. A site
        # hemmed in by our own forts keeps only its own doubled production; a
        # site with owned, unforted, land neighbours also collects from each of
        # them. Provinces already carrying a fort, plus the projects under way
        # and the sites this turn's batch has already taken, all block the draw.
        live, blocked = catchment(site, by_province, own, forted_sites=forted_sites)
        routed = False
        for builder in site_builders:
            adj = {
                p: [
                    n
                    for n in row.get("neighbours", [])
                    if n in own
                    and not refusal(
                        [builder], row, own[n], ctx.features.get("movement_traits") or {}
                    )
                ]
                for p, row in own.items()
            }
            path = _path(builder["province"], pid, adj, set(own))
            if not path:
                continue
            routed = True
            rows.append(
                dict(
                    province=pid,
                    committed=committed_builder is not None,
                    throne_defense=pid in throne_sites,
                    mage_offer=pid in mage_offer_sites,
                    builder=builder["instance_id"],
                    path=path,
                    gold=1000,
                    purpose=f"fort:{pid}",
                    population=population,
                    travel_turns=len(path) - 1,
                    friendly_border_share=friendly_share,
                    live_catchment=len(live),
                    blocked_catchment=len(blocked),
                    coverage=dict(coverage),
                    basis=coverage["basis"] + (
                        "; a current independent recruit offer here has a native magic path"
                        if pid in mage_offer_sites else "; production benefit unverified")
                    + f"; resource catchment {len(live)} live / {len(blocked)} blocked "
                      "(manual p26: radius one, never across a coast, never from a "
                      "forted or enemy neighbour)",
                )
            )
        if not routed:
            refuse(pid, "no owned route from any free commander")
    census["eligible_sites"] = sorted({row["province"] for row in rows})
    census["site_catchment"] = {
        row["province"]: {"live": row["live_catchment"], "blocked": row["blocked_catchment"]}
        for row in rows
    }
    return min(rows, key=_rank) if rows else None


def _rank(row):
    """A project already under way first, then throne, then mage, then the draw.

    `committed` leads because a half-walked fort is worth more than a better-placed
    one nobody has started: the whole measured failure was a fresh site out-ranking a
    project in progress and stealing its builder, turn after turn.

    The next two terms are ROLE terms and deliberately outrank geometry: a
    throne is the win condition and must be held whatever it costs to feed, and
    an independent mage offer expires with the province. `live_catchment` is the
    third term because it is the one thing about a fort site the rules let us
    compute exactly -- how many neighbours it may actually draw resources from
    (manual p26) -- and because the term BELOW it, `friendly_border_share`,
    silently pushed the other way: it prefers a site whose neighbours we already
    own, and that interior ground is exactly where our existing forts stand, so
    the ranking used to reward the clustering the rules punish.
    """
    return (
        not row.get("committed", False),
        not row["throne_defense"],
        not row["mage_offer"],
        -row["live_catchment"],
        -row["friendly_border_share"],
        row["travel_turns"],
        -row["population"],
        row["province"],
        row["builder"],
    )


def propose_batch(obs, ctx, *, max_new=None, **kwargs):
    """Every fort investment the empire can genuinely start THIS turn, best first.

    One call to `propose` answers "what is the single best site"; it was the only
    thing the economy lane ever asked, so forts were built strictly one at a
    time however large the treasury grew (measured 2026-09-15: two projects in
    sixty-three turns while gold climbed from 9,938 to 22,701). This asks the
    same question repeatedly, each time telling `propose` which province, which
    builder and how much gold the previous answers already used, so the batch is
    bounded by the same coverage target, the same reserve and the same builder
    and route rules -- never by a hidden count of one.
    """
    plans, provinces, builders, committed = [], set(), set(), 0.0
    released = set()
    while max_new is None or len(plans) < max_new:
        plan = propose(
            obs,
            ctx,
            exclude_provinces=provinces,
            exclude_builders=builders,
            committed_gold=committed,
            **kwargs,
        )
        released.update(ctx.features.get("fort_released_researchers") or ())
        if plan is None:
            break
        if plan["province"] in provinces or plan["builder"] in builders:
            # Nothing new was found; the batch has exhausted its distinct sites.
            break
        plans.append(plan)
        provinces.add(plan["province"])
        builders.add(plan["builder"])
        committed += float(plan["gold"])
    released.update(ctx.features.get("fort_released_researchers") or ())
    ctx.features["fort_released_researchers"] = sorted(released)
    if plans:
        # The census left by the last (empty) call describes the state after the
        # batch; restate the batch itself so the diary records what was offered.
        ctx.features.setdefault("fort_investment_census", {})["batch"] = [
            {"province": p["province"], "builder": p["builder"], "gold": p["gold"]} for p in plans
        ]
    return plans


def cancel_research_for_builder(ctx, builder_id, choices=None):
    """Remove one builder's exact research order from the selected alternatives.

    Fort proposal generation must not rewrite another lane's orders.  This
    helper is for synthesis after a fort order has been accepted; it edits the
    selected alternative itself when a lane uses a ``Proposal`` and otherwise
    edits the lane's explicit orders.  Search (order 7), rituals, and all
    research orders belonging to other commanders are retained.
    """
    choices = choices or {}
    cancelled = []
    for result in ctx.lane_results.values():
        if result.orders:
            orders = result.orders
            def replace(kept):
                result.orders = kept
        elif result.proposal is not None:
            index = choices.get(result.lane, 0)
            if not 0 <= index < len(result.proposal.alternatives):
                continue
            alternative = result.proposal.alternatives[index]
            orders = alternative.orders
            def replace(kept, alternative=alternative):
                alternative.orders = kept
        else:
            continue
        kept = []
        for order in orders:
            if (order.commander_iid == builder_id and order.method == "set_map_order"
                    and order.args.get("order_code") == 4):
                cancelled.append(builder_id)
            else:
                kept.append(order)
        replace(kept)
    return bool(cancelled)
