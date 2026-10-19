"""One-turn reserves for event threats and adjacent enemy captures.

PRESSURE (2026-09-17). A threatened province used to be a flag: either an enemy is next
door or he is not. On a contiguous war front that made the reserve unusable, because a
province that is itself flagged may not act as a source -- and on a real front every owned
neighbour of a threatened province is flagged too. Measured over the 33 finished v12 corpus
games (rounds 1-11): 16,237 threats were flagged, 15,227 (93.8%) were left uncovered, and
6,416 of them (39.5%) had no legal source AT ALL, every owned neighbour being flagged as
well. 711 of our 807 province losses happened at a province flagged-and-uncovered on the
very turn it fell. Where a reserve did arrive the province fell 2.28% of the time against
4.67% where none did (`experiments/2026-09-17-reserve-pressure/corpus_census.py`).

So the flag becomes a NUMBER. `pressure()` reads the hostile force actually bearing on each
owned province out of `visible_force_exposure` -- the same rows this module already reads --
and subtracts the troops standing there, giving a SHORTFALL in soldiers. A threatened source
may now send a reserve to a HARDER-pressed neighbour, and the reserve goes to the largest
shortfall first rather than to the most valuable province. Where no observation gives a
number the old refusal stands unchanged: silence is not permission to strip a frontier.

What it does NOT model: province defence fights alongside the garrison but its level is not
a soldier count, so it is reported in the trace and left out of the arithmetic; unseen
forces, intent and movement capability remain unassessed, exactly as the exposure rows say.
"""

from collections import Counter

from dominions.agent import value as V
from dominions.agent.force_members import with_ridden_mounts
from dominions.agent.movement import refusal
from dominions.agent.types import ProposedOrder, Reason


def pressure(exposures, turn):
    """Observed soldiers bearing on each owned province, and the troops standing there.

    Returns `{province: {"enemy": n, "held": n, "shortfall": n, "defense": level}}` for
    every owned province this turn's exposure rows actually measured. A province with no
    current row is absent -- not zero -- so the caller can tell "nothing there" from
    "nobody looked".
    """
    rows: dict[int, dict] = {}
    for exposure in exposures or ():
        if exposure.get("observation_turn") != turn:
            continue
        pid = exposure.get("province")
        if pid is None:
            continue
        scout = exposure.get("scout_army_report") or {}
        reported = scout.get("reported_total") if scout.get("turn") == turn else None
        seen = max(
            int(exposure.get("observed_units") or 0),
            int(reported) if type(reported) is int and reported > 0 else 0,
        )
        record = rows.setdefault(
            pid,
            {"enemy": 0, "held": int(exposure.get("defending_units") or 0),
             "defense": exposure.get("province_defense")},
        )
        # Two hostile nations next door are two separate armies, not one; the province
        # faces the largest single one it can be attacked by in a turn.
        record["enemy"] = max(record["enemy"], seen)
    for record in rows.values():
        record["shortfall"] = record["enemy"] - record["held"]
    return rows


def reinforce(obs, ctx, *, busy=(), excluded=(), store=None):
    provinces = {p["province_id"]: p for p in obs.provinces}
    own = {pid for pid, p in provinces.items() if p.get("owner") == obs.nation_id}
    targets = set(ctx.features.get("threats") or ()) & own
    from dominions.agent.siege_reports import defensive_current

    relief_reports = {r['province']: r for r in defensive_current(obs)}
    ctx.features['fort_relief_objectives'] = [dict(r) for r in relief_reports.values()]
    # Native prose is the only source allowed to create this objective.  In
    # particular, a fort-shaped province or a changed surface owner is not a
    # siege signal by itself.
    # Hostile-surface forts are attack objectives, never direct reserve moves.
    friendly_relief = {pid: report for pid, report in relief_reports.items()
                       if provinces.get(pid, {}).get('owner') == obs.nation_id}
    hostile_relief = {pid: report for pid, report in relief_reports.items()
                      if provinces.get(pid, {}).get('owner') not in (None, 0, obs.nation_id)}
    targets.update(friendly_relief)
    ctx.features['hostile_fort_relief_objectives'] = [
        dict(report, surface_owner=provinces[pid].get('owner'))
        for pid, report in hostile_relief.items()]
    captures = set()
    for message in getattr(obs, "messages", ()):
        summary = message.get("battle_summary") or {}
        outcome = message.get("battle_outcome") or {}
        replay = summary.get("replay") or {}
        if (summary.get("decoded") and outcome.get("report_turn") == getattr(obs, "turn", None)
                and outcome.get("winner_side") == "attacker"
                and replay.get("defender_nation") == obs.nation_id):
            captures.add((replay.get("province_id"), replay.get("attacker_nation")))
    capture_threats = {}
    for exposure in ctx.features.get("visible_force_exposure", ()):
        if (exposure.get("observation_turn") == getattr(obs, "turn", None)
                and exposure.get("province") in own
                and exposure.get("relation") == "adjacent"
                and exposure.get("recent_battle_survivors")
                and (exposure.get("source_province"), exposure.get("nation")) in captures):
            capture_threats.setdefault(exposure["province"], []).append(exposure)
    targets.update(capture_threats)
    sighting_threats = {}
    from dominions.agent.lanes.military import at_war_with

    for exposure in ctx.features.get('visible_force_exposure', ()):
        target = exposure.get('province')
        source = exposure.get('source_province')
        nation = exposure.get('nation')
        scout = exposure.get('scout_army_report') or {}
        scout_present = (scout.get('turn') == getattr(obs, 'turn', None)
                         and type(scout.get('reported_total')) is int
                         and scout['reported_total'] > 0)
        if (exposure.get('observation_turn') != getattr(obs, 'turn', None)
                or target not in own or exposure.get('relation') != 'adjacent'
                or source not in provinces[target].get('neighbours', [])
                or nation in (None, 0, obs.nation_id)
                or not (exposure.get('observed_units', 0) > 0 or scout_present)):
            continue
        if at_war_with(store, ctx, nation, obs.nation_id):
            sighting_threats.setdefault(target, []).append(exposure)
    targets.update(sighting_threats)
    busy, excluded = set(busy), set(excluded)
    orderable = ctx.features.get("orderable")
    squads = ctx.features.get("led_squads") or {}
    units = [
        u
        for u in obs.units
        if u.get("nation") == obs.nation_id and 0 < u.get("current_hp", 0) < 2000
    ]
    target_values = {pid: V.province_value(store, getattr(obs, "turn", 0), pid) for pid in targets}
    measured = pressure(ctx.features.get("visible_force_exposure", ()), getattr(obs, "turn", None))

    def harder_pressed(target, source):
        """Is the target provably under more pressure than this threatened source?

        Both ends must have been measured this turn. An unmeasured end is not a zero, so
        the old refusal stands: a frontier is never stripped on a guess.
        """
        here, there = measured.get(source), measured.get(target)
        if here is None or there is None:
            return False
        return there["shortfall"] > here["shortfall"]

    candidates = []
    rejected = Counter()
    for commander in units:
        iid, source = commander["instance_id"], commander["province"]
        if not commander.get("is_commander"):
            continue
        # A threatened source is no longer a blanket refusal: it blocks only the targets
        # it is not provably worse off than. Checked per target, below.
        relievable = {t for t in targets if source not in targets or harder_pressed(t, source)}
        blockers = [reason for condition, reason in (
            (iid in busy, 'committed to another map mission'),
            (iid in excluded, 'excluded specialist'),
            (source not in own, 'outside owned land'),
            (source in targets and not relievable, 'source under equal or worse pressure'),
        ) if condition]
        if blockers:
            rejected.update(blockers)
            continue
        if orderable is not None and iid not in orderable:
            rejected["not orderable"] += 1
            continue
        neighbors = provinces[source].get("neighbours", [])
        frontier = any(n not in own for n in neighbors)
        led = set(squads.get(iid, commander.get("squads") or ()))
        troops = [
            u
            for u in units
            if not u.get("is_commander")
            and not u.get("is_mount")
            and u["province"] == source
            and u.get("squad_id") in led
        ]
        if not troops:
            rejected["no led troops"] += 1
            continue
        remaining = sum(
            not u.get("is_commander")
            and not u.get("is_mount")
            and u["province"] == source
            and u not in troops
            for u in units
        )
        if frontier and remaining < len(troops):
            rejected["frontier reserve would leave fewer troops than it sends"] += 1
            continue
        if not targets & set(neighbors):
            rejected["no threatened neighbor"] += 1
        for target in sorted(relievable & targets & set(neighbors)):
            if not refusal(
                with_ridden_mounts([commander] + troops, units),
                provinces[source],
                provinces[target],
                ctx.features.get("movement_traits") or {},
            ):
                # Largest measured shortfall first, then province value. An unmeasured
                # target sorts at shortfall zero: behind anyone provably outnumbered,
                # ahead of a province that already outnumbers what it can see.
                shortfall = measured.get(target, {}).get("shortfall")
                candidates.append((-(shortfall if shortfall is not None else 0),
                                   -target_values[target], -len(troops), iid, source, target))
            else:
                rejected["movement refused"] += 1
    orders, trace, used, covered = [], [], set(), set()
    used_sources = set()
    for negative_shortfall, negative_value, negative_count, iid, source, target in sorted(candidates):
        if iid in used or target in covered or source in used_sources:
            continue
        used.add(iid)
        covered.add(target)
        used_sources.add(source)
        orders.append(ProposedOrder(method="move", commander_iid=iid, args={"destination": target}))
        trace.append(
            Reason(
                ("reinforce recent enemy capture" if target in capture_threats else
                 "reinforce wartime sighting" if target in sighting_threats else "reinforce event threat"),
                {
                    "enemy_capture_evidence": capture_threats.get(target, []),
                    "wartime_sighting_evidence": sighting_threats.get(target, []),
                    "fort_relief_evidence": friendly_relief.get(target),
                    "commander": iid,
                    "source": source,
                    "target": target,
                    "troops": -negative_count,
                    "province_value_gold": -negative_value,
                    "target_pressure": measured.get(target),
                    "source_pressure": measured.get(source),
                    "ranking_basis": "measured shortfall (enemy soldiers seen minus troops standing) first, province value then troop count as tie-breaks; not an expected combat outcome",
                },
                "one-hop reserve; frontier retains at least matching troop count; movement checked; province defence excluded from the shortfall; combat adequacy unestimated",
            )
        )
    if targets:
        trace.append(
            Reason(
                "reinforcement coverage",
                {
                    "targets": sorted(targets),
                    "uncovered": sorted(targets - covered),
                    "candidate_count": len(candidates),
                    "fort_relief_targets": sorted(friendly_relief),
                    "hostile_fort_relief_requires_attack_pricing": sorted(hostile_relief),
                    "pressure": {pid: measured[pid] for pid in sorted(targets) if pid in measured},
                    "unmeasured_targets": sorted(pid for pid in targets if pid not in measured),
                },
                dict(rejected),
            )
        )
    return orders, trace
