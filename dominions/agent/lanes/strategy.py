#!/usr/bin/env python3
"""`TrajectoryDecider`: the strategy agent (documents/agent-harness-loops.md section 5).
Holds ONE trajectory toward one of the three ways to win, re-evaluated every turn and
changed only on a stated trigger; the row lives in the belief store (`trajectory`) with
its basis, so a game's course changes are auditable and gradable.

Routes and how they are scored (a rules chooser; the values are stated, not learned):
- `expand`      early land: while the current frontier has independent provinces or priced
                independent options pass the configured combat threshold
- `ascend`      thrones: when `belief_ascension` shows reachable throne points for us and
                no rival holds more points than we can reach
- `conquer:<n>` the weakest neighbouring nation by score-row army and provinces, when we
                out-army them by CONQUER_RATIO and expansion is done
- `defend`      when a rival's army exceeds ours by DEFEND_RATIO and shares our frontier, or a
                battle report confirms an attack on us
THE WIN CONDITION IS THE THRONES, and since 2026-09-16 the scores say so. A throne objective
whose utility reaches THRONE_PRIORITY_UTILITY is floored at THRONE_DECISIVE_SCORE, above
expansion, conquest and ordinary defence; only an EXISTENTIAL invasion (a battle in a fort of
ours, a fort of ours under siege, or an attacker one point from ascending) still outranks it.
Ordinary raids score RAID_DEFEND_SCORE. The ladder, lowest first:
expand < raid/border defence < actionable throne < existential defence.
Triggers that change a held trajectory: a throne lost or gained, a rival's points crossing
ours, expansion exhausted, our army ratio to the target crossing the thresholds. Without a
trigger the held route stands even if another scores slightly higher this turn.

The decider writes the trajectory row, sets the lane stance to the route name, and puts
`{"route", "target", "goal_provinces"}` on `ctx.features["trajectory"]` for later lanes.

Two inputs beyond the beliefs, both added 2026-09-04:

* `refusals_last_turn` -- what the gate refused LAST turn. A route nothing can execute is not
  a route: when every order we proposed was refused, the held route loses its commitment and
  re-argues on score.
* `doctrine` -- cited passages from the rules index (`agent/skills.py`: Illwinter's manuals
  plus the community guide corpus), chosen per route by `ROUTE_SKILLS`. OFF unless the lane
  is given `skills=`; evidence on the trace, never a force on the choice.
"""
from __future__ import annotations

import json
from pathlib import Path

from dominions.agent import baseline_pace
from dominions.agent.beliefs.store import TableSpec
from dominions.agent.decider import DeterministicDecider
from dominions.agent.skills import HybridLibrary, SkillIndexMissing
from dominions.agent.types import Alternative, Lane, LaneResult, Observation, Reason, TurnContext

CONQUER_RATIO = 1.3
DEFEND_RATIO = 1.5
#: EXISTENTIAL defence only -- an invasion that can actually end the game: the battle is in one
#: of OUR fort provinces (the capital included), one of our forts is reported under siege this
#: turn, or the attacker is within one throne point of ascending. One thing outranks it, and
#: did so before this change too: the uncapped throne curve puts a DECISIVE capture -- the one
#: that ends the game in our favour this turn -- above 1.5 on its own (utility 3.78, score 1.66
#: in `tests/dominions/test_strategy_lane.py`). Winning is allowed to outrank surviving.
#: Until 2026-09-16 EVERY confirmed battle report scored here, which made "a rival raided a
#: border province" outrank the win condition itself: measured over the four finished games of
#: `v12-round8` (421 strategy decisions), 85 turns chose invasion-defence and in 27 of them it
#: beat a throne objective of utility 1.92-2.61 -- including, in g000 turns 37/39, a CLAIM on a
#: throne we already held with the claimant standing on it, while the reported battle was two
#: provinces away. All four games ended holding 0 of the 3 ascension points needed.
DEFEND_SCORE = 1.5
# Generic force-ratio defense; an EXISTENTIAL invasion (DEFEND_SCORE) still outranks it, and
# since 2026-09-16 so does an actionable throne objective (THRONE_DECISIVE_SCORE) -- the win
# condition is not displaced by a standing threat that has not yet reached a fort of ours. It
# must nevertheless sit ABOVE every non-defend, non-throne score -- expand's 1.3 during rapid
# expansion -- or a rival massing on our frontier is simply ignored.
# It was set to 1.2 when this constant was split out of DEFEND_SCORE
# on 2026-09-13, which inverted exactly that: a rival with three times our army on our own
# frontier lost to `expand` all through the opening, the phase where we are least able to
# survive it. Any change here must keep BORDER_DEFEND_SCORE > expand_score.
BORDER_DEFEND_SCORE = 1.4
#: What `expand` scores while we are measurably behind the engine AI's own pace for this
#: turn number (`agent/baseline_pace.py`). It sits ABOVE ordinary rapid expansion (1.30), so
#: falling behind actually changes the route the lane picks, and BELOW BORDER_DEFEND_SCORE
#: (1.40), so a rival on our frontier with three times our army still takes priority --
#: being behind is not a reason to die. Any change here must keep
#: expand_score < BORDER_DEFEND_SCORE < DEFEND_SCORE.
CATCHUP_EXPAND_SCORE = 1.35
#: A confirmed battle in a province of ours that is NOT a fort and NOT a siege: a real raid,
#: not a loss of the game. It keeps the whole non-existential defence class at one score --
#: the generic force-ratio candidate below already sits here -- so a raid still outranks
#: expansion and conquest, and an actionable throne objective (THRONE_DECISIVE_SCORE) now
#: outranks the raid. The ladder the lane must keep, lowest first:
#: expand (1.30/1.35) < raid and border defence (1.40) < actionable throne (1.45)
#: < existential defence (1.50).
RAID_DEFEND_SCORE = BORDER_DEFEND_SCORE
#: What a throne objective scores once it is ACTIONABLE -- the win condition outranks every
#: route except survival. Declared 2026-09-13 and used nowhere until 2026-09-16: a constant
#: with no FIRE path is not a rule. Its threshold is `THRONE_PRIORITY_UTILITY`.
THRONE_DECISIVE_SCORE = 1.45
#: The utility at which a throne objective stops being a distant option and becomes the thing
#: we are playing for. MEASURED, not chosen for roundness: over the 3,194 throne-objective rows
#: the strategy lane scored across the four finished games of `v12-round8`, utility is bimodal
#: -- distant/unready thrones sit at or below the 90th percentile of 1.42, while every throne
#: objective that a raid outranked in those games (27 turns) carried utility 1.92 or more.
#: 1.5 is inside that empty band, above the 90th percentile of all observed rows and below the
#: cheapest objective the old flat defence score displaced.
THRONE_PRIORITY_UTILITY = 1.5
CAMPAIGN_PROMOTION_MARGIN = 0.01
#: Which named skill each route reads. The rules index answers "how does a throne game
#: differ from an expansion game" far better than any table we would hand-write, and the
#: corpus behind it holds the community's guides as well as Illwinter's manuals. Doctrine is
#: EVIDENCE attached to the choice, cited, and it does NOT score a route: claiming a passage
#: moved the decision would be unearned, and a silent prose-driven route change is exactly
#: the kind of thing the trace exists to prevent.
ROUTE_SKILLS: dict[str, tuple[str, ...]] = {
    "expand": ("recruitment", "province_defence"),
    "conquer": ("siege_storm", "recruitment"),
    "defend": ("province_defence", "dominion_preach"),
    "ascend": ("thrones", "dominion_preach"),
}

#: The modding manual answers "how do I write a mod", never "how do I play", so it is not
#: doctrine. Measured 2026-09-04: without this the `expand` route cited "Magic site locmasks".
SKIP_DOCS = ("mod", "event", "format")

#: `mid_ulm` -> `ma_ulm`: the corpus tags each guide with the nation it is about, in the
#: community's era prefixes. An Ulm question should not be answered from a Pythium guide.
ERA_PREFIX = {"early": "ea", "mid": "ma", "late": "la"}

TRAJECTORY = TableSpec("trajectory", {"route": "TEXT", "target": "INTEGER", "score": "REAL", "trigger": "TEXT", "goals": "TEXT"},
                       key=("route",))


class TrajectoryDecider(DeterministicDecider):
    lane = Lane.STRATEGY
    name = "trajectory_v1"
    version = 1
    needs = ("province.owner", "game.map.adjacency", "province.throne", "nation.other.scoregraphs")

    def __init__(self, expand_until: int | None = None, conquer_ratio: float = CONQUER_RATIO, defend_ratio: float = DEFEND_RATIO,
                 skills: bool | str | Path | object | None = None, skill_passages: int = 3, expansion_threshold: float = 0.65, rapid_expansion_turns: int | None = None, expansion_benchmark: dict | None = None, throne_emphasis_turn: int = 24):
        # Legacy coordinate parameters remain readable, but no longer control policy.
        self.expand_until = expand_until
        self.conquer_ratio, self.defend_ratio = float(conquer_ratio), float(defend_ratio)
        self.expansion_threshold = float(expansion_threshold)
        self.throne_emphasis_turn = int(throne_emphasis_turn)
        self.rapid_expansion_turns = rapid_expansion_turns
        self.expansion_benchmark = expansion_benchmark
        if expansion_benchmark is not None:
            if not expansion_benchmark.get('source') or not expansion_benchmark.get('targets'):
                raise ValueError('expansion benchmark requires source and turn targets')
            targets = {int(t): int(n) for t, n in expansion_benchmark['targets'].items()}
            if any(t < 1 or n < 1 for t, n in targets.items()):
                raise ValueError('expansion benchmark targets must be positive')
            self.expansion_benchmark = {**expansion_benchmark, 'targets': targets}
        self.skills = self._library(skills)
        self.skill_passages = int(skill_passages)

    @staticmethod
    def _library(skills):
        """`None`/False = no doctrine. True = the default hybrid index. A path = that index.
        Anything with `.ask` = itself (a test double, or the keyword-only `SkillLibrary`).

        FAIL LOUD AND EARLY: a run that asked for doctrine and cannot have it raises here, at
        construction, rather than a third of the way through a game. The index is a DVC
        artifact and goes missing in a fresh worktree.
        """
        if skills is None or skills is False:
            return None
        if hasattr(skills, "ask"):
            return skills
        try:
            return HybridLibrary() if skills is True else HybridLibrary(Path(skills))
        except (FileNotFoundError, RuntimeError) as exc:
            raise SkillIndexMissing(
                f"the strategy lane was configured with skills but the rules index is not usable: {exc}"
                " -- run `python3 documents/retrieval.py build`") from exc

    @staticmethod
    def corpus_nation(nation_file: str) -> str | None:
        """`mid_ulm` -> `ma_ulm`, so doctrine can be narrowed to our own nation's guides."""
        era, _, name = (nation_file or "").partition("_")
        prefix = ERA_PREFIX.get(era.lower())
        return f"{prefix}_{name.lower()}" if prefix and name else None

    def doctrine(self, route: str, ctx: TurnContext, nation: str | None = None) -> Reason | None:
        """Cited passages for `route`, put on `ctx.skills` and returned as one trace step.

        Retrieval is hybrid and reranked (`documents/retrieval.py`), so precision is the
        reranker's job rather than a hand-tuned term filter. Deduplicated by (document, page)
        and capped at `skill_passages`. Weight 0: doctrine is evidence the trace carries, not
        a force on the choice -- a silent prose-driven route change is exactly what the trace
        exists to prevent.
        """
        if self.skills is None:
            return None
        names = list(ROUTE_SKILLS.get(route, ()))
        seen, passages = set(), []
        for name in names:
            for passage in self.skills.ask(name, limit=self.skill_passages, nation=nation):
                if passage.doc in SKIP_DOCS or (passage.doc, passage.page) in seen:
                    continue
                seen.add((passage.doc, passage.page))
                passages.append(passage)
        passages = sorted(passages, key=lambda p: -p.score)[:self.skill_passages]
        saw = {"route": route, "skills": names, "nation": nation}
        if not passages:
            return Reason("doctrine", saw, "the index answered nothing for this route", 0.0)
        ctx.skills.extend(p.cited() for p in passages)
        return Reason("doctrine", saw, [p.cite for p in passages], 0.0)

    @staticmethod
    def _sequence_goals(candidates, sequence):
        """Order the throne routes by the winning SEQUENCE, not by each throne's own score.

        Parallel build-up, serial execution. Every throne in the plan keeps its route, so
        several can be prepared at once; but only the ONE the sequence authorized for attack
        is allowed to head them, and a throne outside the plan -- or inside it but unfunded
        this turn -- sorts below every plan member. Spreading a force over several targets so
        that none of them clears its own win threshold is dominated play.

        Scores are only re-ordered within the throne routes: the margins that keep existential
        defence above `ascend` are untouched, because nothing here raises a route above the
        highest score the portfolio already produced for a throne.
        """
        if not isinstance(sequence, dict) or not sequence.get("thrones"):
            return candidates
        plan = list(sequence.get("plan") or ())
        execute, prepare = sequence.get("execute"), set(sequence.get("prepare") or ())
        thrones = [c for c in candidates if c.get("route") == "ascend" and c.get("throne_objective")]
        if not thrones:
            return candidates
        ceiling = max(c["score"] for c in thrones)
        rank = {p: i for i, p in enumerate(plan)}

        def tier(candidate):
            province = candidate["throne_objective"].get("province")
            if province == execute:
                return 0
            if province in prepare:
                return 1
            if province in rank:
                return 2      # in the plan, but the purse does not fund it this turn
            return 3

        for candidate in sorted(thrones, key=lambda c: (tier(c), rank.get(
                c["throne_objective"].get("province"), len(plan)), -c["score"])):
            # Step down in the order the sequence chose, never above what the portfolio
            # already justified for the best throne route this turn.
            candidate["score"] = min(candidate["score"], ceiling)
            ceiling = candidate["score"] - 1e-6
            candidate["throne_sequence_tier"] = tier(candidate)
            candidate["basis"] += (
                f"; sequence tier {tier(candidate)} "
                f"({'attack authorized' if tier(candidate) == 0 else 'build-up in parallel' if tier(candidate) == 1 else 'in the plan, unfunded this turn' if tier(candidate) == 2 else 'outside the minimum point set'})")
        return candidates

    # -- the candidate routes, each with a score and the facts it rests on ----------------
    def routes(self, obs: Observation, store, claimed_sites=(), *, throne_threats=None) -> list[dict]:
        from dominions.agent.throne_plan import select as select_throne_plan

        us = obs.nation_id
        own = {p["province_id"] for p in obs.provinces if p["owner"] == us}
        neighbours = {p["province_id"]: p["neighbours"] for p in obs.provinces}
        frontier = set().union(*(set(neighbours.get(o, [])) for o in own)) - own if own else set()
        all_attack_options = [o for o in store.read("belief_attack_option", turn=obs.turn)
                              if o.get("p_win") is not None]
        options = [o for o in all_attack_options if o.get("owner_est") == 0]
        good = [o for o in options if o["p_win"] >= self.expansion_threshold]
        asc = {r["nation"]: r for r in store.read("belief_ascension", turn=obs.turn)}
        scores = obs.nation_scores
        me = scores.get(us, {})
        out = []
        # Opening priority is a policy preference, not an estimated win probability.
        # Recompute from this turn's frontier; combat authorization remains military's job.
        neutral_frontier = sorted(p["province_id"] for p in obs.provinces
                                  if p["province_id"] in frontier and p["owner"] == 0
                                  and p["province_id"] not in obs.thrones)
        benchmark_target = None
        benchmark = self.expansion_benchmark
        if (benchmark and benchmark.get('nation_id') == us
                and benchmark.get('province_records') == len(obs.provinces)):
            targets = benchmark['targets']
            eligible = [t for t in targets if t <= obs.turn]
            if eligible and obs.turn <= max(targets):
                benchmark_target = targets[max(eligible)]
        catchup = benchmark_target is not None and len(own) < benchmark_target
        # THIS TURN, against the engine AI's own measured pace for THIS turn number. The
        # comparison is redone from the live board every turn -- nothing is carried from the
        # last one -- so the pressure appears the turn we fall behind and disappears the turn
        # we catch up. `applicable` is False (with a reason) on any other nation or board.
        treasury = store.read("belief_treasury", turn=obs.turn)
        treasury = treasury[0] if len(treasury) == 1 else {}
        pace = baseline_pace.compare(obs.turn, len(obs.provinces), len(own), nation_id=us,
                                     gold=treasury.get("gold"), income=treasury.get("income"))
        # A frontier remains an expansion opportunity at any turn or empire size.
        # Military must still approve the exact current army and target.
        assessed_targets = {o['to_province'] for o in options}
        viable_targets = {o['to_province'] for o in good}
        expansion_frontier = [p for p in neutral_frontier if p not in assessed_targets or p in viable_targets]
        rapid = bool(own and expansion_frontier)
        expand_score = 1.3 if rapid else 1.0 if good else 0.0
        # BEHIND PACE -- the fire path. Before 2026-09-16 `catchup` was computed and then
        # used for nothing at all: the lane could see it was behind and the route it chose
        # was identical either way, which is a rule with no FIRE side. It now raises expand
        # above `ascend` at ordinary throne utility and above a committed national campaign,
        # for as long as the gap stands. Two limits, both deliberate:
        #   * it NEVER creates a route. `expand_score > 0` means the frontier exists and
        #     military has not refused the odds on it; being behind is not a reason to march
        #     into a fight the odds decider already priced as lost.
        #   * it stays BELOW `BORDER_DEFEND_SCORE`, so survival still outranks it. A nation
        #     that is behind AND being invaded defends. See the note on BORDER_DEFEND_SCORE.
        behind_pace = bool(pace.get("behind")) or catchup
        if behind_pace and expand_score > 0:
            expand_score = CATCHUP_EXPAND_SCORE
        out.append({"route": "expand", "target": None, "score": expand_score, "basis": f"own={len(own)} good_options={len(good)} rapid_expansion={rapid}"
                    + (f"; BEHIND PACE: {pace['basis']}" if pace.get("behind") else ""),
                    "baseline_pace": pace, "behind_pace": behind_pace,
                    "goals": sorted({o["to_province"] for o in good} | set(neutral_frontier)),
                    "preparation_targets": sorted(set(neutral_frontier) - set(viable_targets)),
                    "phase": "rapid_expansion" if rapid else "normal",
                    "benchmark": {"turn": obs.turn, "target": benchmark_target, "actual": len(own),
                                  "behind": catchup, "source": benchmark.get('source') if benchmark else None}})
        mine = asc.get(us)
        # Claim evidence is maintained by the church lane; absent memory means
        # unknown, never that owned throne provinces are already claimed.
        throne_plan = select_throne_plan(obs, mine, claimed_sites)
        from dominions.agent.throne_portfolio import evaluate as evaluate_thrones
        throne_evaluation = evaluate_thrones(obs, ascension=list(asc.values()),
                                             attacks=all_attack_options, claimed_sites=claimed_sites, threats=throne_threats)
        for objective in throne_evaluation['rows']:
            utility = objective['utility']
            if utility <= 0:
                continue
            action, owner = objective['action'], objective['owner']
            target = ((objective.get('threat_nations') or [None])[0] if action == 'defend'
                      else owner if owner not in (None, 0, us) else None)
            route = f'defend:{target}' if action == 'defend' and target is not None else 'ascend'
            # Same utility scale for capture, claim, defense and access denial.
            score = 0.8 + 2 * utility / (utility + 5)
            # THE WIN CONDITION, and its FIRE path. An actionable throne objective is floored
            # at THRONE_DECISIVE_SCORE, which puts it above expansion, conquest and every
            # non-existential defence, and below existential defence alone.
            #
            # The floor fires on FACTS, not on a weight. It used to fire only when `utility`
            # cleared THRONE_PRIORITY_UTILITY, and `utility` is readiness x value -- so while
            # readiness for an unpriced throne was the flat 0.55 guess, a decisive free throne
            # on our own border scored 1.367 against expansion's 1.300 and the floor never
            # fired at all. That margin was 0.067 of pure guess. Correcting the guess to the
            # measured 0.0228 (see configs/throne_portfolio.yaml) would have dropped the win
            # condition BELOW ordinary expansion, which is the opposite of the intent, so the
            # condition is now stated in the terms it always meant, and in FACTS rather than
            # in a weight. Two ways for a throne objective to be actionable:
            #
            #  * ACTIONABLE NOW -- something priced an attack on it, or an army of ours can
            #    actually march to it, or the portfolio published the approach province we
            #    must take first. A force can be pointed at it this turn.
            #  * DECISIVE AND ADJACENT -- taking it closes our remaining point gap outright
            #    and a province of ours borders it. That is the game, one province away.
            #
            # A throne that is merely next to land we own, with no force near it and no odds
            # on it, is SPECULATIVE and is deliberately left below expansion: that is what the
            # flat 0.55 guess used to smuggle over the line. Measured over 979 real turns of
            # v12-round38/39, the old weight ranked a throne nothing could price above one
            # with real odds on 29 turns, and on 29 of those 29 it was the wrong way round.
            #
            # Which of the actionable thrones then LEADS is no longer this floor's business:
            # `_sequence_goals` orders them by the winning point set, so several can be
            # prepared at once while exactly one is authorized to attack.
            actionable = (objective.get('p_capture') is not None
                          or objective.get('army_distance') is not None
                          or bool(objective.get('goals')))
            decisive_and_adjacent = (objective.get('decisive_capture') is True
                                     and (objective.get('own_edges') or 0) > 0)
            if actionable or decisive_and_adjacent or utility >= THRONE_PRIORITY_UTILITY:
                score = max(score, THRONE_DECISIVE_SCORE)
            out.append({'route': route, 'target': target, 'score': score,
                        'basis': f"throne {objective['province']} {action}: utility {utility:.3f}; "
                                 f"points {objective['points']}, travel {objective['army_distance']}, "
                                 f"claimant {objective['claimant_distance']}; policy utility, not probability",
                        'goals': objective.get('goals', [objective['province']]),
                        'phase': action, 'throne_objective': objective,
                        'throne_portfolio': throne_evaluation, 'throne_plan': throne_plan})
        my_army = me.get("army", 0)
        # A reported invasion is evidence even with hidden empire scores.
        # Require explicit own-defender text and linked native participants;
        # lone-commander encounters do not stand in for an invading field army.
        invasions = {}
        for message in getattr(obs, 'messages', []):
            outcome = message.get('battle_outcome') or {}
            summary = message.get('battle_summary') or {}
            replay = summary.get('replay') or {}
            troops = summary.get('counts', {}).get('attacker', {}).get('soldiers', {}).get('total', 0)
            if (outcome.get('report_turn') == obs.turn and outcome.get('observer_side') == 'defender'
                    and summary.get('decoded') and replay.get('defender_nation') == us
                    and type(replay.get('attacker_nation')) is int
                    and replay['attacker_nation'] not in (0, 4, us) and troops > 0):
                invasions.setdefault(replay['attacker_nation'], set()).add(replay['province_id'])
        # WHAT "ABOUT TO LOSE" IS, stated in facts this turn actually shows: a battle in one of
        # our fort provinces (the capital among them), a fort of ours reported under siege, or
        # an attacker one throne point from ascending. Every other confirmed battle is a raid --
        # painful, not fatal, and not a reason to stop playing for the win condition.
        from dominions.agent.siege_reports import defensive_current
        our_forts = {p["province_id"] for p in obs.provinces if p["owner"] == us and p.get("has_fort")}
        besieged = ({r["province"] for r in defensive_current(obs)}
                    | {p["province_id"] for p in obs.provinces
                       if p["owner"] == us and p.get("has_fort") and p.get("under_siege")})
        needed = (mine or {}).get("points_needed")
        about_to_ascend = {n for n, row in asc.items()
                           if n != us and type(needed) is int and needed > 0
                           and type(row.get("points_held")) is int and row["points_held"] >= needed - 1}
        for nation, attacked in sorted(invasions.items()):
            goals = sorted((attacked & own) | {p for p in own
                           if any(a in neighbours.get(p, []) for a in attacked)})
            fatal = sorted(attacked & (our_forts | besieged))
            existential = bool(fatal) or nation in about_to_ascend
            why = (f'our forts {fatal} are the battlefield' if fatal
                   else 'the attacker is one throne point from ascending' if existential
                   else 'field raid: no fort of ours is the battlefield and no attacker is one point from ascending')
            out.append({'route': f'defend:{nation}', 'target': nation,
                        'score': DEFEND_SCORE if existential else RAID_DEFEND_SCORE,
                        'basis': f'current battle reports confirm attacks in {sorted(attacked)}; empire scores not required; '
                                 f'{"EXISTENTIAL" if existential else "raid"}: {why}',
                        'existential': existential, 'goals': goals})
        border_nations = {p["owner"] for p in obs.provinces if p["province_id"] in frontier and p["owner"] not in (0, us)}
        for n in sorted(border_nations):
            row = scores.get(n)
            if not row:
                continue
            ratio = my_army / max(1, row["army"])
            # A low province count is a growth preference, not evidence that
            # independents remain conquerable. It must not permanently remove
            # national campaign candidates after opening expansion has ended.
            if ratio >= self.conquer_ratio and not rapid and not good:
                out.append({"route": f"conquer:{n}", "target": n, "score": 0.6 + min(0.3, (ratio - 1) / 3), "basis": f"army ratio {ratio:.2f} provinces {row['provinces']}",
                            "goals": sorted(p["province_id"] for p in obs.provinces if p["province_id"] in frontier and p["owner"] == n)})
            if n not in invasions and 1 / max(ratio, 1e-6) >= self.defend_ratio:
                # A standing force-ratio threat outranks expansion and conquest, and is in turn
                # outranked by an actionable throne objective and by an existential invasion.
                out.append({"route": f"defend:{n}", "target": n, "score": BORDER_DEFEND_SCORE, "basis": f"their army {row['army']} vs ours {my_army}; generic ratio defense",
                            "goals": sorted(o for o in own if any(neighbours.get(x) and o in neighbours[x] for x in frontier))[:5]})
        return out

    @staticmethod
    def refusals_last_turn(store, turn: int) -> tuple[int, int, list[str]]:
        """What the gate refused LAST turn: (proposed, refused, the distinct reasons).

        The general is entitled to know that the orders did not go out. "We planned conquest
        and every research order was refused" is a strategy fact -- a route nothing can
        execute is not a route -- and it is the one input the lane was missing. It comes from
        the PREVIOUS turn because a refusal this turn happens after the decision, which is the
        correct order of a headquarters (2026-09-04).
        """
        rows = store.read("order_audit", turn=turn - 1)
        refused = [r for r in rows if not r["applied"]]
        reasons = sorted({str(r["reason"]) for r in refused if r["reason"]})
        return len(rows), len(refused), reasons

    def decide(self, obs: Observation, ctx: TurnContext) -> LaneResult:
        from dominions.agent.magic_strategy import candidates_for_turn

        ctx.features["magic_strategy_candidates"] = candidates_for_turn(obs, ctx)
        from dominions.agent.knight_parties import assess as assess_knight_parties

        ctx.features["knight_party_options"] = assess_knight_parties(obs, ctx)
        store = ctx.features.get("beliefs")
        if store is None:
            return self.result(Alternative(plan="no beliefs -- expand"), summary="no beliefs", stance="expand")
        store.register(TRAJECTORY)
        church_memory = ctx.memory.get(Lane.CHURCH, {})
        cands = [c for c in self.routes(obs, store, church_memory.get("claimed_throne_sites", ()),
                                                throne_threats=ctx.features.get("throne_threats"))
                 if not c["route"].startswith("conquer:") or c.get("goals")]
        from dominions.agent.throne_portfolio import evaluate as evaluate_thrones
        ctx.features['throne_portfolio'] = evaluate_thrones(
            obs, ascension=store.read('belief_ascension', turn=obs.turn),
            attacks=store.read('belief_attack_option', turn=obs.turn),
            claimed_sites=church_memory.get('claimed_throne_sites', ()),
            threats=ctx.features.get('throne_threats'))
        # THE WIN IS A POINT TOTAL, so the thrones have to be compared against each other as a
        # SET. The portfolio scores each throne alone and the campaign sizes only the ones we
        # border; neither ever asked which combination reaches the required points soonest, nor
        # which single throne we should actually commit an attack to this turn.
        from dominions.agent.holy_claimant import assess as assess_claimant
        from dominions.agent.throne_sequence import evaluate as sequence_thrones

        # CAN ANYONE CLAIM A THRONE AT ALL? No unit in the game is recruited or summoned above
        # Holy 1, so the answer is a prophet or a forged kit, never a purchase. 41% of the
        # thrones we took (9 of 22) never scored because nothing could claim them.
        ctx.features['holy_claimant'] = assess_claimant(
            obs, prophet_appointed=bool(church_memory.get('prophet')),
            paths=(obs.gods or {}).get(obs.nation_id, {}).get('paths') if getattr(obs, 'gods', None) else None)
        treasury = store.read('belief_treasury', turn=obs.turn)
        ctx.features['throne_sequence'] = sequence_thrones(
            obs, portfolio=ctx.features['throne_portfolio'],
            campaign_rows=store.read('belief_campaign', turn=obs.turn),
            ascension=store.read('belief_ascension', turn=obs.turn),
            treasury=treasury[0] if len(treasury) == 1 else None,
            claimed_sites=church_memory.get('claimed_throne_sites', ()),
            claimant=ctx.features['holy_claimant'])
        cands = self._sequence_goals(cands, ctx.features['throne_sequence'])
        cands = sorted(cands, key=lambda r: -r["score"])
        held = store.read("trajectory", turn=obs.turn - 1)
        held = held[0] if held else None
        from dominions.agent.campaign_focus import select as select_campaign

        campaign_memory = ctx.remember(self.lane)
        from dominions.agent.war_completion import reconcile

        eliminated = reconcile(obs, ctx)
        diplomacy_memory = ctx.remember(Lane.DIPLOMACY)
        previous_campaign = campaign_memory.get('committed_target')
        if previous_campaign is None:
            # Older memory and a newly selected target have no committed_target
            # field yet; None must not hide the actionable campaign_target.
            previous_campaign = campaign_memory.get('campaign_target')
        focus = select_campaign(obs, store, previous=previous_campaign,
                                hostilities=set(diplomacy_memory.get('hostilities', {}))
                                | set(diplomacy_memory.get('declared_wars', {})),
                                eliminated=eliminated,
                                # A pact we declared war on stops vetoing its partner's
                                # ground once its notice has run (`agent/pact_review.py`).
                                pact_cancellations=diplomacy_memory.get('pact_cancellations'))
        campaign_memory['committed_target'] = focus['committed_target']
        campaign_memory['campaign_target'] = focus['target']
        ctx.features['campaign_focus'] = focus
        if focus['target'] is not None and focus['goal_provinces']:
            route = f"conquer:{focus['target']}"
            cands = [c for c in cands if not c['route'].startswith('conquer:')]
            campaign_score = 1.1
            # A remembered national campaign with a current priced force must
            # reach diplomacy.  Leaving ``expand`` at 1.30 above this route
            # creates a loop: diplomacy never declares, then military
            # correctly refuses every national target as "not at war".  The
            # campaign remains one front; expansion is retained as an
            # alternative and may resume when the campaign loses its current
            # actionable support.
            support_rows = focus.get('priced_force_support') or {}
            support = support_rows.get(focus['target'], support_rows.get(str(focus['target']), 0))
            expand_score = max((c['score'] for c in cands if c['route'] == 'expand'), default=1.3)
            protected_route = any(
                c['route'] == 'ascend' or c['route'].startswith('defend:')
                for c in cands if c['score'] > expand_score
            )
            if (support > 0 and not protected_route
                    and (focus.get('committed_target') is not None
                         or previous_campaign == focus['target'])):
                campaign_score = max(campaign_score, expand_score + CAMPAIGN_PROMOTION_MARGIN)
            cands.append({'route': route, 'target': focus['target'], 'score': campaign_score,
                          'basis': 'national expansion objective; local attacks require current combat approval',
                          'goals': focus['goal_provinces']})
            cands.sort(key=lambda c: -c['score'])
        best = cands[0]
        trigger = "start"
        proposed, refused, reasons = self.refusals_last_turn(store, obs.turn)
        # A ROUTE NOTHING CAN EXECUTE IS NOT A ROUTE. If the gate refused every order we
        # proposed last turn, the held route stops being a commitment and has to re-argue its
        # case against the other candidates on score alone.
        blocked = proposed > 0 and refused == proposed
        if held:
            still = next((c for c in cands if c["route"] == held["route"]), None)
            if still and still["score"] > 0 and not blocked and not (best["score"] >= 0.9 and best["route"] != held["route"]):
                best, trigger = still, "held"
            elif blocked:
                trigger = f"blocked: all {refused} order(s) refused last turn ({'; '.join(reasons) or 'no reason recorded'})"
            else:
                trigger = "route exhausted" if not still or still["score"] <= 0 else f"override: {best['route']} scores {best['score']:.2f}"
        store.write("trajectory", [{"turn": obs.turn, "turn_seen": obs.turn, "confidence": 1.0, "basis": best["basis"],
                                    "route": best["route"], "target": best["target"], "score": best["score"], "trigger": trigger,
                                    "goals": json.dumps(best["goals"])}])
        # The pace reading belongs to the TURN, not to the route that won it: whoever spends
        # this turn needs to know we are behind even when the chosen route is `defend`.
        pace = next((c["baseline_pace"] for c in cands if "baseline_pace" in c), None)
        ctx.features["baseline_pace"] = pace
        ctx.features["trajectory"] = {"turn": obs.turn, "route": best["route"], "target": best["target"], "goal_provinces": best["goals"], "phase": best.get("phase", "normal"), "throne_objective": best.get("throne_objective"), "baseline_pace": pace}
        alts = [Alternative(plan=f"{c['route']} ({c['score']:.2f}): {c['basis']}", horizon=10, score=c["score"],
                            features={"route": c["route"], "goals": c["goals"], "campaign_focus": focus}) for c in [best] + [c for c in cands if c is not best]]
        alts[0].trace.append(Reason("route", {"candidates": {c["route"]: round(c["score"], 2) for c in cands}},
                                    f"{best['route']} [{trigger}]", best["score"]))
        if pace and pace.get("applicable"):
            alts[0].trace.append(Reason("baseline pace", {
                "provinces": pace["provinces"], "treasury": pace["treasury"],
                "cohort": pace["cohort"], "games": pace["games"], "source": pace["source"]},
                pace["basis"], CATCHUP_EXPAND_SCORE if pace["behind"] else 0.0))
        if proposed:
            alts[0].trace.append(Reason("last turn", {"proposed": proposed, "refused": refused, "reasons": reasons},
                                        "the orders did not go out" if blocked else "the orders went out", 0.0))
        doctrine = self.doctrine(best["route"], ctx, self.corpus_nation(obs.nation_file))
        if doctrine is not None:
            alts[0].trace.append(doctrine)
        if proposed:
            ctx.features.setdefault("last_turn", {})["refusals"] = {"proposed": proposed, "refused": refused, "reasons": reasons}
        return self.result(*alts, summary=f"trajectory {best['route']} [{trigger}]; candidates: " + ", ".join(f"{c['route']}={c['score']:.2f}" for c in cands)
                                           + (f"; last turn {refused}/{proposed} order(s) refused" if proposed else ""),
                           stance=best["route"])
