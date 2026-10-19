#!/usr/bin/env python3
"""`DiplomaticValue`: one number per OTHER nation, every turn, running from Ally to Enemy.

Plain English. The harness knows a great many separate things about every other nation --
how much ground they hold, whether they are fighting us, whether they are fighting anybody
else, whether their candles are going out, how close they are to a throne win, whether they
signed a pact with us and whether they kept it. Not one of those facts ever got combined
into the one question a player actually asks before committing an army: **is this nation
likely to come at us?**

This tracker writes that answer as a number on a fixed scale:

    -1.0 .............. 0.0 .............. +1.0
    enemy           neutral              ally

Every nation starts at **0.0, neutral**, because that is what we really know about a nation
we have observed nothing about. The score moves only when a real belief row moves it.

## The factors, and where each one comes from

Every factor is normalized into roughly [-1, +1] -- negative pushes toward ENEMY, positive
toward ALLY -- and each carries a weight. The score is the weighted mean over the factors
that are AVAILABLE for that nation this turn, so a nation we know two things about is scored
on those two things rather than being dragged to neutral by six blanks.

| factor | real source | sign |
|---|---|---|
| `at_war_with_us` | `belief_war_status` row for our pair: `fighting` / `open` / `quiet` | enemy |
| `struck_first` | the same row's `evidence` -- the earliest witness kind. `hostility` means THEY hit us first; our own `declared_war` / `attack_mission` / `strategy_route` means we did | enemy, harder when they struck |
| `border_pressure` | the share of OUR frontier provinces that touch a province this nation is believed to own (`belief_province_owner` x the map's real `neighbours`, straight off `Observation.provinces`) | enemy |
| `leader` | `belief_provinces.count_est` -- their holding against ours | enemy when they are bigger |
| `belligerence` | `belief_war_status` -- do they have ANY war with a third party on record | enemy |
| `enemies_elsewhere` | `belief_war_status` -- how many third parties they are ACTIVELY fighting right now | ally (a nation already holding two fronts has less to spend on a third) |
| `losing_ground` | `belief_provinces.trend` -- their own five-turn province delta | enemy when it is negative |
| `throne_race` | `belief_ascension.points_held` against `points_needed` (the game's real `--requiredap`, when the setup provenance carries it; otherwise against the highest `points_held` any nation holds) | enemy |
| `dominion_trend` | `belief_dominion.trend` -- their candle delta from the score rows | enemy when rising, ally when collapsing |
| `pact_standing` | `belief_relation` -- a non-aggression pact the ENGINE confirmed | ally |
| `pact_history` | `belief_peace_offer` (they declined a pact we offered) and a `hostility` witness dated after a standing pact began (they broke it) | enemy |

### The two factors the user asked for that our data collapses into one

"Already fighting on multiple fronts" and "how many of THEIR neighbours are already hostile
to them" are, in everything this project can observe, the SAME measurement: the count of
third-party wars `belief_war_status` holds for that nation. Counting it twice would double
its weight while pretending to two independent readings, so it is counted ONCE, as
`enemies_elsewhere`. That is written into the row's `basis`, not hidden here.

### The two factors that are NOT in the score, and why

* **Their military strength.** `arena/campaign_autopsy.army_strength` prices an army from
  `belief_army_composition`, and that census is built from OUR OWN unit records. We have no
  other nation's unit roster: we see what stood in a battle we fought and nothing else.
  Pointing the scorer at their province count instead would not be their army -- it would be
  `leader` a second time under another name. So it is reported `n/a`, with that reason.
* **Their treasury and income.** Private information in Dominions. `belief_treasury` reads
  OUR nation record; no other nation's gold is in the `.trn` at all. Reported `n/a`.

## The weights are a FIRST CUT

`WEIGHTS` below is an honest guess, not a fitted model. Only `at_war_with_us` is weighted
above the rest, and only because a war in progress is the one signal that is already the
thing being predicted. Whether the ordering this produces really anticipates war is
checkable -- `arena/diplo_value_validate.py` replays finished games and asks whether the
nations this score ranked enemy-ward went on to open a war -- and the weights should move
when that check says they should. Until then the row carries every factor value separately,
so a reader can always see what drove the number instead of trusting the sum.
"""
from __future__ import annotations

import json

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

#: First cut. Every factor weighs one, except a war already in progress -- see the note above.
WEIGHTS: dict[str, float] = {
    "at_war_with_us": 2.0,
    "struck_first": 1.0,
    "border_pressure": 1.0,
    "leader": 1.0,
    "belligerence": 1.0,
    "enemies_elsewhere": 1.0,
    "losing_ground": 1.0,
    "throne_race": 1.0,
    "dominion_trend": 1.0,
    "pact_standing": 1.0,
    "pact_history": 1.0,
}

#: Factors that cannot be computed for another nation from anything this project observes.
#: They are written into every row's `unavailable` list with the reason, so "we did not
#: measure it" never reads as "it measured zero".
NEVER_AVAILABLE = {
    "military_strength": ("their army is not observable -- belief_army_composition is built "
                          "from OUR unit records only; their province count already enters "
                          "the score as `leader` and would be double-counted here"),
    "treasury": ("another nation's gold and income are private in Dominions -- no field of "
                 "the .trn carries them"),
}

#: How many candles of five-turn change count as a full reading. The v12 games record
#: nation-level trends between about -26 and +26 (v12-round20-fresh/g000, turns 60 and 129),
#: so 20 is a full-scale move rather than a round number picked for looks.
CANDLE_SCALE = 20.0

#: Third-party fronts at which `enemies_elsewhere` reads full. Two active wars besides ours
#: is the most any nation holds in the recorded v12 games.
FRONT_SCALE = 2.0

#: Five-turn province loss at which `losing_ground` reads full.
LOSS_SCALE = 3.0

#: The bands, read off the score. Ally and enemy need a real majority of the weight behind
#: them; neutral is a genuine band, not a single point, because a nation we know nothing
#: about and a nation whose signals cancel are both honestly "neutral".
BANDS = ((0.5, "ally"), (0.15, "friendly"), (-0.15, "neutral"), (-0.5, "wary"))

#: `belief_war_status.status` -> how hostile that is, on the factor scale.
WAR_STATUS_VALUE = {"fighting": -1.0, "open": -0.7, "quiet": -0.3}

#: `belief_relation.kind` values that are a pact. Same set `agent/pact_review.PACT_KINDS`
#: uses; listed here rather than imported so this tracker pulls in no decision code.
PACT_KINDS = ("nap", "peace", "alliance")

#: Evidence kinds in `belief_war_status.evidence` that are THEM acting against US, and the
#: ones that are US acting against them. `third_party_war` is neither: it names no aggressor.
THEIR_ACTS = ("hostility",)
OUR_ACTS = ("declared_war", "attack_mission", "strategy_route")


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _number(value):
    if type(value) not in (int, float) or value != value or value in (float("inf"), float("-inf")):
        return None
    return float(value)


def band_for(score: float) -> str:
    for threshold, name in BANDS:
        if score >= threshold:
            return name
    return "enemy"


def combine(factors: dict[str, dict]) -> tuple[float, float]:
    """`(score, weight actually used)` -- the weighted mean over the AVAILABLE factors.

    Dividing by the weight that was really available (rather than by the full table) is what
    keeps two nations comparable when we know more about one than the other: a nation with
    one hostile reading and nothing else scores hostile, instead of being diluted toward
    neutral by the factors we simply could not measure. A nation with nothing available at
    all scores 0.0 -- neutral, the honest starting point, and `used` says it was zero.
    """
    used = sum(f["weight"] for f in factors.values())
    if used <= 0:
        return 0.0, 0.0
    return _clip(sum(f["value"] * f["weight"] for f in factors.values()) / used), used


class DiplomaticValue:
    """Tracker: per turn, per other nation -- one Ally-to-Enemy score and every factor in it."""

    name = "diplo_value"
    version = 1
    needs = ("province.owner", "game.map.adjacency", "nation.other.scoregraphs")

    tables = (
        TableSpec(
            "belief_diplo_value",
            {
                "nation": "INTEGER",
                "score": "REAL",
                "band": "TEXT",
                "weight_used": "REAL",
                "factors": "TEXT",
                "available": "TEXT",
                "unavailable": "TEXT",
            },
            key=("nation",),
            volatility={"score": Volatility.FAST.value, "band": Volatility.FAST.value},
        ),
    )

    # -- the factor readings, each one from exactly one real table ------------------------

    def _war(self, store: BeliefStore, turn: int, us: int) -> tuple[dict, dict]:
        """`({nation -> our war row}, {nation -> count of third-party wars it is fighting})`.

        `belief_war_status` stamps its rows with THIS turn (the belief is held now, the
        evidence is a turn older, which is what its own `turn_seen` records), so the rows for
        this turn are the ones to read -- provided this tracker runs after `WarStatus` in the
        staff, which is how the coordinate wires it.
        """
        ours: dict[int, dict] = {}
        fronts: dict[int, int] = {}
        ever_at_war: set[int] = set()
        for row in store.read("belief_war_status", turn=turn):
            a, b = row.get("nation_a"), row.get("nation_b")
            if a is None or b is None:
                continue
            if us in (a, b):
                ours[b if a == us else a] = row
                continue
            # A war between two OTHER nations. Both of them are belligerent; both of them
            # are spending on a front that is not ours.
            for n in (a, b):
                ever_at_war.add(n)
                if row.get("status") in ("fighting", "open"):
                    fronts[n] = fronts.get(n, 0) + 1
        return ours, {"fronts": fronts, "belligerent": ever_at_war}

    def _border_share(self, obs: Observation, store: BeliefStore) -> dict[int, float]:
        """`{nation -> share of our frontier that touches them}`.

        Our frontier is every province we own that has at least one neighbour believed to be
        owned by SOME other nation (an independent or unseen neighbour is not a frontier with
        a nation). A province of ours touching two nations counts once for each, so the shares
        can sum past one -- that is the real thing being measured: how much of our border each
        nation stands on.
        """
        us = obs.nation_id
        neighbours = {p["province_id"]: tuple(p.get("neighbours") or ()) for p in obs.provinces}
        owner = {r["province"]: r["owner_est"] for r in store.read("belief_province_owner", turn=obs.turn)}
        ours = {pid for pid, o in owner.items() if o == us}
        touching: dict[int, set[int]] = {}
        frontier: set[int] = set()
        for pid in ours:
            for nb in neighbours.get(pid, ()):
                other = owner.get(nb)
                if other is None or other in (0, us):
                    continue
                frontier.add(pid)
                touching.setdefault(other, set()).add(pid)
        if not frontier:
            return {}
        return {n: len(p) / len(frontier) for n, p in touching.items()}

    def _pacts(self, store: BeliefStore, us: int) -> dict[int, dict]:
        """`{nation -> {"since": turn, "kind": kind}}` for every pact the ENGINE confirmed.

        `belief_relation` is written only by `agent/beliefs/peace_offers.py`, and only on an
        acceptance the engine's own turn message reported, so a row here is a fact rather
        than an intention.
        """
        out: dict[int, dict] = {}
        for row in store.read("belief_relation"):
            if row.get("kind") not in PACT_KINDS:
                continue
            a, b = row.get("nation_a"), row.get("nation_b")
            if a is None or b is None or us not in (a, b):
                continue
            partner = b if a == us else a
            since = row.get("since_turn")
            since = int(since) if type(since) is int else None
            prior = out.get(partner)
            if prior is None or (since is not None and prior["since"] is not None and since < prior["since"]):
                out[partner] = {"since": since, "kind": row["kind"]}
        return out

    def _declined(self, store: BeliefStore, turn: int) -> set[int]:
        """Nations that really refused a pact we offered -- the engine's own decline sentence,
        recorded by `belief_peace_offer`. An offer still outstanding is NOT a refusal."""
        return {row["nation"] for row in store.read("belief_peace_offer", turn=turn)
                if row.get("status") == "declined" and row.get("nation") is not None}

    def update(self, obs: Observation, store: BeliefStore) -> None:
        us = obs.nation_id
        if us is None:
            return
        turn = obs.turn

        provinces = {r["nation"]: r for r in store.read("belief_provinces", turn=turn)}
        ascension = {r["nation"]: r for r in store.read("belief_ascension", turn=turn)}
        dominion = {r["nation"]: r for r in store.read("belief_dominion", turn=turn)}
        our_wars, third_party = self._war(store, turn, us)
        border = self._border_share(obs, store)
        pacts = self._pacts(store, us)
        declined = self._declined(store, turn)

        our_count = _number((provinces.get(us) or {}).get("count_est"))
        # The ascension threshold the game was really set up with, when the setup provenance
        # carries it. Where it does not, proximity is reported against the best points_held
        # on the board -- a ratio against a real number rather than an invented target.
        needed = None
        for row in ascension.values():
            candidate = row.get("points_needed")
            if type(candidate) is int and candidate > 0:
                needed = candidate
                break
        best_points = max((row.get("points_held") or 0 for row in ascension.values()), default=0)

        # WHO IS A NATION. The same set `agent/decider.py` and `agent/beliefs/war_status.py`
        # use: the gods we have seen plus the nations with a score row. NOT every owner id in
        # `belief_provinces` -- that table's owners include the engine's non-player holders
        # (owner 4, "Special Monsters", holds ground in the v12 games), and scoring a monster
        # as a diplomatic partner would be a fabricated relationship.
        nations = ({int(n) for n in (obs.nation_scores or {})}
                   | {int(n) for n in (obs.gods or {})}) - {us, 0}

        rows = []
        for nation in sorted(nations):
            factors: dict[str, dict] = {}
            missing: dict[str, str] = dict(NEVER_AVAILABLE)

            def add(name: str, value: float, basis: str) -> None:
                factors[name] = {"value": round(_clip(value), 4), "weight": WEIGHTS[name],
                                 "basis": basis}

            war = our_wars.get(nation)
            if war is not None and war.get("status") in WAR_STATUS_VALUE:
                add("at_war_with_us", WAR_STATUS_VALUE[war["status"]],
                    f"belief_war_status: {war['status']} since turn {war.get('since_turn')}")
                try:
                    evidence = json.loads(war.get("evidence") or "[]")
                except (TypeError, ValueError):
                    evidence = []
                dated = [e for e in evidence if type(e.get("turn")) is int]
                theirs = min((e["turn"] for e in dated if e.get("kind") in THEIR_ACTS), default=None)
                ourss = min((e["turn"] for e in dated if e.get("kind") in OUR_ACTS), default=None)
                if theirs is not None and (ourss is None or theirs <= ourss):
                    add("struck_first", -1.0,
                        f"they struck first: a hostility witness at turn {theirs}")
                elif ourss is not None:
                    # We opened it. They are hostile in fact, which `at_war_with_us` already
                    # carries; their DISPOSITION is not evidenced by a war we started, so this
                    # factor reads neutral rather than hostile.
                    add("struck_first", 0.0,
                        f"we struck first: our own act at turn {ourss}, so their hostility is induced")
                else:
                    missing["struck_first"] = "a war on record with no dated witness on either side"
            else:
                missing["at_war_with_us"] = "no belief_war_status row for this pair this turn"
                missing["struck_first"] = "no war on record with this nation"

            if nation in border:
                add("border_pressure", -border[nation],
                    f"{border[nation]:.0%} of our frontier provinces touch a province believed theirs")
            elif border:
                add("border_pressure", 0.0, "none of our frontier provinces touch this nation")
            else:
                missing["border_pressure"] = "we hold no province with a neighbour believed owned by a nation"

            their_count = _number((provinces.get(nation) or {}).get("count_est"))
            if their_count is not None and our_count is not None and max(their_count, our_count) > 0:
                add("leader", -(their_count - our_count) / max(their_count, our_count),
                    f"belief_provinces.count_est {their_count:.1f} against our {our_count:.1f}")
            else:
                missing["leader"] = "no belief_provinces count for this nation or for us"

            add("belligerence", -1.0 if nation in third_party["belligerent"] else 0.0,
                "belief_war_status records a war of theirs with a third party"
                if nation in third_party["belligerent"]
                else "no war with any third party on record")
            fronts = third_party["fronts"].get(nation, 0)
            add("enemies_elsewhere", min(1.0, fronts / FRONT_SCALE),
                f"{fronts} third-party war(s) they are actively fighting -- capacity spent "
                f"elsewhere. This ONE reading answers both 'fighting on multiple fronts' and "
                f"'their neighbours are hostile to them': in our data they are the same "
                f"measurement, so it is counted once")

            trend = _number((provinces.get(nation) or {}).get("trend"))
            if trend is None:
                missing["losing_ground"] = "no belief_provinces trend for this nation"
            elif trend < 0:
                add("losing_ground", _clip(trend / LOSS_SCALE, -1.0, 0.0),
                    f"belief_provinces.trend {trend:+.1f} over five turns -- they are losing ground")
            else:
                add("losing_ground", 0.0,
                    f"belief_provinces.trend {trend:+.1f}: not losing ground (a GAIN is scored by `leader`)")

            points = (ascension.get(nation) or {}).get("points_held")
            if type(points) is int and points >= 0 and (needed or best_points):
                scale = float(needed or best_points)
                add("throne_race", -min(1.0, points / scale),
                    f"belief_ascension {points} throne point(s) of "
                    + (f"the {needed} this game requires" if needed
                       else f"the {best_points} the best-placed nation holds (the game's "
                            "required total is not in our setup provenance)"))
            else:
                missing["throne_race"] = "no belief_ascension points_held for this nation"

            candles = _number((dominion.get(nation) or {}).get("trend"))
            if candles is None:
                missing["dominion_trend"] = "no belief_dominion trend for this nation this turn"
            else:
                add("dominion_trend", -_clip(candles / CANDLE_SCALE),
                    f"belief_dominion.trend {candles:+.0f} candles over five turns"
                    + (" -- their own dominion is collapsing" if candles < 0 else ""))

            pact = pacts.get(nation)
            if pact is None:
                missing["pact_standing"] = "no belief_relation pact with this nation"
            else:
                add("pact_standing", 1.0,
                    f"belief_relation: {pact['kind']} the engine confirmed, since turn {pact['since']}")

            broke = None
            if pact is not None and pact["since"] is not None and war is not None:
                try:
                    evidence = json.loads(war.get("evidence") or "[]")
                except (TypeError, ValueError):
                    evidence = []
                broke = min((e["turn"] for e in evidence
                             if e.get("kind") in THEIR_ACTS and type(e.get("turn")) is int
                             and e["turn"] > pact["since"]), default=None)
            if broke is not None:
                add("pact_history", -1.0,
                    f"they broke the pact of turn {pact['since']}: a hostility witness at turn {broke}")
            elif nation in declined:
                add("pact_history", -0.5,
                    "belief_peace_offer: they refused a pact we offered (the engine's own decline message)")
            elif pact is not None:
                add("pact_history", 0.5,
                    f"the pact of turn {pact['since']} is on record and no hostility of theirs postdates it")
            else:
                missing["pact_history"] = "we have never concluded or been refused a pact with this nation"

            score, used = combine(factors)
            note = ("factors omitted: "
                    + "; ".join(f"{k} ({v})" for k, v in sorted(missing.items())))
            rows.append({
                "turn": turn,
                "turn_seen": turn,
                # The score is a combination of beliefs that carry their own confidences; it
                # is as good as the weight that was really available, and no better.
                "confidence": round(used / sum(WEIGHTS.values()), 4),
                "basis": (f"weighted mean of {len(factors)} available factor(s), weight {used:g} of "
                          f"{sum(WEIGHTS.values()):g}; weights are a FIRST CUT, unvalidated "
                          f"(arena/diplo_value_validate.py). " + note),
                "nation": nation,
                "score": round(score, 4),
                "band": band_for(score),
                "weight_used": used,
                "factors": json.dumps(factors, sort_keys=True),
                "available": ",".join(sorted(factors)),
                "unavailable": ",".join(sorted(missing)),
            })
        store.write("belief_diplo_value", rows)
