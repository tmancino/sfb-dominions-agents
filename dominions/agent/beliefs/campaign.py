"""`CampaignPlan`: the ordered list of provinces we intend to take, and what each one costs.

Plain English. Taking one province is a decision; taking a map is a CAMPAIGN. This tracker
turns the per-province odds into a sequence: every province we can reach, easiest first, each
with the force needed to make winning near-certain rather than merely likely, and each marked
`ready` (go now), `building` (buy this much more first), `blocked` (politics forbids it, or
nothing can price it) or `unreachable` (a known THRONE nothing can price from where we stand:
carried anyway, because a target we cannot see is a target we can never plan for).

The force is answered in the four currencies a province actually costs:

| currency | how it is sized |
|---|---|
| troops | the smallest stack whose modelled odds clear `TARGET_ODDS` -- searched, not guessed |
| leadership | that stack divided by what our commanders can lead |
| mage support | mages whose paths could matter (a stated placeholder until battle simulation) |
| gems | what those mages would spend -- REFUSED today, because nothing decodes the gem stock |

`TARGET_ODDS` defaults to 0.90: attack when it is nearly certain, build when it is not. The
size floor stays as a second gate underneath, because the odds model learned the in-game AI's
target SELECTION and reads high on fights it would never pick (measured: 0.84-0.88 for stacks
that were then wiped out).

Rows in `belief_campaign`: `province`, `order` (1 = next), `p_win_now`, `troops_now`,
`troops_needed`, `commanders_needed`, `gold_needed`, `status`, `basis`.
"""
from __future__ import annotations

import json
import math

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.perception import Observation

#: Attack only when the model says it is nearly certain; below this, BUILD.
TARGET_ODDS = 0.90
#: The most troops worth searching for -- a stack no fort can raise is not a plan.
MAX_STACK = 500
#: What one soldier costs, until the economy lane states its own price. GA gene.
TROOP_GOLD = 10.0


class CampaignPlan:
    """Tracker: the attack sequence, easiest first, with the force each target needs."""

    name = "campaign"
    needs = ("unit.own", "province.owner", "game.map.adjacency", "province.throne")

    tables = (
        TableSpec("belief_campaign",
                  {"province": "INTEGER", "seq": "INTEGER", "p_win_now": "REAL", "troops_now": "INTEGER",
                   "troops_needed": "INTEGER", "commanders_needed": "INTEGER", "mages_needed": "INTEGER",
                   "gems_needed": "REAL", "gold_needed": "REAL", "status": "TEXT", "target_est": "REAL",
                   "owner_est": "INTEGER"},
                  key=("province",),
                  volatility={"p_win_now": Volatility.FAST.value, "status": Volatility.FAST.value}),)

    def __init__(self, target_odds: float = TARGET_ODDS, troop_gold: float = TROOP_GOLD,
                 commander_leads: float = 100.0, commander_gold: float = 10.0, max_stack: int = MAX_STACK):
        self.target_odds = float(target_odds)
        self.troop_gold = float(troop_gold)
        self.commander_leads = float(commander_leads)
        self.commander_gold = float(commander_gold)
        self.max_stack = int(max_stack)

    def update(self, obs: Observation, store: BeliefStore) -> None:
        options = store.read("belief_attack_option", turn=obs.turn)
        thrones = self._throne_targets(obs, store)
        if not options and not thrones:
            return
        odds = self._odds_model(store)
        garrisons = {r["province"]:r for r in store.read("belief_indep", turn=obs.turn) if not r.get("stale")}
        rows = []
        for option in options:
            province = option["to_province"]
            p_now = option.get("p_win")
            troops_now = int(option.get("stack_n") or 0)
            target = option.get("target_est")
            if p_now is None:
                # WHY it cannot be attacked matters. A nation's province is not unpriceable in
                # principle -- it is forbidden until we are at war, and nothing models its army
                # yet; an independent province with no belief row genuinely cannot be priced.
                # Calling both "blocked" hid the fact that the map held no independent target
                # at all, which is the real reason a game sat still (2026-09-03).
                owner = option.get("owner_est")
                if owner:
                    size = self._visible_strength(obs, province)
                    needed = self._troops_by_ratio(size) if size else None
                    rows.append(self._row(obs, province, option, None, troops_now, needed, "needs_war",
                                          f"held by nation {owner}: attack needs a war, and no army model prices it "
                                          f"(force sized from {size or 0} visible defenders, a floor not a probability)"))
                else:
                    # NOTHING SIZED THIS is not the same fact as ALREADY RESOURCED. Until
                    # 2026-09-21 this branch passed `troops_now` as the requirement, so every
                    # unpriceable row came out with `troops_needed == troops_now` and read, to
                    # every later reader, as a target fully paid for and merely blocked. It was
                    # an artefact of refusing to size it. Live v12-round40 carried 19 such rows
                    # across four games, all of them showing a perfect match they had not earned.
                    rows.append(self._row(obs, province, option, None, troops_now, None, "blocked",
                                          "independent province with no garrison belief -- nothing prices it, "
                                          "and nothing has sized the force it would take"))
                continue
            army = [u for u in getattr(obs, "units", []) if u.get("nation") == obs.nation_id
                    and u.get("province") == option["from_province"]]
            visible = self._visible_strength(obs, province)
            needed = (self._troops_for_target(odds, option, obs.turn, army, garrisons.get(province), visible)
                      if odds else self._troops_by_ratio(target, visible))
            status = "ready" if (p_now >= self.target_odds and needed is not None
                                 and troops_now >= needed) else "building"
            rows.append(self._row(obs, province, option, p_now, troops_now, needed, status,
                                  f"target {self.target_odds:.0%}"))
        # EVERY KNOWN THRONE, not only the ones we happen to border. `belief_attack_option`
        # holds this turn's frontier, so a throne two hops away produced no row at all and the
        # planner could not even see it as a target. Measured on live v12-round40: g000 tracked
        # 1 of its 4 thrones, g001 1 of 4, g002 1 of 4, g003 2 of 4 -- while in g000 a rival sat
        # one throne point from ending the game.
        priced = {row["province"] for row in rows}
        for province, throne in sorted(thrones.items()):
            if province in priced:
                continue
            size = self._visible_strength(obs, province)
            rows.append(self._row(obs, province, {"from_province": None}, None, 0,
                                  self._troops_by_ratio(None, size), "unreachable",
                                  f"throne worth {throne['level']} point(s), holder {throne['holder']}: no attack "
                                  f"option prices it from anywhere we stand this turn "
                                  f"(force floor from {size or 0} visible defenders)"))
        # easiest first among targets we may actually take; a province that needs a war, and
        # one nothing prices, sort after every real option rather than heading the plan
        rank = {"ready": 0, "building": 1, "needs_war": 2, "blocked": 3, "unreachable": 4}
        rows.sort(key=lambda r: (rank[r["status"]],
                                 max(0, (r["troops_needed"] or 0) - r["troops_now"]),
                                 -(r["p_win_now"] or 0)))
        # The public campaign summary has one row per target. Keep the best
        # ranked source, rather than allowing later weaker sources to overwrite it.
        best_by_target = {}
        for row in rows:
            best_by_target.setdefault(row["province"], row)
        selected = list(best_by_target.values())
        for seq, row in enumerate(selected, start=1):
            row["seq"] = seq
        store.write("belief_campaign", selected)

    # -- sizing -------------------------------------------------------------------------
    def _row(self, obs, province, option, p_now, troops_now, needed, status, basis) -> dict:
        # `needed is None` means NOTHING SIZED IT. It must stay None all the way into the
        # row, so no reader can mistake an unsized target for a fully resourced one.
        extra = max(0, needed - troops_now) if needed is not None else 0
        commanders = math.ceil(extra / self.commander_leads) if extra else 0
        source = option.get("from_province")
        return {"turn": obs.turn, "turn_seen": obs.turn, "confidence": 1.0,
                "basis": (f"source {source}: {basis}" if source is not None else basis),
                "province": province, "seq": 0, "p_win_now": p_now, "troops_now": troops_now,
                "troops_needed": None if needed is None else int(needed), "commanders_needed": commanders,
                # mage support and its gems are not sized until a battle simulation exists;
                # stated as unknown rather than guessed (allocator refuses gem claims anyway)
                "mages_needed": 0, "gems_needed": None,
                "gold_needed": round(extra * self.troop_gold + commanders * self.commander_gold, 1),
                "status": status, "target_est": option.get("target_est"), "owner_est": option.get("owner_est")}

    @staticmethod
    def _throne_targets(obs: Observation, store: BeliefStore) -> dict:
        """Every known throne that is not already ours, from `belief_throne`.

        `ThroneModel` runs before this tracker, so its rows are this turn's. It falls back to
        the observation itself, because a throne is visible to every player from turn 1 and
        there is no reason for the plan to go blind if the tracker is not composed.
        """
        own = {int(p["province_id"]) for p in (getattr(obs, "provinces", None) or ())
               if p.get("owner") == obs.nation_id}
        out = {}
        try:
            rows = store.read("belief_throne", turn=obs.turn)
        except Exception:                      # noqa: BLE001 -- an absent table is not an error
            rows = []
        for row in rows or []:
            pid = row.get("province")
            if type(pid) is int and pid not in own and type(row.get("level")) is int and row["level"] > 0:
                out[pid] = {"level": row["level"], "holder": row.get("holder")}
        if not out:
            for raw, throne in (getattr(obs, "thrones", None) or {}).items():
                pid = int(raw)
                level = (throne or {}).get("level")
                if pid not in own and type(level) is int and level > 0:
                    out[pid] = {"level": level, "holder": None}
        return out

    @staticmethod
    def _visible_strength(obs: Observation, province: int) -> int:
        """How many enemy units we have actually SEEN in a province -- a floor on its garrison,
        never an estimate of the rest."""
        return sum(int(s.get("count", 1)) for s in (getattr(obs, "sightings", None) or [])
                   if s.get("province") == province and s.get("nation") != obs.nation_id)

    def _troops_by_ratio(self, target_est, visible=0) -> int | None:
        """Without a model: the size floor's own answer, 1.2 x the believed garrison.

        `visible` is the fallback evidence -- enemy bodies we have actually SEEN there. A
        nation's province has no `belief_indep` row and carries no `target_est`, so before
        2026-09-21 this returned `ceil(0 * 1.2) == 0` for every one of them: the plan asserted
        that attacking a defended enemy province required no troops at all. Measured on live
        v12-round40, that was EVERY enemy-held row in all four games (7/7, 7/7, 9/9, 1/1
        building, plus every `ready` row), so the campaign could never ask the economy to fund
        an attack on a rival -- including on a rival's THRONE. Zero is a real answer only when
        we have really seen an empty province; absent any evidence at all the honest answer is
        None, not nothing-required.
        """
        estimate = float(target_est) if type(target_est) in (int, float) else 0.0
        floor = max(estimate, float(visible or 0))
        if floor <= 0:
            return 0 if target_est is not None else None
        return int(math.ceil(floor * 1.2))

    def _troops_for_target(self, odds, option, turn, army, garrison, visible=0):
        """Smallest tested proportional composition clearing the model threshold.

        Every size is evaluated in one batch: tree-model probabilities need not
        increase monotonically. Missing source/garrison evidence uses the stated
        ratio heuristic over whatever defenders we have actually SEEN, never fabricated
        type-zero troops, empty enemy lines, or a zero requirement.
        """
        if not army or garrison is None:
            return self._troops_by_ratio(option.get("target_est"), visible)
        sizes = list(range(1, self.max_stack + 1))
        try:
            probabilities = list(odds.p_win_sizes(army, turn, garrison, sizes))
            if len(probabilities) != len(sizes) or any(not math.isfinite(float(p)) or not 0 <= p <= 1 for p in probabilities):
                raise ValueError("invalid probability curve")
        except (KeyError, ValueError, TypeError, AttributeError):
            return self._troops_by_ratio(option.get("target_est"), visible)
        return next((n for n,p in zip(sizes,probabilities) if p >= self.target_odds),
                    self._troops_by_ratio(option.get("target_est"), visible))

    @staticmethod
    def _odds_model(store: BeliefStore):
        """The `AttackOdds` tracker's own model, when the staff carries one: a callable
        `p_win_sizes(army, turn, garrison, sizes)`. None when no model is composed, and then the
        ratio floor answers instead -- never a guess dressed as a probability."""
        model = getattr(store, "_attack_odds_model", None)
        return model

    @staticmethod
    def attach_odds_model(store: BeliefStore, tracker) -> None:
        """Let the plan reuse the composed `AttackOdds` model without importing it."""
        store._attack_odds_model = tracker



def next_target(store: BeliefStore, turn: int) -> dict | None:
    """The province the campaign wants next: the first `ready` row, else the first `building`
    one (what the economy should be paying for)."""
    rows = sorted(store.read("belief_campaign", turn=turn), key=lambda r: r["seq"])
    ready = [r for r in rows if r["status"] == "ready"]
    building = [r for r in rows if r["status"] == "building"]
    return (ready or building or [None])[0]


def campaign_gold(store: BeliefStore, turn: int) -> float:
    """What the NEXT target still needs in gold -- the economy lane's real claim."""
    target = next_target(store, turn)
    return float(target["gold_needed"]) if target else 0.0


def as_json(store: BeliefStore, turn: int) -> str:
    return json.dumps([{k: r[k] for k in ("seq", "province", "status", "p_win_now", "troops_now",
                                          "troops_needed", "commanders_needed", "gold_needed")}
                       for r in sorted(store.read("belief_campaign", turn=turn), key=lambda r: r["seq"])])
