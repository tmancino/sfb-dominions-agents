"""`PlayOutcomes`: what a play was given, what it did, and how well it did -- per fight.

Pair the tactician's chosen play on turn T with a complete binary battle report
on turn T+1. Ambiguous repeated fights at a province are excluded. This is a
partial reward ledger, not a complete model of combat or campaign value.

One row per graded fight, in `belief_play_outcome`:

| group | fields |
|---|---|
| identity | `play_identity` (`<name>@<fingerprint>`), `play_name`, `family`, `playbook_id`, `play_ref` (the play's own id inside the file) |
| trigger | `enemy_size`, `enemy_roles`, `enemy_basis`, `enemy_confidence`, `our_roles`, `squads`, `troops`, `trigger` (the full fact table the `when` clauses read) |
| result | `taken` (did we end up owning it), `our_fought/our_died`, `their_fought/their_died`, `our_loss_gold`, `their_loss_gold`, `exchange` |

`exchange` is the grading number: their gold lost minus ours. It is used instead of win/lose
because most fights are not close to even, and a play that loses a province while trading two
for one is teaching something a win/lose flag hides (the lab's own lesson from gating on win
rate alone).

Counts come from decoded casualty maps. Missing maps and fog-limited reports
are excluded. Unknown replacement prices preserve count labels but leave gold
loss and exchange unknown. Gold exchange excludes gems and mage opportunity costs.
"""
from __future__ import annotations

import json
from collections import Counter

from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.perception import Observation


class PlayOutcomes:
    """Tracker: grade last turn's chosen play against this turn's battle blocks."""

    name = "play_outcomes"
    needs = ("battle.report_own", "unit.own", "province.owner")

    tables = (
        TableSpec("belief_play_outcome",
                  {"province": "INTEGER", "play_identity": "TEXT", "play_name": "TEXT", "family": "TEXT",
                   "playbook_id": "TEXT", "play_ref": "TEXT", "enemy_size": "INTEGER", "enemy_roles": "TEXT",
                   "enemy_basis": "TEXT", "enemy_confidence": "REAL", "our_roles": "TEXT", "squads": "INTEGER",
                   "troops": "INTEGER", "trigger": "TEXT", "taken": "INTEGER", "our_fought": "INTEGER",
                   "our_died": "INTEGER", "their_fought": "INTEGER", "their_died": "INTEGER",
                   "our_loss_gold": "REAL", "their_loss_gold": "REAL", "exchange": "REAL"},
                  key=("province", "play_identity"),
                  volatility={"exchange": Volatility.FIXED.value}),)

    def __init__(self, gamedata_db=None, nation: str = "", era: str = "ma"):
        self.gamedata_db = gamedata_db
        self.nation = nation
        self.era = era
        self._unit_gold: dict[int, float] | None = None

    def _gold(self, type_id: int) -> float | None:
        """Recruitment replacement gold; separate from model features and upkeep."""
        if self._unit_gold is None:
            from dominions.agent.tactics.pricing import gold_costs
            self._unit_gold = gold_costs(self.gamedata_db).copy() if self.gamedata_db else {}
        return self._unit_gold.get(type_id)

    def update(self, obs: Observation, store: BeliefStore) -> None:
        battles = getattr(obs, "battles", None) or []
        if not battles:
            return
        chosen = self._last_choices(store, obs.turn)
        rows = []
        province_counts = Counter(b["province"] for b in battles)
        for battle in battles:
            province = battle["province"]
            if province_counts[province] != 1:
                continue
            pick = chosen.get(province)
            if pick is None:
                continue                      # a fight nothing of ours planned (an event, a defence): not graded here
            casualties = battle.get("casualties") or {}
            # Multi-party battles need attribution beyond this binary play label.
            # An absent side or absent death map is not evidence of zero losses.
            if len(casualties) != 2 or obs.nation_id not in casualties:
                continue
            if any(side.get("unknown") or not all(isinstance(side.get(k), dict)
                    for k in ("fought", "died")) for side in casualties.values()):
                continue
            ours = casualties[obs.nation_id]
            their = next(c for n, c in casualties.items() if n != obs.nation_id)

            def replacement_loss(side):
                total = 0.0
                for unit_type, count in side["died"].items():
                    price = self._gold(int(unit_type))
                    if count and price is None:
                        return None
                    total += (price or 0) * count
                return round(total, 1)

            our_loss, their_loss = replacement_loss(ours), replacement_loss(their)
            owner = {p["province_id"]: p.get("owner") for p in obs.provinces if not p.get("untagged")}.get(province)
            rows.append({
                "turn": obs.turn, "turn_seen": obs.turn, "confidence": 1.0,
                "basis": "decoded binary battle with complete casualty maps; gold replacement only, excludes gems and mage orders",
                "province": province, **pick,
                "taken": None if owner is None or owner < 0 else int(owner == obs.nation_id),
                "our_fought": sum((ours.get("fought") or {}).values()),
                "our_died": sum((ours.get("died") or {}).values()),
                "their_fought": sum((their.get("fought") or {}).values()),
                "their_died": sum((their.get("died") or {}).values()),
                "our_loss_gold": our_loss, "their_loss_gold": their_loss,
                "exchange": (None if our_loss is None or their_loss is None
                             else round(their_loss - our_loss, 1))})
        if rows:
            store.write("belief_play_outcome", rows)

    def _last_choices(self, store: BeliefStore, turn: int) -> dict[int, dict]:
        """`{province: identity fields}` for the play the battle lane chose LAST turn -- the
        one whose orders produced this turn's fights."""
        out: dict[int, dict] = {}
        seen: set[int] = set()
        ambiguous: set[int] = set()
        for row in store.read("decision", turn=turn - 1):
            if row.get("lane") != "battle" or not row.get("trace"):
                continue
            try:
                trace = json.loads(row["trace"])
            except (TypeError, ValueError):
                continue
            book = next((s for s in trace if s.get("step") == "playbook"), None)
            starts = [i for i, s in enumerate(trace) if s.get("step") == "expected fight"]
            for start, stop in zip(starts, starts[1:] + [len(trace)]):
                step = trace[start]
                # The lane emits one contiguous trace per source province. Looking
                # across the whole turn assigns the first play to every battle and
                # adds every province's squads to every training example.
                context = trace[start + 1:stop]
                saw, profile = step.get("saw") or {}, step.get("concluded") or {}
                province = saw.get("at")
                if province is None:
                    continue
                province = int(province)
                if province in seen:
                    # A merged force requires a bundle label. This table describes
                    # one play, so it cannot safely attribute a converging attack.
                    ambiguous.add(province)
                seen.add(province)
                choices = [s for s in context if s.get("step") == "chosen"]
                if len(choices) != 1:
                    continue
                chosen = choices[0]
                from dominions.agent.tactics import naming
                profile_obj = _ProfileView(profile)
                intent = "assault" if saw.get("at") != saw.get("from") else "defend"
                play_name = naming.name_for(self.nation or "nation", self.era, turn - 1, profile_obj, intent)
                fingerprint = (book or {}).get("saw", {}).get("fingerprint", "")
                squads = [s for s in context if s.get("step") == "squad formed"]
                out[int(province)] = {
                    "play_identity": naming.identity(str(play_name), fingerprint),
                    "play_name": str(play_name), "family": play_name.family,
                    "playbook_id": (book or {}).get("saw", {}).get("id", ""),
                    "play_ref": (chosen.get("saw") or {}).get("play", ""),
                    "enemy_size": profile.get("size"), "enemy_roles": json.dumps(profile.get("roles") or {}),
                    "enemy_basis": profile.get("basis"), "enemy_confidence": profile.get("confidence"),
                    "our_roles": json.dumps(sorted({r for s in squads for r in (s.get("saw") or {}).get("roles", [])})),
                    "squads": len(squads), "troops": sum((s.get("saw") or {}).get("n", 0) for s in squads),
                    "trigger": json.dumps({"profile": profile, "chosen": chosen.get("saw"),
                                           "refused": [s.get("saw", {}).get("play") for s in context
                                                       if s.get("step") == "play refused"]}),
                }
        return {province: pick for province, pick in out.items() if province not in ambiguous}


class _ProfileView:
    """The few `ForceProfile` attributes `naming` reads, over a stored dict."""

    def __init__(self, data: dict):
        self._d = data or {}

    @property
    def known(self) -> bool:
        return bool(self._d) and self._d.get("basis") not in (None, "unknown")

    @property
    def nation(self) -> int | None:
        return self._d.get("nation")

    @property
    def shares(self) -> dict[str, float]:
        roles = self._d.get("roles") or {}
        total = sum(roles.values()) or 1
        return {r: n / total for r, n in roles.items()}
