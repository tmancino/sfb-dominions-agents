#!/usr/bin/env python3
"""`AttackOdds`: "if I marched THIS stack to THAT province, would we win?" -- answered for
every stack we have and every province it can reach, as a belief table, every turn.

It is an INPUT, not a decision (documents/agent-harness-loops.md B2 -> B4): the military
lane chooses among these rows, and the political gate there decides which rows may even
be chosen. Each row carries the odds, the model that priced them and the beliefs it
priced them from, so the post-game grader can score the odds against what happened
when a stack did march.

Rows: `belief_attack_option(from_province, to_province, owner_est, p_win, model, stack_n,
stack_cmds)`; `p_win` is NULL when no model can price the target -- a nation's province
until the ArmyCompositionModel and the nation outcome model exist, or an independent
province we have neither sighted (`belief_indep`) nor fought at (`belief_indep_revealed`).
NULL is "no belief", never "safe".
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import joblib
from dominions.agent.battle_environment import attach
from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation
from dominions.arena.indep_outcome import features

MIN_TROOPS = 1
_PD_MEMORY_DEFAULT = object()


def _is_commander(u: dict) -> bool:
    """A unit is a commander when perception says so (`is_commander`, from the .trn's
    commander records); a unit without that key falls back to "no squad" -- which also
    matches an unassigned recruit, so callers with real observations get the key."""
    return bool(u["is_commander"]) if "is_commander" in u else u.get("squad_id") is None


# Legacy normaliser retained for historical dataset readers. Runtime economic
# valuations use recruitment prices; probability features do not contain gold.
def unit_gold_cost(basecost: int) -> float:
    """A unit's gold cost from gamedata's `basecost`. Values of 10000 and above carry a
    flag in the ten-thousands (Ulm's Infantry, Black Plate Infantry and Commander read
    10010, the Sapper 10020, a War Dog 7 -- measured 2026-09-03); the gold is the
    remainder. Priced raw, a 24-troop stack cost 240,240 gold and every attack's
    expected loss swamped its value, so the lane held forever."""
    return float(basecost % 10000) if basecost >= 10000 else float(basecost)


from dominions.agent.movement import (
    border_refusal,
    load_traits,
    season_heat_shift,
    water_entry_refusal,
)


class AttackOdds:
    needs = ("unit.own", "province.owner", "game.map.adjacency", "garrison.two_lines")
    name = "attack_odds"
    version = 1
    tables = (
        TableSpec(
            "belief_attack_option",
            {
                "from_province": "INTEGER",
                "to_province": "INTEGER",
                "owner_est": "INTEGER",
                "p_win": "REAL",
                "target_est": "REAL",
                "ratio": "REAL",
                "exp_loss_troops": "REAL",
                "exp_loss_gold": "REAL",
                "stack_gold": "REAL",
                "model": "TEXT",
                "stack_n": "INTEGER",
                "stack_cmds": "TEXT",
            },
            key=("from_province", "to_province"),
            volatility={"p_win": Volatility.FAST.value},
        ),
        # AGGREGATE FORCE, RECORDED BUT NOT ACTED ON (2026-09-10).
        #
        # Every row in belief_attack_option comes from ONE source province, so "these three
        # stacks, together, against that province" is not a thought this harness can have --
        # while in Dominions it is the central one, since stacks arriving from several
        # provinces on the same turn resolve as a single battle.
        #
        # Measured on a native Easy-AI batch (three games, same code and config): the games
        # diverged at turn 4-6 with near-identical armies, on whether the best stack cleared
        # the 0.50 ratio veto. g001 held its army together (ratio 0.51), waited to turn 7 and
        # ran to 0.37 provinces/turn and peak 28; g000 attacked at turn 4 with part of its
        # force, lost a third of its army and finished at 0.17/turn, eliminated turn 157.
        #
        # Offline replay of g000's recorded turns 1-40 (110 target-observations) prices the
        # one-move coalition: single-stack ratio median 0.16, coalition median 0.23, and 14
        # targets (13%) that a coalition clears 0.50 on where no single stack does -- every
        # one of them on a turn that passed ZERO attacks. Real, aimed at the dead turns, and
        # not sufficient alone.
        #
        # This table exists so the LIVE model prices real coalitions on real states before
        # anything acts on them: the offline figure assumed every soldier in an owned
        # neighbour can move and fight, which ignores leadership capacity, so it is an upper
        # bound. No lane reads this table. Emitting coupled move orders is the next slice and
        # is not to be written on the estimate alone -- the expansion-gate change earlier the
        # same day was built on that kind of inference and its A/B found nothing in 3 games.
        TableSpec(
            "belief_coalition_option",
            {
                "to_province": "INTEGER",
                "owner_est": "INTEGER",
                "source_provinces": "TEXT",
                "target_est": "REAL",
                "ratio": "REAL",
                "stack_n": "INTEGER",
                "stack_cmds": "TEXT",
                "best_single_ratio": "REAL",
            },
            key=("to_province",),
        ),
        # REVEALED NATIONAL GARRISON, from a fought battle's own report -- not a guess and
        # not a passive sighting (2026-09-14, following a user suggestion: "attack with a
        # scout or small sacrificial force to reveal all intel"). `trn_garrisons`'s
        # passive independent-province hover record does not cover national-owned
        # provinces at all; the ONLY honest way to learn a nation's real garrison
        # composition is to have actually fought there, which the native battle log
        # already names units for exactly like a real player's battle replay would. This
        # is what `national_assessment` prefers over the (often empty, for a national
        # target) passive `garrison_report` once at least one real fight has happened.
        TableSpec(
            "belief_national_garrison",
            {
                "province": "INTEGER",
                "nation": "INTEGER",
                "composition": "TEXT",
            },
            key=("province",),
        ),
        # REVEALED INDEPENDENT GARRISON -- the same battle report, for the side the table
        # above deliberately skipped (2026-09-18). `_record_revealed_national_garrisons`
        # excluded nation 0, so a fight at an INDEPENDENT province threw its own ground
        # truth away and the target kept its prior-inflated `belief_indep` guess. Worse:
        # `IndependentsModel` marks a province `stale` once a battle sighting lands there,
        # and `update()` drops stale rows, so after a fight an independent target became
        # UNPRICEABLE -- fighting there made us know less than before.
        #
        # That is exactly the case the 400-battle throne study measured (documents/
        # strategy-doctrine-gap-review-part3-2026-09-18.md section 21): two INDEPENDENT-held
        # thrones the model priced 34 points too low and 46-62 points too high, on a
        # composition it had only ever guessed at. The user's ruling that followed --
        # "attack with a small suicide force ... in order to determine exactly what is
        # there" -- only pays if the reveal actually lands, and for an independent province
        # it did not.
        #
        # `composition` is who FOUGHT (the native roster's start-of-battle line-up, the
        # same list a human player's battle replay shows). `survivors` is who was left
        # where the native summary table decoded it, and is NULL otherwise -- never a
        # guess. Pricing prefers `survivors` when known, because that is what a later
        # attack would meet.
        TableSpec(
            "belief_indep_revealed",
            {
                "province": "INTEGER",
                "composition": "TEXT",
                "survivors": "TEXT",
                "fought_turn": "INTEGER",
            },
            key=("province",),
        ),
    )

    def __init__(
        self,
        model: Path | str,
        loss_model: Path | str | None = None,
        gamedata_db: Path | None = None,
        experimental_national_model: Path | str | None = None,
        experimental_attribute_fallback: bool = False,
        experimental_gnn_config: Path | str | None = None,
    ):
        bundle = joblib.load(Path(model))
        self.vectorizer, self.model = bundle["vectorizer"], bundle["model"]
        self.model_name = f"indep_outcome@{Path(model).name}"
        self.loss = joblib.load(Path(loss_model)) if loss_model else None
        self.national = (
            joblib.load(Path(experimental_national_model)) if experimental_national_model else None
        )
        if (
            self.national is not None
            and self.national.get("schema") != "experimental_national_combat_v1"
        ):
            raise ValueError("unsupported experimental national combat model")
        if loss_model:
            self.model_name += f"+loss@{Path(loss_model).name}"
        self.gnn_fallback = None
        if experimental_gnn_config is not None:
            if gamedata_db is None:
                raise ValueError("GNN fallback requires gamedata")
            from dominions.agent.beliefs.gnn_fallback import Fallback

            self.gnn_fallback = Fallback(experimental_gnn_config, gamedata_db)
        self.attribute_fallback = None
        self.unit_gold: dict[int, float] = {}
        self.unit_names: dict[int, str] = {}
        self.water_types: set[int] = set()
        self.river_types: set[int] = set()
        self.mountain_types: set[int] = set()
        if gamedata_db:
            import sqlite3

            with sqlite3.connect(str(gamedata_db)) as db:
                self.unit_names = {
                    int(i): name for i, name in db.execute("SELECT id, name FROM BaseU")
                }
                # No turn here: this runs once, at construction, and only the unit-trait
                # sets are kept. The SEASON belongs to the turn the option is priced on,
                # so it is passed at the decision below, never frozen into the model.
                traits = load_traits(db)
                self.water_types = traits["water"]
                self.river_types = traits["river"]
                self.mountain_types = traits["mountain"]
            from dominions.agent.tactics.pricing import gold_costs

            self.unit_gold = gold_costs(gamedata_db).copy()
            if experimental_attribute_fallback:
                from dominions.agent.beliefs.attribute_fallback import AttributeTransfer

                self.attribute_fallback = AttributeTransfer(gamedata_db, self.unit_names)

    def _defender_lines(self, belief: dict) -> dict[str, int]:
        """Match the training extractor's name-keyed defender composition.

        Beliefs retain engine type IDs; DictVectorizer silently drops those if
        passed directly into a model trained on names. Combine same-name types
        exactly as the training extractor does. Named historical rows still work.
        """
        named: Counter = Counter()
        for key, count in json.loads(belief["lines"]).items():
            if str(key).isdecimal():
                name = getattr(self, "unit_names", {}).get(int(key))
                if name is None:
                    raise ValueError(
                        f"unresolved defender type {key}; attack model requires gamedata names"
                    )
            else:
                name = str(key)
            named[name] += int(count)
        return dict(named)

    def _feats(self, army: list[dict], turn: int, belief: dict) -> dict:
        troops = [u for u in army if not _is_commander(u)]
        cmds = [u for u in army if _is_commander(u)]
        return features(
            Counter(u["type_id"] for u in troops),
            len(troops),
            len(cmds),
            turn,
            self._defender_lines(belief),
            float(belief["est_total"]),
        )

    @staticmethod
    def missing_composition(row, vectorizer):
        """Vocabulary coverage only; this does not establish calibrated support.

        DictVectorizer silently drops unseen troop types and defender names.
        Such forces cannot use this model as evidence for attack authorization.
        """
        vocabulary = getattr(vectorizer, "vocabulary_", None)
        if vocabulary is None:
            return None
        composition = (
            key
            for key, value in row.items()
            if value > 0
            and (
                (key.startswith("a") and key[1:].isdigit())
                or (key.startswith("d_") and key not in {"d_vis_n", "d_est_total"})
            )
        )
        return sorted(key for key in composition if key not in vocabulary)

    @staticmethod
    def composition_supported(row, vectorizer):
        return AttackOdds.missing_composition(row, vectorizer) == []

    def independent_support(self, army, turn, belief):
        row = self._feats(army, turn, belief)
        gnn = getattr(self, "gnn_fallback", None)
        assessment = None
        if gnn:
            self.gnn_estimate(army, turn, belief)
            assessment = gnn.last_assessment
        return {
            "gnn_fallback": assessment,
            "attribute_transfer": self.attribute_projection(row, self.vectorizer),
            "turn": turn,
            "current_injuries": current_injuries(army, turn),
            "win_missing_composition": self.missing_composition(row, self.vectorizer),
            "loss_model_present": self.loss is not None,
            "loss_missing_composition": (
                self.missing_composition(row, self.loss["vectorizer"]) if self.loss else None
            ),
            "unmodeled_commander_inventory": [
                {"instance_id": u["instance_id"], "inventory": u["combat_inventory"]}
                for u in army if _is_commander(u)
                and u.get("combat_inventory", {}).get("turn") == turn
                and u["combat_inventory"].get("known") is True
                and (u["combat_inventory"].get("items_by_slot")
                     or any(u["combat_inventory"].get("carried_resources", {}).values()))
            ],
            "commander_build_coverage": "not established; count-only commander features",
            "basis": "feature vocabulary only; not calibration or deployment authorization",
        }

    def attribute_projection(self, row, vectorizer):
        fallback = getattr(self, "attribute_fallback", None)
        if fallback is None or self.composition_supported(row, vectorizer):
            return None
        return fallback.project(row, vectorizer)

    def supported_features(self, row, vectorizer):
        if self.composition_supported(row, vectorizer):
            return row
        projection = self.attribute_projection(row, vectorizer)
        return projection["features"] if projection is not None else None

    def priceable_row(self, army, turn, belief, vectorizer):
        """This stack's feature row, with any soldier the model has no column for left out.

        A stack the model covers completely is built and priced exactly as before -- the
        trim only ever happens on a row that would otherwise have been refused outright.

        Returns None when the trim cannot rescue the row: either nothing priceable is left
        standing, or a DEFENDER column is missing. Thinning our OWN ranks can never fix a
        defender the model has never seen, and pricing against a defender line the model
        cannot read would turn a refusal into an over-estimate -- the one direction this
        must never move. That case keeps the old refusal.
        """
        row = self._feats(army, turn, belief)
        if self.composition_supported(row, vectorizer):
            return row
        if no_priceable_troops(army, vectorizer):
            return None
        trimmed = self._feats(priceable_force(army, vectorizer), turn, belief)
        return trimmed if self.composition_supported(trimmed, vectorizer) else None

    def independent_refusal(self, army, turn, belief):
        """Explain the same ordered guards used by independent inference."""
        if no_healthy_troops(army, turn):
            return "independent model does not cover current injuries"
        army = healthy_force(army, turn)
        # A stack with nothing priceable left keeps the ORIGINAL wording, naming every
        # column it lacks: that case really is a whole-stack refusal and always was. Once
        # some soldiers can be priced, only what the trim could NOT fix is reported -- a
        # defender column -- so the reason never names a body that no longer gates it.
        priceable = (army if no_priceable_troops(army, self.vectorizer)
                     else priceable_force(army, self.vectorizer))
        missing = self.missing_composition(
            self._feats(priceable, turn, belief), self.vectorizer)
        if missing is None:
            return "independent model composition vocabulary unavailable"
        if missing:
            return "unsupported combat composition vocabulary: " + ", ".join(missing)
        return "independent model returned an invalid probability"

    def p_win_indep(self, army: list[dict], turn: int, belief: dict) -> float | None:
        if getattr(self, "gnn_fallback", None) is not None:
            estimate = self.gnn_estimate(army, turn, belief)
            return estimate[0] if estimate is not None else None
        if no_healthy_troops(army, turn):
            return None
        army = healthy_force(army, turn)
        row = self.priceable_row(army, turn, belief, self.vectorizer)
        if row is None:
            row = self.supported_features(self._feats(army, turn, belief), self.vectorizer)
        if row is None:
            fallback = self.gnn_estimate(army, turn, belief)
            return fallback[0] if fallback is not None else None
        probability = float(self.model.predict_proba(self.vectorizer.transform([row]))[0, 1])
        return probability if math.isfinite(probability) and 0 <= probability <= 1 else None

    def p_win_sizes(self, army, turn, belief, sizes):
        """Price proportional troop compositions in one model batch; no monotonic assumption."""
        import math

        if getattr(self, "gnn_fallback", None) is not None:
            raise ValueError("GNN sizing requires explicit candidate armies; legacy size curve disabled")
        if current_injuries(army, turn):
            raise ValueError("unsupported current injuries in size curve")
        if not self.composition_supported(self._feats(army, turn, belief), self.vectorizer):
            raise ValueError("unsupported combat composition in size curve")
        counts = Counter(u["type_id"] for u in army if not _is_commander(u))
        total = sum(counts.values())
        if not total:
            raise ValueError("no observed troop composition")
        commanders = sum(_is_commander(u) for u in army)
        lines = self._defender_lines(belief)
        rows = []
        for size in sizes:
            quotas = {tid: n * size / total for tid, n in counts.items()}
            scaled = {tid: math.floor(n) for tid, n in quotas.items()}
            remainder = size - sum(scaled.values())
            for tid in sorted(quotas, key=lambda t: (-(quotas[t] - scaled[t]), t))[:remainder]:
                scaled[tid] += 1
            rows.append(
                features(
                    {tid: n for tid, n in scaled.items() if n},
                    size,
                    commanders,
                    turn,
                    lines,
                    float(belief["est_total"]),
                )
            )
        probabilities = self.model.predict_proba(self.vectorizer.transform(rows))[:, 1]
        if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
            raise ValueError("invalid model probabilities in size curve")
        return probabilities

    def gnn_estimate(self, army, turn, belief, *, replacement_prices=None):
        """Explicit current replacement costs affect loss value, never combat features."""
        import math

        prices = self.unit_gold
        if replacement_prices is not None:
            if any(type(k) is not int or not isinstance(v, (int, float))
                   or not math.isfinite(v) or v < 0 for k, v in replacement_prices.items()):
                raise ValueError('invalid replacement prices')
            prices = {**prices, **replacement_prices}
        fallback = getattr(self, "gnn_fallback", None)
        return fallback.independent(army, turn, belief, prices) if fallback else None

    def expected_loss(
        self, army: list[dict], turn: int, belief: dict
    ) -> tuple[float | None, float | None, float]:
        """(expected troops lost, their gold, the stack's gold) -- losses None without a loss model."""
        troops = [u for u in army if not _is_commander(u)]
        stack_gold = sum(self.unit_gold.get(u["type_id"], 0.0) for u in troops)
        if getattr(self, "gnn_fallback", None) is not None:
            estimate = self.gnn_estimate(army, turn, belief)
            return estimate[1:] if estimate is not None else (None, None, stack_gold)
        if self.loss is None or no_healthy_troops(army, turn):
            fallback = self.gnn_estimate(army, turn, belief)
            return fallback[1:] if fallback is not None else (None, None, stack_gold)
        # `stack_gold` above stays the WHOLE stack's value -- that is what is really at
        # risk. Only the loss FEATURES are restricted to the bodies the model can read.
        army = healthy_force(army, turn)
        row = self.priceable_row(army, turn, belief, self.loss["vectorizer"])
        if row is None:
            row = self.supported_features(
                self._feats(army, turn, belief), self.loss["vectorizer"])
        if row is None:
            fallback = self.gnn_estimate(army, turn, belief)
            return fallback[1:] if fallback is not None else (None, None, stack_gold)
        share = float(self.loss["model"].predict(self.loss["vectorizer"].transform([row]))[0])
        if not math.isfinite(share):
            return None, None, stack_gold
        share = min(1.0, max(0.0, share))
        return share * len(troops), share * stack_gold, stack_gold

    def _record_revealed_national_garrisons(self, obs: Observation, store: BeliefStore) -> None:
        """Turn a fought battle's own report into durable intel -- honest, not a guess.

        `obs.battles` already decodes every battle's real participants (the same data a
        human player's own battle replay would show); nothing here reads a hidden save
        file the current game state would not surface to a real player who fought that
        fight. `Battle.composition(nation)` names every unit TYPE and COUNT on one side,
        which is strictly more complete than the passive independent-garrison hover
        record (`formats/trn_garrisons.py`, which does not cover national-owned provinces
        at all) -- this is the mechanism a 2026-09-14 user suggestion named directly:
        "attack with a scout or small sacrificial force to reveal all intel". One
        cheap commander pinging a province is enough; the reveal does not require
        winning."""
        rows = []
        for battle in obs.battles or ():
            sides = battle.get("sides") or {}
            if obs.nation_id not in sides:
                continue
            for nation in sides:
                if nation in (0, obs.nation_id):
                    continue
                composition = (battle.get("composition") or {}).get(nation)
                if not composition:
                    continue
                rows.append({
                    "turn": obs.turn, "turn_seen": obs.turn, "confidence": 1.0,
                    "basis": "revealed by a fought battle's own report",
                    "province": battle["province"], "nation": nation,
                    "composition": json.dumps({str(k): v for k, v in composition.items()}),
                })
        if rows:
            store.write("belief_national_garrison", rows)

    @staticmethod
    def _battle_survivors(obs: Observation, province: int) -> dict[int, int] | None:
        """Who the INDEPENDENT side still had standing when the fight ended, or None.

        The native battle summary (`formats/trn_battle_summary`, reached through the
        inbox's `battle_summary`) is the one witness that counts both sides before AND
        after. It is read here only for the side we did not fight for, and only when the
        engine's own death accounting resolved (`killed` is not None for every type) --
        a summary whose counts INCREASED refuses to name casualties, and a refusal is
        carried through as "unknown", never as zero. Province defence is its own group
        and is deliberately left out: independents raise none, and folding it in would
        inflate the very number this exists to make exact."""
        for message in obs.messages or ():
            summary = message.get("battle_summary") or {}
            if not summary.get("decoded"):
                continue
            if (summary.get("replay") or {}).get("province_id") != province:
                continue
            by_type = (summary.get("counts_by_type") or {}).get("defender")
            if not by_type:
                continue
            survivors: dict[int, int] = {}
            for type_id, roles in by_type.items():
                standing = 0
                for role in ("soldiers", "commanders"):
                    counts = roles.get(role) or {}
                    if counts.get("killed") is None and counts.get("total"):
                        return None         # the engine refused to account for these deaths
                    standing += int(counts.get("survived") or 0)
                if standing:
                    survivors[int(type_id)] = standing
            return survivors
        return None

    def _record_revealed_independent_garrisons(self, obs: Observation, store: BeliefStore) -> None:
        """The same reveal as above, for the independent side the table above skips.

        A battle we LOST reports this just as fully as one we won -- verified on the real
        turn files under `~/.dominions6/savedgames` (2026-09-18): 15 of 15 battles our
        nation lost carried the whole enemy start-of-battle line-up by type, including two
        where our attacking force was a SINGLE commander (`cap_g024` turn 9 against 34
        independents, `h020` turn 40 against 40 plus province defence). That is the
        measurement the probe-attack idea stands on."""
        rows = []
        for battle in obs.battles or ():
            sides = battle.get("sides") or {}
            if obs.nation_id not in sides or 0 not in sides:
                continue
            composition = (battle.get("composition") or {}).get(0)
            if not composition:
                continue
            survivors = self._battle_survivors(obs, battle["province"])
            rows.append({
                "turn": obs.turn, "turn_seen": obs.turn, "confidence": 1.0,
                "basis": ("revealed by a fought battle's own report"
                          + ("; survivors from the native summary" if survivors is not None
                             else "; survivors unknown, start-of-battle line-up only")),
                "province": battle["province"], "fought_turn": obs.turn,
                "composition": json.dumps({str(k): v for k, v in composition.items()}, sort_keys=True),
                "survivors": (None if survivors is None
                              else json.dumps({str(k): v for k, v in survivors.items()}, sort_keys=True)),
            })
        if rows:
            store.write("belief_indep_revealed", rows)

    def _revealed_independent_belief(self, store: BeliefStore | None, province: int) -> dict | None:
        """A belief dict priced from a real fight at `province`, or None if we never fought.

        Shaped exactly like a `belief_indep` row so the model sees no difference: `lines`
        and `est_total` are the ONLY two fields `_feats` reads. `est_total` is the count
        itself, not a count times a prior ratio -- there is nothing left to estimate once
        the engine has listed the units."""
        if store is None:
            return None
        row = store.latest("belief_indep_revealed", province=province)
        if row is None:
            return None
        known = json.loads(row["survivors"]) if row["survivors"] else json.loads(row["composition"])
        if not known:
            return None
        return {
            "lines": json.dumps(known, sort_keys=True),
            "est_total": float(sum(int(v) for v in known.values())),
            "confidence": 1.0,
            "fought_turn": int(row["fought_turn"]),
            "basis": f"belief_indep_revealed:{row['basis']}@{row['fought_turn']}",
        }

    def _revealed_garrison_report(self, store: BeliefStore | None, province: int) -> dict | None:
        """The most recent battle-revealed composition for `province`, any past turn."""
        if store is None:
            return None
        row = store.latest("belief_national_garrison", province=province)
        if row is None:
            return None
        return json.loads(row["composition"])

    def national_estimate(self, army, obs, target, *, pd_memory=_PD_MEMORY_DEFAULT):
        """Explicit experimental estimate, using only the pre-action player view."""
        if pd_memory is _PD_MEMORY_DEFAULT:
            pd_memory = getattr(self, "_pd_memory_store", None)
        return self.national_assessment(army, obs, target, pd_memory=pd_memory)[0]

    def national_assessment(self, army, obs, target, *, pd_memory=_PD_MEMORY_DEFAULT):
        """Return estimate and an explicit current-state abstention reason."""
        if pd_memory is _PD_MEMORY_DEFAULT:
            pd_memory = getattr(self, "_pd_memory_store", None)
        if getattr(self, "gnn_fallback", None) is not None:
            from dominions.agent.beliefs.national_hypothesis import build
            from dominions.agent.gem_investment import current_replacement_prices

            hypothesis = build(obs, target, unit_names=self.unit_names, pd_memory=pd_memory)
            if hypothesis is None:
                return None, "national target observation unavailable"
            estimate = self.gnn_estimate(
                army, obs.turn, hypothesis,
                replacement_prices=current_replacement_prices(obs),
            )
            return estimate, None if estimate is not None else "national GNN hypothesis unavailable"
        if self.national is None:
            return None, "national model unavailable"
        # Current national features omit injury effects; composition support
        # cannot establish support for a known injured rider or mount, so the injured
        # bodies are left out of the features and the answer is a lower bound.
        if no_healthy_troops(army, obs.turn):
            return None, "national model does not cover current injuries"
        army = healthy_force(army, obs.turn)
        from dominions.arena.combat_pairs import pre_action_inputs
        from dominions.arena.national_outcome import strategic_features

        inputs = pre_action_inputs(obs, target)
        # A fought battle's revealed composition is strictly more complete than the
        # passive garrison report (which does not exist at all for a national-owned
        # target -- `formats/trn_garrisons.py` covers independents only) and it is real
        # evidence, not an estimate: prefer it whenever we have it.
        revealed = self._revealed_garrison_report(getattr(self, "_pd_memory_store", None), target)
        if revealed:
            inputs["garrison_report"] = revealed
        if not inputs.get("garrison_report"):
            from dominions.agent.beliefs.combat_features import EMPTY_REPORT_SCHEMAS
            from dominions.formats.message_intel import confirmed_empty_standing_army

            empty = confirmed_empty_standing_army(inputs.get('target') or {}, obs.turn)
            if not empty:
                return None, "national target has no visible garrison report"
            # Ask the CAPABILITY, not one schema name. v5 introduced the
            # reported-empty feature and v6 kept it; naming v5 alone silently
            # switched this branch off the moment the model was retrained on v6.
            if self.national.get('feature_schema') not in EMPTY_REPORT_SCHEMAS:
                return None, "national model does not encode confirmed-empty standing-army reports"
        inputs["deployment"] = {"units": army}
        x = [strategic_features(inputs, schema=self.national.get('feature_schema', 'combat_pre_action_v1'))]
        support = getattr(self.national["win"], "supports", None)
        if support is not None and not support(x[0]):
            return None, "national model does not support combat features"
        probability = float(self.national["win"].predict_proba(x)[0, 1])
        share = float(self.national["loss"].predict(x)[0])
        if not math.isfinite(probability) or not 0 <= probability <= 1 or not math.isfinite(share):
            return None, "national model returned invalid probability or loss share"
        share = min(1.0, max(0.0, share))
        troops = [u for u in army if not _is_commander(u)]
        gold = sum(self.unit_gold.get(u["type_id"], 0.0) for u in troops)
        return (probability, share * len(troops), share * gold, gold), None

    def update(self, obs: Observation, store: BeliefStore) -> None:
        # Direct deployment/military callers use national_assessment's ordinary
        # three-argument form. Keep the store on this tracker only after an
        # update establishes the current game context; a fresh tracker has no
        # cross-game memory to leak.
        self._pd_memory_store = store
        self._record_revealed_national_garrisons(obs, store)
        self._record_revealed_independent_garrisons(obs, store)
        turn = obs.turn
        own = {p["province_id"] for p in obs.provinces if p["owner"] == obs.nation_id}
        neighbours = {p["province_id"]: p["neighbours"] for p in obs.provinces}
        provinces = {p["province_id"]: p for p in obs.provinces}
        terrain = {p["province_id"]: p.get("terrain") for p in obs.provinces}
        seen_owner = {p["province_id"]: p["owner"] for p in obs.provinces}
        indep = {
            b["province"]: b for b in store.read("belief_indep", turn=turn) if not b.get("stale")
        }
        owners = {
            b["province"]: b["owner_est"] for b in store.read("belief_province_owner", turn=turn)
        }
        by_prov: dict[int, list[dict]] = {}
        for u in obs.units:
            by_prov.setdefault(u["province"], []).append(u)
        from dominions.agent.combat_package_pipeline import ready_commanders
        combatants = ready_commanders(obs)
        rows = []
        for src, army in by_prov.items():
            cmds = [u["instance_id"] for u in army if _is_commander(u)]
            troops = sum(1 for u in army if not _is_commander(u))
            if src not in own or not cmds or (troops < MIN_TROOPS and not combatants.intersection(cmds)):
                continue
            # Never silent: a priced row says how much of its own stack the model was
            # allowed to look at, so a lower bound is never mistaken for the real odds.
            hurt = len(injured_units(army, turn))
            # Same promise for the second way a body falls outside the model: its TYPE has
            # no column at all (a hired mercenary, a unit no training game ever fielded).
            # It is named separately from an injury because the reader must be able to tell
            # "hurt" from "never modelled" -- and because this one is what silenced a whole
            # batch (see `unpriceable_troops`).
            outside = len(unpriceable_troops(healthy_force(army, turn), self.vectorizer))
            lower_bound = (
                f"; priced on {len(army) - hurt} of {len(army)} bodies -- {hurt} currently "
                "injured are outside the model's vocabulary and count for nothing here "
                "(lower bound)"
            ) if hurt else ""
            lower_bound += (
                f"; priced without {outside} soldier(s) whose type has no column in the "
                "combat composition vocabulary -- they march and fight but count for "
                "nothing here (lower bound)"
            ) if outside else ""
            for dst in neighbours.get(src, []):
                if dst in own:
                    continue
                owner = owners.get(dst, seen_owner.get(dst, 0))
                base = {
                    "turn": turn,
                    "turn_seen": turn,
                    "from_province": src,
                    "to_province": dst,
                    "owner_est": owner,
                    "stack_n": troops,
                    "stack_cmds": json.dumps(cmds),
                    "model": self.model_name,
                }
                refusal = water_entry_refusal(army, terrain.get(dst), self.water_types)
                refusal = refusal or border_refusal(
                    army,
                    provinces[src],
                    provinces.get(dst, {"province_id": dst}),
                    self.river_types,
                    self.mountain_types,
                    season_shift=season_heat_shift(turn),
                )
                if refusal:
                    rows.append(
                        {
                            **base,
                            "p_win": None,
                            "target_est": None,
                            "ratio": None,
                            "exp_loss_troops": None,
                            "exp_loss_gold": None,
                            "stack_gold": None,
                            "confidence": 0.0,
                            "basis": refusal,
                        }
                    )
                    continue
                # A FIGHT OUTRANKS A SIGHTING. A province we have actually fought at is
                # priced from the engine's own roster, not from the visible-pair prior --
                # and it is priced at all, which a stale `belief_indep` row is not.
                belief, from_battle = indep.get(dst), False
                if owner == 0:
                    revealed = self._revealed_independent_belief(store, dst)
                    if revealed is not None and (
                            belief is None or revealed["fought_turn"] >= int(belief["turn_seen"])):
                        belief, from_battle = revealed, True
                if owner == 0 and belief is not None:
                    b = attach(belief, obs, dst)
                    lt, lg, sg = self.expected_loss(army, turn, b)
                    est = float(b["est_total"])
                    probability = self.p_win_indep(army, turn, b)
                    rows.append(
                        {
                            **base,
                            "p_win": probability,
                            "model": (
                                "experimental_gnn_ensemble"
                                if getattr(self, "gnn_fallback", None)
                                else self.model_name
                            ),
                            "target_est": est,
                            "ratio": troops / max(1.0, est),
                            "exp_loss_troops": lt,
                            "exp_loss_gold": lg,
                            "stack_gold": sg,
                            "confidence": b["confidence"] if probability is not None else 0.0,
                            "basis": (
                                "experimental GNN fallback; calibration unverified"
                                if getattr(self, "gnn_fallback", None)
                                else "experimental attribute-transfer fallback; calibration unverified"
                                if self.attribute_projection(self._feats(army, turn, b), self.vectorizer)
                                else b["basis"] if from_battle
                                else f"belief_indep:{b['basis']}"
                            ) + lower_bound if probability is not None
                            else self.independent_refusal(army, turn, b),
                        }
                    )
                elif owner == 0:
                    rows.append(
                        {
                            **base,
                            "p_win": None,
                            "target_est": None,
                            "ratio": None,
                            "exp_loss_troops": None,
                            "exp_loss_gold": None,
                            "stack_gold": None,
                            "confidence": 0.0,
                            "basis": "no belief_indep row for the target",
                        }
                    )
                else:
                    estimate, abstention = self.national_assessment(
                        army, obs, dst, pd_memory=store)
                    if estimate is None:
                        rows.append(
                            {
                                **base,
                                "p_win": None,
                                "target_est": None,
                                "ratio": None,
                                "exp_loss_troops": None,
                                "exp_loss_gold": None,
                                "stack_gold": None,
                                "confidence": 0.0,
                                "basis": abstention,
                            }
                        )
                    else:
                        p, lt, lg, sg = estimate
                        rows.append(
                            {
                                **base,
                                "p_win": p,
                                "target_est": None,
                                "ratio": None,
                                "exp_loss_troops": lt,
                                "exp_loss_gold": lg,
                                "stack_gold": sg,
                                "confidence": 0.0,
                                "model": ("experimental_gnn_national_hypothesis" if getattr(self, "gnn_fallback", None)
                                          else "EXPERIMENTAL national combat v1; uncalibrated"),
                                "basis": ("player report plus provisional PD/standing-army assumptions; uncalibrated"
                                          if getattr(self, "gnn_fallback", None)
                                          else "explicit experimental model; player-visible report; no promotion")
                                         + lower_bound,
                            }
                        )
        store.write("belief_attack_option", rows)

        # Aggregate force, recorded only (see the belief_coalition_option TableSpec). The
        # target's believed strength and the best ratio any SINGLE stack managed are taken
        # from the rows just priced, so the comparison is like-for-like: same beliefs, same
        # turn, the only difference being whether the force is pooled.
        est_by_dst: dict[int, float] = {}
        best_by_dst: dict[int, float] = {}
        for r in rows:
            dst_id = r["to_province"]
            if r.get("target_est"):
                est_by_dst[dst_id] = float(r["target_est"])
            if r.get("ratio") is not None:
                best_by_dst[dst_id] = max(best_by_dst.get(dst_id, 0.0), float(r["ratio"]))
        pooled = coalition_rows(
            turn=turn, own=own, neighbours=neighbours, units=obs.units,
            nation_id=obs.nation_id, target_est=est_by_dst, owners=owners,
            best_single=best_by_dst,
        )
        for r in pooled:  # the column is TEXT; the function stays list-valued for callers
            r["source_provinces"] = json.dumps(r["source_provinces"])
        store.write("belief_coalition_option", pooled)


def coalition_rows(turn, own, neighbours, units, nation_id, target_est, owners,
                   best_single=None):
    """Aggregate-force options: every owned neighbour that could reach one target, pooled.

    The existing generator walks `for src, army in by_prov: for dst in neighbours[src]`, so
    each option is one stack against one province and `ratio = troops / est` is computed on
    that stack alone. Dominions resolves all arrivals at a province on a turn as ONE battle,
    so the pooled force is the quantity that actually decides the fight.

    Pure and side-effect free so it can be exercised without a store, a model or a save.

    WHAT IS DELIBERATELY NOT DONE HERE: no movement cost, leadership capacity, commander
    availability or already-committed check. Those only ever REMOVE contributors, so this is
    an upper bound on the pooled force -- which is the honest shape for a measurement whose
    job is to find out whether the real number is worth acting on. A version that fed orders
    would have to apply them.
    """
    contributors: dict[int, list[int]] = {}
    troops: dict[int, int] = {}
    for u in units:
        if u.get("nation") != nation_id:
            continue
        prov = u.get("province")
        if prov not in own:
            continue
        if _is_commander(u):
            contributors.setdefault(prov, []).append(u["instance_id"])
        elif not u.get("is_mount"):
            troops[prov] = troops.get(prov, 0) + 1

    rows = []
    for dst, est in sorted(target_est.items()):
        if dst in own or not est:
            continue
        # A source contributes only if it can move (has a commander) and has something to send.
        sources = sorted(
            p for p in neighbours.get(dst, [])
            if p in own and contributors.get(p) and troops.get(p)
        )
        if len(sources) < 2:
            continue  # one stack is the option the existing generator already emits
        pooled = sum(troops[p] for p in sources)
        cmds = [c for p in sources for c in contributors[p]]
        rows.append({
            "turn": turn,
            "turn_seen": turn,
            "to_province": dst,
            "owner_est": owners.get(dst, 0),
            "source_provinces": sources,
            "target_est": float(est),
            "ratio": pooled / max(1.0, float(est)),
            "stack_n": pooled,
            "stack_cmds": json.dumps(sorted(cmds)),
            "best_single_ratio": (best_single or {}).get(dst),
            # Not a calibrated probability: arithmetic over observed own units against a
            # believed target strength, with no movement or leadership feasibility applied.
            # 0.0 so nothing downstream can mistake it for a priced opinion.
            "confidence": 0.0,
            "basis": (f"pooled {pooled} soldier(s) from {len(sources)} owned neighbour(s) "
                      f"{sources} vs est {float(est):.0f}; upper bound -- leadership "
                      f"capacity and commander availability not applied; measurement only"),
        })
    return rows


def current_injuries(army, turn):
    """Known current conditions omitted by the legacy composition-only models."""
    return any((u.get("afflictions") or {}).get("turn") == turn
               and any((u.get("afflictions") or {}).get(k) is True
                       for k in ("limp", "chest_wound", "experimental_march_risk")) for u in army)


def injured_units(army, turn):
    """Which bodies in `army` the composition-only models may not look at, by instance id.

    A rider and its mount are one fighter on the field and the flags are read separately
    for each half (`formats/unit_afflictions`), so an injury on either half disqualifies
    both. A body with no `instance_id` cannot be addressed individually, so it is named by
    its position instead; the caller only ever asks "is this one excluded?"."""
    def key(unit):
        return unit.get("instance_id", id(unit))

    flagged = {key(u) for u in army if current_injuries([u], turn)}
    riders = {key(u): u.get("rider_iid") for u in army if u.get("is_mount")}
    linked = {rider for iid, rider in riders.items() if iid in flagged and rider is not None}
    linked |= {iid for iid, rider in riders.items() if rider in flagged}
    return flagged | linked


def healthy_force(army, turn):
    """The part of `army` the composition-only models are actually allowed to price.

    The models carry no injury feature at all, so for years the guard above was applied to
    the WHOLE stack: one limping body vetoed the odds for every soldier standing beside it.
    Measured on the finished game `v12-round22/g001` (coordinate `dominions_ulm_ma.199`,
    turn 100): province 67 held 228 of our bodies and ONE of them was limping, and that one
    body left all four of its attack options unpriced -- 284 of the ~700 options priced
    after turn 79 in that game abstained for this reason alone, and the army, by then 378
    Clockwork Horrors and 166 Mechanical Men deep, never fought a single battle before the
    nation was eliminated at turn 111.

    Dropping the injured bodies instead of the whole stack keeps the promise the guard was
    written to keep -- no model ever sees a body it has no feature for -- and makes the
    answer a LOWER bound: the excluded bodies do march and do fight, they are simply
    counted as contributing nothing. The abstention survives for the case it was really
    describing, a force with no healthy soldier left in it."""
    hurt = injured_units(army, turn)
    return [u for u in army if u.get("instance_id", id(u)) not in hurt]


def unpriceable_troops(army, vectorizer):
    """Which SOLDIERS in `army` the composition model has no column for, by instance id.

    THE MERCENARIES VETOED THE ARMY. The independent-outcome model is a `DictVectorizer`
    over per-type attacker columns (`a<type_id>`, 622 of them in the shipped bundle), and
    `missing_composition` above refuses the whole row when any one of them is absent --
    exactly the all-or-nothing shape `healthy_force` was written to end for injuries.
    Measured read-only on the finished batch `v12-round39` (coordinate
    `dominions_ulm_ma.199`), g000 turn 200: province 68 held 889 of our soldiers, of which
    TWENTY -- hired Bekryde, a Bekryde Hunter and one Bear Tribe Warrior, types 1592/3689/
    3836/3837, none of them an Ulm unit and none in the model's vocabulary -- left the
    whole stack unpriced against the free throne at province 63 (270 defenders, ratio 3.3).
    Across that batch 19-54 % of every attack option carried no odds at all, and
    `unsupported combat composition vocabulary` was the largest or second-largest reason in
    all four games.

    Only soldiers are named: `_feats` builds the per-type columns from the NON-commander
    bodies, so a commander contributes nothing but a head-count and can never be the
    missing column. A vectorizer with no vocabulary is "no belief about coverage" and
    excludes nobody, which leaves the existing refusal to fire as before."""
    vocabulary = getattr(vectorizer, "vocabulary_", None)
    if vocabulary is None:
        return set()
    return {
        u.get("instance_id", id(u))
        for u in army
        if not _is_commander(u) and f"a{u.get('type_id')}" not in vocabulary
    }


def priceable_force(army, vectorizer):
    """`army` minus the soldiers this model has no column for -- a LOWER bound, never a lift.

    The same promise `healthy_force` keeps: no model is ever shown a body it has no feature
    for. The excluded soldiers still march and still fight; they are counted as
    contributing nothing, so the resulting probability understates our force and can never
    manufacture an attack the model would have called a loss."""
    unpriceable = unpriceable_troops(army, vectorizer)
    return [u for u in army if u.get("instance_id", id(u)) not in unpriceable]


def no_priceable_troops(army, vectorizer):
    """True only when the stack has soldiers and NONE of them can be priced.

    This is the case the whole-stack refusal was really describing: asking the composition
    model for an empty line of battle. A stack the model covers completely is unchanged."""
    if not any(not _is_commander(u) for u in army):
        return False
    return not any(not _is_commander(u) for u in priceable_force(army, vectorizer))


def no_healthy_troops(army, turn):
    """The old all-or-nothing veto, narrowed to the case it actually describes.

    An army with no injury in it is unchanged (False, as before -- including the empty
    army, which the old guard also let through). Otherwise the guard still fires, but only
    when nothing the model may read is left standing: either every body is excluded, or
    every SOLDIER is, which would ask the composition model to price an empty line of
    battle -- a number it was never fit on."""
    if not current_injuries(army, turn):
        return False
    healthy = healthy_force(army, turn)
    if not healthy:
        return True
    return any(not _is_commander(u) for u in army) and not any(
        not _is_commander(u) for u in healthy
    )
