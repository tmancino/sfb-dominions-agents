#!/usr/bin/env python3
"""`ProvinceValue`: what a province is WORTH to us, as a belief, every turn -- so an
attack can be judged by expected gain, not by odds alone (documents/agent-harness-loops.md
B4; user direction 2026-09-03: value the province's full effects and its contribution
to winning, then weigh the chance of winning against the expected cost).

`belief_province_value(province, gems, fort, income_proxy, win_contribution, value_gold,
components)`:
- `gems`            gem income per turn: exact for our own provinces (the record field),
                    else the prior's mean for that province on this map
- `fort`            a fort seen there (exact when seen), else the prior's frequency
- `income_proxy`    visible population times observed own income per capita, labelled
                    as an estimate; zero/unknown when income or population is missing.
                    This does not decode enemy income or predict unrest/scales changes.
- `win_contribution` P(we win | we hold this province in this turn band) minus the base
                    win rate, learned from the lake on THIS map (the prior); a province
                    the prior has no row for gets 0 with basis "no prior"
- `value_gold`      the one number the decider ranks by: gems x GEM_GOLD x HORIZON
                    + fort x FORT_GOLD + income_proxy x HORIZON + win_contribution x WIN_GOLD

The gold weights are stated constants (a dot param), not learned; the grader scores
`win_contribution` against outcomes and `gems`/`fort` against the god view. The prior
is map-specific and says so (`map` in its header); a game on another map with this prior
is refused, not mis-valued.
"""
from __future__ import annotations

import json
from pathlib import Path

# ONE TABLE. These used to be this module's own gold constants (fort 600, horizon 20, throne
# 4000) beside the scoring contract's (fort 1000, horizon 10, throne 5000): a province read
# 6,522 gold here and 500 in the ruler (2026-09-05). The rates now come from agent/value.py --
# the dot's [value] params -- unless a caller overrides them explicitly. The names stay for
# callers that import them; they are the contract's defaults.
from dominions.agent import value as _value
from dominions.agent.beliefs.store import BeliefStore, TableSpec
from dominions.agent.beliefs.tracker import Volatility
from dominions.agent.types import Observation

GEM_GOLD = 15.0       # a gem's gold-equivalent (alchemy 15:1; recruit_mix.COST_WEIGHTS['gems'])
FORT_GOLD = _value.GOLD_PER["forts"]
WIN_GOLD = _value.WIN_GOLD
THRONE_GOLD = _value.GOLD_PER["victory_points"]
HORIZON = _value.HORIZON_TURNS

BANDS = ((1, 10, "t1_10"), (11, 20, "t11_20"), (21, 40, "t21_40"), (41, 80, "t41_80"))


def band_of(turn: int) -> str:
    for lo, hi, name in BANDS:
        if lo <= turn <= hi:
            return name
    return BANDS[-1][2]


class ProvinceValue:
    needs = ("province.owner", "province.fort", "province.gem_income", "province.throne")
    name = "province_value"
    version = 1
    tables = (TableSpec(
        "belief_province_value",
        {"province": "INTEGER", "gems": "REAL", "fort": "REAL", "income_proxy": "REAL", "win_contribution": "REAL",
         "value_gold": "REAL", "components": "TEXT"},
        key=("province",),
        volatility={"gems": Volatility.FIXED.value, "fort": Volatility.SLOW.value, "win_contribution": Volatility.FIXED.value}),)

    def __init__(self, prior: dict | Path | str | None = None, map_name: str | None = None,
                 gem_gold: float | None = None, fort_gold: float | None = None, win_gold: float | None = None,
                 horizon: int | None = None, income_prior: dict | Path | str | None = None,
                 excluded_games: tuple[str, ...] = (), strategic_unit: float = 100.0,
                 site_prior: dict | Path | str | None = None, site_realization: float = 0.5):
        if isinstance(prior, (str, Path)):
            prior = json.loads(Path(prior).read_text())
        self.prior = prior or {"map": None, "by_province": {}}
        if map_name is not None and self.prior.get("map") not in (None, map_name):
            raise ValueError(f"province value prior is for map {self.prior.get('map')!r}, this game is on {map_name!r}")
        if isinstance(income_prior, (str, Path)):
            income_prior = json.loads(Path(income_prior).read_text())
        self.income_prior = income_prior or {}
        if isinstance(site_prior, (str, Path)):
            site_prior = json.loads(Path(site_prior).read_text())
        self.site_prior = site_prior or {}
        if not 0 <= site_realization <= 1:
            raise ValueError("site_realization must be in [0, 1]")
        self.site_realization = float(site_realization)
        self.excluded_games = excluded_games
        self.strategic_unit = float(strategic_unit)
        self._override = (gem_gold, fort_gold, win_gold, horizon)

    @property
    def gem_gold(self) -> float:
        return (self._override[0] if self._override[0] is not None
                else _value.GOLD_PER["gem_income"] / _value.HORIZON_TURNS)

    @property
    def fort_gold(self) -> float:          # the contract's rate at USE time: the dot's [value] params are applied at compose
        return self._override[1] if self._override[1] is not None else _value.GOLD_PER["forts"]

    @property
    def win_gold(self) -> float:
        return self._override[2] if self._override[2] is not None else _value.WIN_GOLD

    @property
    def horizon(self) -> int:
        return self._override[3] if self._override[3] is not None else _value.HORIZON_TURNS

    @property
    def throne_gold(self) -> float:
        return _value.GOLD_PER["victory_points"]

    def update(self, obs: Observation, store: BeliefStore) -> None:
        from dominions.agent.beliefs import strategic_depth
        depth = strategic_depth.features(obs.provinces, obs.nation_id,
                                         (obs.nation_state or {}).get("capital_id"))
        turn, band = obs.turn, band_of(obs.turn)
        rows = []
        # Estimate ordinary land income from this nation's observed economy.
        # This is a labelled proxy, not an enemy-income decoder. Unknown
        # population/income leaves the estimate absent rather than invented.
        owned_population = sum(max(0, p.get("population") or 0) for p in obs.provinces
                               if p["owner"] == obs.nation_id)
        own = [p for p in obs.provinces if p["owner"] == obs.nation_id]
        complete_population = bool(own) and all(p.get("population") is not None for p in own)
        income = obs.nation_state.get("income")
        per_capita = (float(income) / owned_population
                      if complete_population and income is not None and income > 0 and owned_population > 0 else None)
        for p in obs.provinces:
            pid = p["province_id"]
            pr = self.prior["by_province"].get(str(pid), {})
            own = p["owner"] == obs.nation_id
            comps = {}
            if p.get('gem_income') is not None and own:
                gems, comps['gems'] = float(p['gem_income']), 'record'
            elif p.get('known_site_income') is not None:
                gems = float(p['known_site_income']['gems'])
                comps['gems'] = 'revealed-site base yield estimate; modifiers unknown'
            else:
                gems = float(pr.get('gem_income', 0.0))
                comps['gems'] = 'prior' if 'gem_income' in pr else 'unknown'
            fort = 1.0 if p["has_fort"] else (0.0 if own or p["owner"] else float(pr.get("fort_p", 0.0)))
            comps["fort"] = "record" if (own or p["has_fort"]) else ("prior" if "fort_p" in pr else "none")
            if p.get("has_fort") is True and not own:
                from dominions.agent.fort_conquest_value import incremental_over_existing_fort

                comps["fort_conquest"] = incremental_over_existing_fort(
                    p, nation_id=obs.nation_id, status="planned", horizon=None,
                    # The native nation header identifies our capital even when
                    # its province is currently enemy-controlled.  Do not infer
                    # an enemy capital from nation names or surface ownership.
                    capital_verified=(pid == (obs.nation_state or {}).get("capital_id")))
            wc = pr.get("win_contribution", {}).get(band)
            win_contribution = float(wc["uplift"]) if wc else 0.0
            comps["win_contribution"] = f"prior:{band}:n={wc['n']}" if wc else "no prior"
            population = p.get("population")
            income_proxy = (float(population) * per_capita
                            if population is not None and population > 0 and per_capita is not None else 0.0)
            # A decoded zero population is evidence of zero population-based
            # income, not a missing observation eligible for an average prior.
            # Site income remains outside this population proxy.
            comps["income_proxy"] = (
                "observed zero population; population-based income only" if population == 0
                else "population x observed own income/population; estimate"
                if income_proxy else "unknown")
            # A visible enemy province can have a known population while our
            # own income/population ratio is unavailable.  When the native
            # score view supplies that enemy's current income and province
            # count, use the observed empire average as a bounded fallback.
            # This is deliberately labelled as an empire average: it does not
            # pretend to decode the enemy province's tax effects, scales, or
            # unrest.  A decoded zero population remains an explicit zero.
            if (comps["income_proxy"] == "unknown" and population not in (None, 0)
                    and not own):
                score = (obs.nation_scores or {}).get(p.get("owner"))
                if score is None:
                    score = (obs.nation_scores or {}).get(str(p.get("owner")))
                if isinstance(score, dict) and score.get("turn_index", obs.turn - 1) == obs.turn - 1:
                    score_income = score.get("income")
                    score_provinces = score.get("provinces")
                    if (isinstance(score_income, (int, float))
                            and isinstance(score_provinces, (int, float))
                            and score_income >= 0 and score_provinces > 0):
                        income_proxy = float(score_income) / float(score_provinces)
                        comps["income_proxy"] = {
                            "source": "observed enemy empire income/province average",
                            "income": float(score_income),
                            "provinces": float(score_provinces),
                            "target_population": int(population),
                            "score_turn_index": score.get("turn_index"),
                            "scales_unrest": "not decoded; no province allocation claimed",
                        }
            if comps["income_proxy"] == "unknown" and self.income_prior:
                from dominions.agent.beliefs.income_prior import estimate
                expected = estimate(self.income_prior, p, excluded_games=self.excluded_games)
                if expected is not None:
                    income_proxy = expected["mean"]
                    comps["income_proxy"] = {"source": "cross-game empirical prior", **expected}
            throne_level = obs.thrones.get(pid, {}).get("level", 0)
            comps["throne"] = f"level {throne_level}" if throne_level else "none"
            value = income_proxy * self.horizon + gems * self.gem_gold * self.horizon + fort * self.fort_gold + win_contribution * self.win_gold + throne_level * self.throne_gold
            comps['fort_capture_value_gold'] = fort * self.fort_gold
            if self.site_prior:
                from dominions.agent.beliefs.site_value import potential
                site = potential(self.site_prior, p, gems, self.site_realization,
                                 excluded_games=self.excluded_games)
                if site is not None:
                    site_gold = site["realizable_expected_income"] * self.gem_gold * self.horizon
                    comps["magic_site_potential"] = {**site, "value_gold": site_gold}
                    value += site_gold
            if pid in depth:
                strategic = strategic_depth.value(depth[pid], self.strategic_unit)
                comps["strategic_depth"] = {**depth[pid], "value_gold": strategic,
                                            "basis": "visible topology; heuristic weights"}
                value += strategic
            conf = 1.0 if own else (0.7 if wc else 0.3)
            rows.append({"turn": turn, "turn_seen": turn, "confidence": conf, "basis": json.dumps(comps, sort_keys=True),
                         "province": pid, "gems": gems, "fort": fort, "income_proxy": income_proxy, "win_contribution": win_contribution,
                         "value_gold": value, "components": json.dumps(comps, sort_keys=True)})
        store.write("belief_province_value", rows)
