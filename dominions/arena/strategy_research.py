"""Resumable, paired native-game research over composable strategy parameters.

Each arm is a frozen ResearchBinding. Native games run through harness_play,
which injects that binding into the strategy portfolio on every observed turn.
The controller reuses complete runs only when their frozen specification matches,
screens on one board slate, and confirms on disjoint boards. It never treats a
turn cap as a win or silently discards failed attempts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from dominions.agent.adaptive_strategy import StrategyComposer
from dominions.agent.strategy_portfolio import (
    SHARED_STRATEGY,
    ULM_STRATEGY,
    ModuleParameters,
    ResearchBinding,
    builtin_strategy_modules,
    expand_research_matrix,
)
from dominions.arena import competitive


class StudyError(ValueError):
    pass


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _binding_row(binding: ResearchBinding):
    return {
        "experiment_id": binding.experiment_id, "arm": binding.arm,
        "modules": {module: dict(values) for module, values in binding.modules.items()},
        "graph_overlays": [
            {"scope": item.scope, "values": dict(item.values),
             "evidence": list(item.evidence)} for item in binding.graph_overlays],
        "evidence": list(binding.evidence),
    }


@dataclass(frozen=True)
class Study:
    experiment_id: str
    coordinate: str
    arms: tuple[dict, ...]
    games: int
    confirm_games: int
    turns: int
    workers: int
    lineup_seed: int
    mode: str
    adviser: dict | None
    host_engine: str
    engine: str | None
    gamedata: str | None
    port_base: int
    min_n: int
    max_candidates: int

    @classmethod
    def from_mapping(cls, raw):
        if not isinstance(raw, dict):
            raise StudyError("study configuration must be a JSON object")
        experiment_id = str(raw.get("experiment_id") or raw.get("id") or "")
        coordinate = str(raw.get("coordinate") or "")
        if not experiment_id or not coordinate:
            raise StudyError("study needs experiment_id and pinned coordinate")
        matrix = {"experiment_id": experiment_id,
                  "evidence": raw.get("evidence") or (),
                  "modules": raw.get("modules") or {},
                  "graphs": raw.get("graphs") or {}}
        bindings = expand_research_matrix(
            matrix, turn=0, max_arms=int(raw.get("max_arms", 256)))
        known_modules = {module.id for module in builtin_strategy_modules()}
        composer = StrategyComposer({SHARED_STRATEGY.id: SHARED_STRATEGY,
                                     ULM_STRATEGY.id: ULM_STRATEGY})
        for binding in bindings:
            unknown = set(binding.modules) - known_modules
            if unknown:
                raise StudyError(f"research matrix names unknown modules {sorted(unknown)}")
            for values in binding.modules.values():
                ModuleParameters.from_mapping(values)
            composer.expanded(ULM_STRATEGY.id, overlays=binding.graph_overlays)
        arms = tuple(_binding_row(binding) for binding in bindings)
        games = raw.get("games", 8)
        confirm_games = raw.get("confirm_games", games)
        turns = raw.get("turns", 200)
        min_n = raw.get("min_n", 8)
        max_candidates = raw.get("max_candidates", len(arms))
        if any(type(x) is not int or x < 1 for x in
               (games, confirm_games, turns, min_n, max_candidates)):
            raise StudyError("study game counts and turns must be positive integers")
        workers = raw.get("workers", min(8, games))
        if type(workers) is not int or workers < 1:
            raise StudyError("study workers must be a positive integer")
        if games < min_n or confirm_games < min_n:
            raise StudyError("both slates must meet the independent-board minimum")
        host_engine = str(raw.get("host_engine") or "native")
        if host_engine not in {"native", "docker"}:
            raise StudyError("host_engine must be native or docker")
        mode = str(raw.get("mode") or "training")
        if mode not in {"training", "review"}:
            raise StudyError("research mode must be training or review")
        adviser = raw.get("adviser")
        if adviser is not None:
            if (mode != "review" or not isinstance(adviser, dict)
                    or set(adviser) - {"url", "model", "timeout"}):
                raise StudyError("adviser config requires review mode and url/model/timeout keys")
            if not adviser.get("url") or not adviser.get("model"):
                raise StudyError("adviser config needs a pinned url and model")
        port_base = raw.get("port_base", 18000)
        if (type(port_base) is not int or not 1024 <= port_base
                or port_base + games + confirm_games >= 65535):
            raise StudyError("port_base and slate sizes must fit available TCP ports")
        return cls(experiment_id, coordinate, arms, games, confirm_games,
                   turns, workers, int(raw.get("lineup_seed", 0)), mode, adviser, host_engine,
                   str(raw["engine"]) if raw.get("engine") else None,
                   str(raw["gamedata"]) if raw.get("gamedata") else None,
                   port_base, min_n, max_candidates)

    def manifest(self):
        return {**self.__dict__, "arms": list(self.arms),
                "family_alpha": competitive.ALPHA / len(self.arms),
                "board_policy": "paired content-identified screen; disjoint confirmation",
                "outcome_policy": "native terminal win only; failures retained"}


def describe(study: Study, root: Path):
    """Freeze every arm and its intended native command without running a game."""
    root = Path(root)
    payload = study.manifest()
    payload["sha256"] = hashlib.sha256(_canonical(payload).encode()).hexdigest()
    existing = root / "study.json"
    if existing.exists() and json.loads(existing.read_text()) != payload:
        raise StudyError("study directory already contains a different immutable design")
    _write_json(existing, payload)
    for arm in study.arms:
        _write_json(root / "arms" / f"{arm['arm']}.json", arm)
    if study.adviser is not None:
        _write_json(root / "adviser.json", study.adviser)
    return payload


def _run_batch(study: Study, root: Path, *, split: str, arm: dict | None,
               games: int, offset: int, runner):
    name = arm["arm"] if arm else "baseline"
    work = root / split / name
    arm_digest = hashlib.sha256(_canonical(arm).encode()).hexdigest() if arm else None
    spec = {
        "study": study.experiment_id, "coordinate": study.coordinate,
        "split": split, "arm": name, "arm_sha256": arm_digest,
        "games": games, "turns": study.turns, "offset": offset,
        "lineup_seed": study.lineup_seed, "mode": study.mode,
        "host_engine": study.host_engine,
    }
    stamp = work / "study-run.json"
    results_path = work / "results.json"
    if stamp.exists() and json.loads(stamp.read_text()) != spec:
        raise StudyError(f"existing run specification differs: {work}")
    if results_path.exists():
        rows = json.loads(results_path.read_text())
        if stamp.exists() and len(rows) == games:
            return rows
    args = ["--coordinate", study.coordinate, "--games", str(games),
            "--turns", str(study.turns), "--workers", str(min(study.workers, games)),
            "--work", str(work), "--mode", study.mode, "--host-engine", study.host_engine,
            "--opponent-selection", "random", "--sampling-split", split,
            "--lineup-seed", str(study.lineup_seed), "--game-offset", str(offset),
            "--cache-root", str(root / "boards"),
            "--port-base", str(study.port_base)]
    if study.engine:
        args.extend(["--engine", study.engine])
    if study.gamedata:
        args.extend(["--gamedata", study.gamedata])
    if study.adviser is not None:
        args.extend(["--adviser-config", str(root / "adviser.json")])
    if arm:
        args.extend(["--strategy-experiment", str(root / "arms" / f"{name}.json")])
    _write_json(stamp, spec)
    if runner(args) != 0:
        raise StudyError(f"native batch failed: {split}/{name}")
    rows = json.loads(results_path.read_text())
    if len(rows) != games:
        raise StudyError(f"native batch returned {len(rows)} of {games} attempts")
    return rows


def _turn12(row):
    curve = row.get("provinces_by_turn") or ()
    return curve[11] if len(curve) >= 12 else None


def summarize(rows):
    outcomes = {name: 0 for name in
                ("win", "loss", "truncated", "winner_unknown", "incomplete", "error")}
    for row in rows:
        label = row.get("outcome_status") or ("error" if row.get("failed") else "incomplete")
        outcomes[label] = outcomes.get(label, 0) + 1
    observed = [value for row in rows if (value := _turn12(row)) is not None]
    return {"attempted": len(rows), "outcomes": outcomes,
            "turn12_observed": len(observed),
            "turn12_provinces_mean": mean(observed) if observed else None,
            "turn12_at_least_20": sum(value >= 20 for value in observed),
            "win_rate": outcomes["win"] / len(rows) if rows else None}


def action_contrast(baseline, arm):
    """Require a submitted-order difference on at least one paired board.

    This is a necessary check, not a causal estimate: stochastic game states can
    also change orders. Missing action traces leave the experiment unsettled.
    """
    left = {row.get("board_id"): row for row in baseline}
    right = {row.get("board_id"): row for row in arm}
    if set(left) != set(right) or None in left:
        return {"status": "unknown", "different_boards": 0,
                "reason": "unpaired board identities"}
    different = 0
    for board in left:
        a = [order.get("action_sha256") for order in left[board].get("orders") or ()]
        b = [order.get("action_sha256") for order in right[board].get("orders") or ()]
        if not a or not b or any(item is None for item in (*a, *b)):
            return {"status": "unknown", "different_boards": different,
                    "reason": "missing submitted-order fingerprints"}
        different += a != b
    return {"status": "different" if different else "identical",
            "different_boards": different,
            "reason": "paired submitted-order fingerprints"}


def load_confirmed_finding(path: Path, *, coordinate: str) -> dict:
    """Bind a confirmed study arm to a pinned live dot after explicit selection."""
    path = Path(path)
    finding = json.loads(path.read_text())
    root = path.parent.parent
    manifest = json.loads((root / "study.json").read_text())
    result = json.loads((root / "study-result.json").read_text())
    digest = manifest.get("sha256")
    design = {key: value for key, value in manifest.items() if key != "sha256"}
    if digest != hashlib.sha256(_canonical(design).encode()).hexdigest():
        raise StudyError("study manifest digest no longer matches its design")
    if (manifest.get("coordinate") != coordinate
            or result.get("coordinate") != coordinate
            or finding.get("coordinate") != coordinate):
        raise StudyError("finding is for a different pinned dot coordinate")
    if (finding.get("study_sha256") != digest
            or finding.get("experiment_id") != manifest.get("experiment_id")
            or result.get("study") != manifest.get("experiment_id")):
        raise StudyError("finding does not match its frozen study")
    arm = finding.get("arm")
    if (arm not in result.get("promoted_arms", ())
            or finding.get("confirmation", {}).get("verdict", {}).get("decision") != "PROMOTE"
            or finding.get("confirmation", {}).get("action_contrast", {}).get("status") != "different"):
        raise StudyError("finding lacks confirmed outcome and submitted-order contrast")
    frozen_arm = next((row for row in manifest["arms"] if row["arm"] == arm), None)
    if frozen_arm is None or any(finding.get(key) != frozen_arm[key]
                                 for key in ("modules", "graph_overlays")):
        raise StudyError("finding parameters differ from the preregistered arm")
    binding = {key: finding[key] for key in
               ("experiment_id", "arm", "modules", "graph_overlays", "evidence")}
    ResearchBinding.from_mapping({**binding, "turn": 0}, turn=0)
    return binding


def evaluate(study: Study, root: Path, *, runner=None):
    """Run all screening arms, then confirm only independently promising arms."""
    from dominions.arena import harness_play

    runner = runner or harness_play.main
    root = Path(root)
    manifest = describe(study, root)
    if runner is harness_play.main:
        from dominions.arena import game_factory
        engine = Path(study.engine) if study.engine else game_factory.DEFAULT_ENGINE_BINARY
        gamedata = Path(study.gamedata) if study.gamedata else harness_play.GAMEDATA
        missing = [str(path) for path in (engine, gamedata) if not path.is_file()]
        if missing:
            raise StudyError(f"native research inputs missing: {missing}")
    baseline = _run_batch(study, root, split="train", arm=None,
                          games=study.games, offset=0, runner=runner)
    alpha = competitive.ALPHA / len(study.arms)
    screened = []
    for arm in study.arms:
        rows = _run_batch(study, root, split="train", arm=arm,
                          games=study.games, offset=0, runner=runner)
        verdict = competitive.compare(baseline, rows, min_n=study.min_n, alpha=alpha)
        contrast = action_contrast(baseline, rows)
        if contrast["status"] != "different" and verdict.decision == "PROMOTE":
            from dataclasses import replace
            verdict = replace(verdict, decision="UNSETTLED",
                              why=f"{verdict.why}; no demonstrated policy contrast: {contrast['reason']}")
        screened.append({"arm": arm["arm"], "verdict": verdict.row(),
                         "metrics": summarize(rows), "action_contrast": contrast})
        _write_json(root / "screen.json", screened)
    candidates = [row for row in screened if row["verdict"]["decision"] == "PROMOTE"]
    candidates.sort(key=lambda row: row["verdict"]["delta_mean"], reverse=True)
    confirmations = []
    if candidates:
        fresh_base = _run_batch(study, root, split="test", arm=None,
                                games=study.confirm_games, offset=study.games,
                                runner=runner)
        for row in candidates[:study.max_candidates]:
            arm = next(item for item in study.arms if item["arm"] == row["arm"])
            fresh = _run_batch(study, root, split="test", arm=arm,
                               games=study.confirm_games, offset=study.games,
                               runner=runner)
            original = json.loads((root / "train" / arm["arm"] / "results.json").read_text())
            verdict = competitive.confirm(baseline, original, fresh_base, fresh,
                                          min_n=study.min_n, alpha=alpha)
            contrast = action_contrast(fresh_base, fresh)
            if contrast["status"] != "different" and verdict.decision == "PROMOTE":
                from dataclasses import replace
                verdict = replace(verdict, decision="UNSETTLED",
                                  why=f"{verdict.why}; no confirmation policy contrast: {contrast['reason']}")
            confirmations.append({"arm": arm["arm"], "verdict": verdict.row(),
                                  "metrics": summarize(fresh), "action_contrast": contrast})
            _write_json(root / "confirmation.json", confirmations)
    promoted = [row["arm"] for row in confirmations
                if row["verdict"]["decision"] == "PROMOTE"]
    result = {"study": study.experiment_id, "coordinate": study.coordinate,
              "family_alpha": alpha, "baseline": summarize(baseline),
              "screen": screened, "confirmation": confirmations,
              "promoted_arms": promoted,
              "status": "confirmed" if promoted else "no confirmed improvement"}
    if promoted:
        for arm in study.arms:
            if arm["arm"] in promoted:
                _write_json(root / "findings" / f"{arm['arm']}.json", {
                    **arm,
                    "coordinate": study.coordinate,
                    "study_sha256": manifest["sha256"],
                    "confirmation": next(row for row in confirmations
                                         if row["arm"] == arm["arm"]),
                    "evidence": [*arm["evidence"],
                                 f"native-study:{study.experiment_id}:{arm['arm']}"],
                    "status": "confirmed; candidate for strategy graph review",
                })
    _write_json(root / "study-result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    study = Study.from_mapping(json.loads(args.config.read_text()))
    result = describe(study, args.work) if args.plan_only else evaluate(study, args.work)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
