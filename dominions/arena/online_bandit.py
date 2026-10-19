"""Online capture-reward learning over exact battle configurations.

This is a stateless combat bandit against a fixed arena opponent, not full-game
RL or self-play. Frozen evaluation uses new engine resolutions of the same start.
"""

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dominions.arena.battle_arena import FightSpec, SquadSpec, fight
from dominions.gym.env import NativeEngine


@dataclass
class CaptureBandit:
    arms: int
    epsilon: float = 0.2
    counts: list[int] = field(default_factory=list)
    captures: list[int] = field(default_factory=list)

    def __post_init__(self):
        if self.arms < 1 or not 0 <= self.epsilon <= 1:
            raise ValueError("invalid bandit configuration")
        if not self.counts:
            self.counts = [0] * self.arms
            self.captures = [0] * self.arms

    def probabilities(self):
        # Beta(1,1) posterior means; ties share exploitation probability.
        means = [(w + 1) / (n + 2) for w, n in zip(self.captures, self.counts)]
        best = [i for i, v in enumerate(means) if v == max(means)]
        return [
            self.epsilon / self.arms + ((1 - self.epsilon) / len(best) if i in best else 0)
            for i in range(self.arms)
        ]

    def update(self, arm, captured):
        if type(captured) is not bool or not 0 <= arm < self.arms:
            raise ValueError("requires a verified binary capture label")
        self.counts[arm] += 1
        self.captures[arm] += int(captured)


def capture_label(result, spec):
    """Accept observed capture/failure only after intended troops actually fought.

    Unknown casualties do not invalidate province capture, but other errors do.
    """
    if not result.fought:
        return None
    if result.error and not result.error.startswith("battle casualty coverage incomplete"):
        return None
    expected = {}
    for tid, n in spec.mix:
        expected[tid] = expected.get(tid, 0) + n
    expected[spec.leader_type] = expected.get(spec.leader_type, 0) + 1
    # Mounted armies require an explicit expanded contract, not this simple mask.
    if result.our_fought != expected:
        return None
    return bool(result.taken)


def verified_setup(setup, target):
    """A single target battle must report matching submitted own orders."""
    battles = [b for b in setup.get("battles", []) if b.get("province") == target]
    if len(battles) != 1:
        return False
    comparisons = battles[0].get("comparisons", [])
    return bool(comparisons) and all(
        c.get("submitted_found") is True and c.get("matches") is True for c in comparisons
    )


def configured_specs(config):
    """Explicit factorial action space, with backwards-compatible defaults."""
    from itertools import product

    if "arms" in config:
        from omegaconf import OmegaConf

        specs = []
        for item in OmegaConf.to_container(config.arms, resolve=True):
            item = dict(item)
            if item.get("squads") is not None:
                item["squads"] = [SquadSpec(**s) for s in item["squads"]]
            spec = FightSpec(**item)
            spec.squad_plan()  # fail before any engine invocation
            specs.append(spec)
        if not specs:
            raise ValueError("combat factors must have at least one choice")
        return specs
    factors = {
        "order": config.get("orders", ["attack"]),
        "target": config.get("targets", ["closest enemy"]),
        "formation": config.formations,
        "x": config.get("positions_x", [0]),
        "y": config.get("positions_y", [0]),
        "leader_order": config.get("leader_orders", ["stay behind troops"]),
        "leader_y": config.get("leader_positions_y", [3]),
    }
    if not config.sizes or any(not values for values in factors.values()):
        raise ValueError("combat factors must have at least one choice")
    specs = [
        FightSpec([(int(config.troop_type), int(n))], **dict(zip(factors, values)))
        for n in config.sizes
        for values in product(*factors.values())
    ]
    for spec in specs:
        spec.squad_plan()
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--gamedata", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/capture_bandit.yaml",
    )
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    from omegaconf import OmegaConf

    config = OmegaConf.load(args.config)
    for key in ("episodes", "eval_episodes", "seed"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
        setattr(args, key, int(config[key]))
    args.out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(config, args.out / "resolved.yaml")
    specs = configured_specs(config)
    policy = CaptureBandit(len(specs), epsilon=float(config.epsilon))
    rng = random.Random(args.seed)
    engine = NativeEngine(install_dir=args.engine.parent, binary=args.engine.name)
    rows = []
    with (args.out / "episodes.jsonl").open("x") as stream:
        for episode in range(args.episodes + args.eval_episodes):
            evaluation = episode >= args.episodes
            if evaluation:
                means = [(w + 1) / (n + 2) for w, n in zip(policy.captures, policy.counts)]
                arm = max(range(policy.arms), key=lambda i: means[i])
                propensity = 1.0
            else:
                probabilities = policy.probabilities()
                arm = rng.choices(range(policy.arms), weights=probabilities, k=1)[0]
                propensity = probabilities[arm]
            spec = specs[arm]
            result = fight(
                args.game,
                args.gamedata,
                engine,
                spec,
                evidence_dir=args.out / f"episode_{episode:04d}",
            )
            setup_path = args.out / f"episode_{episode:04d}" / "battle_setup.json"
            setup_ok = setup_path.exists() and verified_setup(
                json.loads(setup_path.read_text()), result.target
            )
            label = capture_label(result, spec) if setup_ok else None
            if label is not None and not evaluation:
                policy.update(arm, label)
            row = dict(
                episode=episode,
                evaluation=evaluation,
                arm=arm,
                propensity=propensity,
                label=label,
                setup_verified=setup_ok,
                result=asdict(result),
            )
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            rows.append(row)
            (args.out / "policy.json").write_text(
                json.dumps(
                    dict(
                        policy=asdict(policy),
                        arms=[asdict(s) for s in specs],
                        seed=args.seed,
                        objective="target capture",
                        scope="fixed arena; no casualty or army-cost optimization",
                        promoted=False,
                    ),
                    indent=2,
                )
            )
            print(
                json.dumps({k: row[k] for k in ("episode", "evaluation", "arm", "label")}),
                flush=True,
            )
    summary = {
        phase: dict(
            episodes=len(part),
            valid=sum(r["label"] is not None for r in part),
            captures=sum(r["label"] is True for r in part),
        )
        for phase, part in (
            ("train", [r for r in rows if not r["evaluation"]]),
            ("evaluation", [r for r in rows if r["evaluation"]]),
        )
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
