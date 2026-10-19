"""Load an experiment's province priors and reject training-board leakage."""

import json
from pathlib import Path

from dominions.arena.provenance import digest


def load(folder, board_id):
    folder = Path(folder)
    priors, provenance = {}, {}
    for name in ("income", "sites"):
        path = folder / f"{name}.json"
        prior = json.loads(path.read_text())
        if not prior.get("training_games") or not prior.get("buckets"):
            raise ValueError(f"{name} prior lacks training provenance or estimates")
        if board_id in prior["training_games"]:
            raise ValueError(f"{name} prior was trained on this evaluation board")
        priors[name] = prior
        provenance[name] = {
            "sha256": digest(path),
            "training_games": prior["training_games"],
            "label_sources": prior.get("label_sources", []),
        }
    return priors, provenance


def install(staff, priors, board_id):
    from dominions.agent.beliefs.province_value import ProvinceValue

    targets = [t for t in staff.trackers if isinstance(t, ProvinceValue)]
    if len(targets) != 1:
        raise ValueError("province priors require exactly one ProvinceValue tracker")
    targets[0].income_prior = priors["income"]
    targets[0].site_prior = priors["sites"]
    targets[0].excluded_games = (board_id,)
