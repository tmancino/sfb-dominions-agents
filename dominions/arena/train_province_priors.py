"""Train provenance-bearing province priors from policy diaries, without an LLM.

Income labels are explicitly population-allocated national income estimates.
Gem labels are observed income in owned provinces, NOT full-search site totals.
Evaluation must exclude every source board, including other runs on that board.
"""

import argparse
import json
from pathlib import Path

from dominions.agent.beliefs.income_prior import fit
from dominions.agent.beliefs.site_value import fit_sites
from dominions.arena.diary import read_record
from dominions.arena.provenance import digest


def gem_labels_reconcile(provinces, national_total):
    """Necessary consistency check, not proof of correct per-province offsets.

    Reject discrepant or incomplete snapshots instead of training corrupted byte
    values as gem yields. Bonuses or different accounting timing may also reject
    a snapshot; this filter never rewrites its labels to force agreement.
    """
    values = [p.get('gem_income') for p in provinces]
    return (bool(values) and type(national_total) is int and national_total >= 0
            and all(type(v) is int and v >= 0 for v in values)
            and sum(values) == national_total)


def samples(run):
    run = Path(run)
    manifest = json.loads((run / "run_manifest.json").read_text())
    board = manifest["board_id"]
    income, gems, sources = [], [], []
    for path in sorted((run / "review").glob("turn_*/diary.json")):
        record = read_record(path)
        if record.get("visibility") != "policy_observation":
            raise ValueError("training source must be a policy observation diary")
        obs = record["observation"]
        own = [p for p in obs["provinces"] if p.get("owner") == obs["nation_id"]]
        population = sum(p.get("population") or 0 for p in own)
        total_income = obs["nation_state"].get("income")
        complete = own and all(p.get("population") is not None for p in own)
        gem_consistent = gem_labels_reconcile(own, obs['nation_state'].get('gem_income'))
        for province in own:
            base = {"game_id": board, "terrain": province.get("terrain")}
            if complete and population > 0 and total_income is not None and total_income >= 0:
                income.append(
                    {
                        **base,
                        "income": total_income * province["population"] / population,
                        "label_source": "population-allocated observed national income estimate",
                    }
                )
            if gem_consistent:
                gems.append(
                    {
                        **base,
                        "gem_income": province["gem_income"],
                        "label_source": "observed owned-province gem income; partial search",
                    }
                )
        sources.append({"path": str(path.resolve()), "sha256": digest(path),
                        "gem_labels_reconciled": gem_consistent})
    return income, gems, sources


def train(runs, output):
    incomes, gems, sources = [], [], []
    for run in runs:
        i, g, s = samples(run)
        incomes.extend(i)
        gems.extend(g)
        sources.extend(s)
    if not incomes or not gems:
        raise ValueError("no usable income or gem observations")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, prior in [("income", fit(incomes)), ("sites", fit_sites(gems))]:
        prior["sources"] = sources
        prior["limitations"] = [
            "income labels are estimates",
            "gem labels reflect partial search",
            "owned provinces are a policy-selected sample",
        ]
        (output / f"{name}.json").write_text(json.dumps(prior, indent=2, allow_nan=False))
    return {
        "income_samples": len(incomes),
        "gem_samples": len(gems),
        "source_diaries": len(sources),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.runs, args.output)))


if __name__ == "__main__":
    main()
