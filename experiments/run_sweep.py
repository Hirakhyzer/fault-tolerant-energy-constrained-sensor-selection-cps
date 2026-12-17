#!/usr/bin/env python3
"""Cross-domain synthetic fault tolerance and energy-budget study."""
import argparse
import json
from pathlib import Path

from ftcps.benchmarks import DOMAINS
from ftcps.evaluation import evaluate_sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--tolerances", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--budgets", nargs="+", default=["none", "0.8", "1.6", "2.8"])
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("artifacts/sweep.json"))
    args = parser.parse_args()
    budgets = tuple(None if item.lower() == "none" else float(item) for item in args.budgets)
    result = evaluate_sweep(
        domains=tuple(args.domains), tolerances=tuple(args.tolerances),
        budgets=budgets, samples=args.samples, seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                           encoding="utf-8")
    for study in result["studies"]:
        optimal = study["solutions"]["exact"]
        print(f"{study['domain']} k={study['k']} budget={study['energy_budget_j']} "
              f"feasible={optimal['feasible']} energy={optimal['energy_j']:.3f} "
              f"min_rank={optimal['certificate']['minimum_rank']}")


if __name__ == "__main__":
    main()
