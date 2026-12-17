"""Reproducible end-to-end optimization and estimation experiment."""
from __future__ import annotations

from dataclasses import asdict

from .benchmarks import DOMAINS, benchmark
from .estimation import paired_estimation
from .model import SelectionConfig
from .optimize import compare
from .outages import matched_outages


def evaluate(domain: str = "thermal", *, k: int = 1, budget: float | None = None,
             seed: int = 7, samples: int = 400):
    model = benchmark(domain)
    config = SelectionConfig(failure_tolerance=k, energy_budget_j=budget)
    solutions = compare(model, config)
    selected = {method: solution.selected for method, solution in solutions.items()
                if solution.feasible}
    estimation = paired_estimation(model, selected, k=k, seed=seed, samples=samples)
    return {
        "protocol": "fault-tolerant-observability-v0.1",
        "boundary": "Reduced-order synthetic CPS. Exhaustive sensor-failure combinations; no physical energy measurements or operational safety guarantees.",
        "domain": domain,
        "k": k,
        "energy_budget_j": budget,
        "seed": seed,
        "samples": samples,
        "model": {
            "A": model.A.tolist(),
            "sensors": [asdict(s) for s in model.sensors],
        },
        "solutions": {name: asdict(s) for name, s in solutions.items()},
        "paired_estimation": {name: asdict(s) for name, s in estimation.items()},
        "matched_outages": matched_outages(model, selected, config),
    }


def evaluate_sweep(*, domains=DOMAINS, tolerances=(0, 1, 2),
                   budgets=(None, 0.8, 1.6, 2.8), samples=400, seed=7):
    return {
        "studies": [
            evaluate(domain, k=k, budget=budget, samples=samples, seed=seed)
            for domain in domains for k in tolerances for budget in budgets
        ],
    }
