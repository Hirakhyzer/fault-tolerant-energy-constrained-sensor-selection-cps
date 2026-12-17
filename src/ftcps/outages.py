"""Matched global sensor-outage comparisons for synthetic linear CPS.

The same candidate-pool outage is applied to every feasible deployment.
Posterior risk is analytic under the existing Gaussian initial-state model.
"""
from __future__ import annotations

from itertools import combinations
from math import comb, sqrt

import numpy as np

from .estimation import bayesian_estimate
from .model import LinearCPS, SelectionConfig, integer
from .observability import verify


def matched_outages(
    model: LinearCPS,
    selections: dict[str, tuple[str, ...]],
    config: SelectionConfig = SelectionConfig(),
    *,
    horizon: int | None = None,
) -> dict:
    """Enumerate common global outages and compute conditional expected risk.

    A global outage may include sensors that a policy did not deploy.
    No probabilities are assigned to outage masks; rows are stress cases,
    not a distribution of operational failures.
    """
    T = model.dimension if horizon is None else integer(horizon, "horizon", minimum=1)
    k = min(config.failure_tolerance, len(model.names))
    count = sum(comb(len(model.names), r) for r in range(k + 1))
    if count > 100_000:
        raise ValueError("matched outage enumeration limited to 100000 scenarios")

    deployed = {
        label: tuple(s.name for s in model.chosen(names))
        for label, names in selections.items()
    }
    rank_config = SelectionConfig(failure_tolerance=0, rank_tolerance=config.rank_tolerance)
    prior = np.eye(model.dimension)
    # Many global masks produce identical survivors for a given policy.
    cache: dict[tuple[str, ...], dict] = {}
    scenarios = []
    for r in range(k + 1):
        for failed in combinations(model.names, r):
            failed_set = set(failed)
            methods = {}
            for label, names in deployed.items():
                lost = tuple(name for name in names if name in failed_set)
                survivors = tuple(name for name in names if name not in failed_set)
                if survivors not in cache:
                    # Posterior covariance is independent of observed values.
                    _, posterior = bayesian_estimate(
                        model, survivors, T,
                        np.zeros((1, len(survivors) * T)), prior,
                    )
                    trace = float(np.trace(posterior))
                    rank = verify(model, survivors, rank_config).nominal_rank
                    cache[survivors] = {
                        "survivors_rank": rank,
                        "observable": rank == model.dimension,
                        "posterior_trace": trace,
                        "expected_rmse_per_state": sqrt(trace / model.dimension),
                    }
                methods[label] = {
                    "failed_deployed": lost,
                    "survivors": survivors,
                    **cache[survivors],
                }
            scenarios.append({"global_failed": failed, "methods": methods})

    summary = {}
    for label in deployed:
        rows = [scenario["methods"][label] for scenario in scenarios]
        worst = max(range(len(rows)), key=lambda i: rows[i]["posterior_trace"])
        summary[label] = {
            "observable_scenarios": sum(row["observable"] for row in rows),
            "total_scenarios": count,
            "worst_expected_rmse_per_state": rows[worst]["expected_rmse_per_state"],
            "worst_global_failed": scenarios[worst]["global_failed"],
        }
    return {
        "protocol": "matched-global-outages-v1",
        "horizon": T,
        "rank_tolerance": config.rank_tolerance,
        "scenario_count": count,
        "summary": summary,
        "scenarios": scenarios,
    }
