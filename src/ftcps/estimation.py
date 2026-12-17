"""Paired finite-horizon initial-state estimation under fixed sensor failures.

For each synthetic episode x0~N(0,P0), y_{i,t}=c_i A^t x0+v_{i,t}
with independent measurement noise. The estimator knows the failed sensors.
No process noise, attack detector, or online physical controller is modeled.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .model import LinearCPS, SelectionConfig, integer
from .observability import observability_matrix


@dataclass(frozen=True)
class EstimationSummary:
    selection: tuple[str, ...]
    failures: tuple[str, ...]
    rmse_per_state: float
    mean_squared_l2_error: float
    posterior_trace: float
    survivors_rank: int


def failure_cases(names: tuple[str, ...], k: int):
    for removed in range(min(k, len(names))+1):
        yield from combinations(names, removed)


def bayesian_estimate(model: LinearCPS, survivors: tuple[str, ...],
                      horizon: int, observations: np.ndarray,
                      prior_covariance: np.ndarray):
    integer(horizon, "horizon", minimum=1)
    P0 = np.asarray(prior_covariance, dtype=float)
    if P0.shape != (model.dimension, model.dimension) or not np.isfinite(P0).all():
        raise ValueError("invalid prior covariance")
    if not np.allclose(P0, P0.T) or np.linalg.eigvalsh(P0).min() <= 0:
        raise ValueError("prior covariance must be positive definite")
    rows = []
    for sensor in model.chosen(survivors):
        for t in range(horizon):
            rows.append((np.asarray(sensor.row) @ np.linalg.matrix_power(model.A, t))
                        / np.sqrt(sensor.noise_variance))
    H = np.asarray(rows, dtype=float).reshape(-1, model.dimension)
    Y = np.asarray(observations, dtype=float)
    if Y.ndim != 2 or Y.shape[1] != len(H) or not np.isfinite(Y).all():
        raise ValueError("invalid whitened observation shape or values")
    precision = np.linalg.solve(P0, np.eye(model.dimension)) + H.T @ H
    posterior = np.linalg.solve(precision, np.eye(model.dimension))
    estimates = (np.linalg.solve(precision, H.T @ Y.T)).T
    return estimates, posterior


def paired_estimation(model: LinearCPS, selections: dict[str, tuple[str, ...]],
                      *, k: int = 1, samples: int = 400,
                      seed: int = 7, horizon: int | None = None):
    """Compare selections using identical truth and measurement noise per case.

    The selected configuration's own worst loss pattern is enumerated.
    Failure sets differ between selections; this is NOT a paired failure-set
    test of operational resilience. Common global-failure tests are separate.
    """
    integer(k, "k")
    integer(samples, "samples", minimum=2)
    integer(seed, "seed")
    T = horizon if horizon is not None else model.dimension
    integer(T, "horizon", minimum=1)
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((samples, model.dimension))
    noises = {s.name: rng.standard_normal((samples, T))*np.sqrt(s.noise_variance)
              for s in model.sensors}
    # One shared nominal observation realization, never regenerate for a policy.
    clean = {
        s.name: X @ np.vstack([
            np.asarray(s.row) @ np.linalg.matrix_power(model.A, t)
            for t in range(T)
        ]).T + noises[s.name]
        for s in model.sensors
    }
    results = {}
    for label, selection in selections.items():
        selection = tuple(s.name for s in model.chosen(selection))
        worst = None
        for lost in failure_cases(selection, k):
            survivors = tuple(s for s in selection if s not in set(lost))
            whitened = np.hstack([
                clean[s.name] / np.sqrt(s.noise_variance)
                for s in model.chosen(survivors)
            ]) if survivors else np.zeros((samples, 0))
            estimates, P = bayesian_estimate(
                model, survivors, T, whitened, np.eye(model.dimension))
            error = estimates - X
            mse = float(np.mean(np.sum(error**2, axis=1)))
            result = EstimationSummary(
                selection, lost,
                float(np.sqrt(mse / model.dimension)), mse,
                float(np.trace(P)), int(np.linalg.matrix_rank(
                    observability_matrix(model.A, model.observation_matrix(survivors))
                )) if survivors else 0,
            )
            # Rank first: a catastrophic observability violation takes priority.
            rank = (result.survivors_rank < model.dimension, mse, lost)
            if worst is None or rank > worst[0]:
                worst = (rank, result)
        results[label] = worst[1]
    return results
