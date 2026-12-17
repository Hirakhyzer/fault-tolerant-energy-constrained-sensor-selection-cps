"""Exact enumeration of failure combinations with numerical rank diagnostics."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .model import LinearCPS, SelectionConfig


@dataclass(frozen=True)
class Certificate:
    selected: tuple[str, ...]
    required_rank: int
    minimum_rank: int
    worst_singular_value: float
    checked_failure_sets: int
    meets_requirement: bool
    critical_failures: tuple[str, ...]
    nominal_rank: int


def observability_matrix(A: np.ndarray, C: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    return np.vstack([C @ np.linalg.matrix_power(A, t) for t in range(n)])


def _rank_and_singular(A: np.ndarray, C: np.ndarray, tol: float) -> tuple[int, float]:
    if C.shape[0] == 0:
        return 0, 0.0
    O = observability_matrix(A, C)
    values = np.linalg.svd(O, compute_uv=False)
    if len(values) < A.shape[0]:
        values = np.pad(values, (0, A.shape[0] - len(values)))
    return int(np.count_nonzero(values > tol)), float(values[A.shape[0] - 1])


def verify(model: LinearCPS, selected, config: SelectionConfig = SelectionConfig()) -> Certificate:
    names = tuple(s.name for s in model.chosen(selected))
    k = min(config.failure_tolerance, len(names))
    nominal_rank, _ = _rank_and_singular(
        model.A, model.observation_matrix(names), config.rank_tolerance
    )
    minimum_rank = model.dimension
    worst_singular = float("inf")
    critical = ()
    checked = 0
    for r in range(k + 1):
        for lost in combinations(names, r):
            lost_set = set(lost)
            survivors = tuple(n for n in names if n not in lost_set)
            rank, value = _rank_and_singular(
                model.A, model.observation_matrix(survivors), config.rank_tolerance
            )
            checked += 1
            if rank < minimum_rank or (rank == minimum_rank and value < worst_singular):
                minimum_rank, worst_singular, critical = rank, value, lost
    return Certificate(
        names, model.dimension, minimum_rank, worst_singular,
        checked, minimum_rank == model.dimension, critical, nominal_rank
    )
