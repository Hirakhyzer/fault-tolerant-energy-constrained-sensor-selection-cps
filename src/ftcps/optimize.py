"""Exact minimum-energy selection and auditable greedy/local search baselines."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from math import isfinite

from .model import LinearCPS, SelectionConfig
from .observability import Certificate, verify


@dataclass(frozen=True)
class Solution:
    method: str
    selected: tuple[str, ...]
    energy_j: float
    certificate: Certificate
    evaluations: int
    feasible: bool
    optimality_gap_j: float | None = None


def _solution(model, names, config, method, evaluations, gap=None):
    cert = verify(model, names, config)
    energy = model.energy(names)
    feasible = cert.meets_requirement and (
        config.energy_budget_j is None or energy <= config.energy_budget_j + 1e-10
    )
    return Solution(method, cert.selected, energy, cert, evaluations, feasible, gap)


def exact(model: LinearCPS, config: SelectionConfig = SelectionConfig()) -> Solution:
    """Exhaustive reference with cost pruning, deterministic ties, n <= 22."""
    if len(model.sensors) > 22:
        raise ValueError("exact enumeration limited to 22 sensors")
    full_cert = verify(model, model.names, config)
    if not full_cert.meets_requirement:
        return _solution(model, (), config, "exact", 1)
    # Failure resilience is monotone in adding available independent sensors.
    # Enumerate low-energy combinations, pruning any combination over incumbent.
    candidates = sorted(model.sensors, key=lambda s: (s.energy_j, s.name))
    best = None
    evaluations = 1
    for size in range(len(candidates) + 1):
        for subset in combinations(candidates, size):
            names = tuple(s.name for s in subset)
            energy = model.energy(names)
            if config.energy_budget_j is not None and energy > config.energy_budget_j + 1e-10:
                continue
            if best is not None and energy > best.energy_j + 1e-10:
                continue
            candidate = _solution(model, names, config, "exact", 0)
            evaluations += 1
            if not candidate.feasible:
                continue
            if best is None or (candidate.energy_j, len(candidate.selected), candidate.selected) < (
                best.energy_j, len(best.selected), best.selected
            ):
                best = candidate
    return (Solution("exact", best.selected, best.energy_j, best.certificate, evaluations, True, 0.0)
            if best is not None else _solution(model, (), config, "exact", evaluations))


def greedy(model: LinearCPS, config: SelectionConfig = SelectionConfig()) -> Solution:
    """Rank-gain per joule under adversarial failures; no global guarantee."""
    names: tuple[str, ...] = ()
    evaluations = 0
    while True:
        current = verify(model, names, config)
        evaluations += 1
        if current.meets_requirement:
            return _solution(model, names, config, "greedy", evaluations)
        improvements = []
        for sensor in model.sensors:
            if sensor.name in names:
                continue
            trial = (*names, sensor.name)
            cost = model.energy(trial)
            if config.energy_budget_j is not None and cost > config.energy_budget_j + 1e-10:
                continue
            candidate = verify(model, trial, config)
            evaluations += 1
            gain = candidate.minimum_rank - current.minimum_rank
            delta = sensor.energy_j
            rank = (-gain / delta if delta > 0 else (float("-inf") if gain > 0 else 0.0),
                    candidate.minimum_rank * -1, cost, sensor.name)
            improvements.append((rank, sensor.name))
        if not improvements:
            break
        chosen = min(improvements)[1]
        names = (*names, chosen)
        if len(names) == len(model.sensors):
            break
    return _solution(model, names, config, "greedy", evaluations)


def local_search(model: LinearCPS, config: SelectionConfig = SelectionConfig()) -> Solution:
    """Improve feasible greedy result with deletions and one-for-one exchanges."""
    initial = greedy(model, config)
    if not initial.feasible:
        return _solution(model, initial.selected, config, "local_search", initial.evaluations)
    best = initial
    evaluations = initial.evaluations
    while True:
        neighbors = []
        chosen = set(best.selected)
        for old in (None, *best.selected):
            base = chosen - {old} if old is not None else chosen
            for new in (None, *(s.name for s in model.sensors if s.name not in base)):
                trial = tuple(base | ({new} if new is not None else set()))
                value = _solution(model, trial, config, "local_search", 0)
                evaluations += 1
                if value.feasible and (value.energy_j, len(value.selected), value.selected) < (
                    best.energy_j, len(best.selected), best.selected
                ):
                    neighbors.append(value)
        if not neighbors:
            break
        best = min(neighbors, key=lambda s: (s.energy_j, len(s.selected), s.selected))
    return Solution("local_search", best.selected, best.energy_j, best.certificate, evaluations, True)


def compare(model: LinearCPS, config: SelectionConfig = SelectionConfig()) -> dict[str, Solution]:
    optimal = exact(model, config)
    output = {"exact": optimal}
    for method in (greedy, local_search):
        solution = method(model, config)
        gap = (solution.energy_j - optimal.energy_j
               if solution.feasible and optimal.feasible else None)
        output[method.__name__] = Solution(
            method.__name__, solution.selected, solution.energy_j,
            solution.certificate, solution.evaluations, solution.feasible, gap
        )
    return output
