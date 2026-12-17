"""Validated finite-dimensional linear cyber-physical sensor model."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np


def finite(value: object, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    v = float(value)
    if not isfinite(v) or (v <= 0 if positive else v < 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'} and finite")
    return v


def integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def frozen_matrix(value, name: str) -> np.ndarray:
    mat = np.array(value, dtype=float, copy=True)
    if mat.ndim != 2 or mat.size == 0 or not np.isfinite(mat).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    mat.setflags(write=False)
    return mat


@dataclass(frozen=True)
class Sensor:
    name: str
    row: tuple[float, ...]
    energy_j: float
    noise_variance: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("sensor name must be nonempty")
        if isinstance(self.row, str):
            raise ValueError("sensor row must be numeric")
        vector = np.asarray(self.row, dtype=float)
        if vector.ndim != 1 or len(vector) == 0 or not np.isfinite(vector).all() or not np.any(vector):
            raise ValueError("sensor row must be a nonzero finite vector")
        object.__setattr__(self, "row", tuple(float(x) for x in vector))
        finite(self.energy_j, "energy_j")
        finite(self.noise_variance, "noise_variance", positive=True)


@dataclass(frozen=True)
class LinearCPS:
    A: np.ndarray
    sensors: tuple[Sensor, ...]

    def __post_init__(self) -> None:
        mat = frozen_matrix(self.A, "A")
        if mat.shape[0] != mat.shape[1]:
            raise ValueError("A must be square")
        sensors = tuple(self.sensors)
        if not sensors:
            raise ValueError("at least one sensor required")
        if len({s.name for s in sensors}) != len(sensors):
            raise ValueError("sensor names must be unique")
        if any(len(s.row) != mat.shape[0] for s in sensors):
            raise ValueError("sensor state dimension mismatch")
        object.__setattr__(self, "A", mat)
        object.__setattr__(self, "sensors", sensors)

    @property
    def dimension(self) -> int:
        return self.A.shape[0]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self.sensors)

    def chosen(self, names) -> tuple[Sensor, ...]:
        names = tuple(names)
        if len(set(names)) != len(names) or not set(names).issubset(self.names):
            raise ValueError("selected sensors must be distinct and known")
        return tuple(s for s in self.sensors if s.name in names)

    def energy(self, names) -> float:
        return float(sum(s.energy_j for s in self.chosen(names)))

    def observation_matrix(self, names) -> np.ndarray:
        return np.array([s.row for s in self.chosen(names)], dtype=float).reshape(-1, self.dimension)

    def noise_covariance(self, names) -> np.ndarray:
        return np.diag([s.noise_variance for s in self.chosen(names)])


@dataclass(frozen=True)
class SelectionConfig:
    failure_tolerance: int = 1
    energy_budget_j: float | None = None
    rank_tolerance: float = 1e-9

    def __post_init__(self) -> None:
        integer(self.failure_tolerance, "failure_tolerance")
        if self.energy_budget_j is not None:
            finite(self.energy_budget_j, "energy_budget_j")
        finite(self.rank_tolerance, "rank_tolerance", positive=True)
