"""Transparent synthetic CPS domains. No calibration or physical measurements."""
from __future__ import annotations

import numpy as np

from .model import LinearCPS, Sensor

DOMAINS = ("thermal", "hydraulic", "autonomous", "repeated_modes")


def benchmark(domain: str = "thermal") -> LinearCPS:
    if domain == "thermal":
        A = np.array([[0.94, 0.035, 0.0], [0.025, 0.93, 0.02], [0.0, 0.04, 0.92]])
        labels = ("zone", "supply", "return")
    elif domain == "hydraulic":
        A = np.array([[0.96, 0.05, 0.0], [0.02, 0.91, 0.07], [0.0, 0.025, 0.95]])
        labels = ("pressure", "flow", "level")
    elif domain == "autonomous":
        A = np.array([[1.0, 0.10, 0.0], [0.0, 0.98, 0.04], [0.0, 0.0, 0.91]])
        labels = ("position", "velocity", "heading")
    elif domain == "repeated_modes":
        # Repeated eigenvalues require more than a single observation row.
        A = np.diag([0.92, 0.92, 0.86])
        labels = ("mode_a", "mode_b", "mode_c")
    else:
        raise ValueError("unknown synthetic domain")
    I = np.eye(len(labels))
    sensors = []
    for i, name in enumerate(labels):
        sensors.append(Sensor(name, tuple(I[i]), 0.60 + 0.12*i, 0.045+0.012*i))
        sensors.append(Sensor(name+"_backup", tuple(I[i]), 0.37 + 0.10*i, 0.09+0.015*i))
    sensors.extend((
        Sensor("cross_01", tuple((I[0]+I[1])/2), 0.42, 0.08),
        Sensor("cross_12", tuple((I[1]+I[2])/2), 0.43, 0.08),
    ))
    return LinearCPS(A, tuple(sensors))
