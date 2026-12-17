"""Fault-tolerant sensor selection for synthetic linear cyber-physical systems."""
from .model import LinearCPS, Sensor, SelectionConfig
from .observability import Certificate, observability_matrix, verify
from .optimize import Solution, exact, greedy, local_search, compare

__version__ = "0.1.0"
__all__ = [
    "LinearCPS", "Sensor", "SelectionConfig", "Certificate",
    "observability_matrix", "verify", "Solution", "exact", "greedy",
    "local_search", "compare",
]
