import numpy as np
import pytest

from ftcps.benchmarks import benchmark
from ftcps.estimation import bayesian_estimate, paired_estimation
from ftcps.evaluation import evaluate, evaluate_sweep


def test_posterior_decreases_when_adding_sensors():
    model = benchmark("thermal")
    empty = bayesian_estimate(model, (), 3, np.zeros((4, 0)), np.eye(3))[1]
    full = bayesian_estimate(model, model.names, 3, np.zeros((4, 3*len(model.names))), np.eye(3))[1]
    assert np.trace(full) < np.trace(empty)


def test_paired_estimation_reproduces_exactly():
    model = benchmark("thermal")
    choices = {"one": model.names[:3], "clone": model.names[:3]}
    r = paired_estimation(model, choices, samples=80, seed=9)
    assert r["one"] == r["clone"]
    assert r == paired_estimation(model, choices, samples=80, seed=9)


def test_end_to_end_study_is_machine_readable_and_budget_feasible():
    study = evaluate("hydraulic", k=1, budget=5.0, samples=30)
    assert "model" in study and "solutions" in study
    for method, item in study["solutions"].items():
        if item["feasible"]:
            assert item["energy_j"] <= 5 + 1e-10
            assert item["certificate"]["meets_requirement"]
            assert method in study["paired_estimation"]


def test_unfeasible_energy_budget_is_explicit():
    study = evaluate("thermal", k=1, budget=0.0, samples=20)
    assert not study["solutions"]["exact"]["feasible"]
    assert "exact" not in study["paired_estimation"]


def test_sweep_cardinality():
    study = evaluate_sweep(domains=("thermal",), tolerances=(0, 1),
                           budgets=(None,), samples=20)
    assert len(study["studies"]) == 2
