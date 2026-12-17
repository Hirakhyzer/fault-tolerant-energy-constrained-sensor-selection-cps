"""Regression checks for matched global sensor outages."""
from math import comb

import numpy as np
import pytest

from ftcps.benchmarks import benchmark
from ftcps.evaluation import evaluate
from ftcps.model import LinearCPS, SelectionConfig, Sensor
from ftcps.outages import matched_outages


def test_shared_masks_and_analytic_posterior():
    model = LinearCPS(np.array([[1.0]]), (
        Sensor("a", (1.0,), 1.0, 1.0),
        Sensor("b", (1.0,), 1.0, 1.0),
    ))
    result = matched_outages(model, {"left": ("a",), "right": ("b",)},
                             SelectionConfig(failure_tolerance=1), horizon=2)
    assert result["scenario_count"] == 3
    by_mask = {row["global_failed"]: row["methods"] for row in result["scenarios"]}
    assert by_mask[()]["left"]["posterior_trace"] == pytest.approx(1 / 3)
    assert by_mask[("a",)]["left"]["posterior_trace"] == pytest.approx(1)
    assert by_mask[("a",)]["left"]["survivors_rank"] == 0
    assert by_mask[("a",)]["right"]["failed_deployed"] == ()
    assert by_mask[("a",)]["right"]["posterior_trace"] == pytest.approx(1 / 3)
    assert by_mask[("b",)]["right"]["observable"] is False
    assert result["summary"]["left"]["observable_scenarios"] == 2
    assert result["summary"]["right"]["worst_global_failed"] == ("b",)


def test_global_enumeration_and_repeatability():
    model = benchmark("repeated_modes")
    config = SelectionConfig(failure_tolerance=2)
    selected = {"all": model.names}
    first = matched_outages(model, selected, config)
    assert first == matched_outages(model, selected, config)
    assert first["scenario_count"] == sum(comb(len(model.names), r) for r in range(3))
    assert all(row["methods"]["all"]["observable"] for row in first["scenarios"])


def test_validation_and_rank_tolerance():
    model = LinearCPS(np.array([[1.0]]), (Sensor("weak", (1e-6,), 1.0, 1.0),))
    config = SelectionConfig(failure_tolerance=0, rank_tolerance=1e-5)
    result = matched_outages(model, {"weak": ("weak",)}, config)
    assert not result["scenarios"][0]["methods"]["weak"]["observable"]
    with pytest.raises(ValueError):
        matched_outages(model, {"invalid": ("unknown",)}, config)
    with pytest.raises(ValueError):
        matched_outages(model, {}, config, horizon=0)


def test_evaluation_exports_only_feasible_methods():
    study = evaluate("thermal", k=1, budget=0.0, samples=2)
    result = study["matched_outages"]
    assert result["summary"] == {}
    assert result["scenario_count"] == 9
    assert all(row["methods"] == {} for row in result["scenarios"])
    study = evaluate("thermal", k=0, samples=2)
    result = study["matched_outages"]
    assert set(result["summary"]) == {
        name for name, solution in study["solutions"].items() if solution["feasible"]
    }
