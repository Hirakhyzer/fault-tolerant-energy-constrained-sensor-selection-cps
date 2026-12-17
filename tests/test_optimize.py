from itertools import combinations
import pytest
from ftcps.model import LinearCPS, Sensor, SelectionConfig
from ftcps.observability import verify
from ftcps.optimize import compare, exact, greedy, local_search
from tests.test_model import tiny


def test_exact_is_minimum_energy_single_failure_tolerant():
    m = tiny()
    cfg = SelectionConfig(1)
    optimal = exact(m, cfg)
    assert optimal.feasible
    assert optimal.selected == ("a", "b", "c", "d") or set(optimal.selected) == set(m.names)
    assert optimal.energy_j == pytest.approx(2.8)
    assert optimal.certificate.meets_requirement


def test_exhaustive_reference_matches_manual_powerset():
    m = tiny()
    cfg = SelectionConfig(0)
    all_options = [
        (m.energy(names), len(names), tuple(s.name for s in m.chosen(names)))
        for r in range(len(m.sensors)+1)
        for names in combinations(m.names, r)
        if verify(m, names, cfg).meets_requirement
    ]
    expected = min(all_options)
    assert exact(m, cfg).energy_j == expected[0]


def test_zero_budget_not_falsely_reported_feasible():
    output = compare(tiny(), SelectionConfig(1, energy_budget_j=0))
    assert all(not item.feasible for item in output.values())
    assert all(item.optimality_gap_j is None for item in output.values())


def test_empty_available_state_reports_failure():
    model = LinearCPS([[.9, .1], [0, .9]], (Sensor("one", (1, 0), 1, .1),))
    result = exact(model, SelectionConfig(1))
    assert not result.feasible


def test_local_search_never_worse_than_greedy_when_feasible():
    result = compare(tiny(), SelectionConfig(1))
    assert result["local_search"].energy_j <= result["greedy"].energy_j + 1e-10


@pytest.mark.parametrize("k", [0, 1, 2])
def test_exact_selections_are_adversarially_verified(k):
    m = tiny()
    optimal = exact(m, SelectionConfig(k))
    if optimal.feasible:
        assert verify(m, optimal.selected, SelectionConfig(k)).meets_requirement
