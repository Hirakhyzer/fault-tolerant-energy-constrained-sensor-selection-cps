import numpy as np
import pytest
from ftcps.model import Sensor, LinearCPS, SelectionConfig
from ftcps.observability import verify


def tiny():
    return LinearCPS(np.diag([0.9, 0.8]), (
        Sensor("a", (1, 0), 1, .1), Sensor("b", (0, 1), 1, .1),
        Sensor("c", (1, 0), .4, .2), Sensor("d", (0, 1), .4, .2),
    ))


def test_nominal_observability_and_single_fault_certificate():
    m = tiny()
    assert verify(m, ("a", "b"), SelectionConfig(0)).meets_requirement
    one = verify(m, ("a", "b"), SelectionConfig(1))
    assert not one.meets_requirement
    full = verify(m, m.names, SelectionConfig(1))
    assert full.meets_requirement
    assert full.checked_failure_sets == 5
    assert full.minimum_rank == 2


def test_failures_include_all_subsets_not_only_maximum():
    m = tiny()
    result = verify(m, m.names, SelectionConfig(2))
    assert result.checked_failure_sets == 1 + 4 + 6
    assert not result.meets_requirement


def test_defensive_copy_and_sensor_validation():
    A = np.eye(2)
    model = LinearCPS(A, (Sensor("s", (1, 0), .5, 1),))
    A[0, 0] = 5
    assert model.A[0, 0] == 1
    with pytest.raises(ValueError):
        model.A[0, 0] = 2
    with pytest.raises(ValueError):
        Sensor("a", (1, np.nan), 1, .1)
    with pytest.raises(ValueError):
        Sensor("a", (1,), -1, .1)
    with pytest.raises(ValueError):
        SelectionConfig(failure_tolerance=True)


def test_unknown_or_repeated_selected_sensor_rejected():
    m = tiny()
    with pytest.raises(ValueError):
        verify(m, ("not-real",))
    with pytest.raises(ValueError):
        verify(m, ("a", "a"))
