# Fault-Tolerant Energy-Constrained Sensor Selection for CPS

[![CI](https://github.com/Hirakhyzer/fault-tolerant-energy-constrained-sensor-selection-cps/actions/workflows/ci.yml/badge.svg)](https://github.com/Hirakhyzer/fault-tolerant-energy-constrained-sensor-selection-cps/actions/workflows/ci.yml)

**Simulation-only research software** for minimum-energy sensor selection with deterministic observability guarantees under any failure of up to `k` selected sensors.

## Research question

What is the least-cost subset of candidate sensors that keeps the discrete-time linear CPS observable after **every** allowed combination of up to `k` sensor failures?

The project distinguishes a **verified, combinatorial fault-tolerance condition** from mere redundancy scoring or nominal state-estimation accuracy. It does not claim field safety, operational fault diagnosis, or hardware-calibrated energy results.

## Implemented research pipeline

- Exact, exhaustive finite-dimensional observability certification under every failure of up to `k` selected sensors, recording worst-case rank, singular values, and a critical failure witness.
- Minimum-energy sensor selection with an exhaustive exact reference, rank-per-joule greedy baseline, and iterative local exchange search.
- Four illustrative CPS domains: thermal, hydraulic, autonomous, and a deliberately challenging repeated-eigenvalue model.
- Paired Gaussian batch state estimation using common initial states and pre-generated measurement noise; arbitrary positive observation horizons supported.
- Matched global-outage stress tests: apply identical candidate-pool sensor failures to each feasible deployment and export analytic Bayesian posterior risk and observability per scenario.
- A 48-configuration synthetic sensitivity study covering 4 domains × 3 sensor-failure tolerances × 4 sensing-energy budgets (unrestricted, 0.8, 1.6, and 2.8 J).
- Cross-version regression testing on Python 3.10–3.12, JSON evidence exports, methodology, and citation metadata.

## Run the full experiment

```bash
git clone https://github.com/Hirakhyzer/fault-tolerant-energy-constrained-sensor-selection-cps.git
cd fault-tolerant-energy-constrained-sensor-selection-cps
python -m pip install -e ".[dev]"
python -m pytest
python experiments/run_sweep.py --samples 400 --output artifacts/sweep.json
```

The energy values are **assumed sensing costs**, not calibrated physical measurements. The fault-tolerance certificate applies only to the declared linear matrices, sensor definitions, independent sensor-removal combinations, and numerical rank tolerance. Observability is not an operational safety guarantee.

Read [docs/METHODOLOGY.md](docs/METHODOLOGY.md), [CHANGELOG.md](CHANGELOG.md), and [CITATION.cff](CITATION.cff) for research assumptions, release details, and citation information.
