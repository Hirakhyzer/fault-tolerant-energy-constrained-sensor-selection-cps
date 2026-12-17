# Changelog

## v0.1.0 — 2026-12-17

- Validated finite-dimensional CPS sensor model and fixed-absolute-tolerance observability tests.
- Exhaustive certification against up to k selected-sensor failure combinations.
- Minimum-energy exact solver, greedy and local exchange baselines.
- Three synthetic CPS benchmarks with reproducible paired Bayesian estimation.
- Cross-domain experiment CLI, JSON evidence, regression tests, and Python 3.10–3.12 CI.

All outcomes are synthetic; no hardware testing or field-safety assurance is claimed.

- Add a repeated-eigenvalue observability diagnostic and meaningful tight-budget configurations (48 total), including explicit infeasible selections.
- Repair the shared-observation generator to support an arbitrary positive measurement horizon, not only one equal to the state dimension; add covariance-calibration regression tests.
