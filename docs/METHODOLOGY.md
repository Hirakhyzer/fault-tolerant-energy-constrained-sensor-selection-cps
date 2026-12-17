# Methodology: k-fault-resilient energy-constrained sensing

## 1. Scientific question

Choose a low-energy subset S of candidate scalar sensors for a known discrete-time, linear time-invariant CPS x[t+1] = A x[t]. Sensor i provides y_i[t] = c_i x[t] + v_i[t]. The sensing cost is the sum of configured, **synthetic** per-sensor energy proxies; no power-system or device electrical consumption is measured.

For any surviving sensor subset T, the finite-dimensional observability matrix is

```text
O(A,C_T) = [ C_T ; C_T A ; ... ; C_T A^(n-1) ].
```

S is **k-fault-observable** if rank(O(A,C_(S\F))) = n for every failure subset F contained in S with size at most k. This stronger condition implies nominal observability but is not equivalent to merely selecting n+k sensors. The rank is a numerical SVD test under a documented fixed absolute singular-value tolerance; practical rank decisions can be sensitive near ill-conditioning.

## 2. Exact verification and certificates

The verifier enumerates every combination of failed **selected sensors** of cardinality 0 through min(k,|S|), recording the worst numerical rank and its witness failure pattern, the smallest singular value of the observability matrix across checked failures, the nominal rank, and the count of checked subsets. This is a finite, exhaustive certificate for the declared matrices and tolerance, **not** a formal guarantee of physical operation.

For a fixed A and independent sensor failures, adding additional available sensors cannot make an observable configuration unobservable. This monotonicity permits a feasibility precheck on all candidate sensors and safe pruning of over-budget configurations. The initial exact solver exhaustively enumerates eligible combinations of up to 22 candidate sensors and chooses the minimum-energy feasible subset, breaking ties by count and name. Worst-case computational complexity is exponential.

When no subset meets both robustness and budget requirements, the solver explicitly reports infeasibility rather than claiming resilience.

## 3. Reference algorithms

- **Exact enumeration:** exhaustive subset search with incumbent energy and budget pruning, giving a finite-instance minimum-energy reference.
- **Greedy:** iteratively add the candidate with the largest improvement in worst-case observable rank per unit of synthetic sensing energy, followed by deterministic ties. The worst-case rank may stay flat for several steps even when eventual redundancy is necessary; the heuristic can stall or yield a suboptimal or infeasible result.
- **Local search:** start from a feasible greedy result and perform improving single-sensor deletions/exchanges; no global optimality guarantee.

Optimality gaps are meaningful only for feasible heuristics and an existing exact feasible reference. Gaps are reported in joules of modeled sensor cost rather than claimed device measurements.

## 4. Estimation experiments

Generate independent initial states x0 from N(0,I) and independent zero-mean Gaussian observation noise for each sensor and discrete time. Stack T-step sensor observations, whiten each by its configured standard deviation, and estimate x0 using the Gaussian prior and batch Bayesian least squares. The estimator knows which sensors are unavailable. There is **no process noise** in the current model; this is not a nonlinear filter or state feedback control study.

The same latent state and pre-generated sensor-noise arrays are reused across compared sensor configurations, avoiding confounding by independent random trajectories. The observation generator computes exactly T model powers for the requested measurement horizon (not necessarily the state dimension). Within each selected configuration, its own possible failure subsets are enumerated and an empirical worst-case is recorded. Since each method may deploy a different set, those worst patterns are **not identically paired global failure scenarios**. Consequently the worst-case empirical RMSE comparison is descriptive and conditional. A separate matched global-outage protocol below enables comparisons under identical outage masks.

Metrics include selected modeled sensing energy, number of surviving-observability failure configurations, worst rank/singular diagnostic, per-state RMSE for the selected configuration's worst empirical failure, and Bayesian posterior trace.

### Matched global-outage stress tests

For each configuration, enumerate global failure masks of size 0 through min(k,N), where N is the total number of candidate sensors (not just the deployed sensors). Apply each mask to every feasible method by intersecting it with that method's selected sensor set. For the default eight-candidate models this yields 1, 9, or 37 common scenarios for k=0, 1, or 2. A mask that contains an undeployed sensor has no direct effect on that deployment.

For each surviving subset, calculate the posterior covariance P using the same identity prior, linear dynamics, measurement noise variances, and default observation horizon as the existing estimation protocol. Under these assumptions, trace(P) is the conditional expected squared L2 error of the posterior mean, and sqrt(trace(P)/n) is the root of the expected per-state squared error (not a Monte Carlo estimate). Observability is checked separately with the selection configuration's absolute rank tolerance. JSON evidence records the common failure mask, actual deployed losses, surviving rank and posterior metrics per feasible method, as well as each method's worst expected risk and observable-scenario count.

These are exhaustive bounded-cardinality stress cases, not a probability-weighted reliability model. They do not establish correlated outage probabilities, hardware behavior, or operational safety. The optimization objective and independent-failure certificate remain unchanged.

## 5. Synthetic CPS benchmarks

Four deliberately small, transparent linear CPS examples represent thermal (zone/supply/return), hydraulic (pressure/flow/level), autonomous (position/velocity/heading), and a repeated-eigenvalue three-mode diagnostic. The repeated-mode system tests a harder observability structure: one measurement cannot separate distinct eigenvectors with identical dynamics. Each has primary, backup, and coupled measurements with fixed illustrative costs/noise variances. No plant is identified against real data.

The default study evaluates 4 domains × 3 failure tolerances (0,1,2) × 4 budgets (unrestricted, 0.8 J, 1.6 J, and 2.8 J), resulting in 48 configurations. Tight budgets intentionally produce infeasible cases, which are explicitly reported. A reproducible JSON record contains every matrix, sensor definition, certificate and optimization output.

## 6. Reproducibility

```bash
python -m pip install -e ".[dev]"
python -m pytest
python experiments/run_sweep.py --samples 400 --output artifacts/sweep.json
```

Report commit SHA, interpreter and NumPy versions, failure tolerance, sensor costs, rank tolerance, optimization method, random seed, estimation horizon and sample count.

## 7. Limitations

The implementation models independent per-sensor failures, not arbitrary correlated electronics, shared communications paths, network timing, malicious interference, false but non-missing readings, or actual hardware resilience. Full observability is not equivalent to bounded noise amplification or physical safety. Energy proxies are not measured electricity usage. The exhaustive verifier and exact solver are intended for small synthetic examples, not proof of tractable solutions for industrial-scale fleets.
