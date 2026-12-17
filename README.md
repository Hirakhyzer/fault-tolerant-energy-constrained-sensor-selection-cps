# Fault-Tolerant Energy-Constrained Sensor Selection for CPS

[![CI](https://github.com/Hirakhyzer/fault-tolerant-energy-constrained-sensor-selection-cps/actions/workflows/ci.yml/badge.svg)](https://github.com/Hirakhyzer/fault-tolerant-energy-constrained-sensor-selection-cps/actions/workflows/ci.yml)

**Simulation-only research software** for minimum-energy sensor selection with deterministic observability guarantees under any failure of up to `k` selected sensors.

## Research question

What is the least-cost subset of candidate sensors that keeps the discrete-time linear CPS observable after **every** allowed combination of up to `k` sensor failures?

The project distinguishes a **verified, combinatorial fault-tolerance condition** from mere redundancy scoring or nominal state-estimation accuracy. It does not claim field safety, operational fault diagnosis, or hardware-calibrated energy results.

The initial development targets exact optimization, observable-basis/critical-failure certificates, deterministic heuristic comparisons, and paired synthetic state-estimation benchmarks across reduced-order CPS domains. See the methodology and changelog as modules are implemented.
