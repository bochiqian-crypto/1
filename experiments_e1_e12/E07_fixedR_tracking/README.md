# E07 Fixed-R Tracking

## Purpose

Set the tracker-side baseline with constant measurement noise.

## Main Entry

- MATLAB: `scripts/run_baselines/run_baseline_kf.m`
- MATLAB: `scripts/run_baselines/run_baseline_pf.m`

## Inputs

- Frontend predictions from E01 or E03/E06.

## Outputs

- `results/predictions/kf_*`
- `results/predictions/pf_*`
- `results/metrics/kf_*` and `results/metrics/pf_*`

## Pass Criteria

- Stable fixed-R reference for E08 adaptive-R comparison.
