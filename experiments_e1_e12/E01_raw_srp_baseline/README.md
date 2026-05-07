# E01 Raw SRP Baseline

## Purpose

Build the non-learning baseline for all later comparisons.

## Main Entry

- MATLAB: `scripts/run_baselines/run_baseline_raw_srp.m`

## Inputs

- Prepared LOCATA sequences and sequence index.
- Frontend config: `configs/frontend/srp_default.m`

## Outputs

- `results/predictions/raw_srp/*`
- `results/metrics/raw_srp/raw_srp_metrics.csv`

## Pass Criteria

- All target sequences produce valid `.mat` predictions.
- Baseline MAE/RMSE table is generated and archived.
