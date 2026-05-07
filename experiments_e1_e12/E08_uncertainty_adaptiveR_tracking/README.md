# E08 Uncertainty Adaptive-R Tracking

## Purpose

Validate confidence/variance-aware measurement noise adaptation in tracker.

## Main Entry

- MATLAB: `scripts/run_main/run_main_adaptive_v1.m`
- Related tracker functions under `src/tracker/*`

## Inputs

- Frontend predictions with confidence (recommended from E06).

## Outputs

- `results/predictions/adaptive_*`
- `results/metrics/adaptive_*`

## Pass Criteria

- Better robustness than E07 on noisy/low-confidence segments.
