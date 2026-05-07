# E05 U-Net Without Memory

## Purpose

Provide no-memory control group for temporal module validation.

## Main Entry

- Model variant: `src/frontend/nn_models` (U-Net only)
- Training: `scripts/train_nn_frontend.py`

## Inputs

- Same data and split as E06 for strict control.

## Outputs

- `results/nn_frontend/checkpoints/best_unet_only.pt`
- `results/predictions/nn_srp_unet_only/*`

## Pass Criteria

- Reproducible control baseline for E06 comparison.
