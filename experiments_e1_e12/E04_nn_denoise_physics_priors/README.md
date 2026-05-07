# E04 NN Denoise (Physics Priors)

## Purpose

Validate geometry-aware losses (circular continuity, peak-width prior).

## Main Entry

- Modify and run: `scripts/train_nn_frontend.py`
- Export: `scripts/export_nn_predictions_to_mat.py`

## Inputs

- Same dataset protocol as E03.

## Outputs

- `results/nn_frontend/checkpoints/best_physics.pt`
- `results/predictions/nn_srp_physics/*`

## Pass Criteria

- Improves pseudo-peak suppression and/or MAE versus E03.
- Ablation-ready logs retained.
