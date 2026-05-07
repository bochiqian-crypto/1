# E06 U-Net + ConvLSTM Memory

## Purpose

Show memory module suppresses short-lived and non-physical pseudo-peaks.

## Main Entry

- Model: `src/frontend/nn_models/unet_convlstm.py`
- Training: `scripts/train_nn_frontend.py`
- Export: `scripts/export_nn_predictions_to_mat.py`

## Inputs

- Same split and protocol as E05.

## Outputs

- `results/nn_frontend/checkpoints/best_unet_convlstm.pt`
- `results/predictions/nn_srp_memory/*`

## Pass Criteria

- Better jump-rate/jitter and competitive MAE vs E05.
