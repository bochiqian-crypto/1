# NN Frontend Experiment Guide

This guide adds a spatiotemporal NN frontend (U-Net + ConvLSTM) to the existing `paper_rebuild_framework` pipeline:

`audio -> SRP-PHAT dirty spectrum -> NN denoise -> peak angle -> KF/PF tracker`

## 1) New files

- `src/frontend/nn_models/modules.py`
- `src/frontend/nn_models/unet_convlstm.py`
- `src/frontend/dataset.py`
- `src/frontend/nn_infer_wrapper.py`
- `scripts/prepare_nn_data.py`
- `scripts/train_nn_frontend.py`

## 2) Dataset preparation

Run from repository root:

```bash
python paper_rebuild_framework/scripts/prepare_nn_data.py --root paper_rebuild_framework --clear_out --test_sequence_contains recording3 --train_ratio_within_sequence 0.7
```

Output layout:

- `paper_rebuild_framework/data/nn_dataset/train/*.npz`
- `paper_rebuild_framework/data/nn_dataset/val/*.npz`
- `paper_rebuild_framework/data/nn_dataset/test/*.npz`

Each file contains:

- `X`: dirty SRP spectra, shape `[T, 1, 360]`
- `Y`: Gaussian-smoothed GT label spectra, shape `[T, 1, 360]`
- `gt_az_deg`, `az_grid_deg`, `sequence_id`

Notes:

- Split scheme-1: `recording3 -> test`; other recordings are split by contiguous time (`70% train + 30% val`).
- Labels use circular Gaussian smoothing with `sigma_deg` (default `4`).
- Input is frame-wise min-max normalized to `[0,1]`.

## 3) Training

```bash
python paper_rebuild_framework/scripts/train_nn_frontend.py --root paper_rebuild_framework --seq_len 16 --batch_size 16
```

Training defaults:

- Loss: `alpha * MSE + beta * BCE` (`alpha=0.4`, `beta=1.0`)
- Optimizer: `AdamW`
- Scheduler: `ReduceLROnPlateau`
- Early stopping: `patience=10`

Artifacts:

- Best checkpoint: `results/nn_frontend/checkpoints/best.pt`
- Last checkpoint: `results/nn_frontend/checkpoints/last.pt`
- Log: `results/nn_frontend/train_log.csv`

## 4) Inference

Given an input NPZ with `X`:

```bash
python paper_rebuild_framework/src/frontend/nn_infer_wrapper.py \
  --checkpoint paper_rebuild_framework/results/nn_frontend/checkpoints/best.pt \
  --input_npz paper_rebuild_framework/data/nn_dataset/test/<sequence>.npz \
  --output_npz paper_rebuild_framework/results/nn_frontend/<sequence>_pred.npz
```

Output includes:

- `Y_pred`: cleaned spectra `[T,1,360]`
- `peak_deg`: per-frame peak angle index

## 5) Integration with tracking layer

In existing PF/KF scripts, replace raw frontend observation with NN-cleaned peak angle:

1. Compute dirty SRP spectrum as before.
2. Pass sequence (or rolling window) to `NNFrontendInferencer`.
3. Convert `peak_deg` to radians and feed as measurement to PF/KF update.

## 6) Suggested ablation matrix

- Raw SRP + PF (baseline)
- NN-SRP + PF
- Raw SRP + KF
- NN-SRP + KF
- NN variants: with/without ConvLSTM, different `seq_len`

Track:

- MAE / RMSE
- Ghost peaks ratio
- Time-axis error around sharp turning points
