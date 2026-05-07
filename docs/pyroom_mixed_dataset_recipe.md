# Pyroom Mixed Dataset Recipe

## Goal

Expand training diversity for pseudo-peak removal with:
- Real LOCATA NPZ dataset
- Synthetic pyroomacoustics NPZ dataset

Output keeps the same format as existing NN pipeline (`X`, `Y`, `gt_az_deg`, `az_grid_deg`).

## Step 1: Generate Synthetic NPZ

```bash
python scripts/generate_pyroom_nn_dataset.py \
  --root . \
  --out_dir data/nn_dataset_pyroom \
  --n_train 120 --n_val 24 --n_test 24 \
  --duration_sec 3.0 \
  --rt60_min 0.2 --rt60_max 0.9 \
  --overwrite
```

## Step 2: Build Mixed Dataset

`train_synth_ratio=0.7` means synthetic train frame budget is 70% of real train frames.

```bash
python scripts/build_mixed_nn_dataset.py \
  --root . \
  --real_dir data/nn_dataset_e03 \
  --synth_dir data/nn_dataset_pyroom \
  --out_dir data/nn_dataset_mix \
  --train_synth_ratio 0.7
```

Default policy:
- train: real + synthetic
- val/test: real only

## Step 3: Train Residual + Physics-Prior Model

```bash
python scripts/train_nn_frontend.py \
  --root . \
  --data_dir data/nn_dataset_mix \
  --out_dir results/nn_frontend_mix \
  --model_name unet_convlstm \
  --loss_mode physics_prior \
  --output_mode residual \
  --residual_scale 0.35
```

## Step 4: Export Predictions and Evaluate

```bash
python scripts/export_nn_predictions_to_mat.py \
  --root . \
  --npz_dir data/nn_dataset_e03 \
  --checkpoint results/nn_frontend_mix/checkpoints/best.pt \
  --tag nn_srp_mix
```

Then run existing tracking suite in MATLAB.

