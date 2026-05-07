# E03 NN Denoise (Plain)

## Purpose

Train spectrum-to-spectrum NN without extra physics-prior losses.

## Main Entry

- Python: `scripts/prepare_nn_data.py`
- Python: `scripts/train_nn_frontend.py`
- Python: `scripts/export_nn_predictions_to_mat.py`

## Inputs

- `data/index/sequence_index.csv`
- Prepared sequence `.mat` files

## Outputs

- `data/nn_dataset/*`
- `results/nn_frontend/checkpoints/best.pt`
- `results/predictions/nn_srp_plain/*`

## Pass Criteria

- Training converges on val split.
- NN front-end beats or matches E01 raw baseline.
