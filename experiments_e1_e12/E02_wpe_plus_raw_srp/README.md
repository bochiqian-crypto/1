# E02 WPE + Raw SRP

## Purpose

Measure pure physical dereverberation gain before any NN module.

## Main Entry

- WPE preprocessing script (to be added): `scripts/prepare/apply_wpe_locata.py`
- Then run: `scripts/run_baselines/run_baseline_raw_srp.m`

## Inputs

- Same sequences as E01, but with WPE-processed multichannel audio.

## Outputs

- `results/predictions/raw_srp_wpe/*`
- `results/metrics/raw_srp_wpe/raw_srp_metrics.csv`

## Pass Criteria

- Same protocol as E01.
- Compare E02 vs E01 on MAE/RMSE + pseudo-peak metrics.
