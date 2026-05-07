# E12 LOEO Generalization

## Purpose

Prove cross-environment generalization and avoid data leakage.

## Main Entry

- Dataset split logic in `scripts/prepare_nn_data.py` (LOEO folds)
- Training/inference from E03/E06 under fold protocol

## Inputs

- Session/environment-level split definition (not random frame split).

## Outputs

- Per-fold predictions and metrics
- Aggregated mean/std and confidence interval report

## Pass Criteria

- OOD performance remains stable and superior to baseline references.
