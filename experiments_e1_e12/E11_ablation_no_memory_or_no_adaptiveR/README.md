# E11 Ablation: No Memory / No Adaptive-R

## Purpose

Isolate contributions of temporal memory and adaptive measurement noise.

## Main Entry

- No-memory branch: E05 + E07
- No-adaptiveR branch: E06 + E07

## Inputs

- Same data split and same evaluation protocol as E09.

## Outputs

- `results/predictions/ablation_no_memory/*`
- `results/predictions/ablation_no_adaptiveR/*`
- Matching metrics folders

## Pass Criteria

- At least one core metric degrades vs E09 in each branch.
