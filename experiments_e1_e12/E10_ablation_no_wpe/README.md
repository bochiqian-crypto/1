# E10 Ablation: No WPE

## Purpose

Quantify contribution of physical dereverberation in full pipeline.

## Main Entry

- Same as E09 but disable/remove WPE preprocessing.

## Inputs

- Raw audio and same model/tracker settings as E09.

## Outputs

- `results/predictions/ablation_no_wpe/*`
- `results/metrics/ablation_no_wpe/*`

## Pass Criteria

- Clear performance delta relative to E09 for ablation evidence.
