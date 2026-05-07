# E09 Full Method

## Purpose

Run complete pipeline: WPE + physics-prior NN + memory + adaptive-R tracking.

## Main Entry

- E02 preprocessing + E04/E06 frontend + E08 tracker

## Inputs

- WPE-enhanced multichannel data
- Best NN checkpoint
- Adaptive tracker config

## Outputs

- `results/predictions/full_method/*`
- `results/metrics/full_method/*`
- Main paper table/figure candidates

## Pass Criteria

- Achieves overall best (or Pareto best) under fixed protocol.
