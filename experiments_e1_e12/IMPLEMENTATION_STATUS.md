# E1-E12 Implementation Status

## Implemented

1. E02 WPE preprocessing:
   - `scripts/prepare/apply_wpe_locata.py`
   - MATLAB override hook in `run_baseline_raw_srp.m`
   - convenience entry: `scripts/run_baselines/run_baseline_raw_srp_wpe.m`
2. E04 physics-prior losses:
   - `scripts/train_nn_frontend.py` (`--loss_mode physics_prior`)
3. E05 no-memory branch:
   - `src/frontend/nn_models/unet_only.py`
   - `--model_name unet_only`
4. E08 uncertainty-aware adaptive-R:
   - Uncertainty exported in `export_nn_predictions_to_mat.py`
   - Inference variance in `src/frontend/nn_infer_wrapper.py`
   - Tracker mapping updates in `compute_observation_quality_rule.m`,
     `adapt_measurement_noise.m`, `run_main_adaptive_v1.m`
5. E12 LOEO protocol:
   - `prepare_nn_data.py --split_mode loeo`
   - fold runner `scripts/run_loeo_pipeline.py`
6. Unified orchestration:
   - `experiments_e1_e12/run_e1_e12_pipeline.py`
   - `scripts/run_main/run_tracking_suite.m`

## Validation Scope Completed

- Python syntax compile check passed for all new/edited Python files.

## Still Requires Runtime Execution

- Full numeric experiment execution (MATLAB + model training) to confirm best-performing configuration.
- Final paper tables/figures must be generated from actual run results.
