# E1-E12 Experiment Workspace

This folder organizes the publication-oriented experiment chain into 12 units.

## Execution Order

1. E01 raw SRP baseline
2. E02 WPE + raw SRP
3. E03 NN denoise (plain loss)
4. E04 NN denoise (physics priors)
5. E05 U-Net without memory
6. E06 U-Net + ConvLSTM memory
7. E07 fixed-R tracking
8. E08 uncertainty adaptive-R tracking
9. E09 full method
10. E10 ablation (no WPE)
11. E11 ablation (no memory / no adaptive-R)
12. E12 LOEO generalization

## Shared Docs

- `19_experiment_matrix.md`
- `20_per_experiment_protocol.md`
- `18_result_storage_protocol.md`

## Notes

- Each `E*` subfolder has a local README for direct execution guidance.
- Keep all outputs under `results/predictions/<tag>` and `results/metrics/<tag>`.
