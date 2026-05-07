# sim128_pipeline

当前主线已切到 **v2 数据结构**（源数据优先）：

- `raw_audio/`：每样本 `[M,N]`
- `stft/`：可选保存复杂 STFT
- `features/`：`P_CBF/P_SRP/P_MUSIC/P_MVDR/RE_CPS/IM_CPS/IPD`
- `labels/`：`gt_az_deg` 等
- `metadata.csv` + `manifest_{train,val,test}.csv`
- `array_geometry.npy` + `config.yaml`

并且频段会按阵列最近邻间距自动限幅：
- `f_alias = c/(2*d_nn)`
- `f_high = min(f_high_user, f_alias * margin)`

## 推荐命令
```powershell
python paper_rebuild_framework/sim128_pipeline/scripts/generate_sim_dataset_128_v2.py \
  --root paper_rebuild_framework \
  --mic_mat "D:\shuju\组会汇报\资料\p_mic_new.mat" \
  --save_stft --overwrite

python paper_rebuild_framework/sim128_pipeline/scripts/validate_sim_dataset_128_v2.py \
  --root paper_rebuild_framework \
  --dataset_dir data/sim_dataset_128_v2 \
  --task static
```


## Controlled Benchmark????????

???????????????
```powershell
python paper_rebuild_framework/sim128_pipeline/scripts/generate_controlled_benchmark_128.py   --root paper_rebuild_framework   --mic_mat "D:\shuju\????\??\p_mic_new.mat"   --mode controlled   --num_samples_per_condition 3   --rt60_list 0   --snr_list 30   --az_list -80 -60 -40 -20 0 20 40 60 80   --disable_srp --out_dir data/benchmark_sanity_v1 --overwrite

python paper_rebuild_framework/sim128_pipeline/scripts/validate_controlled_benchmark_128.py   --root paper_rebuild_framework   --data_dir data/benchmark_sanity_v1   --methods cbf music mvdr
```

????????
- ?????`MAE/RMSE/Acc@5deg/GrossErr@20deg/Latency`
- ???????`*_per_angle.csv`
- ?????????`d_nn`?`effective f_low/f_high`
