from __future__ import annotations

import json
import shutil
from pathlib import Path


def cp(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    base = Path(r"D:/sim128_results")
    out = base / "frozen_baseline_v1"
    out.mkdir(parents=True, exist_ok=True)

    artifacts = {
        "short_snr": [
            base / "benchmark_snr_sweep_v2_short_metrics.csv",
            base / "benchmark_snr_sweep_v2_short_metrics_per_angle.csv",
            base / "benchmark_snr_sweep_v2_short_metrics_mask_stats.csv",
            base / "benchmark_snr_sweep_v2_short_metrics.json",
            base / "benchmark_snr_sweep_v2_short_mae_by_snr_dual.csv",
            base / "benchmark_snr_sweep_v2_short" / "config.yaml",
        ],
        "short_rt60": [
            base / "benchmark_rt60_sweep_v2_short_metrics.csv",
            base / "benchmark_rt60_sweep_v2_short_metrics_per_angle.csv",
            base / "benchmark_rt60_sweep_v2_short_metrics_mask_stats.csv",
            base / "benchmark_rt60_sweep_v2_short_metrics.json",
            base / "benchmark_rt60_sweep_v2_short_mae_by_rt60_dual.csv",
            base / "benchmark_rt60_sweep_v2_short" / "config.yaml",
        ],
        "cont_rt60": [
            base / "benchmark_rt60_sweep_v2_continuous_metrics.csv",
            base / "benchmark_rt60_sweep_v2_continuous_metrics_per_angle.csv",
            base / "benchmark_rt60_sweep_v2_continuous_metrics_mask_stats.csv",
            base / "benchmark_rt60_sweep_v2_continuous_metrics.json",
            base / "benchmark_rt60_sweep_v2_continuous_mae_by_rt60_dual.csv",
            base / "benchmark_rt60_sweep_v2_continuous" / "config.yaml",
        ],
    }

    copied = []
    for group, files in artifacts.items():
        for f in files:
            if f.exists():
                dst = out / group / f.name
                cp(f, dst)
                copied.append(str(dst))

    summary = {
        "frozen_dir": str(out),
        "groups": {k: [str((out / k / Path(x).name)) for x in v if Path(x).exists()] for k, v in artifacts.items()},
        "count": len(copied),
    }
    with (out / "freeze_manifest.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    print(f"frozen at: {out}")
    print(f"files: {len(copied)}")


if __name__ == "__main__":
    main()
