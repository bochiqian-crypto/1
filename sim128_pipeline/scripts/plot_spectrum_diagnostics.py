from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", type=str, default=r"D:/sim128_results/benchmark_diag_continuous_snr30")
    ap.add_argument("--out_dir", type=str, default=r"D:/sim128_results/diagnostics_plots")
    args = ap.parse_args()

    ds = Path(args.dataset_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(ds / "metadata.csv")
    targets_az = [-60.0, 0.0, 60.0]
    targets_rt = [0.0, 0.2, 0.4, 0.6, 1.0]

    rows = []
    for az in targets_az:
        for rt in targets_rt:
            sub = meta[(meta["gt_az_deg"].round(6) == az) & (meta["rt60"].round(6) == rt)]
            if sub.empty:
                continue
            sid = sub.iloc[0]["sample_id"]
            feat = np.load(ds / "features" / f"{sid}.npz", allow_pickle=False)
            az_grid = feat["az_grid_deg"]
            valid = feat["valid_frame_mask"].astype(bool) if "valid_frame_mask" in feat else np.ones((feat["P_CBF"].shape[0],), dtype=bool)
            valid = valid if np.any(valid) else np.ones_like(valid)

            for meth, key in [("CBF", "P_CBF"), ("MUSIC", "P_MUSIC"), ("MVDR", "P_MVDR")]:
                sp = feat[key][valid, :]
                mean_sp = sp.mean(axis=0)
                pred = float(az_grid[int(np.argmax(mean_sp))])

                plt.figure(figsize=(7, 3.6))
                plt.plot(az_grid, mean_sp, lw=1.5)
                plt.axvline(az, color="g", ls="--", lw=1.2, label=f"gt {az:.0f}°")
                plt.axvline(pred, color="r", ls="-.", lw=1.2, label=f"pred {pred:.1f}°")
                plt.title(f"{meth} | rt60={rt:.1f}s | gt={az:.0f}°")
                plt.xlabel("Azimuth (deg)")
                plt.ylabel("Normalized Spectrum")
                plt.xlim([-180, 180])
                plt.legend()
                plt.tight_layout()
                fn = out / f"diag_{meth.lower()}_az{int(az)}_rt{rt:.1f}.png"
                plt.savefig(fn, dpi=140)
                plt.close()

                rows.append({"sample_id": sid, "method": meth, "rt60": rt, "gt_az_deg": az, "pred_az_deg": pred})

    pd.DataFrame(rows).to_csv(out / "diagnostic_predictions.csv", index=False)
    print(f"saved plots to: {out}")


if __name__ == "__main__":
    main()
