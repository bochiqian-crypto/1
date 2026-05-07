"""Cross-room generalization test on pyroom NPZ split.

Compares:
1) Raw spectrum decoding (argmax)
2) NN-cleaned spectrum decoding (same decode config as nn_infer_wrapper)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def wrap_deg180(x: np.ndarray | float) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return (a + 180.0) % 360.0 - 180.0


def abs_circ_err_deg(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.abs(wrap_deg180(pred - gt))


def resolve_gt_deg(npz: Dict[str, np.ndarray], l_bins: int) -> np.ndarray:
    if "gt_az_deg" in npz:
        return wrap_deg180(np.asarray(npz["gt_az_deg"], dtype=np.float64).reshape(-1))
    if "Y" in npz:
        y = np.asarray(npz["Y"], dtype=np.float64)  # [T,1,L]
        if y.ndim == 3 and y.shape[2] == l_bins:
            idx = np.argmax(y[:, 0, :], axis=1)
            if "az_grid_deg" in npz:
                grid = np.asarray(npz["az_grid_deg"], dtype=np.float64).reshape(-1)
            else:
                grid = np.linspace(-180.0, 180.0, l_bins, endpoint=False, dtype=np.float64)
            return wrap_deg180(grid[idx])
    raise KeyError("Cannot find ground truth angle in npz (need gt_az_deg or Y).")


def summary_stats(err: np.ndarray) -> Dict[str, float]:
    e = np.asarray(err, dtype=np.float64).reshape(-1)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "p50": float("nan"), "p90": float("nan"), "p95": float("nan"), "n": 0}
    return {
        "mae": float(np.mean(e)),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "p50": float(np.percentile(e, 50)),
        "p90": float(np.percentile(e, 90)),
        "p95": float(np.percentile(e, 95)),
        "n": int(e.size),
    }


def make_plots(out_dir: Path, raw_err: np.ndarray, nn_err: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    # CDF
    plt.figure(figsize=(7.2, 4.8), dpi=140)
    for data, label, color in [
        (raw_err, "Raw", "#7a7a7a"),
        (nn_err, "NN-clean", "#1f77b4"),
    ]:
        x = np.sort(data[np.isfinite(data)])
        y = np.arange(1, len(x) + 1) / max(1, len(x))
        plt.plot(x, y, lw=2, label=label, color=color)
    x95 = np.nanpercentile(np.concatenate([raw_err, nn_err]), 99)
    plt.xlim(0, max(1.0, x95))
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.25)
    plt.xlabel("Absolute Azimuth Error (deg)")
    plt.ylabel("CDF")
    plt.title("Pyroom Generalization: Raw vs NN-clean")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "pyroom_generalization_cdf.png")
    plt.close()

    # Box plot
    plt.figure(figsize=(5.6, 4.8), dpi=140)
    plt.boxplot([raw_err[np.isfinite(raw_err)], nn_err[np.isfinite(nn_err)]], labels=["Raw", "NN-clean"], showfliers=False)
    plt.ylabel("Absolute Azimuth Error (deg)")
    plt.title("Pyroom Generalization Error Distribution")
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "pyroom_generalization_box.png")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NN generalization on pyroom test split.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--data_dir", type=str, default="data/nn_dataset_pyroom_calibrated_round1/test")
    parser.add_argument("--checkpoint", type=str, default="results/nn_frontend_e03/checkpoints/best.pt")
    parser.add_argument("--out_dir", type=str, default="results/generalization/pyroom_nn_e03")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--decode_mode", type=str, default="soft_local")
    parser.add_argument("--use_gate", action="store_true", default=False)
    parser.add_argument("--decode_temperature", type=float, default=0.15)
    parser.add_argument("--decode_local_window_bins", type=int, default=11)
    parser.add_argument("--jump_threshold_deg", type=float, default=35.0)
    parser.add_argument("--conf_peak_low", type=float, default=0.35)
    parser.add_argument("--conf_margin_low", type=float, default=0.03)
    parser.add_argument(
        "--az_sign",
        type=float,
        default=-1.0,
        help="Global azimuth sign mapping for pyroom eval. Use -1 based on calibrated finding.",
    )
    parser.add_argument(
        "--az_bias_deg",
        type=float,
        default=0.0,
        help="Global azimuth bias (deg) after sign mapping.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    data_dir = (root / args.data_dir).resolve()
    ckpt = (root / args.checkpoint).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_files = sorted(data_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No npz files found in {data_dir}")

    import sys
    import torch

    src_frontend = root / "src" / "frontend"
    if str(src_frontend) not in sys.path:
        sys.path.insert(0, str(src_frontend))
    from nn_infer_wrapper import InferenceConfig, NNFrontendInferencer

    cfg = InferenceConfig(
        device=args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"),
        decode_mode=args.decode_mode,
        use_gate=bool(args.use_gate),
        decode_temperature=args.decode_temperature,
        decode_local_window_bins=args.decode_local_window_bins,
        jump_threshold_deg=args.jump_threshold_deg,
        conf_peak_low=args.conf_peak_low,
        conf_margin_low=args.conf_margin_low,
    )
    inferencer = NNFrontendInferencer(checkpoint=ckpt, cfg=cfg)

    detail_rows: List[List[object]] = []
    all_raw_err: List[np.ndarray] = []
    all_nn_err: List[np.ndarray] = []

    for f in npz_files:
        d = np.load(f, allow_pickle=False)
        x = np.asarray(d["X"], dtype=np.float32)  # [T,1,L]
        if x.ndim != 3:
            raise ValueError(f"{f}: X must be [T,1,L], got {x.shape}")
        l_bins = x.shape[2]
        if "az_grid_deg" in d:
            az_grid = np.asarray(d["az_grid_deg"], dtype=np.float64).reshape(-1)
        else:
            az_grid = np.linspace(-180.0, 180.0, l_bins, endpoint=False, dtype=np.float64)

        gt_deg = resolve_gt_deg(d, l_bins)
        n = min(x.shape[0], gt_deg.shape[0])
        x = x[:n]
        gt_deg = gt_deg[:n]

        raw_idx = np.argmax(x[:, 0, :], axis=1)
        raw_deg = wrap_deg180(args.az_sign * az_grid[raw_idx] + args.az_bias_deg)

        _, nn_deg, _ = inferencer.infer_sequence_with_meta(x)
        nn_deg = np.asarray(nn_deg, dtype=np.float64).reshape(-1)
        nn_deg = wrap_deg180(args.az_sign * nn_deg + args.az_bias_deg)
        nn_deg = nn_deg[:n]

        raw_err = abs_circ_err_deg(raw_deg, gt_deg)
        nn_err = abs_circ_err_deg(nn_deg, gt_deg)
        all_raw_err.append(raw_err)
        all_nn_err.append(nn_err)

        rs = summary_stats(raw_err)
        ns = summary_stats(nn_err)
        detail_rows.append(
            [
                f.name,
                rs["mae"],
                rs["rmse"],
                ns["mae"],
                ns["rmse"],
                rs["p90"],
                ns["p90"],
                rs["n"],
            ]
        )
        print(f"[{f.name}] raw_mae={rs['mae']:.3f} | nn_mae={ns['mae']:.3f} | delta={ns['mae']-rs['mae']:+.3f}")

    raw_all = np.concatenate(all_raw_err, axis=0)
    nn_all = np.concatenate(all_nn_err, axis=0)
    raw_s = summary_stats(raw_all)
    nn_s = summary_stats(nn_all)

    detail_csv = out_dir / "pyroom_generalization_detail.csv"
    with detail_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "raw_mae", "raw_rmse", "nn_mae", "nn_rmse", "raw_p90", "nn_p90", "n"])
        w.writerows(detail_rows)

    summary_csv = out_dir / "pyroom_generalization_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "mae", "rmse", "p50", "p90", "p95", "n", "az_sign", "az_bias_deg"])
        w.writerow(["raw", raw_s["mae"], raw_s["rmse"], raw_s["p50"], raw_s["p90"], raw_s["p95"], raw_s["n"], args.az_sign, args.az_bias_deg])
        w.writerow(["nn_clean", nn_s["mae"], nn_s["rmse"], nn_s["p50"], nn_s["p90"], nn_s["p95"], nn_s["n"], args.az_sign, args.az_bias_deg])

    make_plots(out_dir, raw_all, nn_all)

    print("\n=== Pyroom generalization summary ===")
    print(f"Mapping : az_sign={args.az_sign}, az_bias_deg={args.az_bias_deg}")
    print(f"Raw     : MAE={raw_s['mae']:.3f}, RMSE={raw_s['rmse']:.3f}, P90={raw_s['p90']:.3f}")
    print(f"NN-clean: MAE={nn_s['mae']:.3f}, RMSE={nn_s['rmse']:.3f}, P90={nn_s['p90']:.3f}")
    print(f"Delta(MAE nn-raw) = {nn_s['mae'] - raw_s['mae']:+.3f} deg")
    print(f"Saved: {summary_csv}")
    print(f"Saved: {detail_csv}")
    print(f"Saved: {out_dir / 'pyroom_generalization_cdf.png'}")


if __name__ == "__main__":
    main()
