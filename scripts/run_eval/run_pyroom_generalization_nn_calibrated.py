from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch


def wrap_deg180(x: np.ndarray | float) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return (a + 180.0) % 360.0 - 180.0


def abs_err_deg(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.abs(wrap_deg180(pred - gt))


def summary(err: np.ndarray) -> Dict[str, float]:
    e = np.asarray(err, dtype=np.float64).reshape(-1)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "p50": float("nan"), "p90": float("nan"), "p95": float("nan"), "n": 0}
    return {
        "mae": float(np.mean(e)),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "p50": float(np.percentile(e, 50)),
        "p90": float(np.percentile(e, 90)),
        "p95": float(np.percentile(e, 95)),
        "n": int(e.size),
    }


def resolve_gt(npz: Dict[str, np.ndarray], l_bins: int) -> np.ndarray:
    if "gt_az_deg" in npz:
        return wrap_deg180(np.asarray(npz["gt_az_deg"], dtype=np.float64).reshape(-1))
    y = np.asarray(npz["Y"], dtype=np.float64)
    idx = np.argmax(y[:, 0, :], axis=1)
    if "az_grid_deg" in npz:
        grid = np.asarray(npz["az_grid_deg"], dtype=np.float64).reshape(-1)
    else:
        grid = np.linspace(-180.0, 180.0, l_bins, endpoint=False)
    return wrap_deg180(grid[idx])


def transforms() -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    return {
        "id": lambda p: wrap_deg180(p),
        "neg": lambda p: wrap_deg180(-p),
        "plus180": lambda p: wrap_deg180(p + 180.0),
        "neg_plus180": lambda p: wrap_deg180(-p + 180.0),
    }


def pick_global_transform(preds: List[np.ndarray], gts: List[np.ndarray]) -> str:
    tf = transforms()
    best_name = "id"
    best_mae = 1e18
    for name, fn in tf.items():
        e_all = []
        for p, g in zip(preds, gts):
            e_all.append(abs_err_deg(fn(p), g))
        m = float(np.mean(np.concatenate(e_all)))
        if m < best_mae:
            best_mae = m
            best_name = name
    return best_name


def make_plots(out_dir: Path, groups: List[Tuple[str, np.ndarray]]) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    # CDF
    plt.figure(figsize=(8.2, 5.1), dpi=140)
    colors = ["#7a7a7a", "#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756"]
    for i, (name, e) in enumerate(groups):
        x = np.sort(e[np.isfinite(e)])
        y = np.arange(1, len(x) + 1) / max(1, len(x))
        plt.plot(x, y, lw=2, label=name, color=colors[i % len(colors)])
    x95 = np.nanpercentile(np.concatenate([g[1] for g in groups]), 99)
    plt.xlim(0, max(1.0, x95))
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.25)
    plt.xlabel("Absolute Azimuth Error (deg)")
    plt.ylabel("CDF")
    plt.title("Pyroom Generalization With Coordinate Calibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "pyroom_generalization_calibrated_cdf.png")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--data_dir", type=str, default="data/nn_dataset_pyroom_calibrated_round1/test")
    parser.add_argument("--checkpoint", type=str, default="results/nn_frontend_e03/checkpoints/best.pt")
    parser.add_argument("--out_dir", type=str, default="results/generalization/pyroom_nn_e03_calibrated")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    data_dir = (root / args.data_dir).resolve()
    ckpt = (root / args.checkpoint).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(data_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(data_dir)

    import sys

    src_frontend = root / "src" / "frontend"
    if str(src_frontend) not in sys.path:
        sys.path.insert(0, str(src_frontend))
    from nn_infer_wrapper import InferenceConfig, NNFrontendInferencer

    cfg = InferenceConfig(device=(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")))
    infer = NNFrontendInferencer(checkpoint=ckpt, cfg=cfg)

    raw_preds, nn_preds, gts = [], [], []
    detail_rows: List[List[object]] = []

    for f in files:
        d = np.load(f, allow_pickle=False)
        x = np.asarray(d["X"], dtype=np.float32)  # [T,1,L]
        l_bins = x.shape[2]
        gt = resolve_gt(d, l_bins)
        if "az_grid_deg" in d:
            grid = np.asarray(d["az_grid_deg"], dtype=np.float64).reshape(-1)
        else:
            grid = np.linspace(-180.0, 180.0, l_bins, endpoint=False)
        raw = wrap_deg180(grid[np.argmax(x[:, 0, :], axis=1)])
        _, nn, _ = infer.infer_sequence_with_meta(x)
        nn = wrap_deg180(np.asarray(nn, dtype=np.float64))

        n = min(raw.size, nn.size, gt.size)
        raw_preds.append(raw[:n])
        nn_preds.append(nn[:n])
        gts.append(gt[:n])

    # global mapping
    raw_tf = pick_global_transform(raw_preds, gts)
    nn_tf = pick_global_transform(nn_preds, gts)
    tf = transforms()
    raw_fn = tf[raw_tf]
    nn_fn = tf[nn_tf]

    raw_err_before, nn_err_before = [], []
    raw_err_global, nn_err_global = [], []
    raw_err_filebest, nn_err_filebest = [], []

    for f, raw, nn, gt in zip(files, raw_preds, nn_preds, gts):
        re0 = abs_err_deg(raw, gt)
        ne0 = abs_err_deg(nn, gt)
        reg = abs_err_deg(raw_fn(raw), gt)
        neg = abs_err_deg(nn_fn(nn), gt)

        # per-file best mapping (diagnostic upper bound)
        best_r = min((abs_err_deg(fn(raw), gt) for fn in tf.values()), key=lambda e: np.mean(e))
        best_n = min((abs_err_deg(fn(nn), gt) for fn in tf.values()), key=lambda e: np.mean(e))

        raw_err_before.append(re0)
        nn_err_before.append(ne0)
        raw_err_global.append(reg)
        nn_err_global.append(neg)
        raw_err_filebest.append(best_r)
        nn_err_filebest.append(best_n)

        detail_rows.append(
            [
                f.name,
                float(np.mean(re0)),
                float(np.mean(reg)),
                float(np.mean(best_r)),
                float(np.mean(ne0)),
                float(np.mean(neg)),
                float(np.mean(best_n)),
            ]
        )

    raw_before = np.concatenate(raw_err_before)
    nn_before = np.concatenate(nn_err_before)
    raw_global = np.concatenate(raw_err_global)
    nn_global = np.concatenate(nn_err_global)
    raw_best = np.concatenate(raw_err_filebest)
    nn_best = np.concatenate(nn_err_filebest)

    rows = [
        ("raw_before", raw_before),
        (f"raw_global_{raw_tf}", raw_global),
        ("raw_filebest_oracle", raw_best),
        ("nn_before", nn_before),
        (f"nn_global_{nn_tf}", nn_global),
        ("nn_filebest_oracle", nn_best),
    ]

    sum_csv = out_dir / "pyroom_generalization_calibrated_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "mae", "rmse", "p50", "p90", "p95", "n"])
        for name, e in rows:
            s = summary(e)
            w.writerow([name, s["mae"], s["rmse"], s["p50"], s["p90"], s["p95"], s["n"]])

    det_csv = out_dir / "pyroom_generalization_calibrated_detail.csv"
    with det_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "raw_before", "raw_global", "raw_filebest", "nn_before", "nn_global", "nn_filebest"])
        w.writerows(detail_rows)

    make_plots(
        out_dir,
        [
            ("Raw(before)", raw_before),
            (f"Raw(global:{raw_tf})", raw_global),
            ("NN(before)", nn_before),
            (f"NN(global:{nn_tf})", nn_global),
        ],
    )

    print("Global transforms:")
    print(f"  raw -> {raw_tf}")
    print(f"  nn  -> {nn_tf}")
    print(f"Saved: {sum_csv}")
    print(f"Saved: {det_csv}")
    print(f"Saved: {out_dir / 'pyroom_generalization_calibrated_cdf.png'}")


if __name__ == "__main__":
    main()

