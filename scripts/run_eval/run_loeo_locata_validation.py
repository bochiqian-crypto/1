from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


def wrap_deg180(x: np.ndarray | float) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return (a + 180.0) % 360.0 - 180.0


def abs_circ_err_deg(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.abs(wrap_deg180(pred - gt))


def resolve_gt_deg(npz: Dict[str, np.ndarray], l_bins: int) -> np.ndarray:
    if "gt_az_deg" in npz:
        return wrap_deg180(np.asarray(npz["gt_az_deg"], dtype=np.float64).reshape(-1))
    if "Y" in npz:
        y = np.asarray(npz["Y"], dtype=np.float64)
        idx = np.argmax(y[:, 0, :], axis=1)
        if "az_grid_deg" in npz:
            grid = np.asarray(npz["az_grid_deg"], dtype=np.float64).reshape(-1)
        else:
            grid = np.linspace(-180.0, 180.0, l_bins, endpoint=False)
        return wrap_deg180(grid[idx])
    raise KeyError("Missing gt_az_deg or Y in npz.")


def evaluate_on_test_split(root: Path, data_dir: Path, ckpt: Path) -> Dict[str, float]:
    import sys

    src_frontend = root / "src" / "frontend"
    if str(src_frontend) not in sys.path:
        sys.path.insert(0, str(src_frontend))
    from nn_infer_wrapper import InferenceConfig, NNFrontendInferencer

    cfg = InferenceConfig(device=("cuda" if torch.cuda.is_available() else "cpu"))
    infer = NNFrontendInferencer(checkpoint=ckpt, cfg=cfg)

    files = sorted((data_dir / "test").glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No test npz under {data_dir / 'test'}")

    raw_err_all = []
    nn_err_all = []
    for f in files:
        d = np.load(f, allow_pickle=False)
        x = np.asarray(d["X"], dtype=np.float32)  # [T,1,L]
        l_bins = x.shape[2]
        if "az_grid_deg" in d:
            grid = np.asarray(d["az_grid_deg"], dtype=np.float64).reshape(-1)
        else:
            grid = np.linspace(-180.0, 180.0, l_bins, endpoint=False)
        gt = resolve_gt_deg(d, l_bins)

        n = min(x.shape[0], gt.shape[0])
        x = x[:n]
        gt = gt[:n]
        raw = wrap_deg180(grid[np.argmax(x[:, 0, :], axis=1)])

        _, nn_deg, _ = infer.infer_sequence_with_meta(x)
        nn_deg = wrap_deg180(np.asarray(nn_deg, dtype=np.float64).reshape(-1)[:n])

        raw_err_all.append(abs_circ_err_deg(raw, gt))
        nn_err_all.append(abs_circ_err_deg(nn_deg, gt))

    raw_e = np.concatenate(raw_err_all)
    nn_e = np.concatenate(nn_err_all)
    return {
        "raw_mae": float(np.mean(raw_e)),
        "nn_mae": float(np.mean(nn_e)),
        "raw_rmse": float(np.sqrt(np.mean(raw_e**2))),
        "nn_rmse": float(np.sqrt(np.mean(nn_e**2))),
        "n": int(raw_e.size),
    }


def run_cmd(cmd: List[str], cwd: Path) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="LOEO validation on LOCATA recordings.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out_dir", type=str, default="results/generalization/loeo_locata_nn")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    holdouts = ["recording1", "recording2", "recording3"]
    rows = []
    print(f"[INFO] Requested device: {args.device}")
    print(f"[INFO] torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[INFO] CUDA device: {torch.cuda.get_device_name(0)}")

    for hold in holdouts:
        fold_name = f"loeo_{hold}"
        data_base = root / "data" / "nn_dataset_loeo"
        data_fold = data_base / fold_name
        train_out = root / "results" / f"nn_frontend_{fold_name}"
        ckpt = train_out / "checkpoints" / "best.pt"

        # 1) prepare LOEO dataset
        run_cmd(
            [
                "python",
                "scripts/prepare_nn_data.py",
                "--root",
                ".",
                "--out_dir",
                "data/nn_dataset_loeo",
                "--split_mode",
                "loeo",
                "--loeo_pattern",
                r"recording\d+",
                "--loeo_holdout_key",
                hold,
                "--fold_name",
                fold_name,
                "--clear_out",
            ],
            root,
        )

        # 2) train on this fold
        run_cmd(
            [
                "python",
                "scripts/train_nn_frontend.py",
                "--root",
                ".",
                "--data_dir",
                f"data/nn_dataset_loeo/{fold_name}",
                "--out_dir",
                f"results/nn_frontend_{fold_name}",
                "--epochs",
                str(args.epochs),
                "--patience",
                str(args.patience),
                "--batch_size",
                str(args.batch_size),
                "--seq_len",
                str(args.seq_len),
                "--lr",
                str(args.lr),
                "--model_name",
                "unet_convlstm",
                "--loss_mode",
                "plain",
                "--output_mode",
                "residual",
                "--device",
                args.device,
            ],
            root,
        )

        # 3) evaluate raw vs nn on holdout test
        met = evaluate_on_test_split(root, data_fold, ckpt)
        met["holdout"] = hold
        met["delta_mae_nn_minus_raw"] = met["nn_mae"] - met["raw_mae"]
        rows.append(met)
        print(
            f"[{hold}] raw_mae={met['raw_mae']:.3f}, nn_mae={met['nn_mae']:.3f}, "
            f"delta={met['delta_mae_nn_minus_raw']:+.3f}"
        )

    # Save summary
    summary_csv = out_dir / "loeo_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["holdout", "raw_mae", "nn_mae", "delta_mae_nn_minus_raw", "raw_rmse", "nn_rmse", "n"])
        for r in rows:
            w.writerow(
                [
                    r["holdout"],
                    r["raw_mae"],
                    r["nn_mae"],
                    r["delta_mae_nn_minus_raw"],
                    r["raw_rmse"],
                    r["nn_rmse"],
                    r["n"],
                ]
            )

    raw_mean = float(np.mean([r["raw_mae"] for r in rows]))
    nn_mean = float(np.mean([r["nn_mae"] for r in rows]))
    print("\n=== LOEO overall ===")
    print(f"Raw mean MAE: {raw_mean:.3f}")
    print(f"NN  mean MAE: {nn_mean:.3f}")
    print(f"Delta (NN-Raw): {nn_mean - raw_mean:+.3f}")
    print(f"Saved summary: {summary_csv}")


if __name__ == "__main__":
    main()
