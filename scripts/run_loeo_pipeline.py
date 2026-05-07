"""Run LOEO folds for NN frontend training and evaluation."""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np


def load_index(index_csv: Path) -> List[Dict[str, str]]:
    with index_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wrap_deg180(x: np.ndarray) -> np.ndarray:
    return (x + 180.0) % 360.0 - 180.0


def mae_deg(a: np.ndarray, b: np.ndarray) -> float:
    d = np.abs(wrap_deg180(a - b))
    return float(np.nanmean(d))


def evaluate_fold_npz(root: Path, fold_data_dir: Path, ckpt: Path) -> Dict[str, float]:
    src_frontend = root / "src" / "frontend"
    if str(src_frontend) not in sys.path:
        sys.path.insert(0, str(src_frontend))
    from nn_infer_wrapper import InferenceConfig, NNFrontendInferencer  # pylint: disable=import-error

    infer = NNFrontendInferencer(checkpoint=ckpt, cfg=InferenceConfig(device="cpu"))
    test_files = sorted((fold_data_dir / "test").glob("*.npz"))
    maes = []
    for npz in test_files:
        d = np.load(npz, allow_pickle=False)
        x = d["X"].astype(np.float32)
        gt = d["gt_az_deg"].astype(np.float32)
        _, pred, _ = infer.infer_sequence_with_meta(x)
        n = min(pred.shape[0], gt.shape[0])
        maes.append(mae_deg(pred[:n], gt[:n]))
    return {
        "test_mae_mean_deg": float(np.nanmean(maes)) if maes else float("nan"),
        "test_mae_std_deg": float(np.nanstd(maes)) if maes else float("nan"),
        "n_test_sequences": int(len(maes)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LOEO folds for NN frontend.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--index_csv", type=str, default="data/index/sequence_index.csv")
    parser.add_argument("--subset", type=str, default="dev")
    parser.add_argument("--array_filter", type=str, default="dicit")
    parser.add_argument("--loeo_pattern", type=str, default=r"recording\d+")
    parser.add_argument("--dataset_root", type=str, default="data/nn_dataset_loeo")
    parser.add_argument("--result_root", type=str, default="results/nn_frontend_loeo")
    parser.add_argument("--model_name", type=str, default="unet_convlstm", choices=["unet_convlstm", "unet_only"])
    parser.add_argument("--loss_mode", type=str, default="physics_prior", choices=["plain", "physics_prior"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--max_frames", type=int, default=0, help="Debug cap forwarded to prepare script.")
    parser.add_argument("--prepare_only", action="store_true", default=False)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    index_csv = (root / args.index_csv).resolve()
    rows = load_index(index_csv)
    rows = [r for r in rows if r["split"].lower() == args.subset.lower()]
    if args.array_filter:
        rows = [r for r in rows if args.array_filter.lower() in r["sequence_id"].lower()]
    if not rows:
        raise RuntimeError("No rows matched for LOEO.")

    keys = []
    for r in rows:
        m = re.search(args.loeo_pattern, r["sequence_id"], flags=re.IGNORECASE)
        if m:
            keys.append(m.group(0).lower())
    keys = sorted(set(keys))
    if not keys:
        raise RuntimeError("No LOEO keys extracted from sequence_id.")

    summary = []
    for key in keys:
        fold_name = f"fold_{key}"
        fold_data_rel = Path(args.dataset_root) / fold_name
        fold_result_rel = Path(args.result_root) / fold_name
        print(f"\n=== LOEO {fold_name} ===")
        prep_cmd = [
            sys.executable,
            str((root / "scripts" / "prepare_nn_data.py")),
            "--root",
            str(root),
            "--index_csv",
            str(Path(args.index_csv)),
            "--out_dir",
            str(Path(args.dataset_root)),
            "--subset",
            args.subset,
            "--array_filter",
            args.array_filter,
            "--split_mode",
            "loeo",
            "--loeo_pattern",
            args.loeo_pattern,
            "--loeo_holdout_key",
            key,
            "--fold_name",
            fold_name,
            "--clear_out",
        ]
        if args.max_frames > 0:
            prep_cmd.extend(["--max_frames", str(args.max_frames)])
        subprocess.run(prep_cmd, check=True)
        if args.prepare_only:
            continue

        train_cmd = [
            sys.executable,
            str((root / "scripts" / "train_nn_frontend.py")),
            "--root",
            str(root),
            "--data_dir",
            str(fold_data_rel),
            "--out_dir",
            str(fold_result_rel),
            "--epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--seq_len",
            str(args.seq_len),
            "--model_name",
            args.model_name,
            "--loss_mode",
            args.loss_mode,
        ]
        subprocess.run(train_cmd, check=True)
        ckpt = root / fold_result_rel / "checkpoints" / "best.pt"
        eval_stat = evaluate_fold_npz(root=root, fold_data_dir=(root / fold_data_rel), ckpt=ckpt)
        eval_stat.update({"fold": fold_name, "holdout_key": key})
        summary.append(eval_stat)
        print(f"[eval] {fold_name}: MAE={eval_stat['test_mae_mean_deg']:.3f} deg")

    if not args.prepare_only:
        out_csv = (root / args.result_root / "loeo_summary.csv").resolve()
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["fold", "holdout_key", "test_mae_mean_deg", "test_mae_std_deg", "n_test_sequences"],
            )
            w.writeheader()
            w.writerows(summary)
        print(f"\nLOEO summary saved: {out_csv}")


if __name__ == "__main__":
    main()
