from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch


def wrap_deg180(x: np.ndarray | float) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return (a + 180.0) % 360.0 - 180.0


def err_deg(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.abs(wrap_deg180(pred - gt))


def mae(pred: np.ndarray, gt: np.ndarray) -> float:
    e = err_deg(pred, gt)
    e = e[np.isfinite(e)]
    return float(np.mean(e)) if e.size else float("nan")


def resolve_gt(npz: Dict[str, np.ndarray], l_bins: int) -> np.ndarray:
    if "gt_az_deg" in npz:
        return wrap_deg180(np.asarray(npz["gt_az_deg"], dtype=np.float64).reshape(-1))
    y = np.asarray(npz["Y"], dtype=np.float64)
    idx = np.argmax(y[:, 0, :], axis=1)
    if "az_grid_deg" in npz:
        g = np.asarray(npz["az_grid_deg"], dtype=np.float64).reshape(-1)
    else:
        g = np.linspace(-180.0, 180.0, l_bins, endpoint=False)
    return wrap_deg180(g[idx])


def transformed(pred: np.ndarray) -> Dict[str, np.ndarray]:
    p = wrap_deg180(pred)
    return {
        "id": p,
        "neg": wrap_deg180(-p),
        "plus180": wrap_deg180(p + 180.0),
        "neg_plus180": wrap_deg180(-p + 180.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--data_dir", type=str, default="data/nn_dataset_pyroom_calibrated_round1/test")
    parser.add_argument("--checkpoint", type=str, default="results/nn_frontend_e03/checkpoints/best.pt")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    data_dir = (root / args.data_dir).resolve()
    ckpt = (root / args.checkpoint).resolve()

    import sys

    src_frontend = root / "src" / "frontend"
    if str(src_frontend) not in sys.path:
        sys.path.insert(0, str(src_frontend))
    from nn_infer_wrapper import InferenceConfig, NNFrontendInferencer

    cfg = InferenceConfig(device=("cuda" if torch.cuda.is_available() else "cpu"), decode_mode="soft_local")
    infer = NNFrontendInferencer(checkpoint=ckpt, cfg=cfg)

    files = sorted(data_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(data_dir)

    print("Per-file MAE under coordinate transforms:")
    all_rows: list[Tuple[str, str, float, float]] = []

    for f in files:
        d = np.load(f, allow_pickle=False)
        x = np.asarray(d["X"], dtype=np.float32)
        l_bins = x.shape[2]
        gt = resolve_gt(d, l_bins)
        if "az_grid_deg" in d:
            grid = np.asarray(d["az_grid_deg"], dtype=np.float64).reshape(-1)
        else:
            grid = np.linspace(-180.0, 180.0, l_bins, endpoint=False)

        raw = wrap_deg180(grid[np.argmax(x[:, 0, :], axis=1)])
        _, nn, _ = infer.infer_sequence_with_meta(x)
        nn = wrap_deg180(np.asarray(nn, dtype=np.float64))

        for name, pred in [("raw", raw), ("nn", nn)]:
            best_name = None
            best_val = 1e9
            base_val = None
            for tname, p2 in transformed(pred).items():
                m = mae(p2, gt)
                if tname == "id":
                    base_val = m
                if m < best_val:
                    best_val = m
                    best_name = tname
            all_rows.append((f.name, name, float(base_val), float(best_val)))
            print(f"{f.name:22s} {name:3s} base={base_val:7.3f} best={best_val:7.3f} best_tf={best_name}")

    # aggregated
    for name in ("raw", "nn"):
        base = [r[2] for r in all_rows if r[1] == name]
        best = [r[3] for r in all_rows if r[1] == name]
        print(f"\n{name} agg base_mean={np.mean(base):.3f} besttf_mean={np.mean(best):.3f} gain={np.mean(base)-np.mean(best):.3f}")


if __name__ == "__main__":
    main()

