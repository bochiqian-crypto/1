from __future__ import annotations

from pathlib import Path
import numpy as np
import torch


def wrap_deg180(x):
    a = np.asarray(x, dtype=np.float64)
    return (a + 180.0) % 360.0 - 180.0


def abs_circ_err_deg(pred, gt):
    return np.abs(wrap_deg180(pred - gt))


def resolve_gt_deg(npz, l_bins):
    if "gt_az_deg" in npz:
        return wrap_deg180(np.asarray(npz["gt_az_deg"], dtype=np.float64).reshape(-1))
    y = np.asarray(npz["Y"], dtype=np.float64)
    idx = np.argmax(y[:, 0, :], axis=1)
    if "az_grid_deg" in npz:
        grid = np.asarray(npz["az_grid_deg"], dtype=np.float64).reshape(-1)
    else:
        grid = np.linspace(-180.0, 180.0, l_bins, endpoint=False)
    return wrap_deg180(grid[idx])


def eval_fold(root: Path, holdout: str):
    data_dir = root / "data" / "nn_dataset_loeo" / f"loeo_{holdout}" / "test"
    ckpt = root / "results" / f"nn_frontend_loeo_{holdout}" / "checkpoints" / "best.pt"
    files = sorted(data_dir.glob("*.npz"))
    if not files or not ckpt.exists():
        return None

    import sys
    src_frontend = root / "src" / "frontend"
    if str(src_frontend) not in sys.path:
        sys.path.insert(0, str(src_frontend))
    from nn_infer_wrapper import InferenceConfig, NNFrontendInferencer

    cfg = InferenceConfig(device=("cuda" if torch.cuda.is_available() else "cpu"))
    infer = NNFrontendInferencer(checkpoint=ckpt, cfg=cfg)

    raw_all = []
    nn_all = []
    for f in files:
        d = np.load(f, allow_pickle=False)
        x = np.asarray(d["X"], dtype=np.float32)  # [T,1,L]
        L = x.shape[2]
        if "az_grid_deg" in d:
            grid = np.asarray(d["az_grid_deg"], dtype=np.float64).reshape(-1)
        else:
            grid = np.linspace(-180.0, 180.0, L, endpoint=False)
        gt = resolve_gt_deg(d, L)
        n = min(x.shape[0], gt.shape[0])
        x = x[:n]
        gt = gt[:n]
        raw = wrap_deg180(grid[np.argmax(x[:, 0, :], axis=1)])
        _, nn_deg, _ = infer.infer_sequence_with_meta(x)
        nn_deg = wrap_deg180(np.asarray(nn_deg, dtype=np.float64).reshape(-1)[:n])
        raw_all.append(abs_circ_err_deg(raw, gt))
        nn_all.append(abs_circ_err_deg(nn_deg, gt))

    raw_e = np.concatenate(raw_all)
    nn_e = np.concatenate(nn_all)
    return {
        "holdout": holdout,
        "raw_mae": float(np.mean(raw_e)),
        "nn_mae": float(np.mean(nn_e)),
        "delta": float(np.mean(nn_e) - np.mean(raw_e)),
        "n": int(raw_e.size),
    }


def main():
    root = Path(".").resolve()
    holds = ["recording1", "recording2", "recording3"]
    rows = []
    for h in holds:
        r = eval_fold(root, h)
        if r is None:
            print(f"[{h}] missing fold outputs")
            continue
        rows.append(r)
        print(f"[{h}] raw_mae={r['raw_mae']:.3f}, nn_mae={r['nn_mae']:.3f}, delta={r['delta']:+.3f}, n={r['n']}")
    if rows:
        raw_m = np.mean([r["raw_mae"] for r in rows])
        nn_m = np.mean([r["nn_mae"] for r in rows])
        print(f"\nPARTIAL-LOEO mean over {len(rows)} folds: raw={raw_m:.3f}, nn={nn_m:.3f}, delta={nn_m-raw_m:+.3f}")


if __name__ == "__main__":
    main()

