"""Plot GT vs Raw vs NN tracking timelines for LOCATA task3 dicit recordings."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


def decode_matlab_char(ds: h5py.Dataset) -> str:
    arr = np.array(ds).astype(np.uint16).reshape(-1)
    return "".join(chr(int(c)) for c in arr if c != 0)


def wrap_deg180(x: np.ndarray) -> np.ndarray:
    return (x + 180.0) % 360.0 - 180.0


def ang_err_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(wrap_deg180(a - b))


def load_sequence_index(index_csv: Path) -> List[Dict[str, str]]:
    with index_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_gt_from_prepared(prepared_file: Path) -> Tuple[np.ndarray, np.ndarray]:
    with h5py.File(prepared_file, "r") as f:
        seq = f["seq"]
        t = np.array(seq["timestamps"]).reshape(-1).astype(np.float64)
        gt_az_rad = np.array(seq["gt"]["azimuth"]).reshape(-1).astype(np.float64)
    gt_az_deg = wrap_deg180(np.rad2deg(gt_az_rad))
    return t, gt_az_deg


def _to_obj_array(x):
    if isinstance(x, np.ndarray) and x.dtype == object:
        return x
    return np.asarray(x, dtype=object)


def extract_mat_pred(mat_file: Path) -> np.ndarray:
    m = loadmat(mat_file, squeeze_me=True, struct_as_record=False)
    result = m["result"]
    az = np.array(result.pred.azimuth).reshape(-1).astype(np.float64)
    if hasattr(result, "valid_mask") and result.valid_mask is not None:
        vm = np.array(result.valid_mask).reshape(-1)
        if vm.shape[0] == az.shape[0]:
            az = az.copy()
            az[~vm.astype(bool)] = np.nan
    az_deg = wrap_deg180(np.rad2deg(az))
    return az_deg


def plot_one_recording(
    seq_id: str,
    t: np.ndarray,
    gt_deg: np.ndarray,
    pf_raw_deg: np.ndarray,
    pf_nn_deg: np.ndarray,
    kf_raw_deg: np.ndarray,
    kf_nn_deg: np.ndarray,
    out_png: Path,
) -> Dict[str, float]:
    pf_raw_err = ang_err_deg(pf_raw_deg, gt_deg)
    pf_nn_err = ang_err_deg(pf_nn_deg, gt_deg)
    kf_raw_err = ang_err_deg(kf_raw_deg, gt_deg)
    kf_nn_err = ang_err_deg(kf_nn_deg, gt_deg)

    fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True)
    ax11, ax12, ax21, ax22 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # PF angle timeline
    ax11.plot(t, gt_deg, color="black", linewidth=1.8, label="GT")
    ax11.plot(t, pf_raw_deg, color="#d95f02", alpha=0.9, linewidth=1.2, label="Raw + PF")
    ax11.plot(t, pf_nn_deg, color="#1b9e77", alpha=0.9, linewidth=1.2, label="NN + PF")
    ax11.set_title(f"{seq_id} | PF Timeline")
    ax11.set_ylabel("Azimuth (deg)")
    ax11.grid(alpha=0.3)
    ax11.legend(loc="best")

    # PF absolute error
    ax12.plot(t, pf_raw_err, color="#d95f02", alpha=0.85, linewidth=1.0, label="|Err| Raw+PF")
    ax12.plot(t, pf_nn_err, color="#1b9e77", alpha=0.85, linewidth=1.0, label="|Err| NN+PF")
    ax12.set_title(f"{seq_id} | PF Absolute Error")
    ax12.set_ylabel("Abs Error (deg)")
    ax12.grid(alpha=0.3)
    ax12.legend(loc="best")

    # KF angle timeline
    ax21.plot(t, gt_deg, color="black", linewidth=1.8, label="GT")
    ax21.plot(t, kf_raw_deg, color="#7570b3", alpha=0.9, linewidth=1.2, label="Raw + KF")
    ax21.plot(t, kf_nn_deg, color="#66a61e", alpha=0.9, linewidth=1.2, label="NN + KF")
    ax21.set_title(f"{seq_id} | KF Timeline")
    ax21.set_xlabel("Time (s)")
    ax21.set_ylabel("Azimuth (deg)")
    ax21.grid(alpha=0.3)
    ax21.legend(loc="best")

    # KF absolute error
    ax22.plot(t, kf_raw_err, color="#7570b3", alpha=0.85, linewidth=1.0, label="|Err| Raw+KF")
    ax22.plot(t, kf_nn_err, color="#66a61e", alpha=0.85, linewidth=1.0, label="|Err| NN+KF")
    ax22.set_title(f"{seq_id} | KF Absolute Error")
    ax22.set_xlabel("Time (s)")
    ax22.set_ylabel("Abs Error (deg)")
    ax22.grid(alpha=0.3)
    ax22.legend(loc="best")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    return {
        "sequence_id": seq_id,
        "pf_mae_raw": float(np.nanmean(pf_raw_err)),
        "pf_mae_nn": float(np.nanmean(pf_nn_err)),
        "kf_mae_raw": float(np.nanmean(kf_raw_err)),
        "kf_mae_nn": float(np.nanmean(kf_nn_err)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot GT vs Raw vs NN tracking.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--index_csv", type=str, default="data/index/sequence_index.csv")
    parser.add_argument("--subset", type=str, default="dev")
    parser.add_argument("--array_filter", type=str, default="dicit")
    parser.add_argument("--pf_raw_tag", type=str, default="pf")
    parser.add_argument("--pf_nn_tag", type=str, default="pf_from_nn_srp_vad")
    parser.add_argument("--kf_raw_tag", type=str, default="kf")
    parser.add_argument("--kf_nn_tag", type=str, default="kf_from_nn_srp_vad")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results/figures/gt_vs_raw_nn_tracking",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    rows = load_sequence_index((root / args.index_csv).resolve())
    rows = [r for r in rows if r["split"].lower() == args.subset.lower()]
    if args.array_filter:
        rows = [r for r in rows if args.array_filter.lower() in r["sequence_id"].lower()]
    rows = sorted(rows, key=lambda r: r["sequence_id"])
    if not rows:
        raise RuntimeError("No matched sequences in index.")

    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for row in rows:
        seq_id = row["sequence_id"]
        prepared = Path(row["prepared_file"])
        t, gt_deg = load_gt_from_prepared(prepared)

        pf_raw_file = root / "results" / "predictions" / args.pf_raw_tag / f"{seq_id}_{args.pf_raw_tag}.mat"
        pf_nn_file = root / "results" / "predictions" / args.pf_nn_tag / f"{seq_id}_{args.pf_nn_tag}.mat"
        kf_raw_file = root / "results" / "predictions" / args.kf_raw_tag / f"{seq_id}_{args.kf_raw_tag}.mat"
        kf_nn_file = root / "results" / "predictions" / args.kf_nn_tag / f"{seq_id}_{args.kf_nn_tag}.mat"

        for f in (pf_raw_file, pf_nn_file, kf_raw_file, kf_nn_file):
            if not f.exists():
                raise FileNotFoundError(f"Missing prediction file: {f}")

        pf_raw_deg = extract_mat_pred(pf_raw_file)
        pf_nn_deg = extract_mat_pred(pf_nn_file)
        kf_raw_deg = extract_mat_pred(kf_raw_file)
        kf_nn_deg = extract_mat_pred(kf_nn_file)

        n = min(
            t.shape[0],
            gt_deg.shape[0],
            pf_raw_deg.shape[0],
            pf_nn_deg.shape[0],
            kf_raw_deg.shape[0],
            kf_nn_deg.shape[0],
        )
        t = t[:n]
        gt_deg = gt_deg[:n]
        pf_raw_deg = pf_raw_deg[:n]
        pf_nn_deg = pf_nn_deg[:n]
        kf_raw_deg = kf_raw_deg[:n]
        kf_nn_deg = kf_nn_deg[:n]

        out_png = out_dir / f"{seq_id}_gt_raw_nn_compare.png"
        summary = plot_one_recording(
            seq_id=seq_id,
            t=t,
            gt_deg=gt_deg,
            pf_raw_deg=pf_raw_deg,
            pf_nn_deg=pf_nn_deg,
            kf_raw_deg=kf_raw_deg,
            kf_nn_deg=kf_nn_deg,
            out_png=out_png,
        )
        summary_rows.append(summary)
        print(f"Saved figure: {out_png}")

    summary_csv = out_dir / "summary_mae.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["sequence_id", "pf_mae_raw", "pf_mae_nn", "kf_mae_raw", "kf_mae_nn"],
        )
        w.writeheader()
        w.writerows(summary_rows)
    print(f"Saved summary: {summary_csv}")


if __name__ == "__main__":
    main()
