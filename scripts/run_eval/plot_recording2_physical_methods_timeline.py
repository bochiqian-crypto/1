import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mat4py import loadmat


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


def max_run(mask):
    run = 0
    best = 0
    for b in mask:
        if b:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return int(best)


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    seq_id = "locata_dev_task3_recording2_dicit"
    gt_csv = os.path.join(
        root, "results", "metrics", "diagnostics", "peak_truth_analysis", "true_false_peak_frame_stats.csv"
    )
    ts_list = []
    gt_list = []
    with open(gt_csv, "r", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            if row.get("sequence_id", "") != seq_id:
                continue
            ts_list.append(float(row["timestamp_s"]))
            gt_list.append(float(row["gt_az_deg"]))
    if not ts_list:
        raise RuntimeError("GT timeline not found in true_false_peak_frame_stats.csv")
    ts = np.asarray(ts_list, dtype=float)
    gt_deg = wrap180(np.asarray(gt_list, dtype=float))

    methods = [
        ("raw_srp_beta07_ab_base", "Base beta07", "#1a59d9"),
        ("raw_srp_beta07_subband_coh_viterbi_v1", "Subband+Viterbi", "#9933cc"),
        ("raw_srp_beta07_dpd_viterbi_v1", "DPD+Viterbi", "#e05a1a"),
        ("raw_srp_beta07_mcc_viterbi_v1", "MCC+Viterbi", "#28a745"),
        ("raw_srp_beta07_ssmusic_viterbi_v1", "SS-MUSIC+Viterbi", "#cc2222"),
    ]

    out_dir = os.path.join(root, "results", "metrics", "diagnostics", "timelines")
    os.makedirs(out_dir, exist_ok=True)

    series = []
    stats = []
    for tag, label, color in methods:
        pred_file = os.path.join(root, "results", "predictions", tag, f"{seq_id}_{tag}.mat")
        if not os.path.exists(pred_file):
            continue
        rm = loadmat(pred_file)
        result = rm["result"]
        pred_rad = np.asarray(result["pred"]["azimuth"], dtype=float).reshape(-1)
        pred_deg_all = wrap180(np.degrees(pred_rad))
        ts_pred = np.asarray(result["timestamps"], dtype=float).reshape(-1)
        n = min(len(pred_deg_all), len(ts_pred))
        pred_deg_all = pred_deg_all[:n]
        ts_pred = ts_pred[:n]
        # align by timestamp (nearest within 8ms)
        pred_deg = np.full_like(gt_deg, np.nan, dtype=float)
        for i, t in enumerate(ts):
            j = np.argmin(np.abs(ts_pred - t))
            if abs(ts_pred[j] - t) <= 0.008:
                pred_deg[i] = pred_deg_all[j]
        gt = gt_deg
        tt = ts
        valid = np.isfinite(pred_deg) & np.isfinite(gt)
        err = np.abs(wrap180(pred_deg - gt))
        rv = err[valid]
        if rv.size == 0:
            continue
        stats.append((
            tag, label,
            float(np.mean(rv)),
            float(np.sqrt(np.mean(rv ** 2))),
            float(np.percentile(rv, 50)),
            float(np.percentile(rv, 90)),
            float(np.percentile(rv, 95)),
            float(np.mean(rv > 30)),
            float(np.mean(rv > 60)),
            max_run(rv > 30),
        ))
        series.append((label, color, tt, pred_deg, err, valid))

    fig, axs = plt.subplots(2, 1, figsize=(15, 8), constrained_layout=True)
    axs[0].plot(ts, gt_deg, "k-", lw=1.3, label="GT")
    for label, color, tt, pred_deg, err, valid in series:
        axs[0].plot(tt[valid], pred_deg[valid], lw=0.9, color=color, label=label)
    axs[0].set_title("recording2_dicit: GT vs Prediction (Physical Methods)")
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("Azimuth (deg)")
    axs[0].grid(True)
    axs[0].legend(loc="best", fontsize=8)

    for label, color, tt, pred_deg, err, valid in series:
        axs[1].plot(tt[valid], err[valid], lw=0.9, color=color, label=label)
    axs[1].axhline(30, color="gray", ls="--", lw=1)
    axs[1].axhline(60, color="gray", ls="--", lw=1)
    axs[1].set_title("recording2_dicit: Frame-wise Absolute Error (Physical Methods)")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("|Azimuth Error| (deg)")
    axs[1].grid(True)
    out_png = os.path.join(out_dir, "recording2_physical_methods_timeline.png")
    fig.savefig(out_png, dpi=140)
    plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(15, 8), constrained_layout=True)
    win_gt = (ts >= 8.0) & (ts <= 13.0)
    axs[0].plot(ts[win_gt], gt_deg[win_gt], "k-", lw=1.3, label="GT")
    for label, color, tt, pred_deg, err, valid in series:
        win = (tt >= 8.0) & (tt <= 13.0) & valid
        axs[0].plot(tt[win], pred_deg[win], lw=1.0, color=color, label=label)
    axs[0].set_title("recording2_dicit Zoom 8-13s: GT vs Prediction (Physical Methods)")
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("Azimuth (deg)")
    axs[0].grid(True)
    axs[0].legend(loc="best", fontsize=8)

    for label, color, tt, pred_deg, err, valid in series:
        win = (tt >= 8.0) & (tt <= 13.0) & valid
        axs[1].plot(tt[win], err[win], lw=1.0, color=color, label=label)
    axs[1].axhline(30, color="gray", ls="--", lw=1)
    axs[1].axhline(60, color="gray", ls="--", lw=1)
    axs[1].set_title("recording2_dicit Zoom 8-13s: Absolute Error (Physical Methods)")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("|Azimuth Error| (deg)")
    axs[1].grid(True)
    out_zoom = os.path.join(out_dir, "recording2_physical_methods_timeline_zoom_8_13s.png")
    fig.savefig(out_zoom, dpi=140)
    plt.close(fig)

    out_csv = os.path.join(out_dir, "recording2_physical_methods_stats.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "tag", "label", "mae_deg", "rmse_deg", "p50_deg", "p90_deg", "p95_deg",
            "ratio_gt30", "ratio_gt60", "max_run_gt30_frames"
        ])
        for row in stats:
            w.writerow(row)

    print("Saved:", out_png)
    print("Saved:", out_zoom)
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
