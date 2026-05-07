from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def circ_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def est(spec: np.ndarray, az: np.ndarray) -> np.ndarray:
    return az[np.argmax(spec, axis=1)]


def smooth(z: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    x = np.zeros_like(z)
    x[0] = z[0]
    for i in range(1, len(z)):
        dz = ((z[i] - x[i - 1] + 180.0) % 360.0) - 180.0
        x[i] = ((x[i - 1] + alpha * dz + 180.0) % 360.0) - 180.0
    return x


def static_metrics(gt: np.ndarray, estv: np.ndarray) -> Dict[str, float]:
    e = circ_diff(estv, gt)
    return {
        "MAE": float(np.mean(e)),
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "Acc@5deg": float(np.mean((e <= 5.0).astype(np.float32))),
        "GrossErr@20deg": float(np.mean((e > 20.0).astype(np.float32))),
        "Latency": 0.0,
    }


def tracking_metrics(gt: np.ndarray, estv: np.ndarray) -> Dict[str, float]:
    e = circ_diff(estv, gt)
    d = np.diff(estv)
    d = ((d + 180.0) % 360.0) - 180.0
    jump = np.mean((np.abs(d) > 15.0).astype(np.float32)) if d.size else 0.0
    lost = (e > 20.0).astype(np.float32)

    reacq = []
    i = 0
    while i < len(e):
        if e[i] > 20.0:
            j = i
            while j < len(e) and e[j] > 10.0:
                j += 1
            reacq.append(j - i)
            i = j
        else:
            i += 1

    return {
        "MAE": float(np.mean(e)),
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "Jitter": float(np.std(d)) if d.size else 0.0,
        "JumpRate": float(jump),
        "TrackLoss": float(np.mean(lost)),
        "ReacqTime": float(np.mean(reacq)) if reacq else 0.0,
        "LostFrames": float(np.sum(lost)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="paper_rebuild_framework")
    ap.add_argument("--dataset_dir", type=str, default="data/sim_dataset_128_v2")
    ap.add_argument("--task", type=str, default="static", choices=["static", "tracking"])
    ap.add_argument("--out_csv", type=str, default="results/tables/sim128_v2_baselines.csv")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    ds = (root / args.dataset_dir).resolve()
    out_csv = (root / args.out_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # leak check from manifests
    manifests = {}
    for sp in ["train", "val", "test"]:
        p = ds / f"manifest_{sp}.csv"
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            manifests[sp] = rows

    overlap = {}
    for key in ["room_id", "rir_id", "source_signal_id", "noise_id"]:
        sets = {sp: set(r[key] for r in rows) for sp, rows in manifests.items()}
        overlap[key] = {
            "train_val": sorted(list(sets.get("train", set()) & sets.get("val", set()))),
            "train_test": sorted(list(sets.get("train", set()) & sets.get("test", set()))),
            "val_test": sorted(list(sets.get("val", set()) & sets.get("test", set()))),
        }

    rows_out = []
    for split in ["train", "val", "test"]:
        files = sorted((ds / "features").glob("sample_*.npz"))
        ids = set(r["sample_id"] for r in manifests.get(split, [])) if manifests else set()
        if ids:
            files = [f for f in files if f.stem in ids]

        gt_all = []
        b = {"Raw SRP-PHAT": [], "SRP + KF": [], "MUSIC": [], "MUSIC + KF": [], "MVDR": []}
        for fp in files:
            d = np.load(fp, allow_pickle=False)
            az = d["az_grid_deg"]
            gt = d["gt_az_deg"]
            p_srp = d["P_SRP"] if "P_SRP" in d else d["P_CBF"]
            p_music = d["P_MUSIC"]
            p_mvdr = d["P_MVDR"]

            z_srp = est(p_srp, az)
            z_music = est(p_music, az)
            z_mvdr = est(p_mvdr, az)

            gt_all.append(gt)
            b["Raw SRP-PHAT"].append(z_srp)
            b["SRP + KF"].append(smooth(z_srp))
            b["MUSIC"].append(z_music)
            b["MUSIC + KF"].append(smooth(z_music))
            b["MVDR"].append(z_mvdr)

        if not gt_all:
            continue
        gtc = np.concatenate(gt_all)
        for name, arrs in b.items():
            estc = np.concatenate(arrs)
            if args.task == "static":
                m = static_metrics(gtc, estc)
            else:
                m = tracking_metrics(gtc, estc)
            rows_out.append({"split": split, "method": name, **m})

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        fields = list(rows_out[0].keys()) if rows_out else ["split", "method"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)

    report = {"dataset": str(ds), "task": args.task, "overlap": overlap, "rows": len(rows_out), "csv": str(out_csv)}
    rp = out_csv.with_suffix(".json")
    with rp.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"done: {out_csv}")


if __name__ == "__main__":
    main()
