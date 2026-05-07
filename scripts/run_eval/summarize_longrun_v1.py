from __future__ import annotations

import csv
from pathlib import Path


def mean_metrics(csv_path: Path) -> tuple[float, float, int]:
    maes = []
    rmses = []
    with csv_path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            maes.append(float(row["mae_deg"]))
            rmses.append(float(row["rmse_deg"]))
    return sum(maes) / len(maes), sum(rmses) / len(rmses), len(maes)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    mroot = root / "results" / "metrics"
    tags = [
        "kf_rerun_e03_hybrid_v1_cand",
        "kf_generalize_longrun_v1_cand",
        "pf_generalize_longrun_v1_cand",
        "adaptive_generalize_longrun_v1_cand",
        "kf_generalize_longrun_v1_unetonly_cand",
        "pf_generalize_longrun_v1_unetonly_cand",
        "adaptive_generalize_longrun_v1_unetonly_cand",
    ]
    rows = []
    for tag in tags:
        f = mroot / tag / f"{tag}_metrics.csv"
        if not f.exists():
            continue
        mae, rmse, n = mean_metrics(f)
        rows.append((tag, mae, rmse, n))
    rows.sort(key=lambda x: x[1])
    print("Longrun-v1 summary (sorted by MAE)")
    for tag, mae, rmse, n in rows:
        print(f"{tag:45s} MAE={mae:8.4f} RMSE={rmse:8.4f} n_seq={n}")


if __name__ == "__main__":
    main()
