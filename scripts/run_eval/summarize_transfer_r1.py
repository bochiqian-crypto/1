from __future__ import annotations

import csv
from pathlib import Path


def read_mean_metrics(csv_path: Path) -> tuple[float, float, int]:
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
    out_dir = root / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    tags = [
        "kf_rerun_e03_hybrid_v1_cand",
        "kf_transfer_r1_convlstm_cand",
        "pf_transfer_r1_convlstm_cand",
        "adaptive_transfer_r1_convlstm_cand",
        "kf_transfer_r1_unetonly_cand",
        "pf_transfer_r1_unetonly_cand",
        "adaptive_transfer_r1_unetonly_cand",
        "kf_transfer_r1_convlstm_mix_cand",
        "pf_transfer_r1_convlstm_mix_cand",
        "adaptive_transfer_r1_convlstm_mix_cand",
        "kf_transfer_r1_unetonly_mix_cand",
        "pf_transfer_r1_unetonly_mix_cand",
        "adaptive_transfer_r1_unetonly_mix_cand",
    ]

    rows: list[tuple[str, float, float, int]] = []
    for tag in tags:
        f = mroot / tag / f"{tag}_metrics.csv"
        if not f.exists():
            continue
        mae, rmse, n = read_mean_metrics(f)
        rows.append((tag, mae, rmse, n))

    rows.sort(key=lambda x: x[1])
    print("Transfer-R1 summary (sorted by MAE)")
    for tag, mae, rmse, n in rows:
        print(f"{tag:40s} MAE={mae:8.4f} RMSE={rmse:8.4f} n_seq={n}")

    out_csv = out_dir / "transfer_r1_summary.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "mae_deg_mean", "rmse_deg_mean", "n_seq"])
        w.writerows(rows)
    print(f"saved: {out_csv}")


if __name__ == "__main__":
    main()
