from __future__ import annotations

import csv
from pathlib import Path


def read_metrics(csv_path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            out[str(row["sequence_id"])] = float(row["mae_deg"])
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    mroot = root / "results" / "metrics"
    out_dir = root / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_tag = "kf_rerun_e03_hybrid_v1_cand"
    baseline = read_metrics(mroot / baseline_tag / f"{baseline_tag}_metrics.csv")

    rows = []
    variants = ["", "_flip180"]
    for hold in [1, 2, 3]:
        seq = f"locata_dev_task3_recording{hold}_dicit"
        for method in ["kf", "pf", "adaptive"]:
            for v in variants:
                tag = f"{method}_loeo_recording{hold}{v}_cand"
                csv_path = mroot / tag / f"{tag}_metrics.csv"
                if not csv_path.exists():
                    continue
                cur = read_metrics(csv_path)
                if seq not in cur:
                    continue
                mae = cur[seq]
                base = baseline.get(seq, float("nan"))
                rows.append(
                    {
                        "holdout_recording": hold,
                        "sequence_id": seq,
                        "method_tag": tag,
                        "variant": ("flip180" if v else "raw"),
                        "mae_deg": mae,
                        "baseline_tag": baseline_tag,
                        "baseline_mae_deg": base,
                        "delta_vs_baseline": mae - base,
                    }
                )

    rows_sorted = sorted(rows, key=lambda x: (x["holdout_recording"], x["mae_deg"]))
    print("LOEO holdout-only summary")
    for r in rows_sorted:
        print(
            f"holdout={r['holdout_recording']} {r['method_tag']:36s} "
            f"MAE={r['mae_deg']:.4f}  base={r['baseline_mae_deg']:.4f}  "
            f"delta={r['delta_vs_baseline']:+.4f}"
        )

    out_csv = out_dir / "loeo_holdout_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "holdout_recording",
                "sequence_id",
                "method_tag",
                "variant",
                "mae_deg",
                "baseline_tag",
                "baseline_mae_deg",
                "delta_vs_baseline",
            ],
        )
        w.writeheader()
        w.writerows(rows_sorted)
    print(f"saved: {out_csv}")


if __name__ == "__main__":
    main()
