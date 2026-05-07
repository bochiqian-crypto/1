from __future__ import annotations

import csv
from pathlib import Path


def mean_mae(csv_path: Path) -> float:
    vals = []
    with csv_path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            vals.append(float(row["mae_deg"]))
    return sum(vals) / len(vals)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    mroot = root / "results" / "metrics"
    pairs = [
        ("kf_generalize_longrun_v1_cand", "kf_canon_2ep_cand"),
        ("pf_generalize_longrun_v1_cand", "pf_canon_2ep_cand"),
        ("adaptive_generalize_longrun_v1_cand", "adaptive_canon_2ep_cand"),
    ]
    print("Quick compare: before(longrun_v1) vs after(canon_2ep)")
    for old_tag, new_tag in pairs:
        old_f = mroot / old_tag / f"{old_tag}_metrics.csv"
        new_f = mroot / new_tag / f"{new_tag}_metrics.csv"
        if not old_f.exists() or not new_f.exists():
            continue
        old_mae = mean_mae(old_f)
        new_mae = mean_mae(new_f)
        print(f"{new_tag:28s}  old={old_mae:8.4f}  new={new_mae:8.4f}  delta={new_mae-old_mae:+8.4f}")


if __name__ == "__main__":
    main()
