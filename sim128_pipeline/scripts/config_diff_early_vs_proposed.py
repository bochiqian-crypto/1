from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def main():
    out = Path(r"D:/sim128_results/config_diff_early_vs_proposed.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    early = {
        "dataset": "synthetic on-the-fly (not prebuilt npz)",
        "angle_list": [-80, -60, -40, -20, 0, 20, 40, 60, 80],
        "sample_count_per_rt60": 9,
        "frame_aggregation": "all frames (no valid mask)",
        "valid_mask": False,
        "frequency_band": [200, 3000],
        "grid_resolution_deg": 1.0,
        "top1_decoding": "argmax per-frame spectrum then avg MAE",
        "source_signal": "continuous noise with envelope",
        "rir_mode": ["full", "direct+3ms", "direct+5ms", "direct+10ms"],
    }

    meta = pd.read_csv(r"D:/sim128_results/benchmark_rt60_sweep_v2_continuous/metadata.csv")
    proposed = {
        "dataset": "benchmark_rt60_sweep_v2_continuous (prebuilt npz)",
        "angle_list": sorted(meta["gt_az_deg"].unique().tolist()),
        "sample_count": int(len(meta)),
        "sample_count_per_rt60": {str(k): int(v) for k, v in meta.groupby("rt60").size().to_dict().items()},
        "frame_aggregation": "valid-frame-only primary + full-frame diagnostic",
        "valid_mask": True,
        "valid_mask_rule": "source-activity at frame center",
        "frequency_band": [float(meta["f_low"].iloc[0]), float(meta["f_high"].iloc[0])],
        "grid_resolution_deg": 1.0,
        "top1_decoding": "argmax on stored per-frame spectra; aggregate on valid frames",
        "source_signal": "continuous (source_mode=continuous)",
        "rir_mode": ["full"],
    }

    explanation = {
        "why_early_rir_full_looks_better_than_old_proposed": [
            "early_rir_compare used all frames on a fresh synthetic stream and then grouped by rt60/mode; it did not include valid-mask split.",
            "proposed_v0 old run mixed evaluation logic before valid-mask fix and before geometry-sign fix, inflating errors.",
            "after fix, continuous full-frame metrics are aligned with high-RT60 difficulty, while short-source full-frame remains tail-polluted by design.",
        ]
    }

    data = {"early_rir_compare": early, "proposed_v0_cont_rt60": proposed, "explanation": explanation}
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
