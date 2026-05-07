"""Estimate LOCATA domain statistics for simulation calibration.

Outputs a JSON file with:
- snr_db distribution (proxy from VAD active/inactive energy)
- rt60_proxy_s distribution (proxy from post-speech energy decay)
- array_jitter_m distribution (mic geometry fluctuation across frames)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import numpy as np
from scipy.io import wavfile


def decode_matlab_char(ds: h5py.Dataset) -> str:
    arr = np.array(ds).astype(np.uint16).reshape(-1)
    return "".join(chr(int(c)) for c in arr if c != 0)


def load_index(index_csv: Path) -> List[Dict[str, str]]:
    with index_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_vad_file(vad_file: Path) -> Optional[np.ndarray]:
    if not vad_file.exists():
        return None
    vals = []
    with vad_file.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i == 0:
                continue
            s = line.strip()
            if not s:
                continue
            try:
                vals.append(float(s))
            except ValueError:
                continue
    if not vals:
        return None
    return np.asarray(vals, dtype=np.float64)


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "min": float("nan"), "p10": float("nan"), "p50": float("nan"), "p90": float("nan"), "max": float("nan"), "mean": float("nan"), "std": float("nan")}
    v = np.asarray(values, dtype=np.float64)
    return {
        "count": int(v.size),
        "min": float(np.min(v)),
        "p10": float(np.percentile(v, 10)),
        "p50": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
        "max": float(np.max(v)),
        "mean": float(np.mean(v)),
        "std": float(np.std(v)),
    }


def estimate_snr_db(sig: np.ndarray, vad: np.ndarray) -> Optional[float]:
    n = min(sig.shape[0], vad.shape[0])
    if n < 100:
        return None
    x = sig[:n]
    m = vad[:n] > 0.5
    if np.sum(m) < 100 or np.sum(~m) < 100:
        return None
    p_speech = float(np.mean(x[m] ** 2))
    p_noise = float(np.mean(x[~m] ** 2))
    p_sig = max(p_speech - p_noise, 1e-12)
    p_noise = max(p_noise, 1e-12)
    return float(10.0 * np.log10(p_sig / p_noise))


def short_time_log_energy(x: np.ndarray, fs: int, win_ms: float = 20.0, hop_ms: float = 10.0) -> np.ndarray:
    win = max(16, int(win_ms * 1e-3 * fs))
    hop = max(8, int(hop_ms * 1e-3 * fs))
    if x.shape[0] < win:
        return np.array([], dtype=np.float64)
    starts = np.arange(0, x.shape[0] - win + 1, hop, dtype=np.int64)
    e = np.array([np.mean(x[s : s + win] ** 2) for s in starts], dtype=np.float64)
    return 10.0 * np.log10(np.maximum(e, 1e-12))


def estimate_rt60_proxy_from_vad(sig: np.ndarray, vad: np.ndarray, fs: int) -> List[float]:
    """Estimate RT60 proxy from speech->silence transitions.

    We fit a line on post-transition log-energy decay; rt60 ~= -60/slope_db_per_sec.
    """
    n = min(sig.shape[0], vad.shape[0])
    if n < fs:
        return []
    x = sig[:n]
    v = vad[:n]

    hop = max(1, int(0.01 * fs))
    loge = short_time_log_energy(x, fs=fs, win_ms=20, hop_ms=10)
    if loge.size < 40:
        return []
    v_frames = v[: loge.size * hop : hop]
    m = v_frames > 0.5
    edges = np.where((m[:-1]) & (~m[1:]))[0]  # speech->silence
    rt_list = []
    for e in edges:
        a = e + 1
        b = min(loge.size, a + 30)  # ~300 ms
        if b - a < 8:
            continue
        yy = loge[a:b]
        xx = (np.arange(yy.size) * 0.01).astype(np.float64)  # 10 ms frame step
        # Require mostly descending trend
        if np.median(np.diff(yy)) > 0:
            continue
        k, _ = np.polyfit(xx, yy, 1)
        if k >= -1e-3:
            continue
        rt60 = -60.0 / k
        if 0.05 <= rt60 <= 2.5:
            rt_list.append(float(rt60))
    return rt_list


def estimate_array_jitter(mic_xyz_all: np.ndarray) -> List[float]:
    """mic_xyz_all expected [3, M, T]; returns per-frame RMS jitter (meters)."""
    if mic_xyz_all.ndim != 3:
        return []
    base = mic_xyz_all[:, :, 0]
    out = []
    for t in range(mic_xyz_all.shape[2]):
        d = mic_xyz_all[:, :, t] - base
        out.append(float(np.sqrt(np.mean(d**2))))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze LOCATA stats for pyroom calibration.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--index_csv", type=str, default="data/index/sequence_index.csv")
    parser.add_argument("--subset", type=str, default="dev")
    parser.add_argument("--array_filter", type=str, default="dicit")
    parser.add_argument("--out_json", type=str, default="data/domain_stats/locata_dicit_stats.json")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    rows = load_index((root / args.index_csv).resolve())
    rows = [r for r in rows if r["split"].lower() == args.subset.lower()]
    if args.array_filter:
        rows = [r for r in rows if args.array_filter.lower() in r["sequence_id"].lower()]
    rows = sorted(rows, key=lambda r: r["sequence_id"])
    if not rows:
        raise RuntimeError("No sequence rows matched filters.")

    snr_vals: List[float] = []
    rt_vals: List[float] = []
    jitter_vals: List[float] = []

    for row in rows:
        pf = Path(row["prepared_file"])
        with h5py.File(pf, "r") as f:
            seq = f["seq"]
            audio_path = Path(decode_matlab_char(seq["audio_path"]))
            array_path = Path(decode_matlab_char(seq["meta"]["array_path"]))
            source_name = decode_matlab_char(seq["meta"]["source_name"])
            mic_xyz_all = np.array(seq["mic_xyz_all"]).astype(np.float64)
        vad_file = array_path / f"VAD_source_{source_name}.txt"
        vad = load_vad_file(vad_file)
        if vad is None:
            print(f"[warn] no VAD for {row['sequence_id']}")
            continue

        sr, x_raw = wavfile.read(audio_path)
        if x_raw.ndim == 1:
            x_raw = x_raw[:, None]
        if np.issubdtype(x_raw.dtype, np.integer):
            den = float(max(1, np.iinfo(x_raw.dtype).max))
            x = x_raw.astype(np.float64) / den
        else:
            x = x_raw.astype(np.float64)
        ch0 = x[:, 0]

        snr = estimate_snr_db(ch0, vad)
        if snr is not None and np.isfinite(snr):
            snr_vals.append(float(snr))
        rt = estimate_rt60_proxy_from_vad(ch0, vad, fs=sr)
        rt_vals.extend(rt)
        jitter_vals.extend(estimate_array_jitter(mic_xyz_all))

        print(f"[ok] {row['sequence_id']}: snr={snr if snr is not None else 'nan'} rt_count={len(rt)}")

    snr_stat = summarize(snr_vals)
    rt_stat = summarize(rt_vals)
    jitter_stat = summarize(jitter_vals)

    # Practical sampling overrides when blind proxy is unavailable/degenerate.
    sampling_overrides = {}
    if rt_stat["count"] < 5 or not np.isfinite(rt_stat["p50"]):
        sampling_overrides["rt60_proxy_s"] = {"min": 0.25, "p10": 0.35, "p50": 0.50, "p90": 0.75, "max": 0.95}
    if jitter_stat["count"] == 0 or (np.isfinite(jitter_stat["max"]) and jitter_stat["max"] <= 1e-8):
        sampling_overrides["array_jitter_m"] = {
            "min": 0.0005,
            "p10": 0.0008,
            "p50": 0.0012,
            "p90": 0.0020,
            "max": 0.0030,
        }

    stats = {
        "meta": {
            "dataset": "locata",
            "subset": args.subset,
            "array_filter": args.array_filter,
            "n_sequences": len(rows),
        },
        "snr_db": snr_stat,
        "rt60_proxy_s": rt_stat,
        "array_jitter_m": jitter_stat,
        "sampling_overrides": sampling_overrides,
    }
    out_json = (root / args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"Saved stats: {out_json}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
