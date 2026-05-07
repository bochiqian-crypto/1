"""Prepare dirty-SRP / clean-label tensors for NN frontend training."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from scipy.io import wavfile


def decode_matlab_char(ds: h5py.Dataset) -> str:
    arr = np.array(ds).astype(np.uint16).reshape(-1)
    return "".join(chr(int(c)) for c in arr if c != 0)


def wrap_deg180(angle_deg: np.ndarray | float) -> np.ndarray | float:
    return (np.asarray(angle_deg) + 180.0) % 360.0 - 180.0


def circular_deg_diff(a: np.ndarray, b: float) -> np.ndarray:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def framewise_minmax(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    xmin = x.min(axis=2, keepdims=True)
    xmax = x.max(axis=2, keepdims=True)
    return (x - xmin) / np.maximum(xmax - xmin, eps)


def build_pairs(m: int) -> np.ndarray:
    pairs = []
    for i in range(m):
        for j in range(i + 1, m):
            pairs.append((i, j))
    return np.asarray(pairs, dtype=np.int32)


def srp_phat_1d_spectrum(
    seg: np.ndarray,
    fs: int,
    mic_xyz: np.ndarray,
    az_grid_deg: np.ndarray,
    freq_low: float,
    freq_high: float,
    sound_speed: float = 343.0,
    phat_beta: float = 1.0,
) -> np.ndarray:
    """
    seg: [frame_len, M]
    mic_xyz: [M, 3]
    return: [A] SRP values over azimuth grid (elevation fixed to 0 deg).
    """
    n = seg.shape[0]
    m = seg.shape[1]
    pairs = build_pairs(m)
    if pairs.size == 0:
        return np.zeros_like(az_grid_deg, dtype=np.float32)

    nfft = 1 << int(math.ceil(math.log2(max(2, n))))
    x = np.fft.fft(seg, n=nfft, axis=0)
    f = np.arange(nfft, dtype=np.float64) * (fs / nfft)
    fmask = (f >= freq_low) & (f <= freq_high)
    fmask[0] = False

    max_d = 0.0
    for i in range(m):
        for j in range(i + 1, m):
            max_d = max(max_d, float(np.linalg.norm(mic_xyz[i] - mic_xyz[j])))
    maxlag = int(math.ceil((max_d / sound_speed) * fs)) + 2
    ng = 2 * maxlag + 1

    gcc = np.zeros((pairs.shape[0], ng), dtype=np.float64)
    for p, (i, j) in enumerate(pairs):
        gij = x[:, i] * np.conj(x[:, j])
        gij = gij / np.maximum(np.abs(gij) ** phat_beta, 1e-12)
        gij[~fmask] = 0.0
        cc = np.real(np.fft.ifft(gij, n=nfft))
        cc_shift = np.concatenate([cc[-maxlag:], cc[: maxlag + 1]])
        gcc[p] = cc_shift

    spec = np.zeros((az_grid_deg.size,), dtype=np.float64)
    for a_idx, az_deg in enumerate(az_grid_deg):
        az = np.deg2rad(az_deg)
        u = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
        s = 0.0
        for p, (i, j) in enumerate(pairs):
            dt = -np.dot(mic_xyz[i] - mic_xyz[j], u) / sound_speed
            lag = int(round(dt * fs))
            if -maxlag <= lag <= maxlag:
                s += gcc[p, lag + maxlag]
        spec[a_idx] = s

    if np.max(spec) > np.min(spec):
        spec = (spec - np.min(spec)) / (np.max(spec) - np.min(spec) + 1e-12)
    return spec.astype(np.float32)


def make_gaussian_label(az_grid_deg: np.ndarray, gt_az_deg: float, sigma_deg: float) -> np.ndarray:
    if not np.isfinite(gt_az_deg):
        return np.zeros_like(az_grid_deg, dtype=np.float32)
    d = circular_deg_diff(az_grid_deg, float(gt_az_deg))
    y = np.exp(-(d ** 2) / (2.0 * sigma_deg * sigma_deg))
    return y.astype(np.float32)


def load_index(index_csv: Path) -> List[Dict[str, str]]:
    with index_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_by_sequence_ids(seq_ids: List[str]) -> Dict[str, List[str]]:
    ids = sorted(seq_ids)
    n = len(ids)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    if n == 1:
        return {"train": ids, "val": [], "test": []}
    if n == 2:
        return {"train": [ids[0]], "val": [ids[1]], "test": []}

    # keep leakage-safe split by full recording/session id
    n_val = max(1, int(round(n * 0.15)))
    n_test = max(1, int(round(n * 0.15)))
    if n_val + n_test >= n:
        n_val, n_test = 1, 1
    n_train = n - n_val - n_test
    return {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }


def prepare_one_sequence(
    prepared_file: Path,
    out_file: Path,
    frame_len: int,
    use_mics: List[int],
    az_grid_deg: np.ndarray,
    sigma_deg: float,
    freq_low: float,
    freq_high: float,
    max_frames: int,
    frame_start: Optional[int] = None,
    frame_end: Optional[int] = None,
) -> Tuple[int, str]:
    with h5py.File(prepared_file, "r") as f:
        seq = f["seq"]
        fs = int(np.array(seq["fs"])[0, 0])
        timestamps_audio = np.array(seq["timestamps_audio"]).reshape(-1)
        gt_az = np.array(seq["gt"]["azimuth"]).reshape(-1)
        mic_xyz_all = np.array(seq["mic_xyz_all"])  # [3, M, T]
        sequence_id = decode_matlab_char(seq["meta"]["sequence_id"])
        audio_path = decode_matlab_char(seq["audio_path"])

    sr, audio_raw = wavfile.read(audio_path)
    if sr != fs:
        raise ValueError(f"{sequence_id}: audio fs mismatch. seq={fs}, wav={sr}")
    if np.issubdtype(audio_raw.dtype, np.integer):
        max_abs = max(1, np.iinfo(audio_raw.dtype).max)
        audio = audio_raw.astype(np.float32) / float(max_abs)
    else:
        audio = audio_raw.astype(np.float32)

    if audio.ndim == 1:
        audio = audio[:, None]

    n_frames = min(len(timestamps_audio), len(gt_az), mic_xyz_all.shape[2])
    if max_frames > 0:
        n_frames = min(n_frames, max_frames)
    if frame_start is None:
        frame_start = 0
    if frame_end is None or frame_end > n_frames:
        frame_end = n_frames
    frame_start = max(0, int(frame_start))
    frame_end = max(frame_start, int(frame_end))
    n_frames_use = frame_end - frame_start
    if n_frames_use <= 0:
        raise ValueError(f"{sequence_id}: empty frame slice [{frame_start}, {frame_end})")

    use_idx = np.array([m - 1 for m in use_mics], dtype=np.int32)
    use_idx = use_idx[(use_idx >= 0) & (use_idx < audio.shape[1])]
    if use_idx.size < 2:
        use_idx = np.arange(audio.shape[1], dtype=np.int32)

    x = np.zeros((n_frames_use, 1, az_grid_deg.size), dtype=np.float32)
    y = np.zeros_like(x)

    half = frame_len // 2
    for out_k, k in enumerate(range(frame_start, frame_end)):
        center_sample = int(round(float(timestamps_audio[k]) * fs))
        i1 = max(0, center_sample - half)
        i2 = min(audio.shape[0], i1 + frame_len)
        i1 = max(0, i2 - frame_len)

        seg = audio[i1:i2, :]
        if seg.shape[0] < frame_len:
            pad = np.zeros((frame_len - seg.shape[0], seg.shape[1]), dtype=np.float32)
            seg = np.concatenate([seg, pad], axis=0)
        seg = seg[:, use_idx]

        mic_xyz = mic_xyz_all[:, use_idx, k].T  # [M, 3]
        spec = srp_phat_1d_spectrum(
            seg=seg,
            fs=fs,
            mic_xyz=mic_xyz,
            az_grid_deg=az_grid_deg,
            freq_low=freq_low,
            freq_high=freq_high,
        )
        x[out_k, 0] = spec
        y[out_k, 0] = make_gaussian_label(
            az_grid_deg=az_grid_deg,
            gt_az_deg=float(np.rad2deg(gt_az[k])),
            sigma_deg=sigma_deg,
        )

    x = framewise_minmax(x)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        X=x,
        Y=y,
        gt_az_deg=wrap_deg180(np.rad2deg(gt_az[frame_start:frame_end])).astype(np.float32),
        az_grid_deg=az_grid_deg.astype(np.float32),
        sequence_id=np.array([sequence_id]),
    )
    return n_frames_use, sequence_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare NN dataset from LOCATA prepared files.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--index_csv", type=str, default="data/index/sequence_index.csv")
    parser.add_argument("--out_dir", type=str, default="data/nn_dataset")
    parser.add_argument("--frame_len", type=int, default=1024)
    parser.add_argument("--freq_low", type=float, default=200.0)
    parser.add_argument("--freq_high", type=float, default=3000.0)
    parser.add_argument("--sigma_deg", type=float, default=4.0)
    parser.add_argument("--az_bins", type=int, default=360)
    parser.add_argument("--use_mics", type=str, default="1-15")
    parser.add_argument("--subset", type=str, default="dev")
    parser.add_argument("--array_filter", type=str, default="dicit")
    parser.add_argument("--max_frames", type=int, default=0, help="Debug cap, 0 means all.")
    parser.add_argument(
        "--test_sequence_contains",
        type=str,
        default="recording3",
        help="Sequence ids containing this token are assigned to test split.",
    )
    parser.add_argument(
        "--train_ratio_within_sequence",
        type=float,
        default=0.7,
        help="For non-test sequences, use first ratio for train and tail for val.",
    )
    parser.add_argument(
        "--clear_out",
        action="store_true",
        default=False,
        help="Clear existing split .npz files under out_dir before writing.",
    )
    parser.add_argument(
        "--split_mode",
        type=str,
        default="legacy",
        choices=["legacy", "loeo"],
        help="legacy: recording-token holdout; loeo: leave-one-environment-out.",
    )
    parser.add_argument(
        "--loeo_pattern",
        type=str,
        default=r"recording\d+",
        help="Regex to extract environment key from sequence_id in LOEO mode.",
    )
    parser.add_argument(
        "--loeo_holdout_key",
        type=str,
        default="",
        help="Holdout key for LOEO mode. Example: recording3",
    )
    parser.add_argument(
        "--fold_name",
        type=str,
        default="",
        help="Optional fold name appended to out_dir for LOEO runs.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    index_csv = (root / args.index_csv).resolve()
    out_dir = (root / args.out_dir).resolve()
    if args.fold_name:
        out_dir = out_dir / args.fold_name
    az_grid_deg = np.linspace(-180.0, 180.0, args.az_bins, endpoint=False, dtype=np.float32)

    if "-" in args.use_mics:
        a, b = args.use_mics.split("-", 1)
        use_mics = list(range(int(a), int(b) + 1))
    else:
        use_mics = [int(x) for x in args.use_mics.split(",") if x.strip()]

    rows = load_index(index_csv)
    rows = [r for r in rows if r["split"].lower() == args.subset.lower()]
    if args.array_filter:
        rows = [r for r in rows if args.array_filter.lower() in r["sequence_id"].lower()]
    if not rows:
        raise RuntimeError("No sequence rows matched filters.")

    rows = sorted(rows, key=lambda r: r["sequence_id"])
    if args.clear_out:
        for split_name in ("train", "val", "test"):
            split_dir = out_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            for f in split_dir.glob("*.npz"):
                f.unlink()

    if args.split_mode == "loeo":
        key_map = {}
        for r in rows:
            m = re.search(args.loeo_pattern, r["sequence_id"], flags=re.IGNORECASE)
            key = m.group(0).lower() if m else "unknown"
            key_map[r["sequence_id"]] = key
        keys = sorted({key_map[r["sequence_id"]] for r in rows})
        if not args.loeo_holdout_key:
            raise RuntimeError(
                "LOEO mode requires --loeo_holdout_key. "
                f"Available keys: {keys}"
            )
        holdout = args.loeo_holdout_key.lower()
        if holdout not in keys:
            raise RuntimeError(f"Holdout key '{holdout}' not found. Available keys: {keys}")
        test_rows = [r for r in rows if key_map[r["sequence_id"]] == holdout]
        trainval_rows = [r for r in rows if key_map[r["sequence_id"]] != holdout]
        print("Session split (LOEO):")
        print(f"  holdout key: {holdout}")
        print(f"  train/val sessions: {[r['sequence_id'] for r in trainval_rows]}")
        print(f"  test sessions: {[r['sequence_id'] for r in test_rows]}")
    else:
        test_rows = [r for r in rows if args.test_sequence_contains.lower() in r["sequence_id"].lower()]
        trainval_rows = [r for r in rows if r not in test_rows]
        if not test_rows and rows:
            # Fallback: use lexicographically last sequence as test.
            test_rows = [rows[-1]]
            trainval_rows = rows[:-1]

        print("Session split (scheme-1):")
        print(f"  train/val source sessions: {[r['sequence_id'] for r in trainval_rows]}")
        print(f"  test sessions: {[r['sequence_id'] for r in test_rows]}")

    for row in trainval_rows:
        seq_id = row["sequence_id"]
        prepared = Path(row["prepared_file"])
        # Probe total frames (respecting max_frames) to split by contiguous time blocks.
        with h5py.File(prepared, "r") as f:
            seq = f["seq"]
            n_total = min(
                np.array(seq["timestamps_audio"]).reshape(-1).shape[0],
                np.array(seq["gt"]["azimuth"]).reshape(-1).shape[0],
                np.array(seq["mic_xyz_all"]).shape[2],
            )
            if args.max_frames > 0:
                n_total = min(n_total, args.max_frames)
        if n_total < 2:
            n_train = n_total
            n_val = 0
        else:
            ratio = float(max(0.1, min(0.95, args.train_ratio_within_sequence)))
            n_train = int(round(n_total * ratio))
            n_train = max(1, min(n_total - 1, n_train))
            n_val = n_total - n_train

        out_train = out_dir / "train" / f"{seq_id}_train.npz"
        n_frames_train, sid = prepare_one_sequence(
            prepared_file=prepared,
            out_file=out_train,
            frame_len=args.frame_len,
            use_mics=use_mics,
            az_grid_deg=az_grid_deg,
            sigma_deg=args.sigma_deg,
            freq_low=args.freq_low,
            freq_high=args.freq_high,
            max_frames=args.max_frames,
            frame_start=0,
            frame_end=n_train,
        )
        print(f"[train] {sid}: frames={n_frames_train} -> {out_train}")

        if n_val > 0:
            out_val = out_dir / "val" / f"{seq_id}_val.npz"
            n_frames_val, sid = prepare_one_sequence(
                prepared_file=prepared,
                out_file=out_val,
                frame_len=args.frame_len,
                use_mics=use_mics,
                az_grid_deg=az_grid_deg,
                sigma_deg=args.sigma_deg,
                freq_low=args.freq_low,
                freq_high=args.freq_high,
                max_frames=args.max_frames,
                frame_start=n_train,
                frame_end=n_total,
            )
            print(f"[val] {sid}: frames={n_frames_val} -> {out_val}")

    for row in test_rows:
        seq_id = row["sequence_id"]
        prepared = Path(row["prepared_file"])
        out_file = out_dir / "test" / f"{seq_id}_test.npz"
        n_frames, sid = prepare_one_sequence(
            prepared_file=prepared,
            out_file=out_file,
            frame_len=args.frame_len,
            use_mics=use_mics,
            az_grid_deg=az_grid_deg,
            sigma_deg=args.sigma_deg,
            freq_low=args.freq_low,
            freq_high=args.freq_high,
            max_frames=args.max_frames,
            frame_start=0,
            frame_end=None,
        )
        print(f"[test] {sid}: frames={n_frames} -> {out_file}")

    split_info = out_dir / "split_info.csv"
    with split_info.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sequence_id", "split"])
        for r in trainval_rows:
            sid = r["sequence_id"]
            w.writerow([sid, "train_val_source"])
        for r in test_rows:
            sid = r["sequence_id"]
            w.writerow([sid, "test_holdout"])

    print(f"Done. NN dataset root: {out_dir}")


if __name__ == "__main__":
    main()
