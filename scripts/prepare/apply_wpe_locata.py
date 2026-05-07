"""Offline multi-channel WPE preprocessing for LOCATA array audio.

This script writes a mirrored audio tree under `out_root` and keeps the
original data untouched. MATLAB baselines can consume these files through
`front_cfg.wpe_audio_root`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
from scipy.io import wavfile
from scipy.signal import istft, stft


def decode_matlab_char(ds: h5py.Dataset) -> str:
    arr = np.array(ds).astype(np.uint16).reshape(-1)
    return "".join(chr(int(c)) for c in arr if c != 0)


def load_index(index_csv: Path) -> List[Dict[str, str]]:
    with index_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_sequence_audio_path(prepared_file: Path) -> Tuple[str, str]:
    with h5py.File(prepared_file, "r") as f:
        seq = f["seq"]
        audio_path = decode_matlab_char(seq["audio_path"])
        sequence_id = decode_matlab_char(seq["meta"]["sequence_id"])
    return sequence_id, audio_path


def stft_multi(x: np.ndarray, fs: int, n_fft: int, hop: int) -> Tuple[np.ndarray, np.ndarray]:
    """x: [T, M] -> X: [F, T_frames, M] complex, freqs: [F]"""
    out = []
    freqs = None
    for ch in range(x.shape[1]):
        f, _, z = stft(
            x[:, ch],
            fs=fs,
            nperseg=n_fft,
            noverlap=n_fft - hop,
            nfft=n_fft,
            boundary="zeros",
            padded=True,
        )
        if freqs is None:
            freqs = f
        out.append(z.T)  # [T_frames, F]
    x_stft = np.stack(out, axis=-1)  # [T_frames, F, M]
    return np.transpose(x_stft, (1, 0, 2)), np.asarray(freqs)  # [F, T_frames, M], [F]


def istft_multi(x_stft: np.ndarray, fs: int, n_fft: int, hop: int, n_samples: int) -> np.ndarray:
    """x_stft: [F, T_frames, M] -> x: [T, M]"""
    y = []
    for ch in range(x_stft.shape[2]):
        z = x_stft[:, :, ch]  # [F, T_frames]
        _, x = istft(
            z,
            fs=fs,
            nperseg=n_fft,
            noverlap=n_fft - hop,
            nfft=n_fft,
            input_onesided=True,
            boundary=True,
        )
        if x.shape[0] < n_samples:
            x = np.pad(x, (0, n_samples - x.shape[0]))
        y.append(x[:n_samples])
    return np.stack(y, axis=1)


def _build_tapped_matrix(y_f: np.ndarray, taps: int, delay: int) -> Tuple[np.ndarray, np.ndarray]:
    """y_f: [M, T] -> z: [M*taps, N], t_idx: [N]"""
    m, t_total = y_f.shape
    t0 = delay + taps - 1
    if t_total <= t0:
        return np.zeros((m * taps, 0), dtype=np.complex128), np.zeros((0,), dtype=np.int64)
    t_idx = np.arange(t0, t_total, dtype=np.int64)
    n = t_idx.shape[0]
    z = np.zeros((m * taps, n), dtype=np.complex128)
    for k in range(taps):
        src_t = t_idx - delay - k
        z[k * m : (k + 1) * m, :] = y_f[:, src_t]
    return z, t_idx


def wpe_mimo_stft(
    y_stft: np.ndarray,
    taps: int = 10,
    delay: int = 3,
    iterations: int = 3,
    reg: float = 1e-6,
) -> np.ndarray:
    """
    Simplified iterative MIMO WPE.
    y_stft: [F, T, M]
    returns: [F, T, M]
    """
    f_bins, t_frames, mics = y_stft.shape
    x_hat = y_stft.astype(np.complex128).copy()
    y_ref = y_stft.astype(np.complex128)

    for _ in range(max(1, iterations)):
        power = np.mean(np.abs(x_hat) ** 2, axis=2) + 1e-10  # [F, T]
        new_hat = y_ref.copy()
        for f in range(f_bins):
            y_f = y_ref[f].T  # [M, T]
            z, t_idx = _build_tapped_matrix(y_f, taps=taps, delay=delay)
            if t_idx.size == 0:
                continue
            lam = power[f, t_idx][None, :]  # [1, N]
            zw = z / lam
            r = zw @ z.conj().T
            r += reg * np.eye(r.shape[0], dtype=np.complex128)
            p = zw @ y_f[:, t_idx].conj().T  # [ML, M]
            try:
                g = np.linalg.solve(r, p)  # [ML, M]
            except np.linalg.LinAlgError:
                g = np.linalg.pinv(r) @ p
            pred = g.conj().T @ z  # [M, N]
            x_f = y_f.copy()
            x_f[:, t_idx] = y_f[:, t_idx] - pred
            new_hat[f] = x_f.T
        x_hat = new_hat
    return x_hat.astype(np.complex64)


def process_one_wav(
    in_wav: Path,
    out_wav: Path,
    n_fft: int,
    hop: int,
    taps: int,
    delay: int,
    iterations: int,
    max_duration_sec: float,
    freq_low: float,
    freq_high: float,
) -> Tuple[int, int]:
    fs, x_raw = wavfile.read(in_wav)
    if x_raw.ndim == 1:
        x_raw = x_raw[:, None]
    if max_duration_sec > 0:
        n_cut = int(max_duration_sec * fs)
        n_cut = max(1, min(n_cut, x_raw.shape[0]))
        x_raw = x_raw[:n_cut]
    original_dtype = x_raw.dtype
    if np.issubdtype(x_raw.dtype, np.integer):
        denom = float(max(1, np.iinfo(x_raw.dtype).max))
        x = x_raw.astype(np.float32) / denom
    else:
        x = x_raw.astype(np.float32)

    x_stft, freqs = stft_multi(x, fs=fs, n_fft=n_fft, hop=hop)
    fmask = (freqs >= freq_low) & (freqs <= freq_high)
    if not np.any(fmask):
        fmask[:] = True
    x_wpe_stft = x_stft.copy()
    x_wpe_stft[fmask] = wpe_mimo_stft(
        x_stft[fmask],
        taps=taps,
        delay=delay,
        iterations=iterations,
    )
    x_wpe = istft_multi(x_wpe_stft, fs=fs, n_fft=n_fft, hop=hop, n_samples=x.shape[0])
    x_wpe = np.nan_to_num(x_wpe, nan=0.0, posinf=0.0, neginf=0.0)
    x_wpe = np.clip(x_wpe, -1.0, 1.0)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if np.issubdtype(original_dtype, np.integer):
        scale = float(np.iinfo(original_dtype).max)
        y = (x_wpe * scale).astype(original_dtype)
    else:
        y = x_wpe.astype(np.float32)
    wavfile.write(out_wav, fs, y)
    return fs, x.shape[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply offline WPE on LOCATA array audio.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--index_csv", type=str, default="data/index/sequence_index.csv")
    parser.add_argument("--subset", type=str, default="dev")
    parser.add_argument("--array_filter", type=str, default="dicit")
    parser.add_argument("--out_root", type=str, default="data/wpe_audio/locata")
    parser.add_argument("--n_fft", type=int, default=512)
    parser.add_argument("--hop", type=int, default=128)
    parser.add_argument("--taps", type=int, default=10)
    parser.add_argument("--delay", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--max_files", type=int, default=0, help="0 means all.")
    parser.add_argument("--freq_low", type=float, default=200.0)
    parser.add_argument("--freq_high", type=float, default=3500.0)
    parser.add_argument(
        "--max_duration_sec",
        type=float,
        default=0.0,
        help="Optional debug crop per file; 0 uses full signal.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    index_csv = (root / args.index_csv).resolve()
    raw_root = (root / "data" / "raw" / "locata").resolve()
    out_root = (root / args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    rows = load_index(index_csv)
    rows = [r for r in rows if r["split"].lower() == args.subset.lower()]
    if args.array_filter:
        rows = [r for r in rows if args.array_filter.lower() in r["sequence_id"].lower()]
    rows = sorted(rows, key=lambda r: r["sequence_id"])
    if args.max_files > 0:
        rows = rows[: args.max_files]
    if not rows:
        raise RuntimeError("No sequence rows matched filters.")

    manifest = []
    done_paths = set()
    for row in rows:
        prepared_file = Path(row["prepared_file"])
        seq_id, audio_path_str = load_sequence_audio_path(prepared_file)
        in_wav = Path(audio_path_str)
        if not in_wav.exists():
            print(f"[skip] missing wav: {in_wav}")
            continue
        try:
            rel = in_wav.resolve().relative_to(raw_root)
        except Exception:
            rel = Path(in_wav.name)
        out_wav = out_root / rel
        if out_wav in done_paths and out_wav.exists():
            manifest.append((seq_id, str(in_wav), str(out_wav), "cached"))
            continue
        if out_wav.exists() and not args.overwrite:
            done_paths.add(out_wav)
            manifest.append((seq_id, str(in_wav), str(out_wav), "exists"))
            continue
        try:
            fs, ch = process_one_wav(
                in_wav=in_wav,
                out_wav=out_wav,
                n_fft=args.n_fft,
                hop=args.hop,
                taps=args.taps,
                delay=args.delay,
                iterations=args.iterations,
                max_duration_sec=args.max_duration_sec,
                freq_low=args.freq_low,
                freq_high=args.freq_high,
            )
            done_paths.add(out_wav)
            manifest.append((seq_id, str(in_wav), str(out_wav), f"ok_fs{fs}_ch{ch}"))
            print(f"[ok] {seq_id}: {in_wav} -> {out_wav}")
        except Exception as exc:  # pylint: disable=broad-except
            manifest.append((seq_id, str(in_wav), str(out_wav), f"error:{exc}"))
            print(f"[error] {seq_id}: {exc}")

    manifest_csv = out_root / "wpe_manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sequence_id", "input_wav", "output_wav", "status"])
        w.writerows(manifest)
    print(f"Done. Manifest: {manifest_csv}")
    print(f"Use MATLAB front_cfg.wpe_audio_root = '{args.out_root}' for E02/E09 pipelines.")


if __name__ == "__main__":
    main()
