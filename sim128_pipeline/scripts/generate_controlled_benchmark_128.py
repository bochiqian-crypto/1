from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyroomacoustics as pra
import scipy.io as sio


def load_mic_geometry(mic_mat: Path, scale: float) -> np.ndarray:
    d = sio.loadmat(str(mic_mat))
    if "p_mic" not in d:
        raise KeyError("p_mic not found in mic mat")
    p = np.array(d["p_mic"], dtype=np.float64)  # [2, M]
    if p.shape[0] != 2:
        raise ValueError(f"Expected p_mic [2,M], got {p.shape}")
    xyz = np.zeros((p.shape[1], 3), dtype=np.float64)
    xyz[:, 0] = p[0] * scale
    xyz[:, 1] = p[1] * scale
    return xyz


def nearest_neighbor_distance(xyz: np.ndarray) -> float:
    dmin = 1e9
    for i in range(xyz.shape[0]):
        di = np.linalg.norm(xyz[i + 1 :] - xyz[i], axis=1)
        if di.size:
            dmin = min(dmin, float(np.min(di)))
    return dmin


def framewise_minmax(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    xmin = x.min(axis=-1, keepdims=True)
    xmax = x.max(axis=-1, keepdims=True)
    return (x - xmin) / np.maximum(xmax - xmin, eps)


def steering(mic_xyz: np.ndarray, az_deg: float, f_hz: float, c: float) -> np.ndarray:
    az = math.radians(float(az_deg))
    u = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
    # Arrival from source direction u; propagation to array is -u
    tau = -(mic_xyz @ u) / c
    return np.exp(-1j * 2.0 * np.pi * f_hz * tau)


def spatial_spectra(seg: np.ndarray, fs: int, mic_xyz: np.ndarray, az_grid: np.ndarray, f_low: float, f_high: float, c: float, diagonal_loading: float):
    nfft = 1 << int(math.ceil(math.log2(max(256, seg.shape[0]))))
    X = np.fft.rfft(seg * np.hanning(seg.shape[0])[:, None], n=nfft, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    mask = (freqs >= f_low) & (freqs <= f_high)
    if np.count_nonzero(mask) < 4:
        mask = freqs > 0
    Xf = X[mask, :]
    ff = freqs[mask]

    m = seg.shape[1]
    R = np.zeros((m, m), dtype=np.complex128)
    for k in range(Xf.shape[0]):
        v = Xf[k, :][:, None]
        R += v @ v.conj().T
    R /= max(1, Xf.shape[0])
    R += diagonal_loading * np.trace(R).real / max(1, m) * np.eye(m)

    Rinv = np.linalg.pinv(R)
    _, V = np.linalg.eigh(R)
    En = V[:, : max(1, m - 1)]
    fref = float(np.median(ff)) if ff.size else 1000.0

    p_cbf = np.zeros((az_grid.size,), dtype=np.float64)
    p_mvdr = np.zeros_like(p_cbf)
    p_music = np.zeros_like(p_cbf)

    for i, az in enumerate(az_grid):
        a = steering(mic_xyz, float(az), fref, c)[:, None]
        ah = a.conj().T
        p_cbf[i] = np.real((ah @ R @ a)[0, 0])
        p_mvdr[i] = 1.0 / max(np.real((ah @ Rinv @ a)[0, 0]), 1e-12)
        p_music[i] = 1.0 / max(np.real((ah @ En @ En.conj().T @ a)[0, 0]), 1e-12)

    return (
        framewise_minmax(p_cbf[None, :])[0].astype(np.float32),
        framewise_minmax(p_mvdr[None, :])[0].astype(np.float32),
        framewise_minmax(p_music[None, :])[0].astype(np.float32),
    )


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    nfft = 1 << int(np.ceil(np.log2(max(256, n))))
    f = np.fft.rfftfreq(nfft, d=1.0)
    w = 1.0 / np.maximum(f, 1e-3) ** 0.5
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, size=w.shape))
    x = np.fft.irfft(w * phase, nfft)[:n]
    return (x / (np.max(np.abs(x)) + 1e-8)).astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    p_sig = np.mean(x**2)
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    n = rng.normal(0.0, np.sqrt(max(p_noise, 1e-12)), size=x.shape).astype(np.float32)
    return (x + n).astype(np.float32)


def make_von_mises(az_grid: np.ndarray, gt_az: float, kappa: float) -> np.ndarray:
    az = np.deg2rad(az_grid.astype(np.float64))
    gt = np.deg2rad(float(gt_az))
    y = np.exp(kappa * np.cos(az - gt))
    y = y / np.maximum(np.sum(y), 1e-12)
    return y.astype(np.float32)


def parse_float_list(items: List[str]) -> List[float]:
    out = []
    for it in items:
        out.append(float(it))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate controlled benchmark dataset for 128-mic array")
    ap.add_argument("--root", type=str, default="paper_rebuild_framework")
    ap.add_argument("--mic_mat", type=str, default=r"D:\shuju\组会汇报\资料\p_mic_new.mat")
    ap.add_argument("--mic_scale", type=float, default=0.001)
    ap.add_argument("--out_dir", type=str, default="data/benchmark_sanity_v1")

    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--duration_sec", type=float, default=2.0)
    ap.add_argument("--frame_len", type=int, default=1024)
    ap.add_argument("--hop_len", type=int, default=256)
    ap.add_argument("--az_bins", type=int, default=360)
    ap.add_argument("--kappa", type=float, default=25.0)
    ap.add_argument("--diag_load", type=float, default=1e-3)

    ap.add_argument("--f_low", type=float, default=200.0)
    ap.add_argument("--f_high_user", type=float, default=3000.0)
    ap.add_argument("--f_alias_margin", type=float, default=0.9)

    ap.add_argument("--mode", type=str, default="controlled")
    ap.add_argument("--room_lx", type=float, default=6.0)
    ap.add_argument("--room_ly", type=float, default=5.0)
    ap.add_argument("--room_lz", type=float, default=3.0)
    ap.add_argument("--source_dist", type=float, default=1.5)
    ap.add_argument("--sound_speed", type=float, default=343.0)

    ap.add_argument("--az_list", nargs="+", default=["-80", "-60", "-40", "-20", "0", "20", "40", "60", "80"])
    ap.add_argument("--snr_list", nargs="+", default=["30"])
    ap.add_argument("--rt60_list", nargs="+", default=["0"])
    ap.add_argument("--num_samples_per_condition", type=int, default=3)
    ap.add_argument("--source_mode", type=str, default="short", choices=["short","continuous"])
    ap.add_argument("--mic_jitter_m", type=float, default=0.0)
    ap.add_argument("--gain_perturb_db", type=float, default=0.0)
    ap.add_argument("--delay_perturb_samples", type=float, default=0.0)

    ap.add_argument("--max_mics", type=int, default=0)
    ap.add_argument("--disable_srp", action="store_true", default=True)
    ap.add_argument("--save_stft", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--overwrite", action="store_true", default=False)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out = (root / args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    mic = load_mic_geometry(Path(args.mic_mat), args.mic_scale)
    if args.max_mics and args.max_mics > 1:
        mic = mic[: int(args.max_mics), :]

    d_nn = nearest_neighbor_distance(mic)
    f_alias = args.sound_speed / (2.0 * max(d_nn, 1e-9))
    f_high = min(float(args.f_high_user), float(args.f_alias_margin) * f_alias)
    f_low = float(args.f_low)

    az_list = parse_float_list(args.az_list)
    snr_list = parse_float_list(args.snr_list)
    rt60_list = parse_float_list(args.rt60_list)

    for d in ["raw_audio", "features", "labels", "stft"]:
        (out / d).mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for d in ["raw_audio", "features", "labels", "stft"]:
            for f in (out / d).glob("*"):
                f.unlink()

    np.save(out / "array_geometry.npy", mic)
    az_grid = np.linspace(-180.0, 180.0, args.az_bins, endpoint=False, dtype=np.float32)

    rng = np.random.default_rng(args.seed)
    rows = []
    sample_counter = 0

    room_dim = np.array([args.room_lx, args.room_ly, args.room_lz], dtype=np.float64)
    center = np.array([args.room_lx / 2.0, args.room_ly / 2.0, 1.5], dtype=np.float64)

    for rt60 in rt60_list:
        if rt60 <= 0:
            e_abs, max_order = 0.99, 0
        else:
            e_abs, max_order = pra.inverse_sabine(rt60, room_dim)

        for snr_db in snr_list:
            for az in az_list:
                for rep in range(args.num_samples_per_condition):
                    sample_counter += 1
                    sample_id = f"sample_{sample_counter:06d}"
                    split = "train"  # controlled benchmark default single split

                    room = pra.ShoeBox(room_dim, fs=args.fs, materials=pra.Material(e_abs), max_order=max_order)
                    mic_use = mic.copy()
                    if args.mic_jitter_m > 0:
                        mic_use = mic_use + rng.normal(0.0, args.mic_jitter_m, size=mic_use.shape)
                    room.add_microphone_array((mic_use + center[None, :]).T)

                    src = center + np.array([
                        args.source_dist * math.cos(math.radians(az)),
                        args.source_dist * math.sin(math.radians(az)),
                        0.0,
                    ])
                    src[0] = np.clip(src[0], 0.5, room_dim[0] - 0.5)
                    src[1] = np.clip(src[1], 0.5, room_dim[1] - 0.5)
                    src[2] = np.clip(src[2], 0.8, room_dim[2] - 0.5)

                    n = int(args.duration_sec * args.fs)
                    s = pink_noise(n, rng)
                    if args.source_mode == "short":
                        # sparse activity to expose RIR tail pollution behavior
                        env = np.zeros((n,), dtype=np.float32)
                        on = max(args.frame_len * 4, int(0.25 * n))
                        env[:on] = 1.0
                        s = s * env
                    else:
                        # continuous speaking-like source
                        env = np.ones((n,), dtype=np.float32)
                        for _ in range(4):
                            a = int(rng.integers(0, max(1, n - args.frame_len)))
                            b = min(n, a + int(rng.integers(args.frame_len // 4, args.frame_len // 2)))
                            env[a:b] *= float(rng.uniform(0.7, 1.0))
                        s = s * env

                    room.add_source(src, signal=s)
                    room.simulate()

                    audio = room.mic_array.signals.T.astype(np.float32)
                    if args.gain_perturb_db > 0:
                        gdb = rng.uniform(-args.gain_perturb_db, args.gain_perturb_db, size=(audio.shape[1],))
                        g = np.power(10.0, gdb / 20.0).astype(np.float32)
                        audio = audio * g[None, :]
                    if args.delay_perturb_samples > 0:
                        idx = np.arange(audio.shape[0], dtype=np.float64)
                        for ch in range(audio.shape[1]):
                            dly = float(rng.uniform(-args.delay_perturb_samples, args.delay_perturb_samples))
                            src_idx = np.clip(idx - dly, 0.0, audio.shape[0] - 1)
                            audio[:, ch] = np.interp(src_idx, idx, audio[:, ch]).astype(np.float32)
                    audio = add_noise(audio, snr_db, rng)

                    # save raw [M,N]
                    np.save(out / "raw_audio" / f"{sample_id}.npy", audio.T.astype(np.float32))

                    centers = np.arange(args.frame_len // 2, audio.shape[0] - args.frame_len // 2, args.hop_len, dtype=np.int64)
                    # valid frame = center lies inside active source segment (not based on reverberant mic energy)
                    active = np.abs(s) > (1e-3 * np.max(np.abs(s)) + 1e-12)
                    valid_frame_mask = np.zeros((centers.size,), dtype=bool)
                    for ti, c0 in enumerate(centers):
                        cidx = int(np.clip(c0, 0, n - 1))
                        valid_frame_mask[ti] = bool(active[cidx])
                    p_cbf = np.zeros((len(centers), az_grid.size), dtype=np.float32)
                    p_mvdr = np.zeros_like(p_cbf)
                    p_music = np.zeros_like(p_cbf)

                    for t, c0 in enumerate(centers):
                        i1 = int(c0 - args.frame_len // 2)
                        seg = audio[i1 : i1 + args.frame_len, :]
                        a, b, msp = spatial_spectra(seg, args.fs, mic_use, az_grid, f_low, f_high, args.sound_speed, args.diag_load)
                        p_cbf[t, :] = a
                        p_mvdr[t, :] = b
                        p_music[t, :] = msp

                    y = np.stack([make_von_mises(az_grid, az, args.kappa) for _ in range(len(centers))], axis=0)

                    np.savez_compressed(
                        out / "features" / f"{sample_id}.npz",
                        P_CBF=p_cbf,
                        P_MVDR=p_mvdr,
                        P_MUSIC=p_music,
                        gt_az_deg=np.full((len(centers),), az, dtype=np.float32),
                        Y_vonmises=y.astype(np.float32),
                        az_grid_deg=az_grid.astype(np.float32),
                        valid_frame_mask=valid_frame_mask.astype(np.uint8),
                    )

                    with (out / "labels" / f"{sample_id}.json").open("w", encoding="utf-8") as f:
                        json.dump({"sample_id": sample_id, "gt_az_deg": float(az), "n_frames": int(len(centers))}, f, ensure_ascii=False)

                    rows.append(
                        {
                            "sample_id": sample_id,
                            "split": split,
                            "room_id": f"room_fixed_{args.room_lx}_{args.room_ly}_{args.room_lz}",
                            "rir_id": f"rir_rt60_{rt60:.3f}",
                            "source_signal_id": f"pink_seed_{args.seed}_{rep}",
                            "noise_id": f"gauss_snr_{snr_db}",
                            "array_config_id": "array128_p_mic_new",
                            "seed": int(args.seed + sample_counter),
                            "gt_az_deg": float(az),
                            "snr_db": float(snr_db),
                            "rt60": float(rt60),
                            "sound_speed": float(args.sound_speed),
                            "mic_jitter_m": float(args.mic_jitter_m),
                            "gain_perturb_db": float(args.gain_perturb_db),
                            "delay_perturb_samples": float(args.delay_perturb_samples),
                            "source_mode": str(args.source_mode),
                            "n_frames": int(len(centers)),
                            "n_valid_frames": int(np.sum(valid_frame_mask)),
                            "valid_ratio": float(np.mean(valid_frame_mask.astype(np.float32))),
                            "f_low": float(f_low),
                            "f_high": float(f_high),
                        }
                    )

                    print(f"[{sample_id}] az={az:.1f} snr={snr_db:.1f} rt60={rt60:.2f} frames={len(centers)}")

    fields = ["sample_id", "split", "room_id", "rir_id", "source_signal_id", "noise_id", "array_config_id", "seed", "gt_az_deg", "snr_db", "rt60", "sound_speed", "mic_jitter_m", "gain_perturb_db", "delay_perturb_samples", "source_mode", "n_frames", "n_valid_frames", "valid_ratio", "f_low", "f_high"]
    with (out / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # For controlled sanity set, we keep single manifest as train-equivalent
    with (out / "manifest_train.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for name in ["manifest_val.csv", "manifest_test.csv"]:
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()

    with (out / "config.yaml").open("w", encoding="utf-8") as f:
        f.write(f"mode: {args.mode}\n")
        f.write(f"d_nn_m: {d_nn}\n")
        f.write(f"f_alias_hz: {f_alias}\n")
        f.write(f"effective_f_low_hz: {f_low}\n")
        f.write(f"effective_f_high_hz: {f_high}\n")
        f.write(f"disable_srp: {args.disable_srp}\n")

    print("=== Controlled Benchmark Summary ===")
    print(f"samples: {len(rows)}")
    print(f"d_nn = {d_nn:.6f} m")
    print(f"f_alias = {f_alias:.2f} Hz")
    print(f"effective band = [{f_low:.1f}, {f_high:.1f}] Hz")
    print(f"out_dir = {out}")


if __name__ == "__main__":
    main()
