from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyroomacoustics as pra
import scipy.io as sio


def load_mic_geometry_128(mic_mat: Path, scale: float = 0.001) -> np.ndarray:
    d = sio.loadmat(str(mic_mat))
    if "p_mic" not in d:
        raise KeyError("p_mic not found")
    p = np.array(d["p_mic"], dtype=np.float64)
    if p.shape[0] != 2:
        raise ValueError(f"p_mic must be [2,N], got {p.shape}")
    xyz = np.zeros((p.shape[1], 3), dtype=np.float64)
    xyz[:, 0] = p[0, :] * scale
    xyz[:, 1] = p[1, :] * scale
    return xyz


def nearest_neighbor_distance(xyz: np.ndarray) -> float:
    dmin = 1e9
    for i in range(xyz.shape[0]):
        di = np.linalg.norm(xyz[i + 1 :, :] - xyz[i, :], axis=1)
        if di.size:
            dmin = min(dmin, float(np.min(di)))
    return dmin


def build_pairs(m: int) -> np.ndarray:
    return np.asarray([(i, j) for i in range(m) for j in range(i + 1, m)], dtype=np.int32)


def framewise_minmax(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    xmin = x.min(axis=-1, keepdims=True)
    xmax = x.max(axis=-1, keepdims=True)
    return (x - xmin) / np.maximum(xmax - xmin, eps)


def make_von_mises_label(az_grid: np.ndarray, gt_az: float, kappa: float) -> np.ndarray:
    az = np.deg2rad(az_grid.astype(np.float64))
    gt = np.deg2rad(float(gt_az))
    y = np.exp(kappa * np.cos(az - gt))
    y = y / np.maximum(np.sum(y), 1e-12)
    return y.astype(np.float32)


def stft_multi(x: np.ndarray, nfft: int, hop: int) -> np.ndarray:
    win = np.hanning(nfft).astype(np.float64)
    out = []
    for s in range(0, max(1, x.shape[0] - nfft + 1), hop):
        seg = x[s : s + nfft, :]
        if seg.shape[0] < nfft:
            seg = np.pad(seg, ((0, nfft - seg.shape[0]), (0, 0)))
        out.append(np.fft.rfft(seg * win[:, None], n=nfft, axis=0))
    return np.stack(out, axis=0)  # [T,F,M]


def compute_cps_ipd(seg: np.ndarray, fs: int, pairs: np.ndarray, nfft: int, hop: int, f1: float, f2: float):
    X = stft_multi(seg, nfft, hop)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    mask = (freqs >= f1) & (freqs <= f2)
    if np.count_nonzero(mask) < 4:
        mask = freqs > 0
    X = X[:, mask, :]
    fsel = freqs[mask].astype(np.float32)

    p = pairs.shape[0]
    F = X.shape[1]
    re = np.zeros((p, F), dtype=np.float32)
    im = np.zeros((p, F), dtype=np.float32)
    ipd = np.zeros((p, F), dtype=np.float32)
    for k, (i, j) in enumerate(pairs):
        cij = X[:, :, i] * np.conj(X[:, :, j])
        cm = np.mean(cij, axis=0)
        re[k, :] = np.real(cm)
        im[k, :] = np.imag(cm)
        ph = np.angle(X[:, :, i]) - np.angle(X[:, :, j])
        ipd[k, :] = np.angle(np.mean(np.exp(1j * ph), axis=0)) / np.pi
    re = re / np.maximum(np.std(re, axis=1, keepdims=True), 1e-6)
    im = im / np.maximum(np.std(im, axis=1, keepdims=True), 1e-6)
    ipd = np.clip(ipd, -1.0, 1.0)
    return re, im, ipd, fsel


def srp_phat(seg: np.ndarray, fs: int, mic_xyz: np.ndarray, az_grid: np.ndarray, f1: float, f2: float, c: float) -> np.ndarray:
    n = seg.shape[0]
    m = seg.shape[1]
    pairs = build_pairs(m)
    nfft = 1 << int(math.ceil(math.log2(max(2, n))))
    X = np.fft.fft(seg, n=nfft, axis=0)
    freqs = np.arange(nfft, dtype=np.float64) * (fs / nfft)
    mask = (freqs >= f1) & (freqs <= f2)
    mask[0] = False

    max_d = 0.0
    for i in range(m):
        for j in range(i + 1, m):
            max_d = max(max_d, float(np.linalg.norm(mic_xyz[i] - mic_xyz[j])))
    maxlag = int(math.ceil((max_d / c) * fs)) + 2

    gcc = np.zeros((pairs.shape[0], 2 * maxlag + 1), dtype=np.float64)
    for p, (i, j) in enumerate(pairs):
        gij = X[:, i] * np.conj(X[:, j])
        gij = gij / np.maximum(np.abs(gij), 1e-12)
        gij[~mask] = 0.0
        cc = np.real(np.fft.ifft(gij, n=nfft))
        gcc[p, :] = np.concatenate([cc[-maxlag:], cc[: maxlag + 1]])

    out = np.zeros((az_grid.size,), dtype=np.float64)
    for ai, az in enumerate(az_grid):
        u = np.array([math.cos(math.radians(float(az))), math.sin(math.radians(float(az))), 0.0])
        s = 0.0
        for p, (i, j) in enumerate(pairs):
            dt = -np.dot(mic_xyz[i] - mic_xyz[j], u) / c
            lag = int(round(dt * fs))
            if -maxlag <= lag <= maxlag:
                s += gcc[p, lag + maxlag]
        out[ai] = s
    return framewise_minmax(out[None, :])[0].astype(np.float32)


def steering(mic_xyz: np.ndarray, az: float, f: float, c: float) -> np.ndarray:
    u = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0], dtype=np.float64)
    # Arrival from source direction u; propagation to array is -u
    tau = -(mic_xyz @ u) / c
    return np.exp(-1j * 2.0 * np.pi * f * tau)


def spatial_spectra(seg: np.ndarray, fs: int, mic_xyz: np.ndarray, az_grid: np.ndarray, f1: float, f2: float, c: float, dl: float):
    nfft = 1 << int(math.ceil(math.log2(max(256, seg.shape[0]))))
    X = np.fft.rfft(seg * np.hanning(seg.shape[0])[:, None], n=nfft, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    mask = (freqs >= f1) & (freqs <= f2)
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
    R += dl * np.trace(R).real / max(1, m) * np.eye(m)

    Rinv = np.linalg.pinv(R)
    _, V = np.linalg.eigh(R)
    En = V[:, : max(1, m - 1)]
    fref = float(np.median(ff)) if ff.size else 1000.0

    cbf = np.zeros((az_grid.size,), dtype=np.float64)
    mvdr = np.zeros_like(cbf)
    music = np.zeros_like(cbf)
    for i, az in enumerate(az_grid):
        a = steering(mic_xyz, float(az), fref, c)[:, None]
        ah = a.conj().T
        cbf[i] = np.real((ah @ R @ a)[0, 0])
        mvdr[i] = 1.0 / max(np.real((ah @ Rinv @ a)[0, 0]), 1e-12)
        music[i] = 1.0 / max(np.real((ah @ En @ En.conj().T @ a)[0, 0]), 1e-12)

    return (
        framewise_minmax(cbf[None, :])[0].astype(np.float32),
        framewise_minmax(mvdr[None, :])[0].astype(np.float32),
        framewise_minmax(music[None, :])[0].astype(np.float32),
    )


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    nfft = 1 << int(np.ceil(np.log2(max(256, n))))
    f = np.fft.rfftfreq(nfft, d=1.0)
    w = 1.0 / np.maximum(f, 1e-3) ** 0.5
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, size=w.shape))
    x = np.fft.irfft(w * ph, nfft)[:n]
    return (x / (np.max(np.abs(x)) + 1e-8)).astype(np.float32)


def add_noise(x: np.ndarray, snr: float, kind: str, rng: np.random.Generator) -> np.ndarray:
    p_sig = np.mean(x**2)
    p_noi = p_sig / (10 ** (snr / 10.0))
    if kind == "pink":
        b = pink(x.shape[0], rng)[:, None]
        n = np.repeat(b, x.shape[1], axis=1)
    else:
        n = rng.normal(0.0, 1.0, size=x.shape).astype(np.float32)
    n = n / (np.std(n) + 1e-8) * np.sqrt(max(p_noi, 1e-12))
    return (x + n).astype(np.float32)


def room_hash(meta: Dict[str, object]) -> str:
    s = json.dumps(meta, sort_keys=True)
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="paper_rebuild_framework")
    ap.add_argument("--mic_mat", type=str, default=r"D:\shuju\组会汇报\资料\p_mic_new.mat")
    ap.add_argument("--mic_scale", type=float, default=0.001)
    ap.add_argument("--out_dir", type=str, default="data/sim_dataset_128_v2")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--fs", type=int, default=16000)
    ap.add_argument("--duration_sec", type=float, default=3.0)
    ap.add_argument("--frame_len", type=int, default=1024)
    ap.add_argument("--hop_len", type=int, default=256)
    ap.add_argument("--f_low", type=float, default=200.0)
    ap.add_argument("--f_high_user", type=float, default=3000.0)
    ap.add_argument("--f_alias_margin", type=float, default=0.9)
    ap.add_argument("--nfft_feat", type=int, default=512)
    ap.add_argument("--az_bins", type=int, default=360)
    ap.add_argument("--kappa", type=float, default=25.0)
    ap.add_argument("--diag_load", type=float, default=1e-3)

    ap.add_argument("--room_min", type=float, default=3.0)
    ap.add_argument("--room_max", type=float, default=8.0)
    ap.add_argument("--rt60_min", type=float, default=0.1)
    ap.add_argument("--rt60_max", type=float, default=1.2)
    ap.add_argument("--snr_min", type=float, default=-5.0)
    ap.add_argument("--snr_max", type=float, default=30.0)
    ap.add_argument("--src_dist_min", type=float, default=0.5)
    ap.add_argument("--src_dist_max", type=float, default=3.0)
    ap.add_argument("--c_min", type=float, default=330.0)
    ap.add_argument("--c_max", type=float, default=350.0)
    ap.add_argument("--jitter_min_m", type=float, default=0.001)
    ap.add_argument("--jitter_max_m", type=float, default=0.003)
    ap.add_argument("--gain_perturb_db", type=float, default=2.0)
    ap.add_argument("--delay_perturb_samples", type=float, default=1.0)
    ap.add_argument("--noise_types", type=str, default="white,pink")

    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--max_mics", type=int, default=0, help="Debug only: use first N mics, 0 means all")
    ap.add_argument("--n_val", type=int, default=10)
    ap.add_argument("--n_test", type=int, default=10)
    ap.add_argument("--save_stft", action="store_true", default=False)
    ap.add_argument("--overwrite", action="store_true", default=False)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out = (root / args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    mic_rel = load_mic_geometry_128(Path(args.mic_mat), args.mic_scale)
    if args.max_mics and args.max_mics > 1:
        mic_rel = mic_rel[: int(args.max_mics), :]
    np.save(out / "array_geometry.npy", mic_rel)

    dnn = nearest_neighbor_distance(mic_rel)
    f_alias = 343.0 / (2.0 * max(dnn, 1e-6))
    f_high = min(args.f_high_user, args.f_alias_margin * f_alias)
    f_low = args.f_low

    az_grid = np.linspace(-180.0, 180.0, args.az_bins, endpoint=False, dtype=np.float32)
    pairs = build_pairs(mic_rel.shape[0])

    for d in ["raw_audio", "stft", "features", "labels"]:
        (out / d).mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for d in ["raw_audio", "stft", "features", "labels"]:
            for f in (out / d).glob("*"):
                f.unlink()

    split_plan = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    metadata_rows = []
    split_rows = {"train": [], "val": [], "test": []}

    sample_idx = 0
    for split, n_samples in split_plan.items():
        for i in range(n_samples):
            sample_idx += 1
            sample_id = f"sample_{sample_idx:06d}"
            room_id = f"{split}_room_{i:04d}"

            room_dim = np.array([
                rng.uniform(args.room_min, args.room_max),
                rng.uniform(args.room_min, args.room_max),
                rng.uniform(2.5, 3.8),
            ], dtype=np.float64)
            rt60 = float(rng.uniform(args.rt60_min, args.rt60_max))
            c = float(rng.uniform(args.c_min, args.c_max))
            e_abs, max_order = pra.inverse_sabine(max(1e-3, rt60), room_dim)
            room = pra.ShoeBox(room_dim, fs=args.fs, materials=pra.Material(e_abs), max_order=max_order)

            center = np.array([
                rng.uniform(1.0, room_dim[0] - 1.0),
                rng.uniform(1.0, room_dim[1] - 1.0),
                1.5,
            ], dtype=np.float64)
            jitter = float(rng.uniform(args.jitter_min_m, args.jitter_max_m))
            mic = mic_rel + rng.normal(0.0, jitter, size=mic_rel.shape)
            room.add_microphone_array((mic + center[None, :]).T)

            az = float(rng.uniform(-180.0, 180.0))
            dist = float(rng.uniform(args.src_dist_min, args.src_dist_max))
            src = center + np.array([dist * math.cos(math.radians(az)), dist * math.sin(math.radians(az)), 0.0])
            src[0] = np.clip(src[0], 0.5, room_dim[0] - 0.5)
            src[1] = np.clip(src[1], 0.5, room_dim[1] - 0.5)
            src[2] = np.clip(src[2], 0.8, room_dim[2] - 0.5)

            n = int(args.duration_sec * args.fs)
            s = pink(n, rng)
            source_signal_id = f"pink_env_seed{args.seed}_{sample_idx:06d}"
            room.add_source(src, signal=s)
            room.simulate()
            audio = room.mic_array.signals.T.astype(np.float32)

            # array perturbation
            gdb = rng.uniform(-args.gain_perturb_db, args.gain_perturb_db, size=(audio.shape[1],))
            gains = np.power(10.0, gdb / 20.0).astype(np.float32)
            audio *= gains[None, :]
            if args.delay_perturb_samples > 0:
                idx = np.arange(audio.shape[0], dtype=np.float64)
                for ch in range(audio.shape[1]):
                    dly = float(rng.uniform(-args.delay_perturb_samples, args.delay_perturb_samples))
                    src_idx = np.clip(idx - dly, 0.0, audio.shape[0] - 1)
                    audio[:, ch] = np.interp(src_idx, idx, audio[:, ch]).astype(np.float32)

            noise_id = str(rng.choice(args.noise_types.split(",")))
            snr_db = float(rng.uniform(args.snr_min, args.snr_max))
            audio = add_noise(audio, snr_db, noise_id, rng)

            # save raw
            np.save(out / "raw_audio" / f"{sample_id}.npy", audio.T.astype(np.float32))  # [M,N]

            centers = np.arange(args.frame_len // 2, audio.shape[0] - args.frame_len // 2, args.hop_len, dtype=np.int64)
            p_cbf = np.zeros((len(centers), az_grid.size), dtype=np.float32)
            p_srp = np.zeros_like(p_cbf)
            p_mvdr = np.zeros_like(p_cbf)
            p_music = np.zeros_like(p_cbf)
            RE, IM, IP = [], [], []
            fsel_ref = None

            for t, c0 in enumerate(centers):
                i1 = int(c0 - args.frame_len // 2)
                seg = audio[i1 : i1 + args.frame_len, :]
                cbf, mvdr, music = spatial_spectra(seg, args.fs, mic, az_grid, f_low, f_high, c, args.diag_load)
                srp = srp_phat(seg, args.fs, mic, az_grid, f_low, f_high, c)
                re, im, ipd, fsel = compute_cps_ipd(seg, args.fs, pairs, args.nfft_feat, args.nfft_feat // 2, f_low, f_high)

                p_cbf[t, :], p_srp[t, :], p_mvdr[t, :], p_music[t, :] = cbf, srp, mvdr, music
                RE.append(re); IM.append(im); IP.append(ipd)
                if fsel_ref is None:
                    fsel_ref = fsel

            y = np.stack([make_von_mises_label(az_grid, az, args.kappa) for _ in range(len(centers))], axis=0).astype(np.float32)

            np.savez_compressed(
                out / "features" / f"{sample_id}.npz",
                P_CBF=p_cbf,
                P_SRP=p_srp,
                P_MVDR=p_mvdr,
                P_MUSIC=p_music,
                RE_CPS=np.stack(RE, axis=0).astype(np.float32),
                IM_CPS=np.stack(IM, axis=0).astype(np.float32),
                IPD=np.stack(IP, axis=0).astype(np.float32),
                Y_vonmises=y,
                gt_az_deg=np.full((len(centers),), az, dtype=np.float32),
                az_grid_deg=az_grid.astype(np.float32),
                freq_bins_hz=fsel_ref.astype(np.float32),
                pair_index=pairs.astype(np.int32),
            )

            if args.save_stft:
                X = stft_multi(audio, nfft=args.nfft_feat, hop=args.nfft_feat // 2)
                np.savez_compressed(
                    out / "stft" / f"{sample_id}.npz",
                    X_real=np.real(X).astype(np.float32),
                    X_imag=np.imag(X).astype(np.float32),
                )

            label_payload = {
                "sample_id": sample_id,
                "gt_az_deg": float(az),
                "kappa": float(args.kappa),
                "n_frames": int(len(centers)),
            }
            with (out / "labels" / f"{sample_id}.json").open("w", encoding="utf-8") as f:
                json.dump(label_payload, f, ensure_ascii=False)

            room_meta = {
                "room_lx": float(room_dim[0]), "room_ly": float(room_dim[1]), "room_lz": float(room_dim[2]),
                "rt60": rt60, "src_dist": dist,
            }
            rir_id = room_hash({**room_meta, "array": room_id})
            array_config_id = "array128_p_mic_new"
            seed_i = int(args.seed + sample_idx)
            metadata_rows.append({
                "sample_id": sample_id,
                "split": split,
                "room_id": room_id,
                "rir_id": rir_id,
                "source_signal_id": source_signal_id,
                "noise_id": noise_id,
                "array_config_id": array_config_id,
                "seed": seed_i,
                "gt_az_deg": float(az),
                "snr_db": snr_db,
                "rt60": rt60,
                "sound_speed": c,
                "f_low": f_low,
                "f_high": f_high,
            })
            split_rows[split].append(metadata_rows[-1])

            print(f"[{split}] {sample_id}: frames={len(centers)} az={az:.1f} f=[{f_low:.0f},{f_high:.0f}]Hz")

    fields = ["sample_id", "split", "room_id", "rir_id", "source_signal_id", "noise_id", "array_config_id", "seed", "gt_az_deg", "snr_db", "rt60", "sound_speed", "f_low", "f_high"]
    with (out / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(metadata_rows)
    for split in ["train", "val", "test"]:
        with (out / f"manifest_{split}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(split_rows[split])

    cfg = vars(args)
    cfg.update({"auto_d_nn_m": dnn, "auto_f_alias_hz": f_alias, "effective_f_high_hz": f_high})
    with (out / "config.yaml").open("w", encoding="utf-8") as f:
        for k, v in cfg.items():
            f.write(f"{k}: {v}\n")

    print(f"Done: {out}")


if __name__ == "__main__":
    main()
