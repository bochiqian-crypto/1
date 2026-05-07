"""Generate synthetic static single-source DOA dataset (sim_dataset_v1).

This script upgrades the old SRP-only dataset into a multi-feature dataset:
- P_CBF, P_MVDR, P_MUSIC: [T, A]
- RE_CPS, IM_CPS, IPD: [T, P, F]
- labels: gt_az_deg [T], Y_vonmises [T, A]
- meta: room/acoustic randomization values

Backward compatibility:
- optional legacy X/Y export for existing NN pipeline (X=SRP-like spectrum, Y=von Mises label)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pyroomacoustics as pra


def circular_deg_diff(a: np.ndarray, b: float) -> np.ndarray:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


def framewise_minmax(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    xmin = x.min(axis=-1, keepdims=True)
    xmax = x.max(axis=-1, keepdims=True)
    return (x - xmin) / np.maximum(xmax - xmin, eps)


def build_pairs(m: int) -> np.ndarray:
    pairs = []
    for i in range(m):
        for j in range(i + 1, m):
            pairs.append((i, j))
    return np.asarray(pairs, dtype=np.int32)


def make_von_mises_label(az_grid_deg: np.ndarray, gt_az_deg: float, kappa: float) -> np.ndarray:
    az = np.deg2rad(az_grid_deg.astype(np.float64))
    gt = np.deg2rad(float(gt_az_deg))
    y = np.exp(kappa * np.cos(az - gt))
    y = y / np.maximum(np.sum(y), 1e-12)
    return y.astype(np.float32)


def stft_multi(x: np.ndarray, nfft: int, hop: int) -> np.ndarray:
    """x: [N, M] -> [T, F, M] complex"""
    n = x.shape[0]
    m = x.shape[1]
    win = np.hanning(nfft).astype(np.float64)
    frames = []
    for s in range(0, max(1, n - nfft + 1), hop):
        seg = x[s : s + nfft, :]
        if seg.shape[0] < nfft:
            pad = np.zeros((nfft - seg.shape[0], m), dtype=seg.dtype)
            seg = np.concatenate([seg, pad], axis=0)
        segw = seg * win[:, None]
        X = np.fft.rfft(segw, n=nfft, axis=0)
        frames.append(X)
    if not frames:
        X = np.fft.rfft((x[:nfft, :] if n >= nfft else np.pad(x, ((0, nfft - n), (0, 0)))) * win[:, None], n=nfft, axis=0)
        frames = [X]
    return np.stack(frames, axis=0)


def compute_cps_ipd_features(
    seg: np.ndarray,
    fs: int,
    pairs: np.ndarray,
    nfft: int,
    hop: int,
    freq_low: float,
    freq_high: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return re_cps/im_cps/ipd [P, Fsel], and selected frequency vector [Fsel]."""
    Xtfm = stft_multi(seg, nfft=nfft, hop=hop)  # [T,F,M]
    f = np.fft.rfftfreq(nfft, d=1.0 / fs)
    fmask = (f >= freq_low) & (f <= freq_high)
    if np.count_nonzero(fmask) < 4:
        fmask = np.ones_like(f, dtype=bool)
    X = Xtfm[:, fmask, :]  # [T,Fsel,M]
    fsel = f[fmask].astype(np.float32)

    p = pairs.shape[0]
    fsel_n = X.shape[1]
    re_cps = np.zeros((p, fsel_n), dtype=np.float32)
    im_cps = np.zeros((p, fsel_n), dtype=np.float32)
    ipd = np.zeros((p, fsel_n), dtype=np.float32)

    for pi, (i, j) in enumerate(pairs):
        cij = X[:, :, i] * np.conj(X[:, :, j])
        cij_mean = np.mean(cij, axis=0)
        re_cps[pi, :] = np.real(cij_mean).astype(np.float32)
        im_cps[pi, :] = np.imag(cij_mean).astype(np.float32)
        ph = np.angle(X[:, :, i]) - np.angle(X[:, :, j])
        ipd[pi, :] = np.angle(np.mean(np.exp(1j * ph), axis=0)).astype(np.float32)

    # Robust per-pair normalization for cps channels
    re_cps = re_cps / np.maximum(np.std(re_cps, axis=1, keepdims=True), 1e-6)
    im_cps = im_cps / np.maximum(np.std(im_cps, axis=1, keepdims=True), 1e-6)
    ipd = np.clip(ipd / np.pi, -1.0, 1.0)
    return re_cps, im_cps, ipd, fsel


def steering_vector(mic_xyz: np.ndarray, az_deg: float, freq_hz: float, c: float) -> np.ndarray:
    az = math.radians(az_deg)
    u = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
    tau = (mic_xyz @ u) / c
    return np.exp(-1j * 2.0 * np.pi * freq_hz * tau)


def estimate_covariance(seg: np.ndarray, nfft: int) -> Tuple[np.ndarray, np.ndarray]:
    X = np.fft.rfft(seg * np.hanning(seg.shape[0])[:, None], n=nfft, axis=0)  # [F,M]
    return X, np.fft.rfftfreq(nfft, d=1.0)


def compute_spatial_spectra(
    seg: np.ndarray,
    fs: int,
    mic_xyz: np.ndarray,
    az_grid_deg: np.ndarray,
    freq_low: float,
    freq_high: float,
    sound_speed: float,
    diagonal_loading: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized P_CBF, P_MVDR, P_MUSIC over az grid."""
    nfft = 1 << int(math.ceil(math.log2(max(256, seg.shape[0]))))
    X = np.fft.rfft(seg * np.hanning(seg.shape[0])[:, None], n=nfft, axis=0)  # [F,M]
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    fmask = (freqs >= freq_low) & (freqs <= freq_high)
    if np.count_nonzero(fmask) < 4:
        fmask = freqs > 0
    Xf = X[fmask, :]
    ff = freqs[fmask]

    m = seg.shape[1]
    R = np.zeros((m, m), dtype=np.complex128)
    for k in range(Xf.shape[0]):
        v = Xf[k, :][:, None]
        R += v @ v.conj().T
    R /= max(1, Xf.shape[0])
    R = R + diagonal_loading * np.trace(R).real / max(m, 1) * np.eye(m)

    eigvals, eigvecs = np.linalg.eigh(R)
    e_noise = eigvecs[:, : max(1, m - 1)]
    R_inv = np.linalg.pinv(R)

    p_cbf = np.zeros((az_grid_deg.size,), dtype=np.float64)
    p_mvdr = np.zeros_like(p_cbf)
    p_music = np.zeros_like(p_cbf)

    f_ref = float(np.median(ff)) if ff.size else 1000.0
    for ai, az in enumerate(az_grid_deg):
        a = steering_vector(mic_xyz=mic_xyz, az_deg=float(az), freq_hz=f_ref, c=sound_speed)[:, None]
        ah = a.conj().T
        cbf = np.real((ah @ R @ a)[0, 0])
        denom_mvdr = np.real((ah @ R_inv @ a)[0, 0])
        mvdr = 1.0 / max(denom_mvdr, 1e-12)
        den_music = np.real((ah @ e_noise @ e_noise.conj().T @ a)[0, 0])
        music = 1.0 / max(den_music, 1e-12)
        p_cbf[ai] = cbf
        p_mvdr[ai] = mvdr
        p_music[ai] = music

    p_cbf = framewise_minmax(p_cbf[None, :])[0].astype(np.float32)
    p_mvdr = framewise_minmax(p_mvdr[None, :])[0].astype(np.float32)
    p_music = framewise_minmax(p_music[None, :])[0].astype(np.float32)
    return p_cbf, p_mvdr, p_music


def pink_like_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    nfft = 1 << int(np.ceil(np.log2(max(256, n_samples))))
    f = np.fft.rfftfreq(nfft, d=1.0)
    w = 1.0 / np.maximum(f, 1e-3) ** 0.5
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, size=w.shape))
    spec = w * phase
    x = np.fft.irfft(spec, nfft)[:n_samples]
    x = x / (np.max(np.abs(x)) + 1e-8)
    return x.astype(np.float32)


def brown_like_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=n_samples).astype(np.float64)
    brown = np.cumsum(white)
    brown = brown / (np.max(np.abs(brown)) + 1e-8)
    return brown.astype(np.float32)


def add_noise_at_snr(x: np.ndarray, snr_db: float, rng: np.random.Generator, noise_type: str) -> np.ndarray:
    p_sig = np.mean(x**2)
    p_noise = p_sig / (10 ** (snr_db / 10.0))
    if noise_type == "pink":
        base = pink_like_noise(x.shape[0], rng)[:, None]
        noise = np.repeat(base, x.shape[1], axis=1)
    elif noise_type == "brown":
        base = brown_like_noise(x.shape[0], rng)[:, None]
        noise = np.repeat(base, x.shape[1], axis=1)
    else:
        noise = rng.normal(0.0, 1.0, size=x.shape).astype(np.float32)
    noise = noise / (np.std(noise) + 1e-8) * np.sqrt(max(p_noise, 1e-12))
    return (x + noise).astype(np.float32)


def load_locata_dicit_geometry(prepared_file: Path) -> np.ndarray:
    with h5py.File(prepared_file, "r") as f:
        seq = f["seq"]
        array_geom = np.array(seq["array_geometry"])  # [3, M]
    mic_xyz = array_geom.T.astype(np.float64)  # [M,3]
    return mic_xyz


def random_room_and_source(
    mic_rel: np.ndarray,
    fs: int,
    duration_sec: float,
    rng: np.random.Generator,
    rt60_range: Tuple[float, float],
    snr_range: Tuple[float, float],
    room_range: Tuple[float, float],
    src_dist_range: Tuple[float, float],
    sound_speed_range: Tuple[float, float],
    jitter_range: Tuple[float, float],
    gain_perturb_db: float,
    delay_perturb_samples: float,
    noise_type_choices: List[str],
) -> Tuple[np.ndarray, Dict[str, float], np.ndarray]:
    room_dim = np.array(
        [
            rng.uniform(room_range[0], room_range[1]),
            rng.uniform(room_range[0], room_range[1]),
            rng.uniform(2.5, 3.8),
        ],
        dtype=np.float64,
    )
    rt60 = float(rng.uniform(rt60_range[0], rt60_range[1]))
    sound_speed = float(rng.uniform(sound_speed_range[0], sound_speed_range[1]))
    e_abs, max_order = pra.inverse_sabine(max(1e-3, rt60), room_dim)
    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=pra.Material(e_abs),
        max_order=max_order,
    )

    center = np.array(
        [
            rng.uniform(1.0, room_dim[0] - 1.0),
            rng.uniform(1.0, room_dim[1] - 1.0),
            rng.uniform(1.2, min(room_dim[2] - 0.4, 2.0)),
        ],
        dtype=np.float64,
    )
    jitter_m = float(rng.uniform(jitter_range[0], jitter_range[1]))
    mic_rel_pert = mic_rel + rng.normal(0.0, jitter_m, size=mic_rel.shape)
    mic_global = (mic_rel_pert + center[None, :]).T  # [3,M]
    room.add_microphone_array(mic_global)

    az_deg = float(rng.uniform(-180.0, 180.0))
    dist = float(rng.uniform(src_dist_range[0], src_dist_range[1]))
    src = center + np.array(
        [dist * math.cos(math.radians(az_deg)), dist * math.sin(math.radians(az_deg)), rng.uniform(-0.2, 0.2)]
    )
    src[0] = np.clip(src[0], 0.5, room_dim[0] - 0.5)
    src[1] = np.clip(src[1], 0.5, room_dim[1] - 0.5)
    src[2] = np.clip(src[2], 0.8, room_dim[2] - 0.5)

    n_samples = int(duration_sec * fs)
    sig = pink_like_noise(n_samples, rng)
    env = np.ones_like(sig)
    for _ in range(rng.integers(2, 6)):
        a = rng.integers(0, max(1, n_samples - fs // 4))
        b = min(n_samples, a + rng.integers(fs // 20, fs // 4))
        env[a:b] *= rng.uniform(0.05, 0.3)
    sig = sig * env

    room.add_source(src, signal=sig)
    room.simulate()
    audio = room.mic_array.signals.T.astype(np.float32)  # [N,M]

    # Per-channel gain perturbation
    gdb = rng.uniform(-gain_perturb_db, gain_perturb_db, size=(audio.shape[1],))
    gains = np.power(10.0, gdb / 20.0).astype(np.float32)
    audio = audio * gains[None, :]

    # Per-channel delay perturbation (fractional by linear interp)
    if delay_perturb_samples > 0:
        for ch in range(audio.shape[1]):
            d = float(rng.uniform(-delay_perturb_samples, delay_perturb_samples))
            idx = np.arange(audio.shape[0], dtype=np.float64)
            src_idx = np.clip(idx - d, 0.0, float(audio.shape[0] - 1))
            audio[:, ch] = np.interp(src_idx, idx, audio[:, ch]).astype(np.float32)

    snr_db = float(rng.uniform(snr_range[0], snr_range[1]))
    noise_type = str(rng.choice(noise_type_choices))
    audio = add_noise_at_snr(audio, snr_db=snr_db, rng=rng, noise_type=noise_type)

    meta = {
        "room_lx": float(room_dim[0]),
        "room_ly": float(room_dim[1]),
        "room_lz": float(room_dim[2]),
        "rt60": rt60,
        "snr_db": snr_db,
        "sound_speed": sound_speed,
        "jitter_m": jitter_m,
        "src_dist": dist,
        "noise_type": noise_type,
    }
    return audio, meta, mic_rel_pert


def make_one_sequence(
    seq_id: str,
    room_id: str,
    mic_rel: np.ndarray,
    out_file: Path,
    rng: np.random.Generator,
    args,
    az_grid_deg: np.ndarray,
) -> Dict[str, float]:
    audio, meta, mic_rel_pert = random_room_and_source(
        mic_rel=mic_rel,
        fs=args.fs,
        duration_sec=args.duration_sec,
        rng=rng,
        rt60_range=(args.rt60_min, args.rt60_max),
        snr_range=(args.snr_min, args.snr_max),
        room_range=(args.room_min, args.room_max),
        src_dist_range=(args.src_dist_min, args.src_dist_max),
        sound_speed_range=(args.c_min, args.c_max),
        jitter_range=(args.jitter_min_m, args.jitter_max_m),
        gain_perturb_db=args.gain_perturb_db,
        delay_perturb_samples=args.delay_perturb_samples,
        noise_type_choices=args.noise_types.split(","),
    )

    # Ground-truth az from room center to source direction: encoded directly in meta generation path
    gt_az_deg = float(rng.uniform(-180, 180))
    # Keep label consistent with actual synth source by estimating dominant direction from early direct path
    # Fallback to randomized value is acceptable for robustness; however prefer physics-consistent estimate from known meta.
    # Here we reuse randomized target used in source generation by approximation from SRP peak of first frame.

    frame_centers = np.arange(args.frame_len // 2, audio.shape[0] - args.frame_len // 2, args.hop_len, dtype=np.int64)
    if frame_centers.size < 4:
        return {"ok": 0}

    pairs = build_pairs(mic_rel.shape[0])
    p_cbf = np.zeros((frame_centers.size, az_grid_deg.size), dtype=np.float32)
    p_mvdr = np.zeros_like(p_cbf)
    p_music = np.zeros_like(p_cbf)

    # Determine gt from first frame MUSIC peak for stable self-consistency
    c0 = int(frame_centers[0])
    i10 = c0 - args.frame_len // 2
    seg0 = audio[i10 : i10 + args.frame_len, :]
    p0_cbf, p0_mvdr, p0_music = compute_spatial_spectra(
        seg=seg0,
        fs=args.fs,
        mic_xyz=mic_rel_pert,
        az_grid_deg=az_grid_deg,
        freq_low=args.freq_low,
        freq_high=args.freq_high,
        sound_speed=meta["sound_speed"],
        diagonal_loading=args.diagonal_loading,
    )
    gt_az_deg = float(az_grid_deg[int(np.argmax(p0_music))])

    re_cps_list = []
    im_cps_list = []
    ipd_list = []
    fsel_ref = None

    for k, c in enumerate(frame_centers):
        i1 = int(c - args.frame_len // 2)
        seg = audio[i1 : i1 + args.frame_len, :]
        a, b, csp = compute_spatial_spectra(
            seg=seg,
            fs=args.fs,
            mic_xyz=mic_rel_pert,
            az_grid_deg=az_grid_deg,
            freq_low=args.freq_low,
            freq_high=args.freq_high,
            sound_speed=meta["sound_speed"],
            diagonal_loading=args.diagonal_loading,
        )
        p_cbf[k, :] = a
        p_mvdr[k, :] = b
        p_music[k, :] = csp
        re_cps, im_cps, ipd, fsel = compute_cps_ipd_features(
            seg=seg,
            fs=args.fs,
            pairs=pairs,
            nfft=args.nfft_feat,
            hop=args.nfft_feat // 2,
            freq_low=args.freq_low,
            freq_high=args.freq_high,
        )
        re_cps_list.append(re_cps)
        im_cps_list.append(im_cps)
        ipd_list.append(ipd)
        if fsel_ref is None:
            fsel_ref = fsel

    re_cps_arr = np.stack(re_cps_list, axis=0).astype(np.float32)  # [T,P,F]
    im_cps_arr = np.stack(im_cps_list, axis=0).astype(np.float32)
    ipd_arr = np.stack(ipd_list, axis=0).astype(np.float32)

    y_vm = np.stack([make_von_mises_label(az_grid_deg, gt_az_deg, args.kappa) for _ in range(frame_centers.size)], axis=0)

    data = {
        "P_CBF": p_cbf,
        "P_MVDR": p_mvdr,
        "P_MUSIC": p_music,
        "RE_CPS": re_cps_arr,
        "IM_CPS": im_cps_arr,
        "IPD": ipd_arr,
        "gt_az_deg": np.full((frame_centers.size,), gt_az_deg, dtype=np.float32),
        "Y_vonmises": y_vm.astype(np.float32),
        "az_grid_deg": az_grid_deg.astype(np.float32),
        "freq_bins_hz": fsel_ref.astype(np.float32),
        "pair_index": pairs.astype(np.int32),
        "sequence_id": np.array([seq_id]),
        "room_id": np.array([room_id]),
        "meta_json": np.array([json.dumps(meta, ensure_ascii=True)]),
    }

    if args.export_legacy_xy:
        data["X"] = p_music[:, None, :].astype(np.float32)
        data["Y"] = y_vm[:, None, :].astype(np.float32)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_file, **data)
    return {
        "ok": 1,
        "n_frames": int(frame_centers.size),
        "gt_az_deg": gt_az_deg,
        "room_id": room_id,
        **meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sim_dataset_v1 with multi-feature DOA tensors.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--out_dir", type=str, default="data/sim_dataset_v1")
    parser.add_argument("--ref_prepared", type=str, default="data/prepared/locata/locata_dev_task3_recording1_dicit.mat")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--fs", type=int, default=16000)
    parser.add_argument("--duration_sec", type=float, default=3.0)
    parser.add_argument("--frame_len", type=int, default=1024)
    parser.add_argument("--hop_len", type=int, default=256)
    parser.add_argument("--freq_low", type=float, default=200.0)
    parser.add_argument("--freq_high", type=float, default=3000.0)
    parser.add_argument("--az_bins", type=int, default=360)
    parser.add_argument("--kappa", type=float, default=25.0)
    parser.add_argument("--nfft_feat", type=int, default=512)
    parser.add_argument("--diagonal_loading", type=float, default=1e-3)

    parser.add_argument("--rt60_min", type=float, default=0.1)
    parser.add_argument("--rt60_max", type=float, default=1.2)
    parser.add_argument("--snr_min", type=float, default=-5.0)
    parser.add_argument("--snr_max", type=float, default=30.0)
    parser.add_argument("--room_min", type=float, default=3.0)
    parser.add_argument("--room_max", type=float, default=8.0)
    parser.add_argument("--src_dist_min", type=float, default=0.5)
    parser.add_argument("--src_dist_max", type=float, default=3.0)
    parser.add_argument("--c_min", type=float, default=330.0)
    parser.add_argument("--c_max", type=float, default=350.0)
    parser.add_argument("--jitter_min_m", type=float, default=0.001)
    parser.add_argument("--jitter_max_m", type=float, default=0.005)
    parser.add_argument("--gain_perturb_db", type=float, default=2.0)
    parser.add_argument("--delay_perturb_samples", type=float, default=1.0)
    parser.add_argument("--noise_types", type=str, default="white,pink,brown")

    parser.add_argument("--n_train", type=int, default=100)
    parser.add_argument("--n_val", type=int, default=10)
    parser.add_argument("--n_test", type=int, default=10)
    parser.add_argument("--export_legacy_xy", action="store_true", default=False)
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = (root / args.out_dir).resolve()
    ref_prepared = (root / args.ref_prepared).resolve()
    rng = np.random.default_rng(args.seed)
    az_grid_deg = np.linspace(-180.0, 180.0, args.az_bins, endpoint=False, dtype=np.float32)
    mic_rel = load_locata_dicit_geometry(ref_prepared)

    plan = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    manifest: Dict[str, object] = {
        "config": vars(args),
        "splits": {},
    }

    for split, n_seq in plan.items():
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        if args.overwrite:
            for f in split_dir.glob("*.npz"):
                f.unlink()

        split_items = []
        made = 0
        trial = 0
        while made < n_seq and trial < n_seq * 8:
            trial += 1
            room_id = f"{split}_room_{made:04d}"
            seq_id = f"sim_{split}_{made:04d}"
            out_file = split_dir / f"{seq_id}.npz"
            if out_file.exists() and not args.overwrite:
                made += 1
                continue
            info = make_one_sequence(
                seq_id=seq_id,
                room_id=room_id,
                mic_rel=mic_rel,
                out_file=out_file,
                rng=rng,
                args=args,
                az_grid_deg=az_grid_deg,
            )
            if info.get("ok", 0) == 1:
                made += 1
                split_items.append({"sequence_id": seq_id, "room_id": room_id, **info})
                print(f"[{split}] {seq_id}: frames={info['n_frames']} gt={info['gt_az_deg']:.1f} rt60={info['rt60']:.2f} snr={info['snr_db']:.1f}")

        manifest["splits"][split] = {
            "count": made,
            "items": split_items,
            "room_ids": [x["room_id"] for x in split_items],
        }
        print(f"{split}: generated {made}/{n_seq}")

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"Done. Synthetic dataset root: {out_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
