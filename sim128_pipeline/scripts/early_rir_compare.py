from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyroomacoustics as pra
import scipy.io as sio
from scipy.signal import fftconvolve


def load_mic(mic_mat: Path, scale: float) -> np.ndarray:
    p = np.array(sio.loadmat(str(mic_mat))["p_mic"], dtype=np.float64)
    xyz = np.zeros((p.shape[1], 3), dtype=np.float64)
    xyz[:, 0] = p[0] * scale
    xyz[:, 1] = p[1] * scale
    return xyz


def steering(mic_xyz: np.ndarray, az: float, f: float, c: float) -> np.ndarray:
    u = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0], dtype=np.float64)
    tau = -(mic_xyz @ u) / c
    return np.exp(-1j * 2.0 * np.pi * f * tau)


def est(seg, fs, mic, az_grid, f1, f2, c, method):
    nfft = 1 << int(math.ceil(math.log2(max(256, seg.shape[0]))))
    X = np.fft.rfft(seg * np.hanning(seg.shape[0])[:, None], n=nfft, axis=0)
    fr = np.fft.rfftfreq(nfft, d=1.0 / fs)
    mk = (fr >= f1) & (fr <= f2)
    if mk.sum() < 4:
        mk = fr > 0
    Xf = X[mk, :]
    ff = fr[mk]
    m = seg.shape[1]
    R = np.zeros((m, m), dtype=np.complex128)
    for k in range(Xf.shape[0]):
        v = Xf[k][:, None]
        R += v @ v.conj().T
    R /= max(1, Xf.shape[0])
    R += 1e-3 * np.trace(R).real / max(1, m) * np.eye(m)
    if method == "music":
        _, V = np.linalg.eigh(R)
        En = V[:, : max(1, m - 1)]
    elif method == "mvdr":
        Rinv = np.linalg.pinv(R)
    fref = float(np.median(ff)) if ff.size else 1000.0
    spec = np.zeros((az_grid.size,), dtype=np.float64)
    for i, az in enumerate(az_grid):
        a = steering(mic, float(az), fref, c)[:, None]
        ah = a.conj().T
        if method == "cbf":
            spec[i] = np.real((ah @ R @ a)[0, 0])
        elif method == "music":
            spec[i] = 1.0 / max(np.real((ah @ En @ En.conj().T @ a)[0, 0]), 1e-12)
        else:
            spec[i] = 1.0 / max(np.real((ah @ Rinv @ a)[0, 0]), 1e-12)
    return float(az_grid[int(np.argmax(spec))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_csv", type=str, default=r"D:/sim128_results/early_rir_compare_mae_by_rt60.csv")
    ap.add_argument("--mic_mat", type=str, default=r"D:/shuju/组会汇报/资料/p_mic_new.mat")
    ap.add_argument("--mic_scale", type=float, default=0.001)
    ap.add_argument("--fs", type=int, default=8000)
    ap.add_argument("--duration_sec", type=float, default=0.5)
    ap.add_argument("--frame_len", type=int, default=256)
    ap.add_argument("--hop_len", type=int, default=256)
    ap.add_argument("--snr", type=float, default=20.0)
    ap.add_argument("--rt60_list", nargs='+', default=['0','0.2','0.4','0.6','0.8','1.0'])
    ap.add_argument("--az_list", nargs='+', default=['-80','-60','-40','-20','0','20','40','60','80'])
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)

    mic = load_mic(Path(args.mic_mat), args.mic_scale)
    az_grid = np.linspace(-180, 180, 360, endpoint=False, dtype=np.float32)
    rt60_list = [float(x) for x in args.rt60_list]
    az_list = [float(x) for x in args.az_list]
    modes = [("full", None), ("direct+3ms", 3.0), ("direct+5ms", 5.0), ("direct+10ms", 10.0)]

    rng = np.random.default_rng(args.seed)
    n = int(args.duration_sec * args.fs)

    rows = []
    for rt60 in rt60_list:
        room_dim = np.array([6.0, 5.0, 3.0], dtype=np.float64)
        center = np.array([3.0, 2.5, 1.5], dtype=np.float64)
        if rt60 <= 0:
            e_abs, max_order = 0.99, 0
        else:
            e_abs, max_order = pra.inverse_sabine(rt60, room_dim)

        for az in az_list:
            room = pra.ShoeBox(room_dim, fs=args.fs, materials=pra.Material(e_abs), max_order=max_order)
            room.add_microphone_array((mic + center[None, :]).T)
            src = center + np.array([1.5 * math.cos(math.radians(az)), 1.5 * math.sin(math.radians(az)), 0.0])
            src[0] = np.clip(src[0], 0.5, room_dim[0] - 0.5)
            src[1] = np.clip(src[1], 0.5, room_dim[1] - 0.5)
            src[2] = np.clip(src[2], 0.8, room_dim[2] - 0.5)
            room.add_source(src, signal=np.random.default_rng(args.seed+int(az*10)+int(rt60*100)).normal(0,1,n).astype(np.float32))
            room.compute_rir()

            s = rng.normal(0, 1, n).astype(np.float32)
            # continuous envelope
            env = np.ones((n,), dtype=np.float32)
            for _ in range(4):
                a = int(rng.integers(0, max(1, n - args.frame_len)))
                b = min(n, a + int(rng.integers(args.frame_len // 4, args.frame_len // 2)))
                env[a:b] *= float(rng.uniform(0.7, 1.0))
            s = s * env

            for mode_name, ms in modes:
                y = np.zeros((n, mic.shape[0]), dtype=np.float32)
                for m in range(mic.shape[0]):
                    h = np.array(room.rir[m][0], dtype=np.float32)
                    if ms is not None:
                        idx0 = int(np.argmax(np.abs(h)))
                        keep = idx0 + int(round(ms * 1e-3 * args.fs))
                        keep = min(len(h), max(idx0 + 1, keep))
                        h = h[:keep]
                    ym = fftconvolve(s, h, mode="full")[:n]
                    y[:, m] = ym.astype(np.float32)

                p_sig = float(np.mean(y**2))
                p_noi = p_sig / (10 ** (args.snr / 10.0))
                y += rng.normal(0, np.sqrt(max(p_noi,1e-12)), size=y.shape).astype(np.float32)

                centers = np.arange(args.frame_len // 2, n - args.frame_len // 2, args.hop_len, dtype=np.int64)
                for meth in ["cbf", "music", "mvdr"]:
                    es = []
                    for c0 in centers:
                        i1 = int(c0 - args.frame_len // 2)
                        seg = y[i1:i1 + args.frame_len, :]
                        es.append(est(seg, args.fs, mic, az_grid, 200, 3000, 343.0, meth))
                    es = np.asarray(es, dtype=np.float32)
                    gt = np.full_like(es, az)
                    de = np.abs(((es - gt + 180) % 360) - 180)
                    rows.append({"mode": mode_name, "rt60": rt60, "az": az, "method": meth, "MAE": float(np.mean(de))})

    df = pd.DataFrame(rows)
    agg = df.groupby(["mode", "rt60", "method"], as_index=False)["MAE"].mean()
    agg.to_csv(out, index=False)
    print(out)
    print(agg.to_string(index=False))


if __name__ == '__main__':
    main()
