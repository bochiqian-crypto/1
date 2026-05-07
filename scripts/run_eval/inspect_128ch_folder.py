from __future__ import annotations

from pathlib import Path
import os


ROOT = Path(r"D:\shuju\组会汇报\数据128通道\数据128通道")


def fmt_size(n: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    x = float(n)
    u = 0
    while x >= 1024 and u < len(units) - 1:
        x /= 1024.0
        u += 1
    return f"{x:.2f}{units[u]}"


def inspect_wav(path: Path) -> str:
    try:
        import wave

        with wave.open(str(path), "rb") as w:
            ch = w.getnchannels()
            sr = w.getframerate()
            n = w.getnframes()
            sw = w.getsampwidth()
        dur = n / sr if sr else 0.0
        return f"WAV ch={ch} sr={sr} n={n} dur={dur:.3f}s sampwidth={sw}B"
    except Exception as e:
        return f"WAV inspect failed: {e}"


def inspect_xlsx(path: Path) -> str:
    try:
        import pandas as pd

        x = pd.read_excel(path, nrows=5)
        cols = ",".join(map(str, x.columns.tolist()))
        return f"XLSX rows(head)={len(x)} cols={len(x.columns)} names=[{cols}]"
    except Exception as e:
        return f"XLSX inspect failed: {e}"


def inspect_bin(path: Path) -> str:
    nbytes = path.stat().st_size
    n_f32 = nbytes // 4
    pair = n_f32 // 2
    triple = n_f32 // 3
    return f"BIN bytes={nbytes} float32={n_f32} pair_rows={pair} triple_rows={triple}"


def inspect_mat(path: Path) -> str:
    try:
        import scipy.io as sio

        d = sio.loadmat(path)
        keys = [k for k in d.keys() if not k.startswith("__")]
        items = []
        for k in keys:
            v = d[k]
            shape = getattr(v, "shape", None)
            items.append(f"{k}:{shape}")
        return "MAT " + "; ".join(items)
    except Exception as e1:
        try:
            import h5py

            with h5py.File(path, "r") as f:
                keys = list(f.keys())
            return f"MAT(HDF5) keys={keys}"
        except Exception as e2:
            return f"MAT inspect failed: {e1} | {e2}"


def main() -> None:
    if not ROOT.exists():
        print(f"MISSING ROOT: {ROOT}")
        return

    print(f"ROOT: {ROOT}")
    print("\n[Folder Tree]")
    for p, dirs, files in os.walk(ROOT):
        depth = len(Path(p).relative_to(ROOT).parts)
        indent = "  " * depth
        rel = Path(p).relative_to(ROOT)
        print(f"{indent}{rel if str(rel) != '.' else '.'}")
        for fn in sorted(files):
            fp = Path(p) / fn
            print(f"{indent}  - {fn} ({fmt_size(fp.stat().st_size)})")

    print("\n[Detailed Inspection]")
    for fp in sorted(ROOT.rglob("*")):
        if fp.is_dir():
            continue
        name = fp.name.lower()
        if name.endswith(".wav"):
            info = inspect_wav(fp)
        elif name.endswith(".xlsx"):
            if name.startswith("~$"):
                info = "XLSX temp lock file"
            else:
                info = inspect_xlsx(fp)
        elif name.endswith(".bin"):
            info = inspect_bin(fp)
        elif name.endswith(".mat"):
            info = inspect_mat(fp)
        else:
            info = "unknown file type"
        print(f"{fp}\n  -> {info}")


if __name__ == "__main__":
    main()

