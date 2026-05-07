from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    args = p.parse_args()

    ck = torch.load(Path(args.ckpt), map_location="cpu")
    out = {
        "path": str(Path(args.ckpt).resolve()),
        "epoch": ck.get("epoch", None) if isinstance(ck, dict) else None,
        "val_loss": ck.get("val_loss", None) if isinstance(ck, dict) else None,
        "model_name": ck.get("model_name", None) if isinstance(ck, dict) else None,
        "loss_mode": ck.get("loss_mode", None) if isinstance(ck, dict) else None,
        "args": ck.get("args", {}) if isinstance(ck, dict) else {},
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

