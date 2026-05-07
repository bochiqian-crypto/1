"""Unified command orchestrator for E01-E12 experiments.

Default mode is dry-run: print commands only.
Use `--execute` to run.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def matlab_batch(expr: str) -> str:
    return f"matlab -batch \"{expr}\""


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E1-E12 experiment pipeline.")
    parser.add_argument("--root", type=str, default="paper_rebuild_framework")
    parser.add_argument("--only", type=str, default="", help="Comma-separated IDs, e.g., E01,E03,E06")
    parser.add_argument("--execute", action="store_true", default=False)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    py = sys.executable
    cmds = {
        "E01": [matlab_batch("cd('paper_rebuild_framework'); run('scripts/run_baselines/run_baseline_raw_srp.m'); run_baseline_raw_srp;")],
        "E02": [
            f"{py} {root / 'scripts' / 'prepare' / 'apply_wpe_locata.py'} --root {root}",
            matlab_batch(
                "cd('paper_rebuild_framework'); "
                "cfg=struct('wpe_audio_root',fullfile('data','wpe_audio','locata')); "
                "run('scripts/run_baselines/run_baseline_raw_srp.m'); "
                "run_baseline_raw_srp(cfg,'raw_srp_wpe');"
            ),
        ],
        "E03": [
            f"{py} {root / 'scripts' / 'prepare_nn_data.py'} --root {root} --out_dir data/nn_dataset_e03 --clear_out",
            f"{py} {root / 'scripts' / 'train_nn_frontend.py'} --root {root} --data_dir data/nn_dataset_e03 --out_dir results/nn_frontend_e03 --model_name unet_convlstm --loss_mode plain",
            f"{py} {root / 'scripts' / 'export_nn_predictions_to_mat.py'} --root {root} --npz_dir data/nn_dataset_e03 --checkpoint results/nn_frontend_e03/checkpoints/best.pt --tag nn_srp_e03",
        ],
        "E04": [
            f"{py} {root / 'scripts' / 'train_nn_frontend.py'} --root {root} --data_dir data/nn_dataset_e03 --out_dir results/nn_frontend_e04 --model_name unet_convlstm --loss_mode physics_prior",
            f"{py} {root / 'scripts' / 'export_nn_predictions_to_mat.py'} --root {root} --npz_dir data/nn_dataset_e03 --checkpoint results/nn_frontend_e04/checkpoints/best.pt --tag nn_srp_e04",
        ],
        "E05": [
            f"{py} {root / 'scripts' / 'train_nn_frontend.py'} --root {root} --data_dir data/nn_dataset_e03 --out_dir results/nn_frontend_e05 --model_name unet_only --loss_mode plain",
            f"{py} {root / 'scripts' / 'export_nn_predictions_to_mat.py'} --root {root} --npz_dir data/nn_dataset_e03 --checkpoint results/nn_frontend_e05/checkpoints/best.pt --tag nn_srp_e05",
        ],
        "E06": [
            f"{py} {root / 'scripts' / 'train_nn_frontend.py'} --root {root} --data_dir data/nn_dataset_e03 --out_dir results/nn_frontend_e06 --model_name unet_convlstm --loss_mode physics_prior",
            f"{py} {root / 'scripts' / 'export_nn_predictions_to_mat.py'} --root {root} --npz_dir data/nn_dataset_e03 --checkpoint results/nn_frontend_e06/checkpoints/best.pt --tag nn_srp_e06",
        ],
        "E07": [
            matlab_batch("cd('paper_rebuild_framework'); run('scripts/run_baselines/run_baseline_kf.m'); run_baseline_kf('raw_srp','kf_raw_srp');"),
            matlab_batch("cd('paper_rebuild_framework'); run('scripts/run_baselines/run_baseline_pf.m'); run_baseline_pf('raw_srp','pf_raw_srp');"),
        ],
        "E08": [
            matlab_batch("cd('paper_rebuild_framework'); run('scripts/run_main/run_main_adaptive_v1.m'); run_main_adaptive_v1('nn_srp_e06','adaptive_from_nn_e06');"),
        ],
        "E09": [
            "Run E02 + E04 + E06 + E08 with consistent tags (manual compose).",
        ],
        "E10": [
            "Run E09 recipe but disable WPE (same NN/tracker config).",
        ],
        "E11": [
            "Run no-memory branch (E05+E08) and no-adaptiveR branch (E06+E07).",
        ],
        "E12": [
            f"{py} {root / 'scripts' / 'run_loeo_pipeline.py'} --root {root}",
        ],
    }

    order = [f"E{i:02d}" for i in range(1, 13)]
    if args.only:
        selected = [x.strip().upper() for x in args.only.split(",") if x.strip()]
        order = [x for x in order if x in selected]

    for eid in order:
        print(f"\n=== {eid} ===")
        for c in cmds[eid]:
            print(c)
            if args.execute and not c.startswith("Run "):
                subprocess.run(c, shell=True, check=True)

    if not args.execute:
        print("\nDry-run only. Re-run with --execute to launch commands.")


if __name__ == "__main__":
    main()
