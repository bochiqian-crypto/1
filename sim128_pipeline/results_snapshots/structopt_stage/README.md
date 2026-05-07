# DPW StructOpt Stage Note

This snapshot records the **structure optimization stage** for DPW-FS-DOA:
- steering/phase cache
- coarse-to-fine decoding
- coarse candidate recall checks
- cache numerical equivalence checks
- local vs robust refine parallel outputs

Important:
- This is a **structure optimization smoke-test result**, not the final algorithm conclusion.
- Current strongest branch is DP-MVDR; DPW-full still needs DP-MVDR-first restructuring.

Key files:
- `dpw_structopt_metrics.csv`
- `dpw_structopt_coarse_recall.csv`
- `dpw_structopt_perf.csv`
- `dpw_structopt_gate.json`
- `dpw_structopt_pair_stats.csv`
