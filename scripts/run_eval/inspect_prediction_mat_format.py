import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(
    ROOT,
    "results",
    "predictions",
    "raw_srp_beta07_ab_base",
    "locata_dev_task3_recording2_dicit_raw_srp_beta07_ab_base.mat",
)

with open(P, "rb") as f:
    head = f.read(128)
print(head)
