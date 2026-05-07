import glob
import torch

print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device_name", torch.cuda.get_device_name(0))
else:
    print("device_name", "N/A")

logs = sorted(glob.glob("results/nn_frontend_loeo_*/train_log.csv"))
print("train_logs_found", len(logs))
for p in logs:
    print(" -", p)

