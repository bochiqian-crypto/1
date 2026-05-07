from pathlib import Path

p = Path(r"e:\locata1\【DOA估计】基于卡尔曼滤波和正则化QRD RLS算法的联合波达方向估计和源信号跟踪【附MATLAB代码及报告】\paper_rebuild_framework\scripts\run_eval\基于生成对抗网络的到达时间差估计器_代浩阳.txt")
t = p.read_text(encoding="utf-8", errors="ignore")
t = t.replace("\x00", "")
out = p.with_name(p.stem + "_clean.txt")
out.write_text(t, encoding="utf-8", errors="ignore")
print(out)
