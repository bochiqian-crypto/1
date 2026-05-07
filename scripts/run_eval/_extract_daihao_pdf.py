from pathlib import Path

pdf = Path(r"e:\locata1\【DOA估计】基于卡尔曼滤波和正则化QRD RLS算法的联合波达方向估计和源信号跟踪【附MATLAB代码及报告】\paper_rebuild_framework\scripts\run_eval\基于生成对抗网络的到达时间差估计器_代浩阳.pdf")
out = pdf.with_suffix(".txt")

text = ""
try:
    import fitz  # type: ignore
    doc = fitz.open(pdf)
    parts = []
    for i, page in enumerate(doc):
        parts.append(f"\n--- PAGE {i+1} ---\n")
        parts.append(page.get_text("text"))
    text = "".join(parts)
except Exception:
    from pypdf import PdfReader  # type: ignore
    rd = PdfReader(str(pdf))
    parts = []
    for i, page in enumerate(rd.pages):
        parts.append(f"\n--- PAGE {i+1} ---\n")
        parts.append(page.extract_text() or "")
    text = "".join(parts)

out.write_text(text, encoding="utf-8", errors="ignore")
print(out)
