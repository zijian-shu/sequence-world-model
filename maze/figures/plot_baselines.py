"""从 baselines_v2.csv 自动生成四基线对照图（硬规矩：csv→fig）。"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
rows = list(csv.DictReader(open(ROOT / "eval" / "baselines_v2.csv", encoding="utf-8")))

def get(sys, style, col):
    for r in rows:
        if r["system"] == sys and r["style"] == style:
            v = r[col]
            return None if v == "NA" else float(v)
    return None

styles = ["shortest", "greedy", "careless", "explorer"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
x = np.arange(len(styles)); w = 0.26
sysnames = [("reactive_rule", "反应式规则", "#999999"),
            ("dreamer_selfplan", "Dreamer式自用规划", "#1f77b4"),
            ("full_observer", "完整观测者( ours)", "#d62728")]
for k, (s, label, c) in enumerate(sysnames):
    vals = [get(s, st, "traj_cell_acc") or 0 for st in styles]
    b = a1.bar(x + (k - 1) * w, vals, w, label=label, color=c)
    for bb, v in zip(b, vals):
        a1.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
a1.set_xticks(x); a1.set_xticklabels(styles)
a1.set_ylim(0, 0.95); a1.set_ylabel("6步终点格点命中率")
a1.set_title("轨迹预测：greedy 上观测者碾压，纯最短路上假设最优反而更准")
a1.legend(fontsize=8.5); a1.grid(axis="y", alpha=0.3)

# 右：碰撞 F1（ALL）
names = ["反应式规则", "仅意图无推演", "Dreamer式自用", "完整观测者"]
vals = [get(s, "ALL", "coll_F1") or 0 for s in ["reactive_rule", "intent_only", "dreamer_selfplan", "full_observer"]]
cols = ["#999999", "#999999", "#1f77b4", "#d62728"]
b = a2.bar(names, vals, color=cols, width=0.55)
for bb, v in zip(b, vals):
    a2.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold")
a2.set_ylim(0, 0.42); a2.set_ylabel("碰撞预判 F1（ALL，H=6）")
a2.set_title("只有建模随机性的观测者能预判碰撞")
a2.grid(axis="y", alpha=0.3); a2.tick_params(axis="x", labelsize=8.5)
fig.tight_layout()
out = ROOT / "figures" / "baselines_v2.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print("已出图：", out)