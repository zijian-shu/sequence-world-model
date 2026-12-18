"""从 collision_analysis_v2.csv 自动生成碰撞预判分解图（硬规矩：csv→fig）。"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

rows = list(csv.DictReader(open(ROOT / "eval" / "collision_analysis_v2.csv", encoding="utf-8")))
def f1(level, style, h):
    for r in rows:
        if r["level"] == level and r["style"] == style and int(r["horizon"]) == h:
            return float(r["f1"])
    return 0.0

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
# 左：ALL 风格四层 F1（H=6，L4 取 th0.3）
levels = ["L1 单步检测\n(真实状态动作)", "L2 真动作推演\n(仅漂移)", "L3 意图argmax\n(完整链路)", "L4 随机MC推演\n(分布采样)"]
vals = [f1("L1_single", "ALL", 6), f1("L2_realact", "ALL", 6), f1("L3_intent", "ALL", 6), f1("L4_mc_th0.3", "ALL", 6)]
colors = ["#2ca02c", "#1f77b4", "#d62728", "#ff7f0e"]
bars = a1.bar(levels, vals, color=colors, width=0.6)
for b, v in zip(bars, vals):
    a1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=11, fontweight="bold")
a1.set_ylim(0, 1.08); a1.set_ylabel("碰撞预判 F1（ALL，H=6）")
a1.set_title("碰撞预判四层分解：世界模型本身强，端到端受限于可预测性")
a1.grid(axis="y", alpha=0.3)
a1.tick_params(axis="x", labelsize=8.5)

# 右：L4 th0.3 H6 按风格
styles = ["shortest", "greedy", "careless", "explorer"]
sv = [f1("L4_mc_th0.3", s, 6) for s in styles]
bars2 = a2.bar(styles, sv, color=["#999999", "#999999", "#ff7f0e", "#d62728"], width=0.55)
for b, v in zip(bars2, sv):
    a2.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=10)
a2.set_ylim(0, 0.5); a2.set_ylabel("F1（L4 随机MC，th0.3，H=6）")
a2.set_title("只有随机风格会碰撞：守规矩的智能体几乎不撞墙")
a2.grid(axis="y", alpha=0.3)

fig.tight_layout()
out = ROOT / "figures" / "collision_decomposition_v2.png"
fig.savefig(out, dpi=130, bbox_inches="tight")
print("已出图：", out)