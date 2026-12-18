"""动力学世界模型多步推演误差曲线（模型 vs 解析真值上界）。"""
from __future__ import annotations
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

def main():
    hs, err, cell = [], [], []
    with open(ROOT / "eval" / "dynamics_v1_rollout.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            hs.append(int(r["horizon"])); err.append(float(r["mean_abs_err"])); cell.append(float(r["cell_acc"]))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), dpi=160)
    a1.plot(hs, err, "o-", color="#2980b9", label="学习模型")
    a1.axhline(0, color="#27ae60", ls="--", lw=1.2, label="解析真值（误差=0）")
    a1.set_xlabel("推演步数"); a1.set_ylabel("平均位置误差（格）")
    a1.set_title("多步推演漂移"); a1.set_ylim(-0.002, 0.05); a1.legend(fontsize=9); a1.grid(alpha=0.3)

    a2.plot(hs, [c * 100 for c in cell], "o-", color="#8e44ad")
    a2.set_xlabel("推演步数"); a2.set_ylabel("格点命中率 %")
    a2.set_title("离散位置命中率"); a2.set_ylim(95, 101); a2.grid(alpha=0.3)
    for x, c in zip(hs, cell):
        a2.text(x, c * 100 + 0.3, f"{c:.0%}", ha="center", fontsize=9)

    fig.suptitle("动力学世界模型：确定性符号环境下漂移极小", fontsize=12)
    fig.tight_layout()
    out = ROOT / "figures" / "dynamics_v1_rollout.png"
    fig.savefig(out, bbox_inches="tight")
    print("已出图：", out)

if __name__ == "__main__":
    main()
