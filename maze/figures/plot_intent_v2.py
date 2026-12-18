"""意图预测 v1 结果图：规则基线 vs 完整模型 vs 免历史消融（test_v0，按风格）。"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STYLES = ["shortest", "greedy", "careless", "explorer"]
CN = {"shortest": "最短路径", "greedy": "贪心", "careless": "随手", "explorer": "游走"}
CEIL = {"shortest": 1.0, "greedy": None, "careless": 0.8 + 0.2 / 3, "explorer": 0.3 + 0.7 / 3}


def read(path, key):
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r.get("style"), r.get("variant"))] = float(r[key])
    return out


def main():
    rule = read(ROOT / "eval" / "rule_baseline_v2.csv", "top1")
    met = read(ROOT / "eval" / "intent_v2_metrics.csv", "top1")

    x = np.arange(len(STYLES))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
    vals = {
        "规则基线（免训练）": ([rule[(s, None)] for s in STYLES], "#95a5a6"),
        "完整模型（含历史）": ([met[(s, "full")] for s in STYLES], "#2980b9"),
        "消融：去掉历史": ([met[(s, "nohist")] for s in STYLES], "#e67e22"),
    }
    # rule csv 没有 variant 列 -> 兼容读取
    rule2 = {}
    with open(ROOT / "eval" / "rule_baseline_v2.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test_v2":
                rule2[r["style"]] = float(r["top1"])
    vals["规则基线（免训练）"] = ([rule2[s] for s in STYLES], "#95a5a6")

    for k, (ys, c) in enumerate(vals.values()):
        ax.bar(x + (k - 1) * w, ys, w, label=list(vals)[k], color=c)

    for i, s in enumerate(STYLES):
        if CEIL[s] is not None and s != "shortest":
            ax.hlines(CEIL[s], i - 0.42, i + 0.42, colors="#c0392b",
                      linestyles="--", lw=1.2)
            ax.text(i + 0.44, CEIL[s], f"上限{CEIL[s]:.0%}", fontsize=8,
                    color="#c0392b", va="center")

    ax.set_xticks(x, [CN[s] for s in STYLES])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Top-1 准确率")
    ax.set_title("意图预测：测试集（11×11 未见布局·随机环境v2）按风格对照")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = ROOT / "figures" / "intent_v2_compare.png"
    fig.savefig(out, bbox_inches="tight")
    print("已出图：", out)


if __name__ == "__main__":
    main()
