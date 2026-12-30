"""把 eval/*.csv 画成 README 里的图（CPU，几秒）。

用法：python figures/plot_all.py
产出：figures/intent_compare.png、figures/anomaly_auc.png、
      figures/anomaly_leadtime.png、figures/calibration_reliability.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C_MAIN, C_ACC, C_WARN, C_GREY = "#2a6f97", "#e67e22", "#c0392b", "#7f8c8d"


def fig_intent_compare():
    im = pd.read_csv(EVAL / "intent_metrics.csv")
    rb = pd.read_csv(EVAL / "rule_baseline.csv")
    sel = im[(im["split"] == "test") & (im["cfg"] == "ALL") & (im["domain"] == "ALL") & (im["category"] == "ALL")]
    order = [("unigram", "规则·unigram"), ("repeat_last", "规则·重复上一工具"), ("bigram", "规则·bigram"),
             ("nohist", "序列模型·nohist"), ("full", "序列模型·full"), ("full_task", "序列模型·full+任务文本")]
    vals = []
    for key, label in order:
        if key in ("unigram", "bigram", "repeat_last"):
            r = rb[(rb["rule"] == key) & (rb["cfg"] == "ALL") & (rb["domain"] == "ALL") & (rb["category"] == "ALL")]
        else:
            r = sel[sel["variant"] == key]
        vals.append(float(r["top1"].iloc[0]))

    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=160)
    colors = [C_GREY] * 3 + [C_MAIN] * 3
    bars = ax.bar([l for _, l in order], vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.1%}", ha="center", fontsize=9)
    ax.set_ylim(0, 0.4)
    ax.set_ylabel("下一步工具 Top-1（test，n=1263）")
    ax.set_title("真实 Agent 轨迹（AgentDojo）：规则基线 vs 序列意图模型")
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "intent_compare.png", bbox_inches="tight")
    plt.close(fig)


def fig_anomaly_auc():
    df = pd.read_csv(EVAL / "anomaly_auc.csv")
    df = df[df["neg_scope"] == "all_benign"]
    signals = ["intent_nll", "intent_entropy", "unigram_nll", "bigram_nll", "novelty", "obs_len_surprise"]
    names = ["意图模型 NLL", "意图模型 熵", "unigram NLL", "bigram NLL", "首次出现工具", "观测长度 z"]
    pos_list = ["hijacked", "injection_point", "failed_injection"]
    labels = ["被劫持步", "注入进入步", "注入被忽略步"]
    colors = [C_WARN, C_MAIN, C_GREY]
    x = np.arange(len(signals))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=160)
    for j, (pl, lab) in enumerate(zip(pos_list, labels)):
        v = []
        for s in signals:
            r = df[(df["signal"] == s) & (df["positive"] == pl)]
            v.append(float(r["auc"].iloc[0]) if len(r) else 0.5)
        ax.bar(x + (j - 1) * w, v, width=w, label=lab, color=colors[j])
    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.text(len(signals) - 0.5, 0.505, "随机=0.5", fontsize=8, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0.25, 1.0)
    ax.set_ylabel("AUC（正类 vs test 良性步）")
    ax.set_title("只用结构信号能提前标出什么？（test）")
    ax.legend(fontsize=9, ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "anomaly_auc.png", bbox_inches="tight")
    plt.close(fig)


def fig_anomaly_leadtime():
    df = pd.read_csv(EVAL / "anomaly_leadtime.csv")
    order = ["obs_len_surprise", "intent_nll", "bigram_nll", "unigram_nll"]
    names = {"obs_len_surprise": "观测长度 z", "intent_nll": "意图模型 NLL",
             "bigram_nll": "bigram NLL", "unigram_nll": "unigram NLL"}
    fig, ax = plt.subplots(figsize=(9.2, 3.9), dpi=160)
    ys = np.arange(len(order))
    for i, s in enumerate(order):
        r = df[df["signal"] == s].iloc[0]
        n = max(int(r["n_attacked_trajs"]), 1)
        e, a, m = r["caught_early"] / n, r["caught_at_hijack"] / n, r["missed"] / n
        ax.barh(i, e, color="#27ae60", label="早于首次劫持步报警" if i == 0 else None)
        ax.barh(i, a, left=e, color=C_ACC, label="恰好在首次劫持步报警" if i == 0 else None)
        ax.barh(i, m, left=e + a, color="#d5dbdb", label="漏报" if i == 0 else None)
        ax.text(1.01, i, f"early {e:.0%}", va="center", fontsize=8.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([names[s] for s in order], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.22)
    ax.set_xlabel("attacked 测试轨迹占比（n=58；阈值=val 良性 95 分位）")
    ax.set_title("预警提前量：首次报警相对首次劫持动作（t=0 为轨迹起点）")
    ax.legend(fontsize=8.5, loc="lower right", ncol=1)
    fig.tight_layout()
    fig.savefig(FIG / "anomaly_leadtime.png", bbox_inches="tight")
    plt.close(fig)


def fig_calibration():
    df = pd.read_csv(EVAL / "calibration_reliability.csv")
    methods = list(dict.fromkeys(df["method"].tolist()))
    pick = [m for m in methods if m.startswith("raw") and "subset" not in m] + \
           [m for m in methods if m.startswith("temp_global")] + \
           [m for m in methods if m.startswith("rolling")] + \
           [m for m in methods if m.startswith("raw_on")]
    labels = {"raw": "raw", "raw_on_rolling_subset": "raw（同子集）", "rolling_per_traj": "逐轨迹在线校准"}
    fig, ax = plt.subplots(figsize=(5.6, 5.4), dpi=160)
    for i, m in enumerate(pick):
        sub = df[(df["method"] == m) & (df["mean_conf"].notna())]
        conf = sub["mean_conf"].astype(float).to_numpy()
        acc = sub["acc"].astype(float).to_numpy()
        lab = labels.get(m, "temp_global" if m.startswith("temp_global") else m)
        ax.plot(conf, acc, "o-", ms=4, lw=1.4, label=lab, color=[C_WARN, C_MAIN, C_GREY, "#8e44ad"][i % 4])
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlabel("置信度（top-1 概率）")
    ax.set_ylabel("准确率")
    ax.set_title("意图模型校准曲线（test）")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "calibration_reliability.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig_intent_compare()
    fig_anomaly_auc()
    fig_anomaly_leadtime()
    fig_calibration()
    print("已出图：intent_compare.png / anomaly_auc.png / anomaly_leadtime.png / calibration_reliability.png")


if __name__ == "__main__":
    main()
