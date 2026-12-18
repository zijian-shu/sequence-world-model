"""csv→fig：所有图只读 eval/*.csv 自动生成，不手抄数字（cyber-wm 独立）。"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "eval"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
STYLES = ["scripted", "greedy", "careless", "noisy"]


def rows(name):
    with open(EV / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    return float(x) if x not in ("", None) else float("nan")


def intent_compare():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ver in zip(axes, ("0", "2")):
        r = {x["style"]: x for x in rows(f"intent_v{ver}_metrics.csv")}
        xs = range(len(STYLES))
        ax.bar([i - .2 for i in xs], [num(r[s]["full_top1"]) for s in STYLES], .4, label="full top1")
        ax.bar([i + .2 for i in xs], [num(r[s]["nohist_top1"]) for s in STYLES], .4, label="nohist top1")
        ax.plot(list(xs), [num(r[s]["full_top2"]) for s in STYLES], "k--", label="full top2")
        ax.set_xticks(list(xs), STYLES)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"意图 top1/top2 按风格 · test_v{ver}")
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "intent_compare.png", dpi=130)
    plt.close(fig)


def dynamics_rollout():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ver in zip(axes, ("0", "2")):
        r = [x for x in rows(f"dynamics_v{ver}_rollout.csv") if x["style"] == "ALL"]
        hs = [int(x["H"]) for x in r]
        ax.plot(hs, [num(x["drift_l2"]) for x in r], "o-", label="漂移 L2")
        ax2 = ax.twinx()
        ax2.plot(hs, [num(x["state_hit"]) for x in r], "s--", color="tab:green", label="落状态率")
        ax.set_xticks(hs)
        ax.set_xlabel("推演步数 H")
        ax.set_title(f"多步漂移与落状态率 · test_v{ver}")
        ax.grid(alpha=.3)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "dynamics_rollout.png", dpi=130)
    plt.close(fig)


def calibration():
    r = {x["metric"]: x for x in rows("calibration_v2.csv")}
    ks = list(r)
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = range(len(ks))
    ax.bar([i - .2 for i in xs], [num(r[k]["before"]) for k in ks], .4, label="校准前")
    ax.bar([i + .2 for i in xs], [num(r[k]["after"]) for k in ks], .4, label="校准后")
    ax.set_xticks(list(xs), ks)
    ax.set_title("滚动残差校准 · v2（本环境为负结果，如实保留）")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "calibration_v2.png", dpi=130)
    plt.close(fig)


def collision():
    r = [x for x in rows("collision_v2.csv") if x["style"] == "ALL"]
    lv = [x["level"] for x in r]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(lv)), [num(x["F1"]) for x in r], color=["tab:blue", "tab:orange", "tab:red", "tab:green", "tab:gray"])
    ax.set_xticks(range(len(lv)), lv, rotation=15)
    ax.set_ylabel("F1")
    ax.set_title("被检测事件预判四层分解 · test_v2 (ALL)")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "collision_decomposition_v2.png", dpi=130)
    plt.close(fig)


def baselines():
    r = [x for x in rows("baselines_v2.csv") if x["style"] == "ALL"]
    names = [x["baseline"] for x in r]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(range(len(names)), [num(x["traj_hit"]) for x in r])
    axes[0].set_xticks(range(len(names)), names, rotation=15)
    axes[0].set_title("轨迹落状态率 · v2 ALL")
    axes[1].bar(range(len(names)), [num(x["collF1"]) for x in r])
    axes[1].set_xticks(range(len(names)), names, rotation=15)
    axes[1].set_title("被检测事件 F1 (th=0.05) · v2 ALL")
    for ax in axes:
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "baselines_v2.png", dpi=130)
    plt.close(fig)


def threshold():
    r = [x for x in rows("threshold_sweep_v2.csv") if x["style"] == "ALL" and x["level"] == "L4"]
    ths = [num(x["th"]) for x in r]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ths, [num(x["F1"]) for x in r], "o-", label="F1")
    ax.plot(ths, [num(x["P"]) for x in r], "s--", label="P")
    ax.plot(ths, [num(x["R"]) for x in r], "^--", label="R")
    ax.set_xlabel("MC 事件阈值 th")
    ax.set_title("L4 阈值扫描 · test_v2 ALL（定阈 0.05）")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / "threshold_sweep_v2.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    intent_compare()
    dynamics_rollout()
    calibration()
    collision()
    baselines()
    threshold()
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))