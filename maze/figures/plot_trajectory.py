"""从数据集直接出图（不做手画，保证图与数据同源）。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

STYLE_CN = {"shortest": "最短路径", "greedy": "贪心", "careless": "随手", "explorer": "游走"}


def load(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def episode_rows(d: dict, ep: int) -> dict:
    mask = d["episode_id"] == ep
    return {k: v[mask] for k, v in d.items()}


def draw(ax, rows: dict, title: str):
    grid = rows["grid"][0]
    st = rows["agent_pos"][0]
    tg = rows["target_pos"][0]
    path = np.vstack([rows["agent_pos"], rows["next_agent_pos"][-1:]])

    ax.imshow(grid, cmap="Greys", vmin=0, vmax=2, alpha=0.85)
    ax.plot(path[:, 1], path[:, 0], "-", color="#c0392b", lw=1.6, alpha=0.75, label="轨迹")
    ax.scatter([st[1]], [st[0]], s=70, c="#c0392b", marker="o", zorder=5, label="起点")
    ax.scatter([tg[1]], [tg[0]], s=110, c="#27ae60", marker="*", zorder=6, label="目标")
    ok = bool(rows["success"][-1])
    ax.set_title(f"{title}｜{len(rows['action'])} 步｜{'到达' if ok else '超时'}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    data_path = Path(__file__).resolve().parent.parent / "data" / "train_v0.npz"
    out = Path(__file__).resolve().parent / "trajectories_v0.png"
    d = load(data_path)

    styles = ["shortest", "greedy", "careless", "explorer"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), dpi=160)
    for ax, style in zip(axes, styles):
        eps = sorted({int(e) for e, s in zip(d["episode_id"], d["style"]) if s == style})
        ep = eps[1] if len(eps) > 1 else eps[0]
        draw(ax, episode_rows(d, ep), STYLE_CN[style])

    fig.suptitle("四类被观测策略的轨迹样本（9×9 训练集）", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"已出图：{out}")


if __name__ == "__main__":
    main()
