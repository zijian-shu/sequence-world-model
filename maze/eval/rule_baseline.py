"""免训练规则基线：BFS 最短路径预测器。

作用：给意图预测模型一个"不学习能到多少"的参照。
任何学习模型的指标必须和这张表对照着报，否则数字没有意义。

用法：python eval/rule_baseline.py
输出：eval/rule_baseline_v0.csv + 终端表
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from envs.maze import ACTION_LEFT, action_to_next, bfs_path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STYLES = ("shortest", "greedy", "careless", "explorer")


class _Stub:
    pass


def rule_predict(grid, pos, dirn, target) -> int:
    path = bfs_path(grid, tuple(pos), tuple(target))
    if not path or len(path) < 2:
        return ACTION_LEFT
    s = _Stub()
    s.agent_pos = tuple(pos)
    s.agent_dir = int(dirn)
    return action_to_next(s, path[1])[0]  # 确定性平局偏左，不掷硬币


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v0", help="数据版本：v0(确定性) 或 v2(随机)")
    args = p.parse_args()
    ver = args.version
    splits = [f"{s}_{ver}" for s in ("train", "val", "test")]
    # train 用 v1 扩量版（若存在），否则用版本默认
    if ver == "v0" and (ROOT / "data" / "train_v1.npz").exists():
        splits[0] = "train_v1"

    rows = []
    for split in splits:
        d = np.load(ROOT / "data" / f"{split}.npz", allow_pickle=True)
        for style in STYLES:
            m = d["style"] == style
            n = int(m.sum())
            correct = sum(
                rule_predict(d["grid"][i], d["agent_pos"][i], d["agent_dir"][i], d["target_pos"][i])
                == int(d["action"][i])
                for i in np.where(m)[0]
            )
            rows.append([split, style, n, round(correct / n, 4)])
            print(f"{split:<12}{style:<10}{correct / n:7.1%}  (n={n})")

    out = ROOT / "eval" / f"rule_baseline_{ver}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "style", "n", "top1"])
        w.writerows(rows)
    print(f"\n已写出：{out}")


if __name__ == "__main__":
    main()
