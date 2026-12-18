"""第 7 步：滚动校准抑制多步推演漂移。

实验：从真实状态出发，用真实动作序列驱动世界模型连续推演 H 步。
  条件 A（无校准）：纯自回归，误差逐步累积。
  条件 B（每 K 步校准）：每推演 K 步，把模型状态拉回真实观测状态。
对照真实轨迹位置，输出逐 horizon 误差曲线，证明 B 的误差被压住。

用法：python eval/calibration.py --horizon 12 --calib-every 3
产出：eval/calibration_v2.csv + figures/calibration_v2.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.dynamics import DynamicsNet, build_dynamics_features, predict_batch, state_features  # noqa: E402


def make_x(grid, pos, dirn, target, action):
    x = np.zeros(65, dtype=np.float32)
    x[:62] = state_features(grid, pos, dirn, target)
    x[62 + int(action)] = 1.0
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--calib-every", type=int, default=3)
    ap.add_argument("--version", default="v2")
    args = ap.parse_args()
    H, K, ver = args.horizon, args.calib_every, args.version

    d = np.load(ROOT / "data" / f"test_{ver}.npz", allow_pickle=True)
    te = build_dynamics_features({k: d[k] for k in d.files})
    ck = torch.load(ROOT / "checkpoints" / f"dynamics_{ver}.pt", weights_only=False)
    model = DynamicsNet(); model.load_state_dict(ck["state"]); model.eval()

    n = len(te["x"]); ep, t = te["episode_id"], te["t"]
    realized_pos = te["pos"] + te["delta"]
    realized_dir = te["next_dir"]
    idx = np.array([i for i in range(n)
                    if i + H < n and ep[i + H] == ep[i] and t[i + H] == t[i] + H])
    acts = np.stack([te["action"][i:i + H] for i in idx])
    grids = te["grid"][idx]; targets = te["target"][idx]
    m = len(idx)

    errA = np.zeros((H, m)); errB = np.zeros((H, m))
    mpA = te["pos"][idx].astype(np.float32).copy(); mdA = te["dir"][idx].astype(np.int64).copy()
    mpB = mpA.copy(); mdB = mdA.copy()

    for s in range(H):
        # 条件 A
        xsA = np.stack([make_x(grids[j], mpA[j], int(mdA[j]), targets[j], acts[j, s]) for j in range(m)])
        pdA, _, pnA = predict_batch(model, xsA); mpA = mpA + pdA; mdA = pnA
        # 条件 B
        xsB = np.stack([make_x(grids[j], mpB[j], int(mdB[j]), targets[j], acts[j, s]) for j in range(m)])
        pdB, _, pnB = predict_batch(model, xsB); mpB = mpB + pdB; mdB = pnB
        # 先测量本步预测误差（校准前），再决定是否重置——避免校准步误差被人为抹零
        true_pos = realized_pos[idx + s].astype(np.float32)
        errA[s] = np.abs(mpA - true_pos).mean(1)
        errB[s] = np.abs(mpB - true_pos).mean(1)
        # 每 K 步校准：把状态拉回真实观测，供下一步使用
        if (s + 1) % K == 0:
            mpB = realized_pos[idx + s].astype(np.float32).copy()
            mdB = realized_dir[idx + s].astype(np.int64).copy()

    rows = [[s + 1, round(float(errA[s].mean()), 4), round(float(errB[s].mean()), 4)] for s in range(H)]
    out = ROOT / "eval" / f"calibration_{ver}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["horizon", "err_no_calib", "err_calib"]); w.writerows(rows)

    meanA = float(errA.mean()); meanB = float(errB.mean())
    maxA = float(errA.mean(1).max()); maxB = float(errB.mean(1).max())
    print(f"样本数={m}  horizon={H}  每{K}步校准")
    print(f"{'步':>3}{'无校准':>10}{'有校准':>10}")
    for r in rows:
        print(f"{r[0]:>3}{r[1]:>10.4f}{r[2]:>10.4f}")
    print(f"\n全程平均误差：无校准 {meanA:.4f} → 有校准 {meanB:.4f} (降 {1 - meanB / meanA:.0%})")
    print(f"峰值误差：    无校准 {maxA:.4f} → 有校准 {maxB:.4f} (降 {1 - maxB / maxA:.0%})")
    print("已写出：", out)

    # 出图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
    ax.plot(hs, [r[1] for r in rows], "o-", color="#c0392b", label=f"无校准（误差累积）")
    ax.plot(hs, [r[2] for r in rows], "s-", color="#27ae60", label=f"每 {K} 步滚动校准")
    for s in range(K - 1, H, K):
        ax.axvline(s + 1, color="#27ae60", ls=":", alpha=0.3)
    ax.set_xlabel("推演步数"); ax.set_ylabel("平均位置误差（格）")
    ax.set_title(f"滚动校准抑制漂移（随机环境 test_{ver}，n={m}）")
    ax.legend(fontsize=10); ax.grid(alpha=0.3)
    fig.tight_layout()
    fout = ROOT / "figures" / f"calibration_{ver}.png"
    fig.savefig(fout, bbox_inches="tight")
    print("已出图：", fout)


if __name__ == "__main__":
    main()
