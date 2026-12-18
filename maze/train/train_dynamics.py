"""训练动力学世界模型 + 多步推演误差评估（含解析真值对照）。

用法：python train/train_dynamics.py
产出：
  checkpoints/dynamics_v2.pt
  eval/dynamics_v2_single.csv   单步指标（按风格）
  eval/dynamics_v2_rollout.csv  多步推演误差曲线（2/4/6 步，模型 vs 解析真值）
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.dynamics import (  # noqa: E402
    DynamicsNet, build_dynamics_features, oracle_step, predict_batch, state_features,
)

SEED = 2026
EPOCHS = 80
PATIENCE = 12
BS = 256
LR = 1e-3
STYLES = ("shortest", "greedy", "careless", "explorer")


def load(split):
    d = np.load(ROOT / "data" / f"{split}.npz", allow_pickle=True)
    return build_dynamics_features({k: d[k] for k in d.files})


def make_x(grid, pos, dirn, target, action):
    x = np.zeros(65, dtype=np.float32)
    x[:62] = state_features(grid, pos, dirn, target)
    x[62 + int(action)] = 1.0
    return x


def train_model(tr, va):
    torch.manual_seed(SEED)
    model = DynamicsNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    mse, bce, ce = nn.MSELoss(), nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()

    xt = torch.from_numpy(tr["x"]); dt = torch.from_numpy(tr["delta"])
    ct = torch.from_numpy(tr["collision"]); nt = torch.from_numpy(tr["next_dir"])
    xv = torch.from_numpy(va["x"]); dv = torch.from_numpy(va["delta"])
    cv = torch.from_numpy(va["collision"]); nv = torch.from_numpy(va["next_dir"])

    def loss_of(x, d, c, n):
        pd, pc, pn = model(x)
        return mse(pd, d) + 0.5 * bce(pc, c) + 0.2 * ce(pn, n)

    best, best_state, bad = float("inf"), None, 0
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), BS):
            idx = perm[i:i + BS]
            opt.zero_grad()
            loss_of(xt[idx], dt[idx], ct[idx], nt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss_of(xv, dv, cv, nv))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    ck = ROOT / "checkpoints" / "dynamics_v2.pt"
    ck.parent.mkdir(exist_ok=True)
    torch.save({"state": best_state}, ck)
    print(f"[dynamics] epochs={ep + 1} best_val={best:.5f} time={time.time() - t0:.1f}s")
    return model


def single_step(model, te):
    pd, pc, pn = predict_batch(model, te["x"])
    pred_next = te["pos"] + np.round(pd)
    true_next = te["pos"] + te["delta"]
    rows = []
    for style in STYLES + ("ALL",):
        m = np.ones(len(te["x"]), bool) if style == "ALL" else (te["style"] == style)
        pos_acc = float((pred_next[m] == true_next[m]).all(1).mean())
        mse = float(((pd[m] - te["delta"][m]) ** 2).mean())
        coll_acc = float(((pc[m] > 0.5) == (te["collision"][m] > 0.5)).mean())
        dir_acc = float((pn[m] == te["next_dir"][m]).mean())
        rows.append([style, int(m.sum()), round(pos_acc, 4), round(mse, 5),
                     round(coll_acc, 4), round(dir_acc, 4)])
    return rows


def multistep(model, te, horizons=(2, 4, 6)):
    """从每个真实状态出发，用真实动作序列喂模型连续推演 h 步，
    对比模型预测位置与**真实轨迹位置**（含环境失滑噪声）的偏差。
    这是纯动力学漂移（不含意图预测误差）。按步批量前向。"""
    n = len(te["x"])
    ep, t = te["episode_id"], te["t"]
    realized_next = te["pos"] + te["delta"]  # row i 执行动作后的真实位置
    rows = []
    for h in horizons:
        idx = np.array([i for i in range(n)
                        if i + h < n and ep[i + h] == ep[i] and t[i + h] == t[i] + h])
        acts = np.stack([te["action"][i:i + h] for i in idx])  # (m, h)
        grids = te["grid"][idx]; targets = te["target"][idx]
        mp = te["pos"][idx].astype(np.float32).copy()
        md = te["dir"][idx].astype(np.int64).copy()
        for s in range(h):
            xs = np.stack([make_x(grids[j], mp[j], int(md[j]), targets[j], acts[j, s])
                           for j in range(len(idx))])
            pd, _, pn = predict_batch(model, xs)
            mp = mp + pd
            md = pn
        true_pos = realized_next[idx + h - 1].astype(np.float32)
        err = np.abs(mp - true_pos).mean(1)
        cell = (np.round(mp) == true_pos).all(1)
        rows.append([h, len(idx), round(float(err.mean()), 4), round(float(cell.mean()), 4)])
    return rows


def main():
    tr, va, te = load("train_v2"), load("val_v2"), load("test_v2")
    model = train_model(tr, va)

    srows = single_step(model, te)
    print("\n单步指标（test_v2）：")
    print(f"{'style':<10}{'位置准确':>9}{'增量MSE':>10}{'碰撞准确':>9}{'朝向准确':>9}")
    for r in srows:
        print(f"{r[0]:<10}{r[2]:>9.1%}{r[3]:>10.5f}{r[4]:>9.1%}{r[5]:>9.1%}")
    with open(ROOT / "eval" / "dynamics_v2_single.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["style", "n", "pos_acc", "delta_mse", "coll_acc", "dir_acc"]); w.writerows(srows)

    mrows = multistep(model, te)
    print("\n多步推演（模型 vs 真实轨迹，test_v2）：")
    print(f"{'步数':>4}{'样本':>7}{'平均位置误差':>13}{'格点命中率':>11}")
    for r in mrows:
        print(f"{r[0]:>4}{r[1]:>7}{r[2]:>13.4f}{r[3]:>11.1%}")
    with open(ROOT / "eval" / "dynamics_v2_rollout.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["horizon", "n", "mean_abs_err", "cell_acc"]); w.writerows(mrows)
    print("\n已写出 single/rollout 两张 csv")


if __name__ == "__main__":
    main()
