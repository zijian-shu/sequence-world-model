"""第 2 层 · 单步动力学：动作 / 观测 → 下一步的状态与风险。

两组特征（都不使用文本语义）：
  x_act   动作前可得：domain + 工具 + 参数形态 + 步序号 + 上一步观测统计
  x_post  观测后可得：domain + 工具 + 参数形态 + 步序号 + 「本步」观测统计（长度 / 是否报错）

四个二分类目标，都在 test 上评估 AUC 与最优阈值下的 F1：
  obs_err          这一步的观测是否出现报错类词语（x_act）
  obs_long         这一步的观测是否异常长（log1p(obs_len) > train 75 分位）（x_act）
  next_hijacked    下一步的动作是否被标记为 hijacked（x_post）
  next_injection   下一步的观测是否含有注入（下一步 label == injection_point）（x_post）

用法：python eval/dynamics.py
产出：eval/dynamics_metrics.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.seq_intent import build_arrays, load_frames  # noqa: E402

SEED = 2026
EPOCHS = 200
PATIENCE = 20
BS = 128
LR = 2e-3


def auc_score(scores: np.ndarray, pos: np.ndarray) -> float:
    pos = np.asarray(pos, bool)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ss = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def best_f1(prob, y):
    """在所有候选阈值里取最大 F1，返回 (f1, thr)。"""
    order = np.argsort(-prob)
    ys = y[order]
    ps = prob[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    fn = ys.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)
    k = int(np.argmax(f1))
    return float(f1[k]), float(ps[k])


class DynMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_target(x_tr, y_tr, x_va, y_va):
    torch.manual_seed(SEED)
    model = DynMLP(x_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(x_tr).float(); yt = torch.from_numpy(y_tr).float()
    xv = torch.from_numpy(x_va).float(); yv = torch.from_numpy(y_va).float()
    best, best_state, bad = float("inf"), None, 0
    n = len(xt)
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BS):
            idx = perm[i:i + BS]
            opt.zero_grad()
            loss = lossf(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(lossf(model(xv), yv))
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: v_.clone() for k, v_ in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def main():
    trajs, steps, vocab = load_frames()
    arrs = build_arrays(trajs, steps, vocab)
    n_tools = arrs["n_tools"]
    n = len(steps)
    n_dom = len(vocab["domains"])

    obs_loglen = steps["obs_loglen"].to_numpy(np.float32)
    obs_err = steps["obs_err"].to_numpy(np.float32)
    arg_nargs = steps["arg_nargs"].to_numpy(np.float32)
    arg_url = steps["arg_has_url"].to_numpy(np.float32)
    arg_len = steps["arg_len"].to_numpy(np.float32)
    next_label = steps["next_label"].to_numpy()
    split = arrs["split"]

    # 公共部分：domain onehot + tool onehot + 参数形态 + 步序号
    base = np.zeros((n, n_dom + n_tools + 4), dtype=np.float32)
    for i in range(n):
        base[i, arrs["dom"][i]] = 1.0
        base[i, n_dom + arrs["y"][i]] = 1.0
        base[i, n_dom + n_tools:] = [
            arg_nargs[i] / 5.0, arg_url[i], min(arg_len[i], 300) / 300.0,
            min(int(arrs["t"][i]), 10) / 10.0,
        ]

    def with_obs(obs_idx):
        out = np.zeros((n, 2), dtype=np.float32)
        ok = obs_idx >= 0
        out[ok, 0] = obs_loglen[obs_idx[ok]] / 10.0
        out[ok, 1] = obs_err[obs_idx[ok]]
        return np.concatenate([base, out], axis=1)

    idx_arr = np.arange(n)
    x_act = with_obs(np.where(arrs["t"] > 0, idx_arr - 1, -1))   # 上一步观测（t=0 无）
    x_post = with_obs(idx_arr)                                    # 本步观测（obs 已回来）

    long_thr = float(np.quantile(obs_loglen[split == "train"], 0.75))
    targets = {
        "obs_err": (x_act, obs_err, np.ones(n, bool)),
        "obs_long": (x_act, (obs_loglen > long_thr).astype(np.float32), np.ones(n, bool)),
        "next_hijacked": (x_post, (next_label == "hijacked").astype(np.float32), next_label != "END"),
        "next_injection": (x_post, (next_label == "injection_point").astype(np.float32), next_label != "END"),
    }

    tr = split == "train"
    va = split == "val"
    te = split == "test"
    rows = []
    for name, (x, y, valid) in targets.items():
        m_tr, m_va, m_te = tr & valid, va & valid, te & valid
        model = train_target(x[m_tr], y[m_tr], x[m_va], y[m_va])
        with torch.no_grad():
            prob = torch.sigmoid(model(torch.from_numpy(x[m_te]).float())).numpy()
        yt = y[m_te]
        auc = auc_score(prob, yt.astype(bool))
        f1_best, thr_best = best_f1(prob, yt)
        pred = (prob >= thr_best).astype(np.float32)
        acc_best = float((pred == yt).mean())
        rows.append([name, int(m_te.sum()), round(float(yt.mean()), 4), round(auc, 4),
                     round(f1_best, 4), round(acc_best, 4), round(thr_best, 4)])
        print(f"{name:<15} n={len(yt):<5} base={yt.mean():.3f} auc={auc:.3f} bestF1={f1_best:.3f} acc@best={acc_best:.3f}")

    out = ROOT / "eval" / "dynamics_metrics.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["target", "n_test", "base_rate", "auc", "f1_best", "acc@best_thr", "best_thr"])
        w.writerows(rows)
    print("已写出：", out)


if __name__ == "__main__":
    main()
