"""意图预测模型：观测(状态 + 历史动作) → 下一步动作概率分布。

设计原则（对应 docs/000-问题定义.md 与规则基线的发现）：
- 真正的难点是**策略识别**：同一状态下，shortest/greedy/careless/explorer
  会选不同动作，必须从历史动作序列推断"它是哪类策略"。
- 因此显式提供两个免训练提示特征：BFS 建议动作、贪心建议动作。
  模型的任务不是重新发明寻路，而是判断"该信哪个提示、信多少"。
  （README 借鉴清单里必须写明这一点。）
- 所有特征尺寸无关（相对坐标 + 局部窗口），支持 9×9 训练 → 11×11 测试。
- 消融开关 use_history=False：去掉历史输入，验证策略识别的价值。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from envs.maze import ACTION_FORWARD, ACTION_LEFT, ACTION_RIGHT, DIRS, bfs_path  # noqa: E402

HIST_K = 8
PATCH_R = 2  # 5×5 局部窗口


# ---------------- 特征工程（尺寸无关） ----------------
def _bfs_hint(grid, pos, dirn, target):
    path = bfs_path(grid, tuple(pos), tuple(target))
    if not path or len(path) < 2:
        return ACTION_LEFT, 0.0, 0.0
    nxt = path[1]
    for d in range(4):
        if (pos[0] + DIRS[d][0], pos[1] + DIRS[d][1]) == nxt:
            break
    left = (dirn - d) % 4
    right = (d - dirn) % 4
    if d == dirn:
        act = ACTION_FORWARD
    elif left == right:
        act = ACTION_LEFT  # 确定性平局偏左；平局的不确定性交给模型学
    else:
        act = ACTION_LEFT if left < right else ACTION_RIGHT
    return act, 1.0, len(path) - 1


def _greedy_hint(grid, pos, dirn, target):
    """复现贪心策略的决策逻辑（确定性版，平局偏左）。"""
    n = grid.shape[0]
    dr, dc = target[0] - pos[0], target[1] - pos[1]
    want = None
    if abs(dr) >= abs(dc) and dr != 0:
        want = 2 if dr > 0 else 0
    elif dc != 0:
        want = 1 if dc > 0 else 3
    if want is None:
        return ACTION_FORWARD

    def blocked(d):
        r, c = pos[0] + DIRS[d][0], pos[1] + DIRS[d][1]
        return not (0 <= r < n and 0 <= c < n) or grid[r, c] == 1

    for d in (want, (want + 1) % 4, (want - 1) % 4):
        if not blocked(d):
            if d == dirn:
                return ACTION_FORWARD
            left, right = (dirn - d) % 4, (d - dirn) % 4
            if left == right:
                return ACTION_LEFT
            return ACTION_LEFT if left < right else ACTION_RIGHT
    return ACTION_FORWARD


def build_features(d: dict) -> dict:
    n = len(d["action"])
    # 先算全体样本的两个提示动作（后面历史一致率要用）
    bfs_acts = np.zeros(n, dtype=np.int64)
    grd_acts = np.zeros(n, dtype=np.int64)
    base = []
    for i in range(n):
        grid = d["grid"][i]
        pos = tuple(int(v) for v in d["agent_pos"][i])
        dirn = int(d["agent_dir"][i])
        target = tuple(int(v) for v in d["target_pos"][i])
        size = grid.shape[0]

        bfs_act, has_path, plen = _bfs_hint(grid, pos, dirn, target)
        grd_act = _greedy_hint(grid, pos, dirn, target)
        bfs_acts[i], grd_acts[i] = bfs_act, grd_act

        onehot = lambda a, k=3: np.eye(k, dtype=np.float32)[a]
        adj = np.array(
            [0.0 if (0 <= pos[0] + dr < size and 0 <= pos[1] + dc < size
                     and grid[pos[0] + dr, pos[1] + dc] == 0) else 1.0
             for dr, dc in DIRS], dtype=np.float32)

        patch = np.ones((2 * PATCH_R + 1, 2 * PATCH_R + 1), dtype=np.float32)
        goalp = np.zeros_like(patch)
        for a in range(-PATCH_R, PATCH_R + 1):
            for b in range(-PATCH_R, PATCH_R + 1):
                r, c = pos[0] + a, pos[1] + b
                if 0 <= r < size and 0 <= c < size:
                    patch[a + PATCH_R, b + PATCH_R] = grid[r, c]
                    if (r, c) == target:
                        goalp[a + PATCH_R, b + PATCH_R] = 1.0

        dr_n = (target[0] - pos[0]) / size
        dc_n = (target[1] - pos[1]) / size
        dist_n = (abs(target[0] - pos[0]) + abs(target[1] - pos[1])) / size

        vec = np.concatenate([
            onehot(bfs_act), onehot(grd_act), adj, onehot(dirn, 4),
            [dr_n, dc_n, dist_n, size / 16.0, has_path, plen / (2 * size)],
            patch.ravel(), goalp.ravel(),
        ]).astype(np.float32)
        base.append(vec)

    # 历史一致率：观测者回看本回合已发生的 (状态,动作)，统计与两个提示的吻合度。
    # 这是策略识别的显式信号：shortest≈1.0 / careless≈0.8 / explorer≈0.3。
    # 属于历史派生特征，消融(use_history=False)时必须一并去掉。
    hstat = np.zeros((n, 3), dtype=np.float32)
    y = d["action"].astype(np.int64)
    ep = d["episode_id"]
    t_arr = d["t"]
    for i in range(n):
        t = int(t_arr[i])
        if t <= 1:
            continue  # 无历史，保持 0（第三维 n_valid=0 标记缺失）
        lo = i - (t - 1)
        assert ep[lo] == ep[i]
        past_y = y[lo:i]
        k = min(len(past_y), HIST_K)
        past_y = past_y[-k:]
        bm = float((past_y == bfs_acts[i - k:i]).mean())
        gm = float((past_y == grd_acts[i - k:i]).mean())
        hstat[i] = (bm, gm, k / HIST_K)

    hists = d["history"].astype(np.int64) + 1  # -1(pad)→0, 动作0..2→1..3
    return {
        "x": np.stack(base),
        "hstat": hstat,
        "hist": hists,
        "y": y,
        "style": d["style"],
    }


# ---------------- 模型 ----------------
class IntentNet(nn.Module):
    def __init__(self, feat_dim: int, use_history: bool = True, hidden: int = 32):
        super().__init__()
        self.use_history = use_history
        if use_history:
            self.emb = nn.Embedding(4, 8, padding_idx=0)
            self.gru = nn.GRU(8, hidden, batch_first=True)
        in_dim = feat_dim + (hidden + 3 if use_history else 0)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, x, hist, hstat):
        if self.use_history:
            e = self.emb(hist)
            _, h = self.gru(e)
            x = torch.cat([x, h[-1], hstat], dim=-1)
        return self.mlp(x)


@torch.no_grad()
def predict_proba(model: IntentNet, feat: dict, device="cpu", bs=1024) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(feat["x"]), bs):
        x = torch.from_numpy(feat["x"][i:i + bs]).to(device)
        h = torch.from_numpy(feat["hist"][i:i + bs]).to(device)
        hs = torch.from_numpy(feat["hstat"][i:i + bs]).to(device)
        outs.append(torch.softmax(model(x, h, hs), dim=-1).cpu().numpy())
    return np.concatenate(outs)
