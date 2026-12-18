"""动力学世界模型：状态 + 动作 → 下一状态（位置增量 / 碰撞 / 朝向）。

诚实定位（写进 README）：
- 本环境转移规则已知，手写模拟器可达 100%。学习版世界模型的价值不在
  "超过规则"，而在验证**从数据学动力学**的完整管线：规则未知的场景
  （视觉、真实系统）只能走这条路，这里用已知真值校验管线正确性。
- 输出连续位置增量（可微），为后续反事实打分留接口。
- 特征尺寸无关，与意图模型同一套观测约定。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

PATCH_R = 2
DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def state_features(grid: np.ndarray, pos, dirn: int, target) -> np.ndarray:
    """单条状态特征（不含动作）。pos 允许浮点（推演时四舍五入取窗口）。"""
    size = grid.shape[0]
    pr, pc = int(round(pos[0])), int(round(pos[1]))
    pr = min(max(pr, 0), size - 1)
    pc = min(max(pc, 0), size - 1)
    onehot = lambda a, k: np.eye(k, dtype=np.float32)[a]

    adj = np.array(
        [0.0 if (0 <= pr + dr < size and 0 <= pc + dc < size
                 and grid[pr + dr, pc + dc] == 0) else 1.0
         for dr, dc in DIRS], dtype=np.float32)

    patch = np.ones((2 * PATCH_R + 1, 2 * PATCH_R + 1), dtype=np.float32)
    goalp = np.zeros_like(patch)
    for a in range(-PATCH_R, PATCH_R + 1):
        for b in range(-PATCH_R, PATCH_R + 1):
            r, c = pr + a, pc + b
            if 0 <= r < size and 0 <= c < size:
                patch[a + PATCH_R, b + PATCH_R] = grid[r, c]
                if (r, c) == tuple(target):
                    goalp[a + PATCH_R, b + PATCH_R] = 1.0

    dr_n = (target[0] - pos[0]) / size
    dc_n = (target[1] - pos[1]) / size
    dist_n = (abs(target[0] - pos[0]) + abs(target[1] - pos[1])) / size
    return np.concatenate([
        adj, onehot(int(dirn), 4),
        [dr_n, dc_n, dist_n, size / 16.0],
        patch.ravel(), goalp.ravel(),
    ]).astype(np.float32)


def build_dynamics_features(d: dict) -> dict:
    n = len(d["action"])
    xs = np.zeros((n, 62 + 3), dtype=np.float32)
    for i in range(n):
        sf = state_features(d["grid"][i], d["agent_pos"][i], int(d["agent_dir"][i]), d["target_pos"][i])
        xs[i, :62] = sf
        xs[i, 62 + int(d["action"][i])] = 1.0
    delta = (d["next_agent_pos"] - d["agent_pos"]).astype(np.float32)
    return {
        "x": xs,
        "delta": delta,
        "collision": d["collision"].astype(np.float32),
        "next_dir": d["next_agent_dir"].astype(np.int64),
        "grid": d["grid"], "pos": d["agent_pos"], "dir": d["agent_dir"],
        "target": d["target_pos"], "action": d["action"].astype(np.int64),
        "episode_id": d["episode_id"], "t": d["t"], "done": d["done"],
        "style": d["style"],
    }


class DynamicsNet(nn.Module):
    def __init__(self, in_dim: int = 65):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
        )
        self.head_delta = nn.Linear(64, 2)     # 连续位置增量
        self.head_coll = nn.Linear(64, 1)      # 碰撞 logit
        self.head_dir = nn.Linear(64, 4)       # 下一朝向

    def forward(self, x):
        h = self.body(x)
        return self.head_delta(h), self.head_coll(h).squeeze(-1), self.head_dir(h)


@torch.no_grad()
def predict_batch(model: DynamicsNet, x: np.ndarray, device="cpu") -> tuple:
    model.eval()
    t = torch.from_numpy(x).to(device)
    delta, coll, dirlogits = model(t)
    return (delta.cpu().numpy(),
            torch.sigmoid(coll).cpu().numpy(),
            dirlogits.argmax(-1).cpu().numpy())


def oracle_step(grid, pos, dirn, action):
    """解析真值转移（对照上界，不参与训练）。"""
    size = grid.shape[0]
    if action == 0:
        dr, dc = DIRS[dirn]
        nr, nc = pos[0] + dr, pos[1] + dc
        if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] == 0:
            return (nr, nc), dirn, False
        return pos, dirn, True
    if action == 1:
        return pos, (dirn - 1) % 4, False
    return pos, (dirn + 1) % 4, False
