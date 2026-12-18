"""意图网络（cyber-wm 独立实现）：观测特征 + 历史动作 + 历史-规则一致率 → 7 战术概率。

接口镜像迷宫项目方法论（不共享代码）：forward(x, hist, hstat)。
use_history=False 为去历史消融变体。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from features import FEAT_DIM, HIST_K, N_ACT


class IntentNet(nn.Module):
    def __init__(self, feat_dim: int = FEAT_DIM, use_history: bool = True, hidden: int = 32):
        super().__init__()
        self.use_history = use_history
        self.feat_dim = feat_dim
        self.fx = nn.Linear(feat_dim, hidden)
        if use_history:
            self.fh = nn.Linear(HIST_K * N_ACT, hidden)
            self.fs = nn.Linear(3, hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden * (3 if use_history else 1), hidden), nn.ReLU(),
            nn.Linear(hidden, N_ACT))

    def forward(self, x, hist=None, hstat=None):
        h = torch.relu(self.fx(x))
        if self.use_history:
            oh = torch.nn.functional.one_hot((hist + 1).clamp(min=0), N_ACT + 1)[..., 1:]
            oh = oh.reshape(oh.shape[0], -1).float()
            h = torch.cat([h, torch.relu(self.fh(oh)), torch.relu(self.fs(hstat))], -1)
        return self.head(h)