"""动力学世界模型（cyber-wm 独立实现）：在观测特征空间预测下一状态增量 + 事件概率 + 下一战术。

forward(x, act_oh, hstat) -> (delta[35], detect_logit, success_logit, nextact_logits[7])
特征空间推演避免主机编号随拓扑变化带来的尺寸问题；离散落状态率用特征中的
离散位（11 距离0 / 13 告警近阈 / 33,34 目标环位）核对，口径见 eval/run_eval.py。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from features import FEAT_DIM, N_ACT

IN_DIM = FEAT_DIM + N_ACT + 3


class DynamicsNet(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(IN_DIM, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.delta = nn.Linear(hidden, FEAT_DIM)
        self.detect = nn.Linear(hidden, 1)
        self.success = nn.Linear(hidden, 1)
        self.nextact = nn.Linear(hidden, N_ACT)

    def forward(self, x, act_oh, hstat):
        h = self.body(torch.cat([x, act_oh, hstat], -1))
        return (self.delta(h), self.detect(h).squeeze(-1),
                self.success(h).squeeze(-1), self.nextact(h))

    @torch.no_grad()
    def predict_batch(self, x, act_oh, hstat):
        d, dl, sl, na = self.forward(x, act_oh, hstat)
        return d, torch.sigmoid(dl), torch.sigmoid(sl), na.argmax(-1)