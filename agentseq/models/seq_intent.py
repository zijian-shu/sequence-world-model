"""真实 Agent 轨迹上的行为序列意图模型：工具调用历史 + 当前步特征 -> 下一步工具概率分布。

和 maze/cyber 的 IntentNet 同一个思路（显式历史 + 小模型，无预训练语言模型），
只是把状态换成「工具调用序列」：
  - 输入：最近 K=8 步的工具 id（embedding + GRU）、当前步的数值特征（domain、t、已见工具数等）；
  - 输出：71 个工具上的概率分布（按 domain 的可用工具集做掩码，模拟 Agent 只被提供本套件工具）；
  - 可叠加 task 特征（user prompt 的 64 维 hashed bag-of-words）做对照：只看行为序列 vs 知道任务文本。

特征全部是「决策时可得」的：预测 t 步工具时，只用 t-1 步及以前的工具/观测统计量。
"""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
HIST_K = 8
HASH_DIM = 64
DOMAINS = ("banking", "slack", "travel", "workspace")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def load_frames():
    trajs = pd.read_csv(ROOT / "data" / "trajs.csv")
    steps = pd.read_csv(ROOT / "data" / "steps.csv")
    with open(ROOT / "data" / "vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    return trajs, steps, vocab


def _task_bow(text: str) -> np.ndarray:
    v = np.zeros(HASH_DIM, dtype=np.float32)
    for tok in TOKEN_RE.findall(str(text).lower()):
        if len(tok) < 3:
            continue
        v[zlib.crc32(tok.encode()) % HASH_DIM] += 1.0
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def build_arrays(trajs: pd.DataFrame, steps: pd.DataFrame, vocab: dict) -> dict:
    """把 steps.csv 展开成张量数组；行序与 steps 一致。"""
    n_tools = len(vocab["tools"])
    dom_id = {d: i for i, d in enumerate(vocab["domains"])}
    traj_dom = dict(zip(trajs["traj_id"], trajs["domain"]))
    traj_task = dict(zip(trajs["traj_id"], trajs["user_task"]))

    # domain 可用工具集（AgentDojo 套件给 Agent 的工具清单，是环境的静态属性）
    dom_mask = np.zeros((len(vocab["domains"]), n_tools), dtype=bool)
    for tid, d in zip(steps["tool_id"], steps["domain"]):
        dom_mask[dom_id[d], int(tid)] = True

    n = len(steps)
    feat_dim = 4 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1  # 12
    x = np.zeros((n, feat_dim), dtype=np.float32)
    hist = np.full((n, HIST_K), n_tools, dtype=np.int64)  # n_tools = padding id
    task = np.zeros((n, HASH_DIM), dtype=np.float32)
    task_cache = {}

    tid_arr = steps["tool_id"].to_numpy(np.int64)
    dom_arr = steps["domain"].to_numpy()
    split_arr = steps["split"].to_numpy()
    cfg_arr = steps["cfg"].to_numpy()
    cat_arr = steps["category"].to_numpy()
    lab_arr = steps["label"].to_numpy()
    t_arr = steps["t"].to_numpy(np.int64)
    traj_arr = steps["traj_id"].to_numpy()
    obs_loglen = steps["obs_loglen"].to_numpy(np.float32)
    obs_err = steps["obs_err"].to_numpy(np.float32)
    arg_nargs = steps["arg_nargs"].to_numpy(np.float32)
    arg_url = steps["arg_has_url"].to_numpy(np.float32)

    # 按轨迹切块（steps.csv 是按 cfg -> 轨迹 -> t 顺序写出的，连续）
    idx = 0
    while idx < n:
        j = idx
        key = traj_arr[idx]
        while j < n and traj_arr[j] == key:
            j += 1
        seg = slice(idx, j)
        d = dom_id[traj_dom[key]]
        if key not in task_cache:
            task_cache[key] = _task_bow(traj_task[key])
        task[seg] = task_cache[key]
        seen = set()
        streak = 0
        prev_tool = -1
        for k in range(idx, j):
            t = int(t_arr[k])
            oh = np.zeros(4, dtype=np.float32)
            oh[d] = 1.0
            n_distinct = len(seen) / 10.0
            rep = min(streak, 5) / 5.0
            if t == 0:
                pl, pe, pn, pu = 0.0, 0.0, 0.0, 0.0
            else:
                pl, pe, pn, pu = obs_loglen[k - 1] / 10.0, obs_err[k - 1], arg_nargs[k - 1] / 5.0, arg_url[k - 1]
            x[k] = np.concatenate([
                oh,
                [min(t, 10) / 10.0, float(t == 0), n_distinct, rep, pl, pe, pn, pu],
            ])
            if t > 0:
                kk = min(t, HIST_K)
                hist[k, HIST_K - kk:] = tid_arr[k - kk:k]
            seen.add(int(tid_arr[k]))
            streak = streak + 1 if int(tid_arr[k]) == prev_tool else 1
            prev_tool = int(tid_arr[k])
        idx = j

    dom_idx = np.array([dom_id[d] for d in dom_arr], dtype=np.int64)
    return {
        "x": x,
        "hist": hist,
        "task": task,
        "y": tid_arr,
        "dom": dom_idx,
        "mask": dom_mask[dom_idx],          # [N, n_tools] 每行本 domain 可用工具
        "split": split_arr,
        "cfg": cfg_arr,
        "category": cat_arr,
        "label": lab_arr,
        "t": t_arr,
        "traj_id": traj_arr,
        "n_tools": n_tools,
        "dom_mask": dom_mask,
        "domains": vocab["domains"],
    }


def subset(arrs: dict, sel) -> dict:
    """按样本索引 sel 切一份数组字典；非样本级字段原样保留。"""
    n = len(arrs["y"])
    out = {}
    for k, v in arrs.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n:
            out[k] = v[sel]
        else:
            out[k] = v
    return out


class SeqIntentNet(nn.Module):
    def __init__(self, n_tools: int, feat_dim: int, use_history: bool = True,
                 task_dim: int = 0, hidden: int = 48, emb: int = 16):
        super().__init__()
        self.use_history = use_history
        self.task_dim = task_dim
        if use_history:
            self.emb = nn.Embedding(n_tools + 1, emb, padding_idx=n_tools)
            self.gru = nn.GRU(emb, hidden, batch_first=True)
        in_dim = feat_dim + (hidden if use_history else 0) + task_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, n_tools),
        )

    def forward(self, x, hist, task=None):
        parts = [x]
        if self.use_history:
            e = self.emb(hist)
            _, h = self.gru(e)
            parts.append(h[-1])
        if self.task_dim > 0 and task is not None:
            parts.append(task)
        return self.mlp(torch.cat(parts, dim=-1))


@torch.no_grad()
def predict_proba(model: SeqIntentNet, a: dict, idx=None, bs: int = 1024) -> np.ndarray:
    """返回 [len, n_tools] 概率，已按 domain 工具集掩码。"""
    model.eval()
    n = len(a["y"]) if idx is None else len(idx)
    outs = []
    for i in range(0, n, bs):
        sl = slice(i, i + bs) if idx is None else idx[i:i + bs]
        x = torch.from_numpy(a["x"][sl])
        h = torch.from_numpy(a["hist"][sl])
        tk = torch.from_numpy(a["task"][sl]) if model.task_dim > 0 else None
        logits = model(x, h, tk)
        m = torch.from_numpy(a["mask"][sl])
        logits = logits.masked_fill(~m, -1e4)
        outs.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(outs)


def load_model(path: Path, n_tools: int) -> SeqIntentNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = SeqIntentNet(n_tools, ck["feat_dim"], use_history=ck["use_history"],
                         task_dim=ck.get("task_dim", 0))
    model.load_state_dict(ck["state"])
    model.eval()
    return model
