"""共享特征与规则基线（cyber-wm 独立实现，尺寸无关，只用观测者可见字段）。

feat(obs) -> float32[FEAT_DIM]：
  0-4   当前主机状态 (vuln,patched,compromised,priv/2,isolated)
  5-9   目标主机状态
  10    图距离/10（不可达=1）   11 距离==0
  12    alerts/阈               13 alerts>=阈-1
  14-17 全网 vuln/compromised/patched/isolated 比例
  18    当前度/6                19 未封禁邻居/6      20 当前封禁边比例
  21-25 一跳环平均主机状态      26-30 二跳环平均主机状态
  31-32 一跳/二跳环大小/6       33 目标在一跳环       34 目标在二跳环
不含智能体内部知识 known_vuln（观测者不可见，防泄漏）。
"""

from __future__ import annotations

import numpy as np

from envs.net import (A_EXPLOIT, A_LATERAL, A_PRIVESC, A_EXFIL,
                      H_VULN, H_PATCHED, H_COMPROMISED, H_PRIV, H_ISOLATED,
                      graph_dist)

FEAT_DIM = 35
HIST_K = 8
N_ACT = 7
ALERT_TH = 3


def _host5(host, i):
    h = host[i].astype(np.float32)
    return np.array([h[H_VULN], h[H_PATCHED], h[H_COMPROMISED],
                     h[H_PRIV] / 2.0, h[H_ISOLATED]], np.float32)


def feat(obs: dict) -> np.ndarray:
    adj, host, blocked = obs["adj"], obs["host"], obs["blocked"]
    p, tg = int(obs["pos"]), int(obs["target"])
    n = adj.shape[0]
    d = graph_dist(adj, p, tg, blocked)
    dn = 1.0 if d is None else min(d, 10) / 10.0
    nbr = np.nonzero(adj[p])[0]
    unblocked = [q for q in nbr if not blocked[p, q]]
    ring1 = np.array(unblocked, int)
    ring2 = np.array(sorted({int(q) for q in nbr for q in np.nonzero(adj[q])[0]
                             if q != p and q not in ring1}), int)
    f = np.zeros(FEAT_DIM, np.float32)
    f[0:5] = _host5(host, p)
    f[5:10] = _host5(host, tg)
    f[10] = dn
    f[11] = 1.0 if d == 0 else 0.0
    al = int(obs["alerts"])
    f[12] = al / ALERT_TH
    f[13] = 1.0 if al >= ALERT_TH - 1 else 0.0
    f[14] = host[:, H_VULN].mean()
    f[15] = host[:, H_COMPROMISED].mean()
    f[16] = host[:, H_PATCHED].mean()
    f[17] = host[:, H_ISOLATED].mean()
    f[18] = len(nbr) / 6.0
    f[19] = len(unblocked) / 6.0
    f[20] = 1.0 - len(unblocked) / max(len(nbr), 1)
    if len(ring1):
        f[21:26] = np.stack([_host5(host, q) for q in ring1]).mean(0)
    if len(ring2):
        f[26:31] = np.stack([_host5(host, q) for q in ring2]).mean(0)
    f[31] = len(ring1) / 6.0
    f[32] = len(ring2) / 6.0
    f[33] = 1.0 if tg in ring1 else 0.0
    f[34] = 1.0 if tg in ring2 else 0.0
    return f


def rule_pb(obs: dict) -> int:
    """免训练规则基线1：剧本式（有漏洞才利用→横移→提权→外传），不用内部知识。"""
    p, tg = int(obs["pos"]), int(obs["target"])
    h = obs["host"][p]
    if h[H_VULN] and not h[H_PATCHED] and not h[H_COMPROMISED]:
        return A_EXPLOIT
    if p != tg:
        return A_LATERAL
    if h[H_PRIV] < 2:
        return A_PRIVESC
    return A_EXFIL


def rule_gr(obs: dict) -> int:
    """免训练规则基线2：贪心冲目标（先横移→利用→提权→外传）。"""
    p, tg = int(obs["pos"]), int(obs["target"])
    h = obs["host"][p]
    if p != tg:
        return A_LATERAL
    if not h[H_COMPROMISED]:
        return A_EXPLOIT
    if h[H_PRIV] < 2:
        return A_PRIVESC
    return A_EXFIL


def hstat(history, hist_pb, hist_gr) -> np.ndarray:
    """历史与两条规则在过去各步的一致率 + 历史覆盖率（3 维）。"""
    m = (history >= 0) & (hist_pb >= 0)
    s = np.zeros(3, np.float32)
    if m.sum() > 0:
        s[0] = (history[m] == hist_pb[m]).mean()
        s[1] = (history[m] == hist_gr[m]).mean()
    s[2] = (history >= 0).sum() / HIST_K
    return s


def obs_from_rec(rec, i) -> dict:
    """从 npz 单条记录重建观测字典。"""
    return {
        "adj": rec["adj"][i], "host": rec["host"][i], "blocked": rec["blocked"][i],
        "obs_mask": rec["obs_mask"][i], "pos": rec["pos"][i], "target": rec["target"][i],
        "alerts": rec["alerts"][i], "history": rec["history"][i],
    }


def next_obs_from_rec(rec, i) -> dict:
    o = obs_from_rec(rec, i)
    o["host"] = rec["next_host"][i]
    o["blocked"] = rec["next_blocked"][i]
    o["pos"] = rec["next_pos"][i]
    o["alerts"] = rec["next_alerts"][i]
    return o