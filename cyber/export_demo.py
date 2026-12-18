"""导出 cyber-wm 演示数据 demo/demo.json（前端只读 JSON，不依赖 Python 运行时）。

与迷宫演示同方法论但独立实现：推演在**符号沙箱**里跑（env.step），故能给出主机节点级轨迹
供网络图渲染；意图由 IntentNet 提供，检测概率由 v2 随机流 MC 估计（R=16，种子固定）。
基线未来 = 数据集真动作序列（不足 H 步按意图 argmax 续推）；反事实 = 第 0 步强制替换动作后按意图 argmax 续推。
"""

from __future__ import annotations

import csv
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from envs.net import NetConfig, NetEnv, v2_config, N_ACTIONS  # noqa: E402
from features import feat, hstat, obs_from_rec, HIST_K  # noqa: E402
from models.intent import IntentNet  # noqa: E402

STYLES = ("scripted", "greedy", "careless", "noisy")
H = 6
MC_R = 16
DEMO_SEED = 20261209


def read_csv(p):
    with open(ROOT / p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clone_env(rec, i, seed):
    n = rec["adj"][i].shape[0]
    cfg = v2_config(NetConfig(n_hosts=n))
    env = NetEnv(cfg)
    env.adj = rec["adj"][i].copy()
    env.host = rec["host"][i].copy()
    env.blocked = rec["blocked"][i].copy()
    env.obs_mask = rec["obs_mask"][i].copy()
    env.known_vuln = np.zeros(n, np.uint8)
    env.pos = int(rec["pos"][i])
    env.target = int(rec["target"][i])
    env.alerts = int(rec["alerts"][i])
    env._history = deque(rec["history"][i].tolist(), maxlen=HIST_K)
    env._t = int(rec["t"][i])
    env._rand_rng = np.random.default_rng(seed)
    return env


def intent_probs(im, obs, hs):
    x = torch.from_numpy(feat(obs)[None, :])
    hist = torch.from_numpy(obs["history"][None, :].astype(np.int64))
    with torch.no_grad():
        return torch.softmax(im(x, hist, torch.from_numpy(hs[None, :])), -1).numpy()[0]


def sym_rollout(env, im, hs, actions=None, force0=None, mc=False, seed=DEMO_SEED):
    """返回 (positions[H], detect_event_frac)。mc 时从意图分布采样动作并跑 v2 随机流。"""
    reps = MC_R if mc else 1
    paths, detects = [], []
    for r in range(reps):
        e = clone_env_from(env, seed + r)
        hist = deque(e._history, maxlen=HIST_K)
        pos_seq, det = [], False
        rng = np.random.default_rng(seed + 1000 + r)
        for h in range(H):
            obs = e._obs()
            probs = intent_probs(im, obs, hs)
            if actions is not None and h < len(actions):
                a = int(actions[h])
            elif mc:
                a = int(rng.choice(N_ACTIONS, p=probs))
            else:
                a = int(probs.argmax())
            if force0 is not None and h == 0:
                a = int(force0)
            _, _, term, trunc, info = e.step(a)
            hist.append(a)
            e._history = hist
            pos_seq.append(int(e.pos))
            det |= bool(info["detect"])
            if term or trunc:
                break
        while len(pos_seq) < H:
            pos_seq.append(pos_seq[-1])
        paths.append(pos_seq)
        detects.append(det)
    if mc:
        # 取众数路径作展示轨迹，事件概率取均值
        uniq, counts = np.unique([tuple(p) for p in paths], axis=0, return_counts=True)
        mode = list(uniq[counts.argmax()])
        return mode, float(np.mean(detects))
    return paths[0], float(detects[0])


def clone_env_from(env, seed):
    e = NetEnv(env.cfg)
    e.adj = env.adj.copy(); e.host = env.host.copy(); e.blocked = env.blocked.copy()
    e.obs_mask = env.obs_mask.copy(); e.known_vuln = env.known_vuln.copy()
    e.pos = env.pos; e.target = env.target; e.alerts = env.alerts
    e._history = deque(env._history, maxlen=HIST_K); e._t = env._t
    e._rand_rng = np.random.default_rng(seed)
    return e


def main():
    torch.manual_seed(DEMO_SEED)
    d = np.load(ROOT / "data/test_v2.npz", allow_pickle=True)
    ck = torch.load(ROOT / "checkpoints/intent_v2_full.pt", map_location="cpu")
    im = IntentNet(ck["feat_dim"], use_history=True); im.load_state_dict(ck["state"]); im.eval()

    n = len(d["action"])
    episodes = []
    for want in STYLES:
        cand = [i for i in range(n - 2) if d["style"][i] == want
                and (d["episode_id"][i:i + 3] == d["episode_id"][i]).all()
                and int(d["t"][i]) >= 2]
        if not cand:
            cand = [i for i in range(n - 2) if d["style"][i] == want
                    and (d["episode_id"][i:i + 3] == d["episode_id"][i]).all()]
        i = cand[len(cand) // 2]
        obs = obs_from_rec(d, i)
        hs = hstat(d["history"][i], d["hist_pb"][i], d["hist_gr"][i])
        probs = intent_probs(im, obs, hs)
        a0 = int(probs.argmax())
        alt = (a0 + 1) % N_ACTIONS
        env = clone_env(d, i, DEMO_SEED)
        true_actions = d["action"][i:i + H].tolist()
        base_path, base_det = sym_rollout(env, im, hs, actions=true_actions)
        cf_path, cf_det = sym_rollout(env, im, hs, force0=alt)
        _, base_mc = sym_rollout(env, im, hs, mc=True)
        _, cf_mc = sym_rollout(env, im, hs, mc=True, force0=alt)
        obs_pos = [int(d["pos"][j]) for j in range(max(0, i - 5), i + 1)]
        episodes.append({
            "style": want,
            "adj": d["adj"][i].tolist(),
            "host": d["host"][i].tolist(),
            "target": int(d["target"][i]),
            "start": int(d["pos"][i]),
            "observed": obs_pos,
            "intent_probs": [round(float(v), 3) for v in probs],
            "baseline": base_path,
            "counterfactual": cf_path,
            "forced_action": alt,
            "detect_base": round(base_mc, 3),
            "detect_cf": round(cf_mc, 3),
        })

    demo = {
        "meta": {"project": "cyber-wm · 网安世界模型意图预测与反事实推演", "version": "v2",
                 "horizon": H, "mc_R": MC_R, "independent": True},
        "intent": [r for r in read_csv("eval/intent_v2_metrics.csv")],
        "collision": [r for r in read_csv("eval/collision_v2.csv") if r["style"] == "ALL"],
        "baselines": [r for r in read_csv("eval/baselines_v2.csv") if r["style"] == "ALL"],
        "calibration": read_csv("eval/calibration_v2.csv"),
        "drift": [r for r in read_csv("eval/dynamics_v2_rollout.csv") if r["style"] == "ALL"],
        "sweep": [r for r in read_csv("eval/threshold_sweep_v2.csv")
                  if r["style"] == "ALL" and r["level"] == "L4"],
        "episodes": episodes,
    }
    out = ROOT / "demo" / "demo.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(demo, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("已导出：", out, " episodes:", len(episodes))


if __name__ == "__main__":
    main()