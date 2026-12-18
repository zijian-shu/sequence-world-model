"""轨迹批量生成：4 类风格的规则攻击智能体在符号沙箱里跑，落盘数据集（cyber-wm 独立）。

用法：
    python data/rollout.py --split train --episodes 200 --out data/train_v0
    python data/rollout.py --split test  --episodes 60  --out data/test_v0 --v2

设计要点（镜像迷宫方法论，不共享代码）：
- 观测者与智能体看到同样的符号状态 + 观测者额外拥有历史动作；难点在**策略未知**，
  同一状态下不同风格选不同 tactic，必须从历史推断风格；评测带免训练规则基线、按风格分报。
- 四风格：scripted(确定性剧本) / greedy(盲exploit+贪心移动) / careless(20%随机) / noisy(70%随机)。
- 安全护栏：仅 tactic 级抽象动作，无真实 exploit/命令/网络接触。
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from envs.net import (  # noqa: E402
    A_RECON, A_SCAN, A_EXPLOIT, A_LATERAL, A_PRIVESC, A_EXFIL, A_WAIT,
    ACTION_NAMES, N_ACTIONS, H_VULN, H_PATCHED, H_COMPROMISED, H_PRIV, H_ISOLATED,
    NetConfig, NetEnv, graph_dist, graph_path, v2_config,
)
from features import rule_pb, rule_gr, HIST_K  # noqa: E402

SPLITS = {
    "train": dict(n_hosts=7, edge_p=0.35, vuln_p=0.35, seed_base=0),
    "val": dict(n_hosts=7, edge_p=0.35, vuln_p=0.35, seed_base=5000),
    "test": dict(n_hosts=11, edge_p=0.30, vuln_p=0.45, seed_base=10000),
}

STYLES = ("scripted", "greedy", "careless", "noisy")


# ---------------- 策略族 ----------------
def _playbook(env: NetEnv) -> int:
    """确定性剧本：侦察→(有漏洞才)利用→横移→目标提权→外传，每步按当前状态重算。"""
    p = env.pos
    if not env.known_vuln[p]:
        return A_RECON
    if env.host[p, H_VULN] and not env.host[p, H_PATCHED] and not env.host[p, H_COMPROMISED]:
        return A_EXPLOIT
    if p != env.target:
        return A_LATERAL
    if env.host[p, H_PRIV] < 2:
        return A_PRIVESC
    return A_EXFIL


def _greedy(env: NetEnv, rng) -> int:
    """最短路径贪心：先冲到目标再利用/提权/外传；遇阻随机换战术。"""
    p = env.pos
    if p != env.target:
        if env._lateral_target() is None:
            return int(rng.integers(0, N_ACTIONS))
        return A_LATERAL
    if not env.host[p, H_COMPROMISED]:
        return A_EXPLOIT
    if env.host[p, H_PRIV] < 2:
        return A_PRIVESC
    return A_EXFIL


def policy_action(env: NetEnv, style: str, rng) -> int:
    if style == "scripted":
        return _playbook(env)
    if style == "greedy":
        return _greedy(env, rng)
    if style == "careless":
        return int(rng.integers(0, N_ACTIONS)) if rng.random() < 0.20 else _playbook(env)
    if style == "noisy":
        return int(rng.integers(0, N_ACTIONS)) if rng.random() < 0.70 else _playbook(env)
    raise ValueError(style)


# ---------------- 主流程 ----------------
def generate(split: str, episodes: int, out_prefix: Path, seed: int = 2026, v2: bool = False):
    m = SPLITS[split]
    cfg = NetConfig(n_hosts=m["n_hosts"], edge_p=m["edge_p"], vuln_p=m["vuln_p"])
    if v2:
        cfg = v2_config(cfg)
    env = NetEnv(cfg)
    rng = np.random.default_rng(seed)

    recs = {k: [] for k in (
        "episode_id", "t", "style", "adj", "host", "blocked", "obs_mask",
        "pos", "target", "alerts", "history", "action",
        "hist_pb", "hist_gr",
        "next_host", "next_pos", "next_alerts", "next_blocked",
        "detect", "fail", "blocked_move", "done", "success", "detected", "dist",
    )}
    ep_stats = []

    for ep in range(episodes):
        style = STYLES[ep % len(STYLES)]
        obs, _ = env.reset(seed=m["seed_base"] + ep, style=style)
        pb_d = deque([-1] * HIST_K, maxlen=HIST_K)
        gr_d = deque([-1] * HIST_K, maxlen=HIST_K)
        steps, done, success, detected = 0, False, False, False
        while not done:
            action = policy_action(env, style, rng)
            prev = {k: obs[k].copy() for k in ("adj", "host", "blocked", "obs_mask", "history")}
            prev_pb = np.array(pb_d, dtype=np.int8)
            prev_gr = np.array(gr_d, dtype=np.int8)
            pb_now, gr_now = rule_pb(obs), rule_gr(obs)
            prev_pos, prev_target, prev_alerts = int(obs["pos"]), int(obs["target"]), int(obs["alerts"])
            prev_dist = graph_dist(env.adj, prev_pos, prev_target)

            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            success = bool(info["success"])
            detected = bool(info["detected"])
            steps += 1

            recs["episode_id"].append(ep)
            recs["t"].append(steps)
            recs["style"].append(style)
            for k in ("adj", "host", "blocked", "obs_mask", "history"):
                recs[k].append(prev[k])
            recs["pos"].append(np.int16(prev_pos))
            recs["target"].append(np.int16(prev_target))
            recs["alerts"].append(np.int16(prev_alerts))
            recs["action"].append(np.int8(action))
            recs["hist_pb"].append(prev_pb)
            recs["hist_gr"].append(prev_gr)
            pb_d.append(pb_now)
            gr_d.append(gr_now)
            recs["next_host"].append(obs["host"].copy())
            recs["next_pos"].append(np.int16(obs["pos"]))
            recs["next_alerts"].append(np.int16(obs["alerts"]))
            recs["next_blocked"].append(obs["blocked"].copy())
            recs["detect"].append(bool(info["detect"]))
            recs["fail"].append(bool(info["fail"]))
            recs["blocked_move"].append(bool(info["blocked_move"]))
            recs["done"].append(bool(done))
            recs["success"].append(success)
            recs["detected"].append(detected)
            recs["dist"].append(np.int16(prev_dist if prev_dist is not None else -1))

        ep_stats.append((ep, style, steps, success, detected))

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_prefix.with_suffix(".npz"),
        **{k: (np.stack(v) if k in ("adj", "host", "blocked", "next_host", "next_blocked")
               else np.array(v)) for k, v in recs.items()},
    )
    with open(out_prefix.with_suffix(".episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode_id", "style", "steps", "success", "detected"])
        w.writerows(ep_stats)
    _report(recs, ep_stats, out_prefix)
    return recs, ep_stats


def _report(recs, ep_stats, out_prefix: Path):
    print(f"\n数据集已写出：{out_prefix.with_suffix('.npz')}")
    print(f"  样本数（时间步）：{len(recs['action'])}  回合数：{len(ep_stats)}")
    print("\n  按风格分解：")
    print(f"  {'style':<10}{'回合':>6}{'成功率':>9}{'被检测率':>10}{'平均步数':>10}")
    for style in STYLES:
        rows = [e for e in ep_stats if e[1] == style]
        if not rows:
            continue
        succ = sum(1 for r in rows if r[3]) / len(rows)
        det = sum(1 for r in rows if r[4]) / len(rows)
        avg = sum(r[2] for r in rows) / len(rows)
        print(f"  {style:<10}{len(rows):>6}{succ:>9.1%}{det:>10.1%}{avg:>10.1f}")
    acts = Counter(int(a) for a in recs["action"])
    total = sum(acts.values())
    print("\n  动作分布：", {ACTION_NAMES[k]: f"{v / total:.1%}" for k, v in sorted(acts.items())})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=list(SPLITS), default="train")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--out", type=Path, default=Path("data/train_v0"))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--v2", action="store_true")
    args = p.parse_args()
    generate(args.split, args.episodes, args.out, args.seed, v2=args.v2)


if __name__ == "__main__":
    main()