"""轨迹批量生成：让 4 类风格的规则智能体在自写迷宫里跑，落盘成数据集。

用法：
    python data/rollout.py --split train --episodes 200 --out data/train_v0
    python data/rollout.py --split test  --episodes 60  --out data/test_v0

设计要点：
- 智能体与观测者看到同样的状态（全图、目标、朝向）+ 观测者额外拥有历史动作序列。
  预测的难点不在信息缺失，而在**策略未知**：同一状态下不同风格会选不同动作，
  必须从历史里推断"它是哪类策略"。因此评测必须带免训练的 BFS 规则基线，
  且按风格分开报（shortest/careless 上规则已接近理论上限，学习模型的
  真正价值在 greedy 这类规则算不准的风格上）。
- 4 类风格混合，保证数据分布有难度梯度，指标要按风格分开报。
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from envs.maze import (  # noqa: E402
    ACTION_FORWARD,
    ACTION_LEFT,
    ACTION_RIGHT,
    DIRS,
    MazeConfig,
    MazeEnv,
    action_to_next,
    bfs_path,
    manhattan,
)

SPLITS = {
    # 测试集：更大、更密、种子区间独立 —— 测的是没见过的布局与规模
    "train": dict(size=9, obstacle_p=0.15, seed_base=0),
    "val": dict(size=9, obstacle_p=0.15, seed_base=5000),
    "test": dict(size=11, obstacle_p=0.20, seed_base=10000),
}

STYLES = ("shortest", "greedy", "careless", "explorer")


# ---------------- 策略族 ---------------------------- 
def _shortest_action(env: MazeEnv, rng=None) -> int:
    path = bfs_path(env.grid, env.agent_pos, env.target_pos)
    if not path or len(path) < 2:
        return ACTION_LEFT
    return action_to_next(env, path[1], rng)[0]


def _greedy_action(env: MazeEnv, rng) -> int:
    dr = env.target_pos[0] - env.agent_pos[0]
    dc = env.target_pos[1] - env.agent_pos[1]
    want = None
    if abs(dr) >= abs(dc) and dr != 0:
        want = 2 if dr > 0 else 0
    elif dc != 0:
        want = 1 if dc > 0 else 3
    if want is None:
        return ACTION_FORWARD
    for d in (want, (want + 1) % 4, (want - 1) % 4):
        nr = env.agent_pos[0] + DIRS[d][0]
        nc = env.agent_pos[1] + DIRS[d][1]
        if not env._is_blocked(nr, nc):
            if d == env.agent_dir:
                return ACTION_FORWARD
            left = (env.agent_dir - d) % 4
            right = (d - env.agent_dir) % 4
            if left == right:
                return ACTION_LEFT if rng.random() < 0.5 else ACTION_RIGHT
            return ACTION_LEFT if left < right else ACTION_RIGHT
    return int(rng.integers(0, 3))


def policy_action(env: MazeEnv, style: str, rng) -> int:
    if style == "shortest":
        return _shortest_action(env, rng)
    if style == "greedy":
        return _greedy_action(env, rng)
    if style == "careless":
        return int(rng.integers(0, 3)) if rng.random() < 0.20 else _shortest_action(env, rng)
    if style == "explorer":
        return int(rng.integers(0, 3)) if rng.random() < 0.70 else _shortest_action(env, rng)
    raise ValueError(style)


# ---------------- 主流程 ----------------------------
def generate(split: str, episodes: int, out_prefix: Path, seed: int = 2026,
             slip_forward: float = 0.0, slip_turn: float = 0.0):
    cfg_map = SPLITS[split]
    env_cfg = MazeConfig(size=cfg_map["size"], obstacle_p=cfg_map["obstacle_p"],
                         slip_forward=slip_forward, slip_turn=slip_turn)
    env = MazeEnv(env_cfg)
    rng = np.random.default_rng(seed)

    recs = {k: [] for k in (
        "episode_id", "t", "style", "grid", "agent_pos", "agent_dir", "target_pos",
        "history", "action", "next_agent_pos", "next_agent_dir",
        "collision", "slip", "done", "success", "dist",
    )}
    ep_stats = []

    for ep in range(episodes):
        style = STYLES[ep % len(STYLES)]
        obs, _ = env.reset(seed=cfg_map["seed_base"] + ep, style=style)
        best_dist = manhattan(env.agent_pos, env.target_pos)
        steps, done, success = 0, False, False
        path = [env.agent_pos]

        while not done:
            action = policy_action(env, style, rng)
            prev_pos, prev_dir = env.agent_pos, env.agent_dir
            prev_hist = obs["history"].copy()
            prev_grid = obs["grid"].copy()
            prev_target = obs["target_pos"].copy()
            prev_dist = manhattan(prev_pos, prev_target)

            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            success = term
            steps += 1
            path.append(env.agent_pos)

            recs["episode_id"].append(ep)
            recs["t"].append(steps)
            recs["style"].append(style)
            recs["grid"].append(prev_grid)
            recs["agent_pos"].append(np.array(prev_pos, dtype=np.int16))
            recs["agent_dir"].append(np.int16(prev_dir))
            recs["target_pos"].append(prev_target)
            recs["history"].append(prev_hist)
            recs["action"].append(np.int8(action))
            recs["next_agent_pos"].append(np.array(env.agent_pos, dtype=np.int16))
            recs["next_agent_dir"].append(np.int16(env.agent_dir))
            recs["collision"].append(bool(info["collision"]))
            recs["slip"].append(bool(info["slip"]))
            recs["done"].append(bool(done))
            recs["success"].append(bool(success))
            recs["dist"].append(np.int16(prev_dist))

        ep_stats.append((ep, style, steps, success))

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_prefix.with_suffix(".npz"),
        **{k: (np.stack(v) if k in ("grid",) else np.array(v)) for k, v in recs.items()},
    )

    with open(out_prefix.with_suffix(".episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode_id", "style", "steps", "success"])
        w.writerows(ep_stats)

    _report(recs, ep_stats, out_prefix)
    return recs, ep_stats


def _report(recs, ep_stats, out_prefix: Path):
    n_steps = len(recs["action"])
    print(f"\n数据集已写出：{out_prefix.with_suffix('.npz')}")
    print(f"  样本数（时间步）：{n_steps}")
    print(f"  回合数：{len(ep_stats)}")

    print("\n  按风格分解：")
    print(f"  {'style':<10}{'回合':>6}{'成功率':>9}{'平均步数':>10}{'时间步':>9}")
    for style in STYLES:
        rows = [e for e in ep_stats if e[1] == style]
        if not rows:
            continue
        succ = sum(1 for r in rows if r[3]) / len(rows)
        avg_steps = sum(r[2] for r in rows) / len(rows)
        n = sum(1 for s in recs["style"] if s == style)
        print(f"  {style:<10}{len(rows):>6}{succ:>9.1%}{avg_steps:>10.1f}{n:>9}")

    acts = Counter(int(a) for a in recs["action"])
    total = sum(acts.values())
    names = {ACTION_FORWARD: "前进", ACTION_LEFT: "左转", ACTION_RIGHT: "右转"}
    print("\n  动作分布：", {names[k]: f"{v / total:.1%}" for k, v in sorted(acts.items())})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=list(SPLITS), default="train")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--out", type=Path, default=Path("data/train_v0"))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--slip-forward", type=float, default=0.0)
    p.add_argument("--slip-turn", type=float, default=0.0)
    args = p.parse_args()
    generate(args.split, args.episodes, args.out, args.seed,
             slip_forward=args.slip_forward, slip_turn=args.slip_turn)


if __name__ == "__main__":
    main()
