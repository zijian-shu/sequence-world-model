"""参数化网格迷宫环境（自写，接口按 Gymnasium 约定）。

不依赖 gymnasium 包本身，但保持同样的调用约定：
    obs, info = env.reset(seed=...)
    obs, reward, terminated, truncated, info = env.step(action)
方便后续直接 gymnasium.register() 包装。

动作：0=前进 1=左转 2=右转
观测：grid / agent_pos / agent_dir / target_pos / history
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # 上 右 下 左
ACTION_FORWARD, ACTION_LEFT, ACTION_RIGHT = 0, 1, 2
N_ACTIONS = 3


@dataclass
class MazeConfig:
    size: int = 9
    obstacle_p: float = 0.15
    max_steps: int = 120
    history_k: int = 8
    step_penalty: float = -0.01
    collision_penalty: float = -0.05
    success_reward: float = 1.0
    # 随机性变体（v2）：0 即确定性 v0 行为，完全向后兼容
    slip_forward: float = 0.0   # 前进时原地打滑的概率
    slip_turn: float = 0.0      # 转向时转过头（多转一格）的概率


class MazeEnv:
    """单智能体网格迷宫。空格连通性保证「起点 → 目标」可达。"""

    def __init__(self, cfg: MazeConfig | None = None):
        self.cfg = cfg or MazeConfig()
        self.grid: np.ndarray | None = None
        self.agent_pos = (0, 0)
        self.agent_dir = 0
        self.target_pos = (0, 0)
        self._history: deque[int] = deque(maxlen=self.cfg.history_k)
        self._t = 0

    # ---------- 生成 ----------
    def _sample_layout(self, rng: np.random.Generator):
        n = self.cfg.size
        for _ in range(200):
            grid = (rng.random((n, n)) < self.cfg.obstacle_p).astype(np.uint8)
            free = np.argwhere(grid == 0)
            if len(free) < 8:
                continue
            idx = rng.choice(len(free), size=2, replace=False)
            start = tuple(int(v) for v in free[idx[0]])
            target = tuple(int(v) for v in free[idx[1]])
            if start == target:
                continue
            path = bfs_path(grid, start, target)
            if path is not None and len(path) >= 3:
                return grid, start, target
        raise RuntimeError("无法生成可解迷宫，请调整 obstacle_p")

    # ---------- Gym 风格 API ----------
    def reset(self, seed: int | None = None, style: str = "shortest"):
        rng = np.random.default_rng(seed)
        self.grid, self.agent_pos, self.target_pos = self._sample_layout(rng)
        self.agent_dir = int(rng.integers(0, 4))
        self._history.clear()
        self._history.extend([-1] * self.cfg.history_k)
        self._t = 0
        self.style = style
        # 独立的失滑随机流：与布局随机流分开，保证 v0(seed) 布局完全不变
        self._slip_rng = np.random.default_rng((seed or 0) + 999983)
        return self._obs(), {"style": style}

    def step(self, action: int):
        if self.grid is None:
            raise RuntimeError("先 reset()")
        action = int(action)
        self._t += 1
        collision = False
        slip = False

        if action == ACTION_FORWARD:
            if self.cfg.slip_forward > 0 and self._slip_rng.random() < self.cfg.slip_forward:
                slip = True  # 原地打滑：不移动，也不算撞墙
            else:
                dr, dc = DIRS[self.agent_dir]
                nr, nc = self.agent_pos[0] + dr, self.agent_pos[1] + dc
                if self._is_blocked(nr, nc):
                    collision = True
                else:
                    self.agent_pos = (nr, nc)
        elif action in (ACTION_LEFT, ACTION_RIGHT):
            turn = -1 if action == ACTION_LEFT else 1
            if self.cfg.slip_turn > 0 and self._slip_rng.random() < self.cfg.slip_turn:
                turn *= 2  # 转过头：多转一格
                slip = True
            self.agent_dir = (self.agent_dir + turn) % 4
        else:
            raise ValueError(f"非法动作 {action}")

        self._history.append(action)

        success = self.agent_pos == self.target_pos
        reward = self.cfg.step_penalty
        if collision:
            reward += self.cfg.collision_penalty
        if success:
            reward += self.cfg.success_reward

        terminated = bool(success)
        truncated = bool(self._t >= self.cfg.max_steps and not terminated)

        info = {
            "collision": collision,
            "slip": slip,
            "success": terminated,
            "dist": manhattan(self.agent_pos, self.target_pos),
        }
        return self._obs(), float(reward), terminated, truncated, info

    # ---------- 内部 ----------
    def _is_blocked(self, r, c) -> bool:
        n = self.cfg.size
        return not (0 <= r < n and 0 <= c < n) or self.grid[r, c] == 1

    def _obs(self) -> dict:
        return {
            "grid": self.grid.copy(),
            "agent_pos": np.array(self.agent_pos, dtype=np.int16),
            "agent_dir": np.int16(self.agent_dir),
            "target_pos": np.array(self.target_pos, dtype=np.int16),
            "history": np.array(self._history, dtype=np.int8),
        }

    def render_array(self, path: list[tuple[int, int]] | None = None) -> np.ndarray:
        """返回 RGB 数组，够画图就行。"""
        n = self.cfg.size
        cell = 24
        img = np.ones((n * cell, n * cell, 3), dtype=np.uint8) * 250
        for r in range(n):
            for c in range(n):
                if self.grid[r, c] == 1:
                    img[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = (60, 60, 60)
        for (r, c) in path or []:
            img[r * cell + 4 : (r + 1) * cell - 4, c * cell + 4 : (c + 1) * cell - 4] = (150, 200, 255)
        tr, tc = self.target_pos
        img[tr * cell + 6 : (tr + 1) * cell - 6, tc * cell + 6 : (tc + 1) * cell - 6] = (40, 170, 90)
        ar, ac = self.agent_pos
        img[ar * cell + 4 : (ar + 1) * cell - 4, ac * cell + 4 : (ac + 1) * cell - 4] = (220, 60, 60)
        return img


# ---------- 工具函数 ----------
def manhattan(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def bfs_path(grid: np.ndarray, start, goal) -> list[tuple[int, int]] | None:
    """返回 start→goal 的最短路径（含首尾），不可达返回 None。"""
    n = grid.shape[0]
    prev: dict[tuple[int, int], tuple[int, int]] = {}
    q = deque([start])
    seen = {start}
    while q:
        cur = q.popleft()
        if cur == goal:
            path = [cur]
            while path[-1] != start:
                path.append(prev[path[-1]])
            return path[::-1]
        for dr, dc in DIRS:
            nxt = (cur[0] + dr, cur[1] + dc)
            if not (0 <= nxt[0] < n and 0 <= nxt[1] < n):
                continue
            if grid[nxt] == 1 or nxt in seen:
                continue
            seen.add(nxt)
            prev[nxt] = cur
            q.append(nxt)
    return None


def action_to_next(env: MazeEnv, nxt: tuple[int, int], rng=None) -> list[int]:
    """当前朝向下，走到相邻格 nxt 需要的动作序列（转向 + 前进）。

    rng 传入时，左右转步数相同时随机选择，避免数据里出现"偏好左转"的虚假偏置。
    """
    for d in range(4):
        if (env.agent_pos[0] + DIRS[d][0], env.agent_pos[1] + DIRS[d][1]) == nxt:
            break
    else:
        raise ValueError("目标格不相邻")
    seq = []
    if d != env.agent_dir:
        left = (env.agent_dir - d) % 4
        right = (d - env.agent_dir) % 4
        if left == right and rng is not None:
            choose_left = bool(rng.integers(0, 2))
        else:
            choose_left = left < right
        seq += [ACTION_LEFT] * left if choose_left else [ACTION_RIGHT] * right
    seq.append(ACTION_FORWARD)
    return seq


if __name__ == "__main__":
    env = MazeEnv(MazeConfig(size=9))
    obs, info = env.reset(seed=7)
    path = bfs_path(env.grid, env.agent_pos, env.target_pos)
    assert path is not None, "生成的环境不可解"
    print("起点", env.agent_pos, "目标", env.target_pos, "最短步数", len(path) - 1)
    cum = 0.0
    for act in action_to_next(env, path[1]):
        obs, r, term, trunc, info = env.step(act)
        cum += r
    print("走一步后", env.agent_pos, "reward", round(cum, 3), "路径长度核对", len(path))
