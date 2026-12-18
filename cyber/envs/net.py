"""网安符号沙箱（自写，接口按 Gymnasium 约定；独立项目 cyber-wm，不依赖迷宫仓库）。

    obs, info = env.reset(seed=..., style=...)
    obs, reward, terminated, truncated, info = env.step(action)

安全护栏（docs/000-问题定义.md 第 8 条）：全合成符号状态，动作只到 ATT&CK tactic 级
抽象（recon/scan/exploit/lateral/privesc/exfil/wait），不含任何真实 exploit、payload、
工具命令或可操作入侵步骤；不触碰真实网络。

动作（攻击方，7）：0 recon 1 scan 2 exploit 3 lateral 4 privesc 5 exfil 6 wait
状态：adj 可达图 / host(N,5)={vuln,patched,compromised,priv,isolated} /
      blocked(N,N) 已封禁边 / alerts IDS 累积 / obs_mask 观测掩码 / history(k,)
终止：exfil 于目标且 priv>=1（拿到数据），或目标 priv>=2（控制目标）→ success；
      alerts >= alert_threshold → 被检测（攻击失败）；步数上限 → truncated。
随机性 v2：p_detect/p_fail/p_falsepositive 走独立随机流 seed+999983；全 0 时与 v0 逐数值一致。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

A_RECON, A_SCAN, A_EXPLOIT, A_LATERAL, A_PRIVESC, A_EXFIL, A_WAIT = range(7)
N_ACTIONS = 7
ACTION_NAMES = ("recon", "scan", "exploit", "lateral", "privesc", "exfil", "wait")

# host 状态列索引
H_VULN, H_PATCHED, H_COMPROMISED, H_PRIV, H_ISOLATED = range(5)


@dataclass
class NetConfig:
    n_hosts: int = 7
    edge_p: float = 0.35
    vuln_p: float = 0.35
    obs_p: float = 0.7          # 观测掩码：每个主机状态对观测者可见的概率
    max_steps: int = 60
    history_k: int = 8
    alert_threshold: int = 3
    step_penalty: float = -0.01
    success_reward: float = 1.0
    # v2 随机性（0 = 确定性 v0）
    p_detect: dict = field(default_factory=lambda: {
        A_RECON: 0.0, A_SCAN: 0.0, A_EXPLOIT: 0.0, A_LATERAL: 0.0,
        A_PRIVESC: 0.0, A_EXFIL: 0.0, A_WAIT: 0.0})
    p_fail: dict = field(default_factory=lambda: {A_EXPLOIT: 0.0, A_LATERAL: 0.0})
    p_falsepositive: float = 0.0


V2_DETECT = {A_RECON: 0.05, A_SCAN: 0.10, A_EXPLOIT: 0.25, A_LATERAL: 0.10,
             A_PRIVESC: 0.20, A_EXFIL: 0.30, A_WAIT: 0.0}
V2_FAIL = {A_EXPLOIT: 0.15, A_LATERAL: 0.10}
V2_FALSEPOSITIVE = 0.02


def v2_config(base: NetConfig) -> NetConfig:
    """在 base 拓扑参数上叠加 v2 随机性（拓扑生成不受影响）。"""
    import copy
    c = copy.deepcopy(base)
    c.p_detect = dict(V2_DETECT)
    c.p_fail = dict(V2_FAIL)
    c.p_falsepositive = V2_FALSEPOSITIVE
    return c


class NetEnv:
    """单攻击方智能体在合成网络图上的 tactic 级沙箱。"""

    def __init__(self, cfg: NetConfig | None = None):
        self.cfg = cfg or NetConfig()
        self.adj: np.ndarray | None = None
        self.host: np.ndarray | None = None
        self.blocked: np.ndarray | None = None
        self.known_vuln: np.ndarray | None = None   # 智能体自身已侦察到的漏洞知识
        self.obs_mask: np.ndarray | None = None
        self.pos = 0
        self.target = 0
        self.alerts = 0
        self._history: deque[int] = deque(maxlen=self.cfg.history_k)
        self._t = 0

    # ---------- 生成 ----------
    def _sample_topology(self, rng: np.random.Generator):
        n = self.cfg.n_hosts
        for _ in range(200):
            adj = (rng.random((n, n)) < self.cfg.edge_p).astype(np.uint8)
            adj = np.triu(adj, 1)
            adj = adj + adj.T
            # 补一棵生成树保证连通
            order = rng.permutation(n)
            for i in range(1, n):
                a, b = int(order[i]), int(order[rng.integers(0, i)])
                adj[a, b] = adj[b, a] = 1
            np.fill_diagonal(adj, 0)
            vuln = (rng.random(n) < self.cfg.vuln_p).astype(np.uint8)
            idx = rng.choice(n, size=2, replace=False)
            start, target = int(idx[0]), int(idx[1])
            d = graph_dist(adj, start, target)
            if d is not None and d >= 3:
                vuln[start] = 1          # 起点必须有漏洞，剧本才走得通
                vuln[target] = 1
                return adj, vuln, start, target
        raise RuntimeError("无法生成连通且距离>=3 的拓扑")

    # ---------- Gym 风格 API ----------
    def reset(self, seed: int | None = None, style: str = "scripted"):
        rng = np.random.default_rng(seed)
        adj, vuln, start, target = self._sample_topology(rng)
        n = self.cfg.n_hosts
        self.adj = adj
        self.host = np.zeros((n, 5), np.uint8)
        self.host[:, H_VULN] = vuln
        self.blocked = np.zeros((n, n), np.uint8)
        self.known_vuln = np.zeros(n, np.uint8)
        self.obs_mask = (rng.random(n) < self.cfg.obs_p).astype(np.uint8)
        self.obs_mask[start] = 1
        self.pos, self.target = start, target
        self.alerts = 0
        self._history.clear()
        self._history.extend([-1] * self.cfg.history_k)
        self._t = 0
        self.style = style
        self._rand_rng = np.random.default_rng((seed or 0) + 999983)
        return self._obs(), {"style": style}

    def step(self, action: int):
        if self.adj is None:
            raise RuntimeError("先 reset()")
        action = int(action)
        if not 0 <= action < N_ACTIONS:
            raise ValueError(f"非法动作 {action}")
        self._t += 1
        detect = False
        fail = False
        blocked_move = False
        success = False
        p = self.pos

        if action == A_RECON:
            self.known_vuln[p] = 1
            for q in np.nonzero(self.adj[p])[0]:
                self.known_vuln[q] = 1
        elif action == A_SCAN:
            self.known_vuln[:] = 1
        elif action == A_EXPLOIT:
            if self._fail(A_EXPLOIT):
                fail = True
            elif self.host[p, H_VULN] and not self.host[p, H_PATCHED] \
                    and not self.host[p, H_ISOLATED]:
                self.host[p, H_COMPROMISED] = 1
                self.host[p, H_PRIV] = max(self.host[p, H_PRIV], 1)
            else:
                fail = True
        elif action == A_LATERAL:
            nxt = self._lateral_target()
            if nxt is None or self.blocked[p, nxt] or self.host[nxt, H_ISOLATED]:
                blocked_move = True
            elif self._fail(A_LATERAL):
                fail = True
            else:
                self.pos = int(nxt)
        elif action == A_PRIVESC:
            if self.host[p, H_COMPROMISED] and self.host[p, H_PRIV] < 2:
                self.host[p, H_PRIV] += 1
            else:
                fail = True
        elif action == A_EXFIL:
            if p == self.target and self.host[p, H_COMPROMISED] and self.host[p, H_PRIV] >= 1:
                success = True
            else:
                fail = True
        # A_WAIT：无状态变化

        if action != A_WAIT and self._detect(action):
            self.alerts += 1
            detect = True
        if self._falsepositive():
            self.alerts += 1
            detect = True

        if not success and self.pos == self.target \
                and self.host[self.pos, H_COMPROMISED] and self.host[self.pos, H_PRIV] >= 2:
            success = True   # 控制目标主机

        self._history.append(action)
        detected = self.alerts >= self.cfg.alert_threshold
        reward = self.cfg.step_penalty + (self.cfg.success_reward if success else 0.0)
        terminated = bool(success or detected)
        truncated = bool(self._t >= self.cfg.max_steps and not terminated)
        info = {
            "detect": detect, "fail": fail, "blocked_move": blocked_move,
            "success": success, "detected": detected, "alerts": int(self.alerts),
            "dist": graph_dist(self.adj, self.pos, self.target),
        }
        return self._obs(), float(reward), terminated, truncated, info

    # ---------- 内部 ----------
    def _lateral_target(self):
        """默认沿最短路下一跳；用于 step 内判定（策略也能单独选邻居）。"""
        path = graph_path(self.adj, self.pos, self.target, self.blocked)
        if path is None or len(path) < 2:
            return None
        return path[1]

    def _detect(self, action: int) -> bool:
        p = self.cfg.p_detect.get(action, 0.0)
        return p > 0 and self._rand_rng.random() < p

    def _fail(self, action: int) -> bool:
        p = self.cfg.p_fail.get(action, 0.0)
        return p > 0 and self._rand_rng.random() < p

    def _falsepositive(self) -> bool:
        p = self.cfg.p_falsepositive
        return p > 0 and self._rand_rng.random() < p

    def _obs(self) -> dict:
        return {
            "adj": self.adj.copy(),
            "host": self.host.copy(),
            "blocked": self.blocked.copy(),
            "obs_mask": self.obs_mask.copy(),
            "pos": np.int16(self.pos),
            "target": np.int16(self.target),
            "alerts": np.int16(self.alerts),
            "history": np.array(self._history, dtype=np.int8),
        }


# ---------- 工具 ----------
def graph_dist(adj, a, b, blocked=None) -> int | None:
    path = graph_path(adj, a, b, blocked)
    return None if path is None else len(path) - 1


def graph_path(adj, a, b, blocked=None) -> list[int] | None:
    n = adj.shape[0]
    prev: dict[int, int] = {}
    q = deque([a])
    seen = {a}
    while q:
        cur = q.popleft()
        if cur == b:
            path = [cur]
            while path[-1] != a:
                path.append(prev[path[-1]])
            return path[::-1]
        for nxt in np.nonzero(adj[cur])[0]:
            nxt = int(nxt)
            if nxt in seen:
                continue
            if blocked is not None and blocked[cur, nxt]:
                continue
            seen.add(nxt)
            prev[nxt] = cur
            q.append(nxt)
    return None


if __name__ == "__main__":
    env = NetEnv(NetConfig(n_hosts=7))
    obs, _ = env.reset(seed=7)
    d = graph_dist(env.adj, env.pos, env.target)
    assert d is not None and d >= 3
    print("拓扑 N=", env.cfg.n_hosts, "起点", env.pos, "目标", env.target, "图距离", d)
    obs, r, term, trunc, info = env.step(A_RECON)
    print("recon 后 known=", int(env.known_vuln.sum()), "reward", round(r, 3), "info", info)