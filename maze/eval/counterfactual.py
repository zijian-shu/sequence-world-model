"""第6步：反事实链路——意图预测 → 世界模型推演 → 干预对比。

观测者范式：预测外部智能体的意图，用世界模型推演"它照自己意图走会怎样"（基线未来），
再强行在第0步换一个动作推演"如果它那样走会怎样"（反事实未来），对比两条未来。

三个指标（问题定义冻结）：
  1. 碰撞预判：基线推演预测的碰撞 vs 真实轨迹是否碰撞 → precision/recall/F1
  2. 轨迹偏离度：基线 vs 反事实 终点的平均距离（格）
  3. 到达步数差：基线 vs 反事实 终点到目标的 BFS 距离差

推演是递归的：每步用模拟状态重新预测意图，再交给动力学模型走一步。
特征构造与 models/intent.py 的 build_features 完全一致（含 hstat 历史一致率）。
"""
import sys, csv
from pathlib import Path
from collections import deque
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.intent import (IntentNet, _bfs_hint, _greedy_hint, HIST_K, PATCH_R)
from models.dynamics import DynamicsNet, state_features, predict_batch
from envs.maze import DIRS


def bfs_dist(grid, start, target):
    H, W = grid.shape
    start, target = tuple(start), tuple(target)
    if start == target:
        return 0
    seen = {start}; q = deque([(start, 0)])
    while q:
        (r, c), d = q.popleft()
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] == 0 and (nr, nc) not in seen:
                if (nr, nc) == target:
                    return d + 1
                seen.add((nr, nc)); q.append(((nr, nc), d + 1))
    return 999


def intent_x_one(grid, pos, dirn, target):
    """与 build_features 的 base vec 逐字段一致（70维）。"""
    size = grid.shape[0]
    pos = (int(round(pos[0])), int(round(pos[1])))
    bfs_act, has_path, plen = _bfs_hint(grid, pos, dirn, target)
    grd_act = _greedy_hint(grid, pos, dirn, target)
    onehot = lambda a, k: np.eye(k, dtype=np.float32)[a]
    adj = np.array([0.0 if (0 <= pos[0] + dr < size and 0 <= pos[1] + dc < size
                            and grid[pos[0] + dr, pos[1] + dc] == 0) else 1.0
                    for dr, dc in DIRS], dtype=np.float32)
    patch = np.ones((2 * PATCH_R + 1, 2 * PATCH_R + 1), dtype=np.float32)
    goalp = np.zeros_like(patch)
    for a in range(-PATCH_R, PATCH_R + 1):
        for b in range(-PATCH_R, PATCH_R + 1):
            r, c = pos[0] + a, pos[1] + b
            if 0 <= r < size and 0 <= c < size:
                patch[a + PATCH_R, b + PATCH_R] = grid[r, c]
                if (r, c) == tuple(target):
                    goalp[a + PATCH_R, b + PATCH_R] = 1.0
    dr_n = (target[0] - pos[0]) / size
    dc_n = (target[1] - pos[1]) / size
    dist_n = (abs(target[0] - pos[0]) + abs(target[1] - pos[1])) / size
    vec = np.concatenate([onehot(bfs_act, 3), onehot(grd_act, 3), adj, onehot(dirn, 4),
                          [dr_n, dc_n, dist_n, size / 16.0, has_path, plen / (2 * size)],
                          patch.ravel(), goalp.ravel()]).astype(np.float32)
    return vec, bfs_act, grd_act


def rollout(im, dm, grids, pos, dirs, targets, hist0, hb0, hg0, H, force0=None):
    """递归推演 H 步。hist0:(M,K) 已发生动作(-1 pad)；hb0/hg0: 真实历史各步的提示窗。
    force0:(M,) 第0步强行动作，-1=用预测。"""
    M = len(grids)
    pos = pos.astype(np.float32).copy(); dirs = dirs.astype(np.int64).copy()
    ha = hist0.astype(np.int64).copy()           # 历史动作
    hb = hb0.astype(np.int64).copy()             # 历史各步的 BFS 提示
    hg = hg0.astype(np.int64).copy()             # 历史各步的贪心提示
    traj = [pos.copy()]; colls = []
    for s in range(H):
        xs = np.zeros((M, 70), np.float32); hstat = np.zeros((M, 3), np.float32)
        bfs_cur = np.zeros(M, np.int64); grd_cur = np.zeros(M, np.int64)
        for j in range(M):
            x, ba, ga = intent_x_one(grids[j], pos[j], int(dirs[j]), targets[j])
            xs[j] = x; bfs_cur[j] = ba; grd_cur[j] = ga
            valid = ha[j] >= 0
            k = int(valid.sum())
            if k > 0:
                # 仅统计有提示记录的历史位（hb/hg>=0）
                m = valid & (hb[j] >= 0)
                if m.sum() > 0:
                    hstat[j, 0] = float((ha[j][m] == hb[j][m]).mean())
                    hstat[j, 1] = float((ha[j][m] == hg[j][m]).mean())
                hstat[j, 2] = k / HIST_K
        hist_in = ha + 1  # pad -1→0
        with torch.no_grad():
            p = torch.softmax(im(torch.from_numpy(xs), torch.from_numpy(hist_in),
                                 torch.from_numpy(hstat)), dim=-1).numpy()
        a = p.argmax(1)
        if s == 0 and force0 is not None:
            a = np.where(force0 >= 0, force0, a)
        xd = np.stack([np.concatenate([state_features(grids[j], pos[j], int(dirs[j]), targets[j]),
                                       np.eye(3, dtype=np.float32)[a[j]]]) for j in range(M)])
        delta, cp, nd = predict_batch(dm, xd)
        pos = pos + delta; dirs = nd
        colls.append(cp)
        traj.append(pos.copy())
        # 滚动历史窗
        ha = np.concatenate([ha[:, 1:], a[:, None]], 1)
        hb = np.concatenate([hb[:, 1:], bfs_cur[:, None]], 1)
        hg = np.concatenate([hg[:, 1:], grd_cur[:, None]], 1)
    return np.stack(traj), np.stack(colls), p  # (H+1,M,2),(H,M),(M,3)最后一步分布


def main(H=6, max_points=1200):
    d = np.load(ROOT / "data" / "test_v2.npz", allow_pickle=True)
    grid = d["grid"]; pos = d["agent_pos"]; dirs = d["agent_dir"]; targets = d["target_pos"]
    hist = d["history"]; coll = d["collision"]; ep = d["episode_id"]
    ck = torch.load(ROOT / "checkpoints" / "intent_v2_full.pt", map_location="cpu")
    im = IntentNet(ck["feat_dim"], use_history=ck["use_history"]); im.load_state_dict(ck["state"]); im.eval()
    dm = DynamicsNet(); dm.load_state_dict(torch.load(ROOT / "checkpoints" / "dynamics_v2.pt", map_location="cpu")["state"]); dm.eval()

    valid = [i for i in range(len(ep) - H) if ep[i] == ep[i + H]]
    rng = np.random.default_rng(0)
    idx = np.array(valid)[rng.permutation(len(valid))[:max_points]]
    M = len(idx)
    g = grid[idx]; p0 = pos[idx]; d0 = dirs[idx]; tg = targets[idx]; h0 = hist[idx].astype(np.int64)

    # 预计算全体测试点的提示动作，回填观测点的真实历史提示窗（保证 hstat 与训练一致）
    N = len(ep)
    bfs_all = np.zeros(N, np.int64); grd_all = np.zeros(N, np.int64)
    for i in range(N):
        _, ba, ga = intent_x_one(grid[i], pos[i], int(dirs[i]), targets[i])
        bfs_all[i] = ba; grd_all[i] = ga
    t_arr = d["t"]; act_all = d["action"]
    hb0 = np.full((M, HIST_K), -1, np.int64); hg0 = np.full((M, HIST_K), -1, np.int64)
    for jj, i in enumerate(idx):
        k = min(int(t_arr[i]) - 1, HIST_K)
        if k > 0:
            hb0[jj, HIST_K - k:] = bfs_all[i - k:i]
            hg0[jj, HIST_K - k:] = grd_all[i - k:i]

    base_traj, base_coll, _ = rollout(im, dm, g, p0, d0, tg, h0, hb0, hg0, H)
    real_coll = np.stack([coll[idx + s] for s in range(H)])
    pred_coll = (base_coll > 0.5).any(0); true_coll = real_coll.any(0)
    TP = int((pred_coll & true_coll).sum()); FP = int((pred_coll & ~true_coll).sum()); FN = int((~pred_coll & true_coll).sum())
    prec = TP / max(TP + FP, 1); rec = TP / max(TP + FN, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-9)

    # 第0步预测动作（用真实历史 hstat，与训练一致）
    x0 = np.stack([intent_x_one(g[j], p0[j], int(d0[j]), tg[j])[0] for j in range(M)])
    hstat0 = np.zeros((M, 3), np.float32)
    for j in range(M):
        m = (h0[j] >= 0) & (hb0[j] >= 0); k = int((h0[j] >= 0).sum())
        if m.sum() > 0:
            hstat0[j, 0] = float((h0[j][m] == hb0[j][m]).mean())
            hstat0[j, 1] = float((h0[j][m] == hg0[j][m]).mean())
        hstat0[j, 2] = k / HIST_K
    with torch.no_grad():
        a0 = im(torch.from_numpy(x0), torch.from_numpy(h0 + 1),
                torch.from_numpy(hstat0)).argmax(1).numpy()
    base_goal = np.array([bfs_dist(g[j], np.round(base_traj[-1, j]).astype(int), tg[j]) for j in range(M)])
    divs = []; goal_diffs = []; best = None
    for alt in range(3):
        force = np.where(a0 != alt, alt, -1)
        mask = np.where(force >= 0)[0]
        if len(mask) == 0:
            continue
        cf_traj, _, _ = rollout(im, dm, g, p0, d0, tg, h0, hb0, hg0, H, force0=force)
        div = np.abs(cf_traj[-1, mask] - base_traj[-1, mask]).mean(1)
        divs.extend(div.tolist())
        cf_goal = np.array([bfs_dist(g[j], np.round(cf_traj[-1, j]).astype(int), tg[j]) for j in mask])
        goal_diffs.extend((cf_goal - base_goal[mask]).tolist())
        j = mask[div.argmax()]
        if best is None or div.max() > best[0]:
            best = (float(div.max()), int(j), int(alt), base_traj[:, j].copy(), cf_traj[:, j].copy())

    rows = [["collision_precision", round(prec, 4)], ["collision_recall", round(rec, 4)],
            ["collision_f1", round(f1, 4)], ["collision_TP", TP], ["collision_FP", FP], ["collision_FN", FN],
            ["mean_endpoint_divergence", round(float(np.mean(divs)), 4)],
            ["mean_steps_to_goal_diff", round(float(np.mean(goal_diffs)), 4)],
            ["n_points", M], ["horizon", H]]
    out = ROOT / "eval" / "counterfactual_v2.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["metric", "value"]); w.writerows(rows)
    print(f"反事实链路（test_v2, n={M}, H={H}）")
    for k, v in rows:
        print(f"  {k:30} {v}")
    print("已写出：", out)
    if best:
        np.savez(ROOT / "eval" / "counterfactual_example.npz", grid=g[best[1]], target=tg[best[1]],
                 start=p0[best[1]], base=best[3], cf=best[4], alt=best[2], divergence=best[0])
        print(f"示例：点{best[1]} 干预动作{best[2]} 终点偏离{best[0]:.2f}格")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=6)
    ap.add_argument("--max-points", type=int, default=1200)
    a = ap.parse_args()
    main(a.horizon, a.max_points)