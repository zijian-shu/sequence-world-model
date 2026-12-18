"""现场预测一遍：单点完整链路演示（观测 → 意图分布 → 世界模型推演 → 蒙特卡洛碰撞 → 反事实干预）。

挑一个"未来6步内真的会撞墙"的 careless/explorer 观测点，把每一步预测摊开给人看，
并和真实未来逐步对照；再强行换第0步动作做反事实，对比两条未来。
输出：终端读数 + figures/predict_once.png
"""
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.intent import IntentNet, HIST_K
from models.dynamics import DynamicsNet, state_features, predict_batch
from eval.counterfactual import intent_x_one, rollout, bfs_dist
from eval.collision_analysis import mc_collprob_count

H = 6
R = 32


def ascii_grid(grid, pos, target):
    lines = []
    for r in range(grid.shape[0]):
        row = ""
        for c in range(grid.shape[1]):
            if (r, c) == tuple(pos):
                row += "A"
            elif (r, c) == tuple(target):
                row += "T"
            elif grid[r, c]:
                row += "#"
            else:
                row += "."
        lines.append(row)
    return "\n".join(lines)


def main():
    d = np.load(ROOT / "data" / "test_v2.npz", allow_pickle=True)
    grid = d["grid"]; pos = d["agent_pos"]; dirs = d["agent_dir"]; targets = d["target_pos"]
    hist = d["history"].astype(np.int64); coll = d["collision"]; ep = d["episode_id"]
    act = d["action"]; style = d["style"]; t_arr = d["t"]
    ck = torch.load(ROOT / "checkpoints" / "intent_v2_full.pt", map_location="cpu")
    im = IntentNet(ck["feat_dim"], use_history=ck["use_history"]); im.load_state_dict(ck["state"]); im.eval()
    dm = DynamicsNet(); dm.load_state_dict(torch.load(ROOT / "checkpoints" / "dynamics_v2.pt", map_location="cpu")["state"]); dm.eval()

    N = len(ep)
    valid = [i for i in range(N - H) if ep[i] == ep[i + H] and t_arr[i] >= 4]
    rng = np.random.default_rng(7)
    order = rng.permutation(len(valid))
    idx = None
    for k in order:
        i = valid[k]
        if style[i] in ("careless", "explorer") and coll[i:i + H].any():
            idx = i; break
    if idx is None:
        idx = valid[order[0]]
    i = idx
    g = grid[i:i + 1]; p0 = pos[i:i + 1]; d0 = dirs[i:i + 1]; tg = targets[i:i + 1]
    h0 = hist[i:i + 1]
    print(f"=== 观测点 episode={ep[i]} t={t_arr[i]} style={style[i]} ===")
    print(ascii_grid(g[0], p0[0], tg[0]))
    print(f"位置={tuple(p0[0].astype(int))} 朝向={int(d0[0])}(0上1右2下3左) 目标={tuple(tg[0])}")
    print(f"已观测历史动作={h0[0].tolist()}  真实下一步动作={int(act[i])}")

    # 历史提示窗
    hb0 = np.full((1, HIST_K), -1, np.int64); hg0 = np.full((1, HIST_K), -1, np.int64)
    k = min(int(t_arr[i]) - 1, HIST_K)
    if k > 0:
        for j, ii in enumerate(range(i - k, i)):
            _, ba, ga = intent_x_one(grid[ii], pos[ii], int(dirs[ii]), targets[ii])
            hb0[0, HIST_K - k + j] = ba; hg0[0, HIST_K - k + j] = ga

    # 意图分布
    x0, ba, ga = intent_x_one(g[0], p0[0], int(d0[0]), tg[0])
    hstat = np.zeros((1, 3), np.float32)
    m = (h0[0] >= 0) & (hb0[0] >= 0); kk = int((h0[0] >= 0).sum())
    if m.sum() > 0:
        hstat[0, 0] = float((h0[0][m] == hb0[0][m]).mean()); hstat[0, 1] = float((h0[0][m] == hg0[0][m]).mean())
    hstat[0, 2] = kk / HIST_K
    with torch.no_grad():
        p = torch.softmax(im(torch.from_numpy(x0[None]), torch.from_numpy(h0 + 1), torch.from_numpy(hstat)), -1).numpy()[0]
    names = ["前进", "左转", "右转"]
    print("\n--- 意图预测（下一步动作分布）---")
    for a in range(3):
        print(f"  P({names[a]})={p[a]:.3f}" + ("   <- argmax" if a == p.argmax() else "") + ("   <- 真实" if a == act[i] else ""))
    print(f"  BFS提示={names[ba]} 贪心提示={names[ga]}  预测argmax={names[p.argmax()]}  真实={names[act[i]]}  命中={p.argmax()==act[i]}")

    # 基线推演（argmax）
    bt, bc, _ = rollout(im, dm, g, p0, d0, tg, h0, hb0, hg0, H)
    real_pos = np.stack([pos[i + s] for s in range(1, H + 1)])
    real_coll = coll[i:i + H]
    print("\n--- 世界模型推演 H=6（argmax 策略）vs 真实未来 ---")
    print(f"{'步':>2} {'预测位置':>10} {'真实位置':>10} {'误差(格)':>8} {'预测碰撞p':>9} {'真实碰撞':>8}")
    for s in range(H):
        pp = np.round(bt[s + 1, 0]).astype(int); rp = real_pos[s].astype(int)
        err = np.abs(bt[s + 1, 0] - real_pos[s]).mean()
        print(f"{s+1:>2} {str(tuple(pp)):>10} {str(tuple(rp)):>10} {err:8.2f} {bc[s,0]:9.3f} {int(real_coll[s]):>8}")
    pred_any = bool((bc[:, 0] > 0.5).any()); true_any = bool(real_coll.any())
    print(f"  6步内碰撞：预测={pred_any} 真实={true_any}")

    # 蒙特卡洛碰撞概率
    prob = mc_collprob_count(im, dm, g, p0, d0, tg, h0, hb0, hg0, H, R=R)[0]
    print(f"\n--- 蒙特卡洛 R={R}：6步内碰撞概率={prob:.3f} ---")

    # 反事实
    a0 = int(p.argmax())
    print("\n--- 反事实干预（第0步强行换动作）---")
    base_goal = bfs_dist(g[0], np.round(bt[-1, 0]).astype(int), tg[0])
    best = None
    for alt in range(3):
        if alt == a0:
            continue
        force = np.array([alt])
        ct, cc, _ = rollout(im, dm, g, p0, d0, tg, h0, hb0, hg0, H, force0=force)
        div = float(np.abs(ct[-1, 0] - bt[-1, 0]).mean())
        cg = bfs_dist(g[0], np.round(ct[-1, 0]).astype(int), tg[0])
        print(f"  干预={names[alt]}: 终点偏离={div:.2f}格  到目标BFS 基线={base_goal} 反事实={cg} 差={cg-base_goal}")
        if best is None or div > best[0]:
            best = (div, alt, ct)
    div, alt, ct = best

    # 图
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(g[0], cmap="Greys", vmin=0, vmax=1.6, origin="upper")
    obs = np.stack([pos[i - s] for s in range(min(4, int(t_arr[i])), -1, -1)])
    ax.plot(obs[:, 1], obs[:, 0], "o-", color="#9aa0a6", ms=4, lw=1.5, label="observed prefix")
    ax.plot(real_pos[:, 1], real_pos[:, 0], "s-", color="#188038", ms=5, lw=2, label="true future")
    ax.plot(bt[1:, 0, 1], bt[1:, 0, 0], "o--", color="#1a73e8", ms=5, lw=2, label="predicted (argmax)")
    ax.plot(ct[1:, 0, 1], ct[1:, 0, 0], "^--", color="#e8710a", ms=5, lw=2, label=f"counterfactual (force {names[alt]})")
    ax.plot(p0[0, 1], p0[0, 0], "k*", ms=16, label="start")
    ax.plot(tg[0, 1], tg[0, 0], "r*", ms=16, label="target")
    ax.set_xticks(range(g[0].shape[1])); ax.set_yticks(range(g[0].shape[0]))
    ax.grid(alpha=0.25); ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"live prediction: ep={ep[i]} t={t_arr[i]} style={style[i]}\nMC coll prob={prob:.2f}, cf divergence={div:.2f}")
    fig.tight_layout()
    out = ROOT / "figures" / "predict_once.png"
    fig.savefig(out, dpi=150)
    print(f"\n图已写出：{out}")


if __name__ == "__main__":
    main()