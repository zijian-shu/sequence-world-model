"""第二档·四基线对照表：在同一任务（预判外部智能体未来6步内是否碰撞 + 6步轨迹命中）上，
对比四种范式，凸显"观测者=风格感知意图+分布式世界模型推演"的价值。

  reactive_rule   反应式：无学习无历史，BFS规则选动作+解析转移；碰撞只看当前1步
  intent_only     仅意图：学习意图argmax选动作，但无世界模型、只查1步碰撞；不做多步推演
  dreamer_selfplan Dreamer式自用规划：用世界模型为自己规划最优路，假设对方也走最优→预测永不碰撞
  full_observer   完整观测者：风格感知意图+ learned 动力学多步推演；碰撞用随机MC分布推演

所有系统对同一批观测点、同一真实未来（6步）评估。traj_cell_acc 为6步终点格点命中率
（intent_only 无世界模型，记 NA）。碰撞口径与 collision_analysis 一致。
"""
import sys, csv
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.intent import IntentNet, HIST_K
from models.dynamics import DynamicsNet, state_features, predict_batch, oracle_step
from eval.counterfactual import intent_x_one, rollout, bfs_dist
from eval.collision_analysis import mc_collprob_count

STYLES = ("shortest", "greedy", "careless", "explorer")


def prf(pred, true):
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f = 2 * p * r / max(p + r, 1e-9)
    return round(p, 3), round(r, 3), round(f, 3)


def rule_rollout(grids, pos, dirs, targets, H, use_learned, dm=None):
    """BFS规则选动作滚H步。use_learned=False用解析转移(反应式)，True用学习动力学(Dreamer)。"""
    M = len(grids); p = pos.astype(np.float32).copy(); d = dirs.astype(np.int64).copy()
    for s in range(H):
        acts = np.array([intent_x_one(grids[j], p[j], int(d[j]), targets[j])[1] for j in range(M)])
        if use_learned:
            xd = np.stack([np.concatenate([state_features(grids[j], p[j], int(d[j]), targets[j]),
                                           np.eye(3, dtype=np.float32)[acts[j]]]) for j in range(M)])
            delta, _, nd = predict_batch(dm, xd); p = p + delta; d = nd
        else:
            for j in range(M):
                np_, nd_, _ = oracle_step(grids[j], tuple(np.round(p[j]).astype(int)), int(d[j]), int(acts[j]))
                p[j] = np_; d[j] = nd_
    return p


def main(H=6, M=600):
    d = np.load(ROOT / "data" / "test_v2.npz", allow_pickle=True)
    grid = d["grid"]; pos = d["agent_pos"]; dirs = d["agent_dir"]; targets = d["target_pos"]
    hist = d["history"].astype(np.int64); coll = d["collision"]; ep = d["episode_id"]
    act = d["action"]; style = d["style"]; t_arr = d["t"]
    ck = torch.load(ROOT / "checkpoints" / "intent_v2_full.pt", map_location="cpu")
    im = IntentNet(ck["feat_dim"], use_history=ck["use_history"]); im.load_state_dict(ck["state"]); im.eval()
    dm = DynamicsNet(); dm.load_state_dict(torch.load(ROOT / "checkpoints" / "dynamics_v2.pt", map_location="cpu")["state"]); dm.eval()

    valid = [i for i in range(len(ep) - H) if ep[i] == ep[i + H]]
    rng = np.random.default_rng(0); idx = np.array(valid)[rng.permutation(len(valid))[:M]]
    M = len(idx)
    g = grid[idx]; p0 = pos[idx]; d0 = dirs[idx]; tg = targets[idx]; h0 = hist[idx]; sty = style[idx]
    real_coll = np.stack([coll[idx + s] for s in range(H)]); true_any = real_coll.any(0)
    true_pos6 = (pos[idx + H - 1] + (d["next_agent_pos"][idx + H - 1] - pos[idx + H - 1])).astype(np.float32)

    N = len(ep); bfs_all = np.zeros(N, np.int64); grd_all = np.zeros(N, np.int64)
    for i in range(N):
        _, ba, ga = intent_x_one(grid[i], pos[i], int(dirs[i]), targets[i]); bfs_all[i] = ba; grd_all[i] = ga
    hb0 = np.full((M, HIST_K), -1, np.int64); hg0 = np.full((M, HIST_K), -1, np.int64)
    for jj, i in enumerate(idx):
        k = min(int(t_arr[i]) - 1, HIST_K)
        if k > 0:
            hb0[jj, HIST_K - k:] = bfs_all[i - k:i]; hg0[jj, HIST_K - k:] = grd_all[i - k:i]

    # 各系统碰撞预测 + 轨迹
    rule_a = np.array([intent_x_one(g[j], p0[j], int(d0[j]), tg[j])[1] for j in range(M)])
    x0 = np.stack([intent_x_one(g[j], p0[j], int(d0[j]), tg[j])[0] for j in range(M)])
    hstat0 = np.zeros((M, 3), np.float32)
    for j in range(M):
        m = (h0[j] >= 0) & (hb0[j] >= 0); k = int((h0[j] >= 0).sum())
        if m.sum() > 0:
            hstat0[j, 0] = float((h0[j][m] == hb0[j][m]).mean()); hstat0[j, 1] = float((h0[j][m] == hg0[j][m]).mean())
        hstat0[j, 2] = k / HIST_K
    with torch.no_grad():
        intent_a = im(torch.from_numpy(x0), torch.from_numpy(h0 + 1), torch.from_numpy(hstat0)).argmax(1).numpy()

    coll_reactive = np.array([oracle_step(g[j], tuple(p0[j].astype(int)), int(d0[j]), int(rule_a[j]))[2] for j in range(M)])
    coll_intent = np.array([oracle_step(g[j], tuple(p0[j].astype(int)), int(d0[j]), int(intent_a[j]))[2] for j in range(M)])
    coll_dreamer = np.zeros(M, bool)  # 最优路假设→永不碰撞
    mc_prob = mc_collprob_count(im, dm, g, p0, d0, tg, h0, hb0, hg0, H, R=16)
    coll_full = mc_prob > 0.3

    traj_reactive = rule_rollout(g, p0, d0, tg, H, use_learned=False)
    traj_dreamer = rule_rollout(g, p0, d0, tg, H, use_learned=True, dm=dm)
    bt, _, _ = rollout(im, dm, g, p0, d0, tg, h0, hb0, hg0, H)
    traj_full = bt[-1]

    def cellacc(tp):
        return (np.round(tp) == true_pos6).all(1)

    systems = {
        "reactive_rule": (coll_reactive, cellacc(traj_reactive)),
        "intent_only": (coll_intent, None),
        "dreamer_selfplan": (coll_dreamer, cellacc(traj_dreamer)),
        "full_observer": (coll_full, cellacc(traj_full)),
    }
    rows = []
    for name, (pc, tc) in systems.items():
        for s in STYLES + ("ALL",):
            m = np.ones(M, bool) if s == "ALL" else (sty == s)
            p, r, f = prf(pc[m], true_any[m])
            ca = round(float(tc[m].mean()), 3) if tc is not None else "NA"
            rows.append([name, s, H, p, r, f, ca])
    out = ROOT / "eval" / "baselines_v2.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["system", "style", "horizon", "coll_P", "coll_R", "coll_F1", "traj_cell_acc"]); w.writerows(rows)
    print(f"四基线对照（test_v2, n={M}, H={H}）")
    print(f"{'system':<18}{'style':<10}{'collF1':>8}{'collR':>7}{'trajAcc':>9}")
    for r in rows:
        if r[1] == "ALL":
            print(f"{r[0]:<18}{r[1]:<10}{r[5]:>8.3f}{r[4]:>7.3f}{str(r[6]):>9}")
    print("已写出：", out)


if __name__ == "__main__":
    main()