"""碰撞预判的三层分解诊断（诚实定位反事实链路里偏弱的碰撞指标）。

发现：动力学碰撞头本身极强（单步 F1≈0.94），端到端弱不是世界模型的锅，
而是"意图预测误差 + 多步漂移 + 随机策略不可预测"三者叠加。故分三层报：

  L1 单步检测：给真实(状态,动作)，世界模型能否判碰撞 —— 世界模型真实能力
  L2 真动作推演：用真实未来动作滚 H 步判碰撞 —— 只含动力学漂移
  L3 意图推演：用预测意图 argmax 滚 H 步判碰撞 —— 完整链路（最难）

每层按风格分开报 P/R/F1，并对 L3 做步长扫描(1/2/3/6)。
"""
import sys, csv
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.intent import IntentNet, HIST_K
from models.dynamics import DynamicsNet, state_features, predict_batch
from eval.counterfactual import intent_x_one, rollout

STYLES = ("shortest", "greedy", "careless", "explorer")


def prf(pred, true):
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f = 2 * p * r / max(p + r, 1e-9)
    return round(p, 3), round(r, 3), round(f, 3), tp, fp, fn


def real_action_rollout(dm, grids, pos, dirs, targets, acts, H):
    """用真实未来动作滚 H 步，返回每步碰撞概率 (H,M)。"""
    M = len(grids)
    pos = pos.astype(np.float32).copy(); dirs = dirs.astype(np.int64).copy()
    colls = []
    for s in range(H):
        xd = np.stack([np.concatenate([state_features(grids[j], pos[j], int(dirs[j]), targets[j]),
                                       np.eye(3, dtype=np.float32)[acts[j, s]]]) for j in range(M)])
        delta, cp, nd = predict_batch(dm, xd)
        pos = pos + delta; dirs = nd; colls.append(cp)
    return np.stack(colls)


def mc_collprob_count(im, dm, grids, pos, dirs, targets, hist0, hb0, hg0, H, R, seed=1):
    """计数版：返回 H 步内碰撞的 rollout 比例（碰撞概率估计）。"""
    rng = np.random.default_rng(seed)
    M = len(grids); count = np.zeros(M, np.float32)
    for r in range(R):
        p = pos.astype(np.float32).copy(); dd = dirs.astype(np.int64).copy()
        ha = hist0.copy(); hb = hb0.copy(); hg = hg0.copy(); collided = np.zeros(M, bool)
        for s in range(H):
            xs = np.zeros((M, 70), np.float32); hstat = np.zeros((M, 3), np.float32)
            bc = np.zeros(M, np.int64); gc = np.zeros(M, np.int64)
            for j in range(M):
                x, ba, ga = intent_x_one(grids[j], p[j], int(dd[j]), targets[j])
                xs[j] = x; bc[j] = ba; gc[j] = ga
                m = (ha[j] >= 0) & (hb[j] >= 0); k = int((ha[j] >= 0).sum())
                if m.sum() > 0:
                    hstat[j, 0] = float((ha[j][m] == hb[j][m]).mean()); hstat[j, 1] = float((ha[j][m] == hg[j][m]).mean())
                hstat[j, 2] = k / HIST_K
            with torch.no_grad():
                prob = torch.softmax(im(torch.from_numpy(xs), torch.from_numpy(ha + 1), torch.from_numpy(hstat)), -1).numpy()
            a = np.array([rng.choice(3, p=prob[j]) for j in range(M)])
            xd = np.stack([np.concatenate([state_features(grids[j], p[j], int(dd[j]), targets[j]),
                                           np.eye(3, dtype=np.float32)[a[j]]]) for j in range(M)])
            delta, cp, nd = predict_batch(dm, xd)
            p = p + delta; dd = nd; collided |= (cp > 0.5)
            ha = np.concatenate([ha[:, 1:], a[:, None]], 1)
            hb = np.concatenate([hb[:, 1:], bc[:, None]], 1); hg = np.concatenate([hg[:, 1:], gc[:, None]], 1)
        count += collided.astype(np.float32)
    return count / R


def main(H=6, max_points=1500):
    d = np.load(ROOT / "data" / "test_v2.npz", allow_pickle=True)
    grid = d["grid"]; pos = d["agent_pos"]; dirs = d["agent_dir"]; targets = d["target_pos"]
    hist = d["history"].astype(np.int64); coll = d["collision"]; ep = d["episode_id"]
    act = d["action"]; style = d["style"]; t_arr = d["t"]
    ck = torch.load(ROOT / "checkpoints" / "intent_v2_full.pt", map_location="cpu")
    im = IntentNet(ck["feat_dim"], use_history=ck["use_history"]); im.load_state_dict(ck["state"]); im.eval()
    dm = DynamicsNet(); dm.load_state_dict(torch.load(ROOT / "checkpoints" / "dynamics_v2.pt", map_location="cpu")["state"]); dm.eval()

    valid = [i for i in range(len(ep) - H) if ep[i] == ep[i + H]]
    rng = np.random.default_rng(0)
    idx = np.array(valid)[rng.permutation(len(valid))[:max_points]]
    M = len(idx)
    g = grid[idx]; p0 = pos[idx]; d0 = dirs[idx]; tg = targets[idx]; h0 = hist[idx]; sty = style[idx]
    real_coll = np.stack([coll[idx + s] for s in range(H)])  # (H,M)
    true_any = real_coll.any(0)

    # 真实历史提示窗（供意图推演 hstat）
    N = len(ep); bfs_all = np.zeros(N, np.int64); grd_all = np.zeros(N, np.int64)
    for i in range(N):
        _, ba, ga = intent_x_one(grid[i], pos[i], int(dirs[i]), targets[i]); bfs_all[i] = ba; grd_all[i] = ga
    hb0 = np.full((M, HIST_K), -1, np.int64); hg0 = np.full((M, HIST_K), -1, np.int64)
    for jj, i in enumerate(idx):
        k = min(int(t_arr[i]) - 1, HIST_K)
        if k > 0:
            hb0[jj, HIST_K - k:] = bfs_all[i - k:i]; hg0[jj, HIST_K - k:] = grd_all[i - k:i]

    rows = []
    # L1 单步检测（真实状态+真实动作）
    xd = np.stack([np.concatenate([state_features(g[j], p0[j], int(d0[j]), tg[j]),
                                   np.eye(3, dtype=np.float32)[act[idx][j]]]) for j in range(M)])
    _, pc1, _ = predict_batch(dm, xd)
    pred1 = pc1 > 0.5; true1 = coll[idx] > 0.5
    for s in STYLES + ("ALL",):
        m = np.ones(M, bool) if s == "ALL" else (sty == s)
        p, r, f, tp, fp, fn = prf(pred1[m], true1[m])
        rows.append(["L1_single", s, H, p, r, f, tp, fp, fn])

    # L2 真动作推演
    acts = np.stack([act[idx + s] for s in range(H)])  # (H,M)
    pc2 = real_action_rollout(dm, g, p0, d0, tg, acts.T, H)
    pred2 = (pc2 > 0.5).any(0)
    for s in STYLES + ("ALL",):
        m = np.ones(M, bool) if s == "ALL" else (sty == s)
        p, r, f, tp, fp, fn = prf(pred2[m], true_any[m])
        rows.append(["L2_realact", s, H, p, r, f, tp, fp, fn])

    # L3 意图推演（完整链路）+ 步长扫描
    for hh in (1, 2, 3, 6):
        bt, bc, _ = rollout(im, dm, g, p0, d0, tg, h0, hb0, hg0, hh)
        pred3 = (bc > 0.5).any(0); trueh = real_coll[:hh].any(0)
        for s in STYLES + ("ALL",):
            m = np.ones(M, bool) if s == "ALL" else (sty == s)
            p, r, f, tp, fp, fn = prf(pred3[m], trueh[m])
            rows.append(["L3_intent", s, hh, p, r, f, tp, fp, fn])

    # L4 随机蒙特卡洛推演（修复 argmax 抹掉随机性的问题）：子集 M=600, R=16
    sub = np.arange(min(600, M)); Ms = len(sub)
    gs = g[sub]; p0s = p0[sub]; d0s = d0[sub]; tgs = tg[sub]; h0s = h0[sub]
    hb0s = hb0[sub]; hg0s = hg0[sub]; stys = sty[sub]; true_s = true_any[sub]
    for hh in (3, 6):
        prob = mc_collprob_count(im, dm, gs, p0s, d0s, tgs, h0s, hb0s, hg0s, hh, R=16)
        trueh = real_coll[:hh, sub].any(0)
        for th in (0.2, 0.3, 0.5):
            pred4 = prob > th
            for s in STYLES + ("ALL",):
                m = np.ones(Ms, bool) if s == "ALL" else (stys == s)
                p, r, f, tp, fp, fn = prf(pred4[m], trueh[m])
                rows.append([f"L4_mc_th{th}", s, hh, p, r, f, tp, fp, fn])

    out = ROOT / "eval" / "collision_analysis_v2.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["level", "style", "horizon", "precision", "recall", "f1", "tp", "fp", "fn"]); w.writerows(rows)
    print(f"碰撞预判三层分解（test_v2, n={M}）")
    print(f"{'层':<12}{'风格':<10}{'H':>3}{'P':>7}{'R':>7}{'F1':>7}")
    for r in rows:
        print(f"{r[0]:<12}{r[1]:<10}{r[2]:>3}{r[3]:>7.3f}{r[4]:>7.3f}{r[5]:>7.3f}")
    print("已写出：", out)


if __name__ == "__main__":
    main()