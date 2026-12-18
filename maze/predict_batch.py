"""批量现场预测：N 个观测点完整链路（意图分布 → argmax推演 → 蒙特卡洛碰撞 → 反事实）。

每点输出：意图分布/单步命中、argmax推演碰撞判定 vs 真实、MC碰撞概率、最优反事实干预的
终点偏离与到目标BFS差、逐步位置平均误差。汇总写 csv + 多联图。
用法：python3 predict_batch.py --n 10 --seed 7 --mc 32
"""
import sys, csv, argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.intent import IntentNet, HIST_K
from models.dynamics import DynamicsNet
from eval.counterfactual import intent_x_one, rollout, bfs_dist
from eval.collision_analysis import mc_collprob_count

H = 6
NAMES = ["前进", "左转", "右转"]


def load_models():
    ck = torch.load(ROOT / "checkpoints" / "intent_v2_full.pt", map_location="cpu")
    im = IntentNet(ck["feat_dim"], use_history=ck["use_history"]); im.load_state_dict(ck["state"]); im.eval()
    dm = DynamicsNet(); dm.load_state_dict(torch.load(ROOT / "checkpoints" / "dynamics_v2.pt", map_location="cpu")["state"]); dm.eval()
    return im, dm


def hint_window(d, i):
    hb = np.full((1, HIST_K), -1, np.int64); hg = np.full((1, HIST_K), -1, np.int64)
    k = min(int(d["t"][i]) - 1, HIST_K)
    if k > 0:
        for j, ii in enumerate(range(i - k, i)):
            _, ba, ga = intent_x_one(d["grid"][ii], d["agent_pos"][ii], int(d["agent_dir"][ii]), d["target_pos"][ii])
            hb[0, HIST_K - k + j] = ba; hg[0, HIST_K - k + j] = ga
    return hb, hg


def intent_dist(im, d, i, hb, hg):
    g = d["grid"][i]; p0 = d["agent_pos"][i]; d0 = int(d["agent_dir"][i]); tg = d["target_pos"][i]
    x, ba, ga = intent_x_one(g, p0, d0, tg)
    h0 = d["history"][i].astype(np.int64)
    hstat = np.zeros((1, 3), np.float32)
    m = (h0 >= 0) & (hb[0] >= 0); k = int((h0 >= 0).sum())
    if m.sum() > 0:
        hstat[0, 0] = float((h0[m] == hb[0][m]).mean()); hstat[0, 1] = float((h0[m] == hg[0][m]).mean())
    hstat[0, 2] = k / HIST_K
    with torch.no_grad():
        p = torch.softmax(im(torch.from_numpy(x[None]), torch.from_numpy((h0 + 1)[None]), torch.from_numpy(hstat)), -1).numpy()[0]
    return p, h0[None]


def pick_points(d, n, seed):
    ep = d["episode_id"]; t = d["t"]; coll = d["collision"]; style = d["style"]
    N = len(ep)
    valid = [i for i in range(N - H) if ep[i] == ep[i + H] and t[i] >= 4]
    rng = np.random.default_rng(seed)
    buckets = {s: [] for s in ("shortest", "greedy", "careless", "explorer")}
    for i in valid:
        buckets[style[i]].append(i)
    for s in buckets:
        rng.shuffle(buckets[s])
    # 每风格轮流取；careless/explorer 优先取"未来6步真撞"的点，其余风格优先取不撞的点
    chosen = []
    pools = {}
    for s, lst in buckets.items():
        if s in ("careless", "explorer"):
            pools[s] = [i for i in lst if coll[i:i + H].any()] + [i for i in lst if not coll[i:i + H].any()]
        else:
            pools[s] = [i for i in lst if not coll[i:i + H].any()] + [i for i in lst if coll[i:i + H].any()]
    order = ["careless", "explorer", "greedy", "shortest"]
    ptr = {s: 0 for s in order}
    while len(chosen) < n:
        progressed = False
        for s in order:
            if len(chosen) >= n:
                break
            if ptr[s] < len(pools[s]):
                chosen.append(pools[s][ptr[s]]); ptr[s] += 1; progressed = True
        if not progressed:
            break
    return chosen[:n]


def main(n=10, seed=7, mc=32):
    d = np.load(ROOT / "data" / "test_v2.npz", allow_pickle=True)
    im, dm = load_models()
    idxs = pick_points(d, n, seed)
    rows = []
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.4))
    for k, i in enumerate(idxs):
        g = d["grid"][i:i + 1]; p0 = d["agent_pos"][i:i + 1]; d0 = d["agent_dir"][i:i + 1]; tg = d["target_pos"][i:i + 1]
        hb, hg = hint_window(d, i)
        p, h0 = intent_dist(im, d, i, hb, hg)
        a0 = int(p.argmax()); true_a = int(d["action"][i]); hit = a0 == true_a
        bt, bc, _ = rollout(im, dm, g, p0, d0, tg, h0, hb, hg, H)
        real_pos = np.stack([d["agent_pos"][i + s] for s in range(1, H + 1)])
        real_coll = d["collision"][i:i + H]
        pred_any = bool((bc[:, 0] > 0.5).any()); true_any = bool(real_coll.any())
        err = float(np.abs(bt[1:, 0] - real_pos).mean())
        prob = float(mc_collprob_count(im, dm, g, p0, d0, tg, h0, hb, hg, H, R=mc)[0])
        base_goal = bfs_dist(g[0], np.round(bt[-1, 0]).astype(int), tg[0])
        best = None
        for alt in range(3):
            if alt == a0:
                continue
            ct, _, _ = rollout(im, dm, g, p0, d0, tg, h0, hb, hg, H, force0=np.array([alt]))
            div = float(np.abs(ct[-1, 0] - bt[-1, 0]).mean())
            cg = bfs_dist(g[0], np.round(ct[-1, 0]).astype(int), tg[0])
            if best is None or div > best[0]:
                best = (div, alt, ct, cg - base_goal)
        div, alt, ct, gdiff = best
        rows.append([int(i), int(d["episode_id"][i]), int(d["t"][i]), d["style"][i],
                     round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3),
                     NAMES[a0], NAMES[true_a], int(hit), int(pred_any), int(true_any),
                     round(prob, 3), NAMES[alt], round(div, 2), int(gdiff), round(err, 3)])
        ax = axes[k // 5][k % 5]
        ax.imshow(g[0], cmap="Greys", vmin=0, vmax=1.6, origin="upper")
        ax.plot(real_pos[:, 1], real_pos[:, 0], "s-", color="#188038", ms=4, lw=1.8, label="true")
        ax.plot(bt[1:, 0, 1], bt[1:, 0, 0], "o--", color="#1a73e8", ms=4, lw=1.8, label="pred")
        ax.plot(ct[1:, 0, 1], ct[1:, 0, 0], "^--", color="#e8710a", ms=4, lw=1.8, label="cf")
        ax.plot(p0[0, 1], p0[0, 0], "k*", ms=12); ax.plot(tg[0, 1], tg[0, 0], "r*", ms=12)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"#{k+1} {d['style'][i]} ep{d['episode_id'][i]} t{d['t'][i]}\nhit={int(hit)} MC={prob:.2f} trueColl={int(true_any)}", fontsize=9)
    for ax in axes.flat[len(idxs):]:
        ax.axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10)
    fig.suptitle(f"live prediction batch n={len(idxs)} (H={H}, MC R={mc}, seed={seed})", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fout = ROOT / "figures" / f"predict_batch{n}_v2.png"
    fig.savefig(fout, dpi=150)
    cout = ROOT / "eval" / f"predict_batch{n}_v2.csv"
    with open(cout, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "episode", "t", "style", "p_fwd", "p_left", "p_right", "argmax", "true_act",
                    "hit", "argmax_pred_coll", "true_coll", "mc_coll_prob", "cf_alt", "cf_div", "cf_goal_diff", "mean_step_err"])
        w.writerows(rows)
    print(f"{'#':>2} {'style':<9} {'argmax':<4} {'true':<4} {'hit':>3} {'predC':>5} {'trueC':>5} {'MC':>6} {'cf':<4} {'div':>5} {'gdiff':>5} {'err':>6}")
    for k, r in enumerate(rows):
        print(f"{k+1:>2} {r[3]:<9} {r[7]:<4} {r[8]:<4} {r[9]:>3} {r[10]:>5} {r[11]:>5} {r[12]:6.3f} {r[13]:<4} {r[14]:5.2f} {r[15]:>5} {r[16]:6.3f}")
    hits = sum(r[9] for r in rows); nc = len(rows)
    mc_ok = sum((r[12] > 0.5) == bool(r[11]) for r in rows)
    am_ok = sum(bool(r[10]) == bool(r[11]) for r in rows)
    print(f"\n单步命中 {hits}/{nc}；argmax碰撞判定正确 {am_ok}/{nc}；MC(>0.5)碰撞判定正确 {mc_ok}/{nc}")
    print("csv:", cout); print("fig:", fout)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mc", type=int, default=32)
    a = ap.parse_args()
    main(a.n, a.seed, a.mc)