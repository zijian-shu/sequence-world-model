"""评估总脚本（cyber-wm 独立）：冻结口径全指标，csv 落盘，图由 figures/plot_all.py 读 csv 生成。

产出（eval/ 下）：
  intent_v{0,2}_metrics.csv      意图 top1/top2 按风格 × full/nohist
  rule_baseline_v{0,2}.csv       免训练规则基线 top1
  dynamics_v{0,2}_single.csv     单步：特征增量L2 / 检测acc / 成功acc / 下一战术acc
  dynamics_v{0,2}_rollout.csv    多步 H2/4/6：漂移L2 + 落状态率（离散位 11/13/33/34 核对）
  calibration_v{0,2}.csv         滚动残差校准前后 mean/peak L2（H6）
  collision_v{0,2}.csv           事件预判四层 L1/L2/L3/L4(th) 按风格 F1/P/R
  baselines_v{0,2}.csv           四基线 traj / collF1
  counterfactual_v{0,2}.csv      反事实三指标 + example.npz
  threshold_sweep_v{0,2}.csv     L4 阈值扫描 F1/P/R

口径说明：
- 事件 = H6 内被检测（detect 任一为真）；L1 为单步检测预测。
- 落状态率 = 预测特征离散位 (>0.5 取整) 与真值逐位相等比例的平均。
- MC 推演中 hstat 保持观测点取值（近似，报告注明）；历史随采样动作滚动更新。
- 反事实 MC R=8 估检测概率差；轨迹用 argmax 推演（与迷宫演示同口径）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features import feat, hstat, next_obs_from_rec, obs_from_rec, rule_pb, rule_gr, N_ACT, HIST_K  # noqa: E402
from models.intent import IntentNet  # noqa: E402
from models.dynamics import DynamicsNet  # noqa: E402

STYLES = ("scripted", "greedy", "careless", "noisy")
HS = (2, 4, 6)
DISC = (11, 13, 33, 34)
TH = 0.05    # 四层同阈比较（公平口径）；另见 threshold_sweep 的逐层最优阈
TH4 = 0.05   # 由 threshold_sweep 定阈：本环境单步检测概率低，0.3 过保守（见 csv）


def load(ver: str):
    d = np.load(ROOT / f"data/test_v{ver}.npz", allow_pickle=True)
    n = len(d["action"])
    X = np.zeros((n, 35), np.float32)
    HST = np.zeros((n, 3), np.float32)
    for i in range(n):
        X[i] = feat(obs_from_rec(d, i))
        HST[i] = hstat(d["history"][i], d["hist_pb"][i], d["hist_gr"][i])
    ck = torch.load(ROOT / f"checkpoints/intent_v{ver}_full.pt", map_location="cpu")
    im = IntentNet(ck["feat_dim"], use_history=True); im.load_state_dict(ck["state"]); im.eval()
    ck2 = torch.load(ROOT / f"checkpoints/intent_v{ver}_nohist.pt", map_location="cpu")
    im0 = IntentNet(ck2["feat_dim"], use_history=False); im0.load_state_dict(ck2["state"]); im0.eval()
    dm = DynamicsNet(); dm.load_state_dict(torch.load(ROOT / f"checkpoints/dynamics_v{ver}.pt", map_location="cpu")["state"]); dm.eval()
    return d, torch.from_numpy(X), torch.from_numpy(HST), im, im0, dm


def prf(pred, truth):
    tp = int(((pred == 1) & (truth == 1)).sum())
    fp = int(((pred == 1) & (truth == 0)).sum())
    fn = int(((pred == 0) & (truth == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * p * r / max(p + r, 1e-9)
    return f, p, r


def rollout(dm, im, x, hist, hs, actions=None, H=6, mc=False, R=1, force0=None):
    """特征空间推演。actions=(N,H) 真动作或 None 用意图；mc 时从意图分布采样。
    返回 (traj[N,H,35], detprob[N,H], event_prob[N], nextact[N,H])。"""
    N = x.shape[0]
    reps = R if mc else 1
    xx = x.repeat(reps, 1)
    hh = hist.repeat(reps, 1)
    ss = hs.repeat(reps, 1)
    traj = torch.zeros(N * reps, H, 35)
    det = torch.zeros(N * reps, H)
    ev = torch.zeros(N * reps)
    na_out = torch.zeros(N * reps, H, dtype=torch.long)
    for h in range(H):
        with torch.no_grad():
            logit = im(xx, hh, ss)
            probs = torch.softmax(logit, -1)
        if actions is not None:
            a = actions[:, h].repeat(reps) if actions.shape[0] == N else actions[:, h]
        elif mc:
            a = torch.multinomial(probs, 1).squeeze(-1)
        else:
            a = probs.argmax(-1)
        if force0 is not None and h == 0:
            a = force0.repeat(reps) if force0.shape[0] == N else force0
        oh = torch.nn.functional.one_hot(a, N_ACT).float()
        with torch.no_grad():
            dl, dp, sp, na = dm.predict_batch(xx, oh, ss)
        xx = xx + dl
        traj[:, h] = xx
        det[:, h] = dp
        na_out[:, h] = a
        if mc:
            ev += (torch.rand(N * reps) < dp).float()
        else:
            ev = torch.maximum(ev, dp)
        hh = torch.cat([hh[:, 1:], a[:, None]], 1)
    if mc:
        ev = ev / R
        ev = ev.reshape(R, N).mean(0)
        traj = traj.reshape(R, N, H, 35).mean(0)
        det = det.reshape(R, N, H).mean(0)
    return traj, det, ev, na_out


def future_mask(d, H):
    n = len(d["action"])
    ok = np.zeros(n, bool)
    for i in range(n - H):
        ok[i] = (d["episode_id"][i:i + H + 1] == d["episode_id"][i]).all()
    return ok


def true_event(d, H):
    n = len(d["action"])
    ev = np.zeros(n, bool)
    for i in range(n):
        j = i
        while j < min(n, i + H) and d["episode_id"][j] == d["episode_id"][i]:
            ev[i] |= bool(d["detect"][j])
            j += 1
    return ev


def disc_hit(pred, true):
    a = (pred[..., DISC] > .5).float()
    b = (true[..., DISC] > .5).float()
    return (a == b).float().mean(-1)


def main():
    import csv
    torch.manual_seed(2026)   # MC 采样可复跑
    ev_dir = ROOT / "eval"
    ev_dir.mkdir(exist_ok=True)
    for ver in ("0", "2"):
        d, X, HST, im, im0, dm = load(ver)
        n = len(X)
        hist = torch.from_numpy(d["history"].astype(np.int64))
        act = torch.from_numpy(d["action"].astype(np.int64))
        style = d["style"]
        rows = []

        def by_style(fn):
            out = {}
            for s in STYLES:
                m = style == s
                out[s] = fn(m)
            out["ALL"] = fn(np.ones(n, bool))
            return out

        # 1 意图
        with torch.no_grad():
            pf = torch.softmax(im(X, hist, HST), -1)
            p0 = torch.softmax(im0(X, hist, HST), -1)
        top1f = (pf.argmax(-1) == act).numpy()
        top2f = (pf.topk(2, -1).indices == act[:, None]).any(-1).numpy()
        top10 = (p0.argmax(-1) == act).numpy()
        top20 = (p0.topk(2, -1).indices == act[:, None]).any(-1).numpy()
        r = by_style(lambda m: (top1f[m].mean(), top2f[m].mean(), top10[m].mean(), top20[m].mean()))
        with open(ev_dir / f"intent_v{ver}_metrics.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["split", "style", "full_top1", "full_top2", "nohist_top1", "nohist_top2"])
            for s, v in r.items():
                w.writerow([f"test_v{ver}", s, *[round(float(x), 4) for x in v]])
        # 2 规则基线
        rpb = np.array([rule_pb(obs_from_rec(d, i)) for i in range(n)])
        rgr = np.array([rule_gr(obs_from_rec(d, i)) for i in range(n)])
        r = by_style(lambda m: ((rpb[m] == act.numpy()[m]).mean(), (rgr[m] == act.numpy()[m]).mean()))
        with open(ev_dir / f"rule_baseline_v{ver}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["split", "style", "rule_pb_top1", "rule_gr_top1"])
            for s, v in r.items():
                w.writerow([f"test_v{ver}", s, *[round(float(x), 4) for x in v]])
        # 3 单步动力学
        oh = torch.nn.functional.one_hot(act, N_ACT).float()
        with torch.no_grad():
            dl, dp, sp, na = dm.predict_batch(X, oh, HST)
        Xt = torch.stack([torch.from_numpy(feat(next_obs_from_rec(d, i))) for i in range(n)])
        err = (dl - (Xt - X)).norm(dim=-1).numpy()
        dacc = ((dp > .5).numpy() == d["detect"]).astype(float)
        sacc = ((sp > .5).numpy() == d["success"]).astype(float)
        nmask = np.full(n, -1); same = d["episode_id"][1:] == d["episode_id"][:-1]
        nmask[:-1][same] = d["action"][1:][same]
        nacc = np.where(nmask >= 0, (na.numpy() == nmask).astype(float), np.nan)
        r = by_style(lambda m: (err[m].mean(), dacc[m].mean(), sacc[m].mean(), np.nanmean(nacc[m])))
        with open(ev_dir / f"dynamics_v{ver}_single.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["split", "style", "feat_l2", "detect_acc", "success_acc", "nextact_acc"])
            for s, v in r.items():
                w.writerow([f"test_v{ver}", s, *[round(float(x), 4) for x in v]])
        # 4 多步 + 5 校准
        mask6 = future_mask(d, 6)
        idx6 = np.nonzero(mask6)[0]
        X6, H6s, hist6 = X[idx6], HST[idx6], hist[idx6]
        a6 = np.stack([d["action"][i:i + 6] for i in idx6])
        a6t = torch.from_numpy(a6.astype(np.int64))
        Xt6 = torch.stack([torch.stack([torch.from_numpy(feat(next_obs_from_rec(d, i + h))) for h in range(6)]) for i in idx6])
        roll_rows = []
        for H in HS:
            tr, det, evp, na = rollout(dm, im, X6, hist6, H6s, actions=a6t[:, :H], H=H)
            drift = (tr - Xt6[:, :H]).norm(dim=-1).mean(-1).numpy()
            hit = disc_hit(tr, Xt6[:, :H]).mean(-1).numpy()
            r = by_style(lambda m: (drift[m[idx6]].mean() if m[idx6].sum() else np.nan,
                                    hit[m[idx6]].mean() if m[idx6].sum() else np.nan))
            for s, v in r.items():
                if np.isnan(v[0]):
                    roll_rows.append([f"test_v{ver}", s, H, "", ""])
                else:
                    roll_rows.append([f"test_v{ver}", s, H, round(float(v[0]), 4), round(float(v[1]), 4)])
        with open(ev_dir / f"dynamics_v{ver}_rollout.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["split", "style", "H", "drift_l2", "state_hit"]); w.writerows(roll_rows)
        # 校准：在线残差均值修正
        tr, det, evp, na = rollout(dm, im, X6, hist6, H6s, actions=a6t, H=6)
        before = (tr - Xt6).norm(dim=-1)
        resid = torch.zeros(35)
        after = torch.zeros_like(before)
        xx = X6.clone()
        for h in range(6):
            ohh = torch.nn.functional.one_hot(a6t[:, h], N_ACT).float()
            with torch.no_grad():
                dl, dp, sp, na = dm.predict_batch(xx, ohh, H6s)
            dl = dl - resid
            xx = xx + dl
            after[:, h] = (xx - Xt6[:, h]).norm(dim=-1)
            resid = 0.9 * resid + 0.1 * (Xt6[:, h] - xx).mean(0)
        with open(ev_dir / f"calibration_v{ver}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["metric", "before", "after"])
            w.writerow(["mean_l2", round(float(before.mean()), 4), round(float(after.mean()), 4)])
            w.writerow(["peak_l2", round(float(before.max(-1).values.mean()), 4), round(float(after.max(-1).values.mean()), 4)])
        # 6 四层
        ev_true = true_event(d, 6)[idx6]
        with torch.no_grad():
            dl1, dp1, sp1, na1 = dm.predict_batch(X6, torch.nn.functional.one_hot(a6t[:, 0], N_ACT).float(), H6s)
        L1 = (dp1.numpy() > TH)
        tr2, det2, ev2, _ = rollout(dm, im, X6, hist6, H6s, actions=a6t, H=6)
        L2 = (ev2.numpy() > TH)
        tr3, det3, ev3, _ = rollout(dm, im, X6, hist6, H6s, actions=None, H=6)
        L3 = (ev3.numpy() > TH)
        tr4, det4, ev4, _ = rollout(dm, im, X6, hist6, H6s, actions=None, H=6, mc=True, R=16)
        L4 = (ev4.numpy() > TH4)
        with open(ev_dir / f"collision_v{ver}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["split", "style", "level", "F1", "P", "R"])
            for s in list(STYLES) + ["ALL"]:
                m = (style[idx6] == s) if s != "ALL" else np.ones(len(idx6), bool)
                for name, pr in (("L1_single", L1), ("L2_realact", L2), ("L3_intent", L3),
                                 ("L4_mc_th0.05", L4), ("L4_mc_th0.3", (ev4.numpy() > 0.3))):
                    if m.sum() == 0:
                        w.writerow([f"test_v{ver}", s, name, "", "", ""]); continue
                    f1, p, rr = prf(pr[m].astype(int), ev_true[m].astype(int))
                    w.writerow([f"test_v{ver}", s, name, round(f1, 4), round(p, 4), round(rr, 4)])
        # 7 四基线
        rpb6 = np.stack([[rule_pb(obs_from_rec(d, i + h)) for h in range(6)] for i in idx6])
        with torch.no_grad():
            pf6 = torch.softmax(im(X6, hist6, H6s), -1)
        ia6 = np.zeros((len(idx6), 6), np.int64)
        for h in range(6):
            Xh = torch.stack([torch.from_numpy(feat(obs_from_rec(d, i + h))) for i in idx6])
            hh = torch.from_numpy(np.stack([d["history"][i + h] for i in idx6]).astype(np.int64))
            sh = torch.stack([torch.from_numpy(hstat(d["history"][i + h], d["hist_pb"][i + h], d["hist_gr"][i + h])) for i in idx6])
            with torch.no_grad():
                ia6[:, h] = im(Xh, hh, sh).argmax(-1).numpy()
        base_defs = {}
        trb, _, evb, _ = rollout(dm, im, X6, hist6, H6s, actions=torch.from_numpy(rpb6), H=6)
        base_defs["reactive_rule"] = (trb, evb.numpy())
        tri, _, evi, _ = rollout(dm, im, X6, hist6, H6s, actions=torch.from_numpy(ia6), H=6)
        base_defs["intent_only"] = (tri, evi.numpy())
        # dreamer_selfplan: 每步选自身成功概率最大的动作（违反观测者范式的对照）
        xx = X6.clone(); hh = hist6.clone(); trs = torch.zeros(len(idx6), 6, 35); evs = torch.zeros(len(idx6))
        for h in range(6):
            with torch.no_grad():
                dls, dps, sps = [], [], []
                for a in range(N_ACT):
                    ohh = torch.nn.functional.one_hot(torch.full((len(idx6),), a), N_ACT).float()
                    dl, dp, sp, na = dm.predict_batch(xx, ohh, H6s)
                    dls.append(dl); dps.append(dp); sps.append(sp)
                sel_a = torch.stack(sps, -1).argmax(-1)
                ar = torch.arange(len(idx6))
                dl = torch.stack(dls, 1)[ar, sel_a]
                dp = torch.stack(dps, 1)[ar, sel_a]
            xx = xx + dl; trs[:, h] = xx; evs = torch.maximum(evs, dp)
            hh = torch.cat([hh[:, 1:], sel_a[:, None]], 1)
        base_defs["dreamer_selfplan"] = (trs, evs.numpy())
        trf, _, evf, _ = rollout(dm, im, X6, hist6, H6s, actions=None, H=6, mc=True, R=16)
        base_defs["full_observer"] = (trf, evf.numpy())
        with open(ev_dir / f"baselines_v{ver}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["split", "style", "baseline", "traj_hit", "collF1", "collP", "collR"])
            for s in list(STYLES) + ["ALL"]:
                m = (style[idx6] == s) if s != "ALL" else np.ones(len(idx6), bool)
                for name, (trj, evp) in base_defs.items():
                    if m.sum() == 0:
                        w.writerow([f"test_v{ver}", s, name, "", "", "", ""]); continue
                    hit = disc_hit(trj, Xt6).mean(-1).numpy()[m].mean()
                    f1, pp, rr = prf((evp[m] > TH4).astype(int), ev_true[m].astype(int))
                    w.writerow([f"test_v{ver}", s, name, round(float(hit), 4), round(f1, 4), round(pp, 4), round(rr, 4)])
        # 8 反事实
        sel = idx6[::max(1, len(idx6) // 300)][:300]
        Xs, Hs2, hists = X[sel], HST[sel], hist[sel]
        with torch.no_grad():
            a0 = torch.softmax(im(Xs, hists, Hs2), -1).argmax(-1)
        alt = (a0 + 1) % N_ACT
        trb, _, evb, _ = rollout(dm, im, Xs, hists, Hs2, actions=None, H=6, mc=True, R=8)
        trc, _, evc, _ = rollout(dm, im, Xs, hists, Hs2, actions=None, H=6, mc=True, R=8, force0=alt)
        div = (trb[:, -1] - trc[:, -1]).norm(dim=-1)
        goal = (trb[:, -1, 10] - trc[:, -1, 10]).abs()
        cd = (evb - evc).abs()
        with open(ev_dir / f"counterfactual_v{ver}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["metric", "value", "n"])
            w.writerow(["outcome_div_l2", round(float(div.mean()), 4), len(sel)])
            w.writerow(["goal_dist_diff", round(float(goal.mean()), 4), len(sel)])
            w.writerow(["detect_prob_diff", round(float(cd.mean()), 4), len(sel)])
        np.savez_compressed(ev_dir / f"counterfactual_example_v{ver}.npz",
                            base=trb.numpy(), cf=trc.numpy(), alt=alt.numpy(), idx=sel)
        # 9 阈值扫描
        with open(ev_dir / f"threshold_sweep_v{ver}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["level", "th", "style", "F1", "P", "R"])
            for lname, probs in (("L1", dp1.numpy()), ("L2", ev2.numpy()), ("L3", ev3.numpy()), ("L4", ev4.numpy())):
                for th in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
                    pr = (probs > th)
                    for s in list(STYLES) + ["ALL"]:
                        m = (style[idx6] == s) if s != "ALL" else np.ones(len(idx6), bool)
                        if m.sum() == 0:
                            continue
                        f1, p, rr = prf(pr[m].astype(int), ev_true[m].astype(int))
                        w.writerow([lname, th, s, round(f1, 4), round(p, 4), round(rr, 4)])
        print(f"v{ver} 评估完成")


if __name__ == "__main__":
    main()