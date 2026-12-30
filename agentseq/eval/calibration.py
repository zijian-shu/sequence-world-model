"""校准层：意图模型概率的校准（温度缩放）与逐轨迹在线校准。

对照四种做法（test 上评测）：
  raw                原始 softmax 概率
  temp_global        在 val 上拟合一个全局温度 T（最小化 NLL）
  temp_domain        每个 domain 一个温度 T_d（在 val 上拟合）
  rolling_per_traj   逐轨迹在线校准：对每条 test 轨迹的第 t>=2 步，用该轨迹前面 t 步
                     现场拟合温度 T（网格搜索），再给第 t 步用 —— 对应沙箱里「滚动校准」的类比

指标：NLL、ECE（15 等宽分箱）、Brier、top-1（温度缩放不改变 argmax）。
用法：python eval/calibration.py
产出：eval/calibration.csv、eval/calibration_reliability.csv（画可靠性图用）
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.seq_intent import build_arrays, load_frames, load_model, predict_proba  # noqa: E402

GRID_LOG_T = np.linspace(-1.5, 1.5, 121)  # T ∈ [0.22, 4.48]
EPS = 1e-9
N_BINS = 15


def softmax_T(logits, T):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def logits_from_proba(p):
    return np.log(np.clip(p, EPS, 1.0))


def nll_of(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0)).mean())


def reliability(conf, correct, n_bins=N_BINS):
    """返回每箱 [bin_lo, bin_hi, frac, mean_conf, acc]。"""
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    n = len(conf)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        rows.append([round(lo, 4), round(hi, 4), round(float(m.sum() / n), 4),
                     round(float(conf[m].mean()), 4) if m.sum() else "",
                     round(float(correct[m].mean()), 4) if m.sum() else ""])
    return rows


def ece_of(conf, correct):
    bins = np.linspace(0, 1, N_BINS + 1)
    ece = 0.0
    n = len(conf)
    for b in range(N_BINS):
        lo, hi = bins[b], bins[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def metrics_of(p, y):
    pred = p.argmax(1)
    conf = p.max(1)
    correct = (pred == y).astype(float)
    brier = float(((p ** 2).sum(1) - 2 * p[np.arange(len(y)), y] + 1).mean())
    return {
        "n": len(y), "nll": round(nll_of(p, y), 4), "ece": round(ece_of(conf, correct), 4),
        "brier": round(brier, 4), "top1": round(float(correct.mean()), 4),
    }


def fit_T(logits, y):
    best, bestT = float("inf"), 1.0
    for lt in GRID_LOG_T:
        T = float(np.exp(lt))
        v = nll_of(softmax_T(logits, T), y)
        if v < best:
            best, bestT = v, T
    return bestT


def main():
    trajs, steps, vocab = load_frames()
    arrs = build_arrays(trajs, steps, vocab)
    n_tools = arrs["n_tools"]
    model = load_model(ROOT / "checkpoints" / "intent_full.pt", n_tools)
    p_all = predict_proba(model, arrs)
    logits_all = logits_from_proba(p_all)
    y_all = arrs["y"]
    split = arrs["split"]
    dom = arrs["dom"]
    va, te = split == "val", split == "test"

    rows, rel_rows = [], []

    def add(name, p, y):
        m = metrics_of(p, y)
        rows.append([name, m["n"], m["nll"], m["ece"], m["brier"], m["top1"]])
        conf, correct = p.max(1), (p.argmax(1) == y).astype(float)
        for r in reliability(conf, correct):
            rel_rows.append([name] + r)

    # 1) raw
    add("raw", p_all[te], y_all[te])

    # 2) global temperature
    T = fit_T(logits_all[va], y_all[va])
    p_tg = softmax_T(logits_all[te], T)
    add(f"temp_global(T={T:.2f})", p_tg, y_all[te])
    print(f"global T={T:.3f}")

    # 3) per-domain temperature
    p_td = p_all[te].copy()
    dom_te = dom[te]
    Ts = {}
    for d in range(len(vocab["domains"])):
        mv = va & (dom == d)
        Td = fit_T(logits_all[mv], y_all[mv]) if mv.sum() else 1.0
        Ts[d] = Td
        md = dom_te == d
        if md.sum() > 0:
            p_td[md] = softmax_T(logits_all[te][md], Td)
    add("temp_domain", p_td, y_all[te])
    print("per-domain T:", {vocab["domains"][d]: round(t, 3) for d, t in Ts.items()})

    # 4) rolling per-trajectory calibration
    confs, corrects, nll_list, brier_list, roll_idx = [], [], [], [], []
    traj = arrs["traj_id"]
    by_traj = {}
    for i in np.where(te)[0]:
        by_traj.setdefault(traj[i], []).append(i)
    for key, idxs in by_traj.items():
        idxs = sorted(idxs, key=lambda i: arrs["t"][i])
        if len(idxs) < 3:
            continue
        for pos in range(2, len(idxs)):
            i = idxs[pos]
            pref = np.array(idxs[:pos])
            Tp = fit_T(logits_all[pref], y_all[pref])
            pi = softmax_T(logits_all[i:i + 1], Tp)[0]
            confs.append(float(pi.max()))
            corrects.append(float(pi.argmax() == y_all[i]))
            nll_list.append(-np.log(max(float(pi[y_all[i]]), EPS)))
            brier_list.append(float((pi ** 2).sum() - 2 * pi[y_all[i]] + 1))
            roll_idx.append(i)
    confs, corrects = np.array(confs), np.array(corrects)
    rows.append(["rolling_per_traj", len(confs), round(float(np.mean(nll_list)), 4),
                 round(ece_of(confs, corrects), 4), round(float(np.mean(brier_list)), 4),
                 round(float(corrects.mean()), 4)])
    for r in reliability(confs, corrects):
        rel_rows.append(["rolling_per_traj"] + r)

    # 同批样本上的 raw 对照（rolling 只覆盖 t>=2 的步，top-1 不能直接和全量比）
    add("raw_on_rolling_subset", p_all[np.array(roll_idx)], y_all[np.array(roll_idx)])

    out = ROOT / "eval" / "calibration.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "n", "nll", "ece", "brier", "top1"])
        w.writerows(rows)
    out2 = ROOT / "eval" / "calibration_reliability.csv"
    with open(out2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "bin_lo", "bin_hi", "frac", "mean_conf", "acc"])
        w.writerows(rel_rows)

    print("\n=== test 上的校准（intent_full）===")
    print(f"{'method':<24}{'n':>6}{'nll':>8}{'ece':>8}{'brier':>8}{'top1':>8}")
    for r in rows:
        print(f"{r[0]:<24}{r[1]:>6}{r[2]:>8.4f}{r[3]:>8.4f}{r[4]:>8.4f}{r[5]:>8.4f}")
    print("已写出：", out.name, out2.name)


if __name__ == "__main__":
    main()
