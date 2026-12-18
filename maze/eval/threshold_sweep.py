"""MC 碰撞阈值扫描：在 10 组现场预测点上扫 th，并对照冻结大样本 L4(H=6, ALL)。

目的：用数据定 MC 碰撞概率的判定阈值（召回/误报权衡），而不是拍脑袋。
输出：终端表 + eval/threshold_sweep10_v2.csv + figures/threshold_sweep_v2.png
"""
import sys, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
THS = [0.05, 0.1, 0.2, 0.3, 0.5]


def prf(pred, true):
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f = 2 * p * r / max(p + r, 1e-9)
    return p, r, f, tp, fp, fn


def main():
    rows10 = list(csv.DictReader(open(ROOT / "eval" / "predict_batch10_v2.csv", encoding="utf-8")))
    prob = np.array([float(r["mc_coll_prob"]) for r in rows10])
    true = np.array([int(r["true_coll"]) for r in rows10], bool)
    spot = []
    for th in THS:
        p, r, f, tp, fp, fn = prf(prob > th, true)
        spot.append([th, round(p, 3), round(r, 3), round(f, 3), tp, fp, fn])
    frozen = {}
    for r in csv.DictReader(open(ROOT / "eval" / "collision_analysis_v2.csv", encoding="utf-8")):
        if r["level"].startswith("L4_mc_th") and r["style"] == "ALL" and r["horizon"] == "6":
            frozen[float(r["level"].split("th")[1])] = (float(r["precision"]), float(r["recall"]), float(r["f1"]))
    print("10组现场点 MC 阈值扫描（H=6, R=32）")
    print(f"{'th':>5} {'P':>7} {'R':>7} {'F1':>7} {'TP':>3} {'FP':>3} {'FN':>3}")
    for s in spot:
        print(f"{s[0]:5.2f} {s[1]:7.3f} {s[2]:7.3f} {s[3]:7.3f} {s[4]:3d} {s[5]:3d} {s[6]:3d}")
    print("\n冻结大样本 L4 (H=6, ALL, n=600, R=16) 对照")
    for th in sorted(frozen):
        p, r, f = frozen[th]
        print(f"{th:5.2f} {p:7.3f} {r:7.3f} {f:7.3f}")
    out = ROOT / "eval" / "threshold_sweep10_v2.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["th", "precision", "recall", "f1", "tp", "fp", "fn"]); w.writerows(spot)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([s[0] for s in spot], [s[3] for s in spot], "o-", color="#1a73e8", label="spot n=10 (R=32)")
    fx = sorted(frozen); ax.plot(fx, [frozen[t][2] for t in fx], "s--", color="#188038", label="frozen ALL n=600 (R=16)")
    ax.set_xlabel("MC collision threshold"); ax.set_ylabel("F1"); ax.grid(alpha=0.3); ax.legend()
    ax.set_title("MC threshold sweep: spot-10 vs frozen large sample")
    fig.tight_layout(); fo = ROOT / "figures" / "threshold_sweep_v2.png"; fig.savefig(fo, dpi=150)
    print("\ncsv:", out); print("fig:", fo)


if __name__ == "__main__":
    main()