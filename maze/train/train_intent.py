"""训练意图预测模型（完整版 + 免历史消融版），输出按风格指标表。

用法：python train/train_intent.py
产出：
  checkpoints/intent_v0_full.pt / intent_v0_nohist.pt
  eval/intent_v2_metrics.csv   （split × style × 变体 的 Top-1 / Top-2）
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.intent import IntentNet, build_features, predict_proba  # noqa: E402

SEED = 2026
EPOCHS = 100
PATIENCE = 15
BS = 256
LR = 1e-3
STYLES = ("shortest", "greedy", "careless", "explorer")


def load(split):
    d = np.load(ROOT / "data" / f"{split}.npz", allow_pickle=True)
    return build_features({k: d[k] for k in d.files})


def train_variant(name, use_history, train_f, val_f):
    torch.manual_seed(SEED)
    model = IntentNet(train_f["x"].shape[1], use_history=use_history)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss()

    xt = torch.from_numpy(train_f["x"]); ht = torch.from_numpy(train_f["hist"])
    hst = torch.from_numpy(train_f["hstat"])
    yt = torch.from_numpy(train_f["y"])
    xv = torch.from_numpy(val_f["x"]); hv = torch.from_numpy(val_f["hist"])
    hsv = torch.from_numpy(val_f["hstat"])
    yv = torch.from_numpy(val_f["y"])

    best, best_state, bad = float("inf"), None, 0
    n = len(xt)
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BS):
            idx = perm[i:i + BS]
            opt.zero_grad()
            loss = lossf(model(xt[idx], ht[idx], hst[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(lossf(model(xv, hv, hsv), yv))
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    ckpt = ROOT / "checkpoints" / f"intent_v2_{name}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    torch.save({"state": best_state, "use_history": use_history,
                "feat_dim": train_f["x"].shape[1]}, ckpt)
    print(f"[{name}] epochs={ep + 1} best_val_loss={best:.4f} "
          f"time={time.time() - t0:.1f}s -> {ckpt.name}")
    return model


def metrics_rows(model, feats_by_split, variant):
    rows = []
    for split, f in feats_by_split.items():
        p = predict_proba(model, f)
        pred = p.argmax(1)
        top2 = np.argsort(p, axis=1)[:, -2:]
        for style in STYLES + ("ALL",):
            m = np.ones(len(f["y"]), bool) if style == "ALL" else (f["style"] == style)
            t1 = float((pred[m] == f["y"][m]).mean())
            t2 = float((top2[m] == f["y"][m][:, None]).any(1).mean())
            rows.append([split, style, variant, int(m.sum()), round(t1, 4), round(t2, 4)])
    return rows


def main():
    feats = {"train_v2": load("train_v2"), "val_v2": load("val_v2"), "test_v2": load("test_v2")}
    print("特征维度:", feats["train_v2"]["x"].shape[1])

    rows = []
    for name, use_hist in (("full", True), ("nohist", False)):
        model = train_variant(name, use_hist, feats["train_v2"], feats["val_v2"])
        rows += metrics_rows(model, feats, name)

    out = ROOT / "eval" / "intent_v2_metrics.csv"
    with open(out, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["split", "style", "variant", "n", "top1", "top2"])
        w.writerows(rows)

    print("\ntest_v2 按风格 Top-1（对照规则基线）：")
    rule = {}
    with open(ROOT / "eval" / "rule_baseline_v2.csv", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            if r["split"] == "test_v2":
                rule[r["style"]] = float(r["top1"])
    print(f"{'style':<10}{'rule':>8}{'full':>8}{'nohist':>8}")
    for style in STYLES + ("ALL",):
        full = next(r for r in rows if r[0] == "test_v2" and r[1] == style and r[2] == "full")
        nh = next(r for r in rows if r[0] == "test_v2" and r[1] == style and r[2] == "nohist")
        rb = rule.get(style)
        rbs = f"{rb:.1%}" if rb is not None else "  —"
        print(f"{style:<10}{rbs:>8}{full[4]:>8.1%}{nh[4]:>8.1%}")
    print(f"\n已写出：{out}")


if __name__ == "__main__":
    main()
