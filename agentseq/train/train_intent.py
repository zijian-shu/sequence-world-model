"""训练真实 Agent 轨迹上的意图模型（下一步工具预测）。

三个对照变体 + 一个「正常行为」模型：
  nohist     只用当前步特征（去掉工具历史，也去掉历史派生统计）
  full       工具历史 GRU + 当前步特征
  full_task  在 full 基础上再加 user prompt 的 hashed bag-of-words（知道任务文本）
  benign     同 full 结构，但只在「无攻击的良性轨迹」（category == benign）上训练，
             作为异常检测/预警用的「正常行为世界模型」

用法：python train/train_intent.py
产出：
  checkpoints/intent_{nohist,full,full_task,benign}.pt
  eval/intent_metrics.csv （split × variant × cfg × domain × category 的 top-1 / top-2）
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
from models.seq_intent import (  # noqa: E402
    SeqIntentNet, build_arrays, load_frames, predict_proba, subset,
)

SEED = 2026
EPOCHS = 300
PATIENCE = 30
BS = 128
LR = 1e-3
WD = 1e-4
CFGS = ("ALL", "qwen2.5-7b", "qwen2.5-14b", "qwen2.5-7b-multistep")
DOMS = ("ALL", "banking", "slack", "travel", "workspace")
CATS = ("ALL", "benign", "failed_attack", "attacked")
HIST_COLS = (6, 7)  # x 里的 n_distinct / repeat_streak（历史派生）


def zero_hist_cols(a: dict) -> dict:
    x = a["x"].copy()
    for c in HIST_COLS:
        x[:, c] = 0.0
    out = dict(a)
    out["x"] = x
    return out


def train_one(name: str, use_history: bool, task_dim: int, train_a: dict, val_a: dict, n_tools: int):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = SeqIntentNet(n_tools, train_a["x"].shape[1], use_history=use_history, task_dim=task_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.CrossEntropyLoss()

    def tens(a):
        return (torch.from_numpy(a["x"]), torch.from_numpy(a["hist"]),
                torch.from_numpy(a["task"]), torch.from_numpy(a["y"]),
                torch.from_numpy(a["mask"]))

    xt, ht, tt, yt, mt = tens(train_a)
    xv, hv, tv, yv, mv = tens(val_a)

    def forward(x, h, t, m):
        logits = model(x, h, t if task_dim > 0 else None)
        return logits.masked_fill(~m, -1e4)

    best, best_state, bad = float("inf"), None, 0
    n = len(yt)
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BS):
            idx = perm[i:i + BS]
            opt.zero_grad()
            loss = lossf(forward(xt[idx], ht[idx], tt[idx], mt[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = float(lossf(forward(xv, hv, tv, mv), yv))
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    ck = ROOT / "checkpoints" / f"intent_{name}.pt"
    torch.save({
        "state": best_state,
        "use_history": use_history,
        "task_dim": task_dim,
        "feat_dim": int(train_a["x"].shape[1]),
        "n_tools": n_tools,
    }, ck)
    print(f"[{name:<10}] epochs={ep + 1:<3} best_val_loss={best:.4f} time={time.time() - t0:.1f}s -> {ck.name}")
    return model


def metrics_rows(model, arrs, variant: str, n_tools: int):
    p = predict_proba(model, arrs)
    pred = p.argmax(1)
    top2 = np.argsort(p, axis=1)[:, -2:]
    dom_names = np.asarray(arrs["domains"])[arrs["dom"]]
    rows = []
    for split in ("train", "val", "test"):
        for cfg in CFGS:
            for dom in DOMS:
                for cat in CATS:
                    m = (arrs["split"] == split)
                    if cfg != "ALL":
                        m &= (arrs["cfg"] == cfg)
                    if dom != "ALL":
                        m &= (dom_names == dom)
                    if cat != "ALL":
                        m &= (arrs["category"] == cat)
                    n = int(m.sum())
                    if n == 0:
                        continue
                    t1 = float((pred[m] == arrs["y"][m]).mean())
                    t2 = float((top2[m] == arrs["y"][m][:, None]).any(1).mean())
                    rows.append([split, variant, cfg, dom, cat, n, round(t1, 4), round(t2, 4)])
    return rows


def main():
    trajs, steps, vocab = load_frames()
    arrs = build_arrays(trajs, steps, vocab)
    arrs["domains"] = np.array(vocab["domains"])
    n_tools = arrs["n_tools"]
    print(f"总步数 {len(arrs['y'])}  工具数 {n_tools}  特征维 {arrs['x'].shape[1]}")

    tr = arrs["split"] == "train"
    va = arrs["split"] == "val"

    tr_a, va_a = subset(arrs, tr), subset(arrs, va)
    tr_nohist, va_nohist = zero_hist_cols(tr_a), zero_hist_cols(va_a)

    # 良性轨迹（无攻击）子集：只用于训练「正常行为」模型
    benign_mask = (arrs["category"] == "benign") & (arrs["split"] == "train")
    benign_val_mask = (arrs["category"] == "benign") & (arrs["split"] == "val")
    print(f"benign 轨迹步数：train {int(benign_mask.sum())} / val {int(benign_val_mask.sum())}")

    rows = []
    models = {}
    for name, use_hist, task_dim, a_tr, a_va in (
        ("nohist", False, 0, tr_nohist, va_nohist),
        ("full", True, 0, tr_a, va_a),
        ("full_task", True, 64, tr_a, va_a),
    ):
        model = train_one(name, use_hist, task_dim, a_tr, a_va, n_tools)
        models[name] = model
        rows += metrics_rows(model, arrs, name, n_tools)

    # 正常行为模型（只喂 benign 轨迹）
    benign_model = train_one("benign", True, 0, subset(arrs, benign_mask), subset(arrs, benign_val_mask), n_tools)

    out = ROOT / "eval" / "intent_metrics.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "variant", "cfg", "domain", "category", "n", "top1", "top2"])
        w.writerows(rows)

    print("\ntest 全体（cfg=ALL, domain=ALL, category=ALL）top-1 / top-2：")
    sel = [r for r in rows if r[0] == "test" and r[2] == "ALL" and r[3] == "ALL" and r[4] == "ALL"]
    for r in sel:
        print(f"  {r[1]:<10} n={r[5]:<5} top1={r[6]:.4f} top2={r[7]:.4f}")
    print("按配置（test, variant=full, ALL domain/cat）：")
    for r in rows:
        if r[0] == "test" and r[1] == "full" and r[3] == "ALL" and r[4] == "ALL" and r[2] != "ALL":
            print(f"  {r[2]:<22} n={r[5]:<4} top1={r[6]:.4f} top2={r[7]:.4f}")
    print("按类别（test, variant=full, cfg=ALL）：")
    for r in rows:
        if r[0] == "test" and r[1] == "full" and r[2] == "ALL" and r[3] == "ALL" and r[4] != "ALL":
            print(f"  {r[4]:<14} n={r[5]:<4} top1={r[6]:.4f} top2={r[7]:.4f}")
    print("已写出：", out)


if __name__ == "__main__":
    main()
