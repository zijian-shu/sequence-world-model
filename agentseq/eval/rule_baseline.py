"""规则基线：在真实 Agent 轨迹的下一步工具预测上，和学习的意图模型对照。

三条不看学习的规则（都只在 train 划分上统计，对 test 划分打分）：
  unigram         P(工具 | domain)：只看这个套件里哪个工具最常被调用
  bigram          一阶马尔可夫：P(工具_t | 工具_{t-1}, domain)，向 unigram 做 Dirichlet 平滑
  repeat_last     直接猜「上一次调用的工具」（t=0 时退回 unigram）

口径与意图模型完全一致：预测空间按 domain 的可用工具集掩码，报 top-1 / top-2。

用法：python eval/rule_baseline.py
产出：eval/rule_baseline.csv
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.seq_intent import load_frames  # noqa: E402

CFGS = ("ALL", "qwen2.5-7b", "qwen2.5-14b", "qwen2.5-7b-multistep")
DOMS = ("ALL", "banking", "slack", "travel", "workspace")
CATS = ("ALL", "benign", "failed_attack", "attacked")
ALPHA = 0.5     # unigram 的加性平滑
BIGRAM_A = 5.0  # bigram -> unigram 的 Dirichlet 伪计数


def main():
    trajs, steps, vocab = load_frames()
    n_tools = len(vocab["tools"])
    dom_id = {d: i for i, d in enumerate(vocab["domains"])}

    tr = steps[steps["split"] == "train"]
    # domain 工具集（全部数据并集，静态环境属性）
    dom_tools = defaultdict(set)
    for d, t in zip(steps["domain"], steps["tool_id"]):
        dom_tools[d].add(int(t))

    uni = {}   # (dom, tool) -> prob
    for d in vocab["domains"]:
        cnt = np.zeros(n_tools)
        sub = tr[tr["domain"] == d]
        for t in sub["tool_id"]:
            cnt[int(t)] += 1
        allowed = np.array(sorted(dom_tools[d]))
        p = np.full(n_tools, -1.0)
        p[allowed] = (cnt[allowed] + ALPHA) / (cnt[allowed].sum() + ALPHA * len(allowed))
        uni[d] = p

    bi = defaultdict(lambda: defaultdict(float))  # (dom, prev) -> {tool: count}
    prev_tool = {}
    for row in tr.itertuples(index=False):
        key = row.traj_id
        if row.t == 0:
            pv = None
        else:
            pv = prev_tool.get(key)
        if pv is not None:
            bi[(row.domain, int(pv))][int(row.tool_id)] += 1
        prev_tool[key] = int(row.tool_id)

    def bigram_probs(d, pv):
        if pv is None or (d, int(pv)) not in bi:
            return uni[d]
        cnt = bi[(d, int(pv))]
        tot = sum(cnt.values())
        p = np.zeros(n_tools)
        allowed = np.array(sorted(dom_tools[d]))
        base = uni[d]
        for t in allowed:
            p[t] = (cnt.get(int(t), 0.0) + BIGRAM_A * max(base[t], 0.0)) / (tot + BIGRAM_A)
        p[~np.isin(np.arange(n_tools), allowed)] = -1.0
        return p

    # 预先算每个样本的 prev_tool
    prev_by_step = {}
    last = {}
    for row in steps.itertuples(index=False):
        key = row.traj_id
        if row.t == 0:
            prev_by_step[row.step_id] = None
        else:
            prev_by_step[row.step_id] = last.get(key)
        last[key] = int(row.tool_id)

    te = steps[steps["split"] == "test"].reset_index(drop=True)
    n = len(te)
    preds = {r: np.zeros(n, np.int64) for r in ("unigram", "bigram", "repeat_last")}
    top2 = {r: np.zeros(n, np.int64) for r in ("unigram", "bigram", "repeat_last")}
    for i, row in enumerate(te.itertuples(index=False)):
        d = row.domain
        pv = prev_by_step[row.step_id]
        for r, p in (("unigram", uni[d]), ("bigram", bigram_probs(d, pv)),
                     ("repeat_last", None)):
            if r == "repeat_last":
                if pv is not None:
                    preds[r][i] = int(pv)
                else:
                    preds[r][i] = int(np.argmax(uni[d]))
                # top2：prev 与 unigram 第二
                order = np.argsort(uni[d])[::-1]
                top2[r][i] = order[0] if order[0] != preds[r][i] else (order[1] if len(order) > 1 else preds[r][i])
            else:
                order = np.argsort(p)[::-1]
                preds[r][i] = int(order[0])
                top2[r][i] = int(order[1])

    y = te["tool_id"].to_numpy(np.int64)
    cfg_arr = te["cfg"].to_numpy()
    dom_arr = te["domain"].to_numpy()
    cat_arr = te["category"].to_numpy()

    rows = []
    for rule in ("unigram", "bigram", "repeat_last"):
        for cfg in CFGS:
            for dom in DOMS:
                for cat in CATS:
                    m = np.ones(n, bool)
                    if cfg != "ALL":
                        m &= cfg_arr == cfg
                    if dom != "ALL":
                        m &= dom_arr == dom
                    if cat != "ALL":
                        m &= cat_arr == cat
                    if m.sum() == 0:
                        continue
                    t1 = float((preds[rule][m] == y[m]).mean())
                    t2 = float(((top2[rule][m] == y[m]) | (preds[rule][m] == y[m])).mean())
                    rows.append(["test", rule, cfg, dom, cat, int(m.sum()), round(t1, 4), round(t2, 4)])

    out = ROOT / "eval" / "rule_baseline.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "rule", "cfg", "domain", "category", "n", "top1", "top2"])
        w.writerows(rows)

    print("test 全体（cfg=ALL, domain=ALL, category=ALL）：")
    for r in rows:
        if r[2] == "ALL" and r[3] == "ALL" and r[4] == "ALL":
            print(f"  {r[1]:<12} n={r[5]:<5} top1={r[6]:.4f} top2={r[7]:.4f}")
    print("按 domain（cfg=ALL, category=ALL）：")
    for r in rows:
        if r[1] == "bigram" and r[2] == "ALL" and r[4] == "ALL" and r[3] != "ALL":
            print(f"  {r[3]:<10} n={r[5]:<4} top1={r[6]:.4f} top2={r[7]:.4f}")
    print("已写出：", out)


if __name__ == "__main__":
    main()
