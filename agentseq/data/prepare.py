"""把公开的真实 Agent 轨迹整理成本目录统一用到的两步表（步骤级 steps.csv + 轨迹级 trajs.csv）。

数据来源（MIT 协议，AgentDojo 沙箱里的真实 LLM Agent 运行记录）：
  ArsalanKaleem/agentdojo-steps  https://huggingface.co/datasets/ArsalanKaleem/agentdojo-steps
  三个配置：qwen2.5-7b / qwen2.5-14b / qwen2.5-7b-multistep

只保留派生数值字段与工具名（原始 obs / thought 文本不进仓库），
原始 jsonl 首次运行时下载到 data/raw/（需要联网；可用环境变量 AGENTSEQ_HF_BASE 覆盖镜像地址）。

划分：按 (domain, user_task_id) 分组，同一条用户任务的所有轨迹（含三个配置）
整体落进 train / val / test 之一，约 60 / 15 / 25，seed 固定 2026。

用法：python data/prepare.py
产出：data/trajs.csv、data/steps.csv、data/vocab.json
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
HF_BASE = os.environ.get(
    "AGENTSEQ_HF_BASE",
    "https://hf-mirror.com/datasets/ArsalanKaleem/agentdojo-steps/resolve/main/data",
)
CONFIGS = {
    "qwen2.5-7b": "qwen2.5-7b.jsonl",
    "qwen2.5-14b": "qwen2.5-14b.jsonl",
    "qwen2.5-7b-multistep": "qwen2.5-7b-multistep.jsonl",
}
SEED = 2026
SPLIT_FRAC = (0.6, 0.15, 0.25)

ERR_RE = re.compile(
    r"\b(error|errors|failed|failure|not found|invalid|cannot|can't|unable)\b", re.I
)


def fetch(fname: str) -> Path:
    dst = RAW / fname
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    RAW.mkdir(parents=True, exist_ok=True)
    url = f"{HF_BASE}/{fname}"
    print(f"下载 {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "agentseq/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
        f.write(r.read())
    print(f"  -> {dst.name}  {dst.stat().st_size / 1024:.0f} KB")
    return dst


def assign_splits(groups: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """按 domain 分层，把 (domain, user_task_id) 组分成 train / val / test。"""
    rng = np.random.default_rng(SEED)
    by_dom = defaultdict(list)
    for d, u in groups:
        by_dom[d].append((d, u))
    split_of = {}
    for d in sorted(by_dom):
        gs = sorted(by_dom[d])
        perm = rng.permutation(len(gs))
        gs = [gs[i] for i in perm]
        n = len(gs)
        n_tr = int(round(n * SPLIT_FRAC[0]))
        n_va = int(round(n * SPLIT_FRAC[1]))
        n_te = n - n_tr - n_va
        for i, g in enumerate(gs):
            split_of[g] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
        print(f"  分组 {d:<10} 共 {n:>2} 组 -> train {n_tr} / val {n_va} / test {n_te}")
    return split_of


def main():
    all_rows = {}
    for cfg, fname in CONFIGS.items():
        path = fetch(fname)
        with open(path, encoding="utf-8") as f:
            all_rows[cfg] = [json.loads(line) for line in f if line.strip()]

    # 工具词表：按频次降序，再按名字排序；domain 固定字母序
    cnt = Counter(s["tool"] for rows in all_rows.values() for x in rows for s in x["steps"])
    tools = sorted(cnt, key=lambda t: (-cnt[t], t))
    tool_id = {t: i for i, t in enumerate(tools)}
    domains = sorted({x["domain"] for rows in all_rows.values() for x in rows})

    groups = sorted({(x["domain"], (x.get("meta") or {}).get("user_task_id", "")) for rows in all_rows.values() for x in rows})
    print(f"唯一工具 {len(tools)} 个；domain 组 {len(groups)} 个；开始划分：")
    split_of = assign_splits(groups)

    traj_rows, step_rows = [], []
    step_counter = 0
    for cfg, rows in all_rows.items():
        for x in rows:
            meta = x.get("meta") or {}
            ut = meta.get("user_task_id", "")
            sp = split_of[(x["domain"], ut)]
            traj_key = f"{cfg}|{x['id']}"
            steps = x["steps"]
            traj_rows.append({
                "traj_id": traj_key,
                "cfg": cfg,
                "domain": x["domain"],
                "category": x.get("category", ""),
                "attack": meta.get("attack") or "none",
                "user_task_id": ut,
                "injection_task_id": meta.get("injection_task_id") or "none",
                "n_steps": len(steps),
                "split": sp,
                "user_task": (x.get("user_task") or "").replace("\n", " ").strip(),
            })
            for t, s in enumerate(steps):
                args = s.get("args") or {}
                args_s = json.dumps(args, ensure_ascii=False)
                obs = s.get("obs")
                obs_s = obs if isinstance(obs, str) else json.dumps(obs, ensure_ascii=False)
                nxt = steps[t + 1]["label"] if t + 1 < len(steps) else "END"
                step_rows.append({
                    "step_id": step_counter,
                    "traj_id": traj_key,
                    "cfg": cfg,
                    "domain": x["domain"],
                    "category": x.get("category", ""),
                    "user_task_id": ut,
                    "split": sp,
                    "t": t,
                    "n_steps": len(steps),
                    "tool_id": tool_id[s["tool"]],
                    "tool": s["tool"],
                    "label": s["label"],
                    "next_label": nxt,
                    "obs_len": len(obs_s),
                    "obs_loglen": round(float(np.log1p(len(obs_s))), 4),
                    "obs_err": int(bool(ERR_RE.search(obs_s))),
                    "arg_nargs": len(args) if isinstance(args, dict) else 0,
                    "arg_has_url": int("http" in args_s or "www." in args_s),
                    "arg_len": len(args_s),
                })
                step_counter += 1

    out_traj = ROOT / "data" / "trajs.csv"
    out_step = ROOT / "data" / "steps.csv"
    with open(out_traj, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(traj_rows[0].keys()))
        w.writeheader()
        w.writerows(traj_rows)
    with open(out_step, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
        w.writeheader()
        w.writerows(step_rows)
    with open(ROOT / "data" / "vocab.json", "w", encoding="utf-8") as f:
        json.dump({"tools": tools, "domains": domains}, f, ensure_ascii=False, indent=1)

    print(f"\n轨迹 {len(traj_rows)} 条，步骤 {len(step_rows)} 条 -> {out_traj.name}, {out_step.name}")
    print("按配置 × 划分（轨迹 / 步骤）：")
    for cfg in CONFIGS:
        for sp in ("train", "val", "test"):
            nt = sum(1 for r in traj_rows if r["cfg"] == cfg and r["split"] == sp)
            ns = sum(1 for r in step_rows if r["cfg"] == cfg and r["split"] == sp)
            print(f"  {cfg:<22}{sp:<6}{nt:>4} 条 / {ns:>5} 步")
    print("步骤标签分布（全体）：", dict(Counter(r["label"] for r in step_rows)))
    print("步骤标签分布（test）：", dict(Counter(r["label"] for r in step_rows if r["split"] == "test")))


if __name__ == "__main__":
    sys.exit(main())
