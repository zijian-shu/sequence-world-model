"""训练意图网络：v1=确定性数据(train_v0)，v2=随机性数据(train_v2)；full/nohist 两变体。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features import feat, hstat, HIST_K, N_ACT  # noqa: E402
from models.intent import IntentNet  # noqa: E402


def build(npz_path: Path):
    d = np.load(npz_path, allow_pickle=True)
    n = len(d["action"])
    X = np.zeros((n, 35), np.float32)
    HS = np.zeros((n, 3), np.float32)
    for i in range(n):
        obs = {k: d[k][i] for k in ("adj", "host", "blocked", "obs_mask", "pos", "target", "alerts", "history")}
        X[i] = feat(obs)
        HS[i] = hstat(d["history"][i], d["hist_pb"][i], d["hist_gr"][i])
    return (torch.from_numpy(X), torch.from_numpy(d["history"].astype(np.int64)),
            torch.from_numpy(HS), torch.from_numpy(d["action"].astype(np.int64)))


def train_one(version: str, use_history: bool, epochs: int = 40):
    tr = build(ROOT / f"data/train_v{version}.npz")
    va = build(ROOT / f"data/val_v{version}.npz")
    model = IntentNet(use_history=use_history)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    lossf = torch.nn.CrossEntropyLoss()
    n = len(tr[3])
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for b in range(0, n, 256):
            idx = perm[b:b + 256]
            opt.zero_grad()
            logit = model(tr[0][idx], tr[1][idx], tr[2][idx])
            loss = lossf(logit, tr[3][idx])
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        if (ep + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                acc = (model(va[0], va[1], va[2]).argmax(-1) == va[3]).float().mean()
            print(f"  v{version} hist={use_history} ep{ep+1} loss={tot/n:.4f} val_acc={acc:.4f}")
    tag = "full" if use_history else "nohist"
    out = ROOT / f"checkpoints/intent_v{version}_{tag}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "use_history": use_history,
                "feat_dim": model.feat_dim}, out)
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=["0", "2"], default="2")
    p.add_argument("--epochs", type=int, default=40)
    a = p.parse_args()
    # 数据文件名 v0/v2，模型版本号 v1(确定性)/v2(随机)
    data_ver = "0" if a.version == "0" else "2"
    for uh in (True, False):
        train_one(data_ver, uh, a.epochs)