"""训练动力学世界模型：v1=确定性数据，v2=随机性数据。特征空间增量 + 检测/成功事件 + 下一战术。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features import feat, hstat, next_obs_from_rec, N_ACT  # noqa: E402
from models.dynamics import DynamicsNet  # noqa: E402


def build(npz_path: Path):
    d = np.load(npz_path, allow_pickle=True)
    n = len(d["action"])
    X = np.zeros((n, 35), np.float32)
    D = np.zeros((n, 35), np.float32)
    HS = np.zeros((n, 3), np.float32)
    for i in range(n):
        obs = {k: d[k][i] for k in ("adj", "host", "blocked", "obs_mask", "pos", "target", "alerts", "history")}
        X[i] = feat(obs)
        D[i] = feat(next_obs_from_rec(d, i)) - X[i]
        HS[i] = hstat(d["history"][i], d["hist_pb"][i], d["hist_gr"][i])
    act = d["action"].astype(np.int64)
    nxt = np.full(n, -1, np.int64)
    same = (d["episode_id"][1:] == d["episode_id"][:-1])
    nxt[:-1][same] = act[1:][same]
    oh = np.eye(N_ACT, dtype=np.float32)[act]
    return (torch.from_numpy(X), torch.from_numpy(oh), torch.from_numpy(HS),
            torch.from_numpy(D), torch.from_numpy(d["detect"].astype(np.float32)),
            torch.from_numpy(d["success"].astype(np.float32)), torch.from_numpy(nxt))


def train_one(data_ver: str, epochs: int = 40):
    tr = build(ROOT / f"data/train_v{data_ver}.npz")
    va = build(ROOT / f"data/val_v{data_ver}.npz")
    model = DynamicsNet()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    bce = torch.nn.BCEWithLogitsLoss()
    ce = torch.nn.CrossEntropyLoss(ignore_index=-1)
    n = len(tr[3])
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for b in range(0, n, 256):
            i = perm[b:b + 256]
            opt.zero_grad()
            dl, ds, dn, na = model(tr[0][i], tr[1][i], tr[2][i])
            loss = (torch.nn.functional.mse_loss(dl, tr[3][i])
                    + bce(ds, tr[4][i]) + bce(dn, tr[5][i]) + 0.5 * ce(na, tr[6][i]))
            loss.backward()
            opt.step()
            tot += float(loss) * len(i)
        if (ep + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                dl, ds, dn, na = model(va[0], va[1], va[2])
                err = torch.nn.functional.mse_loss(dl, va[3]).sqrt()
                dacc = ((torch.sigmoid(ds) > .5) == (va[4] > .5)).float().mean()
            print(f"  v{data_ver} ep{ep+1} loss={tot/n:.4f} val_feat_err={err:.4f} val_detect_acc={dacc:.4f}")
    out = ROOT / f"checkpoints/dynamics_v{data_ver}.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict()}, out)
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=["0", "2"], default="2")
    p.add_argument("--epochs", type=int, default=40)
    a = p.parse_args()
    train_one(a.version, a.epochs)