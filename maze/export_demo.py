"""导出桌面演示所需的 demo.json（前端只读 JSON，不依赖 Python 运行时）。

包含：漂移曲线、四基线表、碰撞四层、意图指标 + 若干示例回合
（迷宫 + 观测历史 + 基线未来 + 反事实未来 + 意图概率），供 Tauri 前端渲染。
"""
import sys, csv, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.intent import IntentNet, HIST_K
from models.dynamics import DynamicsNet
from eval.counterfactual import intent_x_one, rollout

STYLES = ("shortest", "greedy", "careless", "explorer")


def read_csv(p):
    return list(csv.DictReader(open(ROOT / p, encoding="utf-8")))


def main():
    d = np.load(ROOT / "data" / "test_v2.npz", allow_pickle=True)
    grid = d["grid"]; pos = d["agent_pos"]; dirs = d["agent_dir"]; targets = d["target_pos"]
    hist = d["history"].astype(np.int64); ep = d["episode_id"]; style = d["style"]; t_arr = d["t"]
    ck = torch.load(ROOT / "checkpoints" / "intent_v2_full.pt", map_location="cpu")
    im = IntentNet(ck["feat_dim"], use_history=ck["use_history"]); im.load_state_dict(ck["state"]); im.eval()
    dm = DynamicsNet(); dm.load_state_dict(torch.load(ROOT / "checkpoints" / "dynamics_v2.pt", map_location="cpu")["state"]); dm.eval()

    N = len(ep); bfs_all = np.zeros(N, np.int64); grd_all = np.zeros(N, np.int64)
    for i in range(N):
        _, ba, ga = intent_x_one(grid[i], pos[i], int(dirs[i]), targets[i]); bfs_all[i] = ba; grd_all[i] = ga

    H = 6
    episodes = []
    for want in STYLES:
        # 每风格取 3 个观测点（25%/50%/75% 分位），供前端切换局面
        cand = [i for i in range(N - H) if style[i] == want and ep[i] == ep[i + H] and t_arr[i] >= 5]
        picks = [cand[int(len(cand) * q)] for q in (0.25, 0.5, 0.75)]
        for i in picks:
            g = grid[i:i + 1]; p0 = pos[i:i + 1]; d0 = dirs[i:i + 1]; tg = targets[i:i + 1]; h0 = hist[i:i + 1]
            hb0 = np.full((1, HIST_K), -1, np.int64); hg0 = np.full((1, HIST_K), -1, np.int64)
            k = min(int(t_arr[i]) - 1, HIST_K)
            if k > 0:
                hb0[0, HIST_K - k:] = bfs_all[i - k:i]; hg0[0, HIST_K - k:] = grd_all[i - k:i]
            x0 = intent_x_one(grid[i], pos[i], int(dirs[i]), targets[i])[0][None, :]
            hs = np.zeros((1, 3), np.float32)
            m = (h0[0] >= 0) & (hb0[0] >= 0)
            if m.sum() > 0:
                hs[0, 0] = (h0[0][m] == hb0[0][m]).mean(); hs[0, 1] = (h0[0][m] == hg0[0][m]).mean()
            hs[0, 2] = (h0[0] >= 0).sum() / HIST_K
            with torch.no_grad():
                prob = torch.softmax(im(torch.from_numpy(x0), torch.from_numpy(h0 + 1), torch.from_numpy(hs)), -1).numpy()[0]
            a0 = int(prob.argmax())
            bt, _, _ = rollout(im, dm, g, p0, d0, tg, h0, hb0, hg0, H)
            cf = {}
            for a in range(3):
                ct, _, _ = rollout(im, dm, g, p0, d0, tg, h0, hb0, hg0, H, force0=np.array([a]))
                cf[str(a)] = {"path": ct[:, 0].tolist(), "forced_action": a}
            obs_pos = [pos[j].tolist() for j in range(max(0, i - 6), i + 1)]
            episodes.append({
                "style": want, "grid": grid[i].tolist(), "target": targets[i].tolist(),
                "start": pos[i].tolist(), "dir": int(dirs[i]),
                "point": {"episode": int(ep[i]), "t": int(t_arr[i])},
                "observed": obs_pos, "intent_probs": [round(float(v), 3) for v in prob],
                "baseline": bt[:, 0].tolist(), "cf": cf, "default_alt": (a0 + 1) % 3,
            })

    demo = {
        "meta": {"project": "世界模型 · 智能体意图预测与反事实推演", "version": "v2", "horizon": H},
        "drift": read_csv("eval/calibration_v2.csv"),
        "baselines": read_csv("eval/baselines_v2.csv"),
        "collision": read_csv("eval/collision_analysis_v2.csv"),
        "intent": [r for r in read_csv("eval/intent_v2_metrics.csv") if r["split"] == "test_v2"],
        "episodes": episodes,
    }
    out = ROOT / "demo" / "demo.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(demo, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("已导出：", out, " episodes:", len(episodes))


if __name__ == "__main__":
    main()