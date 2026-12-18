# Sequence World Model — Two Symbolic Sandboxes, One Set of Negative Results

A behavior-sequence world model built on two small symbolic environments (an 11×11 maze and an 11-node network), with four baselines evaluated under a single threshold, and three findings that contradict common practice.

This is **not** a product and **not** a new method. It is a reproducible record of where sequence prediction breaks, published because those failures are rarely written down.

**Author:** Shu Zijian (舒子健) · GitHub [@zijian-shu](https://github.com/zijian-shu) · [中文说明](README.zh-CN.md)

---

## TL;DR

| Claim | Evidence |
|---|---|
| Predictability collapses as the opponent's policy becomes less structured | Next-action top-1 falls from **97.79%** (shortest-path agent) to **50.19%** (random walker) on the maze; **97.84%** → **41.01%** on the network |
| Taking the argmax destroys the signal you need for warning | Collision-prediction F1 is **0.123** with argmax; **0.310** with Monte-Carlo sampling at the same threshold |
| Two common practices fail here | Sampling averages *dilute* recall on rare events; rolling calibration *increases* error (1.3202 → 1.3832) when residuals are non-stationary |

---

## 1. What is in this repository

```
maze/    11×11 grid world, four agent behavior styles (shortest / greedy / careless / explorer)
         intent model · one-step dynamics · multi-step drift · counterfactual rollout · collision prediction
cyber/   11-node abstract enterprise network, 7 tactical actions
         same four layers, plus 30+ size-invariant features and a rule baseline
```

Both directories are self-contained: environment, rollout generation, models, training, evaluation, figures, and a browser-based demo shell. Every number in this README is injected from `eval/*.csv`, not typed by hand.

### Evaluation setup

All models are trained on `train_v2` and evaluated on a held-out `test_v2`. Four baselines — shortest-path, greedy, careless, random-walk — are scored under **one shared threshold**, so the columns are comparable. Precision and recall are always reported together; a detection rate without its false-positive cost is not reported here.

---

## 2. Three findings

### 2.1 Predictability is a property of the opponent, not of the model

| Agent style | Next-action top-1 (maze) | Next-action top-1 (network) |
|---|---|---|
| Shortest path / scripted | 97.79% | 97.84% |
| Greedy | 83.91% | 81.71% |
| Careless | 83.55% | 76.51% |
| Explorer / noisy | **50.19%** | **41.01%** |

A random walker is close to the three-class chance level. The practical consequence is not "train harder": for this class of opponent the correct response is to stop estimating and switch to broad monitoring.

### 2.2 Argmax erases exactly the uncertainty you need

The collision-prediction stack is decomposed into four layers. With a hard argmax on the intent layer, F1 collapses:

| Layer | Precision | Recall | F1 |
|---|---|---|---|
| L1 intent | 0.972 | 0.901 | 0.935 |
| L2 dynamics | 0.601 | 0.538 | 0.568 |
| L3 collision | 0.118 | 0.129 | **0.123** |
| L4 with sampling (th = 0.3) | 0.242 | 0.429 | **0.310** |

A warning system that emits one answer is not a warning system. The distribution has to survive to the decision stage.

### 2.3 Two common practices that do not hold

- **More samples is not always better.** On rare detection events, averaging over samples dilutes recall instead of stabilising it.
- **Recalibration can make things worse.** When residuals are non-stationary across steps, rolling calibration moved mean error from **1.3202 to 1.3832** and peak error from 1.8454 to 2.0147 on the network environment. The maze environment, whose residuals are closer to stationary, shows the opposite result (mean error 0.2853 → 0.0950). The difference is the finding.

---

## 3. Reproduce

```bash
# maze (run from maze/)
cd maze
# optional: regenerate the v2 episodes (600 / 60 / 80 episodes; slip 0.10 / 0.05)
python data/rollout.py --split train --episodes 600 --out data/train_v2 --slip-forward 0.10 --slip-turn 0.05
python data/rollout.py --split val   --episodes 60  --out data/val_v2   --slip-forward 0.10 --slip-turn 0.05
python data/rollout.py --split test  --episodes 80  --out data/test_v2  --slip-forward 0.10 --slip-turn 0.05
python train/train_intent.py      # intent model (full / nohist)
python train/train_dynamics.py    # one-step dynamics + multi-step drift
python eval/rule_baseline.py --version v2
python eval/calibration.py --version v2
python eval/counterfactual.py
python eval/collision_analysis.py
python eval/baselines.py
python eval/threshold_sweep.py
python export_demo.py             # rebuild demo/demo.json + demo/世界模型演示.html

# network (run from cyber/)
cd ../cyber
python data/rollout.py --split train --episodes 200 --out data/train_v2 --v2
python data/rollout.py --split val   --episodes 60  --out data/val_v2   --v2
python data/rollout.py --split test  --episodes 60  --out data/test_v2  --v2
python train/train_intent.py --version 2 && python train/train_intent.py --version 0
python train/train_dynamics.py --version 2 && python train/train_dynamics.py --version 0
python eval/run_eval.py
python figures/plot_all.py
```

Each directory's own `README.md` (`maze/README.md`, `cyber/README.md`) lists every script and the per-directory details.

Dependencies: Python 3.10+, PyTorch, NumPy, pandas, matplotlib. No GPU required — every experiment in this repository runs on a laptop CPU in minutes.

Checkpoints (`checkpoints/*.pt`) and rollout tensors (`data/*.npz`) are committed so that `eval/` can be re-run without retraining. If you prefer a clean rebuild, delete them and run the rollouts and training scripts above.

---

## 4. Limitations

- Both environments are small (11 cells / 11 nodes) and symbolic. Nothing here transfers to production systems without re-measurement.
- Sample sizes are in the thousands, not large enough for tight confidence intervals on the tail metrics.
- The "negative result" claims are statements about *these* environments under *this* feature set. They are argued, not proven.
- Baselines are deliberately simple. A stronger baseline could change the ranking.

---

## 5. Why publish this

Public write-ups of sequence prediction usually report the best cell of a results table. The failures are more useful: they tell the next person which configuration not to try, and they keep the headline numbers honest.

If you use these environments or the evaluation harness, an issue describing where it broke for you is worth more than a star.

## License

MIT. See `LICENSE`.
