# Sequence World Model — Two Symbolic Sandboxes, a Set of Real Agent Trajectories, One Set of Negative Results

A behavior-sequence world model built on two small symbolic environments (an 11×11 maze and an 11-node network) and on a public corpus of real LLM-agent tool-call trajectories (AgentDojo-Steps), with the same intent → dynamics → calibration → warning pipeline throughout. Three findings contradict common practice on the sandboxes — and they still hold on real agent logs.

This is **not** a product and **not** a new method. It is a reproducible record of where sequence prediction breaks, published because those failures are rarely written down.

**Author:** Shu Zijian (舒子健) · GitHub [@zijian-shu](https://github.com/zijian-shu) · [中文说明](README.zh-CN.md)

---

## TL;DR

| Claim | Evidence |
|---|---|
| Predictability collapses as the opponent's policy becomes less structured | Next-action top-1 falls from **97.79%** (shortest-path agent) to **50.19%** (random walker) on the maze; **97.84%** → **41.01%** on the network |
| Taking the argmax destroys the signal you need for warning | Collision-prediction F1 is **0.123** with argmax; **0.310** with Monte-Carlo sampling at the same threshold |
| Two common practices fail here | Sampling averages *dilute* recall on rare events; rolling calibration *increases* error (1.3202 → 1.3832) when residuals are non-stationary |
| On real agent trajectories the patterns still hold — and look worse | Next-tool top-1: the sequence model reaches **24.9%**, no better than a bigram baseline (**26.1%**); only adding the task text gets **29.2%**. Sequence surprise alone flags hijacked steps at AUC **0.567**; per-trajectory online calibration again makes things worse (2.330 → 2.388). See [agentseq/README.md](agentseq/README.md) |

---

## 1. What is in this repository

```
maze/    11×11 grid world, four agent behavior styles (shortest / greedy / careless / explorer)
         intent model · one-step dynamics · multi-step drift · counterfactual rollout · collision prediction
cyber/   11-node abstract enterprise network, 7 tactical actions
         same four layers, plus 30+ size-invariant features and a rule baseline
agentseq/ real LLM-agent tool-call trajectories (public AgentDojo-Steps: Qwen2.5-7B / 14B / 7B-multistep,
         1078 trajectories / 5773 steps / 71 tools, with step-level prompt-injection labels)
         next-tool intent · observation-shape dynamics · calibration · hijack warning · counterfactual pairs
```

All three directories are self-contained: environment/data, models, training, evaluation, and figures live inside each one. Every number in this README is injected from `eval/*.csv`, not typed by hand.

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

### 2.4 Re-check on real agent trajectories (`agentseq/`)

Same four-layer pipeline, re-run on `ArsalanKaleem/agentdojo-steps` (real Qwen2.5-7B / 14B runs in AgentDojo under prompt injection, with step-level labels; 1078 trajectories / 5773 steps / 71 tools; grouped 60/15/25 split by user task):

| Question | Symbolic sandbox | Real agent trajectories |
|---|---|---|
| Is the next action predictable? | shortest path 97.79%; random walker 50.19% | sequence model (8-step GRU) **24.94%**, tied with bigram **26.05%**; adding the task text gives **29.22%**; 49.06% on train tasks → 24.94% on test (heavy task overfitting) |
| Can dynamics be rolled forward? | one-step position 95.80% | action → observation shape is predictable (error AUC **0.876**, unusually-long AUC **0.971**); whether the next action is hijacked AUC **0.749**, but only through structural observation length/error |
| Does calibration help? | rolling calibration on the network 1.3202 → 1.3832 (worse) | global temperature scaling cuts ECE 0.1896 → **0.0781**; per-trajectory online calibration makes NLL worse on 783 steps (2.3295 → **2.3884**) and ECE 0.1122 → **0.1325** |
| Can a behavior sequence warn early? | collision argmax F1 0.123 → sampling 0.310 | sequence surprise of the benign world model flags hijacked steps at AUC **0.567** only; the semantics-free observation-length z scores injection-entry steps at AUC **0.877** (val-benign-95 threshold: 73.3% recall, 12.6% benign false alarms, **72.4%** of attacked trajectories flagged 1 step early); counterfactual top pair: expected `get_most_recent_transactions`, actually steered to `send_money` (19×) |

Full tables, figures, and limitations (small sample, Qwen2.5 only, the length signal is a structural artifact) are in [`agentseq/README.md`](agentseq/README.md).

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

# real agent trajectories (run from agentseq/; data is fetched on first run, ~4.7MB jsonl from hf-mirror)
cd ../agentseq
python data/prepare.py        # writes data/trajs.csv, steps.csv, vocab.json
python train/train_intent.py  # checkpoints for nohist / full / full_task / benign
python eval/rule_baseline.py
python eval/calibration.py
python eval/dynamics.py
python eval/anomaly.py
python figures/plot_all.py
```

Each directory's own `README.md` (`maze/README.md`, `cyber/README.md`, `agentseq/README.md`) lists every script and the per-directory details.

Dependencies: Python 3.10+, PyTorch, NumPy, pandas, matplotlib. No GPU required — every experiment in this repository runs on a laptop CPU in minutes.

Checkpoints (`checkpoints/*.pt`) and rollout tensors (`data/*.npz`) are committed so that `eval/` can be re-run without retraining. If you prefer a clean rebuild, delete them and run the rollouts and training scripts above.

---

## 4. Limitations

- Both environments are small (11 cells / 11 nodes) and symbolic. Nothing here transfers to production systems without re-measurement.
- The real-trajectory part uses one public dataset (Qwen2.5-7B / 14B / 7B-multistep, one attack family), with only 102 hijacked steps and 58 attacked trajectories in the test split; confidence intervals on AUCs are wide and these are coarse estimates.
- Sample sizes are in the thousands, not large enough for tight confidence intervals on the tail metrics.
- The "negative result" claims are statements about *these* environments under *this* feature set. They are argued, not proven.
- Baselines are deliberately simple. A stronger baseline could change the ranking.

---

## 5. Why publish this

Public write-ups of sequence prediction usually report the best cell of a results table. The failures are more useful: they tell the next person which configuration not to try, and they keep the headline numbers honest.

If you use these environments or the evaluation harness, an issue describing where it broke for you is worth more than a star.

## License

MIT. See `LICENSE`.
