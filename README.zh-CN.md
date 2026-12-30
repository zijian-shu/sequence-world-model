# Sequence World Model — 两个符号沙箱 + 一批真实 Agent 轨迹，同一组负结果

[English README](README.md)

在 11×11 迷宫、11 节点网络两个小型符号环境，以及一整套公开的真实 LLM Agent 工具调用轨迹（AgentDojo-Steps）上做的行为序列世界模型研究：同一条「意图 → 动力学 → 校准 → 预警」管线，三条发现与常见做法相悖，换到真实轨迹上仍然成立。

这不是一个产品，也不是一个新方法。它是一份可复现的记录——写清楚序列预测在哪里会崩，因为这类失败平时几乎没人记下来。

**作者：** 舒子健（Shu Zijian）· GitHub [@zijian-shu](https://github.com/zijian-shu) · 仓库地址：`github.com/zijian-shu/sequence-world-model`

---

## TL;DR

| 结论 | 证据 |
|---|---|
| 对手策略越无结构，可预测性越低 | 下一步动作 top-1：迷宫 **97.79%**（最短路径智能体）→ **50.19%**（随机游走）；网络 **97.84%** → **41.01%** |
| 取 argmax 会把预警需要的信号直接抹掉 | 碰撞预判 F1：argmax **0.123**，同阈值下改成蒙特卡洛采样 **0.310** |
| 两个常见做法在这里失效 | 对稀有事件做采样平均会**稀释召回**；残差非平稳时，滚动校准反而**放大误差**（网络：1.3202 → 1.3832） |
| 换到真实 Agent 轨迹，这些规律仍在，而且更难看 | 下一步工具 top-1：序列模型 **24.9%** 仅打平 bigram **26.1%**，加任务文本才 **29.2%**；只靠序列 surprise 认被劫持步 AUC **0.567**；逐轨迹在线校准同样把误差弄差（2.330 → 2.388）。详见 [agentseq/README.md](agentseq/README.md) |

---

## 1. 仓库里有什么

```
maze/    11×11 网格，四种智能体风格（最短路径 / 贪心 / 粗心 / 游走探索）
         意图模型 · 单步动力学 · 多步漂移 · 反事实推演 · 碰撞预判
cyber/   11 节点抽象企业网络，7 类战术动作
         同样四层，再加 30+ 维尺寸无关特征与规则基线
agentseq/ 真实 LLM Agent 工具调用轨迹（AgentDojo-Steps 公开数据：Qwen2.5-7B / 14B / 7B-multistep，
         1078 条轨迹 / 5773 步 / 71 个工具，含提示注入攻击的逐步标签）
         下一步工具意图 · 观测形态动力学 · 校准 · 劫持预警与反事实对照
```

三个目录各自自洽：环境/数据、模型、训练、评估、图都在里面。本 README 的每个数字都来自 `eval/*.csv`，不是手敲的。

### 评测设置

所有模型在 `train_v2` 上训练、在留出的 `test_v2` 上评测。四条基线——最短路径、贪心、粗心、随机游走——在**同一个阈值**下打分，因此各列可比。精确率与召回率总是成对报告；只报检出率不报误报代价的结论，这里不写。

---

## 2. 三条发现

### 2.1 可预测性是「被观测者」的性质，不是模型的性质

| 智能体风格 | 下一步动作 top-1（迷宫） | 下一步动作 top-1（网络） |
|---|---|---|
| 最短路径 / 脚本化 | 97.79% | 97.84% |
| 贪心 | 83.91% | 81.71% |
| 粗心 | 83.55% | 76.51% |
| 游走探索 / 噪声 | **50.19%** | **41.01%** |

随机游走者已经贴近三分类的随机猜测水平。实际结论不是「再训狠一点」，而是：对这类对手，正确的回应是停止估计、转向广谱监控。

### 2.2 argmax 抹掉的，恰恰是你需要的那个不确定度

碰撞预判链路拆成四层。意图层做硬 argmax 时，F1 直接塌掉：

| 层 | 精确率 | 召回率 | F1 |
|---|---|---|---|
| L1 意图 | 0.972 | 0.901 | 0.935 |
| L2 动力学 | 0.601 | 0.538 | 0.568 |
| L3 碰撞 | 0.118 | 0.129 | **0.123** |
| L4 分布采样（th = 0.3） | 0.242 | 0.429 | **0.310** |

只会给出一个答案的预警系统，不是预警系统。概率分布必须活到决策阶段。

### 2.3 两个常见做法在这里并不成立

- **采样不是越多越好。** 在稀有检出事件上，对采样取平均会稀释召回，而不是让结果更稳。
- **重校准可能让结果更差。** 当残差跨步非平稳时，网络环境上的滚动校准把平均误差从 **1.3202 推到 1.3832**，峰值误差从 1.8454 推到 2.0147。残差更接近平稳的迷宫环境结果相反（平均误差 0.2853 → 0.0950）。这个差异本身就是发现。

### 2.4 真实 Agent 轨迹上的复核（`agentseq/`）

把同一套四层管线搬到 `ArsalanKaleem/agentdojo-steps`（AgentDojo 沙箱里 Qwen2.5-7B / 14B 的真实工具调用日志，含注入攻击逐步标签；1078 轨迹 / 5773 步 / 71 工具；按 user_task 分组 60/15/25 划分）上重跑：

| 问题 | 沙箱里的答案 | 真实 Agent 轨迹上的答案 |
|---|---|---|
| 下一步好不好猜 | 最短路径 97.79%；游走者 50.19% | 序列模型（8 步历史 GRU）**24.94%**，打平 bigram **26.05%**；加任务文本 **29.22%**；train 49.06% → test 24.94%，任务过拟合明显 |
| 动力学能不能推演 | 单步位置 95.80% | 动作 → 观测形态（报错 AUC **0.876**、异常长 AUC **0.971**）可预测；下一步会不会被劫持 AUC **0.749**，但只靠观测长度/报错这两个结构量 |
| 校准靠不靠得住 | 网络环境滚动校准 1.3202 → 1.3832（更差） | 全局温度缩放把 ECE 0.1896 → **0.0781**；逐轨迹在线校准在 783 步上把 NLL 2.3295 → **2.3884**、ECE 0.1122 → **0.1325**（同样更差） |
| 行为序列能不能提前预警 | 碰撞 argmax F1 0.123 → 采样 0.310 | 正常行为模型的序列 surprise 认被劫持步 AUC 仅 **0.567**；不看语义的「观测长度 z」对注入进入步 AUC **0.877**（阈值=val 良性 95 分位：检出 73.3%、良性误报 12.6%、**72.4%** 的 attacked 轨迹提前 1 步报警）；反事实对照里模型预期 `get_most_recent_transactions`，实际被带去 `send_money`（19 次） |

完整表格、图与局限（小样本、只有 Qwen2.5 系列、观测长度信号是结构伪影）见 [`agentseq/README.md`](agentseq/README.md)。

---

## 3. 复现

```bash
# 迷宫（在 maze/ 下执行）
cd maze
# 可选：重新生成 v2 轨迹（600 / 60 / 80 回合；失滑 0.10 / 0.05）
python data/rollout.py --split train --episodes 600 --out data/train_v2 --slip-forward 0.10 --slip-turn 0.05
python data/rollout.py --split val   --episodes 60  --out data/val_v2   --slip-forward 0.10 --slip-turn 0.05
python data/rollout.py --split test  --episodes 80  --out data/test_v2  --slip-forward 0.10 --slip-turn 0.05
python train/train_intent.py      # 意图模型（full / nohist）
python train/train_dynamics.py    # 单步动力学 + 多步漂移
python eval/rule_baseline.py --version v2
python eval/calibration.py --version v2
python eval/counterfactual.py
python eval/collision_analysis.py
python eval/baselines.py
python eval/threshold_sweep.py
python export_demo.py             # 重建 demo/demo.json 与 demo/世界模型演示.html

# 网络（在 cyber/ 下执行）
cd ../cyber
python data/rollout.py --split train --episodes 200 --out data/train_v2 --v2
python data/rollout.py --split val   --episodes 60  --out data/val_v2   --v2
python data/rollout.py --split test  --episodes 60  --out data/test_v2  --v2
python train/train_intent.py --version 2 && python train/train_intent.py --version 0
python train/train_dynamics.py --version 2 && python train/train_dynamics.py --version 0
python eval/run_eval.py
python figures/plot_all.py

# 真实 Agent 轨迹（在 agentseq/ 下执行；数据首次运行自动从 hf-mirror 下载约 4.7MB jsonl）
cd ../agentseq
python data/prepare.py        # 生成 data/trajs.csv、steps.csv、vocab.json
python train/train_intent.py  # nohist / full / full_task / benign 四个检查点
python eval/rule_baseline.py
python eval/calibration.py
python eval/dynamics.py
python eval/anomaly.py
python figures/plot_all.py
```

各目录自带的 `README.md`（`maze/README.md`、`cyber/README.md`、`agentseq/README.md`）列出了全部脚本和各自的细节。

依赖：Python 3.10+、PyTorch、NumPy、pandas、matplotlib。不需要 GPU——仓库里的全部实验在笔记本 CPU 上几分钟跑完。

检查点（`checkpoints/*.pt`）与 rollout 数据（`data/*.npz`）已随仓库提交，`eval/` 可直接复跑无需重训；想从头重建，删掉它们再跑上面的生成与训练脚本即可。

---

## 4. 局限

- 两个环境都很小（11 格 / 11 节点）且是符号化的。没有在这里重新测量之前，任何东西都不能直接迁移到生产系统。
- 真实轨迹那部分只用了一套公开数据（Qwen2.5-7B / 14B / 7B-multistep、*important instructions* 一种注入），test 只有 102 个被劫持步、58 条被攻击轨迹；AUC 的置信区间很宽，属于「粗测」。
- 样本量在千级，不足以给尾部指标太窄的置信区间。
- 「负结果」的论断是关于*这两个环境*、*这套特征*的陈述——是被论证的，不是被证明的。
- 基线有意保持简单。更强的基线可能改变排序。

---

## 5. 为什么公开

序列预测的公开文章通常只报结果表里最好看的那一格。失败更有用：它告诉下一个人别试哪种配置，也让头条数字保持诚实。

如果你用了这些环境或评测脚本，一个说明「它在你那里哪里崩了」的 issue，比一个 star 更有价值。

## 许可证

MIT。见 `LICENSE`。