# Sequence World Model — 两个符号沙箱，同一组负结果

[English README](README.md)

在 11×11 迷宫和 11 节点网络两个小型符号环境上做的行为序列世界模型研究：四条基线在同一阈值下对照，三条发现与常见做法相悖。

这不是一个产品，也不是一个新方法。它是一份可复现的记录——写清楚序列预测在哪里会崩，因为这类失败平时几乎没人记下来。

**作者：** 舒子健（Shu Zijian）· GitHub [@zijian-shu](https://github.com/zijian-shu) · 仓库地址：`github.com/zijian-shu/sequence-world-model`

---

## TL;DR

| 结论 | 证据 |
|---|---|
| 对手策略越无结构，可预测性越低 | 下一步动作 top-1：迷宫 **97.79%**（最短路径智能体）→ **50.19%**（随机游走）；网络 **97.84%** → **41.01%** |
| 取 argmax 会把预警需要的信号直接抹掉 | 碰撞预判 F1：argmax **0.123**，同阈值下改成蒙特卡洛采样 **0.310** |
| 两个常见做法在这里失效 | 对稀有事件做采样平均会**稀释召回**；残差非平稳时，滚动校准反而**放大误差**（网络：1.3202 → 1.3832） |

---

## 1. 仓库里有什么

```
maze/    11×11 网格，四种智能体风格（最短路径 / 贪心 / 粗心 / 游走探索）
         意图模型 · 单步动力学 · 多步漂移 · 反事实推演 · 碰撞预判
cyber/   11 节点抽象企业网络，7 类战术动作
         同样四层，再加 30+ 维尺寸无关特征与规则基线
```

两个目录各自自洽：环境、rollout 生成、模型、训练、评估、图、浏览器演示壳都在里面。本 README 的每个数字都来自 `eval/*.csv`，不是手敲的。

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
```

各目录自带的 `README.md`（`maze/README.md`、`cyber/README.md`）列出了全部脚本和各自的细节。

依赖：Python 3.10+、PyTorch、NumPy、pandas、matplotlib。不需要 GPU——仓库里的全部实验在笔记本 CPU 上几分钟跑完。

检查点（`checkpoints/*.pt`）与 rollout 数据（`data/*.npz`）已随仓库提交，`eval/` 可直接复跑无需重训；想从头重建，删掉它们再跑上面的生成与训练脚本即可。

---

## 4. 局限

- 两个环境都很小（11 格 / 11 节点）且是符号化的。没有在这里重新测量之前，任何东西都不能直接迁移到生产系统。
- 样本量在千级，不足以给尾部指标太窄的置信区间。
- 「负结果」的论断是关于*这两个环境*、*这套特征*的陈述——是被论证的，不是被证明的。
- 基线有意保持简单。更强的基线可能改变排序。

---

## 5. 为什么公开

序列预测的公开文章通常只报结果表里最好看的那一格。失败更有用：它告诉下一个人别试哪种配置，也让头条数字保持诚实。

如果你用了这些环境或评测脚本，一个说明「它在你那里哪里崩了」的 issue，比一个 star 更有价值。

## 许可证

MIT。见 `LICENSE`。